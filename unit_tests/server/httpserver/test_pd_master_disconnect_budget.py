import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightllm.server.core.objs import FinishStatus
from lightllm.server.httpserver_for_pd_master import manager as pd_manager_module
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.utils.error_utils import ClientDisconnected


class _Metric:
    def histogram_observe(self, *_args, **_kwargs):
        pass


class _Accumulator:
    def add(self, _value):
        pass


class _Request:
    headers = {}

    def __init__(self, disconnect_on=None):
        self.calls = 0
        self.disconnect_on = disconnect_on

    async def is_disconnected(self):
        self.calls += 1
        return self.calls == self.disconnect_on


class _Clock:
    def __init__(self, values):
        self.values = iter(values)
        self.last = 0.0

    def time(self):
        self.last = next(self.values, self.last)
        return self.last


def _manager(prefill_first, count):
    async def stream(**_kwargs):
        for index in range(count):
            status = FinishStatus(FinishStatus.FINISHED_STOP) if index == count - 1 else FinishStatus()
            yield 7, str(index), {"prompt_tokens": 2, "prompt_cache_len": 0}, status

    return SimpleNamespace(
        args=SimpleNamespace(pd_prefill_first=prefill_first),
        fetch_pd_stream=stream,
        fetch_prefill_first_stream=stream,
        latest_success_infer_time=0.0,
        first_time_costs=_Accumulator(),
        per_token_costs=_Accumulator(),
        metric_client=_Metric(),
    )


def _params():
    return SimpleNamespace(disable_prompt_cache=False, group_request_id=7, best_of=1)


async def _collect(manager, request):
    stream = HttpServerManagerForPDMaster._wait_to_token_package(
        manager, None, None, 0.0, "prompt", _params(), None, request, 7
    )
    return [item async for item in stream]


@pytest.mark.parametrize("prefill_first", [False, True])
def test_disconnect_budget_keeps_first_and_terminal_checks(monkeypatch, prefill_first):
    async def run():
        manager = _manager(prefill_first, 32)
        request = _Request()
        monkeypatch.setattr(pd_manager_module.asyncio, "get_running_loop", lambda: _Clock([0.0] * 32))
        sleeps = AsyncMock()
        monkeypatch.setattr(pd_manager_module.asyncio, "sleep", sleeps)
        assert [row[1] for row in await _collect(manager, request)] == [str(index) for index in range(32)]
        assert request.calls == 2
        assert sleeps.await_count == 2

    asyncio.run(run())


def test_disconnect_budget_checks_on_time_and_single_terminal(monkeypatch):
    async def run():
        manager = _manager(False, 3)
        request = _Request()
        monkeypatch.setattr(pd_manager_module.asyncio, "get_running_loop", lambda: _Clock([0.0, 0.051, 0.051]))
        await _collect(manager, request)
        assert request.calls == 3  # first, 50ms expiry, terminal

        one_request = _Request()
        monkeypatch.setattr(pd_manager_module.asyncio, "get_running_loop", lambda: _Clock([0.0]))
        assert len(await _collect(_manager(False, 1), one_request)) == 1
        assert one_request.calls == 1  # first and terminal are the same item

    asyncio.run(run())


def test_disconnect_budget_never_yields_terminal_after_disconnect(monkeypatch):
    async def run():
        request = _Request(disconnect_on=2)
        monkeypatch.setattr(pd_manager_module.asyncio, "get_running_loop", lambda: _Clock([0.0] * 32))
        stream = HttpServerManagerForPDMaster._wait_to_token_package(
            _manager(False, 32), None, None, 0.0, "prompt", _params(), None, request, 7
        )
        received = []
        with pytest.raises(ClientDisconnected):
            async for item in stream:
                received.append(item[1])
        assert received == [str(index) for index in range(31)]

    asyncio.run(run())


def test_disconnect_budget_hands_back_to_active_peer_every_16_tokens(monkeypatch):
    async def run():
        monkeypatch.setattr(pd_manager_module.asyncio, "get_running_loop", lambda: _Clock([0.0] * 64))
        request = _Request()
        done = False
        peer_ticks = 0

        async def peer():
            nonlocal peer_ticks
            while not done:
                peer_ticks += 1
                await asyncio.sleep(0)

        peer_task = asyncio.create_task(peer())
        output = await _collect(_manager(False, 64), request)
        done = True
        await peer_task
        assert len(output) == 64
        assert peer_ticks >= 4

    asyncio.run(run())
