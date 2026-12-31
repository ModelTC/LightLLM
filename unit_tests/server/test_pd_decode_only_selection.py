"""CPU coverage for the Prefill First Decode-only selection path."""

import asyncio
from builtins import anext
from contextvars import ContextVar
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_selector import (
    LoadBalancedCacheAwareSelector,
    PDSelectionExtraInfo,
    PDSelector,
    RoundRobinSelector,
)
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import ObjType, PD_Client_Obj, PdPfPrefillPromptIds
from lightllm.utils.error_utils import ServerBusyError


def _selector_nodes():
    return [SimpleNamespace(name=name) for name in ("p1", "p2", "d1", "d2")]


def test_round_robin_decode_only_keeps_prefill_cursor():
    async def run():
        p1, p2, d1, d2 = _selector_nodes()
        selector = RoundRobinSelector.__new__(RoundRobinSelector)
        selector.prefill_nodes = [p1, p2]
        selector.decode_nodes = [d1, d2]
        selector.prefill_node_index = 0
        selector.decode_node_index = 0

        selected = []
        for _ in range(3):
            p_node, d_node, _ = await selector.select_p_d_node("prompt", SamplingParams(), MultimodalParams())
            selected.append((p_node.name, d_node.name))
            d_only = await selector.select_decode_node("prompt", SamplingParams(), MultimodalParams())
            selected.append((p_node.name, d_only.name))

        assert [item[0] for item in selected[::2]] == ["p1", "p2", "p1"]
        assert [item[1] for item in selected[1::2]] == ["d2", "d2", "d2"]
        assert selector.prefill_node_index == 1
        assert selector.decode_node_index == 2

    asyncio.run(run())


def test_custom_selector_fallback_uses_pair_selection_without_cache_reservation():
    class CustomSelector(PDSelector):
        def __init__(self):
            self.calls = 0

        async def select_p_d_node(self, prompt, sampling_params, multimodal_params):
            self.calls += 1
            return "prefill", "decode", object()

    async def run():
        selector = CustomSelector()
        selected = await selector.select_decode_node("prompt", SamplingParams(), MultimodalParams())
        assert selected == "decode"
        assert selector.calls == 1

    asyncio.run(run())


def test_cache_aware_decode_only_does_not_enter_prefill_selection():
    async def run():
        selector = LoadBalancedCacheAwareSelector.__new__(LoadBalancedCacheAwareSelector)
        selector.decode_nodes = [SimpleNamespace(name="d1")]
        selector.select_p_d_node = AsyncMock(side_effect=AssertionError("Prefill selection must be skipped"))
        selector._importance_sampling = lambda nodes: nodes[0]
        selected = await selector.select_decode_node("prompt", SamplingParams(), MultimodalParams())
        assert selected.name == "d1"
        selector.select_p_d_node.assert_not_awaited()

    asyncio.run(run())


def test_custom_selector_fallback_serializes_with_initial_selection():
    events = []
    task_label = ContextVar("task_label", default="")

    class RecordingLock:
        def __init__(self, second_reached):
            self._lock = asyncio.Lock()
            self._second_reached = second_reached

        async def __aenter__(self):
            label = task_label.get()
            events.append(f"{label}:lock_wait")
            if label == "second":
                self._second_reached.set()
            await self._lock.acquire()
            events.append(f"{label}:lock_acquire")
            return self

        async def __aexit__(self, exc_type, exc, tb):
            events.append(f"{task_label.get()}:lock_release")
            self._lock.release()

    class CustomSelector(PDSelector):
        def __init__(self, p_node, d_node, first_entered, release_first, second_reached):
            self.selection_lock = RecordingLock(second_reached)
            self._p_node = p_node
            self._d_node = d_node
            self._first_entered = first_entered
            self._release_first = release_first
            self._second_reached = second_reached
            self.calls = 0
            self.in_flight = 0
            self.max_in_flight = 0

        async def select_p_d_node(self, prompt, sampling_params, multimodal_params):
            label = task_label.get()
            self.calls += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            events.append(f"{label}:select_enter")
            try:
                if label == "first":
                    self._first_entered.set()
                    await self._release_first.wait()
                elif label == "second":
                    self._second_reached.set()
                return self._p_node, self._d_node, PDSelectionExtraInfo()
            finally:
                self.in_flight -= 1
                events.append(f"{label}:select_exit")

    async def run():
        group_id = 160
        first_entered = asyncio.Event()
        release_first = asyncio.Event()
        second_reached = asyncio.Event()
        decode_sends = []

        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.args = StartArgs(pd_node_id=1, pd_prefill_first=True)
        manager.req_id_to_out_inf = {}
        manager.active_req_ids = {80}
        manager.abort = AsyncMock()

        async def send_prefill(payload):
            message = pickle.loads(payload)
            if message[0] == ObjType.PD_PF_PREFILL_REQ:
                status = manager.req_id_to_out_inf[group_id]
                status.pf_prefill_prompt_ids_event.reported = PdPfPrefillPromptIds(
                    group_request_id=group_id,
                    pd_master_node_id=manager.args.pd_node_id,
                    prompt_ids=np.array([1, 2], dtype=np.int64),
                )
                status.pf_prefill_prompt_ids_event.set()
                status.out_token_info_list.append(
                    (
                        group_id,
                        "hello",
                        {"id": 1, "count_output_tokens": 1, "node_mode": "prefill"},
                        FinishStatus(FinishStatus.FINISHED_LENGTH),
                    )
                )
                status.event.set()

        async def send_decode(payload):
            decode_sends.append(pickle.loads(payload))

        p_node = PD_Client_Obj(
            1, "prefill:8000", "prefill", {}, sub_connections={"p": SimpleNamespace(send_bytes=send_prefill)}
        )
        d_node = PD_Client_Obj(
            2, "decode:8000", "decode", {}, sub_connections={"d": SimpleNamespace(send_bytes=send_decode)}
        )
        selector = CustomSelector(p_node, d_node, first_entered, release_first, second_reached)
        pd_manager = PDManager.__new__(PDManager)
        pd_manager.prefill_nodes = [p_node]
        pd_manager.decode_nodes = [d_node]
        pd_manager.selector = selector
        manager.pd_manager = pd_manager

        params = SamplingParams()
        params.init(None, max_new_tokens=4)
        params.group_request_id = group_id
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))

        async def first_select():
            task_label.set("first")
            async with manager.pd_manager.selector.selection_lock:
                await manager.select_p_d_node("prompt", SamplingParams(), MultimodalParams())

        async def second_select():
            task_label.set("second")
            stream = manager.fetch_prefill_first_stream(p_node, "prompt", params, MultimodalParams(), request, 80)
            first_token = await anext(stream)
            assert first_token[1] == "hello"

        first_task = asyncio.create_task(first_select())
        try:
            await asyncio.wait_for(first_entered.wait(), timeout=2.0)
            second_task = asyncio.create_task(second_select())
            try:
                await asyncio.wait_for(second_reached.wait(), timeout=2.0)
                assert selector.calls == 1
                assert selector.max_in_flight == 1
                assert decode_sends == []
            finally:
                release_first.set()
            await asyncio.wait_for(asyncio.gather(first_task, second_task), timeout=2.0)
        finally:
            release_first.set()
            if not first_task.done():
                first_task.cancel()

        assert selector.calls == 2
        assert selector.max_in_flight == 1
        assert len(decode_sends) == 1
        assert decode_sends[0][0] == ObjType.REQ
        assert events == [
            "first:lock_wait",
            "first:lock_acquire",
            "first:select_enter",
            "second:lock_wait",
            "first:select_exit",
            "first:lock_release",
            "second:lock_acquire",
            "second:select_enter",
            "second:select_exit",
            "second:lock_release",
        ]

    asyncio.run(run())


def test_pd_manager_select_decode_node_raises_when_no_decode_nodes():
    async def run():
        pd_manager = PDManager.__new__(PDManager)
        pd_manager.decode_nodes = []
        pd_manager.selector = SimpleNamespace(
            select_decode_node=AsyncMock(side_effect=AssertionError("selector must not be called"))
        )
        with pytest.raises(ServerBusyError, match="No available decode nodes"):
            await pd_manager.select_decode_node("prompt", SamplingParams(), MultimodalParams())
        pd_manager.selector.select_decode_node.assert_not_awaited()

    asyncio.run(run())
