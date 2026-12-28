import asyncio
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, ReqStatus
from lightllm.server.multimodal_params import MultimodalParams


def _make_manager():
    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.req_id_to_out_inf = {}
    return manager


def _token(text, status=FinishStatus.NO_FINISH, node_mode="decode", **metadata):
    return 123, text, {"node_mode": node_mode, "prompt_tokens": 4, **metadata}, FinishStatus(status)


@pytest.mark.parametrize("decode_status", [None, FinishStatus.NO_FINISH, FinishStatus.FINISHED_ERROR])
def test_prefill_token_moves_ahead_of_buffered_decode(decode_status):
    async def run():
        manager = _make_manager()
        status = ReqStatus(123, None, None, None, None)
        manager.req_id_to_out_inf[123] = status
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
        prefill = _token("prefill", FinishStatus.FINISHED_LENGTH, node_mode="prefill", prompt_cache_len=2)
        decode_tokens = [] if decode_status is None else [_token("decode", decode_status)]
        await status.put_tokens_to_front([*decode_tokens, prefill])

        result = await asyncio.wait_for(
            manager._wait_for_prefill_token_if_needed(status, request, 123, True, 1), timeout=1
        )

        assert result == 2
        assert await status.pop_all_tokens() == [prefill, *decode_tokens]

    asyncio.run(run())


@pytest.mark.parametrize("normal_status", [FinishStatus.FINISHED_STOP, FinishStatus.FINISHED_LENGTH])
def test_normal_finished_decode_still_waits_for_prefill(monkeypatch, normal_status):
    async def run():
        manager = _make_manager()
        status = ReqStatus(123, None, None, None, None)
        manager.req_id_to_out_inf[123] = status
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
        decode_end = _token("decode end", normal_status)
        prefill = _token("prefill", FinishStatus.FINISHED_LENGTH, node_mode="prefill", prompt_cache_len=3)
        first_batch_drained = asyncio.Event()
        pop_all_tokens = status.pop_all_tokens

        async def pop_and_signal():
            tokens = await pop_all_tokens()
            first_batch_drained.set()
            return tokens

        monkeypatch.setattr(status, "pop_all_tokens", pop_and_signal)
        await status.put_tokens_to_front([decode_end])

        async def enqueue_prefill_later():
            await first_batch_drained.wait()
            await status.put_tokens_to_front([prefill])

        wait_for_prefill = manager._wait_for_prefill_token_if_needed(status, request, 123, True, 1)
        result, _ = await asyncio.wait_for(asyncio.gather(wait_for_prefill, enqueue_prefill_later()), timeout=1)

        assert result == 3
        assert await pop_all_tokens() == [prefill, decode_end]

    asyncio.run(run())


@pytest.mark.parametrize(
    "terminal_status", [FinishStatus.FINISHED_ABORTED, FinishStatus.FINISHED_ERROR], ids=["abort", "error"]
)
@pytest.mark.parametrize("buffer_decode_token", [False, True], ids=["first-batch", "later-batch"])
def test_terminal_decode_without_prefill(monkeypatch, terminal_status, buffer_decode_token):
    async def run():
        manager = _make_manager()
        status = ReqStatus(123, None, None, None, None)
        manager.req_id_to_out_inf[123] = status
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
        terminal = _token("", terminal_status)
        first_batch_drained = asyncio.Event()
        pop_all_tokens = status.pop_all_tokens

        async def pop_and_signal():
            tokens = await pop_all_tokens()
            first_batch_drained.set()
            return tokens

        monkeypatch.setattr(status, "pop_all_tokens", pop_and_signal)
        buffered = [_token("first decode"), _token("second decode")] if buffer_decode_token else []
        await status.put_tokens_to_front(buffered or [terminal])

        async def enqueue_later_terminal():
            if buffered:
                await first_batch_drained.wait()
                assert not status.out_token_info_list
                await status.put_tokens_to_front([terminal])

        wait_for_prefill = manager._wait_for_prefill_token_if_needed(status, request, 123, True, 1)
        result, _ = await asyncio.wait_for(asyncio.gather(wait_for_prefill, enqueue_later_terminal()), timeout=1)

        assert result == 1
        assert status.event.is_set()
        assert await pop_all_tokens() == [*buffered, terminal]

    asyncio.run(run())


@pytest.mark.parametrize(
    "terminal_status, finish_reason", [(FinishStatus.FINISHED_ABORTED, "abort"), (FinishStatus.FINISHED_ERROR, "error")]
)
def test_pd_normal_token_package_ends_on_terminal_decode_without_prefill(terminal_status, finish_reason):
    async def run():
        manager = _make_manager()
        manager.args = SimpleNamespace(pd_node_id=1, pd_prefill_first=False)
        manager.active_req_ids = {80}
        manager.first_time_costs = Mock()
        manager.per_token_costs = Mock()
        manager.metric_client = Mock()
        manager._worker_index = 0
        manager._worker_success_times = SimpleNamespace(arr=[0])
        p_node = SimpleNamespace(pick_websocket=lambda: SimpleNamespace(send_bytes=AsyncMock()))
        d_node = SimpleNamespace(pick_websocket=lambda: SimpleNamespace(send_bytes=AsyncMock()))
        params = SamplingParams()
        params.group_request_id = 123
        params.max_new_tokens = 4
        params.best_of = 1
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False), headers={})
        terminal = _token("", terminal_status, count_output_tokens=1)

        async def handshake(event, _request, **kwargs):
            if kwargs["stage"] == "prefill":
                event.prompt_ids = [1, 2, 3, 4]
            else:
                event.upkv_status = SimpleNamespace(pd_kv_trans_params=pickle.dumps(SimpleNamespace(ready_kv_len=1)))
                await manager.req_id_to_out_inf[123].put_tokens_to_front([terminal])

        manager._wait_for_event_or_disconnect = handshake

        async def collect():
            return [
                result
                async for result in manager._wait_to_token_package(
                    p_node, d_node, 0, "prompt", params, MultimodalParams(), request, origin_request_id=80
                )
            ]

        [(sub_req_id, text, metadata, finish_status)] = await asyncio.wait_for(collect(), timeout=1)
        assert (sub_req_id, text) == (123, "")
        assert metadata["prompt_cache_len"] == 1
        assert finish_status.get_finish_reason() == finish_reason
        assert manager._worker_success_times.arr == [0]
        assert not manager.req_id_to_out_inf[123].out_token_info_list

    asyncio.run(run())
