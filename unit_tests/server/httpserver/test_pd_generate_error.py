import asyncio
import pickle
from contextlib import suppress
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver.pd_loop import _pd_process_generate
from lightllm.server.httpserver_for_pd_master.manager import (
    HttpServerManagerForPDMaster,
    ReqStatus,
)
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import ObjType, PD_Client_Obj
from lightllm.utils.error_utils import InvalidRequestError, PDPrefillNodeStopGenToken, ServerBusyError


def _pd_node(mode, send_bytes=None):
    websocket = SimpleNamespace(send_bytes=send_bytes if send_bytes is not None else AsyncMock())
    node = PD_Client_Obj(1, f"{mode}:8000", mode, {})
    node.sub_connections["test"] = websocket
    return node


def _ws(node):
    return next(iter(node.sub_connections.values()))


class _FailingManager:
    args = SimpleNamespace(run_mode="prefill")

    async def generate(self, **_kwargs):
        raise RuntimeError("prefill failed")
        yield


class _CancelledManager:
    args = SimpleNamespace(run_mode="prefill")

    async def generate(self, **_kwargs):
        raise asyncio.CancelledError()
        yield


class _SuccessfulManager:
    args = SimpleNamespace(run_mode="prefill")

    async def generate(self, **_kwargs):
        yield 123, "token", {}, FinishStatus(FinishStatus.FINISHED_STOP)


class _StopPrefillManager:
    args = SimpleNamespace(run_mode="prefill")

    async def generate(self, **_kwargs):
        raise PDPrefillNodeStopGenToken(group_request_id=123)
        yield


class _FatalGenerateError(BaseException):
    pass


class _FatalManager:
    args = SimpleNamespace(run_mode="decode")

    async def generate(self, **_kwargs):
        raise _FatalGenerateError("fatal generate failure")
        yield


class _BusyManager:
    args = SimpleNamespace(run_mode="decode")

    async def generate(self, **_kwargs):
        raise ServerBusyError("decode node could not allocate a shm_req object within 20 seconds")
        yield


def test_pd_node_reports_generate_error_to_master():
    async def run():
        sampling_params = SamplingParams()
        sampling_params.group_request_id = 123
        websocket = AsyncMock()

        await _pd_process_generate(
            manager=_FailingManager(),
            prompt="prompt",
            sampling_params=sampling_params,
            multimodal_params=MagicMock(),
            forwarding_queue=MagicMock(),
            pd_upload_websocket=websocket,
            pd_event=asyncio.Event(),
        )

        websocket.send.assert_awaited_once()
        obj = pickle.loads(websocket.send.await_args.args[0])
        assert obj == (
            ObjType.PD_UPLOAD_GENERATE_ERROR,
            123,
            "RuntimeError: prefill failed",
        )

    asyncio.run(run())


def test_pd_node_reports_local_request_rejection_to_master():
    async def run():
        sampling_params = SamplingParams()
        sampling_params.group_request_id = 123
        websocket = AsyncMock()

        await _pd_process_generate(
            manager=_BusyManager(),
            prompt="prompt",
            sampling_params=sampling_params,
            multimodal_params=MagicMock(),
            forwarding_queue=MagicMock(),
            pd_upload_websocket=websocket,
            pd_event=asyncio.Event(),
        )

        websocket.send.assert_awaited_once()
        obj = pickle.loads(websocket.send.await_args.args[0])
        assert obj == (
            ObjType.PD_UPLOAD_SERVER_BUSY,
            123,
            "decode node could not allocate a shm_req object within 20 seconds",
        )

    asyncio.run(run())


def test_pd_node_cancellation_finishes_without_reporting_generate_error():
    async def run():
        sampling_params = SamplingParams()
        sampling_params.group_request_id = 123
        websocket = AsyncMock()

        await _pd_process_generate(
            manager=_CancelledManager(),
            prompt="prompt",
            sampling_params=sampling_params,
            multimodal_params=MagicMock(),
            forwarding_queue=MagicMock(),
            pd_upload_websocket=websocket,
            pd_event=asyncio.Event(),
        )

        websocket.send.assert_not_awaited()

    asyncio.run(run())


def test_pd_node_success_forwards_token_without_error_report():
    async def run():
        sampling_params = SamplingParams()
        sampling_params.group_request_id = 123
        websocket = AsyncMock()
        forwarding_queue = AsyncMock()

        await _pd_process_generate(
            manager=_SuccessfulManager(),
            prompt="prompt",
            sampling_params=sampling_params,
            multimodal_params=MagicMock(),
            forwarding_queue=forwarding_queue,
            pd_upload_websocket=websocket,
            pd_event=asyncio.Event(),
        )

        forwarding_queue.put.assert_awaited_once()
        forwarded = forwarding_queue.put.await_args.args[0]
        assert forwarded[0] == 123
        assert forwarded[1] == "token"
        assert forwarded[2]["node_mode"] == "prefill"
        assert forwarded[3].is_finished()
        websocket.send.assert_not_awaited()

    asyncio.run(run())


def test_pd_prefill_full_cache_stop_is_not_reported_as_error():
    async def run():
        sampling_params = SamplingParams()
        sampling_params.group_request_id = 123
        websocket = AsyncMock()

        await _pd_process_generate(
            manager=_StopPrefillManager(),
            prompt="prompt",
            sampling_params=sampling_params,
            multimodal_params=MagicMock(),
            forwarding_queue=AsyncMock(),
            pd_upload_websocket=websocket,
            pd_event=asyncio.Event(),
        )

        websocket.send.assert_not_awaited()

    asyncio.run(run())


def test_pd_node_reports_non_exception_base_exception():
    async def run():
        sampling_params = SamplingParams()
        sampling_params.group_request_id = 123
        websocket = AsyncMock()

        await _pd_process_generate(
            manager=_FatalManager(),
            prompt="prompt",
            sampling_params=sampling_params,
            multimodal_params=MagicMock(),
            forwarding_queue=AsyncMock(),
            pd_upload_websocket=websocket,
            pd_event=asyncio.Event(),
        )

        obj = pickle.loads(websocket.send.await_args.args[0])
        assert obj == (
            ObjType.PD_UPLOAD_GENERATE_ERROR,
            123,
            "_FatalGenerateError: fatal generate failure",
        )

    asyncio.run(run())


def test_pd_node_error_report_send_failure_is_contained():
    async def run():
        sampling_params = SamplingParams()
        sampling_params.group_request_id = 123
        websocket = AsyncMock()
        websocket.send.side_effect = ConnectionError("websocket closed")

        await _pd_process_generate(
            manager=_FailingManager(),
            prompt="prompt",
            sampling_params=sampling_params,
            multimodal_params=MagicMock(),
            forwarding_queue=AsyncMock(),
            pd_upload_websocket=websocket,
            pd_event=asyncio.Event(),
        )

        websocket.send.assert_awaited_once()

    asyncio.run(run())


def test_pd_master_generate_error_marks_request_and_wakes_all_waiters():
    async def run():
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.args = SimpleNamespace(config_server_host=None)
        manager.pd_manager = MagicMock()
        manager.timer_log = AsyncMock()
        manager.infos_queues = None

        p_node = _pd_node("prefill")
        d_node = _pd_node("decode")
        req_status = ReqStatus(123, p_node, d_node, _ws(p_node), _ws(d_node))
        manager.req_id_to_out_inf = {123: req_status}

        handle_task = asyncio.create_task(manager.handle_loop())
        try:
            while manager.infos_queues is None:
                await asyncio.sleep(0)
            await manager.put_to_handle_queue((ObjType.PD_UPLOAD_GENERATE_ERROR, 123, "RuntimeError: prefill failed"))
            await asyncio.wait_for(req_status.event.wait(), timeout=1)

            assert req_status.error_info == "RuntimeError: prefill failed"
            assert req_status.prefill_prompt_ids_event.is_set()
            assert req_status.up_status_event.is_set()
            assert manager.req_id_to_out_inf[123] is req_status
            _ws(p_node).send_bytes.assert_not_awaited()
            _ws(d_node).send_bytes.assert_not_awaited()

            with pytest.raises(
                RuntimeError,
                match="PD node generate failed: RuntimeError: prefill failed",
            ):
                req_status.raise_if_error()
        finally:
            handle_task.cancel()
            with suppress(asyncio.CancelledError):
                await handle_task

    asyncio.run(run())


@pytest.mark.parametrize(
    "terminal_status, output_index",
    [
        (FinishStatus.FINISHED_ERROR, 1),
        (FinishStatus.FINISHED_ABORTED, 1),
        (FinishStatus.FINISHED_LENGTH, 2),
        (FinishStatus.FINISHED_STOP, 2),
    ],
)
def test_pd_master_first_token_dedup_preserves_terminal_status(terminal_status, output_index):
    async def run():
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.args = SimpleNamespace(pd_node_id=1)
        manager.req_id_to_out_inf = {}
        manager.active_req_ids = {80}
        p_node = _pd_node("prefill")
        d_node = _pd_node("decode")
        sampling_params = SamplingParams()
        sampling_params.group_request_id = 123
        sampling_params.max_new_tokens = 4

        async def handshake(event, _request, **kwargs):
            if kwargs["stage"] == "prefill":
                event.prompt_ids = [1, 2]
            else:
                event.upkv_status = SimpleNamespace(pd_kv_trans_params=pickle.dumps(SimpleNamespace(ready_kv_len=0)))
                status = manager.req_id_to_out_inf[123]
                status.out_token_info_list.extend(
                    [
                        (
                            123,
                            "first",
                            {"count_output_tokens": 1, "node_mode": "prefill"},
                            FinishStatus(FinishStatus.FINISHED_LENGTH),
                        ),
                        (
                            123,
                            "duplicate",
                            {"count_output_tokens": 1, "node_mode": "decode"},
                            FinishStatus(FinishStatus.NO_FINISH),
                        ),
                        (
                            123,
                            "terminal",
                            {"count_output_tokens": output_index, "node_mode": "decode"},
                            FinishStatus(terminal_status),
                        ),
                    ]
                )
                status.event.set()

        manager._wait_for_event_or_disconnect = AsyncMock(side_effect=handshake)
        stream = manager.fetch_pd_stream(
            p_node,
            d_node,
            "prompt",
            sampling_params,
            MultimodalParams(),
            SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
            origin_request_id=80,
        )
        try:
            first = await asyncio.wait_for(anext(stream), timeout=1)
            assert first[1] == "first"
            assert not first[3].is_finished()
            terminal = await asyncio.wait_for(anext(stream), timeout=1)
            assert terminal[1] == "terminal"
            assert terminal[3].status == terminal_status
        finally:
            await stream.aclose()

    asyncio.run(run())


def test_pd_master_request_rejection_becomes_server_busy_error():
    async def run():
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.args = SimpleNamespace(config_server_host=None)
        manager.pd_manager = MagicMock()
        manager.timer_log = AsyncMock()
        manager.infos_queues = None

        req_status = ReqStatus(123, MagicMock(), MagicMock(), MagicMock(), MagicMock())
        manager.req_id_to_out_inf = {123: req_status}

        handle_task = asyncio.create_task(manager.handle_loop())
        try:
            while manager.infos_queues is None:
                await asyncio.sleep(0)
            await manager.put_to_handle_queue(
                (
                    ObjType.PD_UPLOAD_SERVER_BUSY,
                    123,
                    "prefill node could not allocate a shm_req object within 20 seconds",
                )
            )
            await asyncio.wait_for(req_status.event.wait(), timeout=1)

            assert req_status.is_server_busy is True
            with pytest.raises(ServerBusyError, match="prefill node could not allocate a shm_req object"):
                req_status.raise_if_error()
        finally:
            handle_task.cancel()
            with suppress(asyncio.CancelledError):
                await handle_task

    asyncio.run(run())


@pytest.mark.parametrize("event_name", ["prefill_prompt_ids_event", "up_status_event"])
def test_pd_master_generate_error_wakes_resource_wait(event_name):
    async def run():
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.active_req_ids = {80}
        req_status = ReqStatus(123, MagicMock(), MagicMock(), MagicMock(), MagicMock())
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
        wait_task = asyncio.create_task(
            manager._wait_for_event_or_disconnect(
                getattr(req_status, event_name),
                request,
                timeout=60,
                group_request_id=123,
                origin_request_id=80,
                stage="test",
            )
        )

        await req_status.set_error("RuntimeError: node failed")
        await asyncio.wait_for(wait_task, timeout=1)

        with pytest.raises(
            RuntimeError,
            match="PD node generate failed: RuntimeError: node failed",
        ):
            req_status.raise_if_error()

    asyncio.run(run())


def test_pd_master_abort_removes_request_even_when_node_notifications_fail():
    async def run():
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.req_id_to_out_inf = {}
        p_node = _pd_node("prefill", AsyncMock(side_effect=ConnectionError("p down")))
        d_node = _pd_node("decode", AsyncMock(side_effect=ConnectionError("d down")))
        manager.req_id_to_out_inf[123] = ReqStatus(123, p_node, d_node, _ws(p_node), _ws(d_node))

        await manager.abort(123)

        assert 123 not in manager.req_id_to_out_inf

    asyncio.run(run())


def test_pd_master_abort_uses_explicit_nodes_when_request_status_is_missing():
    async def run():
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.req_id_to_out_inf = {}
        p_node = _pd_node("prefill")
        d_node = _pd_node("decode")

        await manager.abort(123, p_node=p_node, d_node=d_node)

        _ws(p_node).send_bytes.assert_awaited_once_with(pickle.dumps((ObjType.ABORT, 123)))
        _ws(d_node).send_bytes.assert_awaited_once_with(pickle.dumps((ObjType.ABORT, 123)))

    asyncio.run(run())


def test_pd_invalid_request_error_round_trip():
    class InvalidManager:
        args = SimpleNamespace(run_mode="prefill")

        async def generate(self, **_kwargs):
            raise InvalidRequestError("invalid image tag num: 0 images vs 1 tags")
            yield

    async def run():
        sampling_params = SamplingParams()
        sampling_params.group_request_id = 123
        websocket = AsyncMock()
        await _pd_process_generate(
            manager=InvalidManager(),
            prompt="prompt",
            sampling_params=sampling_params,
            multimodal_params=MagicMock(),
            forwarding_queue=AsyncMock(),
            pd_upload_websocket=websocket,
            pd_event=asyncio.Event(),
        )
        kind, req_id, error_info = pickle.loads(websocket.send.await_args.args[0])
        assert kind == ObjType.PD_UPLOAD_GENERATE_ERROR
        assert req_id == 123
        status = ReqStatus(req_id, MagicMock(), MagicMock(), MagicMock(), MagicMock())
        await status.set_error(error_info)
        with pytest.raises(InvalidRequestError, match="invalid image tag num: 0 images vs 1 tags"):
            status.raise_if_error()

    asyncio.run(run())


def test_pd_stream_validation_returns_bad_request(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from lightllm.server import api_stream_obj
    from lightllm.server.api_http import g_objs, invalid_request_exception_handler
    from lightllm.server.api_openai import _safe_stream_wrapper

    monkeypatch.setattr(
        api_stream_obj, "get_env_start_args", lambda: SimpleNamespace(disable_delay_response_start=False)
    )
    monkeypatch.setattr(g_objs, "metric_client", MagicMock())
    app = FastAPI()
    app.add_exception_handler(InvalidRequestError, invalid_request_exception_handler)

    async def generate():
        status = ReqStatus(123, MagicMock(), MagicMock(), MagicMock(), MagicMock())
        await status.set_error("InvalidRequestError: invalid image tag num: 0 images vs 1 tags")
        status.raise_if_error()
        yield

    @app.get("/")
    async def stream():
        return api_stream_obj.CustomStreamingResponse(_safe_stream_wrapper(generate()), media_type="text/event-stream")

    response = TestClient(app).get("/")
    assert response.status_code == 400
    assert "invalid image tag num" in response.text


def test_pd_prefill_wait_pd_event_timeout_raises_server_busy_429(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.server.httpserver.manager import HttpServerManager
    from lightllm.server.pd_io_struct import NodeRole

    async def run() -> None:
        mgr = HttpServerManager.__new__(HttpServerManager)
        mgr.pd_mode = NodeRole.P
        mgr.args = SimpleNamespace(run_mode="prefill", enable_return_routed_experts=False, detail_log=False)
        mgr.output_grammar_compiler = None
        mgr.rl_controller = None
        mgr.is_multinode_tp_master = False
        mgr.is_multinode_tp_slave = False
        mgr.metric_client = MagicMock()
        mgr.req_id_to_out_inf = {}
        mgr._encode = AsyncMock(return_value=[1, 2, 3])
        mgr._check_and_repair_length = AsyncMock(return_value=[1, 2, 3])
        mgr._log_req_header = AsyncMock()
        mgr._unregister_running_request = AsyncMock()

        async def immediate_timeout(coro, timeout=None):
            coro.close()
            raise asyncio.TimeoutError()

        monkeypatch.setattr(asyncio, "wait_for", immediate_timeout)

        sp = SamplingParams()
        sp.init(None)
        sp.group_request_id = 321
        sp.pd_node_resource_wait_timeout_seconds = 10
        ws = AsyncMock()
        pd_event = asyncio.Event()

        gen = mgr.generate(
            prompt="hello",
            sampling_params=sp,
            multimodal_params=MultimodalParams(),
            request=None,
            pd_upload_websocket=ws,
            pd_event=pd_event,
        )
        with pytest.raises(ServerBusyError, match="wait pd_event time out") as exc_info:
            await anext(gen)
        assert exc_info.value.status_code == 429

    asyncio.run(run())


def test_pd_master_missing_node_raises_503_without_retry_spin() -> None:
    from lightllm.server.httpserver_for_pd_master.pd_selector import PDSelectionExtraInfo

    mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    mgr.args = SimpleNamespace(pd_prefill_first=False, max_req_total_len=4096)
    mgr.enable_pd_node_self_request_limit = True
    mgr.pd_node_busy_retry_timeout_seconds = 30.0
    mgr.active_req_ids = set()
    mgr.req_id_to_out_inf = {}
    mgr.pd_node_stats = SimpleNamespace(
        add_dispatched_info=AsyncMock(),
        sub_dispatched_info=AsyncMock(),
    )
    mgr.pd_manager = SimpleNamespace(
        decode_nodes=[],
        selector=SimpleNamespace(selection_lock=asyncio.Lock(), tracks_decode_load=lambda: False),
    )
    select_calls = 0

    async def fake_select(*_args, **_kwargs):
        nonlocal select_calls
        select_calls += 1
        return None, None, PDSelectionExtraInfo()

    mgr.select_p_d_node = fake_select
    mgr.remove_req = AsyncMock()

    async def run() -> None:
        sp = SimpleNamespace(group_request_id=777, max_new_tokens=8, best_of=1, n=1)
        gen = mgr._generate_one(
            prompt="hello",
            origin_sampling_params=sp,
            multimodal_params=MultimodalParams(),
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
            start_time=0.0,
            origin_request_id=777,
            input_token_num=4,
        )
        with pytest.raises(ServerBusyError, match="No p_node or d_node found") as exc_info:
            await anext(gen)
        assert exc_info.value.status_code == 503
        assert select_calls == 1
        assert 777 not in mgr.active_req_ids
        mgr.pd_node_stats.add_dispatched_info.assert_not_awaited()
        mgr.pd_node_stats.sub_dispatched_info.assert_not_awaited()
        mgr.remove_req.assert_awaited_once_with(777)

    asyncio.run(run())


@pytest.mark.parametrize(
    "selector_cls_name, missing_mode",
    [
        ("RandomSelector", "P"),
        ("RandomSelector", "D"),
        ("RoundRobinSelector", "P"),
        ("RoundRobinSelector", "D"),
        ("AdaptiveLoadSelector", "P"),
        ("AdaptiveLoadSelector", "D"),
        ("LoadBalancedCacheAwareSelector", "D"),
    ],
)
def test_pd_manager_select_p_d_node_missing_nodes_raises_503(selector_cls_name: str, missing_mode: str) -> None:
    from lightllm.server.httpserver_for_pd_master import pd_selector as pd_selector_mod
    from lightllm.server.httpserver_for_pd_master.manager import PDManager

    selector_cls = getattr(pd_selector_mod, selector_cls_name)
    pd_manager = PDManager.__new__(PDManager)
    selector = selector_cls.__new__(selector_cls)
    selector.prefill_node_index = 0
    selector.decode_node_index = 0
    pd_manager.selector = selector

    node = SimpleNamespace(run_status=SimpleNamespace(total_token_usage_rate=0.2), client_ip_port="node:8000")
    pd_manager.prefill_nodes = [] if missing_mode == "P" else [node]
    pd_manager.decode_nodes = [] if missing_mode == "D" else [node]
    selector.update_nodes(pd_manager.prefill_nodes, pd_manager.decode_nodes)

    async def run() -> None:
        with pytest.raises(ServerBusyError) as exc_info:
            await pd_manager.select_p_d_node("hello", SamplingParams(), MultimodalParams())
        assert exc_info.value.status_code == 503

    asyncio.run(run())


def test_pd_manager_select_p_d_node_valid_topology_returns_pair() -> None:
    from lightllm.server.httpserver_for_pd_master.manager import PDManager
    from lightllm.server.httpserver_for_pd_master.pd_selector import PDSelectionExtraInfo

    p_node = _pd_node("prefill")
    d_node = _pd_node("decode")
    extra = PDSelectionExtraInfo()
    pd_manager = PDManager.__new__(PDManager)
    pd_manager.prefill_nodes = [p_node]
    pd_manager.decode_nodes = [d_node]
    pd_manager.selector = SimpleNamespace(select_p_d_node=AsyncMock(return_value=(p_node, d_node, extra)))

    async def run() -> None:
        result = await pd_manager.select_p_d_node("hello", SamplingParams(), MultimodalParams())
        assert result == (p_node, d_node, extra)
        pd_manager.selector.select_p_d_node.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize(
    "change, expected_status, expected_msg",
    [
        ("valid", None, None),
        ("D", 503, "No available decode nodes"),
        ("P", 503, "No available prefill nodes"),
        ("both", 503, "No available prefill nodes"),
        ("P-reconnect", 429, "connection changed"),
        ("P-reconnect+D", 503, "No available decode nodes"),
    ],
)
def test_cache_aware_selector_topology_changes_after_await(
    change: str, expected_status: Optional[int], expected_msg: Optional[str]
) -> None:
    from lightllm.server.httpserver_for_pd_master.manager import PDManager
    from lightllm.server.httpserver_for_pd_master.pd_selector import (
        LoadBalancedCacheAwareSelector,
        PDSelectionExtraInfo,
    )

    p_node = _pd_node("prefill")
    d_node = _pd_node("decode")
    d_node.run_status = SimpleNamespace(total_token_usage_rate=0.1)
    pd_manager = PDManager.__new__(PDManager)
    selector = LoadBalancedCacheAwareSelector.__new__(LoadBalancedCacheAwareSelector)
    pd_manager.selector = selector
    pd_manager.prefill_nodes = selector.prefill_nodes = [p_node]
    pd_manager.decode_nodes = selector.decode_nodes = [d_node]
    selector.pd_node_stats = SimpleNamespace(update_dispatched_info=AsyncMock())

    async def select_worker_with_topology_change(_nodes, request_text):
        if change in ("P", "both"):
            pd_manager.prefill_nodes = selector.prefill_nodes = []
        if change in ("D", "both", "P-reconnect+D"):
            pd_manager.decode_nodes = selector.decode_nodes = []
        if change in ("P-reconnect", "P-reconnect+D"):
            pd_manager.prefill_nodes = selector.prefill_nodes = [_pd_node("prefill")]
        return p_node, PDSelectionExtraInfo()

    selector.policy = SimpleNamespace(select_worker=select_worker_with_topology_change)

    async def run() -> None:
        if expected_status is None:
            got_p, got_d, _ = await pd_manager.select_p_d_node("hello", SamplingParams(), MultimodalParams())
            assert got_p is p_node
            assert got_d is d_node
        else:
            with pytest.raises(ServerBusyError, match=expected_msg) as exc_info:
                await pd_manager.select_p_d_node("hello", SamplingParams(), MultimodalParams())
            assert exc_info.value.status_code == expected_status

    asyncio.run(run())


def test_pd_manager_select_decode_node_empty_raises_503() -> None:
    from lightllm.server.httpserver_for_pd_master.manager import PDManager

    pd_manager = PDManager.__new__(PDManager)
    pd_manager.decode_nodes = []
    pd_manager.selector = SimpleNamespace(select_decode_node=AsyncMock())

    async def run() -> None:
        with pytest.raises(ServerBusyError, match="No available decode nodes") as exc_info:
            await pd_manager.select_decode_node("hello", SamplingParams(), MultimodalParams())
        assert exc_info.value.status_code == 503
        pd_manager.selector.select_decode_node.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("decode_mode", ["empty_pool", "returns_none"])
def test_pd_prefill_first_missing_decode_node_raises_503_and_releases_reservation(decode_mode: str) -> None:
    from lightllm.server.httpserver_for_pd_master.manager import PDManager
    from lightllm.server.httpserver_for_pd_master.pd_selector import PDSelectionExtraInfo
    from lightllm.server.pd_io_struct import PdPfPrefillPromptIds

    mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    mgr.args = SimpleNamespace(pd_prefill_first=True, max_req_total_len=4096, pd_node_id=1)
    mgr.enable_pd_node_self_request_limit = True
    mgr.pd_node_busy_retry_timeout_seconds = 30.0
    mgr.disable_pd_cache_high_priority = True
    mgr.pd_cache_high_priority_max_age_seconds = 0.0
    mgr.pd_cache_high_priority_min_prompt_tokens = 0
    mgr.pd_node_resource_wait_timeout_seconds = 10
    mgr.pd_node_continuation_resource_wait_timeout_seconds = 10
    mgr.active_req_ids = set()
    mgr.req_id_to_out_inf = {}
    mgr.id_gen = SimpleNamespace(generate_id=lambda: 901)
    mgr.pd_node_stats = SimpleNamespace(
        add_dispatched_info=AsyncMock(),
        sub_dispatched_info=AsyncMock(),
    )

    p_ws = AsyncMock()
    p_node = _pd_node("prefill", send_bytes=p_ws)
    d_node = _pd_node("decode")

    pd_manager = PDManager.__new__(PDManager)
    pd_manager.prefill_nodes = [p_node]
    pd_manager.decode_nodes = [d_node]
    select_decode_mock = AsyncMock(return_value=None)
    pd_manager.selector = SimpleNamespace(
        selection_lock=asyncio.Lock(),
        tracks_decode_load=lambda: False,
        select_decode_node=select_decode_mock,
    )
    mgr.pd_manager = pd_manager

    select_p_d_calls = 0

    async def fake_select_p_d(*_args, **_kwargs):
        nonlocal select_p_d_calls
        select_p_d_calls += 1
        return p_node, d_node, PDSelectionExtraInfo()

    async def fake_send_bytes(payload: bytes) -> None:
        obj_type, _ = pickle.loads(payload)
        if obj_type == ObjType.PD_PF_PREFILL_REQ:
            if decode_mode == "empty_pool":
                pd_manager.decode_nodes = []
            mgr.record_pf_prefill_prompt_ids(
                PdPfPrefillPromptIds(group_request_id=901, prompt_ids=[1, 2, 3], pd_master_node_id=1)
            )

    p_ws.side_effect = fake_send_bytes
    mgr.select_p_d_node = fake_select_p_d

    async def run() -> None:
        sp = SamplingParams()
        sp.init(None)
        sp.group_request_id = 900
        sp.max_new_tokens = 8
        sp.best_of = 1
        sp.n = 1
        gen = mgr._generate_one(
            prompt="hello",
            origin_sampling_params=sp,
            multimodal_params=MultimodalParams(),
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
            start_time=0.0,
            origin_request_id=900,
            input_token_num=4,
        )
        with pytest.raises(ServerBusyError) as exc_info:
            await anext(gen)
        assert exc_info.value.status_code == 503
        assert select_p_d_calls == 1
        if decode_mode == "empty_pool":
            select_decode_mock.assert_not_awaited()
        else:
            select_decode_mock.assert_awaited_once()
        mgr.pd_node_stats.add_dispatched_info.assert_awaited_once_with(p_node=p_node, chars=5, req_num=1)
        mgr.pd_node_stats.sub_dispatched_info.assert_awaited_once_with(p_node=p_node, chars=5, req_num=1)
        assert 900 not in mgr.active_req_ids
        assert 901 not in mgr.req_id_to_out_inf

    asyncio.run(run())


def test_pd_master_busy_429_still_retries_and_succeeds() -> None:
    mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    mgr.enable_pd_node_self_request_limit = True
    mgr.pd_node_busy_retry_timeout_seconds = 30.0
    attempts = 0

    async def fake_attempt(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ServerBusyError("node busy")
        yield ("ok", {})

    mgr._generate_one_attempt = fake_attempt

    async def run() -> None:
        sp = SimpleNamespace(group_request_id=778, max_new_tokens=8, best_of=1, n=1)
        gen = mgr._generate_one(
            prompt="hello",
            origin_sampling_params=sp,
            multimodal_params=MultimodalParams(),
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
            start_time=0.0,
            origin_request_id=778,
            input_token_num=4,
        )
        results = [item async for item in gen]
        assert results == [("ok", {})]
        assert attempts == 2

    asyncio.run(run())


def test_pd_master_no_replay_after_first_token_on_429() -> None:
    mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    mgr.enable_pd_node_self_request_limit = True
    mgr.pd_node_busy_retry_timeout_seconds = 30.0
    attempts = 0

    async def fake_attempt(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        yield ("first", {})
        raise ServerBusyError("node busy after first token")

    mgr._generate_one_attempt = fake_attempt

    async def run() -> None:
        sp = SimpleNamespace(group_request_id=779, max_new_tokens=8, best_of=1, n=1)
        gen = mgr._generate_one(
            prompt="hello",
            origin_sampling_params=sp,
            multimodal_params=MultimodalParams(),
            request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
            start_time=0.0,
            origin_request_id=779,
            input_token_num=4,
        )
        first = await anext(gen)
        assert first == ("first", {})
        with pytest.raises(ServerBusyError, match="after first token") as exc_info:
            await anext(gen)
        assert exc_info.value.status_code == 429
        assert attempts == 1

    asyncio.run(run())


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses", "/v1/messages"])
@pytest.mark.parametrize("status_code", [429, 503])
def test_server_busy_http_status_passthrough(monkeypatch: pytest.MonkeyPatch, path: str, status_code: int) -> None:
    from fastapi.testclient import TestClient
    from lightllm.server import api_anthropic, api_http, api_responses

    monkeypatch.setattr(api_http.g_objs, "metric_client", MagicMock())
    monkeypatch.setattr(
        api_http,
        "get_env_start_args",
        lambda: SimpleNamespace(run_mode="pd_master", model_name="test-model"),
    )

    async def raise_busy(*_args, **_kwargs):
        raise ServerBusyError("pd busy", status_code=status_code)

    if path == "/v1/chat/completions":
        monkeypatch.setattr(api_http, "chat_completions_impl", raise_busy)
        body = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
    elif path == "/v1/responses":
        monkeypatch.setattr(api_responses, "responses_impl", raise_busy)
        body = {"model": "test-model", "input": "hi"}
    else:
        monkeypatch.setattr(api_anthropic, "anthropic_messages_impl", raise_busy)
        body = {"model": "test-model", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}

    response = TestClient(api_http.app).post(path, json=body)
    assert response.status_code == status_code
    payload = response.json()
    if path == "/v1/messages":
        assert payload["type"] == "error"
        assert payload["error"]["type"] == ("rate_limit_error" if status_code == 429 else "api_error")
    else:
        assert payload["error"]["code"] == status_code
        assert payload["error"]["type"] == ("RateLimitError" if status_code == 429 else "InternalServerError")
