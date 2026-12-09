import asyncio
import pickle
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver.pd_loop import _pd_process_generate
from lightllm.server.httpserver_for_pd_master.manager import (
    HttpServerManagerForPDMaster,
    ReqStatus,
)
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import ObjType, PDDecodeNodeInfo, PD_Client_Obj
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
                decode_info = PDDecodeNodeInfo(
                    decode_node_id=1,
                    pd_master_node_id=1,
                    agent_name="decode-agent",
                    agent_metadata=b"meta",
                    num_pages=1,
                    page_reg_desc=pickle.dumps({"memory": b"desc", "pd_page_kind_payload_bytes": {"kv": 16}}),
                    request_id=123,
                    ready_kv_len=0,
                )
                event.upkv_status = SimpleNamespace(pd_kv_trans_params=pickle.dumps(decode_info))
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
            # Enqueue the post-first-token Decode terminal status after "first" is yielded,
            # matching pd_normal_master.py's post-first-token error/abort passthrough path.
            status = manager.req_id_to_out_inf[123]
            status.out_token_info_list.append(
                (
                    123,
                    "terminal",
                    {"count_output_tokens": output_index, "node_mode": "decode"},
                    FinishStatus(terminal_status),
                )
            )
            status.event.set()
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


def test_safe_stream_wrapper_formats_errors_as_sse_when_early_headers_enabled(monkeypatch):
    from lightllm.server import api_openai
    from lightllm.utils.error_utils import GenerationError, ServerBusyError

    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: SimpleNamespace(disable_delay_response_start=True))

    async def collect_error(exc):
        async def failing_gen():
            if False:
                yield ""
            raise exc

        return [chunk async for chunk in api_openai._safe_stream_wrapper(failing_gen())]

    for exc, expected_type in [
        (InvalidRequestError("bad req"), "invalid_request_error"),
        (ValueError("bad val"), "invalid_request_error"),
        (GenerationError("gen err"), "server_error"),
        (ServerBusyError("busy"), "server_error"),
    ]:
        chunks = asyncio.run(collect_error(exc))
        assert len(chunks) == 2
        assert expected_type in chunks[0]
        assert chunks[1] == "data: [DONE]\n\n"


def test_build_multimodal_params_file_url_policy(monkeypatch, tmp_path):
    from lightllm.server.api_models import ChatCompletionRequest
    from lightllm.server.api_openai import _build_multimodal_params

    img_file = tmp_path / "img.png"
    img_file.write_bytes(b"pngbytes")
    outside = tmp_path.parent / "outside.png"

    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"file://{img_file}"}}]}],
    )
    monkeypatch.delenv("LIGHTLLM_ALLOWED_LOCAL_MEDIA_PATH", raising=False)
    with pytest.raises(ValueError, match="HTTP\\(S\\) URL or a base64 image data URL"):
        _build_multimodal_params(req)

    monkeypatch.setenv("LIGHTLLM_ALLOWED_LOCAL_MEDIA_PATH", str(tmp_path))
    req_outside = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"file://{outside}"}}]}],
    )
    with pytest.raises(ValueError, match="outside"):
        _build_multimodal_params(req_outside)

    mm = _build_multimodal_params(req)
    assert len(mm.images) == 1
    assert mm.images[0]._type == "file"
    assert mm.images[0]._data == str(img_file.resolve())


def test_pd_master_abort_completes_under_cancelled_anyio_and_task_cancel():
    import anyio
    from types import SimpleNamespace
    from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
    from lightllm.server.pd_io_struct import ObjType
    from lightllm.utils.pd_wire_codec import pd_wire_loads

    sent = []

    class _FakeWs:
        def __init__(self, role):
            self.role = role

        async def send_bytes(self, data):
            await asyncio.sleep(0.01)
            sent.append((self.role, pd_wire_loads(data)))

    mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    mgr.req_id_to_out_inf = {
        777: SimpleNamespace(p_websocket=_FakeWs("prefill"), d_websocket=_FakeWs("decode")),
        888: SimpleNamespace(p_websocket=_FakeWs("prefill"), d_websocket=_FakeWs("decode")),
    }

    async def run():
        with anyio.CancelScope() as scope:
            scope.cancel()
            await mgr.abort(777)

        task = asyncio.create_task(mgr.abort(888))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        pending = list(getattr(mgr, "_pending_bg_tasks", ()))
        if pending:
            await asyncio.gather(*pending)

    asyncio.run(run())
    assert sent == [
        ("prefill", (ObjType.ABORT, 777)),
        ("decode", (ObjType.ABORT, 777)),
        ("prefill", (ObjType.ABORT, 888)),
        ("decode", (ObjType.ABORT, 888)),
    ]


def test_pd_master_generate_cancel_during_add_dispatched_info_preserves_sibling_load():
    from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
    from lightllm.server.httpserver_for_pd_master.pd_selector import PDSelectionExtraInfo

    p_node = SimpleNamespace(connection_key="p0", dispatched_long_req_num=0, sub_connections={})
    d_node = SimpleNamespace(connection_key="d0", dispatched_long_req_num=0, sub_connections={})

    # Active sibling request already owns 500 chars on p0 and 200 tokens on d0.
    loads = {"p0": [500, 1], "d0": [200, 1]}
    add_started = asyncio.Event()
    allow_add_finish = asyncio.Event()

    class _Stats:
        async def add_dispatched_info(self, p_node, chars, req_num):
            add_started.set()
            await allow_add_finish.wait()
            if p_node.connection_key == "d0":
                raise RuntimeError("decode stats RPC failed")
            loads[p_node.connection_key][0] += chars
            loads[p_node.connection_key][1] += req_num

        async def sub_dispatched_info(self, p_node, chars, req_num):
            loads[p_node.connection_key][0] -= chars
            loads[p_node.connection_key][1] -= req_num

    mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    mgr.args = SimpleNamespace(pd_prefill_first=False, max_req_total_len=4096)
    mgr.id_gen = SimpleNamespace(generate_id=lambda: 901)
    mgr.active_req_ids = set()
    mgr.req_id_to_out_inf = {}
    mgr.pd_node_stats = _Stats()
    mgr.pd_manager = SimpleNamespace(
        decode_nodes=[d_node, SimpleNamespace(connection_key="d1")],
        selector=SimpleNamespace(
            selection_lock=asyncio.Lock(),
            tracks_decode_load=lambda: True,
        ),
    )

    async def fake_select(*_args, **_kwargs):
        return p_node, d_node, PDSelectionExtraInfo(effective_prefill_load_chars=120, is_long_prefill=True)

    mgr.select_p_d_node = fake_select
    mgr.abort = MagicMock(side_effect=lambda *a, **kw: asyncio.sleep(0))
    mgr.remove_req = MagicMock(side_effect=lambda *a, **kw: asyncio.sleep(0))

    async def run():
        sp = SimpleNamespace(
            group_request_id=901,
            max_new_tokens=8,
            best_of=1,
            n=1,
            clone=lambda: SimpleNamespace(group_request_id=901, max_new_tokens=8, best_of=1, n=1),
        )
        gen = mgr._generate_one_attempt(
            prompt="hello world",
            origin_sampling_params=sp,
            multimodal_params=MultimodalParams(),
            request=None,
            start_time=0.0,
            origin_request_id=901,
            input_token_num=30,
        )

        async def consume():
            async for _ in gen:
                pass

        task = asyncio.create_task(consume())
        await add_started.wait()
        task.cancel()
        await asyncio.sleep(0)
        allow_add_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        pending = list(getattr(mgr, "_pending_bg_tasks", ()))
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    asyncio.run(run())
    # Prefill add committed and was subtracted; decode add failed so sibling decode load was NOT subtracted.
    assert loads == {"p0": [500, 1], "d0": [200, 1]}
    assert p_node.dispatched_long_req_num == 0
