"""Existing PD WebSocket registration and message-forwarding behavior."""

import asyncio
import json
import pickle
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from lightllm.server import api_http, api_http_pd
from lightllm.utils.websocket_utils import PD_WEBSOCKET_WRITE_LIMIT


def _websocket(**overrides):
    values = dict(
        accept=AsyncMock(),
        close=AsyncMock(),
        client=("pd", 18000),
        receive_text=AsyncMock(return_value=json.dumps({"node_id": 1, "mode": "prefill"})),
        receive_bytes=AsyncMock(),
        send_bytes=AsyncMock(),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _manager(monkeypatch, *, lag=None, **overrides):
    values = dict(
        register_pd=AsyncMock(),
        remove_pd=AsyncMock(),
        put_to_handle_queue=AsyncMock(),
        args=SimpleNamespace(pd_node_id=100),
        update_req_status=AsyncMock(),
    )
    values.update(overrides)
    manager = SimpleNamespace(**values)
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(httpserver_manager=manager, pd_heartbeat_lag=lag))
    return manager


def test_rejected_registration_does_not_remove_an_existing_connection(monkeypatch):
    manager = _manager(monkeypatch, register_pd=AsyncMock(side_effect=ValueError("wrong model parameters")))
    websocket = _websocket()
    with pytest.raises(ValueError, match="wrong model parameters"):
        asyncio.run(api_http_pd.register_and_keep_alive(websocket))
    manager.remove_pd.assert_not_awaited()


def test_heartbeat_wait_is_bounded(monkeypatch):
    async def run():
        original_wait_for = asyncio.wait_for
        original_fail_after = api_http_pd.fail_after
        timeouts = []

        async def wait_forever():
            await asyncio.Event().wait()

        def short_heartbeat_wait(timeout):
            timeouts.append(timeout)
            return original_fail_after(0.01)

        manager = _manager(monkeypatch)
        monkeypatch.setattr(api_http_pd, "fail_after", short_heartbeat_wait)
        websocket = _websocket(receive_bytes=wait_forever)
        await original_wait_for(api_http_pd.register_and_keep_alive(websocket), timeout=1)
        assert timeouts == [30]
        assert websocket.close.await_args.kwargs["code"] == 1011
        manager.remove_pd.assert_awaited_once()

    asyncio.run(run())


def test_kv_status_on_pd_report_updates_the_request(monkeypatch):
    from fastapi import WebSocketDisconnect
    from lightllm.server.pd_io_struct import ObjType, PDDecodeNodeInfo, PDUpKVStatus

    info = PDDecodeNodeInfo(2, 100, "decode", b"meta", 1, pickle.dumps({"memory": b"p"}), 8, 0)
    status = PDUpKVStatus(8, 100, pickle.dumps(info))
    manager = _manager(monkeypatch)
    websocket = _websocket(
        receive_bytes=AsyncMock(
            side_effect=[pickle.dumps((ObjType.PD_UPLOAD_KV_STATUS, status)), WebSocketDisconnect()]
        )
    )
    asyncio.run(api_http_pd.receive_pd_report(websocket))
    manager.update_req_status.assert_awaited_once_with(status)
    manager.register_pd.assert_not_awaited()
    manager.put_to_handle_queue.assert_not_awaited()


def test_generate_error_on_pd_report_enters_the_handle_queue(monkeypatch):
    from fastapi import WebSocketDisconnect
    from lightllm.server.pd_io_struct import ObjType

    notice = (ObjType.PD_UPLOAD_GENERATE_ERROR, 9, "ValueError: shm gone")
    manager = _manager(monkeypatch)
    websocket = _websocket(receive_bytes=AsyncMock(side_effect=[pickle.dumps(notice), WebSocketDisconnect()]))
    asyncio.run(api_http_pd.receive_pd_report(websocket))
    manager.put_to_handle_queue.assert_awaited_once_with(obj=notice)
    manager.update_req_status.assert_not_awaited()
    manager.register_pd.assert_not_awaited()


def test_kv_status_is_forwarded_on_the_register_connection(monkeypatch):
    from fastapi import WebSocketDisconnect
    from lightllm.server.pd_io_struct import ObjType, PDDecodeNodeInfo, PDUpKVStatus

    info = PDDecodeNodeInfo(2, 100, "decode", b"meta", 1, pickle.dumps({"memory": b"p"}), 8, 0)
    status = PDUpKVStatus(8, 100, pickle.dumps(info))
    manager = _manager(monkeypatch)
    websocket = _websocket(
        receive_bytes=AsyncMock(
            side_effect=[pickle.dumps((ObjType.PD_UPLOAD_KV_STATUS, status)), WebSocketDisconnect()]
        )
    )
    asyncio.run(api_http_pd.register_and_keep_alive(websocket))
    manager.put_to_handle_queue.assert_awaited_once_with((ObjType.PD_UPLOAD_KV_STATUS, status))
    websocket.send_bytes.assert_not_awaited()


def test_config_registration_uses_pd_write_buffer_limits(monkeypatch):
    from lightllm.server.httpserver_for_pd_master import register_loop
    from lightllm.server.pd_io_struct import PD_Master_Obj

    websocket = SimpleNamespace(send=AsyncMock(), transport=SimpleNamespace(get_extra_info=lambda _key: MagicMock()))

    @asynccontextmanager
    async def connect(uri, **kwargs):
        assert uri == "ws://config:9000/pd_master_register"
        assert kwargs["write_limit"] == PD_WEBSOCKET_WRITE_LIMIT
        assert kwargs["compression"] is None
        yield websocket

    monkeypatch.setattr(register_loop.websockets, "connect", connect)
    monkeypatch.setattr(register_loop, "get_shm_port_args", lambda: SimpleNamespace(config_server_port=9000, port=8000))
    monkeypatch.setattr(register_loop.asyncio, "sleep", AsyncMock(side_effect=asyncio.CancelledError))
    manager = SimpleNamespace(args=SimpleNamespace(host="master", config_server_host="config", pd_node_id=100))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(register_loop.register_loop(manager))
    assert pickle.loads(websocket.send.await_args_list[0].args[0]) == PD_Master_Obj(100, "master:8000")
    assert websocket.send.await_args_list[1].args[0] == "heartbeat"


def test_lag_sampler_handles_either_deadline_callback_order():
    from lightllm.server.pd_heartbeat import PDHeartbeatLag

    loop = Mock()
    loop.time.return_value = 100.0
    monitor = PDHeartbeatLag(loop)
    loop.time.return_value = 120.0
    assert monitor.stalled_during(100.0)
    monitor._tick()
    assert monitor.stalled_during(100.0)
    assert not monitor.stalled_during(112.0)  # Only eight seconds overlapped.
    assert not monitor.stalled_during(121.0)  # Historical gap.
    monitor.close()
    loop.call_later.return_value.cancel.assert_called_once()


def test_stall_recovers_queued_frame_without_unregistering_first(monkeypatch):
    from fastapi import WebSocketDisconnect
    from lightllm.server.pd_heartbeat import PDHeartbeatLag

    async def run():
        monkeypatch.setattr(api_http_pd, "_PD_READ_TIMEOUT", 0.03)
        monkeypatch.setattr(PDHeartbeatLag, "SAMPLE_SECONDS", 0.002)
        monkeypatch.setattr(PDHeartbeatLag, "STALL_SECONDS", 0.02)
        lag = PDHeartbeatLag(asyncio.get_running_loop())
        manager = _manager(monkeypatch, lag=lag)
        frames = iter(["stall", "frame", "disconnect"])

        async def receive():
            frame = next(frames)
            if frame == "stall":
                time.sleep(0.06)  # Block just this test's event loop beyond the deadline.
                await asyncio.Event().wait()
            if frame == "frame":
                manager.remove_pd.assert_not_awaited()
                return pickle.dumps(("test-payload",))
            raise WebSocketDisconnect()

        ws = _websocket(receive_bytes=receive)
        try:
            await asyncio.wait_for(api_http_pd.register_and_keep_alive(ws), timeout=1)
        finally:
            lag.close()
        ws.close.assert_not_awaited()
        manager.put_to_handle_queue.assert_awaited_once_with(("test-payload",))
        manager.remove_pd.assert_awaited_once()

    asyncio.run(run())


def test_retry_is_bounded_even_if_master_is_still_slow(monkeypatch):
    async def run():
        lag = Mock()
        lag.stalled_during.return_value = True
        manager = _manager(monkeypatch, lag=lag)
        monkeypatch.setattr(api_http_pd, "_PD_READ_TIMEOUT", 0.01)
        receive = AsyncMock(side_effect=asyncio.Event().wait)
        ws = _websocket(receive_bytes=receive)
        await asyncio.wait_for(api_http_pd.register_and_keep_alive(ws), timeout=1)
        assert receive.await_count == 2
        lag.stalled_during.assert_called_once()
        ws.close.assert_awaited_once_with(code=1011, reason="PD heartbeat timed out")
        manager.remove_pd.assert_awaited_once()

    asyncio.run(run())


def test_normal_frames_do_not_consult_lag_and_cancellation_propagates(monkeypatch):
    from lightllm.server.pd_io_struct import ObjType

    async def run():
        lag = Mock()
        manager = _manager(monkeypatch, lag=lag)
        frames = [("payload",), (ObjType.HEARTBEAT,)]
        waiting = asyncio.Event()

        async def receive():
            if frames:
                return pickle.dumps(frames.pop(0))
            waiting.set()
            await asyncio.Event().wait()

        ws = _websocket(receive_bytes=receive)
        task = asyncio.create_task(api_http_pd.register_and_keep_alive(ws))
        await asyncio.wait_for(waiting.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        lag.stalled_during.assert_not_called()
        manager.put_to_handle_queue.assert_awaited_once_with(("payload",))
        manager.remove_pd.assert_awaited_once()
        ws.close.assert_not_awaited()

    asyncio.run(run())
