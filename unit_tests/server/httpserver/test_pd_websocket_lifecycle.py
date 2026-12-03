"""Existing PD WebSocket registration and message-forwarding behavior."""

import asyncio
import json
import pickle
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
        headers={"authorization": "Bearer test-pd-secret"},
        client=("pd", 18000),
        receive_text=AsyncMock(return_value=json.dumps({"node_id": 1, "mode": "prefill"})),
        receive_bytes=AsyncMock(),
        send_bytes=AsyncMock(),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _manager(monkeypatch, **overrides):
    monkeypatch.setenv("LIGHTLLM_PD_REGISTER_TOKEN", "test-pd-secret")
    values = dict(
        register_pd=AsyncMock(),
        remove_pd=AsyncMock(),
        put_to_handle_queue=AsyncMock(),
        args=SimpleNamespace(pd_node_id=100),
        update_req_status=AsyncMock(),
    )
    values.update(overrides)
    manager = SimpleNamespace(**values)
    monitor = api_http_pd.PDHeartbeatMonitor()
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(httpserver_manager=manager, pd_heartbeat_monitor=monitor))
    return manager


@pytest.mark.parametrize("payload", [None, "{invalid json"])
def test_rejected_registration_does_not_remove_an_existing_connection(monkeypatch, payload):
    manager = _manager(monkeypatch, register_pd=AsyncMock(side_effect=ValueError("wrong model parameters")))
    websocket = _websocket()
    if payload is not None:
        websocket.receive_text.return_value = payload
    asyncio.run(api_http_pd.register_and_keep_alive(websocket))
    websocket.close.assert_awaited_once()
    manager.remove_pd.assert_not_awaited()


@pytest.mark.parametrize(
    "token, header",
    [
        ("test-pd-secret", None),
        ("test-pd-secret", "Bearer wrong"),
        (None, "Bearer test-pd-secret"),
        ("", "Bearer "),
        ("   ", "Bearer    "),
        ("caf\u00e9", "Bearer caf\u00e9"),
    ],
)
def test_registration_authentication_precedes_accept_and_frames(monkeypatch, token, header):
    manager = _manager(monkeypatch)
    if token is None:
        monkeypatch.delenv("LIGHTLLM_PD_REGISTER_TOKEN")
    else:
        monkeypatch.setenv("LIGHTLLM_PD_REGISTER_TOKEN", token)
    websocket = _websocket(headers={} if header is None else {"authorization": header})
    loads = AsyncMock()
    monkeypatch.setattr(api_http_pd.pickle, "loads", loads)
    asyncio.run(api_http_pd.register_and_keep_alive(websocket))
    websocket.close.assert_awaited_once_with(code=1008, reason="PD registration unauthorized")
    websocket.accept.assert_not_awaited()
    websocket.receive_text.assert_not_awaited()
    websocket.receive_bytes.assert_not_awaited()
    manager.register_pd.assert_not_awaited()
    manager.remove_pd.assert_not_awaited()
    manager.put_to_handle_queue.assert_not_awaited()
    loads.assert_not_called()


def test_heartbeat_wait_is_bounded(monkeypatch):
    async def run():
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
        await asyncio.wait_for(api_http_pd.register_and_keep_alive(websocket), timeout=1)
        websocket.accept.assert_awaited_once()
        manager.register_pd.assert_awaited_once()
        assert timeouts == [30]
        assert websocket.close.await_args.kwargs["code"] == 1011
        manager.remove_pd.assert_awaited_once()

    asyncio.run(run())


def test_kv_status_on_pd_report_updates_the_request(monkeypatch):
    from fastapi import WebSocketDisconnect
    from lightllm.server.pd_io_struct import ObjType, PDUpKVStatus

    status = PDUpKVStatus(8, 100, b"metadata")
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
    from lightllm.server.pd_io_struct import ObjType, PDUpKVStatus

    status = PDUpKVStatus(8, 100, b"metadata")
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


def test_local_lag_only_extends_the_pending_read_once(monkeypatch):
    manager = _manager(monkeypatch)
    monitor = api_http.g_objs.pd_heartbeat_monitor
    monkeypatch.setattr(monitor, "stalled_since", Mock(return_value=True))
    websocket = _websocket(receive_bytes=AsyncMock(side_effect=[TimeoutError(), TimeoutError()]))

    asyncio.run(api_http_pd.register_and_keep_alive(websocket))
    assert websocket.receive_bytes.await_count == 2
    websocket.close.assert_awaited_once_with(code=1011, reason="PD heartbeat timed out")
    manager.remove_pd.assert_awaited_once()


def test_frame_after_local_lag_is_delivered_once(monkeypatch):
    from fastapi import WebSocketDisconnect

    manager = _manager(monkeypatch)
    monitor = api_http.g_objs.pd_heartbeat_monitor
    monkeypatch.setattr(monitor, "stalled_since", Mock(return_value=True))
    frame = ("test frame", 1)
    websocket = _websocket(
        receive_bytes=AsyncMock(side_effect=[TimeoutError(), pickle.dumps(frame), WebSocketDisconnect()])
    )

    asyncio.run(api_http_pd.register_and_keep_alive(websocket))
    manager.put_to_handle_queue.assert_awaited_once_with(frame)
    websocket.close.assert_not_awaited()
    manager.remove_pd.assert_awaited_once()


def test_stall_detection_handles_sampler_and_timeout_in_either_order(monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(api_http_pd, "time", SimpleNamespace(monotonic=clock))
    monitor = api_http_pd.PDHeartbeatMonitor()
    clock.return_value = 35.0
    assert monitor.stalled_since(10.0)
    assert not monitor.stalled_since(34.0)

    async def sample(_):
        if monitor.last_sample == 35.0:
            raise asyncio.CancelledError

    monkeypatch.setattr(api_http_pd.asyncio, "sleep", sample)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(monitor.run())
    assert monitor.stalled_since(10.0)
    assert not monitor.stalled_since(35.0)


def test_cancelled_registration_is_removed_without_closing_as_stale(monkeypatch):
    manager = _manager(monkeypatch)
    websocket = _websocket(receive_bytes=AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(api_http_pd.register_and_keep_alive(websocket))
    websocket.close.assert_not_awaited()
    manager.remove_pd.assert_awaited_once()
