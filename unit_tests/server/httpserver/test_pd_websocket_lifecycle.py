"""Existing PD WebSocket registration and message-forwarding behavior."""

import asyncio
import json
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lightllm.server import api_http, api_http_pd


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


def _manager(monkeypatch, **overrides):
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


def test_rejected_registration_does_not_remove_an_existing_connection(monkeypatch):
    manager = _manager(
        monkeypatch,
        register_pd=AsyncMock(side_effect=ValueError("wrong model parameters")),
    )
    websocket = _websocket()
    with pytest.raises(ValueError, match="wrong model parameters"):
        asyncio.run(api_http_pd.register_and_keep_alive(websocket))
    manager.remove_pd.assert_not_awaited()


def test_heartbeat_wait_is_bounded(monkeypatch):
    async def run():
        original_wait_for = asyncio.wait_for
        original_fail_after = api_http_pd.fail_after
        timeouts = []
        from anyio import fail_after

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


def test_kv_status_is_forwarded_without_registration_or_reply(monkeypatch):
    from fastapi import WebSocketDisconnect
    from lightllm.server.pd_io_struct import PDUpKVStatus

    status = PDUpKVStatus(8, 100, b"metadata")
    manager = _manager(monkeypatch)
    websocket = _websocket(receive_bytes=AsyncMock(side_effect=[pickle.dumps(status), WebSocketDisconnect()]))
    asyncio.run(api_http_pd.kv_move_status(websocket))
    manager.update_req_status.assert_awaited_once_with(status)
    websocket.send_bytes.assert_not_awaited()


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
