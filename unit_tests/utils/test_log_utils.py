import logging

import pytest

from lightllm.utils import log_utils


def _format_message(message: str) -> str:
    formatter = log_utils.NewLineFormatter("%(node_role)s%(message)s")
    record = logging.LogRecord("test", logging.INFO, __file__, 1, message, (), None)
    return formatter.format(record)


@pytest.mark.parametrize(
    ("run_mode", "expected_marker"),
    [
        ("prefill", "P"),
        ("decode", "D"),
        ("normal", ""),
        ("pd_master", ""),
    ],
)
def test_log_node_role_marker_is_limited_to_pd_workers(monkeypatch, run_mode, expected_marker):
    monkeypatch.delenv("LIGHTLLM_LOG_NODE_ROLE", raising=False)
    monkeypatch.setattr(log_utils, "_LOG_NODE_ROLE", "")

    log_utils.set_log_node_role(run_mode)

    formatted_marker = f"[{expected_marker}] " if expected_marker else ""
    assert _format_message("ready") == f"{formatted_marker}ready"
    if expected_marker:
        assert log_utils.os.environ["LIGHTLLM_LOG_NODE_ROLE"] == expected_marker
    else:
        assert "LIGHTLLM_LOG_NODE_ROLE" not in log_utils.os.environ


def test_log_node_role_marker_is_applied_to_every_line(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_LOG_NODE_ROLE", raising=False)
    monkeypatch.setattr(log_utils, "_LOG_NODE_ROLE", "")
    log_utils.set_log_node_role("prefill")

    assert _format_message("first\nsecond") == "[P] first\r\n[P] second"


def test_log_node_tag_is_formatted_and_propagated(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_LOG_NODE_ROLE", raising=False)
    monkeypatch.delenv("LIGHTLLM_LOG_NODE_TAG", raising=False)
    monkeypatch.setattr(log_utils, "_LOG_NODE_ROLE", "")
    monkeypatch.setattr(log_utils, "_LOG_NODE_TAG", "")

    log_utils.set_log_node_role("decode")
    log_utils.set_log_node_tag("172.20.14.144:8231")

    formatter = log_utils.NewLineFormatter("%(node_role)s%(node_tag)s%(message)s")
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "line1\nline2", (), None)
    assert formatter.format(record) == "[D] [172.20.14.144:8231] line1\r\n[D] [172.20.14.144:8231] line2"
    assert log_utils.os.environ["LIGHTLLM_LOG_NODE_TAG"] == "172.20.14.144:8231"

    log_utils.set_log_node_tag(None)
    assert "LIGHTLLM_LOG_NODE_TAG" not in log_utils.os.environ


def test_log_throttle_counts_suppressed_and_resets():
    throttle = log_utils.LogThrottle(interval_sec=30.0)

    assert throttle.allow(("ep", "err"), now=100.0) == (True, 0)
    assert throttle.allow(("ep", "err"), now=105.0) == (False, 0)
    assert throttle.allow(("ep", "err"), now=120.0) == (False, 0)
    assert throttle.allow(("ep", "err"), now=130.0) == (True, 2)

    throttle.reset_prefix("ep")
    assert throttle.allow(("ep", "err"), now=131.0) == (True, 0)


def test_format_pd_regist_summary_omits_full_start_args():
    from lightllm.server.pd_io_struct import format_pd_regist_summary

    payload = {
        "node_id": 123456,
        "client_ip_port": "172.20.14.144:8231",
        "mode": "decode",
        "connection_id": "92ec482c5dd14580bfec28b6801b99d7",
        "start_args": {
            "tp": 16,
            "dp": 16,
            "nnodes": 2,
            "node_rank": 1,
            "very_long_unused_key": "x" * 4096,
        },
    }
    summary = format_pd_regist_summary(payload)
    assert "mode=decode" in summary
    assert "client=172.20.14.144:8231" in summary
    assert "node_id=123456" in summary
    assert "conn=92ec482c" in summary
    assert "tp=16 dp=16 nnodes=2 node_rank=1" in summary
    assert "very_long_unused_key" not in summary


def test_pd_manager_not_ready_warning_is_throttled_and_logs_state_changes(monkeypatch):
    from types import SimpleNamespace
    from lightllm.server.httpserver_for_pd_master import manager as pd_master_manager

    pm = pd_master_manager.PDManager.__new__(pd_master_manager.PDManager)
    pm.args = SimpleNamespace(pd_master_mode="3p4d")
    pm.prefill_nodes = []
    pm.decode_nodes = [SimpleNamespace(client_ip_port="10.0.0.1:8231")]

    warnings = []
    infos = []
    monkeypatch.setattr(pd_master_manager.logger, "warning", lambda msg, *a, **kw: warnings.append(msg % a if a else str(msg)))
    monkeypatch.setattr(pd_master_manager.logger, "info", lambda msg, *a, **kw: infos.append(msg % a if a else str(msg)))

    assert pm.is_pd_nodes_ready() is False
    assert pm.is_pd_nodes_ready() is False
    assert pm.is_pd_nodes_ready() is False
    assert len([m for m in warnings if "PD nodes are not ready" in m]) == 1

    # Changing node counts logs immediately.
    pm.prefill_nodes.append(SimpleNamespace(client_ip_port="10.0.0.2:8129"))
    assert pm.is_pd_nodes_ready() is False
    assert len([m for m in warnings if "PD nodes are not ready" in m]) == 2

    # Reaching expected topology logs a single ready transition.
    pm.prefill_nodes.extend(
        [SimpleNamespace(client_ip_port="10.0.0.3:8129"), SimpleNamespace(client_ip_port="10.0.0.4:8129")]
    )
    pm.decode_nodes.extend([SimpleNamespace(client_ip_port=f"10.0.0.{i}:8231") for i in range(5, 8)])
    assert pm.is_pd_nodes_ready() is True
    assert len([m for m in infos if "PD nodes are ready" in m]) == 1


def test_access_log_middleware_throttles_probe_503_and_preserves_exceptions(monkeypatch):
    import asyncio
    from lightllm.server import api_http

    async def probe_503_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 503, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def crashing_probe_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 503, "headers": []})
        raise RuntimeError("boom")

    errors = []
    monkeypatch.setattr(api_http.logger, "error", lambda msg, *a, **kw: errors.append(msg % a if a else str(msg)))

    mw = api_http._AccessLogMiddleware(probe_503_app)
    scope = {"type": "http", "method": "GET", "path": "/health"}

    async def noop_receive():
        return {"type": "http.request", "body": b""}

    async def noop_send(msg):
        pass

    asyncio.run(mw(scope, noop_receive, noop_send))
    asyncio.run(mw(scope, noop_receive, noop_send))
    asyncio.run(mw(scope, noop_receive, noop_send))
    assert len([m for m in errors if "/health 503" in m]) == 1

    # Non-probe 500s are not throttled.
    api_scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
    asyncio.run(mw(api_scope, noop_receive, noop_send))
    asyncio.run(mw(api_scope, noop_receive, noop_send))
    assert len([m for m in errors if "/v1/chat/completions 503" in m]) == 2

    # Exceptions raised inside app must not be swallowed when probe logging is throttled.
    mw_crash = api_http._AccessLogMiddleware(crashing_probe_app)
    mw_crash._probe_error_throttle.allow(("GET", "/health", 503))
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(mw_crash(scope, noop_receive, noop_send))


def test_nixl_agent_name_includes_host_ip_when_provided():
    from lightllm.server.router.model_infer.mode_backend.pd.nixl_kv_transporter import NixlKVTransporter

    t_plain = NixlKVTransporter.__new__(NixlKVTransporter)
    t_plain.node_id = 42
    t_plain.tp_idx = 3
    assert t_plain.agent_name == "42_3"

    t_with_host = NixlKVTransporter.__new__(NixlKVTransporter)
    t_with_host.node_id = 42
    t_with_host.tp_idx = 3
    t_with_host.host_ip = "172.20.14.73"
    assert t_with_host.agent_name == "172.20.14.73_42_3"


def test_pd_loop_summarize_master_objs_compacts_large_worker_maps():
    from lightllm.server.httpserver.pd_loop import _summarize_master_objs
    from lightllm.server.pd_io_struct import PD_Master_Obj

    objs = {30000 + i: PD_Master_Obj(node_id=30000 + i, host_ip_port=f"pd-master:{30000 + i}") for i in range(24)}
    summary = _summarize_master_objs(objs)
    assert "count=24" in summary
    assert "pd-master:30000" in summary
    assert "pd-master:30023" in summary
    assert "..." in summary
    assert len(summary) < 160
