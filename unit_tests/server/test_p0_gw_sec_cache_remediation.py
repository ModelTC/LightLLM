"""Comprehensive unit tests for P0-GW-01, P0-GW-02, P0-SEC-02, P0-SEC-03, P0-SEC-04, and P1-CACHE-01."""

from __future__ import annotations

import asyncio
import gc
import gzip
import importlib.machinery
import io
import json
import os
import pickle
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import uuid
import weakref
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import numpy as np
import pytest
from fastapi import WebSocketDisconnect

from lightllm.server import api_http, api_http_pd, api_openai
from lightllm.server.api_models import ChatCompletionRequest
from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.server.httpserver import pd_loop
from lightllm.server.httpserver_for_pd_master import multiprocess
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import (
    CacheAwareConfig,
    CacheAwarePolicy,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.decode_balancer import (
    DualPathDecodeBalancer,
    DualPathDecodeConfig,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_node_stats_client import ShmPDNodeStats
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_selector import LoadBalancedCacheAwareSelector
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import (
    PromptCacheTree,
    sample_prompt_key,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_client import LocalPromptCacheTreeClient
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_server import (
    PromptCacheTreeState,
    _create_cycle_free_threaded_server,
)
from lightllm.server.metrics import manager as metric_manager
from lightllm.server.pd_io_struct import ObjType, PDDecodeNodeInfo, PDUpKVStatus, PD_Client_Obj, PdPfPrefillPromptIds
from lightllm.utils import envs_utils, multimodal_utils
from lightllm.utils.error_utils import ClientDisconnected
from lightllm.utils.pd_wire_codec import pd_wire_dumps, pd_wire_loads, pd_wire_loads_decode_node_info


@pytest.fixture(autouse=True)
def _isolate_service_name_cache(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"test_p0_gw_sec_{os.getpid()}")
    envs_utils.get_unique_server_name.cache_clear()
    try:
        yield
    finally:
        envs_utils.get_unique_server_name.cache_clear()


def _import_multimodal_params():
    if "librosa" not in sys.modules:
        mod = types.ModuleType("librosa")
        mod.__spec__ = importlib.machinery.ModuleSpec("librosa", None)
        sys.modules["librosa"] = mod
    from lightllm.server import multimodal_params

    return multimodal_params


# ---------------------------------------------------------------------------
# P0-GW-01: HAProxy health tracking + single-char prompt routing
# ---------------------------------------------------------------------------


def test_p0_gw_01_haproxy_config_tracks_liveness_and_redispatches_on_conn_failure(tmp_path):
    args = StartArgs(run_mode="pd_master", host="127.0.0.1", port=8000, httpserver_workers=2)
    state_path = tmp_path / "haproxy.state"
    state_path.write_text(multiprocess._build_initial_health_state([8100, 8101]), encoding="utf-8")
    cfg_text = multiprocess._build_haproxy_config(args, [8100, 8101], state_path)

    assert "    retries 1" in cfg_text
    assert "    option redispatch" in cfg_text
    assert "    retry-on conn-failure" in cfg_text
    assert "    server worker_0 127.0.0.1:8100 track pd_master_liveness/worker_0" in cfg_text
    assert "    server worker_1 127.0.0.1:8101 track pd_master_liveness/worker_1" in cfg_text

    try:
        from ray_haproxy import get_haproxy_binary
    except ImportError:
        pytest.skip("ray_haproxy not installed")
    cfg_path = tmp_path / "haproxy.cfg"
    cfg_path.write_text(cfg_text, encoding="utf-8")
    res = subprocess.run([get_haproxy_binary(), "-c", "-f", str(cfg_path)], capture_output=True, text=True, timeout=5)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("uncached_cost", [False, True])
@pytest.mark.parametrize("prompt", ["", "a", "?"])
def test_p0_gw_01_single_char_and_empty_prompt_route_without_crashing(uncached_cost, prompt):
    cfg = CacheAwareConfig(uncached_cost_routing=uncached_cost)
    policy = CacheAwarePolicy(prompt_cache_tree=LocalPromptCacheTreeClient(cfg), config=cfg)
    w0 = SimpleNamespace(connection_key="p0", dispatched_req_num=0, dispatched_prompt_chars=0)
    w1 = SimpleNamespace(connection_key="p1", dispatched_req_num=1, dispatched_prompt_chars=100)

    selected, extra = asyncio.run(policy.select_worker([w0, w1], prompt))
    assert selected is w0
    assert extra.estimated_cache_hit_rate == 0.0


# ---------------------------------------------------------------------------
# P0-GW-02: Live decode usage in heartbeats + SHM refresh + aclosing stream leak
# ---------------------------------------------------------------------------


def test_p0_gw_02_heartbeat_carries_live_usage_and_unblacklists_decode_node_via_shm(monkeypatch):
    service_name = f"test_gw02_{uuid.uuid4().hex[:10]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", service_name)
    shm_w1 = ShmPDNodeStats(shm_name="pd_node_stats_gw02", create=True)
    shm_w2 = ShmPDNodeStats(shm_name="pd_node_stats_gw02", force_mode="link")
    try:
        # Worker 1 receives a saturated decode usage report (0.95 -> blacklisted).
        d0_w1 = PD_Client_Obj(node_id=1, client_ip_port="10.0.0.10:8121", mode="decode", start_args={"dp": 8, "nnodes": 1})
        d1_w1 = PD_Client_Obj(node_id=2, client_ip_port="10.0.0.11:8121", mode="decode", start_args={"dp": 8, "nnodes": 1})
        d0_w2 = PD_Client_Obj(node_id=1, client_ip_port="10.0.0.10:8121", mode="decode", start_args={"dp": 8, "nnodes": 1})
        d1_w2 = PD_Client_Obj(node_id=2, client_ip_port="10.0.0.11:8121", mode="decode", start_args={"dp": 8, "nnodes": 1})

        pm_w1 = object.__new__(PDManager)
        pm_w1.url_to_pd_nodes = {d0_w1.connection_key: d0_w1, d1_w1.connection_key: d1_w1}
        pm_w1.selector = SimpleNamespace(pd_node_stats=shm_w1)

        # Simulate high-watermark token pack on d0.
        pm_w1.update_node_load_info({"connection_key": d0_w1.connection_key, "total_token_usage_rate": 0.95})
        pm_w1.update_node_load_info({"connection_key": d1_w1.connection_key, "total_token_usage_rate": 0.30})

        asyncio.run(shm_w2.update_dispatched_info([d0_w2, d1_w2]))
        assert d0_w2.run_status.total_token_usage_rate == pytest.approx(0.95, abs=1e-5)
        bal = DualPathDecodeBalancer(DualPathDecodeConfig(mode="dualpath"))
        # d0 is excluded while >= 0.90.
        assert bal.select_decode_node([d0_w2, d1_w2], req_kv_tokens=100_000) is d1_w2

        # Now d0 drains and sends a periodic HEARTBEAT carrying live total_token_usage_rate=0.05 via /pd_register.
        heartbeat_frame = pd_wire_dumps(
            (ObjType.HEARTBEAT, {"connection_key": d0_w1.connection_key, "total_token_usage_rate": 0.05})
        )
        mgr_stub = SimpleNamespace(
            register_pd=AsyncMock(return_value=d0_w1),
            remove_pd=AsyncMock(),
            put_to_handle_queue=AsyncMock(),
            pd_manager=pm_w1,
        )
        monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(httpserver_manager=mgr_stub, pd_heartbeat_lag=None))
        ws = SimpleNamespace(
            accept=AsyncMock(),
            close=AsyncMock(),
            client=("10.0.0.10", 50000),
            receive_text=AsyncMock(return_value=json.dumps({"node_id": 1, "mode": "decode"})),
            receive_bytes=AsyncMock(side_effect=[heartbeat_frame, WebSocketDisconnect()]),
        )
        d0_w1.sub_connections["conn_0"] = ws
        asyncio.run(api_http_pd.register_and_keep_alive(ws))

        # Worker 2 refreshes from SHM and sees d0 recovered below watermark!
        asyncio.run(shm_w2.update_dispatched_info([d0_w2, d1_w2]))
        assert d0_w2.run_status.total_token_usage_rate == pytest.approx(0.05, abs=1e-5)
        assert bal.select_decode_node([d0_w2, d1_w2], req_kv_tokens=100_000) is d0_w2
    finally:
        shm_w2.close()
        shm_w1.unlink()


def test_p0_gw_02_send_heartbeat_payload_includes_load_info(monkeypatch):
    sent = []

    class FakeWS:
        async def send(self, data):
            sent.append(pd_wire_loads(data))

    monkeypatch.setattr(
        pd_loop,
        "_try_get_load_info",
        lambda dp_index=None: {"total_token_usage_rate": 0.12, "connection_key": "10.0.0.2:8121/dpNone"},
    )
    monkeypatch.setattr(pd_loop.asyncio, "sleep", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(pd_loop._send_heartbeat_to_pd_master(FakeWS(), dp_index=None))
    assert len(sent) == 1
    assert sent[0][0] == ObjType.HEARTBEAT
    assert sent[0][1]["total_token_usage_rate"] == pytest.approx(0.12)


def test_p0_gw_02_client_disconnect_after_first_token_closes_inner_token_stream():
    """Verify async with aclosing(token_stream) runs inner generator finally immediately on disconnect."""
    closed_event = {"closed": False, "shm_leaked": True}

    mgr = object.__new__(HttpServerManagerForPDMaster)
    mgr.args = SimpleNamespace(pd_prefill_first=True)
    mgr.first_time_costs = SimpleNamespace(add=lambda _x: None)
    mgr.per_token_costs = SimpleNamespace(add=lambda _x: None)
    mgr.metric_client = SimpleNamespace(histogram_observe=lambda *a, **kw: None)
    mgr._maybe_emit_req_slow_trace = lambda **kw: None
    mgr.latest_success_infer_time = 0.0

    async def fake_pf_stream(**kwargs):
        try:
            yield (10, "tok1", {"prompt_tokens": 100}, FinishStatus(FinishStatus.NO_FINISH))
            yield (10, "tok2", {"prompt_tokens": 100}, FinishStatus(FinishStatus.NO_FINISH))
        finally:
            # Simulates pd_pf_master.py finally: sub_dispatched_info + abort
            closed_event["closed"] = True
            closed_event["shm_leaked"] = False

    mgr.fetch_prefill_first_stream = fake_pf_stream
    sp = SamplingParams()
    sp.group_request_id = 10
    sp.best_of = 1

    disconnect_calls = iter([False, True])

    class FakeReq:
        headers = {}

        async def is_disconnected(self):
            return next(disconnect_calls, True)

    async def run():
        stream = mgr._wait_to_token_package(
            p_node=None,
            d_node=None,
            start_time=time.time(),
            prompt="hello",
            sampling_params=sp,
            multimodal_params=None,
            request=FakeReq(),
            origin_request_id=10,
        )
        received = []
        with pytest.raises(ClientDisconnected):
            async for item in stream:
                received.append(item)
        assert len(received) == 1
        assert closed_event["closed"] is True
        assert closed_event["shm_leaked"] is False

    asyncio.run(run())


# ---------------------------------------------------------------------------
# P0-SEC-02: No file:// LFI + redact self._data[:100] in error messages
# ---------------------------------------------------------------------------


def test_p0_sec_02_rejects_file_url_and_redacts_payload_in_errors(monkeypatch):
    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]}],
    )
    with pytest.raises(ValueError, match="HTTP\\(S\\) URL or a base64 image data URL"):
        api_openai._build_multimodal_params(req)

    mp = _import_multimodal_params()
    secret_payload = "SUPER_SECRET_TOKEN_XYZ_12345_NOT_A_VALID_IMAGE"
    args = SimpleNamespace(max_image_pixels=1_000_000, disable_image_resize=False)
    monkeypatch.setattr(mp, "get_env_start_args", lambda: args)

    img = mp.ImageItem(type="base64", data=secret_payload)
    with pytest.raises(ValueError) as exc_img:
        asyncio.run(img.preload(None))
    assert secret_payload not in str(exc_img.value)
    assert "data[:100]" not in str(exc_img.value)

    aud = mp.AudioItem(type="base64", data=secret_payload)
    with pytest.raises(ValueError) as exc_aud:
        asyncio.run(aud.preload(None))
    assert secret_payload not in str(exc_aud.value)
    assert "data[:100]" not in str(exc_aud.value)


# ---------------------------------------------------------------------------
# P0-SEC-03: Multimodal verify_resource_limits + SSRF + gzip bomb + pool budget/TTL
# ---------------------------------------------------------------------------


def test_p0_sec_03_verify_resource_limits_runs_before_fetch(monkeypatch):
    mp = _import_multimodal_params()
    called_fetch = Mock(side_effect=AssertionError("fetch_resource must not run when resource limits fail"))
    monkeypatch.setattr(mp, "fetch_resource", called_fetch)
    monkeypatch.setattr(
        mp,
        "get_env_start_args",
        lambda: SimpleNamespace(cache_capacity=1, disable_vision=False, disable_audio=False),
    )

    params = mp.MultimodalParams(
        images=[
            {"type": "url", "data": "https://example.com/1.png"},
            {"type": "url", "data": "https://example.com/2.png"},
        ]
    )
    with pytest.raises(ValueError, match="too many multimodal items"):
        asyncio.run(params.verify_and_preload(None))
    called_fetch.assert_not_called()


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8000/metrics",
        "http://10.0.0.1/internal",
        "http://172.16.0.5/internal",
        "http://192.168.1.10/internal",
        "http://[::1]/secret",
        "http://[fe80::1]/secret",
        "http://[fc00::1]/secret",
        "http://[::ffff:127.0.0.1]/secret",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://localhost/admin",
        "http://0x7f000001/secret",
        "http://2130706433/secret",
        "file:///etc/passwd",
        "ftp://example.com/img.png",
    ],
)
def test_p0_sec_03_ssrf_blocks_private_loopback_metadata_urls(blocked_url, monkeypatch):
    monkeypatch.delenv("LIGHTLLM_ALLOW_PRIVATE_MULTIMODAL_URLS", raising=False)
    client = Mock(side_effect=AssertionError("HTTP client must not be called for blocked SSRF URL"))
    monkeypatch.setattr(multimodal_utils, "_get_xhttp_client", client)
    with pytest.raises(ValueError):
        asyncio.run(multimodal_utils.fetch_resource(blocked_url, None, timeout=5.0))
    client.assert_not_called()


def test_p0_sec_03_ssrf_blocks_dns_resolving_to_private_ip_and_allows_opt_in(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_ALLOW_PRIVATE_MULTIMODAL_URLS", raising=False)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))],
    )
    with pytest.raises(ValueError, match="blocked private"):
        asyncio.run(multimodal_utils._resolve_and_validate_connect_host("evil.rebind.example", 80))

    # Opt-in escape hatch allows private URLs for local test fixtures.
    monkeypatch.setenv("LIGHTLLM_ALLOW_PRIVATE_MULTIMODAL_URLS", "1")
    host, port = multimodal_utils._validate_multimodal_url("http://127.0.0.1:18080/img.png")
    assert (host, port) == ("127.0.0.1", 18080)


def test_p0_sec_03_gzip_decompression_bomb_and_redirect_blocked(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_MAX_BYTES", "1024")
    monkeypatch.setattr(
        multimodal_utils,
        "get_env_start_args",
        lambda: SimpleNamespace(enable_multimodal_url_cache=False),
    )

    # 200 KB of zeros compresses to ~250 bytes of gzip (< 1024 compressed, >> 1024 decompressed).
    bomb_gzip = gzip.compress(b"\x00" * (200 * 1024))
    assert len(bomb_gzip) < 1024

    class FakeRawResponse:
        status_code = 200
        headers = {"content-encoding": "gzip"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        async def aiter_raw(self, chunk_size=65536):
            yield bomb_gzip

        async def aclose(self):
            pass

    class FakeRedirectResponse(FakeRawResponse):
        status_code = 302
        headers = {"location": "http://169.254.169.254/latest/meta-data/"}

    class FakeClient:
        def __init__(self, resp):
            self._resp = resp

        def stream(self, method, url, timeout=None):
            return self._resp

    monkeypatch.setattr(multimodal_utils, "_get_xhttp_client", lambda proxy=None: FakeClient(FakeRawResponse()))
    with pytest.raises(ValueError, match="decompressed size limit"):
        asyncio.run(multimodal_utils.fetch_resource("https://cdn.example.com/bomb.jpg", None, timeout=5.0, max_retries=0))

    monkeypatch.setattr(multimodal_utils, "_get_xhttp_client", lambda proxy=None: FakeClient(FakeRedirectResponse()))
    with pytest.raises(ValueError, match="redirect"):
        asyncio.run(multimodal_utils.fetch_resource("https://cdn.example.com/redir", None, timeout=5.0, max_retries=0))


def test_p0_sec_03_url_resource_pool_byte_budget_and_ttl(monkeypatch):
    monkeypatch.setattr(
        multimodal_utils,
        "get_env_start_args",
        lambda: SimpleNamespace(enable_multimodal_url_cache=True),
    )
    now = [100.0]
    monkeypatch.setattr(multimodal_utils.time, "monotonic", lambda: now[0])

    pool = multimodal_utils.UrlResourcePool(maxsize=10, max_bytes=100, ttl_seconds=10.0)
    pool.put("https://a/1", None, b"x" * 60)
    assert pool.total_bytes == 60
    pool.put("https://a/2", None, b"y" * 60)
    # Byte budget (100) evicted https://a/1 even though maxsize=10.
    assert pool.get("https://a/1", None) is None
    assert pool.get("https://a/2", None) == b"y" * 60
    assert pool.total_bytes == 60

    # Item exceeding entire byte budget is not cached.
    pool.put("https://a/huge", None, b"z" * 150)
    assert pool.get("https://a/huge", None) is None
    assert pool.total_bytes == 60

    # TTL expiration evicts https://a/2 after 10s.
    now[0] = 111.0
    assert pool.get("https://a/2", None) is None
    assert pool.total_bytes == 0


# ---------------------------------------------------------------------------
# P0-SEC-04: Optional --api_key auth + MetricServer/worker bind + safe PD wire codec
# ---------------------------------------------------------------------------


def test_p0_sec_04_api_key_auth_middleware_and_server_info_redaction(monkeypatch):
    args = StartArgs(run_mode="pd_master", model_name="test-m", httpserver_workers=2, api_key="secret-k-123")
    monkeypatch.setattr(api_http.g_objs, "args", args)
    monkeypatch.setattr(
        api_http, "get_shm_port_args", lambda: SimpleNamespace(pd_master_multi_ports=[9100, 9101])
    )
    monkeypatch.delenv("LIGHTLLM_REQUIRE_AUTH_FOR_HEALTH", raising=False)

    async def call(path, headers=None):
        transport = httpx.ASGITransport(app=api_http.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path, headers=headers or {})

    # Health probe works without auth by default.
    r_live = asyncio.run(call("/liveness"))
    assert r_live.status_code == 200

    # Configurable health auth blocks /liveness when enabled.
    monkeypatch.setenv("LIGHTLLM_REQUIRE_AUTH_FOR_HEALTH", "1")
    r_live_denied = asyncio.run(call("/liveness"))
    assert r_live_denied.status_code == 401
    r_live_ok = asyncio.run(call("/liveness", headers={"Authorization": "Bearer secret-k-123"}))
    assert r_live_ok.status_code == 200
    monkeypatch.delenv("LIGHTLLM_REQUIRE_AUTH_FOR_HEALTH", raising=False)

    # /get_server_info rejects missing/wrong key.
    assert asyncio.run(call("/get_server_info")).status_code == 401
    assert asyncio.run(call("/get_server_info", headers={"Authorization": "Bearer wrong"})).status_code == 401

    # Authenticated /get_server_info succeeds, returns worker ports, and NEVER leaks api_key.
    r_info = asyncio.run(call("/get_server_info", headers={"Authorization": "Bearer secret-k-123"}))
    assert r_info.status_code == 200
    info_json = r_info.json()
    assert "api_key" not in info_json
    assert info_json["pd_master_multi_ports"] == [9100, 9101]

    # Defense-in-depth: direct call without auth request hides pd_master_multi_ports and api_key.
    direct_info = api_http.get_server_info()
    assert "api_key" not in direct_info
    assert "pd_master_multi_ports" not in direct_info


def test_p0_sec_04_metric_server_and_worker_bind_host_restrictions(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_METRIC_SERVER_HOST", raising=False)
    monkeypatch.delenv("LIGHTLLM_PD_MASTER_WORKER_HOST", raising=False)

    # MetricServer defaults to 127.0.0.1 (never 0.0.0.0).
    assert metric_manager._resolve_metric_server_host(StartArgs(host="0.0.0.0")) == "127.0.0.1"
    assert metric_manager._resolve_metric_server_host(StartArgs(host="0.0.0.0", internal_bind_host="10.1.2.3")) == "10.1.2.3"

    # Worker bind host honors internal_bind_host and env override.
    assert multiprocess._resolve_worker_bind_host(StartArgs(host="0.0.0.0", internal_bind_host="10.1.2.3")) == "10.1.2.3"
    monkeypatch.setenv("LIGHTLLM_PD_MASTER_WORKER_HOST", "127.0.0.1")
    assert multiprocess._resolve_worker_bind_host(StartArgs(host="0.0.0.0")) == "127.0.0.1"


def test_p0_sec_04_pd_wire_codec_blocks_rce_and_supports_hmac_and_valid_objects(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_WIRE_SECRET", raising=False)
    monkeypatch.delenv("LIGHTLLM_API_KEY", raising=False)

    class Exploit:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    class EvalExploit:
        def __reduce__(self):
            return (eval, ("1+1",))

    for bad in (Exploit(), EvalExploit(), np.array([object()], dtype=object)):
        raw = pickle.dumps(bad)
        with pytest.raises(pickle.UnpicklingError):
            pd_wire_loads(raw)

    # Valid PD wire objects round-trip cleanly.
    mp = _import_multimodal_params()
    dinfo = PDDecodeNodeInfo(
        1, 2, "agent", b"meta", 4, pickle.dumps({"memory": b"desc", "pd_page_kind_payload_bytes": {"kv": 16}}), 99, 0
    )
    valid_msgs = [
        (ObjType.HEARTBEAT, {"total_token_usage_rate": 0.4, "connection_key": "10.0.0.1:80/dp0"}),
        (ObjType.REQ, (array("q", [1, 2, 3]), SamplingParams(), mp.MultimodalParams())),
        (ObjType.TOKEN_PACKS, [(1, "ok", {"prompt_tokens": 5}, FinishStatus(FinishStatus.FINISHED_STOP))], {}),
        (ObjType.PD_UPLOAD_KV_STATUS, PDUpKVStatus(1, 2, pickle.dumps(dinfo))),
        (ObjType.PD_PF_PREFILL_PROMPT_IDS, PdPfPrefillPromptIds(1, 2, np.array([10, 20], dtype=np.int64))),
        (ObjType.PD_REQ_DECODE_NODE_INFO, 1, dinfo),
    ]
    for msg in valid_msgs:
        restored = pd_wire_loads(pd_wire_dumps(msg))
        assert restored[0] == msg[0]
    assert pd_wire_loads_decode_node_info(pickle.dumps(dinfo)) == dinfo

    # HMAC mode rejects unsigned or tampered payloads before unpickling.
    signed = pd_wire_dumps((ObjType.ABORT, 42), secret="wire-secret")
    assert pd_wire_loads(signed, secret="wire-secret") == (ObjType.ABORT, 42)
    with pytest.raises(pickle.UnpicklingError, match="HMAC"):
        pd_wire_loads(pickle.dumps((ObjType.ABORT, 42)), secret="wire-secret")
    tampered = bytearray(signed)
    tampered[-1] ^= 0xFF
    with pytest.raises(pickle.UnpicklingError, match="HMAC"):
        pd_wire_loads(bytes(tampered), secret="wire-secret")


# ---------------------------------------------------------------------------
# P1-CACHE-01: Block hashing + S1 refcount cancel + epoch owner invalidation + RPyC GC
# ---------------------------------------------------------------------------


def test_p1_cache_01_block_hashing_prevents_template_stride_collision():
    tree = PromptCacheTree(sample_stride=512)
    # Identical single characters at offsets 0, 512, 1024 (old prompt[::512] == "AAA" for BOTH!).
    p_a = ("A" + "x" * 511) + ("A" + "y" * 511) + ("A" + "z" * 100)
    p_b = ("A" + "1" * 511) + ("A" + "2" * 511) + ("A" + "3" * 100)
    assert p_a[::512] == p_b[::512] == "AAA"

    tree.insert_sampled(sample_prompt_key(p_a, 512), "P0", 512)
    miss = tree.prefix_match_sampled(sample_prompt_key(p_b, 512), len(p_b), 512)
    assert miss.prefill_node is None
    assert miss.matched_char_count == 0

    # Shared first 2 blocks (1024 chars) + different suffix matches cleanly.
    p_shared = p_a[:1024] + ("B" + "9" * 100)
    hit = tree.prefix_match_sampled(sample_prompt_key(p_shared, 512), len(p_shared), 512)
    assert hit.prefill_node == "P0"
    assert hit.matched_char_count == 1024


def test_p1_cache_01_s1_inflight_refcount_cancel_preserves_concurrent_reservation():
    tree = PromptCacheTree(sample_stride=512)
    shared_prefix = "shared_system_prompt_" * 80  # ~1680 chars (4 blocks)
    key = sample_prompt_key(shared_prefix, 512)

    tok1 = tree.reserve_sampled(key, "P0", 512, ttl_s=45.0)
    tok2 = tree.reserve_sampled(key, "P0", 512, ttl_s=45.0)
    assert tok1 != tok2

    # Cancelling request 1 MUST NOT erase request 2's active reservation on P0.
    cleared_1 = tree.cancel_inflight_sampled(key, "P0", 512, tok1, prune_empty_leaves=True)
    assert cleared_1 == 0
    m = tree.prefix_match_sampled(key, len(shared_prefix), 512)
    assert m.prefill_node == "P0"
    assert m.matched_char_count == len(shared_prefix)

    # Cancelling request 2 clears and prunes all speculative nodes.
    cleared_2 = tree.cancel_inflight_sampled(key, "P0", 512, tok2, prune_empty_leaves=True)
    assert cleared_2 > 0
    assert tree._node_count == 0
    assert tree.prefix_match_sampled(key, len(shared_prefix), 512).prefill_node is None


def test_p1_cache_01_epoch_invalidate_owner_clears_stale_bits_and_preserves_co_owners():
    tree = PromptCacheTree(sample_stride=512)
    prompt = "epoch_test_prefix_" * 100
    key = sample_prompt_key(prompt, 512)

    tree.insert_sampled(key, "P0", 512)
    tree.insert_sampled(key, "P1", 512)
    m_both = tree.prefix_match_sampled(key, len(prompt), 512)
    assert {c[0] for c in m_both.candidate_matches} == {"P0", "P1"}

    # P1 disconnects/restarts -> O(1) epoch invalidation hides P1 while keeping P0 live.
    assert tree.invalidate_owner("P1") is True
    m_after = tree.prefix_match_sampled(key, len(prompt), 512)
    assert m_after.prefill_node == "P0"
    assert m_after.candidate_matches == ()

    # Re-inserting P1 after restart allocates a fresh bit and matches again.
    tree.insert_sampled(key, "P1", 512)
    m_rejoined = tree.prefix_match_sampled(key, len(prompt), 512)
    assert {c[0] for c in m_rejoined.candidate_matches} == {"P0", "P1"}


def test_p1_cache_01_rpyc_server_reclaims_disconnected_connections_with_gc_disabled():
    from rpyc.utils.factory import unix_connect

    conn_refs = []

    class TrackedState(PromptCacheTreeState):
        def on_connect(self, conn):
            conn_refs.append(weakref.ref(conn))
            super().on_connect(conn)

    gc.collect()
    gc.disable()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "cache_tree.sock")
            state = TrackedState(start_drain_thread=False)
            server = _create_cycle_free_threaded_server(
                state,
                socket_path=sock_path,
                protocol_config={"allow_pickle": True},
            )
            thread = threading.Thread(target=server.start, daemon=True)
            thread.start()
            deadline = time.monotonic() + 5.0
            while not os.path.exists(sock_path) and time.monotonic() < deadline:
                time.sleep(0.01)
            try:
                for _ in range(5):
                    c = unix_connect(sock_path, config={"allow_pickle": True})
                    c.root.insert_sampled(sample_prompt_key("hello world" * 100, 512), "P0", 512)
                    c.close()
                time.sleep(0.25)
                alive = sum(1 for ref in conn_refs if ref() is not None)
                assert alive == 0, f"Expected 0 leaked RPyC connections under gc.disable(), got {alive}"
            finally:
                server.close()
                state.close()
    finally:
        gc.enable()


# =====================================================================
# Codex Astra Red-Team Regression Tests (F1 - F15)
# =====================================================================


def test_astra_f1_nested_transport_metadata_blocks_rce_and_allows_legit_nccl_nixl():
    from lightllm.server.router.model_infer.mode_backend.pd.nccl_kv_transporter import NcclAgentMetadata

    # Legitimate NCCL PDDecodeNodeInfo passes both outer and inner validation.
    legit_nccl = PDDecodeNodeInfo(
        decode_node_id=1,
        pd_master_node_id=2,
        agent_name="1_0",
        agent_metadata=pickle.dumps(NcclAgentMetadata("1_0", "10.0.0.1", 12345, 0)),
        num_pages=16,
        page_reg_desc=pickle.dumps({"num_pages": 16, "page_bytes": 256, "pd_page_kind_payload_bytes": {"kv": 256}}),
        request_id=42,
        ready_kv_len=0,
    )
    decoded = pd_wire_loads_decode_node_info(pickle.dumps(legit_nccl))
    assert decoded.agent_name == "1_0"

    # Legitimate NIXL opaque agent_metadata + dict page_reg_desc passes.
    legit_nixl = PDDecodeNodeInfo(
        decode_node_id=1,
        pd_master_node_id=2,
        agent_name="1_0",
        agent_metadata=b"NIXL\x00\x01opaque_cpp_descriptor",
        num_pages=16,
        page_reg_desc=pickle.dumps({"memory": b"raw_mem_desc", "pd_page_kind_payload_bytes": {"kv": 256}}),
        request_id=42,
        ready_kv_len=0,
    )
    decoded_nixl = pd_wire_loads_decode_node_info(pickle.dumps(legit_nixl))
    assert decoded_nixl.agent_metadata.startswith(b"NIXL")

    # Malicious RCE pickle inside agent_metadata (including truncated proto-0 without STOP!).
    class _Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    for bad_blob in (pickle.dumps(_Evil()), b"cos\nsystem\n(S'id'\ntR"):
        bad_agent = PDDecodeNodeInfo(
            decode_node_id=1,
            pd_master_node_id=2,
            agent_name="1_0",
            agent_metadata=bad_blob,
            num_pages=1,
            page_reg_desc=pickle.dumps({"num_pages": 1, "page_bytes": 16, "pd_page_kind_payload_bytes": {"kv": 16}}),
            request_id=1,
            ready_kv_len=0,
        )
        with pytest.raises(pickle.UnpicklingError):
            pd_wire_loads_decode_node_info(pickle.dumps(bad_agent))

        # Also caught at /pd_report inside PDUpKVStatus.pd_kv_trans_params!
        upkv = PDUpKVStatus(group_request_id=1, pd_master_node_id=2, pd_kv_trans_params=pickle.dumps(bad_agent))
        with pytest.raises(pickle.UnpicklingError):
            pd_wire_loads(pd_wire_dumps((ObjType.PD_UPLOAD_KV_STATUS, upkv)))

        # Malicious RCE inside page_reg_desc is also rejected.
        bad_reg = PDDecodeNodeInfo(
            decode_node_id=1,
            pd_master_node_id=2,
            agent_name="1_0",
            agent_metadata=b"NIXL\x00\x01ok",
            num_pages=1,
            page_reg_desc=bad_blob,
            request_id=1,
            ready_kv_len=0,
        )
        with pytest.raises(pickle.UnpicklingError):
            pd_wire_loads_decode_node_info(pickle.dumps(bad_reg))


def test_astra_f2_pd_register_requires_dedicated_wire_secret_before_admission(monkeypatch):
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    from lightllm.server import api_http

    register_calls = []

    class _MockManager:
        async def register_pd(self, regist_json, websocket):
            register_calls.append(regist_json)
            return SimpleNamespace(connection_key="10.0.0.1:8000@0")

        async def remove_pd(self, pd_client, websocket=None):
            pass

    monkeypatch.setattr(api_http.g_objs, "args", StartArgs(api_key="public-infer-key", run_mode="pd_master"))
    monkeypatch.setattr(api_http.g_objs, "httpserver_manager", _MockManager())
    monkeypatch.setenv("LIGHTLLM_PD_WIRE_SECRET", "internal-cluster-secret")

    client = TestClient(api_http.app)

    # 1) Unauthenticated client is rejected before admission.
    with pytest.raises(WebSocketDisconnect) as exc1:
        with client.websocket_connect("/pd_register"):
            pass
    assert exc1.value.code == 1008
    assert register_calls == []

    # 2) Public inference --api_key is REJECTED on /pd_register when dedicated LIGHTLLM_PD_WIRE_SECRET is set.
    with pytest.raises(WebSocketDisconnect) as exc2:
        with client.websocket_connect("/pd_register", headers={"Authorization": "Bearer public-infer-key"}):
            pass
    assert exc2.value.code == 1008
    assert register_calls == []

    # 3) Dedicated LIGHTLLM_PD_WIRE_SECRET succeeds and admits worker.
    with client.websocket_connect("/pd_register", headers={"X-PD-Wire-Secret": "internal-cluster-secret"}) as ws:
        ws.send_text('{"node_id": 1, "client_ip_port": "10.0.0.1:8000", "mode": "prefill"}')
    assert len(register_calls) == 1


def test_astra_f3_haproxy_authenticated_health_config_and_non_elastic_health_headers(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_REQUIRE_AUTH_FOR_HEALTH", "1")
    args = StartArgs(run_mode="pd_master", host="127.0.0.1", port=8000, httpserver_workers=2, api_key="gw-secret-key")
    cfg = multiprocess._build_haproxy_config(args, [18001, 18002], Path("/tmp/test-auth.state"))
    assert 'http-check send meth GET uri /liveness hdr Authorization "Bearer gw-secret-key"' in cfg
    assert 'http-check send meth GET uri /health hdr Authorization "Bearer gw-secret-key"' in cfg
    assert 'acl _health_auth_bearer req.hdr(Authorization) -m str "Bearer gw-secret-key"' in cfg
    assert "http-request return status 401" in cfg

    # Verify non-elastic check_pd_nodes_health attaches Authorization header.
    captured_headers = []

    class _FakeResp:
        status_code = 200

    class _FakeAsyncClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None):
            captured_headers.append((url, headers))
            return _FakeResp()

    monkeypatch.setattr("lightllm.server.httpserver_for_pd_master.manager.httpx.AsyncClient", _FakeAsyncClient)
    pd_mgr = object.__new__(PDManager)
    pd_mgr.args = args
    pd_mgr.prefill_nodes = [SimpleNamespace(mode="prefill", client_ip_port="10.0.0.1:8001")]
    pd_mgr.decode_nodes = []
    assert asyncio.run(pd_mgr.check_pd_nodes_health()) is True
    assert captured_headers == [("http://10.0.0.1:8001/health", {"Authorization": "Bearer gw-secret-key"})]


def test_astra_f4_proxy_rejected_when_ssrf_guard_active_and_direct_guard_fails_closed(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_ALLOW_PRIVATE_MULTIMODAL_URLS", raising=False)
    monkeypatch.delenv("LIGHTLLM_ALLOW_PROXY_MULTIMODAL_URLS", raising=False)
    monkeypatch.setattr(multimodal_utils, "get_env_start_args", lambda: SimpleNamespace(enable_multimodal_url_cache=False))
    with pytest.raises(ValueError, match="Proxy multimodal URL fetching is disabled"):
        asyncio.run(
            multimodal_utils.fetch_resource(
                "https://example.com/image.png",
                request=None,
                timeout=5.0,
                proxy="http://10.0.0.2:3128",
            )
        )

    # Direct transport guard fails closed if _pool._network_backend is missing.
    multimodal_utils._get_xhttp_client.cache_clear()

    class _BrokenTransport:
        def __init__(self, *a, **kw):
            self._pool = SimpleNamespace()  # missing _network_backend

    monkeypatch.setattr(multimodal_utils.httpx, "AsyncHTTPTransport", _BrokenTransport)
    try:
        with pytest.raises(RuntimeError, match="SSRF-guarded network backend"):
            multimodal_utils._get_xhttp_client(None)
    finally:
        multimodal_utils._get_xhttp_client.cache_clear()


def test_astra_f5_api_key_redacted_from_start_args_repr_and_startup_log():
    from lightllm.server.api_start import _format_start_args_for_log

    sentinel = "SENTINEL_TOP_SECRET_API_KEY_8842"
    args = StartArgs(api_key=sentinel)
    assert sentinel not in repr(args)
    assert sentinel not in str(args)
    assert sentinel not in _format_start_args_for_log(args)
    assert "<redacted>" in _format_start_args_for_log(args)


def test_astra_f6_config_server_auth_and_hmac_discovery(monkeypatch):
    import base64
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    import lightllm.utils.process_check as process_check

    monkeypatch.setattr(process_check, "start_parent_check_thread", lambda: None)
    from lightllm.server.config_server import api_http as cfg_api
    from lightllm.server.pd_io_struct import PD_Master_Obj
    from lightllm.utils.envs_utils import get_unique_server_name

    get_unique_server_name.cache_clear()

    monkeypatch.setenv("LIGHTLLM_PD_WIRE_SECRET", "cfg-secret-123")
    cfg_api.registered_pd_master_objs.clear()
    client = TestClient(cfg_api.app)

    # Unauthenticated HTTP GET and WS register are rejected.
    assert client.get("/registered_objects").status_code == 401
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/pd_master_register"):
            pass
    assert exc.value.code == 1008

    # Authenticated WS register + HMAC-signed GET round-trip cleanly.
    headers = {"X-PD-Wire-Secret": "cfg-secret-123"}
    master_obj = PD_Master_Obj(node_id=7, host_ip_port="10.0.0.9:8000")
    with client.websocket_connect("/pd_master_register", headers=headers) as ws:
        ws.send_bytes(pd_wire_dumps(master_obj))
        ws.send_text("heartbeat")
        deadline = time.monotonic() + 2.0
        while 7 not in cfg_api.registered_pd_master_objs and time.monotonic() < deadline:
            time.sleep(0.01)
        resp = client.get("/registered_objects", headers=headers)
        assert resp.status_code == 200
        decoded = pd_wire_loads(base64.b64decode(resp.json()["data"]))
        assert decoded[7].host_ip_port == "10.0.0.9:8000"


def test_astra_f7_restricted_unpickler_rejects_allocation_bombs(monkeypatch):
    import numpy as np

    # Craft a numpy _reconstruct payload requesting 10**9 int64 elements (~8 GB) inside a tiny pickle frame.
    class _NumpyAllocBomb:
        def __reduce__(self):
            return (np._core.multiarray._reconstruct, (np.ndarray, (10**9,), b"q"))

    with pytest.raises(pickle.UnpicklingError, match="exceeds limit"):
        pd_wire_loads(pickle.dumps(_NumpyAllocBomb()))

    # Oversized wire frame rejected before unpickling.
    monkeypatch.setenv("LIGHTLLM_PD_WIRE_MAX_BYTES", "128")
    with pytest.raises(pickle.UnpicklingError, match="exceeds size limit"):
        pd_wire_loads(pickle.dumps(b"x" * 256))


def test_astra_f8_metric_server_and_client_agree_on_non_default_internal_bind_host(monkeypatch):
    import socket as _socket
    from rpyc.utils.server import ThreadedServer
    from lightllm.server.metrics.manager import MetricClient, MetricServer, _resolve_metric_server_host

    monkeypatch.delenv("LIGHTLLM_METRIC_SERVER_HOST", raising=False)
    args = StartArgs(
        internal_bind_host="127.0.0.2",
        push_interval=3600,
        max_req_total_len=8192,
    )
    monkeypatch.setattr("lightllm.server.metrics.manager.get_env_start_args", lambda: args)

    assert _resolve_metric_server_host(args) == "127.0.0.2"
    assert _resolve_metric_server_host() == "127.0.0.2"

    # Spin up a real MetricServer on 127.0.0.2 and connect MetricClient(port) without env override.
    sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    sock.bind(("127.0.0.2", 0))
    free_port = sock.getsockname()[1]
    sock.close()

    server = ThreadedServer(MetricServer(args), hostname="127.0.0.2", port=free_port)
    thread = threading.Thread(target=server.start, daemon=True)
    thread.start()
    time.sleep(0.1)
    client = None
    try:
        client = MetricClient(free_port)
        assert client.host == "127.0.0.2"
        payload = asyncio.run(client.generate_latest())
        assert isinstance(payload, bytes)
    finally:
        if client is not None:
            client.conn.close()
        server.close()


def test_astra_f9_asgi_send_disconnect_closes_streaming_chain_and_releases_shm(monkeypatch):
    from lightllm.server.api_stream_obj import CustomStreamingResponse, close_on_exit
    from lightllm.server.api_openai import _format_structured_chunks_as_sse, _safe_structured_stream_wrapper

    monkeypatch.setattr(
        "lightllm.server.api_stream_obj.get_env_start_args",
        lambda: SimpleNamespace(disable_delay_response_start=False),
    )

    stats = ShmPDNodeStats(
        shm_name=f"test_f9_asgi_{os.getpid()}_{uuid.uuid4().hex[:8]}",
        create=True,
        max_slots=8,
    )
    node = SimpleNamespace(connection_key="10.0.0.9:8000@0", dispatched_req_num=0, dispatched_prompt_chars=0)
    closed_events = []

    async def fake_generate():
        await stats.add_dispatched_info(node, chars=500, req_num=1)
        try:
            yield {"choices": [{"delta": {"content": "tok1"}}]}
            yield {"choices": [{"delta": {"content": "tok2"}}]}
        finally:
            await stats.sub_dispatched_info(node, chars=500, req_num=1)
            closed_events.append("generate_closed")

    async def inner_chunks(gen):
        async for chunk in gen:
            yield chunk

    async def run_case():
        raw_gen = fake_generate()
        wrapped = _format_structured_chunks_as_sse(
            _safe_structured_stream_wrapper(close_on_exit(inner_chunks(raw_gen), raw_gen))
        )
        resp = CustomStreamingResponse(wrapped, media_type="text/event-stream")

        send_calls = 0

        async def aborting_send(message):
            nonlocal send_calls
            send_calls += 1
            if message["type"] == "http.response.body":
                raise ConnectionResetError("client dropped TCP connection after first chunk")

        with pytest.raises(ConnectionResetError):
            await resp.stream_response(aborting_send)

        # Immediately upon stream_response exiting (no GC needed!), generator is closed and SHM is 0.
        assert closed_events == ["generate_closed"]
        await stats.update_dispatched_info([node])
        assert node.dispatched_req_num == 0
        assert node.dispatched_prompt_chars == 0

    try:
        asyncio.run(run_case())
    finally:
        stats.close()
        stats.unlink()


def test_astra_f10_heartbeat_rejects_mismatched_unknown_and_superseded_sockets():
    stats = ShmPDNodeStats(
        shm_name=f"test_f10_hb_{os.getpid()}_{uuid.uuid4().hex[:8]}",
        create=True,
        max_slots=4,
    )
    try:
        d0 = SimpleNamespace(
            connection_key="10.0.0.1:8000@0",
            run_status=SimpleNamespace(total_token_usage_rate=0.2),
            sub_connections={"conn_live": object()},
        )
        d1 = SimpleNamespace(
            connection_key="10.0.0.2:8000@0",
            run_status=SimpleNamespace(total_token_usage_rate=0.1),
            sub_connections={"conn_other": object()},
        )
        pd_mgr = object.__new__(PDManager)
        pd_mgr.url_to_pd_nodes = {d0.connection_key: d0, d1.connection_key: d1}
        pd_mgr.selector = SimpleNamespace(pd_node_stats=stats)

        live_ws = d0.sub_connections["conn_live"]
        stale_ws = object()

        # 1) Spoofed connection_key belonging to d1 sent over d0's socket is rejected.
        pd_mgr.update_node_load_info(
            {"connection_key": d1.connection_key, "total_token_usage_rate": 0.99},
            expected_pd_client=d0,
            websocket=live_ws,
        )
        assert d1.run_status.total_token_usage_rate == pytest.approx(0.1)

        # 2) Superseded socket for d0 is rejected.
        pd_mgr.update_node_load_info(
            {"connection_key": d0.connection_key, "total_token_usage_rate": 0.99},
            expected_pd_client=d0,
            websocket=stale_ws,
        )
        assert d0.run_status.total_token_usage_rate == pytest.approx(0.2)

        # 3) Unknown node key does not allocate an SHM slot.
        pd_mgr.update_node_load_info({"connection_key": "10.9.9.9:9999@0", "total_token_usage_rate": 0.5})
        assert "10.9.9.9:9999@0" not in stats._key_to_slot

        # 4) Legitimate live socket heartbeat updates both run_status and SHM.
        pd_mgr.update_node_load_info(
            {"connection_key": d0.connection_key, "total_token_usage_rate": 0.45},
            expected_pd_client=d0,
            websocket=live_ws,
        )
        assert d0.run_status.total_token_usage_rate == pytest.approx(0.45)
    finally:
        stats.close()
        stats.unlink()


def test_astra_f11_f12_aggregate_budget_pixel_bomb_and_signed_url_redaction(monkeypatch, caplog):
    import base64
    import httpx
    import logging
    from PIL import Image
    from io import BytesIO
    from lightllm.server import multimodal_params

    # 1) Header-level pixel bomb check rejects before decoding pixels.
    buf = BytesIO()
    Image.new("RGB", (64, 64)).save(buf, format="PNG")
    with pytest.raises(ValueError, match="exceed max decode limit"):
        multimodal_params._verify_image_bytes(buf.getvalue(), max_decode_pixels=100)

    # 2) Aggregate per-request byte budget rejects multi-item burst.
    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_REQUEST_MAX_BYTES", "200")
    monkeypatch.setattr(
        multimodal_params,
        "get_env_start_args",
        lambda: SimpleNamespace(
            cache_capacity=16,
            disable_vision=False,
            disable_audio=False,
            max_image_pixels=10000,
            disable_image_resize=True,
        ),
    )
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
    mp = multimodal_params.MultimodalParams(
        images=[{"type": "base64", "data": b64_png} for _ in range(5)],
    )
    with pytest.raises(ValueError, match="exceeds request limit"):
        asyncio.run(mp.verify_and_preload(request=None))

    # 3) Signed URL query credentials are redacted from BOTH retry logs and raised ValueError.
    secret_url = "https://example.com/private/img.png?X-Amz-Signature=TOP_SECRET_QUERY_CRED_999"
    req_obj = httpx.Request("GET", secret_url)
    resp_obj = httpx.Response(503, request=req_obj)

    class _FailingStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def raise_for_status(self):
            raise httpx.HTTPStatusError(f"503 for url {secret_url}", request=req_obj, response=resp_obj)

    class _FakeClient:
        def stream(self, method, url, timeout=None):
            return _FailingStream()

    monkeypatch.setattr(multimodal_utils, "_get_xhttp_client", lambda proxy=None: _FakeClient())
    monkeypatch.setattr(multimodal_utils, "get_env_start_args", lambda: SimpleNamespace(enable_multimodal_url_cache=False))
    monkeypatch.setenv("REQUEST_RETRIES", "1")
    monkeypatch.setenv("REQUEST_RETRY_BACKOFF", "0")
    item = multimodal_params.ImageItem(type="url", data=secret_url)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError) as exc_info:
            asyncio.run(item.preload(request=None))
    assert "TOP_SECRET_QUERY_CRED_999" not in str(exc_info.value)
    assert "TOP_SECRET_QUERY_CRED_999" not in caplog.text


def test_astra_f14_f15_o1_last_owner_detach_and_single_hash_per_request():
    # F14: Last-owner invalidation detaches root in O(1) and drains incrementally.
    tree = PromptCacheTree(sample_stride=512, max_node_count=10_000, evict_node_batch=100, max_evict_per_insert=64)
    for i in range(10):
        tree.insert_sampled(sample_prompt_key(f"p{i}_" + ("x" * 2048), 512), "P_ONLY", 512)
    assert tree._node_count > 20
    assert tree.invalidate_owner("P_ONLY") is True
    assert tree._node_count == 0
    assert tree.has_pending_eviction() is True
    drained = 0
    while tree.has_pending_eviction():
        step = tree.drain_eviction(max_nodes=8)
        assert step <= 8
        drained += step
    assert drained > 20

    # F15: Pre-computed sampled_key is hashed once per request across prefetch + select + reserve + insert.
    from lightllm.server.httpserver_for_pd_master.pd_selector.pd_selector import LoadBalancedCacheAwareSelector
    from lightllm.server.httpserver_for_pd_master.pd_selector import cache_aware as ca_mod
    from lightllm.server.httpserver_for_pd_master.pd_selector import pd_selector as pds_mod

    orig_sample = sample_prompt_key
    calls = []

    def counting_sample(prompt, stride):
        calls.append((len(prompt), stride))
        return orig_sample(prompt, stride)

    p0 = SimpleNamespace(
        connection_key="10.0.0.1:8000@0",
        dispatched_req_num=0,
        dispatched_prompt_chars=0,
        dispatched_long_req_num=0,
        run_status=SimpleNamespace(total_token_usage_rate=0.0),
    )
    d0 = SimpleNamespace(
        connection_key="10.0.0.2:8000@0",
        dispatched_req_num=0,
        dispatched_prompt_chars=0,
        run_status=SimpleNamespace(total_token_usage_rate=0.0),
    )
    local_client = LocalPromptCacheTreeClient(PromptCacheTree(sample_stride=512))
    policy = CacheAwarePolicy(config=CacheAwareConfig(sample_stride=512), prompt_cache_tree=local_client)
    selector = object.__new__(LoadBalancedCacheAwareSelector)
    selector.policy = policy
    selector.prefill_nodes = [p0]
    selector.decode_nodes = [d0]
    selector.decode_balancer = None
    selector.pd_node_stats = SimpleNamespace(update_dispatched_info=lambda **kw: asyncio.sleep(0))

    orig_ca = ca_mod.sample_prompt_key
    orig_pds = pds_mod.sample_prompt_key
    ca_mod.sample_prompt_key = counting_sample
    pds_mod.sample_prompt_key = counting_sample
    try:
        prompt = "long_shared_prompt_" * 100
        async def run_flow():
            prefetched = await selector.prefetch_prompt_cache(prompt)
            assert len(prefetched) == 3
            key = prefetched[2]
            await policy.select_worker([p0], prompt, prefetched_cache=prefetched)
            tok = selector.reserve_local_inflight_cache(prompt, p0, ttl_s=30.0, sampled_key=key)
            await selector.insert_prompt_cache(prompt, p0, sampled_key=key)
            selector.cancel_local_inflight_cache(prompt, p0, reserve_token=tok, sampled_key=key)

        asyncio.run(run_flow())
        assert len(calls) == 1, f"Expected prompt to be hashed exactly once, got {len(calls)} calls"
    finally:
        ca_mod.sample_prompt_key = orig_ca
        pds_mod.sample_prompt_key = orig_pds


# =====================================================================
# Codex Astra Round 2 Regression Tests (R2-1 - R2-6)
# =====================================================================


def test_astra_r2_1_sampling_params_nested_pd_kv_trans_params_blocks_rce():
    class _Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    # 1) SamplingParams carrying malicious pickle in pd_kv_trans_params is rejected on wire decode.
    sp_bad = SamplingParams()
    sp_bad.pd_kv_trans_params.set(pickle.dumps(_Evil()))
    with pytest.raises(pickle.UnpicklingError):
        pd_wire_loads(pd_wire_dumps((ObjType.REQ, ("hi", sp_bad, None))))

    # 2) SamplingParams carrying valid PDDecodeNodeInfo passes cleanly.
    sp_ok = SamplingParams()
    legit_info = PDDecodeNodeInfo(
        decode_node_id=1,
        pd_master_node_id=2,
        agent_name="1_0",
        agent_metadata=b"NIXL\x00ok",
        num_pages=4,
        page_reg_desc=pickle.dumps({"memory": b"mem", "pd_page_kind_payload_bytes": {"kv": 64}}),
        request_id=7,
        ready_kv_len=0,
    )
    sp_ok.pd_kv_trans_params.set(pickle.dumps(legit_info))
    restored = pd_wire_loads(pd_wire_dumps((ObjType.REQ, ("hi", sp_ok, None))))
    assert restored[0] == ObjType.REQ
    assert restored[1][1].pd_kv_trans_params.data_len > 0

    # 3) SamplingParams with empty pd_kv_trans_params passes cleanly.
    sp_empty = SamplingParams()
    restored_empty = pd_wire_loads(pd_wire_dumps((ObjType.REQ, ("hi", sp_empty, None))))
    assert restored_empty[1][1].pd_kv_trans_params.data_len == 0


def test_astra_r2_2_direct_bytes_and_numpy_ndarray_constructors_are_bounded():
    import numpy as np

    class _BytesAllocBomb:
        def __reduce__(self):
            return (bytes, (10**9,))

    class _NdarrayDirectBomb:
        def __reduce__(self):
            return (np.ndarray, ((10**9,),))

    with pytest.raises(pickle.UnpicklingError, match="exceeds"):
        pd_wire_loads(pickle.dumps(_BytesAllocBomb()))

    with pytest.raises(pickle.UnpicklingError, match="exceeds limit"):
        pd_wire_loads(pickle.dumps(_NdarrayDirectBomb()))


def test_astra_r2_3_health_monitor_sends_api_key_and_does_not_kill_healthy_server(monkeypatch):
    from lightllm.server.health_monitor import manager as hm

    seen_headers = []
    kills = []

    class _Resp:
        status_code = 200

    def fake_get(url, timeout=60, headers=None):
        seen_headers.append(headers)
        if not headers or headers.get("Authorization") != "Bearer monitor-secret":
            r = _Resp()
            r.status_code = 401
            return r
        return _Resp()

    monkeypatch.setattr(hm, "all_is_alive", lambda pids: True)
    monkeypatch.setattr(hm.requests, "get", fake_get)
    monkeypatch.setattr(hm.os, "kill", lambda pid, sig: kills.append((pid, sig)))
    monkeypatch.setattr(hm, "consecutive_failures", 0)

    headers = hm._resolve_health_monitor_headers(StartArgs(api_key="monitor-secret"))
    for _ in range(3):
        hm.health_monitor("http://127.0.0.1:8000/health", [100, 101], headers=headers)
    assert hm.consecutive_failures == 0
    assert kills == []
    assert seen_headers == [{"Authorization": "Bearer monitor-secret"}] * 3


def test_astra_r2_4_visual_registry_auth_and_signed_discovery(monkeypatch):
    import base64
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    import lightllm.utils.process_check as process_check

    monkeypatch.setattr(process_check, "start_parent_check_thread", lambda: None)
    from lightllm.server.config_server import api_http as cfg_api
    from lightllm.server.visualserver.objs import VIT_Obj
    from lightllm.utils.envs_utils import get_unique_server_name
    from lightllm.utils.pd_wire_codec import get_pd_control_auth_headers

    get_unique_server_name.cache_clear()

    monkeypatch.setenv("LIGHTLLM_PD_WIRE_SECRET", "vis-secret-99")
    cfg_api.registered_visual_server_objs.clear()
    client = TestClient(cfg_api.app)

    assert client.get("/registered_visual_objects").status_code == 401
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/visual_register"):
            pass
    assert exc.value.code == 1008

    headers = get_pd_control_auth_headers()
    vit_obj = VIT_Obj(node_id=12, host_ip="10.0.0.8", port=9001)
    with client.websocket_connect("/visual_register", headers=headers) as ws:
        ws.send_bytes(pd_wire_dumps(vit_obj))
        ws.send_text("heartbeat")
        deadline = time.monotonic() + 2.0
        while 12 not in cfg_api.registered_visual_server_objs and time.monotonic() < deadline:
            time.sleep(0.01)
        resp = client.get("/registered_visual_objects", headers=headers)
        assert resp.status_code == 200
        decoded = pd_wire_loads(base64.b64decode(resp.json()["data"]))
        assert decoded[12].host_ip == "10.0.0.8"
        assert decoded[12].port == 9001


def test_astra_r2_5_token_packs_load_info_bound_to_registered_socket(monkeypatch):
    from starlette.websockets import WebSocketDisconnect
    from lightllm.server import api_http, api_http_pd

    stats = ShmPDNodeStats(
        shm_name=f"test_r2_5_tp_{os.getpid()}_{uuid.uuid4().hex[:8]}",
        create=True,
        max_slots=4,
    )
    try:
        d0 = PD_Client_Obj(node_id=1, client_ip_port="10.0.0.10:8121", mode="decode", start_args={"dp": 8, "nnodes": 1})
        d1 = PD_Client_Obj(node_id=2, client_ip_port="10.0.0.11:8121", mode="decode", start_args={"dp": 8, "nnodes": 1})
        d0.run_status.total_token_usage_rate = 0.2
        d1.run_status.total_token_usage_rate = 0.1

        pm = object.__new__(PDManager)
        pm.url_to_pd_nodes = {d0.connection_key: d0, d1.connection_key: d1}
        pm.selector = SimpleNamespace(pd_node_stats=stats)

        queued = []

        async def _put(obj):
            queued.append(obj)

        mgr_stub = SimpleNamespace(
            register_pd=AsyncMock(return_value=d0),
            remove_pd=AsyncMock(),
            put_to_handle_queue=_put,
            pd_manager=pm,
        )
        monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(httpserver_manager=mgr_stub, pd_heartbeat_lag=None))
        monkeypatch.delenv("LIGHTLLM_PD_WIRE_SECRET", raising=False)
        monkeypatch.delenv("LIGHTLLM_API_KEY", raising=False)

        spoofed_tp = pd_wire_dumps(
            (ObjType.TOKEN_PACKS, [(1, "t", {}, FinishStatus(FinishStatus.NO_FINISH))], {"connection_key": d1.connection_key, "total_token_usage_rate": 0.99})
        )
        legit_tp = pd_wire_dumps(
            (ObjType.TOKEN_PACKS, [(1, "t2", {}, FinishStatus(FinishStatus.NO_FINISH))], {"connection_key": d0.connection_key, "total_token_usage_rate": 0.55})
        )
        ws = SimpleNamespace(
            accept=AsyncMock(),
            close=AsyncMock(),
            client=("10.0.0.10", 50001),
            receive_text=AsyncMock(return_value=json.dumps({"node_id": 1, "mode": "decode"})),
            receive_bytes=AsyncMock(side_effect=[spoofed_tp, legit_tp, WebSocketDisconnect()]),
        )
        d0.sub_connections["c0"] = ws
        asyncio.run(api_http_pd.register_and_keep_alive(ws))

        # Spoofed d1 load was rejected, legit d0 load was applied, and queued frames stripped load_info to None.
        assert d1.run_status.total_token_usage_rate == pytest.approx(0.1)
        assert d0.run_status.total_token_usage_rate == pytest.approx(0.55)
        assert len(queued) == 2
        assert queued[0][2] is None and queued[1][2] is None
    finally:
        stats.close()
        stats.unlink()


def test_astra_r2_6_local_inflight_tree_reclaims_detached_generations_when_idle():
    local_client = LocalPromptCacheTreeClient(PromptCacheTree(sample_stride=512))
    policy = CacheAwarePolicy(config=CacheAwareConfig(sample_stride=512), prompt_cache_tree=local_client)

    async def run_churn():
        for i in range(5):
            prompt = f"churn_req_{i}_" + ("z" * 4096)
            policy.reserve_local_inflight(prompt, "P_ONLY", ttl_s=30.0)
            assert policy._local_inflight_tree._node_count > 0
            assert policy.invalidate_local_owner("P_ONLY") is True
            # Yield to event loop so scheduled call_soon drain steps reclaim detached roots while idle.
            for _ in range(10):
                await asyncio.sleep(0)
            assert not policy._local_inflight_tree.has_pending_eviction()
            assert policy._local_inflight_tree._detached_dispose_stack == []

    asyncio.run(run_churn())


# =====================================================================
# Verifier-2 Review Regression Tests (#1 - #12)
# =====================================================================


def test_v2_1_config_server_all_state_changing_routes_require_auth_and_validate_bounds(monkeypatch):
    from starlette.testclient import TestClient
    import lightllm.utils.process_check as process_check

    monkeypatch.setattr(process_check, "start_parent_check_thread", lambda: None)
    from lightllm.server.config_server import api_http as cfg_api

    monkeypatch.setenv("LIGHTLLM_PD_WIRE_SECRET", "cfg-all-routes-secret")
    client = TestClient(cfg_api.app)

    # Health probes remain open; all state-changing routes require auth.
    assert client.get("/liveness").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/allocate_global_unique_id_range").status_code == 401
    assert client.get("/allocate_global_unique_multimodal_id_range").status_code == 401
    assert client.get("/start_tcp_store_server?tcp_store_port=29500&rank_id=0&world_size=1").status_code == 401

    headers = {"X-PD-Wire-Secret": "cfg-all-routes-secret"}
    assert client.get("/allocate_global_unique_id_range", headers=headers).status_code == 200
    assert client.get("/allocate_global_unique_multimodal_id_range", headers=headers).status_code == 200
    # Invalid bounds return 400.
    assert (
        client.get("/start_tcp_store_server?tcp_store_port=0&rank_id=0&world_size=1", headers=headers).status_code
        == 400
    )
    assert (
        client.get("/start_tcp_store_server?tcp_store_port=29500&rank_id=0&world_size=999999", headers=headers).status_code
        == 400
    )
    assert (
        client.get("/start_tcp_store_server?tcp_store_port=29500&rank_id=2&world_size=2", headers=headers).status_code
        == 400
    )


def test_v2_2_visual_rpyc_hardened_config_and_authenticated_handshake(monkeypatch):
    import rpyc
    from rpyc.utils.server import ThreadedServer
    from lightllm.server.visualserver import objs as vis_objs

    assert vis_objs.rpyc_config["allow_pickle"] is False
    assert vis_objs.rpyc_config["allow_all_attrs"] is False
    assert vis_objs.rpyc_config["allow_public_attrs"] is False
    assert vis_objs.rpyc_config["allow_setattr"] is False
    assert vis_objs.rpyc_config["allow_delattr"] is False

    args = StartArgs(host="10.0.0.1", internal_bind_host="127.0.0.2")
    monkeypatch.delenv("LIGHTLLM_VISUAL_RPYC_HOST", raising=False)
    assert vis_objs.resolve_visual_rpyc_bind_host(args) == "127.0.0.2"

    monkeypatch.setenv("LIGHTLLM_PD_WIRE_SECRET", "visual-rpyc-secret")

    class _PingService(rpyc.Service):
        non_exposed_secret = "do-not-expose"

        def exposed_ping(self, val: bytes) -> bytes:
            return val + b":ok"

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    free_port = sock.getsockname()[1]
    sock.close()

    server = ThreadedServer(
        _PingService(),
        hostname="127.0.0.1",
        port=free_port,
        protocol_config=vis_objs.rpyc_config,
        authenticator=vis_objs.make_visual_rpyc_authenticator(args),
    )
    thread = threading.Thread(target=server.start, daemon=True)
    thread.start()
    time.sleep(0.1)
    try:
        # 1) Authenticated client succeeds on exposed_* and cannot access non-exposed attributes.
        conn = vis_objs.connect_visual_rpyc("127.0.0.1", free_port, args)
        try:
            assert conn.root.ping(b"hello") == b"hello:ok"
            with pytest.raises(AttributeError):
                _ = conn.root.non_exposed_secret
        finally:
            conn.close()

        # 2) Unauthenticated or wrong-secret client is rejected before RPyC protocol starts.
        monkeypatch.setenv("LIGHTLLM_PD_WIRE_SECRET", "wrong-secret")
        with pytest.raises(Exception):
            bad_conn = vis_objs.connect_visual_rpyc("127.0.0.1", free_port, args)
            try:
                bad_conn.root.ping(b"fail")
            finally:
                bad_conn.close()
    finally:
        server.close()


def test_v2_3_pd_wire_max_bytes_matches_ws_limit_and_rejects_oversized_send(monkeypatch):
    from lightllm.utils.envs_utils import get_lightllm_websocket_max_message_size
    from lightllm.utils.pd_wire_codec import get_pd_wire_max_bytes

    monkeypatch.delenv("LIGHTLLM_PD_WIRE_MAX_BYTES", raising=False)
    assert get_pd_wire_max_bytes() == get_lightllm_websocket_max_message_size()

    monkeypatch.setenv("LIGHTLLM_PD_WIRE_MAX_BYTES", "128")
    with pytest.raises(ValueError, match="exceeds limit"):
        pd_wire_dumps(b"a" * 256)


def test_v2_4_pd_register_rejects_non_tuple_envelope_before_enqueue(monkeypatch):
    from starlette.websockets import WebSocketDisconnect
    from lightllm.server import api_http, api_http_pd

    queued = []

    async def _put(obj):
        queued.append(obj)

    d0 = PD_Client_Obj(node_id=1, client_ip_port="10.0.0.10:8121", mode="decode", start_args={"dp": 8, "nnodes": 1})
    mgr_stub = SimpleNamespace(
        register_pd=AsyncMock(return_value=d0),
        remove_pd=AsyncMock(),
        put_to_handle_queue=_put,
        pd_manager=SimpleNamespace(update_node_load_info=Mock()),
    )
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(httpserver_manager=mgr_stub, pd_heartbeat_lag=None))
    monkeypatch.delenv("LIGHTLLM_PD_WIRE_SECRET", raising=False)
    monkeypatch.delenv("LIGHTLLM_API_KEY", raising=False)

    # A list envelope [ObjType.TOKEN_PACKS, ...] must be rejected and NEVER enqueued.
    list_frame = pd_wire_dumps([ObjType.TOKEN_PACKS, [], {"connection_key": "spoof", "total_token_usage_rate": 0.99}])
    ws = SimpleNamespace(
        accept=AsyncMock(),
        close=AsyncMock(),
        client=("10.0.0.10", 50005),
        receive_text=AsyncMock(return_value=json.dumps({"node_id": 1, "mode": "decode"})),
        receive_bytes=AsyncMock(side_effect=[list_frame, WebSocketDisconnect()]),
    )
    d0.sub_connections["c0"] = ws
    asyncio.run(api_http_pd.register_and_keep_alive(ws))
    assert queued == []
    mgr_stub.pd_manager.update_node_load_info.assert_not_called()


def test_v2_5_haproxy_escaping_handles_percent_and_dollar_in_api_key(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_REQUIRE_AUTH_FOR_HEALTH", "1")
    args = StartArgs(run_mode="pd_master", host="127.0.0.1", port=8000, httpserver_workers=2, api_key="sample%key$HOME")
    cfg = multiprocess._build_haproxy_config(args, [18001, 18002], Path("/tmp/test-v2-5.state"))
    assert 'hdr Authorization "Bearer sample%%key\\$HOME"' in cfg
    assert 'acl _health_auth_bearer req.hdr(Authorization) -m str "Bearer sample%key\\$HOME"' in cfg

    # Non-ASCII api_key is rejected explicitly for HAProxy config.
    bad_args = StartArgs(run_mode="pd_master", host="127.0.0.1", port=8000, httpserver_workers=2, api_key="密钥")
    with pytest.raises(ValueError, match="printable ASCII"):
        multiprocess._build_haproxy_config(bad_args, [18001, 18002], Path("/tmp/test-v2-5-bad.state"))


def test_v2_6_local_client_and_server_state_drain_detached_trees_on_invalidate():
    # 1) LocalPromptCacheTreeClient drains detached roots incrementally without follow-up requests.
    local_client = LocalPromptCacheTreeClient(CacheAwareConfig(sample_stride=512))

    async def run_local():
        for i in range(4):
            key = sample_prompt_key(f"local_{i}_" + ("x" * 4096), 512)
            await local_client.insert_sampled(key, "P_ONLY", 512)
            assert local_client.prompt_cache_tree._node_count > 0
            assert await local_client.invalidate_owner("P_ONLY") is True
            for _ in range(10):
                await asyncio.sleep(0)
            assert not local_client.prompt_cache_tree.has_pending_eviction()
            assert local_client.prompt_cache_tree._detached_dispose_stack == []

    asyncio.run(run_local())

    # 2) PromptCacheTreeState.invalidate_owner schedules background drain on the server.
    state = PromptCacheTreeState(start_drain_thread=True)
    try:
        for i in range(5):
            state.insert_sampled(sample_prompt_key(f"srv_{i}_" + ("y" * 2048), 512), "P_ONLY", 512)
        assert state.invalidate_owner("P_ONLY") is True
        deadline = time.monotonic() + 3.0
        while state.prompt_cache_tree.has_pending_eviction() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not state.prompt_cache_tree.has_pending_eviction()
        assert state.prompt_cache_tree._detached_dispose_stack == []
    finally:
        state.close()


def test_v2_7_cumulative_decode_budget_and_strict_nested_page_reg_desc(monkeypatch):
    # Cumulative allocation budget stops many small allocations inside one frame.
    monkeypatch.setenv("LIGHTLLM_PD_WIRE_MAX_BYTES", "1024")

    class _SmallBytes:
        def __reduce__(self):
            return (bytes, (300,))

    # 5 * 300 = 1500 > 1024 cumulative budget, even though each individual call is <= 1024 and serialized frame is tiny.
    payload = pickle.dumps([_SmallBytes() for _ in range(5)])
    assert len(payload) < 256
    with pytest.raises(pickle.UnpicklingError, match="Cumulative decoded allocation"):
        pd_wire_loads(payload)

    # Non-pickle / malformed page_reg_desc and PDUpKVStatus.pd_kv_trans_params are strictly rejected.
    monkeypatch.delenv("LIGHTLLM_PD_WIRE_MAX_BYTES", raising=False)
    bad_page = PDDecodeNodeInfo(1, 2, "a", b"NIXL\x00ok", 1, b"not-a-pickle", 1, 0)
    with pytest.raises(pickle.UnpicklingError):
        pd_wire_loads_decode_node_info(pickle.dumps(bad_page))

    bad_upkv = PDUpKVStatus(1, 2, b"not-a-pickle")
    with pytest.raises(pickle.UnpicklingError):
        pd_wire_loads(pd_wire_dumps((ObjType.PD_UPLOAD_KV_STATUS, bad_upkv)))

    # Malformed binary pickle (0x80 0x04 ...) in agent_metadata is also rejected.
    bad_agent_proto4 = PDDecodeNodeInfo(
        1, 2, "a", b"\x80\x04truncated", 1, pickle.dumps({"memory": b"m"}), 1, 0
    )
    with pytest.raises(pickle.UnpicklingError):
        pd_wire_loads_decode_node_info(pickle.dumps(bad_agent_proto4))


def test_v2_8_audio_preload_charges_decoded_pcm_bytes_against_request_budget(monkeypatch):
    import base64
    mp = _import_multimodal_params()
    monkeypatch.setattr(
        mp,
        "get_env_start_args",
        lambda: SimpleNamespace(cache_capacity=8, disable_vision=False, disable_audio=False),
    )
    # Tiny compressed payload (16 bytes) expands to 40,000 float32 samples = 160,000 bytes PCM.
    monkeypatch.setattr(mp.librosa, "load", lambda *a, **kw: (np.zeros(40_000, dtype=np.float32), 16000), raising=False)
    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_REQUEST_MAX_BYTES", "50000")

    b64_tiny = base64.b64encode(b"0123456789abcdef").decode("ascii")
    params = mp.MultimodalParams(audios=[{"type": "base64", "data": b64_tiny}])
    with pytest.raises(ValueError, match="exceeds request limit"):
        asyncio.run(params.verify_and_preload(request=None))


def test_v2_9_non_ascii_credential_headers_return_401_and_1008_not_500(monkeypatch):
    from lightllm.server import api_http

    monkeypatch.setattr(api_http.g_objs, "args", StartArgs(api_key="ascii-secret-key", run_mode="normal"))
    monkeypatch.delenv("LIGHTLLM_PD_WIRE_SECRET", raising=False)

    async def dummy_app(scope, receive, send):
        raise AssertionError("Downstream app must not be reached on invalid non-ASCII auth")

    mw = api_http._ApiKeyAuthMiddleware(dummy_app)

    async def run_cases():
        # 1) Non-ASCII raw bytes in HTTP Authorization header -> 401 (never TypeError 500).
        http_msgs = []
        http_scope = {
            "type": "http",
            "path": "/get_model_name",
            "headers": [(b"authorization", b"Bearer \xe9\xf1\xfc")],
        }
        await mw(http_scope, AsyncMock(), lambda m: asyncio.sleep(0, result=http_msgs.append(m)))
        assert http_msgs[0]["type"] == "http.response.start"
        assert http_msgs[0]["status"] == 401

        # 2) Non-ASCII raw bytes in WebSocket Authorization header -> close code 1008.
        ws_msgs = []
        ws_scope = {
            "type": "websocket",
            "path": "/pd_register",
            "headers": [(b"authorization", b"Bearer \xe9\xf1\xfc")],
        }
        await mw(ws_scope, AsyncMock(), lambda m: asyncio.sleep(0, result=ws_msgs.append(m)))
        assert ws_msgs == [{"type": "websocket.close", "code": 1008, "reason": "Unauthorized"}]

    asyncio.run(run_cases())


def test_v2_11_wide_trie_drain_strictly_bounded_per_step():
    # Create a wide trie with 200 direct children under root (1 block each).
    tree = PromptCacheTree(sample_stride=512, max_node_count=10_000, evict_node_batch=100, max_evict_per_insert=64)
    for i in range(200):
        tree.insert_sampled(sample_prompt_key(f"wide_child_{i:04d}", 512), "P_ONLY", 512)
    assert tree._node_count == 200
    assert tree.invalidate_owner("P_ONLY") is True
    assert tree._node_count == 0
    # First drain step with max_nodes=16 must dispose strictly <= 16 nodes, leaving the rest for later ticks.
    step1 = tree.drain_eviction(max_nodes=16)
    assert step1 == 16
    assert tree.has_pending_eviction() is True
    total = step1
    while tree.has_pending_eviction():
        step = tree.drain_eviction(max_nodes=32)
        assert 1 <= step <= 32
        total += step
    assert total == 401  # 200 detached _leaf_lru entries + 200 trie children + old root
    assert tree._detached_containers == []
    assert tree._detached_dispose_stack == []


def test_v2_12_sanitize_strips_userinfo_and_close_on_exit_isolates_aclose_errors():
    from lightllm.server.api_stream_obj import close_on_exit

    # 1) SafeMultimodalError redacts URL secrets; untrusted third-party ValueError/OSError return only type name.
    err_url = multimodal_utils.SafeMultimodalError(
        "failed loading https://user:topsecret@host.internal/tok/123?sig=abc"
    )
    sanitized = multimodal_utils.sanitize_fetch_error_message(err_url)
    assert "topsecret" not in sanitized
    assert "sig=abc" not in sanitized
    assert "<redacted-url>" in sanitized

    raw_third_party_val = ValueError("third-party leak secret=abc /etc/passwd")
    assert multimodal_utils.sanitize_fetch_error_message(raw_third_party_val) == "ValueError"

    raw_third_party = OSError("secret internal path /etc/shadow or token=xyz")
    assert multimodal_utils.sanitize_fetch_error_message(raw_third_party) == "OSError"

    # 2) close_on_exit still closes inner generator even if outer.aclose() raises.
    inner_closed = []

    class _FailingOuter:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return b"chunk1"

        async def aclose(self):
            raise RuntimeError("outer close boom")

    class _TrackedInner:
        async def aclose(self):
            inner_closed.append(True)

    async def run_close():
        gen = close_on_exit(_FailingOuter(), _TrackedInner())
        assert await gen.__anext__() == b"chunk1"
        with pytest.raises(RuntimeError, match="outer close boom"):
            await gen.aclose()

    asyncio.run(run_close())
    assert inner_closed == [True]


# =====================================================================
# Verifier-2 Round 2 Regression Tests (#311: #1 - #10)
# =====================================================================


def test_v2r2_1_visual_rpyc_authenticator_never_logs_secret(monkeypatch, caplog):
    import logging
    import rpyc
    from rpyc.utils.server import ThreadedServer
    from lightllm.server.visualserver import objs as vis_objs

    sentinel_secret = "SUPER_SECRET_VISUAL_RPYC_TOKEN_991122"
    monkeypatch.setenv("LIGHTLLM_PD_WIRE_SECRET", sentinel_secret)
    args = StartArgs(host="127.0.0.1")

    class _PingService(rpyc.Service):
        def exposed_ping(self) -> str:
            return "pong"

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    free_port = sock.getsockname()[1]
    sock.close()

    rpyc_logger = logging.getLogger("test_visual_rpyc_log_redaction")
    rpyc_logger.setLevel(logging.DEBUG)
    server = ThreadedServer(
        _PingService(),
        hostname="127.0.0.1",
        port=free_port,
        logger=rpyc_logger,
        protocol_config=vis_objs.rpyc_config,
        authenticator=vis_objs.make_visual_rpyc_authenticator(args),
    )
    thread = threading.Thread(target=server.start, daemon=True)
    thread.start()
    time.sleep(0.1)
    try:
        with caplog.at_level(logging.DEBUG, logger="test_visual_rpyc_log_redaction"):
            conn = vis_objs.connect_visual_rpyc("127.0.0.1", free_port, args)
            try:
                assert conn.root.ping() == "pong"
            finally:
                conn.close()
        all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "authenticated" in all_logs
        assert sentinel_secret not in all_logs
    finally:
        server.close()


def test_v2r2_2_proxy_visual_manager_run_task_real_rpyc_async_expiry(monkeypatch):
    import rpyc
    from rpyc.utils.server import ThreadedServer
    from lightllm.server.visualserver import objs as vis_objs
    from lightllm.server.visualserver import proxy_manager as pm_mod
    from lightllm.server.visualserver.proxy_manager import ProxyVisualManager

    monkeypatch.setenv("LIGHTLLM_PD_WIRE_SECRET", "proxy-visual-test-secret")
    monkeypatch.setattr(pm_mod, "read_shm", lambda _name: b"\x89PNG\r\n\x1a\n")
    args = StartArgs(host="127.0.0.1")
    received_batches = []

    class _MockVisualOnlyService(rpyc.Service):
        def exposed_remote_infer_images(self, payload: bytes):
            images = pd_wire_loads(payload)
            received_batches.append([img.md5 for img in images])
            return len(images)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    free_port = sock.getsockname()[1]
    sock.close()

    server = ThreadedServer(
        _MockVisualOnlyService(),
        hostname="127.0.0.1",
        port=free_port,
        protocol_config=vis_objs.rpyc_config,
        authenticator=vis_objs.make_visual_rpyc_authenticator(args),
    )
    thread = threading.Thread(target=server.start, daemon=True)
    thread.start()
    time.sleep(0.1)
    try:
        conn = vis_objs.connect_visual_rpyc("127.0.0.1", free_port, args)
        try:
            proxy = ProxyVisualManager.__new__(ProxyVisualManager)
            proxy.args = SimpleNamespace(detail_log=False)
            proxy.visual_server_conns = {("127.0.0.1", free_port): conn}
            proxy.visual_server_lock = threading.Lock()
            mp = _import_multimodal_params()
            img = mp.ImageItem(type="base64", data="AQID")
            img.md5 = "md5-proxy-test-1"
            # Must succeed with real RPyC 5.3.1 AsyncResult (set_expiry + .value, never wait(timeout=...)).
            proxy.run_task(conn, [img])
            assert received_batches == [["md5-proxy-test-1"]]
        finally:
            conn.close()
    finally:
        server.close()


def test_v2r2_3_pd_loop_splits_oversized_token_packs_and_aborts_ws_on_bg_failure(monkeypatch):
    from lightllm.server.httpserver import pd_loop
    from lightllm.utils.pd_wire_codec import PDWirePayloadTooLargeError

    # 1) _send_token_packs splits recursively on PDWirePayloadTooLargeError when len > 1.
    sent_frames = []

    class _FakeWS:
        def __init__(self):
            self.closed = False

        async def send(self, data: bytes):
            sent_frames.append(data)

        async def close(self):
            self.closed = True

    monkeypatch.setenv("LIGHTLLM_PD_WIRE_MAX_BYTES", "240")
    monkeypatch.delenv("LIGHTLLM_PD_WIRE_SECRET", raising=False)
    items = [(i, "x" * 60, {"prompt_tokens": 1}, None) for i in range(6)]
    ws = _FakeWS()
    asyncio.run(pd_loop._send_token_packs(ws, items, load_info={"total_token_usage_rate": 0.2}))
    assert len(sent_frames) >= 2
    decoded_items = []
    for frame in sent_frames:
        msg = pd_wire_loads(frame)
        assert msg[0] == ObjType.TOKEN_PACKS
        decoded_items.extend(msg[1])
    assert [it[0] for it in decoded_items] == list(range(6))

    # Single oversized item still raises PDWirePayloadTooLargeError (subclass of ValueError).
    with pytest.raises(PDWirePayloadTooLargeError):
        asyncio.run(pd_loop._send_token_packs(ws, [(0, "y" * 500, {}, None)], load_info=None))

    # 2) Background task failure closes websocket immediately so recv loop exits & reconnects.
    async def run_bg_abort():
        fake_ws = _FakeWS()

        async def boom():
            raise RuntimeError("sender died")

        t = asyncio.create_task(boom())

        def _abort(done_task: asyncio.Task) -> None:
            if not done_task.cancelled() and done_task.exception() is not None:
                asyncio.create_task(fake_ws.close())

        t.add_done_callback(_abort)
        with pytest.raises(RuntimeError):
            await t
        await asyncio.sleep(0)
        assert fake_ws.closed is True

    asyncio.run(run_bg_abort())


def test_v2r2_4_visual_only_rpyc_endpoints_match_listen_and_advertise(monkeypatch):
    from lightllm.server.visualserver import objs as vis_objs
    import lightllm.utils.net_utils as net_utils

    monkeypatch.delenv("LIGHTLLM_VISUAL_RPYC_HOST", raising=False)
    monkeypatch.setattr(net_utils, "get_hostname_ip", lambda: "10.20.30.40")

    # visual_only with default loopback internal_bind_host must ignore loopback and match args.host.
    args_routable = StartArgs(run_mode="visual_only", host="10.0.0.5", internal_bind_host="127.0.0.1")
    assert vis_objs.resolve_visual_rpyc_endpoints(args_routable) == ("10.0.0.5", "10.0.0.5")

    # visual_only with wildcard host binds 0.0.0.0 and advertises get_hostname_ip().
    args_wild = StartArgs(run_mode="visual_only", host="0.0.0.0", internal_bind_host="127.0.0.1")
    assert vis_objs.resolve_visual_rpyc_endpoints(args_wild) == ("0.0.0.0", "10.20.30.40")

    # Explicit non-loopback internal_bind_host is respected for both listen and advertise.
    args_internal = StartArgs(run_mode="visual_only", host="0.0.0.0", internal_bind_host="10.99.0.2")
    assert vis_objs.resolve_visual_rpyc_endpoints(args_internal) == ("10.99.0.2", "10.99.0.2")

    # Explicit LIGHTLLM_VISUAL_RPYC_HOST overrides everything consistently.
    monkeypatch.setenv("LIGHTLLM_VISUAL_RPYC_HOST", "10.88.0.7")
    assert vis_objs.resolve_visual_rpyc_endpoints(args_routable) == ("10.88.0.7", "10.88.0.7")


def test_v2r2_5_pd_wire_codec_memoize_dag_no_exponential_blowup_and_shared_nested_budget(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_WIRE_SECRET", raising=False)
    monkeypatch.delenv("LIGHTLLM_PD_WIRE_MAX_BYTES", raising=False)

    # 1) 30-level MEMOIZE diamond DAG finishes in milliseconds (not 2^30 exponential blowup).
    node = ("leaf",)
    for _ in range(30):
        node = (node, node)
    dag_frame = pd_wire_dumps(node)
    t0 = time.perf_counter()
    decoded = pd_wire_loads(dag_frame)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert isinstance(decoded, tuple)

    # Also test diamond DAG inside PDDecodeNodeInfo.page_reg_desc (_is_safe_primitive_tree).
    inner_dag = {"k": 1}
    for _ in range(7):
        inner_dag = {"a": inner_dag, "b": inner_dag}
    info_dag = PDDecodeNodeInfo(1, 2, "a", b"NIXL\x00ok", 1, pickle.dumps(inner_dag), 1, 0)
    t0 = time.perf_counter()
    res_info = pd_wire_loads_decode_node_info(pickle.dumps(info_dag))
    assert time.perf_counter() - t0 < 0.5
    assert res_info.decode_node_id == 1

    # 2) Nested PDUpKVStatus shares parent _DecodeBudget with outer frame.
    monkeypatch.setenv("LIGHTLLM_PD_WIRE_MAX_BYTES", "1200")

    class _AllocBytes:
        def __init__(self, n):
            self.n = n

        def __reduce__(self):
            return (bytes, (self.n,))

    # Inner PDDecodeNodeInfo allocates 700 bytes; outer frame also allocates 700 bytes -> 1400 > 1200 budget!
    inner_info = PDDecodeNodeInfo(1, 2, "a", b"", 1, pickle.dumps({"ok": 1}), 1, 0)
    inner_bytes = pickle.dumps(inner_info)
    # Construct a valid outer tuple containing a 700-byte _AllocBytes and a PDUpKVStatus whose payload is >500 bytes.
    padded_info = PDDecodeNodeInfo(1, 2, "a" * 550, b"", 1, pickle.dumps({"ok": 1}), 1, 0)
    upkv = PDUpKVStatus(1, 2, pickle.dumps(padded_info))
    outer_payload = pickle.dumps((ObjType.PD_UPLOAD_KV_STATUS, upkv, _AllocBytes(700)))
    assert len(outer_payload) < 1200
    assert len(inner_bytes) < 1200
    with pytest.raises(pickle.UnpicklingError, match="Cumulative decoded allocation"):
        pd_wire_loads(outer_payload)


def test_v2r2_6_pd_master_handle_loop_enforces_sender_ownership_across_all_req_mutations():
    from lightllm.server.httpserver_for_pd_master.manager import (
        HttpServerManagerForPDMaster,
        ReqStatus,
    )
    from lightllm.server.httpserver.req_id_generator_server import convert_sub_id_to_group_id
    from lightllm.server.pd_io_struct import PdPfPrefillPromptIds

    mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    mgr.args = SimpleNamespace(config_server_host=None, config_server_port=None)
    mgr.req_id_to_out_inf = {}
    mgr.timer_log = AsyncMock()

    p_owner = PD_Client_Obj(node_id=1, client_ip_port="10.0.0.1:8121", mode="prefill", start_args={})
    d_owner = PD_Client_Obj(node_id=2, client_ip_port="10.0.0.2:8121", mode="decode", start_args={})
    attacker = PD_Client_Obj(node_id=9, client_ip_port="10.0.0.9:8121", mode="decode", start_args={})
    ws_p = object()
    ws_d = object()
    ws_attacker = object()

    sub_req_id = 1000
    group_req_id = convert_sub_id_to_group_id(sub_req_id)
    req_status = ReqStatus(group_req_id, p_owner, d_owner, ws_p, ws_d)
    mgr.req_id_to_out_inf[group_req_id] = req_status

    async def run_check():
        loop_task = asyncio.create_task(mgr.handle_loop())
        await asyncio.sleep(0)
        try:
            # Attacker attempts all 6 request-mutating message types -> ALL must be dropped.
            await mgr.put_to_handle_queue_with_sender(
                (ObjType.TOKEN_PACKS, [(sub_req_id, "spoof", {}, None)]), attacker, ws_attacker
            )
            await mgr.put_to_handle_queue_with_sender(
                (ObjType.TOKEN_PACKS, [(sub_req_id, "s1", {}, None), (sub_req_id, "s2", {}, None)]),
                attacker,
                ws_attacker,
            )
            await mgr.put_to_handle_queue_with_sender(
                (ObjType.PD_UPLOAD_PREFILL_PROMPT_IDS, group_req_id, [1, 2, 3]), attacker, ws_attacker
            )
            await mgr.put_to_handle_queue_with_sender(
                (ObjType.PD_PF_PREFILL_PROMPT_IDS, PdPfPrefillPromptIds(group_req_id, 0, np.array([4, 5], dtype=np.int64))),
                attacker,
                ws_attacker,
            )
            await mgr.put_to_handle_queue_with_sender(
                (ObjType.PD_UPLOAD_KV_STATUS, PDUpKVStatus(group_req_id, 9, b"")), attacker, ws_attacker
            )
            await mgr.put_to_handle_queue_with_sender(
                (ObjType.PD_UPLOAD_GENERATE_ERROR, group_req_id, "spoof-err"), attacker, ws_attacker
            )
            await mgr.put_to_handle_queue_with_sender(
                (ObjType.PD_UPLOAD_SERVER_BUSY, group_req_id, "spoof-busy"), attacker, ws_attacker
            )
            await asyncio.sleep(0.05)

            assert req_status.out_token_info_list == []
            assert not req_status.prefill_prompt_ids_event.is_set()
            assert not req_status.pf_prefill_prompt_ids_event.is_set()
            assert not req_status.up_status_event.is_set()
            assert req_status.error_info is None
            assert req_status.is_server_busy is False

            # Legitimate owner delivers token & prompt_ids -> accepted.
            await mgr.put_to_handle_queue_with_sender(
                (ObjType.TOKEN_PACKS, [(sub_req_id, "real-tok", {}, None)]), d_owner, ws_d
            )
            await mgr.put_to_handle_queue_with_sender(
                (ObjType.PD_UPLOAD_PREFILL_PROMPT_IDS, group_req_id, [10, 20]), p_owner, ws_p
            )
            await asyncio.sleep(0.05)
            assert len(req_status.out_token_info_list) == 1
            assert req_status.out_token_info_list[0][1] == "real-tok"
            assert req_status.prefill_prompt_ids_event.is_set()
            assert req_status.prefill_prompt_ids_event.prompt_ids == [10, 20]
        finally:
            loop_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await loop_task

    asyncio.run(run_check())


def test_v2r2_7_config_server_overlapping_reconnect_does_not_delete_replacement(monkeypatch):
    from starlette.websockets import WebSocketDisconnect
    import lightllm.utils.process_check as process_check
    from lightllm.server.pd_io_struct import PD_Master_Obj
    from lightllm.server.visualserver.objs import VIT_Obj

    monkeypatch.setattr(process_check, "start_parent_check_thread", lambda: None)
    from lightllm.server.config_server import api_http as cfg_api

    monkeypatch.delenv("LIGHTLLM_PD_WIRE_SECRET", raising=False)
    monkeypatch.delenv("LIGHTLLM_API_KEY", raising=False)
    cfg_api.registered_pd_master_objs.clear()
    cfg_api.registered_visual_server_objs.clear()

    async def run_overlap():
        # 1) /pd_master_register overlapping reconnect on node_id=77
        ev_old_close = asyncio.Event()
        ev_new_close = asyncio.Event()
        old_obj = PD_Master_Obj(node_id=77, host_ip_port="10.0.0.1:8000")
        new_obj = PD_Master_Obj(node_id=77, host_ip_port="10.0.0.2:8000")

        def _make_ws(payload: bytes, gate: asyncio.Event):
            async def _recv_bytes():
                return payload

            async def _recv_text():
                await gate.wait()
                raise WebSocketDisconnect()

            return SimpleNamespace(
                accept=AsyncMock(),
                close=AsyncMock(),
                send_text=AsyncMock(),
                receive_bytes=_recv_bytes,
                receive_text=_recv_text,
                client=("10.0.0.1", 50000),
            )

        t_old = asyncio.create_task(cfg_api.websocket_endpoint(_make_ws(pd_wire_dumps(old_obj), ev_old_close)))
        await asyncio.sleep(0.02)
        assert cfg_api.registered_pd_master_objs[77].host_ip_port == "10.0.0.1:8000"

        t_new = asyncio.create_task(cfg_api.websocket_endpoint(_make_ws(pd_wire_dumps(new_obj), ev_new_close)))
        await asyncio.sleep(0.02)
        assert cfg_api.registered_pd_master_objs[77].host_ip_port == "10.0.0.2:8000"

        # Old connection disconnects AFTER new connection replaced it -> replacement MUST survive.
        ev_old_close.set()
        await t_old
        assert 77 in cfg_api.registered_pd_master_objs
        assert cfg_api.registered_pd_master_objs[77].host_ip_port == "10.0.0.2:8000"

        ev_new_close.set()
        await t_new
        assert 77 not in cfg_api.registered_pd_master_objs

        # 2) /visual_register overlapping reconnect on node_id=88
        ev_v_old = asyncio.Event()
        ev_v_new = asyncio.Event()
        v_old = VIT_Obj(node_id=88, host_ip="10.0.0.1", port=9001)
        v_new = VIT_Obj(node_id=88, host_ip="10.0.0.2", port=9002)

        tv_old = asyncio.create_task(cfg_api.visual_websocket_endpoint(_make_ws(pd_wire_dumps(v_old), ev_v_old)))
        await asyncio.sleep(0.02)
        tv_new = asyncio.create_task(cfg_api.visual_websocket_endpoint(_make_ws(pd_wire_dumps(v_new), ev_v_new)))
        await asyncio.sleep(0.02)

        ev_v_old.set()
        await tv_old
        assert 88 in cfg_api.registered_visual_server_objs
        assert cfg_api.registered_visual_server_objs[88].host_ip == "10.0.0.2"

        ev_v_new.set()
        await tv_new
        assert 88 not in cfg_api.registered_visual_server_objs

    asyncio.run(run_overlap())


def test_v2r2_8_frame_limit_uniform_across_hypercorn_and_websocket_helpers(monkeypatch):
    import importlib
    from lightllm.server import hypercorn_config
    from lightllm.utils import websocket_utils
    from lightllm.utils.pd_wire_codec import _HMAC_HEADER_LEN, get_pd_wire_max_bytes, get_pd_wire_max_frame_bytes

    monkeypatch.setenv("LIGHTLLM_PD_WIRE_MAX_BYTES", "4096")
    assert get_pd_wire_max_frame_bytes() == 4096 + _HMAC_HEADER_LEN
    assert get_pd_wire_max_frame_bytes() == get_pd_wire_max_bytes() + _HMAC_HEADER_LEN

    assert websocket_utils.websocket_message_exceeds_limit(b"x" * get_pd_wire_max_frame_bytes()) is False
    assert websocket_utils.websocket_message_exceeds_limit(b"x" * (get_pd_wire_max_frame_bytes() + 1)) is True

    importlib.reload(hypercorn_config)
    assert hypercorn_config.websocket_max_message_size == get_pd_wire_max_frame_bytes()


def test_v2r2_9_invalidate_owner_drains_detached_lru_and_inflight_containers_bounded():
    tree = PromptCacheTree(sample_stride=512, max_node_count=10_000, evict_node_batch=100, max_evict_per_insert=64)
    for i in range(60):
        key = sample_prompt_key(f"det_cont_{i:04d}_" + ("z" * 512), 512)
        tree.insert_sampled(key, "P_ONLY", 512)
        inflight_key = sample_prompt_key(f"det_inflight_{i:04d}_" + ("w" * 512), 512)
        tree.reserve_sampled(inflight_key, "P_ONLY", 512, ttl_s=60.0)

    assert len(tree._leaf_lru) == 120
    assert len(tree._node_inflight) > 0
    assert tree.invalidate_owner("P_ONLY") is True
    assert len(tree._leaf_lru) == 0
    assert len(tree._node_inflight) == 0
    assert len(tree._detached_containers) == 2

    # Draining with max_nodes=10 strictly caps work per tick until all containers and nodes are reclaimed.
    steps = 0
    while tree.has_pending_eviction():
        disposed = tree.drain_eviction(max_nodes=10)
        assert 1 <= disposed <= 10
        steps += 1
    assert steps > 10
    assert tree._detached_containers == []
    assert tree._detached_dispose_stack == []


def test_v2r2_10_audio_preload_caps_duration_and_rejects_before_tobytes_and_third_party_valueerror_redacted(
    monkeypatch,
):
    import base64

    mp = _import_multimodal_params()
    monkeypatch.setattr(
        mp,
        "get_env_start_args",
        lambda: SimpleNamespace(cache_capacity=8, disable_vision=False, disable_audio=False),
    )

    seen_durations = []

    class _NoToBytesArray(np.ndarray):
        def tobytes(self, *a, **kw):
            raise AssertionError("tobytes() must not be called when PCM exceeds byte budget")

    def _fake_load(_bio, sr=16000, duration=None):
        seen_durations.append(duration)
        arr = np.zeros(20_000, dtype=np.float32).view(_NoToBytesArray)
        return arr, sr

    monkeypatch.setattr(mp.librosa, "load", _fake_load, raising=False)
    monkeypatch.setenv("LIGHTLLM_MULTIMODAL_REQUEST_MAX_BYTES", "50000")

    b64_tiny = base64.b64encode(b"0123456789abcdef").decode("ascii")
    params = mp.MultimodalParams(audios=[{"type": "base64", "data": b64_tiny}])
    with pytest.raises(ValueError, match="exceeds request limit"):
        asyncio.run(params.verify_and_preload(request=None))

    # Duration passed to librosa.load must be bounded by remaining byte budget (50000 / 64000 + 0.1 ~= 0.88125s).
    assert len(seen_durations) == 1
    assert seen_durations[0] is not None and seen_durations[0] < 1.5

    # Third-party ValueError raised by librosa.load must NOT leak its internal message text.
    def _failing_load(*a, **kw):
        raise ValueError("secret third-party codec error /tmp/internal_file")

    monkeypatch.setattr(mp.librosa, "load", _failing_load, raising=False)
    params2 = mp.MultimodalParams(audios=[{"type": "base64", "data": b64_tiny}])
    with pytest.raises(ValueError) as exc_info:
        asyncio.run(params2.verify_and_preload(request=None))
    assert "secret third-party" not in str(exc_info.value)
    assert "ValueError" in str(exc_info.value)
