import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from easydict import EasyDict

from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.core.objs import StopStrMatchMode, FinishStatus, SamplingParams
from lightllm.server.httpserver_for_pd_master.pd_selector import pd_node_stats_client
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.httpserver_for_pd_master.pd_selector import prompt_cache_tree_client
from lightllm.utils.error_utils import ServerBusyError


@pytest.fixture(autouse=True)
def local_pd_master_clients(monkeypatch):
    start_args = SimpleNamespace(httpserver_workers=1)
    monkeypatch.setattr(pd_node_stats_client, "get_env_start_args", lambda: start_args)
    monkeypatch.setattr(
        prompt_cache_tree_client,
        "get_env_start_args",
        lambda: start_args,
    )


def test_pd_node_self_request_limit_cli_defaults_to_enabled_and_can_be_disabled():
    parser = make_argument_parser()

    assert parser.parse_args([]).disable_pd_node_self_request_limit is False
    assert parser.parse_args(["--disable_pd_node_self_request_limit"]).disable_pd_node_self_request_limit is True
    assert StartArgs().disable_pd_node_self_request_limit is False


def test_pd_cache_high_priority_cli_defaults_to_enabled_and_can_be_disabled():
    parser = make_argument_parser()

    assert parser.parse_args([]).disable_pd_cache_high_priority is False
    assert parser.parse_args(["--disable_pd_cache_high_priority"]).disable_pd_cache_high_priority is True
    assert StartArgs().disable_pd_cache_high_priority is False


@pytest.mark.parametrize("running_request_count", [0, 127, 128, 129])
def test_pd_master_request_slot_enforces_configured_limit(running_request_count):
    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(running_max_req_size=128)
    manager.running_request_count = running_request_count

    if running_request_count < 128:
        asyncio.run(manager._wait_for_pd_master_request_slot())
    else:
        with pytest.raises(ServerBusyError) as exc_info:
            asyncio.run(manager._wait_for_pd_master_request_slot())
        assert exc_info.value.status_code == 429
    assert manager.running_request_count == running_request_count


def test_pd_master_admission_limits_concurrency_and_releases_cancelled_requests():
    async def run():
        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        manager.args = StartArgs(running_max_req_size=128)
        manager.running_request_count = 0
        entered = 0
        blocked = asyncio.Event()

        async def generate(*args):
            nonlocal entered
            entered += 1
            await asyncio.sleep(0)
            yield b"result"
            await blocked.wait()

        manager._generate_choices = generate
        generators = [manager._generate(None, None, None, None) for _ in range(129)]
        try:
            results = await asyncio.gather(*(g.__anext__() for g in generators), return_exceptions=True)
            assert results.count(b"result") == 128
            rejected = [result for result in results if isinstance(result, ServerBusyError)]
            assert len(rejected) == 1
            assert rejected[0].status_code == 429
            assert entered == manager.running_request_count == 128

            pending = asyncio.create_task(generators[0].__anext__())
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert manager.running_request_count == 127

            replacement = manager._generate(None, None, None, None)
            generators.append(replacement)
            assert await replacement.__anext__() == b"result"
            assert manager.running_request_count == 128
        finally:
            await asyncio.gather(*(g.aclose() for g in generators))
        assert manager.running_request_count == 0

    asyncio.run(run())


def test_pd_master_admission_returns_http_429_before_generation(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from lightllm.server import api_stream_obj
    from lightllm.server.api_http import g_objs, server_busy_exception_handler
    from lightllm.server.api_openai import _safe_stream_wrapper

    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.args = StartArgs(running_max_req_size=128)
    manager.running_request_count = 128
    manager._generate_choices = Mock()
    monkeypatch.setattr(api_stream_obj, "get_env_start_args", lambda: manager.args)
    monkeypatch.setattr(g_objs, "metric_client", Mock())
    app = FastAPI()
    app.add_exception_handler(ServerBusyError, server_busy_exception_handler)

    @app.get("/")
    async def stream():
        return api_stream_obj.CustomStreamingResponse(
            _safe_stream_wrapper(manager._generate(None, None, None, None)), media_type="text/event-stream"
        )

    response = TestClient(app).get("/")
    assert response.status_code == 429
    assert response.json()["error"]["type"] == "RateLimitError"
    manager._generate_choices.assert_not_called()
    assert manager.running_request_count == 128


def test_pd_master_zero_busy_retry_timeout_attempts_generation_once():
    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.enable_pd_node_self_request_limit = True
    manager.pd_node_busy_retry_timeout_seconds = 0
    attempts = 0

    async def generate(*args, prompt_ids_for_p=None):
        assert prompt_ids_for_p is None
        nonlocal attempts
        attempts += 1
        raise ServerBusyError("decode node is full")
        yield

    manager._generate_one_attempt = generate

    async def consume():
        return [result async for result in manager._generate_one("prompt", None, None, None, 0, 1, 1)]

    with pytest.raises(ServerBusyError, match="decode node is full"):
        asyncio.run(consume())
    assert attempts == 1


def test_auto_set_response_parsers_from_qwen35_model_config(tmp_path):
    from lightllm.utils.config_utils import auto_set_response_parsers

    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    args = StartArgs(model_dir=str(tmp_path))

    auto_set_response_parsers(args)

    assert args.tool_call_parser == "qwen3_coder"
    assert args.reasoning_parser == "qwen3"


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v3", "deepseek_v31", "deepseek_v32"])
@pytest.mark.parametrize(
    ("template_kwargs", "effort", "expected_v4", "expected_v3"),
    [
        (None, None, True, False),
        ({"thinking": False}, None, False, False),
        ({"thinking": True}, None, True, True),
        (None, "none", False, False),
        (None, "high", True, False),
        ({"thinking": False}, "high", False, False),
    ],
)
def test_deepseek_auto_parser_preserves_default_and_explicit_thinking(
    tmp_path, monkeypatch, model_type, template_kwargs, effort, expected_v4, expected_v3
):
    from lightllm.server import api_openai, build_prompt
    from lightllm.utils.config_utils import auto_set_response_parsers

    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    args = StartArgs(model_dir=str(tmp_path))
    auto_set_response_parsers(args)
    is_v4 = model_type == "deepseek_v4"
    assert args.reasoning_parser == ("deepseek-v4" if is_v4 else "deepseek-v3")
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(build_prompt, "tokenizer_supports_force_thinking", lambda: True)
    request = SimpleNamespace(chat_template_kwargs=template_kwargs, reasoning_effort=effort)
    assert api_openai._is_force_thinking_mode(request) is (expected_v4 if is_v4 else expected_v3)


def test_auto_set_response_parsers_preserves_explicit_values(tmp_path):
    from lightllm.utils.config_utils import auto_set_response_parsers

    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    args = StartArgs(
        model_dir=str(tmp_path),
        tool_call_parser="llama3",
        reasoning_parser="deepseek-r1",
    )

    auto_set_response_parsers(args)

    assert args.tool_call_parser == "llama3"
    assert args.reasoning_parser == "deepseek-r1"


def test_get_server_info_serializes_runtime_easydict(monkeypatch):
    from lightllm.server import api_http

    runtime_args = EasyDict(
        model_name="qwen35_0.8b",
        tool_call_parser="qwen3_coder",
        reasoning_parser="qwen3",
    )
    monkeypatch.setattr(api_http.g_objs, "args", runtime_args)

    assert api_http.get_server_info() == dict(runtime_args)


@pytest.mark.parametrize(
    "runtime,worker_ports",
    [(False, None), (True, None), (True, [8100, 8101])],
)
def test_pd_master_server_info_reports_worker_ports_without_changing_start_args(monkeypatch, runtime, worker_ports):
    from lightllm.server import api_http

    worker_count = 1 if worker_ports is None else len(worker_ports)
    start_args = StartArgs(
        run_mode="pd_master",
        httpserver_workers=worker_count,
        pd_node_id=100,
    )
    original = vars(start_args).copy()
    args = EasyDict(original) if runtime else start_args
    monkeypatch.setattr(api_http.g_objs, "args", args)
    if worker_ports is not None:
        monkeypatch.setattr(
            api_http,
            "get_shm_port_args",
            lambda: SimpleNamespace(pd_master_multi_ports=worker_ports),
        )

    expected_ports = worker_ports or [start_args.port]
    assert api_http.get_server_info() == {
        **(original if runtime else asdict(start_args)),
        "pd_master_multi_ports": expected_ports,
    }
    assert (dict(args) if runtime else vars(args)) == original


def test_get_server_info_serializes_start_args_dataclass(monkeypatch):
    from lightllm.server import api_http

    start_args = StartArgs(model_name="qwen35_0.8b")
    monkeypatch.setattr(api_http.g_objs, "args", start_args)

    server_info = api_http.get_server_info()
    assert server_info["model_name"] == "qwen35_0.8b"
    assert server_info["run_mode"] == "normal"


def test_pd_master_models_endpoint_has_created_timestamp(monkeypatch):
    from lightllm.server import api_http

    args = StartArgs(run_mode="pd_master", model_dir="/tmp/test-model", model_name="test-model")
    manager = SimpleNamespace(get_real_supported_max_req_total_len=lambda: 1024, metric_client=object())
    monkeypatch.setattr(api_http, "init_tokenizer", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(api_http.SamplingParams, "load_generation_cfg", lambda _model_dir: None)
    monkeypatch.setattr(api_http.CompletionRequest, "load_generation_cfg", lambda _model_dir: None)
    monkeypatch.setattr(api_http.ChatCompletionRequest, "load_generation_cfg", lambda _model_dir: None)
    monkeypatch.setattr(api_http, "MetricClient", lambda _port: object())
    monkeypatch.setattr(api_http, "get_shm_port_args", lambda: SimpleNamespace(metric_port=1234))
    monkeypatch.setattr(api_http, "HttpServerManagerForPDMaster", lambda args: manager)
    monkeypatch.setattr(api_http, "get_unique_server_name", lambda: "test-server")
    monkeypatch.setattr(api_http.setproctitle, "setproctitle", lambda _title: None)
    monkeypatch.setattr(api_http.time, "time", lambda: 1234.9)

    global_objs = api_http.G_Objs()
    global_objs.set_args(args)
    monkeypatch.setattr(api_http, "g_objs", global_objs)

    response = asyncio.run(api_http.get_models(None))
    assert response.data[0].created == 1234


def test_elastic_pd_nodes_are_ready_with_at_least_one_node_of_each_role():
    manager = PDManager(StartArgs(pd_master_mode="elastic"))
    assert manager.is_pd_nodes_ready() is False

    manager.prefill_nodes = [object()]
    assert manager.is_pd_nodes_ready() is False

    manager.decode_nodes = [object()]
    assert manager.is_pd_nodes_ready() is True

    manager.prefill_nodes.append(object())
    manager.decode_nodes.append(object())
    assert manager.is_pd_nodes_ready() is True


def test_fixed_pd_nodes_are_ready_only_with_exact_node_counts():
    manager = PDManager(StartArgs(pd_master_mode="2p1d"))
    assert manager.is_pd_nodes_ready() is False

    manager.prefill_nodes = [SimpleNamespace(client_ip_port="p1:8000"), SimpleNamespace(client_ip_port="p2:8000")]
    manager.decode_nodes = [object()]
    assert manager.is_pd_nodes_ready() is True

    manager.decode_nodes.append(object())
    assert manager.is_pd_nodes_ready() is False


@pytest.mark.parametrize("mode", ["flex", "xpxd", "1p1"])
def test_malformed_pd_master_mode_is_not_ready(mode):
    manager = PDManager(StartArgs(pd_master_mode=mode))
    assert manager.is_pd_nodes_ready() is False


def test_pd_master_readiness_endpoint_uses_pd_node_readiness(monkeypatch):
    from lightllm.server import api_http

    args = StartArgs(run_mode="pd_master", pd_master_mode="elastic")
    pd_manager = PDManager(args)
    monkeypatch.setattr(api_http.g_objs, "args", args)
    monkeypatch.setattr(api_http.g_objs, "httpserver_manager", SimpleNamespace(pd_manager=pd_manager))

    response = api_http.readiness()
    assert response.status_code == 503
    assert json.loads(response.body) == {"status": "not ready"}

    pd_manager.prefill_nodes = [object()]
    pd_manager.decode_nodes = [object()]
    response = api_http.readiness()
    assert response.status_code == 200
    assert json.loads(response.body) == {"status": "ok"}


def test_pd_manager_checks_all_connected_node_health(monkeypatch):
    from lightllm.server.httpserver_for_pd_master import manager as manager_module

    requested_urls = []
    responses = {
        "http://10.0.0.1:8000/health": SimpleNamespace(status_code=200),
        "http://10.0.0.2:8000/health": SimpleNamespace(status_code=200),
    }

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            assert kwargs == {"timeout": 8, "trust_env": False}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

        async def get(self, url):
            requested_urls.append(url)
            result = responses[url]
            if isinstance(result, BaseException):
                raise result
            return result

    monkeypatch.setattr(manager_module.httpx, "AsyncClient", FakeAsyncClient)

    manager = PDManager(StartArgs())
    manager.prefill_nodes = [SimpleNamespace(mode="prefill", client_ip_port="10.0.0.1:8000")]
    manager.decode_nodes = [SimpleNamespace(mode="decode", client_ip_port="10.0.0.2:8000")]

    assert asyncio.run(manager.check_pd_nodes_health()) is True
    assert set(requested_urls) == set(responses)

    responses["http://10.0.0.2:8000/health"] = SimpleNamespace(status_code=503)
    assert asyncio.run(manager.check_pd_nodes_health()) is False

    responses["http://10.0.0.2:8000/health"] = RuntimeError("connection failed")
    assert asyncio.run(manager.check_pd_nodes_health()) is False


def test_pd_manager_without_connected_nodes_is_healthy():
    manager = PDManager(StartArgs())
    assert asyncio.run(manager.check_pd_nodes_health()) is True


@pytest.mark.parametrize(
    ("prefill_nodes", "decode_nodes"),
    [([], [object()]), ([object()], [])],
)
def test_pd_manager_returns_service_unavailable_when_a_node_role_is_empty(prefill_nodes, decode_nodes):
    manager = PDManager(StartArgs())
    manager.prefill_nodes = prefill_nodes
    manager.decode_nodes = decode_nodes

    with pytest.raises(ServerBusyError) as exc_info:
        asyncio.run(manager.select_p_d_node("prompt", None, None))

    assert exc_info.value.status_code == 503
    assert "PD nodes unavailable" in exc_info.value.message


@pytest.mark.parametrize(
    "master_policy,node_policy",
    [("early", "last_chunk"), ("prefill_complete", "early"), ("prefill_complete", "last_chunk")],
)
def test_shared_pd_pool_uses_one_resource_acquisition_order(master_policy, node_policy):
    args = StartArgs(pd_decode_allocation_policy=master_policy)
    manager = PDManager(args)
    info = {
        "node_id": 1,
        "client_ip_port": "10.0.0.1:8000",
        "mode": "prefill",
        "start_args": vars(
            StartArgs(
                config_server_host="10.0.0.2",
                config_server_port=9000,
                pd_trans_mode="nixl",
                pd_decode_allocation_policy=node_policy,
            )
        ),
    }
    if master_policy == "early" or node_policy == "early":
        with pytest.raises(ValueError, match="agree on early or deferred"):
            manager.register_pd(info, websocket=object())
        assert not manager.prefill_nodes
    else:
        manager.register_pd(info, websocket=object())
        assert len(manager.prefill_nodes) == 1


def test_prefill_registration_preserves_existing_inflight_prompt_chars():
    args = StartArgs()
    manager = PDManager(args)

    def register_prefill(node_id, client_ip_port):
        manager.register_pd(
            {
                "node_id": node_id,
                "client_ip_port": client_ip_port,
                "mode": "prefill",
                "start_args": {
                    "max_req_total_len": args.max_req_total_len,
                    "max_image_pixels": args.max_image_pixels,
                    "disable_image_resize": args.disable_image_resize,
                },
            },
            websocket=object(),
        )

    register_prefill(1, "10.0.0.1:8000")
    manager.prefill_nodes[0].dispatched_prompt_chars = 1234
    manager.prefill_nodes[0].dispatched_req_num = 12

    register_prefill(2, "10.0.0.2:8000")

    assert [node.dispatched_prompt_chars for node in manager.prefill_nodes] == [1234, 0]
    assert [node.dispatched_req_num for node in manager.prefill_nodes] == [12, 0]


def test_prefill_reconnection_preserves_other_nodes_inflight_prompt_chars():
    args = StartArgs()
    manager = PDManager(args)

    def pd_info(node_id, client_ip_port):
        return {
            "node_id": node_id,
            "client_ip_port": client_ip_port,
            "mode": "prefill",
            "start_args": {
                "max_req_total_len": args.max_req_total_len,
                "max_image_pixels": args.max_image_pixels,
                "disable_image_resize": args.disable_image_resize,
            },
        }

    manager.register_pd(pd_info(1, "10.0.0.1:8000"), websocket=object())
    manager.register_pd(pd_info(2, "10.0.0.2:8000"), websocket=object())
    manager.prefill_nodes[0].dispatched_prompt_chars = 100
    manager.prefill_nodes[1].dispatched_prompt_chars = 200
    manager.prefill_nodes[0].dispatched_req_num = 1
    manager.prefill_nodes[1].dispatched_req_num = 2

    manager.register_pd(pd_info(3, "10.0.0.2:8000"), websocket=object())

    assert [node.client_ip_port for node in manager.prefill_nodes] == ["10.0.0.1:8000", "10.0.0.2:8000"]
    assert [node.dispatched_prompt_chars for node in manager.prefill_nodes] == [100, 0]
    assert [node.dispatched_req_num for node in manager.prefill_nodes] == [1, 0]


def test_pd_master_inference_health_matches_normal_node_semantics(monkeypatch):
    monkeypatch.setattr("lightllm.server.httpserver_for_pd_master.manager.time.time", lambda: 1000)
    manager = SimpleNamespace(
        health_timeout=200,
        latest_success_infer_time=900,
        running_request_count=1,
        req_id_to_out_inf={1: object()},
    )

    assert HttpServerManagerForPDMaster.is_healthy(manager) is True

    manager.latest_success_infer_time = 700
    assert HttpServerManagerForPDMaster.is_healthy(manager) is False

    manager.running_request_count = 0
    manager.req_id_to_out_inf.clear()
    assert HttpServerManagerForPDMaster.is_healthy(manager) is True


def test_pd_master_restores_request_count_when_preload_fails():
    class FailingMultimodalParams:
        async def verify_and_preload(self, request):
            raise RuntimeError("preload failed")

    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.args = SimpleNamespace(
        running_max_req_size=128, reasoning_parser=None, enable_rl=False, enable_return_routed_experts=False
    )
    manager.running_request_count = 0

    params = SamplingParams()
    params.init(None)

    async def consume_generate():
        async for _ in manager.generate("prompt", params, FailingMultimodalParams(), None):
            pass

    with pytest.raises(RuntimeError, match="preload failed"):
        asyncio.run(consume_generate())

    assert manager.running_request_count == 0


@pytest.mark.parametrize("parser", [None, "qwen3"])
@pytest.mark.parametrize("enabled", [False, True])
def test_pd_master_request_count_covers_async_generator_lifecycle(monkeypatch, parser, enabled):
    monkeypatch.setenv("LIGHTLLM_STOP_IN_REASONING", "1" if enabled else "0")
    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.args = SimpleNamespace(
        running_max_req_size=128, reasoning_parser=None, enable_rl=False, enable_return_routed_experts=False
    )
    manager.running_request_count = 0
    manager.args.reasoning_parser = parser
    inner_generator_closed = False

    async def fake_generate(prompt, sampling_params, multimodal_params, request):
        nonlocal inner_generator_closed
        try:
            assert manager.running_request_count == 1
            yield "result"
        finally:
            inner_generator_closed = True

    manager._generate_choices = fake_generate

    async def consume_one_result_and_close():
        params = SamplingParams()
        params.init(None)
        results_generator = manager.generate(None, params, None, None)
        assert await results_generator.__anext__() == "result"
        assert manager.running_request_count == 1
        await results_generator.aclose()

    asyncio.run(consume_one_result_and_close())
    assert manager.running_request_count == 0
    assert inner_generator_closed is True


@pytest.mark.parametrize("include", [False, True])
def test_pd_master_forwards_filtered_choices(include):
    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.args = SimpleNamespace(
        running_max_req_size=128, reasoning_parser=None, enable_rl=False, enable_return_routed_experts=False
    )
    manager.running_request_count = 0
    manager.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [ord(c) for c in text])
    params = SamplingParams()
    params.init(manager.tokenizer, stop_sequences="END", n=2, best_of=2, include_stop_str_in_output=include)

    async def fake_generate(*args):
        # Prefill's first token and subsequent decode tokens arrive in one stream.
        yield 80, "first", {"id": 1}, FinishStatus()
        yield 81, "second", {"id": 2}, FinishStatus()
        yield 80, "END" if include else "", {"id": 3}, FinishStatus(FinishStatus.FINISHED_STOP)
        yield 81, "EN", {"id": 4}, FinishStatus(FinishStatus.FINISHED_LENGTH)

    manager._generate_choices = fake_generate

    async def collect():
        return [result async for result in manager.generate("prompt", params, None, None)]

    results = asyncio.run(collect())
    assert "".join(result[1] for result in results if result[0] == 80) == ("firstEND" if include else "first")
    assert "".join(result[1] for result in results if result[0] == 81) == "secondEN"
    assert sorted(result[2]["id"] for result in results) == [1, 2, 3, 4]
    assert manager.running_request_count == 0


def test_fixed_pd_master_health_endpoint_combines_ready_and_health_status(monkeypatch):
    from lightllm.server import api_http

    args = StartArgs(run_mode="pd_master", pd_master_mode="2p1d")
    pd_manager = PDManager(args)
    pd_node_health_results = iter([True, False])
    pd_node_health_check_count = 0

    async def check_pd_nodes_health():
        nonlocal pd_node_health_check_count
        pd_node_health_check_count += 1
        return next(pd_node_health_results)

    pd_manager.check_pd_nodes_health = check_pd_nodes_health
    httpserver_manager = SimpleNamespace(pd_manager=pd_manager, is_healthy=lambda: True)
    monkeypatch.setattr(api_http.g_objs, "args", args)
    monkeypatch.setattr(api_http.g_objs, "httpserver_manager", httpserver_manager)

    response = asyncio.run(api_http.healthcheck(None))
    assert response.status_code == 503
    assert json.loads(response.body) == {
        "message": "Error",
        "pd_master_mode": "2p1d",
        "inference_healthy": True,
        "pd_nodes_ready": False,
        "pd_nodes_healthy": False,
        "registered_prefill_nodes": 0,
        "registered_decode_nodes": 0,
    }
    assert pd_node_health_check_count == 0

    pd_manager.prefill_nodes = [SimpleNamespace(client_ip_port="p1:8000"), SimpleNamespace(client_ip_port="p2:8000")]
    pd_manager.decode_nodes = [object()]
    response = asyncio.run(api_http.healthcheck(None))
    assert response.status_code == 200
    assert json.loads(response.body)["message"] == "Ok"
    assert json.loads(response.body)["pd_nodes_ready"] is True
    assert pd_node_health_check_count == 1

    response = asyncio.run(api_http.healthcheck(None))
    assert response.status_code == 503
    assert json.loads(response.body)["pd_nodes_healthy"] is False
    assert pd_node_health_check_count == 2

    httpserver_manager.is_healthy = lambda: False
    response = asyncio.run(api_http.healthcheck(None))
    assert response.status_code == 503
    assert json.loads(response.body)["inference_healthy"] is False
    assert pd_node_health_check_count == 2


def test_elastic_pd_master_health_does_not_check_individual_pd_nodes(monkeypatch):
    from lightllm.server import api_http

    args = StartArgs(run_mode="pd_master", pd_master_mode="elastic")
    pd_manager = PDManager(args)
    pd_manager.prefill_nodes = [object()]
    pd_manager.decode_nodes = [object()]

    async def unexpected_pd_node_health_check():
        raise AssertionError("elastic mode must not check individual PD node health")

    pd_manager.check_pd_nodes_health = unexpected_pd_node_health_check
    httpserver_manager = SimpleNamespace(pd_manager=pd_manager, is_healthy=lambda: True)
    monkeypatch.setattr(api_http.g_objs, "args", args)
    monkeypatch.setattr(api_http.g_objs, "httpserver_manager", httpserver_manager)

    response = asyncio.run(api_http.healthcheck(None))
    response_body = json.loads(response.body)
    assert response.status_code == 200
    assert response_body["message"] == "Ok"
    assert "pd_nodes_healthy" not in response_body


@pytest.mark.parametrize(
    "run_mode,start_name,workers",
    [
        ("pd_master", "pd_master_start", 1),
        ("pd_master", "pd_master_multi_worker_start", 2),
        ("prefill", "_launch_subprocesses", 1),
        ("decode", "_launch_subprocesses", 1),
    ],
)
@pytest.mark.parametrize("feature", ["enable_rl", "enable_return_routed_experts", "enable_prompt_logprobs"])
def test_pd_rejects_final_metadata_features_before_startup(monkeypatch, run_mode, start_name, workers, feature):
    from lightllm.server import api_start

    def unexpected_startup(*args, **kwargs):
        pytest.fail("Unsupported PD features must be rejected before process setup")

    monkeypatch.setattr(api_start.mp, "set_start_method", unexpected_startup)
    start = getattr(api_start, start_name)
    with pytest.raises(ValueError, match="PD mode does not support"):
        start(StartArgs(run_mode=run_mode, httpserver_workers=workers, **{feature: True}))


@pytest.mark.parametrize("workers", [1, 2, 0])
def test_pd_master_cli_dispatches_to_the_requested_startup_mode(monkeypatch, workers):
    from lightllm.server import api_server, api_start

    single, multiple = Mock(), Mock()
    monkeypatch.setattr(api_start, "pd_master_start", single)
    monkeypatch.setattr(api_start, "pd_master_multi_worker_start", multiple)
    monkeypatch.setattr(api_server, "set_log_node_role", Mock())
    monkeypatch.setattr(api_server.torch.multiprocessing, "set_start_method", Mock())
    args = StartArgs(run_mode="pd_master", httpserver_workers=workers)

    if workers == 0:
        with pytest.raises(ValueError, match="httpserver_workers.*at least 1"):
            api_server.launch_server(args)
        single.assert_not_called()
        multiple.assert_not_called()
    else:
        api_server.launch_server(args)
        expected, unexpected = (single, multiple) if workers == 1 else (multiple, single)
        expected.assert_called_once_with(args)
        unexpected.assert_not_called()


def test_multiworker_preflight_failure_precedes_environment_and_process_initialization(monkeypatch):
    from lightllm.server import api_start
    from lightllm.server.httpserver_for_pd_master import multiprocess

    preflight = Mock(side_effect=ValueError("preflight rejected"))
    configure = Mock(side_effect=AssertionError("Environment setup must follow preflight"))
    launch = Mock(side_effect=AssertionError("Process startup must follow preflight"))
    monkeypatch.setattr(multiprocess, "validate_multiprocess_pd_master_args", preflight)
    monkeypatch.setattr(multiprocess, "start_multiprocess_pd_master", launch)
    monkeypatch.setattr(api_start, "_set_envs_and_config", configure)
    args = StartArgs(run_mode="pd_master", httpserver_workers=2)

    with pytest.raises(ValueError, match="preflight rejected"):
        api_start.pd_master_multi_worker_start(args)

    preflight.assert_called_once_with(args)
    configure.assert_not_called()
    launch.assert_not_called()


def test_multiworker_starts_required_services_in_order(monkeypatch):
    from lightllm.server import api_start
    from lightllm.server.httpserver_for_pd_master import multiprocess
    from lightllm.server.httpserver_for_pd_master.pd_selector import pd_node_stats_server
    from lightllm.server.httpserver_for_pd_master.pd_selector import prompt_cache_tree_server

    args = StartArgs(run_mode="pd_master", port=8000, httpserver_workers=2)
    ports = SimpleNamespace(
        close=Mock(),
        metric_port=8104,
        pd_master_multi_ports=[8100, 8101],
    )
    metric_server = Mock(name="metric_server")
    request_id_server = Mock(name="request_id_server")
    stats_server = Mock(name="stats_server")
    tree_server = Mock(name="tree_server")
    started_services = []
    manager = Mock()
    manager.start_submodule_processes.side_effect = lambda *, start_funcs, start_args: started_services.append(
        start_funcs[0]
    )
    launch = Mock(return_value="completed")
    publish = Mock()
    read_start_args = Mock()
    validate_ports = Mock()

    monkeypatch.setattr(api_start, "process_manager", manager)
    monkeypatch.setattr(api_start, "start_metric_manager", metric_server)
    monkeypatch.setattr(api_start, "start_req_id_generator_server", request_id_server)
    monkeypatch.setattr(api_start, "_set_envs_and_config", Mock())
    monkeypatch.setattr(api_start, "set_unique_server_name", Mock())
    monkeypatch.setattr(api_start, "auto_set_max_req_total_len", Mock())
    monkeypatch.setattr(api_start, "auto_set_response_parsers", Mock())
    monkeypatch.setattr(api_start, "set_env_start_args", publish)
    monkeypatch.setattr(api_start, "get_env_start_args", read_start_args)
    monkeypatch.setattr(api_start, "get_shm_port_args", Mock(return_value=ports))
    monkeypatch.setattr(api_start, "validate_ports", validate_ports)
    monkeypatch.setattr(multiprocess, "validate_multiprocess_pd_master_args", Mock(return_value="haproxy"))
    monkeypatch.setattr(multiprocess, "start_multiprocess_pd_master", launch)
    monkeypatch.setattr(pd_node_stats_server, "start_pd_node_stats_server", stats_server)
    monkeypatch.setattr(prompt_cache_tree_server, "start_prompt_cache_tree_server", tree_server)

    assert api_start.pd_master_multi_worker_start(args) == "completed"
    assert started_services == [metric_server, request_id_server, stats_server, tree_server]
    manager.setup_exit_controller.assert_called_once_with()
    manager.terminate_all_processes.assert_not_called()
    ports.close.assert_not_called()
    multiprocess.validate_multiprocess_pd_master_args.assert_called_once_with(args)
    publish.assert_called_once_with(args)
    read_start_args.cache_clear.assert_called_once_with()
    api_start.get_shm_port_args.assert_called_once_with(create=True)
    validate_ports.assert_called_once_with([8000, 8104, 8100, 8101])
    launch.assert_called_once_with(
        args,
        ports=ports,
        haproxy_binary="haproxy",
    )


@pytest.mark.parametrize("policy", ["prefill_complete", "last_chunk"])
def test_deferred_allocation_requires_pd_and_nixl(policy):
    import argparse

    from lightllm.server.api_cli import add_cli_args
    from lightllm.server.api_start import _validate_pd_features

    parser = add_cli_args(argparse.ArgumentParser())
    assert parser.parse_args([]).pd_decode_allocation_policy == "early"
    args = StartArgs(run_mode="pd_master", pd_decode_allocation_policy=policy)
    _validate_pd_features(args)
    args.run_mode = "decode"
    with pytest.raises(ValueError, match="NIXL"):
        _validate_pd_features(args)
    args.pd_trans_mode = "nixl"
    _validate_pd_features(args)
    args.run_mode = "pd_master"
    args.pd_prefill_ready_timeout = 0
    with pytest.raises(ValueError, match="positive and finite"):
        _validate_pd_features(args)
