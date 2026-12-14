import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from easydict import EasyDict

from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.core.objs import StopStrMatchMode, FinishStatus, SamplingParams
from lightllm.server.httpserver_for_pd_master.pd_selector import pd_node_stats_client
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.httpserver_for_pd_master.pd_selector import prompt_cache_tree_client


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


def test_pd_master_request_slot_is_reserved_noop():
    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)

    asyncio.run(manager._wait_for_pd_master_request_slot())


def test_auto_set_response_parsers_from_qwen35_model_config(tmp_path):
    from lightllm.utils.config_utils import auto_set_response_parsers

    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    args = StartArgs(model_dir=str(tmp_path))

    auto_set_response_parsers(args)

    assert args.tool_call_parser == "qwen3_coder"
    assert args.reasoning_parser == "qwen3"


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
        **original,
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


@pytest.mark.parametrize("run_mode", ["normal", "pd_master"])
def test_models_endpoint_has_created_timestamp(monkeypatch, run_mode):
    from lightllm.server import api_http

    args = StartArgs(run_mode=run_mode, model_dir="/tmp/test-model", model_name="test-model")
    manager = SimpleNamespace(
        get_real_supported_max_req_total_len=lambda: 1024, metric_client=object(), tokenizer=object()
    )
    init_tokenizer = Mock()
    monkeypatch.setattr(api_http, "init_tokenizer", init_tokenizer)
    monkeypatch.setattr(api_http.SamplingParams, "load_generation_cfg", lambda _model_dir: None)
    monkeypatch.setattr(api_http.CompletionRequest, "load_generation_cfg", lambda _model_dir: None)
    monkeypatch.setattr(api_http.ChatCompletionRequest, "load_generation_cfg", lambda _model_dir: None)
    monkeypatch.setattr(api_http, "MetricClient", lambda _port: object())
    monkeypatch.setattr(api_http, "get_shm_port_args", lambda: SimpleNamespace(metric_port=1234))
    monkeypatch.setattr(api_http, "HttpServerManagerForPDMaster", lambda args: manager)
    monkeypatch.setattr(api_http, "HttpServerManager", lambda args: manager)
    monkeypatch.setattr(api_http, "TokenLoad", lambda *_args: object())
    monkeypatch.setattr(api_http, "get_unique_server_name", lambda: "test-server")
    monkeypatch.setattr(api_http.setproctitle, "setproctitle", lambda _title: None)
    monkeypatch.setattr(api_http.time, "time", lambda: 1234.9)

    global_objs = api_http.G_Objs()
    global_objs.set_args(args)
    init_tokenizer.assert_called_once_with(args, manager.tokenizer)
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
            assert kwargs == {"timeout": 20, "trust_env": False}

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
    assert [node.dispatched_prompt_chars for node in manager.prefill_nodes] == [100, 200]
    assert [node.dispatched_req_num for node in manager.prefill_nodes] == [1, 2]


def test_pd_master_tokenizer_pool_limits_concurrency_and_skips_cancelled_work(monkeypatch):
    from lightllm.utils.envs_utils import get_pd_master_tokenizer_workers

    monkeypatch.delenv("LIGHTLLM_PD_MASTER_TOKENIZER_WORKERS", raising=False)
    get_pd_master_tokenizer_workers.cache_clear()
    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    release = threading.Event()
    started = []
    prompts = ("a", "bb", "ccc", "dddd", "eeeee", "ffffff", "ggggggg")

    async def run():
        loop = asyncio.get_running_loop()
        ready = asyncio.Queue()

        def count(prompt, *_):
            started.append(prompt)
            loop.call_soon_threadsafe(ready.put_nowait, prompt)
            assert release.wait(timeout=10)
            return len(prompt)

        manager.tokens = count
        tasks = [asyncio.create_task(manager._count_prompt_tokens(s, None, None)) for s in prompts]
        try:
            active = {await asyncio.wait_for(ready.get(), timeout=5) for _ in range(6)}
            assert active == set(prompts[:6])
            # 分词占满专用线程池时，其他默认线程池任务仍可执行。
            assert await asyncio.wait_for(asyncio.to_thread(lambda: True), timeout=2)
            tasks[6].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[6]
        finally:
            release.set()
        assert await asyncio.gather(*tasks[:6]) == [1, 2, 3, 4, 5, 6]

    try:
        asyncio.run(run())
    finally:
        get_pd_master_tokenizer_workers.cache_clear()
        pool = getattr(manager, "_tokenizer_pool", None)
        if pool is not None:
            pool.shutdown()
    assert sorted(started) == list(prompts[:6])


def test_pd_master_inference_health_matches_normal_node_semantics(monkeypatch):
    now = 900
    monkeypatch.setattr("lightllm.server.httpserver_for_pd_master.manager.time.monotonic", lambda: now)
    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.health_timeout = 200
    manager._busy_since = 700
    manager._worker_index = 0
    manager._worker_success_times = SimpleNamespace(arr=np.zeros((1,), dtype=np.float64))
    manager.running_request_count = 1
    manager.req_id_to_out_inf = {1: object()}
    manager._record_inference_progress(FinishStatus())

    now = 1100
    assert manager.is_healthy() is True
    now += 1
    for status in (
        FinishStatus.FINISHED_ERROR,
        FinishStatus.FINISHED_ABORTED,
        FinishStatus.FINISHED_PD_DECODE_CAPACITY,
    ):
        manager._record_inference_progress(FinishStatus(status))
    assert manager.is_healthy() is False

    manager.running_request_count = 0
    manager.req_id_to_out_inf.clear()
    assert manager.is_healthy() is True


def test_pd_master_restores_request_count_when_preload_fails():
    class FailingMultimodalParams:
        async def verify_and_preload(self, request):
            raise RuntimeError("preload failed")

    manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    manager.args = SimpleNamespace(reasoning_parser=None, enable_rl=False, enable_return_routed_experts=False)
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
    manager.args = SimpleNamespace(reasoning_parser=None, enable_rl=False, enable_return_routed_experts=False)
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
    manager.args = SimpleNamespace(reasoning_parser=None, enable_rl=False, enable_return_routed_experts=False)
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


def test_httpserver_workers_cli_defaults_to_unset():
    parser = make_argument_parser()
    assert parser.parse_args([]).httpserver_workers is None
    assert parser.parse_args(["--httpserver_workers", "4"]).httpserver_workers == 4


@pytest.mark.parametrize(
    ("run_mode", "workers", "dp", "nnodes", "node_rank", "expected"),
    [
        ("normal", None, 1, 1, 0, 1),
        ("prefill", None, 1, 1, 0, 2),
        ("decode", None, 1, 1, 0, 2),
        ("pd_master", None, 1, 1, 0, 1),
        ("prefill", 1, 1, 1, 0, 1),
        ("normal", 3, 1, 1, 0, 3),
        ("prefill", None, 1, 2, 0, 2),
        ("prefill", None, 1, 2, 1, 1),
        ("decode", None, 1, 2, 1, 1),
        ("normal", None, 1, 2, 1, 1),
        ("prefill", 4, 1, 2, 1, 1),
        ("decode", 4, 1, 2, 1, 1),
        ("normal", 3, 1, 2, 1, 1),
        ("decode", None, 2, 2, 1, 2),
    ],
)
def test_httpserver_workers_follow_run_mode_and_topology(
    monkeypatch, run_mode, workers, dp, nnodes, node_rank, expected
):
    from lightllm.server import api_server, api_start

    seen = {}

    def capture(args):
        seen["workers"] = args.httpserver_workers

    monkeypatch.setattr(api_start, "normal_or_p_d_start", capture)
    monkeypatch.setattr(api_start, "pd_master_start", capture)
    monkeypatch.setattr(api_start, "pd_master_multi_worker_start", capture)
    monkeypatch.setattr(api_server, "set_log_node_role", Mock())
    monkeypatch.setattr(api_server.torch.multiprocessing, "set_start_method", Mock())

    api_server.launch_server(
        StartArgs(run_mode=run_mode, httpserver_workers=workers, dp=dp, nnodes=nnodes, node_rank=node_rank)
    )
    assert seen["workers"] == expected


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
