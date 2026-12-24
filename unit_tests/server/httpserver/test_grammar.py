import asyncio
import json
import pickle
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import xgrammar as xgr

from lightllm.server.core.objs import FinishStatus
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.httpserver.grammar import OutputGrammarCompiler
from unit_tests.server.grammar_helpers import configure, reset_args_cache


@pytest.fixture(autouse=True)
def start_args(monkeypatch):
    configure(monkeypatch)


def params(compiler=None, **kwargs):
    result = SamplingParams()
    result.init(None, **kwargs)
    asyncio.run(result.verify_cpu_async(compiler))
    return result


@pytest.fixture
def http_client(compiler, monkeypatch):
    from lightllm.server import api_http, api_openai
    from lightllm.server.api_lightllm import lightllm_generate, lightllm_generate_stream

    configure(monkeypatch, run_mode="pd_master", disable_delay_response_start=True)
    generate = MagicMock(side_effect=AssertionError("Invalid request reached generation"))
    manager = SimpleNamespace(
        tokenizer=None,
        output_grammar_compiler=compiler,
        generate=generate,
        args=SimpleNamespace(enable_return_routed_experts=False),
    )
    monkeypatch.setattr(api_http.g_objs, "httpserver_manager", manager)
    monkeypatch.setattr(api_http.g_objs, "g_generate_func", lightllm_generate)
    monkeypatch.setattr(api_http.g_objs, "g_generate_stream_func", lightllm_generate_stream)
    monkeypatch.setattr(api_http.g_objs, "metric_client", SimpleNamespace(counter_inc=lambda *args: None))
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value="test"))
    monkeypatch.setattr(api_openai, "_is_force_thinking_mode", lambda request: False)
    yield httpx.AsyncClient(transport=httpx.ASGITransport(app=api_http.app), base_url="http://test")
    generate.assert_not_called()


def assert_bad_request(client, path, body):
    async def send():
        async with client:
            return await client.post(path, json=body)

    response = asyncio.run(send())
    assert response.status_code == 400, response.text
    assert response.json()["error"]["type"] == "BadRequestError"
    return response.text


@pytest.mark.parametrize("failure", ["syntax", "exception", "timeout"])
@pytest.mark.parametrize("early_headers", [False, True])
def test_compilation_failure_returns_400_before_generation(compiler, http_client, monkeypatch, failure, early_headers):
    configure(monkeypatch, disable_delay_response_start=early_headers)
    if failure == "exception":
        monkeypatch.setattr(compiler, "_compile", MagicMock(side_effect=RuntimeError("injected compiler error")))
    elif failure == "timeout":
        compiler.timeout = 0
    grammar = "[" if failure == "syntax" else "ab"
    body = {"inputs": "test", "parameters": {"regular_constraint": grammar}}
    error = assert_bad_request(http_client, "/generate_stream", body)
    assert ("timed out" if failure == "timeout" else "Failed to compile") in error


@pytest.mark.parametrize("path", ["/generate", "/generate_stream"])
@pytest.mark.parametrize("early_headers", [False, True])
@pytest.mark.parametrize("invalid_params", [{"max_new_tokens": 0}, {"do_sample": True, "top_p": 0}])
def test_invalid_sampling_params_return_400(http_client, monkeypatch, path, early_headers, invalid_params):
    configure(monkeypatch, disable_delay_response_start=early_headers)
    assert_bad_request(http_client, path, {"inputs": "test", "parameters": invalid_params})


@pytest.mark.parametrize("path", ["/generate", "/generate_stream"])
@pytest.mark.parametrize("early_headers", [False, True])
@pytest.mark.parametrize("grammar_enabled", [False, True])
def test_invalid_reasoning_end_returns_400_before_generation(
    http_client, monkeypatch, tmp_path, path, early_headers, grammar_enabled
):
    from lightllm.server import api_http

    (tmp_path / "config.json").write_text('{"vocab_size": 257}')
    configure(
        monkeypatch, reasoning_parser="qwen3", model_dir=str(tmp_path), disable_delay_response_start=early_headers
    )
    if not grammar_enabled:
        monkeypatch.setattr(api_http.g_objs.httpserver_manager, "output_grammar_compiler", None)
    body = {"inputs": "test", "parameters": {"thinking_token_budget": 0, "guided_reasoning_end": [257]}}
    error = assert_bad_request(http_client, path, body)
    assert "guided_reasoning_end token ID 257" in error


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("budget", [0, 2])
def test_gpt_oss_chat_budget_returns_400_before_generation(http_client, monkeypatch, stream, budget):
    configure(monkeypatch, reasoning_parser="gpt-oss")
    error = assert_bad_request(
        http_client,
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "test"}], "stream": stream, "thinking_token_budget": budget},
    )
    assert "thinking_token_budget is not supported by the gpt-oss" in error


@pytest.mark.parametrize("path", ["/generate", "/generate_stream"])
@pytest.mark.parametrize("budget", [0, 2])
@pytest.mark.parametrize("grammar_enabled", [False, True])
def test_gpt_oss_native_budget_returns_400_before_generation(http_client, monkeypatch, path, budget, grammar_enabled):
    configure(monkeypatch, reasoning_parser="gpt-oss")
    parameters = {"thinking_token_budget": budget, "guided_reasoning_end": [7]}
    if grammar_enabled:
        parameters["guided_grammar"] = "json"
    error = assert_bad_request(http_client, path, {"inputs": "test", "parameters": parameters})
    assert "thinking_token_budget is not supported by the gpt-oss" in error


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["syntax", "exception", "timeout"])
@pytest.mark.parametrize("early_headers", [False, True])
def test_openai_grammar_failures_return_400(compiler, http_client, monkeypatch, path, stream, failure, early_headers):
    configure(monkeypatch, disable_delay_response_start=early_headers)
    if failure == "exception":
        monkeypatch.setattr(compiler, "_compile", MagicMock(side_effect=RuntimeError("injected compiler error")))
    elif failure == "timeout":
        compiler.timeout = 0
    schema = {"type": 42} if failure == "syntax" else {"type": "object"}
    body = {
        "model": "test",
        "stream": stream,
        "response_format": {"type": "json_schema", "json_schema": {"name": "test", "schema": schema}},
    }
    body.update({"messages": [{"role": "user", "content": "test"}]} if "chat" in path else {"prompt": "test"})
    assert_bad_request(http_client, path, body)


@pytest.mark.parametrize(
    "constraint,text",
    [
        ({"guided_grammar": 'root ::= "ab"'}, b"ab"),
        ({"regular_constraint": "ab"}, b"ab"),
        ({"guided_json": {"const": "ok"}}, b'"ok"'),
    ],
)
def test_copied_and_pickled_params_get_artifact_from_compiler_cache(compiler, monkeypatch, constraint, text):
    sampling_params = params(compiler=compiler, **constraint)
    # Choices and PD continuation transport scalar parameters, then get the
    # immutable artifact from the compiler's completed-result cache.
    copied = pickle.loads(pickle.dumps(SamplingParams.from_buffer_copy(sampling_params)))
    with monkeypatch.context() as patcher:
        patcher.setattr(compiler._executor, "submit", MagicMock(side_effect=AssertionError("Cache miss")))
        patcher.setattr(xgr, "GrammarCompiler", MagicMock(side_effect=AssertionError("Backend recompiled")))
        payload = asyncio.run(copied.get_compiled_grammar(compiler))
        assert payload == asyncio.run(sampling_params.get_compiled_grammar(compiler))
        grammar = compiler.output_constraint_state_factory.get_grammar(payload)
        matcher = xgr.GrammarMatcher(grammar)
        assert all(matcher.accept_token(token) for token in text)
        assert matcher.accept_token(256) and matcher.is_terminated()
    assert "compiled_grammar" not in sampling_params.to_dict()
    assert not hasattr(copied, "compiled_grammar")
    copied.max_new_tokens = 2
    assert sampling_params.max_new_tokens != copied.max_new_tokens


def test_completed_artifact_is_returned_without_executor_work(compiler, monkeypatch):
    async def run():
        payload = await compiler.compile("regex", "ab")
        monkeypatch.setattr(
            compiler._executor, "submit", MagicMock(side_effect=AssertionError("Cache hit reached executor"))
        )
        assert await compiler.compile("regex", "ab") == payload

    asyncio.run(run())


def test_completed_artifact_cache_evicts_least_recently_used(compiler, monkeypatch):
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=compiler.tokenizer_info):
        small_compiler = OutputGrammarCompiler(object(), 257, [256], max_total_shm_bytes=2 * 4096, max_entry_bytes=4096)
    try:
        compile_grammar = MagicMock(wraps=small_compiler._compile)
        monkeypatch.setattr(small_compiler, "_compile", compile_grammar)

        async def run():
            for grammar in ("a", "b", "a", "c", "a", "b"):
                await small_compiler.compile("regex", grammar)

        asyncio.run(run())
        assert [call.args[1] for call in compile_grammar.call_args_list] == ["a", "b", "c", "b"]
    finally:
        small_compiler.shutdown()


def test_failed_compilation_is_retried_before_caching_success(compiler, monkeypatch):
    compile_grammar = MagicMock(side_effect=[RuntimeError("temporary failure"), b"compiled artifact"])
    monkeypatch.setattr(compiler, "_compile", compile_grammar)

    async def run():
        with pytest.raises(ValueError, match="temporary failure"):
            await compiler.compile("regex", "ab")
        payload = await compiler.compile("regex", "ab")
        assert payload == b"compiled artifact"
        assert await compiler.compile("regex", "ab") == payload

    asyncio.run(run())
    assert compile_grammar.call_count == 2


def test_no_grammar_does_not_use_compiler_and_none_mode_rejects_constraints():
    compiler = MagicMock(side_effect=AssertionError("Ordinary request compiled"))
    params(compiler=compiler)
    compiler.compile.assert_not_called()
    with pytest.raises(ValueError, match="output_constraint_mode xgrammar"):
        params(regular_constraint="ab")


def test_getter_uses_current_constraints_after_reinitialization(compiler):
    sampling_params = SamplingParams()

    async def run():
        sampling_params.init(None, regular_constraint="ab")
        await sampling_params.verify_cpu_async(compiler)
        first = await sampling_params.get_compiled_grammar(compiler)
        sampling_params.init(None, regular_constraint="cd")
        assert await sampling_params.get_compiled_grammar(compiler) != first
        sampling_params.init(None)
        assert await sampling_params.get_compiled_grammar(None) is None

    asyncio.run(run())


@pytest.mark.parametrize("stop_waiter", ["cancel", "timeout"])
def test_singleflight_isolates_waiter_cancel_and_timeout(compiler, monkeypatch, stop_waiter):
    release = Event()
    compile_calls = []

    async def run():
        loop = asyncio.get_running_loop()
        started, finished = asyncio.Event(), asyncio.Event()

        def slow_compile(*args):
            compile_calls.append(args)
            loop.call_soon_threadsafe(started.set)
            try:
                assert release.wait(5)
                return b"shared artifact"
            finally:
                loop.call_soon_threadsafe(finished.set)

        monkeypatch.setattr(compiler, "_compile", slow_compile)
        compiler.timeout = 0.05 if stop_waiter == "timeout" else 5
        first = asyncio.create_task(compiler.compile("regex", "ab"))
        await asyncio.wait_for(started.wait(), timeout=5)
        compiler.timeout = 5
        second = asyncio.create_task(compiler.compile("regex", "ab"))
        await asyncio.sleep(0.01)

        if stop_waiter == "cancel":
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            with pytest.raises(ValueError, match="timed out"):
                await first

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=5)
        assert await second == b"shared artifact"
        assert compile_calls == [("regex", "ab")]

    try:
        asyncio.run(run())
    finally:
        release.set()


@pytest.mark.parametrize("explicit_eos", [None, [255]])
def test_pd_master_compiler_resolves_eos_before_model_loading(monkeypatch, tmp_path, explicit_eos):
    import uuid
    from lightllm.server.core.objs import StartArgs
    from lightllm.server.httpserver.grammar import OutputGrammarCompiler, create_output_grammar_compiler
    from lightllm.utils.envs_utils import get_unique_server_name

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "test_pd_eos_" + uuid.uuid4().hex)
    get_unique_server_name.cache_clear()
    (tmp_path / "config.json").write_text('{"model_type":"llama","vocab_size":257,"eos_token_id":256}')
    args = StartArgs(run_mode="pd_master", model_dir=str(tmp_path), eos_id=explicit_eos)
    stop_ids = explicit_eos if explicit_eos is not None else [256]
    info = xgr.TokenizerInfo([bytes([i]) for i in range(256)] + [b"<eos>"], stop_token_ids=stop_ids)
    tokenizer = object()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info) as create_info:
        compiler = create_output_grammar_compiler(args, tokenizer)
    try:
        create_info.assert_called_once_with(tokenizer, vocab_size=257, stop_token_ids=stop_ids)
        assert compiler.validate_only is True
        asyncio.run(compiler.validate("regex", "a"))
    finally:
        compiler.shutdown()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        local_compiler = OutputGrammarCompiler(tokenizer, 257, stop_ids)
    try:
        payload = asyncio.run(local_compiler.compile("regex", "a"))
        matcher = xgr.GrammarMatcher(xgr.CompiledGrammar.deserialize_json(payload.decode(), info))
        assert matcher.accept_token(ord("a"))
        assert matcher.accept_token(stop_ids[0]) and matcher.is_terminated()
    finally:
        local_compiler.shutdown()
        get_unique_server_name.cache_clear()


def test_dictionary_schema_is_serialized_during_initialization():
    params = SamplingParams()
    params.init(None, guided_json={"type": "object"})
    assert json.loads(params.constraint_out_params.guided_json.to_str()) == {"type": "object"}


@pytest.mark.parametrize(
    "invalid_params", [{"max_new_tokens": 0}, {"do_sample": True, "top_p": 0}, {"best_of": 2, "n": 1}]
)
def test_parameter_validation_precedes_grammar_compilation(invalid_params):
    params = SamplingParams()
    compiler = SimpleNamespace(compile=AsyncMock())
    with pytest.raises(ValueError):
        params.init(None, regular_constraint="ab", **invalid_params)
        asyncio.run(params.verify_cpu_async(compiler))
    compiler.compile.assert_not_called()
    assert not hasattr(params, "compiled_grammar")


@pytest.mark.parametrize(
    "constraint", [{"guided_grammar": "bad grammar"}, {"guided_json": "not json"}, {"regular_constraint": "["}]
)
def test_invalid_grammar_is_rejected_by_output_constraint_validation(compiler, constraint):
    params = SamplingParams()
    params.init(None, **constraint)
    with pytest.raises(ValueError):
        asyncio.run(params.verify_cpu_async(compiler))
    assert not hasattr(params, "compiled_grammar")


@pytest.mark.parametrize("status", [FinishStatus.FINISHED_ERROR, FinishStatus.FINISHED_STOP])
def test_http_preserves_finish_status_and_inflight_token(status):
    import numpy as np

    from lightllm.server.core.objs import FinishStatus, Req
    from lightllm.server.httpserver.manager import HttpServerManager, ReqStatus
    from lightllm.server.pd_io_struct import NodeRole

    req = Req()
    req.request_id = req.group_req_id = 1
    req.input_len = 1
    req.shm_prompt_ids = SimpleNamespace(arr=np.array([ord("P"), ord("!")]))
    req.shm_logprobs = SimpleNamespace(arr=np.array([(0.0,), (-0.2,)], dtype=[("logprob", np.float32)]))
    req.finish_status.set_status(status)
    req.finish_token_index = 1
    req.out_tokens_queue.push("!", 1, False, 1)
    req.get_output_logprobs_metadata = MagicMock(return_value={"token": "!"})
    req.merge_final_token_metadata = AsyncMock()

    async def collect():
        manager = HttpServerManager.__new__(HttpServerManager)
        manager.args = SimpleNamespace(
            use_reward_model=False, enable_return_routed_experts=False, detokenization_workers=1
        )
        manager.tokenizer = None
        manager.is_multinode_tp_slave = False
        manager.pd_mode = NodeRole.NORMAL
        wakeups = asyncio.Queue()
        wakeups.put_nowait(None)
        manager.zmq_recv_socket = SimpleNamespace(recv_pyobj=wakeups.get)
        manager.recycle_resource_loop = AsyncMock()
        status = ReqStatus(1, None, [req], 0)
        manager.req_id_to_out_inf = {1: status}
        task = asyncio.create_task(manager.handle_loop())
        try:
            await asyncio.wait_for(status.event.wait(), timeout=2)
            return status.out_token_info_list[0]
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    _, text, metadata, finish = asyncio.run(collect())
    assert text == "!" and finish.status == status
    assert metadata["id"] == ord("!") and metadata["logprob"] == pytest.approx(-0.2)
    assert metadata["logprobs"] == {"token": "!"}
    req.merge_final_token_metadata.assert_awaited_once()


def test_grammar_cache_enforces_byte_budget_and_skips_oversized_entries(compiler, monkeypatch):
    from lightllm.server.httpserver import grammar as grammar_module

    page = 4096
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=compiler.tokenizer_info):
        small_compiler = OutputGrammarCompiler(
            object(),
            257,
            [256],
            max_total_shm_bytes=2 * page,
            max_entry_bytes=page,
            malloc_trim_min_bytes=page,
        )
    store = small_compiler.metadata_store
    payloads = {"a": b"1" * page, "b": b"2" * page, "c": b"3" * page, "huge": b"4" * (page + 1)}
    calls = []
    trim_threads = []
    loop_thread_id = []

    def fake_compile_grammar(kind, value):
        calls.append(value)

        class FakeCompiled:
            def serialize_json(self):
                return payloads[value].decode("utf-8")

        return FakeCompiled()

    def fake_trim(force=False, min_interval_s=10.0):
        import threading

        trim_threads.append(threading.get_ident())
        return True

    monkeypatch.setattr(small_compiler, "_compile_grammar", fake_compile_grammar)
    monkeypatch.setattr(grammar_module, "maybe_malloc_trim", fake_trim)

    try:

        async def run():
            import threading

            loop_thread_id.append(threading.get_ident())
            assert await small_compiler.compile("regex", "a") == payloads["a"]
            assert await small_compiler.compile("regex", "b") == payloads["b"]
            assert sum(entry.total_bytes for entry in store._resident.values()) == 2 * page
            assert await small_compiler.compile("regex", "c") == payloads["c"]
            assert sum(entry.total_bytes for entry in store._resident.values()) == 2 * page
            assert small_compiler._make_key("regex", "a") not in store._resident
            # 超出 max_entry_bytes 的产物直接返回，不写入共享缓存
            assert await small_compiler.compile("regex", "huge") == payloads["huge"]
            assert small_compiler._make_key("regex", "huge") not in store._resident
            assert sum(entry.total_bytes for entry in store._resident.values()) == 2 * page
            # 再次请求 huge 会重编；再次请求 b 直接命中缓存
            assert await small_compiler.compile("regex", "huge") == payloads["huge"]
            assert await small_compiler.compile("regex", "b") == payloads["b"]

        asyncio.run(run())
    finally:
        small_compiler.shutdown()
    assert calls == ["a", "b", "c", "huge", "huge"]
    assert trim_threads and all(tid != loop_thread_id[0] for tid in trim_threads)


def test_oversized_grammar_is_compiled_once_across_verify_and_http_generate(compiler, monkeypatch):
    from lightllm.server.httpserver.manager import HttpServerManager

    compiler._max_entry_bytes = 12
    compiler.metadata_store._max_entry_bytes = 12
    calls = []

    def fake_compile(kind, value):
        calls.append((kind, value))
        return b"x" * 15

    monkeypatch.setattr(compiler, "_compile", fake_compile)
    sampling_params = SamplingParams()
    sampling_params.init(None, regular_constraint="huge")

    async def run():
        compiled = await sampling_params.verify_cpu_async(compiler)
        assert compiled == b"x" * 15
        assert len(compiler.metadata_store._resident) == 0

        manager = HttpServerManager.__new__(HttpServerManager)
        manager.output_grammar_compiler = compiler
        manager.pd_mode = SimpleNamespace(is_P=lambda: False)
        manager.alloc_req_id = lambda params: (_ for _ in ()).throw(RuntimeError("stop after grammar reuse"))
        with pytest.raises(RuntimeError, match="stop after grammar reuse"):
            async for _ in manager._generate(
                prompt="hi",
                sampling_params=sampling_params,
                multimodal_params=None,
                request=None,
                compiled_grammar=compiled,
            ):
                pass

    asyncio.run(run())
    assert calls == [("regex", "huge")]


def test_pd_master_validate_only_skips_serialization_and_caches_keys_only(monkeypatch, tmp_path):
    from lightllm.server.core.objs import StartArgs
    from lightllm.server.httpserver import grammar as grammar_module
    from lightllm.server.httpserver.grammar import create_output_grammar_compiler

    (tmp_path / "config.json").write_text('{"model_type":"llama","vocab_size":257,"eos_token_id":256}')
    args = StartArgs(run_mode="pd_master", model_dir=str(tmp_path), eos_id=None)
    info = xgr.TokenizerInfo([bytes([i]) for i in range(256)] + [b"<eos>"], stop_token_ids=[256])
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = create_output_grammar_compiler(args, object())
    try:
        assert compiler.validate_only is True
        compile_calls = []
        trim_calls = []
        monkeypatch.setattr(grammar_module, "maybe_malloc_trim", lambda **kwargs: trim_calls.append(kwargs) or True)

        class FakeGrammar:
            memory_size_bytes = 64

            def serialize_json(self):
                raise AssertionError("pd_master validation must not serialize compiled grammar")

        def fake_compile_grammar(kind, value):
            compile_calls.append((kind, value))
            if value == "[":
                raise RuntimeError("bad regex")
            return FakeGrammar()

        monkeypatch.setattr(compiler, "_compile_grammar", fake_compile_grammar)

        p_ok = SamplingParams()
        p_ok.init(None, regular_constraint="ab")
        assert asyncio.run(p_ok.verify_cpu_async(compiler)) is None
        assert asyncio.run(p_ok.verify_cpu_async(compiler)) is None
        assert compile_calls == [("regex", "ab")]
        assert compiler.metadata_store is None
        assert len(compiler._validated_keys) == 1
        assert trim_calls == []

        p_bad = SamplingParams()
        p_bad.init(None, regular_constraint="[")
        with pytest.raises(ValueError, match="Failed to compile regex grammar"):
            asyncio.run(p_bad.verify_cpu_async(compiler))
    finally:
        compiler.shutdown()


def test_digest_grammar_cache_enforces_byte_budget_and_skips_oversized(monkeypatch):
    import hashlib
    from lightllm.server.router.model_infer.structured_output import state_factory
    from lightllm.server.router.model_infer.structured_output.state_factory import _DigestGrammarCache

    loaded = []
    trim_calls = []
    monkeypatch.setattr(state_factory, "maybe_malloc_trim", lambda **kwargs: trim_calls.append(kwargs) or True)

    def fake_deser(payload):
        loaded.append(len(payload))
        return object()

    cache = _DigestGrammarCache(
        loader=fake_deser,
        maxsize=10,
        max_cache_bytes=20,
        max_entry_bytes=12,
        malloc_trim_min_bytes=10,
    )
    p1, p2, p3, phuge = b"a" * 10, b"b" * 10, b"c" * 10, b"d" * 15
    k1, k2, k3 = [(hashlib.sha256(p).digest(), len(p)) for p in (p1, p2, p3)]
    g1 = cache(p1)
    cache(p2)
    assert cache._cache_bytes == 20
    assert cache(p1) is g1  # hit
    g3 = cache(p3)
    assert cache._cache_bytes == 20
    assert k2 not in cache._cache  # p2 was LRU evicted
    assert cache._cache[k1][0] is g1
    assert cache._cache[k3][0] is g3
    assert len(trim_calls) == 1
    gh1 = cache(phuge)
    gh2 = cache(phuge)
    assert gh1 is not gh2  # oversized entry not cached
    assert cache._cache_bytes == 20
    assert loaded == [10, 10, 10, 15, 15]
