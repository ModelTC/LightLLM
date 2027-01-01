import asyncio
import json
from types import SimpleNamespace
from typing import AsyncIterator
from unittest.mock import AsyncMock, Mock

import pytest

from lightllm.server import api_openai, chat_completion_handler
from lightllm.server.api_models import ChatCompletionRequest, CompletionRequest
from lightllm.server.core.objs import FinishStatus, SamplingParams, StopStrMatchMode
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.pd_io_struct import NodeRole


def _manager(tokenizer, generate, args):
    manager = HttpServerManager.__new__(HttpServerManager)
    manager.output_grammar_compiler = None
    manager.tokenizer = tokenizer
    manager._generate = lambda prompt, params, multimodal, request, *_args: generate(
        prompt, params, multimodal, request
    )
    manager.args = args
    manager.pd_mode = NodeRole.NORMAL
    manager.is_multinode_tp_slave = False
    manager.stop_request = AsyncMock()
    return manager


class _FinishStatus:
    def __init__(self, finished=False, reason=None):
        self.finished = finished
        self.reason = reason
        self.status = FinishStatus.FINISHED_LENGTH if finished else FinishStatus.NO_FINISH

    def is_finished(self):
        return self.finished

    def get_finish_reason(self):
        return self.reason


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("options", [{}, {"best_of": 3}, {"best_of": None, "temperature": None, "top_p": None}])
def test_collect_generation_results_keeps_choices_separate(
    monkeypatch: pytest.MonkeyPatch, batch: bool, options: dict[str, int | None]
) -> None:
    from lightllm.server.api_http import g_objs

    async def generate(
        prompt: str,
        sampling_params: SamplingParams,
        multimodal_params: object,
        request: object,
        compiled_grammar: object,
    ) -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        assert sampling_params.n == sampling_params.best_of == 3
        # 引擎为每个 prompt 原地写入不同的请求 ID。
        group_id = 80 if prompt == "Prompt" else 96
        sampling_params.group_request_id = group_id
        if prompt == "Prompt":
            await asyncio.sleep(0)  # 后一个 prompt 先完成，也要按输入顺序组装。
        assert sampling_params.group_request_id == group_id
        # choice 0 在中间结束。输入缓存用量应始终取它的值，与完成顺序无关。
        prompt_tokens, cached_tokens = (4, 1) if prompt == "Prompt" else (5, 2)
        for index, text in [(2, "C"), (1, "B"), (0, "A"), (2, "3"), (0, "1"), (1, "2")]:
            if prompt == "Other":
                text = text.lower()
            status = FinishStatus.FINISHED_LENGTH if text.isdigit() else FinishStatus.NO_FINISH
            metadata = {
                "prompt_tokens": prompt_tokens,
                "prompt_cache_len": cached_tokens + index,
                "logprob": -ord(text),
            }
            yield group_id + index, text, metadata, FinishStatus(status)

    manager = SimpleNamespace(tokenizer=None, generate=generate, output_grammar_compiler=None)
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(
        model="test-model",
        prompt=["Prompt", "Other"] if batch else "Prompt",
        n=3,
        max_tokens=2,
        logprobs=1,
        **options,
    )
    response = asyncio.run(api_openai.completions_impl(request=request, raw_request=SimpleNamespace()))

    expected = ["A1", "B2", "C3", "a1", "b2", "c3"] if batch else ["A1", "B2", "C3"]
    assert [choice.index for choice in response.choices] == list(range(len(expected)))
    assert [choice.text for choice in response.choices] == expected
    for choice in response.choices:
        assert choice.finish_reason == "length"
        assert choice.logprobs.tokens == list(choice.text)
        assert choice.logprobs.token_logprobs == [-ord(c) for c in choice.text]
    assert response.usage.prompt_tokens == (9 if batch else 4)
    assert response.usage.completion_tokens == (12 if batch else 6)
    assert response.usage.total_tokens == (21 if batch else 10)
    assert response.usage.prompt_tokens_details.cached_tokens == (3 if batch else 1)


def test_non_streaming_chat_usage_sums_all_choices(monkeypatch):
    async def generate_results():
        metadata = {"prompt_tokens": 4, "prompt_cache_len": 1}
        for sub_req_id, text in [(80, "A"), (81, "B"), (82, "C")]:
            yield sub_req_id, text, metadata, _FinishStatus()
        for sub_req_id, text in [(80, "1"), (81, "2"), (82, "3")]:
            yield sub_req_id, text, metadata, _FinishStatus(True, "length")

    class _SamplingParams:
        def init(self, **_kwargs):
            self.stop_sequences = SimpleNamespace(size=0)

        def verify(self):
            pass

        async def verify_cpu_async(self, compiler):
            assert compiler is None

    async def build_prompt(_request, _tools):
        return "Prompt"

    manager = SimpleNamespace(
        tokenizer=None,
        output_grammar_compiler=None,
        args=SimpleNamespace(enable_rl=False),
        generate=lambda *_args, **_kwargs: generate_results(),
    )
    monkeypatch.setattr(api_openai, "SamplingParams", _SamplingParams)
    monkeypatch.setattr(api_openai, "build_prompt", build_prompt)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: SimpleNamespace(reasoning_parser=None))

    from lightllm.server.api_http import g_objs

    monkeypatch.setattr(g_objs, "httpserver_manager", manager, raising=False)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        n=3,
        max_tokens=2,
    )

    response = asyncio.run(api_openai.chat_completions_impl(request, SimpleNamespace()))

    assert [choice.index for choice in response.choices] == [0, 1, 2]
    assert [choice.message.content for choice in response.choices] == ["A1", "B2", "C3"]
    assert response.usage.prompt_tokens == 4
    assert response.usage.completion_tokens == 6
    assert response.usage.total_tokens == 10
    assert response.usage.prompt_tokens_details.cached_tokens == 1


@pytest.mark.parametrize("api", ["chat", "completion"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("include", [None, False, True])
def test_include_stop_str_in_output_api(monkeypatch, api, stream, include):
    from lightllm.server.api_http import g_objs

    def generate(prompt, sampling_params, multimodal_params, request):
        assert sampling_params.include_stop_str_in_output is (include is True)
        assert sampling_params.stop_sequences.to_stop_str_list() == ["END"]

        async def results():
            metadata = {"prompt_tokens": 4, "prompt_cache_len": 0, "logprobs": {}}
            for index, text in enumerate(["helloE", "NDextra"], 1):
                finish = FinishStatus(FinishStatus.FINISHED_STOP if index == 2 else FinishStatus.NO_FINISH)
                yield 80, text, {**metadata, "id": index, "logprob": -index}, finish

        return results()

    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [ord(c) for c in text])
    monkeypatch.setattr(
        g_objs,
        "httpserver_manager",
        _manager(
            tokenizer,
            generate,
            SimpleNamespace(reasoning_parser=None, enable_rl=False, enable_return_routed_experts=False),
        ),
    )
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: SimpleNamespace(reasoning_parser=None))

    async def build_prompt(*args):
        return "Prompt"

    monkeypatch.setattr(api_openai, "build_prompt", build_prompt)
    kwargs = {"include_stop_str_in_output": include} if include is not None else {}

    async def run():
        common = dict(model="test-model", stop=["END"], stream=stream, max_completion_tokens=10, **kwargs)
        if api == "chat":
            request = ChatCompletionRequest(messages=[{"role": "user", "content": "Hello"}], **common)
            response = await api_openai.chat_completions_impl(request, SimpleNamespace())
        else:
            request = CompletionRequest(prompt="Prompt", **common)
            response = await api_openai.completions_impl(request, SimpleNamespace())

        if stream:
            body = "".join(
                [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]
            )
            events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]
            choices = [choice for event in events for choice in event["choices"]]
            text = (
                "".join(choice["delta"].get("content") or "" for choice in choices)
                if api == "chat"
                else "".join(choice.get("text", "") for choice in choices)
            )
            assert choices[-1]["finish_reason"] == "stop"
        else:
            text = response.choices[0].message.content if api == "chat" else response.choices[0].text
            assert response.choices[0].finish_reason == "stop"
            assert response.usage.completion_tokens == 2
        assert text == ("helloEND" if include else "hello")

    asyncio.run(run())


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("api", ["chat", "completion"])
def test_stop_scope_is_set_by_chat_api(monkeypatch, thinking, enabled, stream, api):
    from lightllm.server.api_http import g_objs
    from lightllm.server import reasoning_parser

    def generate(prompt, sampling_params, multimodal_params, request):
        assert sampling_params._initial_reasoning_state == (int(thinking) if api == "chat" else -1)
        skip_reasoning = api == "chat" and not enabled
        assert sampling_params.stop_str_match_mode.get_mode() == (
            StopStrMatchMode.CONTENT_ONLY if skip_reasoning else StopStrMatchMode.ALL_TEXT
        )

        async def results():
            yield 80, "hello", {"prompt_tokens": 4, "id": 1}, FinishStatus(FinishStatus.FINISHED_STOP)

        return results()

    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [ord(c) for c in text])
    monkeypatch.setattr(
        g_objs,
        "httpserver_manager",
        _manager(
            tokenizer,
            generate,
            SimpleNamespace(reasoning_parser="qwen3", enable_rl=False, enable_return_routed_experts=False),
        ),
    )
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: SimpleNamespace(reasoning_parser="qwen3"))
    monkeypatch.setattr(api_openai, "is_stop_matching_in_reasoning_enabled", lambda: enabled)
    monkeypatch.setattr(api_openai, "_is_force_thinking_mode", lambda request: thinking)
    monkeypatch.setattr(reasoning_parser, "get_token_id", lambda token: 1001)

    async def build_prompt(*args):
        return "Prompt"

    monkeypatch.setattr(api_openai, "build_prompt", build_prompt)

    async def run():
        kwargs = dict(model="test-model", stop=["END"], max_completion_tokens=10, stream=stream)
        if api == "chat":
            request = ChatCompletionRequest(messages=[{"role": "user", "content": "Hello"}], **kwargs)
            response = await api_openai.chat_completions_impl(request, SimpleNamespace())
        else:
            request = CompletionRequest(prompt="Prompt", **kwargs)
            response = await api_openai.completions_impl(request, SimpleNamespace())
        if stream:
            body = [chunk async for chunk in response.body_iterator]
            assert body

    asyncio.run(run())


@pytest.mark.parametrize("api", ["chat", "completion"])
@pytest.mark.parametrize("stream", [False, True])
def test_openai_maps_backend_abort_to_stop(monkeypatch, api, stream):
    from lightllm.server.api_http import g_objs

    backend_finish = FinishStatus(FinishStatus.FINISHED_ABORTED)

    async def generate(prompt, sampling_params, multimodal_params, request):
        metadata = {"prompt_tokens": 4, "prompt_cache_len": 1, "logprobs": {}, "logprob": -0.1}
        yield 80, "helloENDextra", {**metadata, "id": 0}, FinishStatus()
        yield 80, "late", {**metadata, "id": 11}, FinishStatus()
        yield 80, "", {**metadata, "id": None, "logprob": None}, backend_finish

    monkeypatch.setattr(
        g_objs,
        "httpserver_manager",
        _manager(
            SimpleNamespace(encode=lambda text, **kwargs: [ord(c) for c in text]),
            generate,
            SimpleNamespace(reasoning_parser=None, enable_rl=False, enable_return_routed_experts=True),
        ),
    )
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: SimpleNamespace(reasoning_parser=None))
    log = Mock()
    monkeypatch.setattr(chat_completion_handler.logger, "info", log)

    async def build_prompt(*args):
        return "Prompt"

    monkeypatch.setattr(api_openai, "build_prompt", build_prompt)

    async def run():
        kwargs = dict(model="test-model", stop="END", stream=stream)
        if api == "chat":
            request = ChatCompletionRequest(messages=[{"role": "user", "content": "Hello"}], **kwargs)
            response = await api_openai.chat_completions_impl(request, SimpleNamespace())
        else:
            request = CompletionRequest(
                prompt="Prompt", stream_options={"include_usage": True} if stream else None, **kwargs
            )
            response = await api_openai.completions_impl(request, SimpleNamespace())
        if stream:
            body = "".join(
                [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]
            )
            events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]
            assert not any("error" in event for event in events)
            choices = [choice for event in events for choice in event["choices"]]
            text = (
                "".join(choice["delta"].get("content") or "" for choice in choices)
                if api == "chat"
                else "".join(choice.get("text", "") for choice in choices)
            )
            assert choices[-1]["finish_reason"] == "stop"
            assert events[-1]["usage"]["completion_tokens"] == 3
        else:
            text = response.choices[0].message.content if api == "chat" else response.choices[0].text
            assert response.choices[0].finish_reason == "stop"
            assert response.usage.completion_tokens == 3
        assert text == "hellolate"
        assert backend_finish.status == FinishStatus.FINISHED_ABORTED
        log.assert_called_once()
        assert "abort to stop" in log.call_args.args[0]
        assert "sub_req_id=80" in log.call_args.args[0]

    asyncio.run(run())


@pytest.mark.parametrize("prompt", ["Hi", [72, 105]])
def test_streaming_completion_echo_once_per_choice(monkeypatch: pytest.MonkeyPatch, prompt: str | list[int]) -> None:
    from lightllm.server.api_http import g_objs

    async def generate(
        prompt: str | list[int],
        sampling_params: object,
        multimodal_params: object,
        request: object,
        compiled_grammar: object,
    ) -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        for sub_id, text in [(81, "B"), (80, "A"), (81, "2"), (80, "1")]:
            status = FinishStatus.FINISHED_LENGTH if text.isdigit() else FinishStatus.NO_FINISH
            yield sub_id, text, {"prompt_tokens": 2, "logprob": -0.25}, FinishStatus(status)

    tokenizer = SimpleNamespace(
        decode=lambda ids, **kwargs: "".join(map(chr, ids)), encode=lambda text, **kw: list(map(ord, text))
    )
    manager = SimpleNamespace(tokenizer=tokenizer, generate=generate, output_grammar_compiler=None, vocab_size=256)
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(
        model="test", prompt=prompt, n=2, best_of=2, stream=True, echo=True, max_tokens=2, logprobs=1
    )

    async def run() -> list[str]:
        response = await api_openai.completions_impl(request=request, raw_request=SimpleNamespace())
        texts = ["", ""]
        async for chunk in response.body_iterator:
            if chunk.startswith("data: {"):
                for choice in json.loads(chunk[6:])["choices"]:
                    probs = choice["logprobs"]
                    assert "".join(probs["tokens"]) == choice["text"]
                    assert probs["text_offset"] == ([3] if texts[choice["index"]] else [0, 1, 2])
                    assert probs["token_logprobs"][-1] == -0.25
                    texts[choice["index"]] += choice["text"]
        return texts

    assert asyncio.run(run()) == ["HiA1", "HiB2"]


@pytest.mark.parametrize("echo,expected_offsets", [(True, [0, 2, 3, 5]), (False, [0, 1, 3])])
def test_streaming_text_offsets_match_non_streaming(
    monkeypatch: pytest.MonkeyPatch, echo: bool, expected_offsets: list[int]
) -> None:
    from lightllm.server.api_http import g_objs

    async def generate(**_: object) -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        # Hi 是一个 token、两个字符，后续分片的偏移要计入已回显的字符数。
        metadata = {"prompt_tokens": 1, "prompt_token_ids": [42], "logprob": -0.25}
        yield 80, ",", metadata, FinishStatus(FinishStatus.NO_FINISH)
        yield 80, " I", metadata, FinishStatus(FinishStatus.NO_FINISH)
        yield 80, "'m", metadata, FinishStatus(FinishStatus.FINISHED_LENGTH)

    tokenizer = SimpleNamespace(decode=Mock(return_value="Hi"))
    manager = SimpleNamespace(tokenizer=tokenizer, generate=generate, output_grammar_compiler=None)
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(model="test", prompt="Hi", echo=echo, max_tokens=3, logprobs=0)

    async def run() -> None:
        response = await api_openai.completions_impl(request=request, raw_request=SimpleNamespace())
        choice = response.choices[0]
        stream = await api_openai.completions_impl(
            request=request.model_copy(update={"stream": True}), raw_request=SimpleNamespace()
        )
        parts = [
            part
            async for chunk in stream.body_iterator
            if chunk.startswith("data: {")
            for part in json.loads(chunk[6:])["choices"]
        ]
        assert len(parts) > 1
        assert "".join(part["text"] for part in parts) == choice.text == ("Hi, I'm" if echo else ", I'm")
        tokens: list[str] = [token for part in parts for token in part["logprobs"]["tokens"]]
        offsets: list[int] = [offset for part in parts for offset in part["logprobs"]["text_offset"]]
        assert tokens == choice.logprobs.tokens
        assert offsets == choice.logprobs.text_offset == expected_offsets

    asyncio.run(run())


@pytest.mark.parametrize(
    "prompt_text,prompt_token_ids,expected_token_texts,expected_char_offsets",
    [
        ("", [], ["!"], [0]),
        ("𠮷A", list("𠮷A".encode()), ["", "", "", "𠮷", "A", "!"], [0, 0, 0, 0, 1, 2]),
        ("cafe\u0301", list("café".encode()), ["c", "a", "f", "", "e\u0301", "!"], [0, 1, 2, 3, 3, 5]),
    ],
)
def test_echo_logprobs_preserve_prompt(
    monkeypatch: pytest.MonkeyPatch,
    prompt_text: str,
    prompt_token_ids: list[int],
    expected_token_texts: list[str],
    expected_char_offsets: list[int],
) -> None:
    from lightllm.server.api_http import g_objs

    async def generate() -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        metadata = {"prompt_tokens": len(prompt_token_ids), "prompt_token_ids": prompt_token_ids, "logprob": -0.25}
        yield 80, "!", metadata, FinishStatus(FinishStatus.FINISHED_STOP)

    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: bytes(ids).decode("utf-8", errors="replace"))
    manager = SimpleNamespace(tokenizer=tokenizer, generate=Mock(return_value=generate()), output_grammar_compiler=None)
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(model="test", prompt=prompt_text, echo=True, logprobs=1, max_tokens=1)
    response = asyncio.run(api_openai.completions_impl(request=request, raw_request=SimpleNamespace()))
    choice = response.choices[0]
    assert choice.text == prompt_text + "!"
    assert choice.logprobs.tokens == expected_token_texts
    assert choice.logprobs.text_offset == expected_char_offsets


@pytest.mark.parametrize(
    "options",
    [
        {"logprobs": -1},
        {"logprobs": 21},
        {"stop": ""},
        {"stop": ["ok", ""]},
        {"stop_token_ids": [-1]},
        {"stop_token_ids": [0, 256], "stream": True},
        {"temperature": 0, "n": 2},
        {"temperature": 0, "n": 2, "best_of": None},
        {"temperature": 0, "n": 2, "best_of": 2, "stream": True},
        {"stream_options": {"include_usage": True}},
        {"n": None},
        {"ignore_eos": None},
    ],
)
def test_invalid_completion_options_rejected_before_generation(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, object]
) -> None:
    from lightllm.server.api_http import g_objs

    manager = SimpleNamespace(vocab_size=256, generate=Mock())
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    monkeypatch.setattr(target=g_objs, name="metric_client", value=Mock())
    request = CompletionRequest(model="test", prompt="hello", **options)
    response = asyncio.run(api_openai.completions_impl(request=request, raw_request=SimpleNamespace()))
    assert response.status_code == 400
    manager.generate.assert_not_called()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("include", [False, True])
def test_completion_stop_token_ids_preserve_sampled_token(
    monkeypatch: pytest.MonkeyPatch, stream: bool, include: bool
) -> None:
    from lightllm.server.api_http import g_objs

    async def generate(
        prompt: list[int], sampling_params: SamplingParams, multimodal_params: object, request: object
    ) -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        assert sampling_params.stop_sequences.to_stop_str_list() == ["END"]
        assert sorted(sampling_params.stop_sequences.to_token_ids_list()) == [[0], [7]]
        for token_id, text in [(1, "a"), (0, "!"), (2, "late")]:
            yield 80, text, {"id": token_id, "prompt_tokens": 1, "logprob": -0.5}, FinishStatus()

    args = SimpleNamespace(reasoning_parser=None, enable_rl=False, enable_return_routed_experts=False)
    manager = _manager(tokenizer=None, generate=generate, args=args)
    manager.vocab_size = 256
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(
        model="test",
        prompt=[3],
        stop="END",
        stop_token_ids=[7, 0, 7],
        include_stop_str_in_output=include,
        stream=stream,
        stream_options={"include_usage": True} if stream else None,
        return_token_ids=True,
        logprobs=0,
    )

    async def run() -> list[dict]:
        response = await api_openai.completions_impl(request=request, raw_request=SimpleNamespace())
        if not stream:
            return [response.model_dump()]
        return [json.loads(chunk[6:]) async for chunk in response.body_iterator if chunk.startswith("data: {")]

    frames = asyncio.run(run())
    choices = [choice for frame in frames for choice in frame["choices"]]
    assert "".join(choice["text"] for choice in choices) == ("a!" if include else "a")
    assert [token_id for choice in choices for token_id in choice["token_ids"]] == [1, 0]
    assert [token for choice in choices for token in choice["logprobs"]["tokens"]] == ["a", "!"]
    assert choices[-1]["finish_reason"] == "stop"
    assert frames[-1]["usage"]["completion_tokens"] == 2
    manager.stop_request.assert_awaited_once_with(80)


@pytest.mark.parametrize("prompt", [["Hi", "Tea"], [[72, 105], [84, 101, 97]]])
def test_streaming_rejects_multiple_prompts_before_generation(
    monkeypatch: pytest.MonkeyPatch, prompt: list[str] | list[list[int]]
) -> None:
    from lightllm.server.api_http import g_objs

    manager = SimpleNamespace(vocab_size=256, generate=Mock())
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    monkeypatch.setattr(target=g_objs, name="metric_client", value=Mock())
    request = CompletionRequest(model="test", prompt=prompt, stream=True)
    response = asyncio.run(api_openai.completions_impl(request=request, raw_request=SimpleNamespace()))

    assert response.status_code == 400
    assert json.loads(response.body)["error"]["message"] == "Streaming is not supported for batch requests"
    manager.generate.assert_not_called()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("echo", [True, False])
@pytest.mark.parametrize("prompt", [[-1], [256], [2 ** 63], [[64], [-1]], [[64], []], []])
def test_invalid_token_prompt_returns_400_before_generation(
    monkeypatch: pytest.MonkeyPatch, stream: bool, echo: bool, prompt: list[int] | list[list[int]]
) -> None:
    from lightllm.server.api_http import g_objs

    tokenizer = SimpleNamespace(decode=Mock(side_effect=OverflowError))
    manager = SimpleNamespace(tokenizer=tokenizer, generate=Mock(), output_grammar_compiler=None, vocab_size=256)
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    monkeypatch.setattr(target=g_objs, name="metric_client", value=Mock())
    request = CompletionRequest(model="test", prompt=prompt, stream=stream, echo=echo, max_tokens=2)
    response = asyncio.run(api_openai.completions_impl(request=request, raw_request=SimpleNamespace()))
    assert response.status_code == 400
    assert json.loads(response.body)["error"]["type"] == "BadRequestError"
    tokenizer.decode.assert_not_called()
    manager.generate.assert_not_called()


@pytest.mark.parametrize(
    "prompt_logprobs,expected_prompt_logprobs",
    [
        ([None, {1: {"logprob": -0.1}}, {1: {"logprob": -0.2}}], [None, -0.1, -0.2]),
        ([None, {1: {"logprob": -0.1}}], [None, -0.1, None]),
        ([None, {2: {"logprob": -0.1}}, {1: {"logprob": -0.2}}], [None, None, -0.2]),
    ],
)
def test_echo_uses_logprobs_at_each_prompt_position(
    monkeypatch: pytest.MonkeyPatch, prompt_logprobs: list[dict | None], expected_prompt_logprobs: list[float | None]
) -> None:
    from lightllm.server.api_http import g_objs

    async def generate() -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        metadata = {
            "prompt_tokens": 3,
            "prompt_logprobs": prompt_logprobs,
            "logprob": -0.3,
        }
        yield 80, "!", metadata, FinishStatus(FinishStatus.FINISHED_STOP)

    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "a" * len(ids))
    manager = SimpleNamespace(
        tokenizer=tokenizer, generate=Mock(return_value=generate()), output_grammar_compiler=None, vocab_size=256
    )
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(model="test", prompt=[1, 1, 1], echo=True, logprobs=1, max_tokens=1)
    response = asyncio.run(api_openai.completions_impl(request=request, raw_request=SimpleNamespace()))
    output_logprobs = response.choices[0].logprobs
    assert output_logprobs.token_logprobs == expected_prompt_logprobs + [-0.3]
    assert output_logprobs.text_offset == [0, 1, 2, 3]


@pytest.mark.parametrize("stream,include_usage", [(False, None), (True, None), (True, False), (True, True)])
@pytest.mark.parametrize("max_tokens", [0, 1])
@pytest.mark.parametrize("logprobs", [0, 2])
@pytest.mark.parametrize("return_token_ids", [False, True])
def test_completion_echo_scores_and_generated_candidates(
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    include_usage: bool | None,
    max_tokens: int,
    logprobs: int,
    return_token_ids: bool,
) -> None:
    from lightllm.server.api_http import g_objs

    async def generate() -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        metadata = {
            "prompt_tokens": 2,
            "prompt_token_ids": [97, 98],
            "prompt_logprobs": [None, {98: {"logprob": -0.2}}],
            "id": 67,
            "logprob": -2.0,
        }
        if max_tokens and logprobs:
            # 采样 token C 不在前两名，仍要和两个候选一起返回。
            metadata["output_top_logprobs"] = [(65, -0.8), (66, -1.1)]
        yield 80, "C", metadata, FinishStatus(FinishStatus.FINISHED_LENGTH)

    args = SimpleNamespace(enable_prompt_logprobs=True)
    monkeypatch.setattr("lightllm.server.core.objs.sampling_params.get_env_start_args", lambda: args)
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(map(chr, ids)))
    manager = SimpleNamespace(
        args=args, tokenizer=tokenizer, generate=Mock(return_value=generate()), output_grammar_compiler=None
    )
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(
        model="test",
        prompt="ab",
        echo=True,
        stream=stream,
        stream_options={"include_usage": include_usage} if include_usage is not None else None,
        max_tokens=max_tokens,
        logprobs=logprobs,
        return_token_ids=return_token_ids,
    )

    async def run() -> dict:
        response = await api_openai.completions_impl(request=request, raw_request=SimpleNamespace())
        if not stream:
            assert response.usage.completion_tokens == max_tokens
            assert response.usage.total_tokens == 2 + max_tokens
            return response.choices[0].model_dump()
        frames = [chunk async for chunk in response.body_iterator]
        assert frames[-1] == "data: [DONE]\n\n"
        assert len(frames) == (3 if include_usage else 2)
        if include_usage:
            usage = json.loads(frames[1][6:])["usage"]
            assert usage["completion_tokens"] == max_tokens
            assert usage["total_tokens"] == 2 + max_tokens
        return json.loads(frames[0][6:])["choices"][0]

    choice = asyncio.run(run())
    params: SamplingParams = manager.generate.call_args.kwargs["sampling_params"]
    assert params.max_new_tokens == 1
    assert params.output_top_logprobs == (logprobs if max_tokens and logprobs else -1)
    if return_token_ids:
        assert params.prompt_logprobs == -1 and not params.disable_prompt_cache
        assert choice["prompt_token_ids"] == [97, 98]
        assert choice["token_ids"] == ([67] if max_tokens else [])
    else:
        assert params.prompt_logprobs == 0 and params.disable_prompt_cache
        assert "prompt_token_ids" not in choice and "token_ids" not in choice
    assert choice["text"] == ("" if return_token_ids else "ab") + ("C" if max_tokens else "")
    scores = choice["logprobs"]
    assert scores["tokens"] == list(choice["text"])
    assert scores["token_logprobs"] == ([] if return_token_ids else [None, -0.2]) + ([-2.0] if max_tokens else [])
    candidates = {"A": -0.8, "B": -1.1, "C": -2.0} if logprobs else {"C": -2.0}
    prompt_candidates = [] if return_token_ids else [None, {"b": -0.2}]
    assert scores["top_logprobs"] == prompt_candidates + ([candidates] if max_tokens else [])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("return_token_ids", [False, True])
@pytest.mark.parametrize("as_ids", [False, True])
@pytest.mark.parametrize("logprobs", [None, 0, 3])
def test_completion_token_id_options(
    monkeypatch: pytest.MonkeyPatch, stream: bool, return_token_ids: bool, as_ids: bool, logprobs: int | None
) -> None:
    from lightllm.server.api_http import g_objs

    async def generate() -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        # 两个 choice 交错到达。首个 token 暂无可见文本，候选 94、95 解码为同一个字符。
        for index in (1, 0):
            metadata = {
                "prompt_tokens": 2,
                "prompt_token_ids": [64, 64],
                "prompt_logprobs": [None, {64: {"logprob": -0.3}}],
                "id": 96,
                "logprob": -0.5,
            }
            if logprobs:
                metadata["prompt_logprobs"][1].update({94: {"logprob": -1.2}, 95: {"logprob": -2.2}})
                metadata["output_top_logprobs"] = [(96, -0.5), (94, -1.5), (95, -2.5)]
            yield 80 + index, "", metadata, FinishStatus(FinishStatus.NO_FINISH)
        for index in (0, 1):
            metadata = {"prompt_tokens": 2, "id": index, "logprob": -0.1}
            yield 80 + index, "!?"[index], metadata, FinishStatus(FinishStatus.FINISHED_LENGTH)

    tokenizer = SimpleNamespace(decode=Mock(side_effect=lambda ids, **kw: "a" if ids == [64] else "�"), encode=Mock())
    manager = SimpleNamespace(tokenizer=tokenizer, generate=Mock(return_value=generate()), output_grammar_compiler=None)
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(
        model="test",
        prompt="aa",
        echo=True,
        stream=stream,
        logprobs=logprobs,
        n=2,
        max_tokens=2,
        return_token_ids=return_token_ids,
        return_tokens_as_token_ids=as_ids,
    )

    async def run() -> list[dict]:
        response = await api_openai.completions_impl(request=request, raw_request=SimpleNamespace())
        if not stream:
            return response.model_dump()["choices"]
        return [
            part
            async for chunk in response.body_iterator
            if chunk.startswith("data: {")
            for part in json.loads(chunk[6:])["choices"]
        ]

    choices = asyncio.run(run())
    tokenizer.encode.assert_not_called()
    if as_ids or logprobs is None:
        tokenizer.decode.assert_not_called()
    for index, text in enumerate("!?"):
        parts = [part for part in choices if part["index"] == index]
        assert "".join(part["text"] for part in parts) == ("" if return_token_ids else "aa") + text
        if return_token_ids:
            assert parts[0]["prompt_token_ids"] == [64, 64]
            assert [part["token_ids"] for part in parts] == ([[96], [index]] if stream else [[96, index]])
            if stream:
                assert parts[1]["prompt_token_ids"] is None
        else:
            assert all("prompt_token_ids" not in part and "token_ids" not in part for part in parts)
        if logprobs is None:
            assert all(part["logprobs"] is None for part in parts)
            continue
        scores = [part["logprobs"] for part in parts]
        prompt_tokens = [] if return_token_ids else ["token_id:64" if as_ids else "a"] * 2
        gen_tokens = ["token_id:96", f"token_id:{index}"] if as_ids else ["", text]
        assert [t for score in scores for t in score["tokens"]] == prompt_tokens + gen_tokens
        offsets = [offset for score in scores for offset in score["text_offset"]]
        tops = [top for score in scores for top in score["top_logprobs"]]
        if prompt_tokens:
            assert offsets == ([0, 11, 22, 33] if as_ids else [0, 1, 2, 2])
            prompt_candidates = {prompt_tokens[1]: -0.3}
            if logprobs and as_ids:
                prompt_candidates.update({"token_id:94": -1.2, "token_id:95": -2.2})
            assert tops[:2] == [None, prompt_candidates]
        else:
            assert offsets == [0, 11 if as_ids else 0]
        candidates = {gen_tokens[0]: -0.5}
        if logprobs:
            candidates.update({"token_id:94": -1.5, "token_id:95": -2.5} if as_ids else {"�": -1.5})
        assert tops[-2:] == [candidates, {gen_tokens[1]: -0.1}]


@pytest.mark.parametrize("stream,stop", [(True, None), (False, "END"), (True, "END")])
def test_completion_does_not_wait_for_prompt_scores_after_first_chunk_or_stop(stream: bool, stop: str | None) -> None:
    from lightllm.server.completion_handler import _build_completion_sampling_params

    request = CompletionRequest(
        model="test", prompt="ab", echo=True, logprobs=2, max_tokens=3, stream=stream, stop=stop, top_k=0
    )
    params, echo_only = _build_completion_sampling_params(request=request, tokenizer=None, enable_prompt_logprobs=True)
    assert not echo_only
    assert params.prompt_logprobs == -1 and not params.disable_prompt_cache
    assert params.output_top_logprobs == 2
    assert params.top_k == -1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("echo", [False, True])
@pytest.mark.parametrize("logprobs", [None, 0, 1])
@pytest.mark.parametrize(
    "prompt,backend_prompt_token_ids,expected_prompt_texts,expected_prompt_offsets",
    [
        ([64, 64], None, ["a", "a"], [0, 1]),
        ([64, 64], [5305], ["a", "a"], [0, 1]),
        ("aa", [64, 64], ["a", "a"], [0, 1]),
        ("aa", None, ["aa"], [0]),
    ],
)
def test_completion_preserves_token_ids_and_only_decodes_for_echo(
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    echo: bool,
    logprobs: int | None,
    prompt: str | list[int],
    backend_prompt_token_ids: list[int] | None,
    expected_prompt_texts: list[str],
    expected_prompt_offsets: list[int],
) -> None:
    from lightllm.server.api_http import g_objs

    # 两个独立的 "a" 重新编码时可能合为一个 "aa"。
    decoded: list[tuple[int, ...]] = []

    def decode(ids: list[int], skip_special_tokens: bool) -> str:
        assert not skip_special_tokens
        decoded.append(tuple(ids))
        return "".join("aa" if token_id == 5305 else "a" for token_id in ids)

    async def generate() -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        metadata = {"prompt_tokens": len(expected_prompt_texts), "logprob": -0.5}
        if backend_prompt_token_ids is not None:
            metadata["prompt_token_ids"] = backend_prompt_token_ids
        for gen_token_text in ("", "!"):
            for sub_req_id in (81, 80):
                status = FinishStatus.FINISHED_STOP if gen_token_text else FinishStatus.NO_FINISH
                yield sub_req_id, gen_token_text, metadata, FinishStatus(status)

    tokenizer = SimpleNamespace(decode=decode, encode=Mock(return_value=[5305]))
    manager = SimpleNamespace(
        tokenizer=tokenizer, generate=Mock(return_value=generate()), output_grammar_compiler=None, vocab_size=6000
    )
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(
        model="test", prompt=prompt, stream=stream, echo=echo, logprobs=logprobs, n=2, best_of=2, max_tokens=2
    )

    async def run() -> list[dict]:
        response = await api_openai.completions_impl(request=request, raw_request=SimpleNamespace())
        if stream:
            return [
                choice
                async for chunk in response.body_iterator
                if chunk.startswith("data: {")
                for choice in json.loads(chunk[6:])["choices"]
            ]
        return [choice.model_dump() for choice in response.choices]

    choices = asyncio.run(run())
    assert manager.generate.call_args.kwargs["prompt"] == prompt
    for index in range(2):
        parts = [c for c in choices if c["index"] == index]
        assert "".join(c["text"] for c in parts) == ("aa!" if echo else "!")
        assert parts[-1]["finish_reason"] == "stop"
        if logprobs is None:
            assert all(c["logprobs"] is None for c in parts)
        else:
            output_token_texts = [text for part in parts for text in part["logprobs"]["tokens"]]
            output_char_offsets = [offset for part in parts for offset in part["logprobs"]["text_offset"]]
            expected_prefix = expected_prompt_texts if echo else []
            assert output_token_texts == expected_prefix + ["", "!"]
            assert output_char_offsets == (expected_prompt_offsets + [2, 2] if echo else [0, 0])

    if echo and logprobs is not None and isinstance(prompt, str) and backend_prompt_token_ids is None:
        tokenizer.encode.assert_called_once_with("aa", add_special_tokens=False)
    else:
        tokenizer.encode.assert_not_called()
    # 两个 choice 共用一次整段回显和一次逐 token 分片。
    expected_decodes: list[tuple[int, ...]] = [tuple(prompt)] if echo and isinstance(prompt, list) else []
    if echo and logprobs is not None:
        expected_decodes.extend((5305,) if text == "aa" else (64,) for text in expected_prompt_texts)
    assert decoded == expected_decodes


@pytest.mark.parametrize("prompt", [["aa", "aa"], [[64, 64], [5305]]])
@pytest.mark.parametrize("return_token_ids", [False, True])
def test_batch_echo_keeps_independent_prompt_ids(
    monkeypatch: pytest.MonkeyPatch, prompt: list[str] | list[list[int]], return_token_ids: bool
) -> None:
    from lightllm.server.api_http import g_objs

    async def generate(group_id: int, prompt_ids: list[int]) -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        # 两条输入解码后的正文相同。后端直到末帧才提供各自的分词边界。
        yield group_id, "!", {"prompt_tokens": len(prompt_ids), "id": 0}, FinishStatus(FinishStatus.NO_FINISH)
        metadata = {"prompt_tokens": len(prompt_ids), "prompt_token_ids": prompt_ids, "id": 30}
        yield group_id, "?", metadata, FinishStatus(FinishStatus.FINISHED_STOP)

    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join({64: "a", 5305: "aa"}[i] for i in ids))
    streams = [generate(group_id=80, prompt_ids=[64, 64]), generate(group_id=88, prompt_ids=[5305])]
    manager = SimpleNamespace(
        tokenizer=tokenizer, generate=Mock(side_effect=streams), output_grammar_compiler=None, vocab_size=6000
    )
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)
    request = CompletionRequest(
        model="test", prompt=prompt, echo=True, logprobs=0, max_tokens=2, return_token_ids=return_token_ids
    )
    response = asyncio.run(api_openai.completions_impl(request=request, raw_request=SimpleNamespace()))

    first, second = response.choices
    assert response.usage.prompt_tokens == 3
    if return_token_ids:
        assert first.prompt_token_ids == [64, 64]
        assert second.prompt_token_ids == [5305]
        assert first.token_ids == second.token_ids == [0, 30]
        assert first.text == second.text == "!?"
        return
    assert first.text == second.text == "aa!?"
    assert first.logprobs.tokens == ["a", "a", "!", "?"]
    assert first.logprobs.text_offset == [0, 1, 2, 3]
    assert second.logprobs.tokens == ["aa", "!", "?"]
    assert second.logprobs.text_offset == [0, 2, 3]


def test_failed_completion_batch_closes_other_generators(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.server.api_http import g_objs

    started = asyncio.Event()
    closed = asyncio.Event()

    async def generate(
        prompt: list[int], sampling_params: object, multimodal_params: object, request: object, compiled_grammar: object
    ) -> AsyncIterator[tuple[int, str, dict, FinishStatus]]:
        if prompt == [65]:
            await started.wait()
            raise ValueError("generation failed")
        try:
            started.set()
            yield 80, "A", {"prompt_tokens": 1}, FinishStatus(FinishStatus.NO_FINISH)
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            closed.set()

    manager = SimpleNamespace(tokenizer=None, generate=generate, output_grammar_compiler=None, vocab_size=256)
    monkeypatch.setattr(target=g_objs, name="httpserver_manager", value=manager)

    async def run() -> None:
        request = CompletionRequest(model="test", prompt=[[64], [65]], max_tokens=2)
        with pytest.raises(ValueError, match="generation failed"):
            await api_openai.completions_impl(request=request, raw_request=SimpleNamespace())
        assert closed.is_set()

    asyncio.run(run())
