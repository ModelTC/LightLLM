import asyncio
import json
from types import SimpleNamespace

import pytest

from lightllm.server import api_openai, api_responses
from lightllm.server.api_http import g_objs
from lightllm.server.api_models import ChatCompletionRequest, CompletionRequest
from lightllm.server.core.objs import FinishStatus


def _collect_sse_events(response):
    async def collect():
        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]
        return "".join(chunks)

    body = asyncio.run(collect())
    events = []
    done = False
    for line in body.splitlines():
        if line == "data: [DONE]":
            done = True
        elif line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events, done


def _mock_server(monkeypatch):
    async def generate(prompt, sampling_params, multimodal_params, request, **_kwargs):
        metadata = {"prompt_tokens": 5, "prompt_cache_len": 1, "id": 1, "logprob": -0.1}
        yield 80, "hello", metadata, FinishStatus(FinishStatus.FINISHED_STOP)

    async def build_prompt(*args):
        return "Prompt"

    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [ord(c) for c in text])
    monkeypatch.setattr(
        g_objs,
        "httpserver_manager",
        SimpleNamespace(
            tokenizer=tokenizer,
            output_grammar_compiler=None,
            args=SimpleNamespace(enable_rl=False, enable_return_routed_experts=False),
            generate=generate,
        ),
        raising=False,
    )
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: SimpleNamespace(reasoning_parser=None))
    monkeypatch.setattr(api_openai, "build_prompt", build_prompt)


@pytest.mark.parametrize("api", ["chat", "completion"])
@pytest.mark.parametrize(
    ("stream_options", "expect_usage"),
    [
        (None, False),
        ({"include_usage": False}, False),
        ({"include_usage": True}, True),
    ],
)
def test_streaming_usage_respects_stream_options(monkeypatch, api, stream_options, expect_usage):
    _mock_server(monkeypatch)
    kwargs = {"model": "test-model", "stream": True}
    if stream_options is not None:
        kwargs["stream_options"] = stream_options

    if api == "chat":
        request = ChatCompletionRequest(messages=[{"role": "user", "content": "Hi"}], **kwargs)
        response = asyncio.run(api_openai.chat_completions_impl(request, SimpleNamespace()))
    else:
        request = CompletionRequest(prompt="Hi", **kwargs)
        response = asyncio.run(api_openai.completions_impl(request, SimpleNamespace()))

    events, done = _collect_sse_events(response)
    assert done is True
    assert events
    usage_events = [event for event in events if event.get("choices") == []]
    if expect_usage:
        assert len(usage_events) == 1
        assert events[-1] == usage_events[0]
        assert usage_events[0]["usage"]["prompt_tokens"] == 5
        assert usage_events[0]["usage"]["completion_tokens"] == 1
        assert usage_events[0]["usage"]["total_tokens"] == 6
    else:
        assert usage_events == []
        assert all(event["choices"] for event in events)
        assert events[-1]["choices"][0]["finish_reason"] == "stop"


def test_responses_streaming_enables_include_usage():
    chat_req = api_responses._responses_to_chat_request({"input": "Hi", "stream": True})
    assert chat_req["stream_options"] == {"include_usage": True}

    non_stream_req = api_responses._responses_to_chat_request({"input": "Hi", "stream": False})
    assert "stream_options" not in non_stream_req
