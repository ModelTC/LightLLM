import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightllm.server import api_http, api_openai
from lightllm.server.api_models import ChatCompletionRequest
from lightllm.server.core.objs import FinishStatus, StartArgs


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "options,expected",
    [
        ({"parallel_tool_calls": False}, ["a"]),
        ({"parallel_tool_calls": True}, ["a", "b"]),
        ({"parallel_tool_calls": None}, ["a", "b"]),
        ({}, ["a", "b"]),
    ],
)
@pytest.mark.anyio
async def test_parallel_tool_calls_per_choice(monkeypatch, stream, options, expected):
    async def generate(*args, **kwargs):
        for name in ("a", "b"):
            for choice in range(2):
                for text in (
                    "<tool_call>lookup<arg_key>key</arg_key>",
                    f"<arg_value>{name}{choice}</arg_value></tool_call>",
                ):
                    yield choice, text, {"prompt_tokens": 1}, FinishStatus(FinishStatus.NO_FINISH)
        for choice in range(2):
            yield choice, "", {"prompt_tokens": 1}, FinishStatus(FinishStatus.FINISHED_STOP)

    args = StartArgs(reasoning_parser=None, tool_call_parser="glm47")
    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value="prompt"))
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager))
    request = ChatCompletionRequest(
        messages=[],
        max_completion_tokens=128,
        stream=stream,
        n=2,
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        **options,
    )

    response = await api_openai.chat_completions_impl(request, None)
    arguments = {}
    finished = {}
    if stream:
        async for chunk in response.body_iterator:
            if isinstance(chunk, bytes):
                chunk = chunk.decode()
            if not chunk.startswith("data: {"):
                continue
            for choice in json.loads(chunk[6:])["choices"]:
                index = choice["index"]
                if choice.get("finish_reason"):
                    finished[index] = choice["finish_reason"]
                for call in choice["delta"].get("tool_calls") or []:
                    key = (index, call["index"])
                    arguments[key] = arguments.get(key, "") + (call["function"].get("arguments") or "")
    else:
        for choice in response.choices:
            finished[choice.index] = choice.finish_reason
            for i, call in enumerate(choice.message.tool_calls):
                arguments[choice.index, i] = call.function.arguments

    assert finished == {0: "tool_calls", 1: "tool_calls"}
    assert {key: json.loads(value)["key"] for key, value in arguments.items()} == {
        (choice, i): f"{name}{choice}" for choice in range(2) for i, name in enumerate(expected)
    }
