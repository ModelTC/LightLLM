"""DeepSeek V4.1 DSML calls with names absent from the request tool list."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lightllm.server import api_http, api_openai, build_prompt
from lightllm.server.api_models import ChatCompletionRequest, Tool
from lightllm.server.core.objs import FinishStatus
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.function_call_parser import FunctionCallParser

DSML = "｜DSML｜"
THINK_END_ID = 128822
DSML_ID = 128825

TOOLS = [
    Tool.model_validate({"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}),
]


def _setup_v41_env(monkeypatch, pieces):
    token_map = {"</think>": THINK_END_ID, DSML: DSML_ID}
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda t: token_map.get(t))
    monkeypatch.setattr("lightllm.utils.config_utils.get_token_id", lambda t: token_map.get(t))

    async def generate(*args, **kwargs):
        for idx, item in enumerate(pieces):
            if len(item) == 3:
                tid, text, fin_code = item
            else:
                tid, text = item
                fin_code = FinishStatus.FINISHED_STOP if idx == len(pieces) - 1 else FinishStatus.NO_FINISH
            yield 0, text, {"id": tid, "prompt_tokens": 5}, FinishStatus(fin_code)

    args = StartArgs(reasoning_parser="deepseek-v4", tool_call_parser="deepseekv41")
    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value="prompt"))
    monkeypatch.setattr(build_prompt, "tokenizer_supports_force_thinking", lambda: True)
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager))


def _collect_chat_stream(request: ChatCompletionRequest):
    async def run():
        resp = await api_openai.chat_completions_impl(request, None)
        chunks = []
        async for raw in resp.body_iterator:
            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            for line in s.splitlines():
                if line.startswith("data: ") and line[6:] != "[DONE]":
                    chunks.append(json.loads(line[6:]))
        return chunks

    chunks = asyncio.run(run())
    calls = {}
    content = ""
    finish_reason = None
    for c in chunks:
        for ch in c.get("choices") or []:
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content += delta["content"]
            for tc in delta.get("tool_calls") or []:
                idx = tc["index"]
                slot = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
    return finish_reason, content, [calls[k] for k in sorted(calls)]


@pytest.mark.parametrize("stream", [True, False])
def test_v41_unregistered_tool_reaches_chat_client(monkeypatch, stream):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "\n\n<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="bash_output">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="bash_id" string="true">99be529d</'),
        (DSML_ID, DSML),
        (5, " parameter>\n</"),
        (DSML_ID, DSML),
        (6, " invoke>\n</"),
        (DSML_ID, DSML),
        (7, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    request = ChatCompletionRequest(
        model="v41", messages=[{"role": "user", "content": "check"}], tools=TOOLS, tool_choice="auto", stream=stream
    )
    if stream:
        finish, content, calls = _collect_chat_stream(request)
    else:
        response = asyncio.run(api_openai.chat_completions_impl(request, None))
        choice = response.choices[0]
        finish, content = choice.finish_reason, choice.message.content
        calls = [call.function.model_dump() for call in choice.message.tool_calls or []]
    assert finish == "tool_calls"
    assert not content.strip()
    assert len(calls) == 1
    assert calls[0]["name"] == "bash_output"
    assert json.loads(calls[0]["arguments"]) == {"bash_id": "99be529d"}


def test_v41_unregistered_tool_preserves_parallel_call_order_and_flush():
    first = f'<{DSML} invoke name="bash_kill"></{DSML} invoke>'
    second = f'<{DSML} invoke name="ping"></{DSML} invoke>'
    text = f"<{DSML} calls>\n{first}\n{second}\n</{DSML} calls>"
    _, calls = FunctionCallParser(TOOLS, "deepseekv41").parse_non_stream(text)
    assert [(call.tool_index, call.name) for call in calls] == [(0, "bash_kill"), (1, "ping")]

    parser = FunctionCallParser(TOOLS, "deepseekv41")
    _, heads = parser.parse_stream_chunk(f'<{DSML} calls>\n<{DSML} invoke name="bash_kill">')
    assert [(call.tool_index, call.name) for call in heads] == [(0, "bash_kill")]
    _, tails = parser.flush()
    assert [(call.tool_index, call.name, call.parameters) for call in tails] == [(0, None, "{}")]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("strict", [False, True])
def test_v41_unknown_name_warns_and_respects_strict_mode(monkeypatch, stream, strict):
    warning = Mock()
    monkeypatch.setattr("lightllm.server.function_call_parser.logger.warning", warning)
    monkeypatch.setattr("lightllm.server.function_call_parser.ENABLE_TOOL_NAME_CHECK", strict)
    parser = FunctionCallParser(TOOLS, "deepseekv41")
    text = (
        f'<{DSML} calls><{DSML} invoke name="missing"></{DSML} invoke>'
        f'<{DSML} invoke name="ping"></{DSML} invoke></{DSML} calls>'
    )
    _, calls = parser.parse_stream_chunk(text) if stream else parser.parse_non_stream(text)
    expected = ["ping"] if strict else ["missing", "ping"]
    assert [(c.tool_index, c.name) for c in calls] == list(enumerate(expected))
    warning.assert_called_once_with("Model attempted to call undefined function: missing")


@pytest.mark.parametrize(
    "status", [FinishStatus.FINISHED_STOP, FinishStatus.FINISHED_ABORTED, FinishStatus.FINISHED_LENGTH]
)
def test_v41_only_normal_stop_finishes_open_tool(monkeypatch, status):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, f'<{DSML} calls><{DSML} invoke name="missing">'),
        (2, "", status),
    ]
    _setup_v41_env(monkeypatch, pieces)
    request = ChatCompletionRequest(
        model="v41", messages=[{"role": "user", "content": "check"}], tools=TOOLS, tool_choice="auto", stream=True
    )
    _, _, calls = _collect_chat_stream(request)
    assert len(calls) == 1
    assert calls[0]["name"] == "missing"
    assert calls[0]["arguments"] == ("{}" if status == FinishStatus.FINISHED_STOP else "")


def test_v41_flush_preserves_completed_parameters_once():
    parser = FunctionCallParser(TOOLS, "deepseekv41")
    text = (
        f'<{DSML} calls><{DSML} invoke name="missing">'
        f'<{DSML} parameter name="id" string="false">42</{DSML} parameter></{DSML} calls>'
    )
    calls = []
    for char in text:
        _, deltas = parser.parse_stream_chunk(char)
        calls.extend(deltas)
    _, tails = parser.flush()
    assert [(c.tool_index, c.name) for c in calls if c.name] == [(0, "missing")]
    assert json.loads("".join(c.parameters for c in calls + tails)) == {"id": 42}
    assert parser.flush() == ("", [])


@pytest.mark.parametrize(
    "suffix,expected",
    [(f"<{DSML} para", {}), (f'<{DSML} parameter name="id" string="true">partial', {"id": "partial"})],
)
def test_v41_normal_stop_recovers_only_recognized_parameters(suffix, expected):
    parser = FunctionCallParser(TOOLS, "deepseekv41")
    parser.parse_stream_chunk(f'<{DSML} calls><{DSML} invoke name="missing">' + suffix)
    normal, calls = parser.flush()
    assert not normal
    assert len(calls) == 1
    assert json.loads(calls[0].parameters) == expected


def test_v41_strict_mode_does_not_flush_rejected_tool(monkeypatch):
    monkeypatch.setattr("lightllm.server.function_call_parser.ENABLE_TOOL_NAME_CHECK", True)
    parser = FunctionCallParser(TOOLS, "deepseekv41")
    _, heads = parser.parse_stream_chunk(f'<{DSML} calls><{DSML} invoke name="missing">')
    assert not heads
    assert parser.flush() == ("", [])


@pytest.mark.parametrize("stream", [False, True])
def test_v41_duplicate_parameters_keep_the_last_value(stream):
    text = (
        f'<{DSML} calls><{DSML} invoke name="ping">'
        f'<{DSML} parameter name="count" string="false">1</{DSML} parameter>'
        f'<{DSML} parameter name="count" string="false">2</{DSML} parameter>'
        f"</{DSML} invoke></{DSML} calls>"
    )
    parser = FunctionCallParser(TOOLS, "deepseekv41")
    if stream:
        calls = []
        for char in text:
            _, deltas = parser.parse_stream_chunk(char)
            calls.extend(deltas)
        _, tails = parser.flush()
        calls.extend(tails)
    else:
        _, calls = parser.parse_non_stream(text)
    raw = "".join(call.parameters for call in calls)
    assert json.loads(raw) == {"count": 2}
    assert raw.count('"count"') == 1


def test_v41_no_tools_guard_suppresses_incomplete_raw_marker():
    from lightllm.server.function_call_parser import NoToolsDsmlLeakGuard

    guard = NoToolsDsmlLeakGuard()
    assert guard.feed("visible\n<") == "visible"
    assert guard.feed(DSML) == ""
    assert guard.flush() == ""
    assert guard.suppressed


def test_v41_token_aware_buffering_keeps_stream_alive(monkeypatch):
    from lightllm.server import api_http, api_openai

    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=StartArgs(tool_call_parser="deepseekv41")))
    token_map = {"</think>": THINK_END_ID, DSML: DSML_ID}
    monkeypatch.setattr("lightllm.utils.config_utils.get_token_id", lambda token: token_map.get(token))
    request = ChatCompletionRequest(model="v41", messages=[], tools=TOOLS)
    parsers = {}

    def feed(token_id, text):
        return api_openai._process_tools_stream(0, text, parsers, request, ordered=True, token_id=token_id)

    feed(1, "<")
    feed(DSML_ID, DSML)
    feed(2, " calls><")
    feed(DSML_ID, DSML)
    heads = feed(3, ' invoke name="ping"><')
    assert len(heads) == 1 and heads[0].name == "ping"
    feed(DSML_ID, DSML)
    keepalive = feed(4, ' parameter name="text" string="true">partial')
    assert len(keepalive) == 1 and keepalive[0].parameters == ""
    assert keepalive[0].tool_index == heads[0].tool_index


def test_v41_non_stream_prompt_already_opened_tool_block(monkeypatch):
    pieces = [
        (1, f'<{DSML} invoke name="ping">'),
        (2, f'<{DSML} parameter name="id" string="false">42</{DSML} parameter>'),
    ]
    _setup_v41_env(monkeypatch, pieces)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value=f"<{DSML} calls>\n"))
    request = ChatCompletionRequest(model="v41", messages=[], tools=TOOLS, tool_choice="required")
    response = asyncio.run(api_openai.chat_completions_impl(request, None))
    assert response.choices[0].finish_reason == "tool_calls"
    call = response.choices[0].message.tool_calls[0].function
    assert call.name == "ping"
    assert json.loads(call.arguments) == {"id": 42}
