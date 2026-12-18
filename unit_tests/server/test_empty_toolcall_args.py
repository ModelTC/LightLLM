"""Regression tests for empty/unclosed tool-call arguments in DeepSeek V4.1 DSML streaming.

Covers the SLA_v2 failure mode where an already-emitted tool-call head ended with
`finish_reason="tool_calls"` and `arguments=""` (invalid JSON) because `</｜DSML｜ invoke>`
was omitted, misspelled, or emitted with plain-text `｜DSML｜` tokens before `</｜DSML｜ calls>`
or EOS, as well as valid zero-argument tool calls and literal DSML tags inside string arguments.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightllm.server import api_anthropic, api_http, api_openai, api_responses, build_prompt
from lightllm.server.api_models import ChatCompletionRequest, Tool
from lightllm.server.core.objs import FinishStatus
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.function_call_parser import (
    BaseFormatDetector,
    FunctionCallParser,
    StreamingParseResult,
    ToolCallItem,
)

DSML = "｜DSML｜"
THINK_END_ID = 128822
DSML_ID = 128825

TOOLS = [
    Tool.model_validate({"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}),
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "ask_user_question",
                "parameters": {"type": "object", "properties": {"questions": {"type": "array"}}},
            },
        }
    ),
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "format_final_json_response",
                "parameters": {"type": "object", "properties": {"output": {"type": "object"}}},
            },
        }
    ),
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "WebSearch",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ),
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "WebFetch",
                "parameters": {"type": "object", "properties": {"url": {"type": "string"}}},
            },
        }
    ),
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "Write",
                "parameters": {"type": "object", "properties": {"content": {"type": "string"}}},
            },
        }
    ),
]


def _setup_v41_env(monkeypatch, pieces, *, prompt="prompt", reasoning_parser="deepseek-v4", tool_parser="deepseekv41"):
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

    args = StartArgs(reasoning_parser=reasoning_parser, tool_call_parser=tool_parser)
    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value=prompt))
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


@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_zero_arg_tool_call_stream_and_non_stream(chunk_size):
    text = f'<{DSML} calls>\n<{DSML} invoke name="ping"></{DSML} invoke>\n</{DSML} calls>'
    _, ns_calls = FunctionCallParser(TOOLS, "deepseekv41").parse_non_stream(text)
    assert len(ns_calls) == 1
    assert ns_calls[0].name == "ping"
    assert json.loads(ns_calls[0].parameters) == {}

    parser = FunctionCallParser(TOOLS, "deepseekv41")
    assembled = {}
    for start in range(0, len(text), chunk_size):
        _, deltas = parser.parse_stream_chunk(text[start : start + chunk_size])
        for d in deltas:
            slot = assembled.setdefault(d.tool_index, {"name": "", "arguments": ""})
            if d.name:
                slot["name"] += d.name
            slot["arguments"] += d.parameters
    _, flush_deltas = parser.flush()
    for d in flush_deltas:
        assembled[d.tool_index]["arguments"] += d.parameters
    assert len(assembled) == 1
    assert assembled[0]["name"] == "ping"
    assert json.loads(assembled[0]["arguments"]) == {}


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


def test_unclosed_invoke_before_calls_end_recovers_params(monkeypatch):
    # Model omits </｜DSML｜ invoke> and jumps directly to </｜DSML｜ calls>.
    pieces = [
        (10, "plan\n"),
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="ask_user_question">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="questions" string="false">[{"id":"q1","header":"Confirm"}]</'),
        (DSML_ID, DSML),
        (5, " parameter>\n</"),
        (DSML_ID, DSML),
        (6, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, content, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert content == ""
    assert len(calls) == 1
    assert calls[0]["name"] == "ask_user_question"
    assert json.loads(calls[0]["arguments"]) == {"questions": [{"id": "q1", "header": "Confirm"}]}


def test_unclosed_invoke_zero_arg_before_calls_end_emits_empty_object(monkeypatch):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="ping">\n</'),
        (DSML_ID, DSML),
        (4, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["name"] == "ping"
    assert json.loads(calls[0]["arguments"]) == {}


def test_unclosed_invoke_at_eos_recovers_params_and_valid_json(monkeypatch):
    # Model hits EOS without </｜DSML｜ invoke> or </｜DSML｜ calls>.
    pieces = [
        (10, "reasoning"),
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="format_final_json_response">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="output" string="false">{"verdict":"benign","confidence":0.95}</'),
        (DSML_ID, DSML),
        (5, " parameter>\n"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "classify"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["name"] == "format_final_json_response"
    assert json.loads(calls[0]["arguments"]) == {"output": {"verdict": "benign", "confidence": 0.95}}


def test_plain_bpe_dsml_closing_tags_recover_params_at_eos(monkeypatch):
    # Model opened invoke with genuine special DSML token (128825), then sampled plain
    # BPE tokens (55555 != 128825) for </｜DSML｜ parameter>, </｜DSML｜ invoke>, </｜DSML｜ calls>.
    plain_id = 55555
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="format_final_json_response">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="output" string="false">{"verdict":"leak"}</'),
        (plain_id, DSML),
        (5, " parameter>\n</"),
        (plain_id, DSML),
        (6, " invoke>\n</"),
        (plain_id, DSML),
        (7, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "classify"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["name"] == "format_final_json_response"
    assert json.loads(calls[0]["arguments"]) == {"output": {"verdict": "leak"}}


def test_malformed_closing_tags_and_truncated_json_at_eos_emit_valid_json(monkeypatch):
    # Model opens invoke, emits broken/unclosed JSON parameter, and stops with EOS.
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="format_final_json_response">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="output" string="false">{"verdict": "incomplete'),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "classify"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["name"] == "format_final_json_response"
    assert json.loads(calls[0]["arguments"]) == {}


def test_parallel_calls_second_invoke_unclosed_at_eos(monkeypatch):
    # Reproduces s009193: first invoke WebSearch closes cleanly, second invoke WebFetch
    # misses </｜DSML｜ invoke> before EOS.
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="WebSearch">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="query" string="true">hello</'),
        (DSML_ID, DSML),
        (5, " parameter>\n</"),
        (DSML_ID, DSML),
        (6, " invoke>\n<"),
        (DSML_ID, DSML),
        (7, ' invoke name="WebFetch">\n<'),
        (DSML_ID, DSML),
        (8, ' parameter name="url" string="true">https://example.com</'),
        (DSML_ID, DSML),
        (9, " parameter>\n</invoke>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "search"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert [c["name"] for c in calls] == ["WebSearch", "WebFetch"]
    assert json.loads(calls[0]["arguments"]) == {"query": "hello"}
    assert json.loads(calls[1]["arguments"]) == {"url": "https://example.com"}


def test_parallel_calls_first_invoke_missing_close_before_second_invoke(monkeypatch):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="WebSearch">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="query" string="true">q1</'),
        (DSML_ID, DSML),
        (5, " parameter>\n<"),
        (DSML_ID, DSML),
        (6, ' invoke name="WebFetch">\n<'),
        (DSML_ID, DSML),
        (7, ' parameter name="url" string="true">https://example.com</'),
        (DSML_ID, DSML),
        (8, " parameter>\n</"),
        (DSML_ID, DSML),
        (9, " invoke>\n</"),
        (DSML_ID, DSML),
        (10, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "search"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert [c["name"] for c in calls] == ["WebSearch", "WebFetch"]
    assert json.loads(calls[0]["arguments"]) == {"query": "q1"}
    assert json.loads(calls[1]["arguments"]) == {"url": "https://example.com"}


def test_literal_plain_invoke_close_inside_string_arg_is_preserved(monkeypatch):
    # Plain-text </｜DSML｜ invoke> inside Write content must NOT prematurely close the invoke.
    plain_id = 55555
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="Write">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="content" string="true">before </'),
        (plain_id, DSML),
        (5, " invoke> after</"),
        (DSML_ID, DSML),
        (6, " parameter>\n</"),
        (DSML_ID, DSML),
        (7, " invoke>\n</"),
        (DSML_ID, DSML),
        (8, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "write"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["name"] == "Write"
    assert json.loads(calls[0]["arguments"]) == {"content": f"before </{DSML} invoke> after"}


def test_empty_calls_block_does_not_emit_tool_calls_finish_reason(monkeypatch):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n</"),
        (DSML_ID, DSML),
        (3, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "stop"
    assert calls == []


def test_length_truncation_mid_invoke_preserves_length_finish_reason(monkeypatch):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="Write">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="content" string="true">halfway', FinishStatus.FINISHED_LENGTH),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "write"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "length"
    # Length-truncated streams must NOT fabricate "{}" or convert finish_reason to "tool_calls".
    assert len(calls) == 1
    assert calls[0]["name"] == "Write"
    assert calls[0]["arguments"] == ""


def test_responses_and_anthropic_protocols_get_valid_json_on_unclosed_invoke(monkeypatch):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="ping">\n</'),
        (DSML_ID, DSML),
        (4, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)

    # 1. OpenAI Responses streaming
    chat_req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "ping"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )

    async def collect_responses():
        downstream = await api_openai.chat_completions_impl(chat_req, None)
        source_iter = getattr(downstream, "_structured_chunk_iterator", None) or downstream.body_iterator
        events = []
        async for raw in api_responses._openai_sse_to_responses_events(source_iter, {"model": "v41"}):
            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            for line in s.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        return events

    resp_events = asyncio.run(collect_responses())
    completed = [e for e in resp_events if e.get("type") == "response.completed"]
    assert len(completed) == 1
    fcs = [it for it in completed[0]["response"]["output"] if it.get("type") == "function_call"]
    assert len(fcs) == 1
    assert fcs[0]["name"] == "ping"
    assert json.loads(fcs[0]["arguments"]) == {}

    # 2. Anthropic Messages streaming
    async def collect_anthropic():
        downstream = await api_openai.chat_completions_impl(chat_req, None)
        source_iter = getattr(downstream, "_structured_chunk_iterator", None) or downstream.body_iterator
        events = []
        async for raw in api_anthropic._openai_sse_to_anthropic_events(
            source_iter, requested_model="v41", message_id="msg_test"
        ):
            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            for line in s.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        return events

    anth_events = asyncio.run(collect_anthropic())
    deltas = [
        e["delta"]["partial_json"]
        for e in anth_events
        if e.get("type") == "content_block_delta" and e.get("delta", {}).get("type") == "input_json_delta"
    ]
    assert json.loads("".join(deltas)) == {}
    msg_deltas = [e for e in anth_events if e.get("type") == "message_delta"]
    assert msg_deltas[-1]["delta"]["stop_reason"] == "tool_use"


def test_api_openai_defensive_guard_closes_empty_tool_head_on_stop(monkeypatch):
    # Even if a detector emits a tool head without arguments and never flushes arguments,
    # api_openai.py guarantees valid "{}" JSON before finish_reason="tool_calls".
    class _HeadOnlyDetector(BaseFormatDetector):
        def __init__(self):
            super().__init__()
            self._sent = False

        def has_tool_call(self, text: str) -> bool:
            return True

        def detect_and_parse(self, text: str, tools):
            return StreamingParseResult()

        def parse_streaming_increment(self, new_text: str, tools):
            if not self._sent and new_text:
                self._sent = True
                return StreamingParseResult(calls=[ToolCallItem(tool_index=0, name="ping", parameters="")])
            return StreamingParseResult()

    monkeypatch.setitem(FunctionCallParser.ToolCallParserEnum, "_test_head_only", _HeadOnlyDetector)
    _setup_v41_env(
        monkeypatch,
        [(1, "trigger"), (2, "", FinishStatus.FINISHED_STOP)],
        reasoning_parser=None,
        tool_parser="_test_head_only",
    )
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "ping"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["name"] == "ping"
    assert json.loads(calls[0]["arguments"]) == {}


def test_flush_preserves_literal_plain_invoke_open_inside_string_arg(monkeypatch):
    # Even on EOS flush with plain-BPE closing tags, a literal plain-text
    # `<｜DSML｜ invoke name="ping">` inside Write content must NOT split the invoke.
    plain_id = 55555
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="Write">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="content" string="true">example <'),
        (plain_id, DSML),
        (5, ' invoke name="ping"></'),
        (plain_id, DSML),
        (6, " invoke> end</"),
        (DSML_ID, DSML),
        (7, " parameter>\n</"),
        (plain_id, DSML),
        (8, " invoke>\n</"),
        (plain_id, DSML),
        (9, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "write"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["name"] == "Write"
    assert json.loads(calls[0]["arguments"]) == {
        "content": f'example <{DSML} invoke name="ping"></{DSML} invoke> end'
    }


def test_starts_in_tool_calls_unclosed_invoke_flushes_on_eos(monkeypatch):
    pieces = [
        (1, "<"),
        (DSML_ID, DSML),
        (2, ' invoke name="WebFetch">\n<'),
        (DSML_ID, DSML),
        (3, ' parameter name="url" string="true">https://example.org</'),
        (DSML_ID, DSML),
        (4, " parameter>\n"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces, prompt="<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n")
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "fetch"}],
        tools=TOOLS,
        tool_choice="required",
        thinking={"type": "disabled"},
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["name"] == "WebFetch"
    assert json.loads(calls[0]["arguments"]) == {"url": "https://example.org"}


def test_eos_flush_emits_tool_args_before_trailing_text_all_protocols(monkeypatch):
    # Write followed by plain </invoke></calls>done: flushed tool args MUST precede
    # trailing normal text so Responses doesn't close function_call with arguments=""
    # and Anthropic doesn't reopen block index 0 after opening a text block.
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="Write">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="content" string="true">hello</'),
        (DSML_ID, DSML),
        (5, " parameter>\n</invoke></calls>done"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    chat_req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "write"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )

    # 1. OpenAI Responses
    async def collect_responses():
        downstream = await api_openai.chat_completions_impl(chat_req, None)
        source_iter = getattr(downstream, "_structured_chunk_iterator", None) or downstream.body_iterator
        events = []
        async for raw in api_responses._openai_sse_to_responses_events(source_iter, {"model": "v41"}):
            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            for line in s.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        return events

    resp_events = asyncio.run(collect_responses())
    completed = [e for e in resp_events if e.get("type") == "response.completed"][0]["response"]
    fcs = [it for it in completed["output"] if it.get("type") == "function_call"]
    msgs = [it for it in completed["output"] if it.get("type") == "message"]
    assert len(fcs) == 1
    assert fcs[0]["name"] == "Write"
    assert json.loads(fcs[0]["arguments"]) == {"content": "hello"}
    assert len(msgs) == 1
    assert msgs[0]["content"][0]["text"] == "done"

    # 2. Anthropic Messages
    async def collect_anthropic():
        downstream = await api_openai.chat_completions_impl(chat_req, None)
        source_iter = getattr(downstream, "_structured_chunk_iterator", None) or downstream.body_iterator
        events = []
        async for raw in api_anthropic._openai_sse_to_anthropic_events(
            source_iter, requested_model="v41", message_id="msg_order"
        ):
            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            for line in s.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        return events

    anth_events = asyncio.run(collect_anthropic())
    starts = [(e["index"], e["content_block"]["type"]) for e in anth_events if e.get("type") == "content_block_start"]
    assert starts == [(0, "tool_use"), (1, "text")]
    json_deltas = [
        e["delta"]["partial_json"]
        for e in anth_events
        if e.get("type") == "content_block_delta" and e.get("delta", {}).get("type") == "input_json_delta"
    ]
    assert json.loads("".join(json_deltas)) == {"content": "hello"}
    text_deltas = [
        e["delta"]["text"]
        for e in anth_events
        if e.get("type") == "content_block_delta" and e.get("delta", {}).get("type") == "text_delta"
    ]
    assert "".join(text_deltas) == "done"


def test_aborted_mid_invoke_does_not_flush_or_emit_tool_calls_finish_reason(monkeypatch):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="Write">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="content" string="true">halfway', FinishStatus.FINISHED_ABORTED),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "write"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "stop"
    assert len(calls) == 1
    assert calls[0]["name"] == "Write"
    assert calls[0]["arguments"] == ""


def test_flush_does_not_promote_plain_bpe_invoke_opener_into_tool_call(monkeypatch):
    plain_id = 55555
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (plain_id, DSML),
        (3, ' invoke name="ping"></'),
        (plain_id, DSML),
        (4, " invoke>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "stop"
    assert calls == []


def test_recovery_preserves_literal_close_invoke_in_param_and_does_not_swallow_next_param(monkeypatch):
    plain_id = 55555
    two_param_tools = [
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                    },
                },
            }
        )
    ]
    # Param a has a plain-BPE </｜DSML｜ parameter> AND contains literal `</invoke>`,
    # param b has a genuine special-token </｜DSML｜ parameter>, invoke ends at </｜DSML｜ calls>.
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>\n<"),
        (DSML_ID, DSML),
        (3, ' invoke name="edit_file">\n<'),
        (DSML_ID, DSML),
        (4, ' parameter name="a" string="true">before </invoke> after</'),
        (plain_id, DSML),
        (5, " parameter>\n<"),
        (DSML_ID, DSML),
        (6, ' parameter name="b" string="true">second </invoke> val</'),
        (DSML_ID, DSML),
        (7, " parameter>\n</"),
        (DSML_ID, DSML),
        (8, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "edit"}],
        tools=two_param_tools,
        tool_choice="auto",
        stream=True,
    )
    finish_reason, _, calls = _collect_chat_stream(req)
    assert finish_reason == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["name"] == "edit_file"
    assert json.loads(calls[0]["arguments"]) == {
        "a": "before </invoke> after",
        "b": "second </invoke> val",
    }


def test_dsml_params_to_json_rejects_non_standard_nan_and_infinity():
    num_tools = [
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "parameters": {"type": "object", "properties": {"x": {}, "y": {}, "z": {}}},
                },
            }
        )
    ]
    text = (
        f'<{DSML} calls><{DSML} invoke name="calc">'
        f'<{DSML} parameter name="x" string="false">1e400</{DSML} parameter>'
        f'<{DSML} parameter name="y" string="false">NaN</{DSML} parameter>'
        f'<{DSML} parameter name="z" string="false">Infinity</{DSML} parameter>'
        f"</{DSML} invoke></{DSML} calls>"
    )
    _, calls = FunctionCallParser(num_tools, "deepseekv41").parse_non_stream(text)
    assert len(calls) == 1

    def _forbid_constant(tok):
        raise AssertionError(f"Non-standard JSON constant emitted: {tok}")

    parsed = json.loads(calls[0].parameters, parse_constant=_forbid_constant)
    assert parsed == {"x": "1e400", "y": "NaN", "z": "Infinity"}


def test_large_100kb_streaming_invoke_stays_linear_time(monkeypatch):
    import time

    token_map = {"</think>": THINK_END_ID, DSML: DSML_ID}
    monkeypatch.setattr("lightllm.utils.config_utils.get_token_id", lambda t: token_map.get(t))

    payload_chunks = ["abcdefghij" * 2] * 5000  # 100 KB across 5,000 chunks
    # 1. Token-ID-tracked streaming
    p_tid = FunctionCallParser(TOOLS, "deepseekv41")
    t0 = time.monotonic()
    for tid, piece in [
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls><"),
        (DSML_ID, DSML),
        (3, ' invoke name="Write"><'),
        (DSML_ID, DSML),
        (4, ' parameter name="content" string="true">'),
    ]:
        p_tid.parse_stream_chunk(piece, token_id=tid)
    for chunk in payload_chunks:
        p_tid.parse_stream_chunk(chunk, token_id=100)
    args_tid = ""
    for tid, piece in [
        (5, "</"),
        (DSML_ID, DSML),
        (6, " parameter></"),
        (DSML_ID, DSML),
        (7, " invoke></"),
        (DSML_ID, DSML),
        (8, " calls>"),
    ]:
        _, deltas = p_tid.parse_stream_chunk(piece, token_id=tid)
        for d in deltas:
            args_tid += d.parameters
    elapsed_tid = time.monotonic() - t0
    assert json.loads(args_tid) == {"content": "".join(payload_chunks)}
    assert elapsed_tid < 2.0

    # 2. Non-token-ID streaming
    p_plain = FunctionCallParser(TOOLS, "deepseekv41")
    t1 = time.monotonic()
    p_plain.parse_stream_chunk(f'<{DSML} calls><{DSML} invoke name="Write"><{DSML} parameter name="content" string="true">')
    for chunk in payload_chunks:
        p_plain.parse_stream_chunk(chunk)
    _, deltas = p_plain.parse_stream_chunk(f"</{DSML} parameter></{DSML} invoke></{DSML} calls>")
    elapsed_plain = time.monotonic() - t1
    assert json.loads("".join(d.parameters for d in deltas)) == {"content": "".join(payload_chunks)}
    assert elapsed_plain < 2.0


def test_plain_bpe_dsml_opener_codex_exec_command_parses_in_stream(monkeypatch):
    # Reproduces Codex Desktop leak where the model emits canonical <｜DSML｜ calls>
    # using plain BPE tokens (28217='｜', 10525='DS', 7398='ML', 28217='｜') instead of
    # added token 128825 ('｜DSML｜').
    def plain_dsml():
        return [(28217, "｜"), (10525, "DS"), (7398, "ML"), (28217, "｜")]

    exec_tools = [
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "exec_command",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cmd": {"type": "string"},
                            "workdir": {"type": "string"},
                            "sandbox_permissions": {"type": "string"},
                            "justification": {"type": "string"},
                            "prefix_rule": {"type": "array"},
                        },
                    },
                },
            }
        )
    ]
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "\n\n<"),
        *plain_dsml(),
        (2, " calls>\n<"),
        *plain_dsml(),
        (3, ' invoke name="exec_command">\n<'),
        *plain_dsml(),
        (4, ' parameter name="cmd" string="true">cat SKILL.md</'),
        *plain_dsml(),
        (5, " parameter>\n<"),
        *plain_dsml(),
        (6, ' parameter name="workdir" string="true">/tmp/q27</'),
        *plain_dsml(),
        (7, " parameter>\n<"),
        *plain_dsml(),
        (8, ' parameter name="sandbox_permissions" string="true">require_escalated</'),
        *plain_dsml(),
        (9, " parameter>\n<"),
        *plain_dsml(),
        (10, ' parameter name="justification" string="true">Read skill</'),
        *plain_dsml(),
        (11, " parameter>\n<"),
        *plain_dsml(),
        (12, ' parameter name="prefix_rule" string="false">["cat", "SKILL.md"]</'),
        *plain_dsml(),
        (13, " parameter>\n</"),
        *plain_dsml(),
        (14, " invoke>\n</"),
        *plain_dsml(),
        (15, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "analyze resume"}],
        tools=exec_tools,
        tool_choice="auto",
        stream=True,
    )
    finish, content, calls = _collect_chat_stream(req)
    assert finish == "tool_calls"
    assert not content.strip()
    assert len(calls) == 1
    assert calls[0]["name"] == "exec_command"
    assert json.loads(calls[0]["arguments"]) == {
        "cmd": "cat SKILL.md",
        "workdir": "/tmp/q27",
        "sandbox_permissions": "require_escalated",
        "justification": "Read skill",
        "prefix_rule": ["cat", "SKILL.md"],
    }


def test_plain_bpe_dsml_opener_in_markdown_code_fence_stays_prose(monkeypatch):
    plain_id = 55555
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "Example:\n``"),
        (2, "`xml\n<"),
        (plain_id, DSML),
        (3, " calls>\n<"),
        (plain_id, DSML),
        (4, ' invoke name="ping"></'),
        (plain_id, DSML),
        (5, " invoke>\n</"),
        (plain_id, DSML),
        (6, " calls>\n```\n"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "show syntax"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish, content, calls = _collect_chat_stream(req)
    assert finish == "stop"
    assert calls == []
    assert f"<{DSML} calls>" in content
    assert 'invoke name="ping"' in content


def test_plain_bpe_dsml_opener_with_unknown_tool_or_prose_stays_prose(monkeypatch):
    plain_id = 55555
    # 1. Line-start plain-BPE DSML with an unregistered example tool name stays prose.
    pieces_unknown = [
        (THINK_END_ID, "</think>"),
        (1, "Syntax:\n<"),
        (plain_id, DSML),
        (2, " calls>\n<"),
        (plain_id, DSML),
        (3, ' invoke name="example_tool"></'),
        (plain_id, DSML),
        (4, " invoke>\n</"),
        (plain_id, DSML),
        (5, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces_unknown)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "show syntax"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
    )
    finish, content, calls = _collect_chat_stream(req)
    assert finish == "stop"
    assert calls == []
    assert 'invoke name="example_tool"' in content

    # 2. Line-start plain-BPE <｜DSML｜ calls> followed by prose (not an invoke) stays prose.
    pieces_prose = [
        (THINK_END_ID, "</think>"),
        (1, "\n<"),
        (plain_id, DSML),
        (2, " calls> is the opening wrapper."),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces_prose)
    finish2, content2, calls2 = _collect_chat_stream(req)
    assert finish2 == "stop"
    assert calls2 == []
    assert content2 == f"\n<{DSML} calls> is the opening wrapper."


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "wrapper,sep,param_attr,raw_val,expected_val",
    [
        ("calls", "", ' string="true"', "ok", "ok"),
        ("calls", "  ", ' string="true"', "ok", "ok"),
        ("tool_calls", " ", "", "42", 42),
    ],
    ids=["no_space", "double_space", "tool_calls_optional_string_attr"],
)
def test_v41_dsml_whitespace_and_wrapper_variants(monkeypatch, stream, wrapper, sep, param_attr, raw_val, expected_val):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "\n\n<"),
        (DSML_ID, DSML),
        (2, f"{sep}{wrapper}>\n<"),
        (DSML_ID, DSML),
        (3, f'{sep}invoke name="ping">\n<'),
        (DSML_ID, DSML),
        (4, f'{sep}parameter name="x"{param_attr}>{raw_val}</'),
        (DSML_ID, DSML),
        (5, f"{sep}parameter>\n</"),
        (DSML_ID, DSML),
        (6, f"{sep}invoke>\n</"),
        (DSML_ID, DSML),
        (7, f"{sep}{wrapper}>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "ping"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=stream,
    )
    if stream:
        finish, content, calls = _collect_chat_stream(req)
    else:
        resp = asyncio.run(api_openai.chat_completions_impl(req, None))
        ch = resp.choices[0]
        finish, content = ch.finish_reason, ch.message.content
        calls = [tc.function.model_dump() for tc in ch.message.tool_calls or []]
    assert finish == "tool_calls"
    assert not content.strip()
    assert len(calls) == 1
    assert calls[0]["name"] == "ping"
    assert json.loads(calls[0]["arguments"]) == {"x": expected_val}


def test_v41_non_stream_recovers_unclosed_invoke_and_missing_space(monkeypatch):
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "\n<"),
        (DSML_ID, DSML),
        (2, "calls>\n<"),
        (DSML_ID, DSML),
        (3, 'invoke name="WebFetch">\n<'),
        (DSML_ID, DSML),
        (4, 'parameter name="url" string="true">https://example.com</parameter>\n'),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "fetch"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=False,
    )
    resp = asyncio.run(api_openai.chat_completions_impl(req, None))
    ch = resp.choices[0]
    assert ch.finish_reason == "tool_calls"
    assert ch.message.content == ""
    assert len(ch.message.tool_calls) == 1
    assert ch.message.tool_calls[0].function.name == "WebFetch"
    assert json.loads(ch.message.tool_calls[0].function.arguments) == {"url": "https://example.com"}


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("opener_tail", ["calls>", " tool_calls>"], ids=["no_space_calls", "spaced_tool_calls"])
def test_reasoning_parser_exits_on_v41_dsml_variants_without_think_end(monkeypatch, stream, opener_tail):
    pieces = [
        (10, "plan step\n"),
        (11, "<"),
        (DSML_ID, DSML),
        (12, f"{opener_tail}\n<"),
        (DSML_ID, DSML),
        (13, ' invoke name="ping"></'),
        (DSML_ID, DSML),
        (14, " invoke>\n</"),
        (DSML_ID, DSML),
        (15, opener_tail),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "ping"}],
        tools=TOOLS,
        tool_choice="auto",
        stream=stream,
    )
    if stream:
        finish, content, calls = _collect_chat_stream(req)
    else:
        resp = asyncio.run(api_openai.chat_completions_impl(req, None))
        ch = resp.choices[0]
        finish, content = ch.finish_reason, ch.message.content
        assert ch.message.reasoning == "plan step"
        calls = [tc.function.model_dump() for tc in ch.message.tool_calls or []]
    assert finish == "tool_calls"
    assert not content.strip()
    assert len(calls) == 1
    assert calls[0]["name"] == "ping"
    assert json.loads(calls[0]["arguments"]) == {}


@pytest.mark.parametrize(
    "tools_arg,tool_choice,env_val,expected_banned",
    [
        (None, "auto", None, []),
        (None, "auto", "1", [DSML_ID]),
        ([], "auto", "1", [DSML_ID]),
        (TOOLS, "none", "1", [DSML_ID]),
        (TOOLS, "auto", "1", []),
        (None, "auto", "0", []),
    ],
    ids=[
        "default_off",
        "opt_in_no_tools",
        "opt_in_empty_tools",
        "opt_in_tool_choice_none",
        "opt_in_with_tools",
        "explicit_disabled",
    ],
)
def test_no_tools_bans_dsml_special_token_in_sampling_params(
    monkeypatch, tools_arg, tool_choice, env_val, expected_banned
):
    if env_val is None:
        monkeypatch.delenv("LIGHTLLM_BAN_DSML_WITHOUT_TOOLS", raising=False)
    else:
        monkeypatch.setenv("LIGHTLLM_BAN_DSML_WITHOUT_TOOLS", env_val)

    captured = {}
    token_map = {"</think>": THINK_END_ID, DSML: DSML_ID}
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda t: token_map.get(t))
    monkeypatch.setattr("lightllm.utils.config_utils.get_token_id", lambda t: token_map.get(t))

    async def generate(prompt, sampling_params, multimodal_params, request=None):
        captured["invalid_token_ids"] = sampling_params.invalid_token_ids.to_list()
        yield 0, "ok", {"id": 1, "prompt_tokens": 5}, FinishStatus(FinishStatus.FINISHED_STOP)

    args = StartArgs(reasoning_parser="deepseek-v4", tool_call_parser="deepseekv41")
    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value="prompt"))
    monkeypatch.setattr(build_prompt, "tokenizer_supports_force_thinking", lambda: True)
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager))

    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools_arg,
        tool_choice=tool_choice,
        stream=False,
    )
    asyncio.run(api_openai.chat_completions_impl(req, None))
    assert captured["invalid_token_ids"] == expected_banned


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "tools_arg,tool_choice",
    [(None, "auto"), ([], "auto"), (TOOLS, "none")],
    ids=["no_tools", "empty_tools", "tool_choice_none"],
)
def test_no_tools_dsml_leak_guard_suppresses_zip_case_and_emits_fallback(
    monkeypatch, stream, tools_arg, tool_choice
):
    from lightllm.server.function_call_parser import DEFAULT_NO_TOOLS_DSML_FALLBACK_TEXT

    monkeypatch.delenv("LIGHTLLM_GUARD_DSML_WITHOUT_TOOLS", raising=False)
    monkeypatch.delenv("LIGHTLLM_NO_TOOLS_DSML_FALLBACK_TEXT", raising=False)
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "\n\n<"),
        (28217, "｜"),
        (10525, "DS"),
        (7398, "ML"),
        (28217, "｜"),
        (2, " calls>\n<"),
        (28217, "｜"),
        (10525, "DS"),
        (7398, "ML"),
        (28217, "｜"),
        (3, ' invoke name="workspace_shell">\n<'),
        (28217, "｜"),
        (10525, "DS"),
        (7398, "ML"),
        (28217, "｜"),
        (4, ' parameter name="command" string="true">date -u; curl weather</'),
        (28217, "｜"),
        (10525, "DS"),
        (7398, "ML"),
        (28217, "｜"),
        (5, " parameter>\n</"),
        (28217, "｜"),
        (10525, "DS"),
        (7398, "ML"),
        (28217, "｜"),
        (6, " invoke>\n</"),
        (28217, "｜"),
        (10525, "DS"),
        (7398, "ML"),
        (28217, "｜"),
        (7, " calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "大庆天气"}],
        tools=tools_arg,
        tool_choice=tool_choice,
        stream=stream,
    )
    if stream:
        finish, content, calls = _collect_chat_stream(req)
    else:
        resp = asyncio.run(api_openai.chat_completions_impl(req, None))
        ch = resp.choices[0]
        finish, content = ch.finish_reason, ch.message.content
        calls = [tc.function.model_dump() for tc in ch.message.tool_calls or []]
    assert finish == "stop"
    assert calls == []
    assert "DSML" not in content
    assert content == DEFAULT_NO_TOOLS_DSML_FALLBACK_TEXT


@pytest.mark.parametrize("stream", [True, False])
def test_no_tools_dsml_leak_guard_keeps_preamble_and_drops_unclosed_dsml(monkeypatch, stream):
    monkeypatch.delenv("LIGHTLLM_GUARD_DSML_WITHOUT_TOOLS", raising=False)
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "我目前无法直接联网查天气。"),
        (2, "\n\n<"),
        (28217, "｜"),
        (10525, "DS"),
        (7398, "ML"),
        (28217, "｜"),
        (3, ' calls>\n<｜DSML｜ invoke name="workspace_shell">truncated'),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "大庆天气"}],
        tools=None,
        stream=stream,
    )
    if stream:
        finish, content, calls = _collect_chat_stream(req)
    else:
        resp = asyncio.run(api_openai.chat_completions_impl(req, None))
        ch = resp.choices[0]
        finish, content = ch.finish_reason, ch.message.content
        calls = [tc.function.model_dump() for tc in ch.message.tool_calls or []]
    assert finish == "stop"
    assert calls == []
    assert "DSML" not in content
    assert content == "我目前无法直接联网查天气。"


def test_no_tools_dsml_leak_guard_preserves_normal_html_and_respects_env(monkeypatch):
    # Normal angle-bracket content is untouched.
    pieces_html = [
        (THINK_END_ID, "</think>"),
        (1, "Check <div>a < b</div> and <workspace>ok</workspace>."),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces_html)
    req = ChatCompletionRequest(model="v41", messages=[{"role": "user", "content": "html"}], stream=True)
    finish, content, calls = _collect_chat_stream(req)
    assert finish == "stop"
    assert calls == []
    assert content == "Check <div>a < b</div> and <workspace>ok</workspace>."

    # Custom fallback text and disable flag are honored.
    pieces_dsml = [
        (THINK_END_ID, "</think>"),
        (1, f'<{DSML} calls><{DSML} invoke name="workspace_shell"></{DSML} invoke></{DSML} calls>'),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces_dsml)
    monkeypatch.setenv("LIGHTLLM_NO_TOOLS_DSML_FALLBACK_TEXT", "custom fallback")
    _, content_custom, _ = _collect_chat_stream(req)
    assert content_custom == "custom fallback"

    monkeypatch.setenv("LIGHTLLM_GUARD_DSML_WITHOUT_TOOLS", "0")
    _, content_raw, _ = _collect_chat_stream(req)
    assert f"<{DSML} calls>" in content_raw


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("use_special_tid", [True, False], ids=["special_tid", "plain_bpe"])
def test_v41_bare_invoke_without_calls_wrapper_parses_tool_call(monkeypatch, stream, use_special_tid):
    ping_tools = [
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
                },
            }
        )
    ]
    if use_special_tid:
        pieces = [
            (THINK_END_ID, "</think>"),
            (1, "<"),
            (DSML_ID, DSML),
            (2, ' invoke name="ping">\n<'),
            (DSML_ID, DSML),
            (3, ' parameter name="x" string="true">ok</'),
            (DSML_ID, DSML),
            (4, " parameter>\n</"),
            (DSML_ID, DSML),
            (5, " invoke>"),
            (1, "", FinishStatus.FINISHED_STOP),
        ]
    else:
        pieces = [
            (THINK_END_ID, "</think>"),
            (1, "<"),
            (28217, "｜"),
            (10525, "DS"),
            (7398, "ML"),
            (28217, "｜"),
            (2, ' invoke name="ping">\n<'),
            (28217, "｜"),
            (10525, "DS"),
            (7398, "ML"),
            (28217, "｜"),
            (3, ' parameter name="x" string="true">ok</'),
            (28217, "｜"),
            (10525, "DS"),
            (7398, "ML"),
            (28217, "｜"),
            (4, " parameter>\n</"),
            (28217, "｜"),
            (10525, "DS"),
            (7398, "ML"),
            (28217, "｜"),
            (5, " invoke>"),
            (1, "", FinishStatus.FINISHED_STOP),
        ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "call ping"}],
        tools=ping_tools,
        tool_choice="auto",
        stream=stream,
    )
    if stream:
        finish, content, calls = _collect_chat_stream(req)
    else:
        resp = asyncio.run(api_openai.chat_completions_impl(req, None))
        ch = resp.choices[0]
        finish, content = ch.finish_reason, ch.message.content
        calls = [tc.function.model_dump() for tc in ch.message.tool_calls or []]
    assert finish == "tool_calls"
    assert "DSML" not in (content or "")
    assert len(calls) == 1
    assert calls[0]["name"] == "ping"
    assert json.loads(calls[0]["arguments"]) == {"x": "ok"}


def test_v41_bare_invoke_exits_reasoning_without_think_end(monkeypatch):
    ping_tools = [
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
                },
            }
        )
    ]
    pieces = [
        (1, "Let me call ping.\n"),
        (2, "<"),
        (DSML_ID, DSML),
        (3, ' invoke name="ping"><'),
        (DSML_ID, DSML),
        (4, ' parameter name="x" string="true">ok</'),
        (DSML_ID, DSML),
        (5, " parameter></"),
        (DSML_ID, DSML),
        (6, " invoke>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "ping"}],
        tools=ping_tools,
        tool_choice="auto",
        stream=True,
    )
    finish, content, calls = _collect_chat_stream(req)
    assert finish == "tool_calls"
    assert "DSML" not in content
    assert len(calls) == 1
    assert calls[0]["name"] == "ping"
    assert json.loads(calls[0]["arguments"]) == {"x": "ok"}


@pytest.mark.parametrize("stream", [True, False])
def test_v41_halfwidth_pipe_dsml_with_tools_parses_tool_call(monkeypatch, stream):
    ping_tools = [
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
                },
            }
        )
    ]
    pieces = [
        (THINK_END_ID, "</think>"),
        (1, "<|DSML| calls>\n"),
        (2, '<|DSML| invoke name="ping">\n'),
        (3, '<|DSML| parameter name="x" string="true">ok</|DSML| parameter>\n'),
        (4, "</|DSML| invoke>\n</|DSML| calls>"),
        (1, "", FinishStatus.FINISHED_STOP),
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "ping"}],
        tools=ping_tools,
        tool_choice="auto",
        stream=stream,
    )
    if stream:
        finish, content, calls = _collect_chat_stream(req)
    else:
        resp = asyncio.run(api_openai.chat_completions_impl(req, None))
        ch = resp.choices[0]
        finish, content = ch.finish_reason, ch.message.content
        calls = [tc.function.model_dump() for tc in ch.message.tool_calls or []]
    assert finish == "tool_calls"
    assert "DSML" not in (content or "")
    assert len(calls) == 1
    assert calls[0]["name"] == "ping"
    assert json.loads(calls[0]["arguments"]) == {"x": "ok"}


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "raw_output",
    [
        "<｜DSML｜ calls",
        "<｜DSML｜",
        "<|DSML| calls>\n<|DSML| invoke name=\"ws\"><|DSML| parameter name=\"c\" string=\"true\">ls</|DSML| parameter></|DSML| invoke></|DSML| calls>",
        "< ｜DSML｜ calls>\n<｜DSML｜ invoke name='ws' extra='1'>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        "<｜DSML｜\ncalls>\n<｜DSML｜ invoke name=\"ws\"></｜DSML｜ invoke>\n</｜DSML｜ calls>",
        '<｜DSML｜ parameter name="x" string="true">hello</｜DSML｜ parameter>\n</｜DSML｜ calls>',
        "｜DSML｜",
    ],
    ids=[
        "truncated_calls",
        "truncated_prefix",
        "halfwidth_pipe",
        "leading_space_and_single_quotes",
        "newline_inside_tag",
        "orphan_param_and_close",
        "bare_dsml_token",
    ],
)
def test_no_tools_dsml_leak_guard_blocks_all_redteam_variants(monkeypatch, stream, raw_output):
    from lightllm.server.function_call_parser import DEFAULT_NO_TOOLS_DSML_FALLBACK_TEXT

    monkeypatch.delenv("LIGHTLLM_GUARD_DSML_WITHOUT_TOOLS", raising=False)
    monkeypatch.delenv("LIGHTLLM_NO_TOOLS_DSML_FALLBACK_TEXT", raising=False)
    pieces = [(THINK_END_ID, "</think>")] + [(10 + i, ch) for i, ch in enumerate(raw_output)] + [
        (1, "", FinishStatus.FINISHED_STOP)
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(model="v41", messages=[{"role": "user", "content": "test"}], stream=stream)
    if stream:
        finish, content, calls = _collect_chat_stream(req)
    else:
        resp = asyncio.run(api_openai.chat_completions_impl(req, None))
        ch = resp.choices[0]
        finish, content = ch.finish_reason, ch.message.content
        calls = [tc.function.model_dump() for tc in ch.message.tool_calls or []]
    assert finish == "stop"
    assert calls == []
    assert "DSML" not in content
    assert content == DEFAULT_NO_TOOLS_DSML_FALLBACK_TEXT


def test_no_tools_dsml_leak_guard_preserves_fullwidth_pipe_and_ascii_dsml_prose(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_GUARD_DSML_WITHOUT_TOOLS", raising=False)
    text = "标题｜副标题：关于 DSML 缩写与 <div>a < b</div> 的说明。"
    pieces = [(THINK_END_ID, "</think>")] + [(10 + i, ch) for i, ch in enumerate(text)] + [
        (1, "", FinishStatus.FINISHED_STOP)
    ]
    _setup_v41_env(monkeypatch, pieces)
    req = ChatCompletionRequest(model="v41", messages=[{"role": "user", "content": "prose"}], stream=True)
    finish, content, calls = _collect_chat_stream(req)
    assert finish == "stop"
    assert calls == []
    assert content == text
