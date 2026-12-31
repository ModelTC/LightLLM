import asyncio
import json
import math
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple
from unittest.mock import AsyncMock

import pytest

from lightllm.server import api_http, api_openai
from lightllm.server.api_models import ChatCompletionRequest, Tool
from lightllm.server.core.objs import FinishStatus
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.function_call_parser import FunctionCallParser

DSML = "｜DSML｜ "
TOOLS = [
    Tool.model_validate({"type": "function", "function": {"name": "ping", "parameters": {}}}),
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "val": {}},
                },
            },
        }
    ),
]


def _stream_with_flush(
    text: str,
    chunk_size: int,
    allow_unclosed: bool = True,
) -> Tuple[str, dict[int, dict[str, str]], List[Tuple[str, list]]]:
    parser = FunctionCallParser(tools=TOOLS, tool_call_parser="deepseekv41")
    normal = ""
    calls: dict[int, dict[str, str]] = {}
    for start in range(0, len(text), chunk_size):
        piece_text, deltas = parser.parse_stream_chunk(text[start : start + chunk_size])
        normal += piece_text
        for delta in deltas:
            if delta.name is not None:
                assert delta.tool_index not in calls
                calls[delta.tool_index] = {"name": delta.name, "arguments": ""}
            calls[delta.tool_index]["arguments"] += delta.parameters

    first_flush = parser.flush(allow_unclosed=allow_unclosed)
    normal += first_flush[0]
    for delta in first_flush[1]:
        if delta.name is not None:
            calls[delta.tool_index] = {"name": delta.name, "arguments": ""}
        calls[delta.tool_index]["arguments"] += delta.parameters

    second_flush = parser.flush(allow_unclosed=allow_unclosed)
    return normal, calls, [first_flush, second_flush]


async def _run_asgi_stream(
    monkeypatch: pytest.MonkeyPatch,
    chunks: List[Tuple[str, Optional[int], int]],
    tool_call_parser: str = "deepseekv41",
    reasoning_parser: Any = None,
    tools: List[Tool] = TOOLS,
) -> Tuple[int, List[dict[str, Any]], bool]:
    async def generate(*args: Any, **kwargs: Any):
        for text, token_id, status in chunks:
            yield 0, text, {"id": token_id, "prompt_tokens": 4}, FinishStatus(status)

    args = StartArgs(reasoning_parser=reasoning_parser, tool_call_parser=tool_call_parser)
    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value="prompt"))
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager))

    request = ChatCompletionRequest(
        model="v41",
        messages=[],
        stream=True,
        tools=tools,
        tool_choice="auto",
    )
    response = await api_openai.chat_completions_impl(request, None)

    events: List[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        events.append(message)

    await response.stream_response(send)
    assert events[0]["type"] == "http.response.start"
    status_code = events[0]["status"]
    assert events[-1] == {"type": "http.response.body", "body": b"", "more_body": False}

    raw_bytes = b"".join(ev["body"] for ev in events if ev["type"] == "http.response.body")
    decoded = raw_bytes.decode("utf-8")
    payloads: List[dict[str, Any]] = []
    saw_done = False
    for line in decoded.splitlines():
        if line == "data: [DONE]":
            saw_done = True
        elif line.startswith("data: "):
            payloads.append(json.loads(line[6:]))
    return status_code, payloads, saw_done


@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_empty_invoke_emits_empty_json_once(chunk_size: int) -> None:
    text = f'<{DSML}calls><{DSML}invoke name="ping"></{DSML}invoke></{DSML}calls>'
    normal, calls, flushes = _stream_with_flush(text=text, chunk_size=chunk_size)
    assert normal == ""
    assert list(calls) == [0]
    assert calls[0] == {"name": "ping", "arguments": "{}"}
    assert flushes[0] == ("", [])
    assert flushes[1] == ("", [])


@pytest.mark.parametrize("chunk_size", [1, 7])
def test_invoke_closed_by_calls_wrapper_emits_arguments_once(chunk_size: int) -> None:
    text = f'<{DSML}calls><{DSML}invoke name="ping"></{DSML}calls>tail'
    normal, calls, flushes = _stream_with_flush(text=text, chunk_size=chunk_size, allow_unclosed=True)
    assert normal == "tail"
    assert calls == {0: {"name": "ping", "arguments": "{}"}}
    assert len(flushes[0][1]) == 1
    assert flushes[1] == ("", [])

    normal_no, calls_no, flushes_no = _stream_with_flush(text=text, chunk_size=chunk_size, allow_unclosed=False)
    assert normal_no == "tail"
    assert calls_no == {0: {"name": "ping", "arguments": ""}}
    assert flushes_no[0] == ("", [])
    assert flushes_no[1] == ("", [])


@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_multiple_consecutive_invokes_including_empty(chunk_size: int) -> None:
    text = (
        f"<{DSML}calls>"
        f'<{DSML}invoke name="ping"></{DSML}invoke>'
        f'<{DSML}invoke name="lookup"><{DSML}parameter name="city" string="true">上海</{DSML}parameter></{DSML}invoke>'
        f'<{DSML}invoke name="ping"></{DSML}invoke>'
        f"</{DSML}calls>"
    )
    normal, calls, flushes = _stream_with_flush(text=text, chunk_size=chunk_size)
    assert normal == ""
    assert list(calls) == [0, 1, 2]
    assert calls[0] == {"name": "ping", "arguments": "{}"}
    assert calls[1]["name"] == "lookup"
    assert json.loads(calls[1]["arguments"]) == {"city": "上海"}
    assert calls[2] == {"name": "ping", "arguments": "{}"}
    assert flushes[0] == ("", [])
    assert flushes[1] == ("", [])


def test_flush_recovers_closed_params_and_is_idempotent() -> None:
    text = (
        f'<{DSML}calls><{DSML}invoke name="lookup">'
        f'<{DSML}parameter name="city" string="true">北京</{DSML}parameter>'
        f'<{DSML}parameter name="val" string="true">unclosed_tail'
    )
    normal, calls, flushes = _stream_with_flush(text=text, chunk_size=5, allow_unclosed=True)
    assert normal == ""
    assert calls[0]["name"] == "lookup"
    assert json.loads(calls[0]["arguments"]) == {"city": "北京"}
    assert len(flushes[0][1]) == 1
    assert flushes[1] == ("", [])


def test_flush_empty_unclosed_invoke_and_allow_unclosed_false() -> None:
    text = f'<{DSML}calls><{DSML}invoke name="ping">'
    normal_ok, calls_ok, flushes_ok = _stream_with_flush(text=text, chunk_size=4, allow_unclosed=True)
    assert normal_ok == ""
    assert calls_ok == {0: {"name": "ping", "arguments": "{}"}}
    assert flushes_ok[1] == ("", [])

    normal_no, calls_no, flushes_no = _stream_with_flush(text=text, chunk_size=4, allow_unclosed=False)
    assert normal_no == ""
    assert calls_no == {0: {"name": "ping", "arguments": ""}}
    assert flushes_no[0] == ("", [])
    assert flushes_no[1] == ("", [])


def test_flush_emits_non_dsml_partial_and_hides_raw_dsml() -> None:
    for plain in ("a <", "a < b", "answer<"):
        normal_plain, calls_plain, flushes_plain = _stream_with_flush(text=plain, chunk_size=1)
        assert normal_plain == plain
        assert calls_plain == {}
        assert flushes_plain[1] == ("", [])

    for leaked in ("hi <｜DSML｜ cal", "hi <｜DSML", "hi <｜"):
        normal_dsml, calls_dsml, _ = _stream_with_flush(text=leaked, chunk_size=3)
        assert normal_dsml == "hi "
        assert "DSML" not in normal_dsml
        assert "｜" not in normal_dsml
        assert calls_dsml == {}

    parser = FunctionCallParser(tools=TOOLS, tool_call_parser="deepseekv41")
    parser.detector._buffer = "hi </｜DSML"
    flushed_text, flushed_calls = parser.flush(allow_unclosed=True)
    assert flushed_text == "hi "
    assert flushed_calls == []

    normal_inside, calls_inside, _ = _stream_with_flush(text=f'<{DSML}calls><{DSML}invoke name="pi', chunk_size=4)
    assert normal_inside == ""
    assert calls_inside == {}


@pytest.mark.parametrize(
    "chunks,expected_finish,expect_args",
    [
        (
            [
                (f'<{DSML}calls><{DSML}invoke name="ping">', 1, FinishStatus.NO_FINISH),
                (f"</{DSML}calls", 2, FinishStatus.NO_FINISH),
                (">", 3, FinishStatus.FINISHED_LENGTH),
            ],
            "length",
            "",
        ),
        (
            [
                (f'<{DSML}calls><{DSML}invoke name="ping">', 1, FinishStatus.NO_FINISH),
                (f"</{DSML}calls>", 2, FinishStatus.NO_FINISH),
                ("", None, FinishStatus.FINISHED_ABORTED),
            ],
            "tool_calls",
            "",
        ),
        (
            [
                (f'<{DSML}calls><{DSML}invoke name="ping">', 1, FinishStatus.NO_FINISH),
                (f"</{DSML}calls>", 2, FinishStatus.FINISHED_STOP),
            ],
            "tool_calls",
            "{}",
        ),
        (
            [
                (
                    f'<{DSML}calls><{DSML}invoke name="lookup">'
                    f'<{DSML}parameter name="city" string="true">北京</{DSML}parameter>',
                    1,
                    FinishStatus.NO_FINISH,
                ),
                (f"</{DSML}calls>", 2, FinishStatus.FINISHED_STOP),
            ],
            "tool_calls",
            '{"city": "北京"}',
        ),
    ],
)
def test_calls_wrapper_closing_unclosed_invoke_defers_to_flush(
    monkeypatch: pytest.MonkeyPatch,
    chunks: List[Tuple[str, Optional[int], int]],
    expected_finish: str,
    expect_args: str,
) -> None:
    http_status, payloads, saw_done = asyncio.run(_run_asgi_stream(monkeypatch=monkeypatch, chunks=chunks))
    assert http_status == 200
    assert saw_done is True

    choices = [c for p in payloads for c in p["choices"]]
    assert choices[-1]["finish_reason"] == expected_finish
    tool_deltas = [tc for c in choices for tc in (c["delta"].get("tool_calls") or [])]
    args_str = "".join(tc["function"].get("arguments") or "" for tc in tool_deltas)
    assert args_str == expect_args


@pytest.mark.parametrize(
    "status,expected_finish,expect_args",
    [
        (FinishStatus.FINISHED_STOP, "tool_calls", "{}"),
        (FinishStatus.FINISHED_LENGTH, "length", ""),
        (FinishStatus.FINISHED_ABORTED, "tool_calls", ""),
    ],
)
def test_stream_finish_status_controls_unclosed_flush(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    expected_finish: str,
    expect_args: str,
) -> None:
    chunks = [
        (f'<{DSML}calls><{DSML}invoke name="ping">', 1, FinishStatus.NO_FINISH),
        ("", 2, status),
    ]
    http_status, payloads, saw_done = asyncio.run(_run_asgi_stream(monkeypatch=monkeypatch, chunks=chunks))
    assert http_status == 200
    assert saw_done is True

    choices = [c for p in payloads for c in p["choices"]]
    assert choices[-1]["finish_reason"] == expected_finish
    tool_deltas = [tc for c in choices for tc in (c["delta"].get("tool_calls") or [])]
    names = [tc["function"]["name"] for tc in tool_deltas if tc["function"].get("name")]
    args_str = "".join(tc["function"].get("arguments") or "" for tc in tool_deltas)
    assert names == ["ping"]
    assert args_str == expect_args


def test_qwen3_coder_is_not_affected_by_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        ("<tool_call>\n<function=ping>\n", 1, FinishStatus.NO_FINISH),
        ("", 2, FinishStatus.FINISHED_STOP),
    ]
    http_status, payloads, saw_done = asyncio.run(
        _run_asgi_stream(monkeypatch=monkeypatch, chunks=chunks, tool_call_parser="qwen3_coder")
    )
    assert http_status == 200
    assert saw_done is True

    choices = [c for p in payloads for c in p["choices"]]
    tool_deltas = [tc for c in choices for tc in (c["delta"].get("tool_calls") or [])]
    names = [tc["function"]["name"] for tc in tool_deltas if tc["function"].get("name")]
    args_str = "".join(tc["function"].get("arguments") or "" for tc in tool_deltas)
    assert names == ["ping"]
    assert args_str == ""


@pytest.mark.parametrize(
    "raw_value",
    [
        "NaN",
        "Infinity",
        "-Infinity",
        "1e400",
        "-1e400",
        '{"x": 1e400, "x": 2}',
        '{"x": NaN, "x": 2}',
    ],
)
def test_strict_json_rejects_non_finite_and_duplicate_key_overflow(raw_value: str) -> None:
    text = (
        f'<{DSML}calls><{DSML}invoke name="lookup">'
        f'<{DSML}parameter name="val" string="false">{raw_value}</{DSML}parameter>'
        f"</{DSML}invoke></{DSML}calls>"
    )

    def _reject_const(tok: str) -> Any:
        raise ValueError(tok)

    def _check_finite(tok: str) -> float:
        v = float(tok)
        assert math.isfinite(v)
        return v

    # Non-streaming
    _, non_stream_calls = FunctionCallParser(tools=TOOLS, tool_call_parser="deepseekv41").parse_non_stream(text)
    assert len(non_stream_calls) == 1
    parsed_ns = json.loads(non_stream_calls[0].parameters, parse_float=_check_finite, parse_constant=_reject_const)
    assert parsed_ns == {"val": raw_value}

    # Streaming
    _, stream_calls, _ = _stream_with_flush(text=text, chunk_size=11)
    parsed_s = json.loads(stream_calls[0]["arguments"], parse_float=_check_finite, parse_constant=_reject_const)
    assert parsed_s == {"val": raw_value}


@pytest.mark.parametrize(
    "is_str,raw_value,expected_value",
    [
        ("false", '"\\ud800"', "\ud800"),
        ("true", "\ud800", "\ud800"),
        ("false", "[" * 12000, "[" * 12000),
        ("false", "[" * 12000 + "]" * 12000, "[" * 12000 + "]" * 12000),
    ],
)
def test_surrogate_and_deep_recursion_survive_asgi_streaming(
    monkeypatch: pytest.MonkeyPatch,
    is_str: str,
    raw_value: str,
    expected_value: str,
) -> None:
    text = (
        f'<{DSML}calls><{DSML}invoke name="lookup">'
        f'<{DSML}parameter name="val" string="{is_str}">{raw_value}</{DSML}parameter>'
        f"</{DSML}invoke></{DSML}calls>"
    )
    chunks = [
        (text[:40], 1, FinishStatus.NO_FINISH),
        (text[40:], 2, FinishStatus.FINISHED_STOP),
    ]
    http_status, payloads, saw_done = asyncio.run(_run_asgi_stream(monkeypatch=monkeypatch, chunks=chunks))
    assert http_status == 200
    assert saw_done is True

    choices = [c for p in payloads for c in p["choices"]]
    assert choices[-1]["finish_reason"] == "tool_calls"
    tool_deltas = [tc for c in choices for tc in (c["delta"].get("tool_calls") or [])]
    args_str = "".join(tc["function"].get("arguments") or "" for tc in tool_deltas)
    assert json.loads(args_str) == {"val": expected_value}


def test_deepseek_v4_reasoning_with_v41_unclosed_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "lightllm.server.reasoning_parser.get_token_id",
        lambda token: {"</think>": 128822, "｜DSML｜": 128825}.get(token),
    )
    monkeypatch.setattr(api_openai, "_is_force_thinking_mode", lambda request: True)

    chunks = [
        ("thinking step\n", 10, FinishStatus.NO_FINISH),
        ("<", 11, FinishStatus.NO_FINISH),
        ("｜DSML｜", 128825, FinishStatus.NO_FINISH),
        (' calls><｜DSML｜ invoke name="ping">', 12, FinishStatus.NO_FINISH),
        ("", 13, FinishStatus.FINISHED_STOP),
    ]
    http_status, payloads, saw_done = asyncio.run(
        _run_asgi_stream(
            monkeypatch=monkeypatch,
            chunks=chunks,
            tool_call_parser="deepseekv41",
            reasoning_parser="deepseek-v4",
        )
    )
    assert http_status == 200
    assert saw_done is True

    choices = [c for p in payloads for c in p["choices"]]
    reasoning = "".join(c["delta"].get("reasoning") or "" for c in choices)
    content = "".join(c["delta"].get("content") or "" for c in choices)
    tool_deltas = [tc for c in choices for tc in (c["delta"].get("tool_calls") or [])]
    args_str = "".join(tc["function"].get("arguments") or "" for tc in tool_deltas)
    assert reasoning == "thinking step"
    assert content == ""
    assert [tc["function"]["name"] for tc in tool_deltas if tc["function"].get("name")] == ["ping"]
    assert args_str == "{}"
    assert choices[-1]["finish_reason"] == "tool_calls"
