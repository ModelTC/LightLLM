import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from typing import Any, Dict, Iterable, Optional, Tuple, Union

import pytest

from lightllm.server import api_http, api_openai, build_prompt
from lightllm.server.api_models import ChatCompletionRequest, Tool
from lightllm.server.core.objs import FinishStatus
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.reasoning_parser import ReasoningParser

DSML = "\uff5cDSML\uff5c"
V4_OPEN = f"<{DSML}tool_calls>"
V4_CLOSE = f"</{DSML}tool_calls>"
V41_OPEN = f"<{DSML} calls>"
V41_CLOSE = f"</{DSML} calls>"
THINK_END_ID = 128822
DSML_ID = 128825


def _patch_token_ids(monkeypatch: pytest.MonkeyPatch, token_map: Optional[Dict[str, Any]] = None) -> None:
    mapping = {"</think>": THINK_END_ID, DSML: DSML_ID} if token_map is None else token_map
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda token: mapping.get(token))


def _stream_parse(parser: ReasoningParser, stream: Iterable[Union[str, Tuple[int, str]]]) -> Tuple[str, str]:
    reasoning_out = ""
    normal_out = ""
    for item in stream:
        if isinstance(item, tuple):
            tid, piece = item
            parser.update_reasoning_token_count(tid, piece)
            r, n = parser.parse_stream_chunk(piece, token_id=tid)
        else:
            r, n = parser.parse_stream_chunk(item, token_id=None)
        reasoning_out += r or ""
        normal_out += n or ""
    fr, fn = parser.flush()
    return reasoning_out + (fr or ""), normal_out + (fn or "")


@pytest.mark.parametrize("opener", [V4_OPEN, V41_OPEN])
def test_non_stream_implicit_dsml_exit_without_think_end(monkeypatch, opener):
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=False, force_reasoning=True)
    text = f'plan step 1\n{opener}<{DSML} invoke name="lookup"></{DSML} invoke>'
    reasoning, normal = rp.parse_non_stream(text)
    assert reasoning == "plan step 1"
    assert normal == f'{opener}<{DSML} invoke name="lookup"></{DSML} invoke>'


@pytest.mark.parametrize("opener,closer", [(V4_OPEN, V4_CLOSE), (V41_OPEN, V41_CLOSE)])
def test_non_stream_preserves_think_tags_inside_dsml_parameter(monkeypatch, opener, closer):
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=False, force_reasoning=True)
    payload = (
        f'{opener}<{DSML} invoke name="Write">'
        f'<{DSML} parameter name="content" string="true"><think>literal</think></{DSML} parameter>'
        f"</{DSML} invoke>{closer}"
    )
    reasoning, normal = rp.parse_non_stream(f"<think>analyze\n{payload}")
    assert reasoning == "analyze"
    assert normal == payload

    rp_no_force = ReasoningParser(model_type="deepseek-v4", stream_reasoning=False, force_reasoning=False)
    reasoning_nf, normal_nf = rp_no_force.parse_non_stream(payload)
    assert reasoning_nf == ""
    assert normal_nf == payload


def test_non_stream_midline_dsml_stays_in_reasoning(monkeypatch):
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=False, force_reasoning=True)
    text = f"note that {V41_OPEN} is a marker\n</think>answer"
    reasoning, normal = rp.parse_non_stream(text)
    assert reasoning == f"note that {V41_OPEN} is a marker"
    assert normal == "answer"


@pytest.mark.parametrize("opener", [V4_OPEN, V41_OPEN])
def test_streaming_implicit_exit_text_only_and_split_opener(monkeypatch, opener):
    _patch_token_ids(monkeypatch, {})
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    full = f'think step 1\n{opener}<{DSML} invoke name="lookup"></{DSML} invoke>'
    chunks = [full[i : i + 3] for i in range(0, len(full), 3)]
    reasoning, normal = _stream_parse(rp, chunks)
    assert reasoning == "think step 1"
    assert normal == f'{opener}<{DSML} invoke name="lookup"></{DSML} invoke>'


def test_streaming_token_id_plain_markers_stay_literal_and_counting_stops(monkeypatch):
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    stream = [
        (10, "Let me quote "),
        (11, "</"),
        (12, "think"),
        (13, ">"),
        (14, " and\n"),
        (15, "<"),
        (16, DSML),  # plain token ID != DSML_ID
        (17, " calls>"),
        (18, " safely.\n"),
        (THINK_END_ID, "</think>"),
        (19, "Final answer."),
    ]
    reasoning, normal = _stream_parse(rp, stream)
    assert reasoning == f"Let me quote </think> and\n{V41_OPEN} safely."
    assert normal == "Final answer."
    assert rp.reasoning_tokens == 9


def test_streaming_token_id_implicit_exit_after_plain_dsml_line(monkeypatch):
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    stream = [
        (10, "draft\n"),
        (11, "<"),
        (16, DSML),  # plain line-start DSML opener must stay in reasoning
        (12, " calls>\n"),
        (13, "<"),
        (DSML_ID, DSML),  # genuine line-start DSML opener must end reasoning
        (14, " calls>"),
        (15, "payload"),
    ]
    reasoning, normal = _stream_parse(rp, stream)
    assert reasoning == f"draft\n{V41_OPEN}"
    assert normal == f"{V41_OPEN}payload"
    assert rp.reasoning_tokens == 4


def test_streaming_implicit_exit_at_start_counts_zero_reasoning_tokens(monkeypatch):
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    stream = [
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls>"),
        (3, "body"),
    ]
    reasoning, normal = _stream_parse(rp, stream)
    assert reasoning == ""
    assert normal == f"{V41_OPEN}body"
    assert rp.reasoning_tokens == 0


def test_streaming_midline_special_dsml_does_not_exit_reasoning(monkeypatch):
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    stream = [
        (10, "example "),
        (11, "<"),
        (DSML_ID, DSML),
        (12, " calls>"),
        (13, " end\n"),
        (THINK_END_ID, "</think>"),
        (14, "done"),
    ]
    reasoning, normal = _stream_parse(rp, stream)
    assert reasoning == f"example {V41_OPEN} end"
    assert normal == "done"
    assert rp.reasoning_tokens == 5


def test_streaming_think_tag_inside_dsml_arg_when_reasoning_disabled(monkeypatch):
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=False)
    stream = [
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls><"),
        (DSML_ID, DSML),
        (3, ' parameter name="x" string="true"><think>hi</think></'),
        (DSML_ID, DSML),
        (4, " parameter></"),
        (DSML_ID, DSML),
        (5, " calls>"),
    ]
    reasoning, normal = _stream_parse(rp, stream)
    assert reasoning == ""
    assert "<think>hi</think>" in normal
    assert rp.reasoning_tokens == 0


def test_detector_initializes_without_tokenizer(monkeypatch):
    def _no_tokenizer(_token):
        raise AttributeError("tokenizer is None")

    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", _no_tokenizer)
    detector_cls = ReasoningParser.DetectorMap["deepseek-v4"]
    detector = detector_cls(force_reasoning=True)
    assert detector._token_id_capable is False
    res = detector.parse_streaming_increment(f"note\n{V41_OPEN}body", token_id=DSML_ID)
    assert res.reasoning_text == "note"
    assert res.normal_text == f"{V41_OPEN}body"


def test_bool_token_id_rejected_from_token_id_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_token_ids(monkeypatch, {"</think>": True, DSML: DSML_ID})
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    assert rp.detector._token_id_capable is False
    assert rp.detector._think_end_token_id is None


def test_unk_token_id_rejected_from_token_id_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_token_ids(monkeypatch, {"</think>": 0, DSML: DSML_ID})
    monkeypatch.setattr(build_prompt, "tokenizer", SimpleNamespace(unk_token_id=0))
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    assert rp.detector._token_id_capable is False
    assert rp.detector._think_end_token_id is None


def test_non_stream_midline_think_tag_stays_normal_when_reasoning_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=False, force_reasoning=False)
    text = "prefix <think>literal</think> suffix"
    reasoning, normal = rp.parse_non_stream(text)
    assert reasoning == ""
    assert normal == text


def test_streaming_mid_reasoning_think_tag_kept_literal(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    stream = [
        (10, "Let's check "),
        (11, "<think>"),
        (12, "<"),
        (DSML_ID, DSML),
        (13, " calls>"),
        (THINK_END_ID, "</think>"),
        (14, "done"),
    ]
    reasoning, normal = _stream_parse(rp, stream)
    assert reasoning == f"Let's check <think>{V41_OPEN}"
    assert normal == "done"
    assert rp.reasoning_tokens == 5


def test_streaming_utf8_replacement_prefix_before_special_think_end(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    stream = [
        (10, "thinking"),
        (11, ""),
        (THINK_END_ID, "\ufffd</think>"),
        (12, "Final answer."),
    ]
    reasoning, normal = _stream_parse(rp, stream)
    assert reasoning == "thinking\ufffd"
    assert normal == "Final answer."
    assert rp.reasoning_tokens == 2


def test_parse_stream_chunk_allows_omitting_token_id(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_token_ids(monkeypatch, {})
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=True, force_reasoning=True)
    r, n = rp.parse_stream_chunk("hello")
    assert r == "hello"
    assert n == ""


def test_detect_and_parse_ignores_non_stream_token_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_token_ids(monkeypatch)
    rp = ReasoningParser(model_type="deepseek-v4", stream_reasoning=False, force_reasoning=True)
    rp.record_non_stream_token("recorded", token_id=10)
    direct = rp.detector.detect_and_parse("other</think>answer")
    assert direct.reasoning_text == "other"
    assert direct.normal_text == "answer"
    reasoning, normal = rp.parse_non_stream("ignored")
    assert reasoning == "recorded"
    assert normal == ""


def test_chat_completions_non_stream_ignores_plain_markers_via_token_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_token_ids(monkeypatch)
    pieces = [
        (10, "quote "),
        (11, "</think>"),
        (12, " and\n"),
        (13, "<"),
        (16, DSML),
        (14, " calls><"),
        (16, DSML),
        (15, ' invoke name="lookup"></'),
        (16, DSML),
        (17, " invoke></"),
        (16, DSML),
        (18, " calls>\n"),
        (THINK_END_ID, "</think>"),
        (19, "Real answer."),
    ]

    async def generate(*args, **kwargs):
        for idx, (tid, text) in enumerate(pieces):
            fin = FinishStatus(FinishStatus.FINISHED_STOP if idx == len(pieces) - 1 else FinishStatus.NO_FINISH)
            yield 0, text, {"id": tid, "prompt_tokens": 5}, fin

    args = StartArgs(reasoning_parser="deepseek-v4", tool_call_parser="deepseekv41")
    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value="prompt"))
    monkeypatch.setattr(build_prompt, "tokenizer_supports_force_thinking", lambda: True)
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager))

    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "explain format"}],
        tools=[Tool.model_validate({"type": "function", "function": {"name": "lookup", "parameters": {}}})],
        tool_choice="auto",
        stream=False,
    )
    resp = asyncio.run(api_openai.chat_completions_impl(req, None))
    choice = resp.choices[0]
    assert (
        choice.message.reasoning
        == f'quote </think> and\n{V41_OPEN}<{DSML} invoke name="lookup"></{DSML} invoke></{DSML} calls>'
    )
    assert choice.message.content == "Real answer."
    assert choice.message.tool_calls is None
    assert choice.finish_reason == "stop"
    assert resp.usage.completion_tokens_details.reasoning_tokens == 12


@pytest.mark.parametrize("stream_mode", [False, True])
def test_chat_completions_implicit_dsml_exit_emits_tool_call_and_reasoning_usage(monkeypatch, stream_mode):
    _patch_token_ids(monkeypatch)
    pieces = [
        (10, "need lookup\n"),
        (1, "<"),
        (DSML_ID, DSML),
        (2, " calls><"),
        (DSML_ID, DSML),
        (3, ' invoke name="lookup"><'),
        (DSML_ID, DSML),
        (4, ' parameter name="city" string="true">Tokyo</'),
        (DSML_ID, DSML),
        (5, " parameter></"),
        (DSML_ID, DSML),
        (6, " invoke></"),
        (DSML_ID, DSML),
        (7, " calls>"),
    ]

    async def generate(*args, **kwargs):
        for idx, (tid, text) in enumerate(pieces):
            fin = FinishStatus(FinishStatus.FINISHED_STOP if idx == len(pieces) - 1 else FinishStatus.NO_FINISH)
            yield 0, text, {"id": tid, "prompt_tokens": 5}, fin

    args = StartArgs(reasoning_parser="deepseek-v4", tool_call_parser="deepseekv41")
    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value="prompt"))
    monkeypatch.setattr(build_prompt, "tokenizer_supports_force_thinking", lambda: True)
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager))

    req = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "weather in Tokyo"}],
        tools=[Tool.model_validate({"type": "function", "function": {"name": "lookup", "parameters": {}}})],
        tool_choice="auto",
        stream=stream_mode,
        stream_options={"include_usage": True} if stream_mode else None,
    )

    async def run():
        resp = await api_openai.chat_completions_impl(req, None)
        if not stream_mode:
            choice = resp.choices[0]
            assert choice.message.reasoning == "need lookup"
            assert choice.message.content == ""
            assert choice.finish_reason == "tool_calls"
            assert len(choice.message.tool_calls) == 1
            assert choice.message.tool_calls[0].function.name == "lookup"
            assert json.loads(choice.message.tool_calls[0].function.arguments) == {"city": "Tokyo"}
            assert resp.usage.completion_tokens_details.reasoning_tokens == 1
            return

        chunks = []
        async for raw in resp.body_iterator:
            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            for line in s.splitlines():
                if line.startswith("data: ") and line[6:] != "[DONE]":
                    chunks.append(json.loads(line[6:]))
        reasoning = "".join((c["choices"][0]["delta"].get("reasoning") or "") for c in chunks if c.get("choices"))
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        tool_calls = [
            tc for c in chunks if c.get("choices") for tc in (c["choices"][0]["delta"].get("tool_calls") or [])
        ]
        assert reasoning == "need lookup"
        assert content == ""
        assert [tc["function"]["name"] for tc in tool_calls if tc["function"].get("name")] == ["lookup"]
        assert json.loads("".join(tc["function"].get("arguments") or "" for tc in tool_calls)) == {"city": "Tokyo"}
        usage = next(c["usage"] for c in chunks if c.get("usage"))
        assert usage["completion_tokens_details"]["reasoning_tokens"] == 1

    asyncio.run(run())
