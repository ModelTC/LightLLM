"""Tests for DeepSeek-V4.1 protocol/thinking/DSML alignment with deepseek-recipe.

Covers:
1. OpenAI Chat Completions emitting both ``reasoning`` and ``reasoning_content`` (streaming & non-streaming).
2. Anthropic Messages filtering ``defer_loading=True``, preserving user-defined ``web_search`` function tools,
   and preserving mid-conversation ``role="system"`` messages.
3. OpenAI Responses preserving mid-conversation ``role="system"``/``"developer"`` messages when
   ``tokenizer.supports_mid_system`` is True.
4. ``build_prompt`` + ``DeepSeekV41Tokenizer`` forwarding ``response_format`` and ``starts_in_tool_calls``
   (non-thinking ``tool_choice="required"``) while preserving checkpoint ``encoding/encoding.py`` custom
   system identity prompts.
5. Token-ID-aware ``</think>`` and ``｜DSML｜`` detection in ``ReasoningParser`` and ``FunctionCallParser``.
"""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightllm.models.deepseek_v41.tokenizer import DeepSeekV41Tokenizer
from lightllm.server import api_anthropic, api_http, api_openai, api_responses, build_prompt
from lightllm.server.api_models import ChatCompletionRequest, Tool
from lightllm.server.core.objs import FinishStatus
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.function_call_parser import FunctionCallParser
from lightllm.server.reasoning_parser import ReasoningParser


def test_token_id_aware_reasoning_and_dsml_parsers(monkeypatch):
    # Distinct special token IDs matching V4.1 vocab: </think>=128822, ｜DSML｜=128825.
    token_map = {"</think>": 128822, "｜DSML｜": 128825}
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda t: token_map.get(t))
    monkeypatch.setattr("lightllm.utils.config_utils.get_token_id", lambda t: token_map.get(t))

    # 1. Plain tokens spelling "</think>" and "<｜DSML｜ calls>" inside reasoning must NOT end reasoning.
    rp = ReasoningParser("deepseek-v4", stream_reasoning=True, force_reasoning=True)
    stream = [
        (10, "Let me quote "),
        (11, "</"),
        (12, "think"),
        (13, ">"),
        (14, " and\n"),
        (15, "<"),
        (16, "｜DSML｜"),  # plain token ID 16 != 128825
        (17, " calls>"),
        (18, " safely.\n"),
        (128822, "</think>"),  # genuine special token ends reasoning
        (19, "Final answer."),
    ]
    reasoning_out, normal_out = "", ""
    for tid, piece in stream:
        rp.update_reasoning_token_count(tid, piece)
        r, n = rp.parse_stream_chunk(piece, token_id=tid)
        reasoning_out += r or ""
        normal_out += n or ""
    fr, fn = rp.flush()
    reasoning_out += fr or ""
    normal_out += fn or ""
    assert reasoning_out == "Let me quote </think> and\n<｜DSML｜ calls> safely."
    assert normal_out == "Final answer."
    assert rp.reasoning_tokens == 9

    # 2. Plain tokens spelling "</｜DSML｜ parameter>" inside a Write tool argument must NOT close the parameter.
    tools = [Tool.model_validate({"type": "function", "function": {"name": "Write", "parameters": {}}})]
    fp = FunctionCallParser(tools, "deepseekv41")
    dsml_stream = [
        (1, "<"),
        (128825, "｜DSML｜"),
        (2, " calls>\n"),
        (3, "<"),
        (128825, "｜DSML｜"),
        (4, ' invoke name="Write">\n'),
        (5, "<"),
        (128825, "｜DSML｜"),
        (6, ' parameter name="content" string="true">'),
        (7, "doc says "),
        (8, "</"),
        (9, "｜DSML｜"),  # plain token ID 9 != 128825 -> stays literal inside JSON string
        (10, " parameter>"),
        (11, " done"),
        (12, "</"),
        (128825, "｜DSML｜"),  # genuine closing tag
        (13, " parameter>\n"),
        (14, "</"),
        (128825, "｜DSML｜"),
        (15, " invoke>\n"),
        (16, "</"),
        (128825, "｜DSML｜"),
        (17, " calls>"),
    ]
    names, args_buf, normal_buf = [], "", ""
    for tid, piece in dsml_stream:
        res = fp.parse_stream_result(piece, token_id=tid)
        normal_buf += res.normal_text
        for c in res.calls:
            if c.name:
                names.append(c.name)
            if c.parameters:
                args_buf += c.parameters
    assert normal_buf == ""
    assert names == ["Write"]
    assert json.loads(args_buf) == {"content": "doc says </｜DSML｜ parameter> done"}


def test_post_think_plain_dsml_prose_does_not_spawn_fake_tool_call(monkeypatch):
    # Regression test: after </think>, "<" must NOT be held back by think_end_token and merged
    # with a following plain-text "｜DSML｜" token, which would lose token_id verification.
    token_map = {"</think>": 128822, "｜DSML｜": 128825}
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda t: token_map.get(t))
    monkeypatch.setattr("lightllm.utils.config_utils.get_token_id", lambda t: token_map.get(t))

    async def generate(*args, **kwargs):
        pieces = [
            (10, "thinking\n"),
            (128822, "</think>"),
            (11, "Example: "),
            (27, "<"),
            (55555, "｜DSML｜"),  # plain token ID != 128825
            (12, " calls><"),
            (55555, "｜DSML｜"),
            (13, ' invoke name="run_cmd"></'),
            (55555, "｜DSML｜"),
            (14, " invoke></"),
            (55555, "｜DSML｜"),
            (15, " calls>"),
        ]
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
        messages=[{"role": "user", "content": "explain dsml"}],
        tools=[Tool.model_validate({"type": "function", "function": {"name": "run_cmd", "parameters": {}}})],
        tool_choice="auto",
        stream=True,
    )

    async def collect():
        resp = await api_openai.chat_completions_impl(req, None)
        out = []
        async for raw in resp.body_iterator:
            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            for line in s.splitlines():
                if line.startswith("data: ") and line[6:] != "[DONE]":
                    out.append(json.loads(line[6:]))
        return out

    chunks = asyncio.run(collect())
    reasoning = "".join((c["choices"][0]["delta"].get("reasoning") or "") for c in chunks if c.get("choices"))
    content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
    tool_calls = [
        tc
        for c in chunks
        if c.get("choices")
        for tc in (c["choices"][0]["delta"].get("tool_calls") or [])
    ]
    finish = next(
        (c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0].get("finish_reason")),
        None,
    )
    assert reasoning == "thinking"
    assert tool_calls == []
    assert finish == "stop"
    assert content == 'Example: <｜DSML｜ calls><｜DSML｜ invoke name="run_cmd"></｜DSML｜ invoke></｜DSML｜ calls>'


def test_chat_completions_emits_both_reasoning_and_reasoning_content(monkeypatch):
    token_map = {"</think>": 128822, "｜DSML｜": 128825}
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda t: token_map.get(t))
    monkeypatch.setattr("lightllm.utils.config_utils.get_token_id", lambda t: token_map.get(t))

    async def generate(*args, **kwargs):
        pieces = [
            (10, "step 1\n"),
            (128822, "</think>"),
            (20, "42"),
        ]
        for idx, (tid, text) in enumerate(pieces):
            fin = FinishStatus(FinishStatus.FINISHED_STOP if idx == len(pieces) - 1 else FinishStatus.NO_FINISH)
            yield 0, text, {"id": tid, "prompt_tokens": 5}, fin

    args = StartArgs(reasoning_parser="deepseek-v4", tool_call_parser="deepseekv41")
    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(api_openai, "build_prompt", AsyncMock(return_value="prompt"))
    monkeypatch.setattr(build_prompt, "tokenizer_supports_force_thinking", lambda: True)
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager))

    # Non-streaming
    req_non_stream = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "answer"}],
        stream=False,
    )
    resp = asyncio.run(api_openai.chat_completions_impl(req_non_stream, None))
    msg = resp.choices[0].message
    assert msg.reasoning == "step 1"
    assert msg.reasoning_content == "step 1"
    assert msg.content == "42"

    # Streaming
    req_stream = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "answer"}],
        stream=True,
    )

    async def collect():
        sresp = await api_openai.chat_completions_impl(req_stream, None)
        out = []
        async for raw in sresp.body_iterator:
            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            for line in s.splitlines():
                if line.startswith("data: ") and line[6:] != "[DONE]":
                    out.append(json.loads(line[6:]))
        return out

    chunks = asyncio.run(collect())
    reasoning = "".join((c["choices"][0]["delta"].get("reasoning") or "") for c in chunks if c.get("choices"))
    reasoning_content = "".join(
        (c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks if c.get("choices")
    )
    content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
    assert reasoning == "step 1"
    assert reasoning_content == "step 1"
    assert content == "42"


def test_required_tool_choice_starts_in_tool_calls_streaming_and_non_stream(monkeypatch):
    token_map = {"</think>": 128822, "｜DSML｜": 128825}
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda t: token_map.get(t))
    monkeypatch.setattr("lightllm.utils.config_utils.get_token_id", lambda t: token_map.get(t))

    async def generate(*args, **kwargs):
        # Model continues directly after prompt suffix "<｜DSML｜ calls>\n".
        pieces = [
            (1, "<"),
            (128825, "｜DSML｜"),
            (2, ' invoke name="lookup">\n'),
            (3, "<"),
            (128825, "｜DSML｜"),
            (4, ' parameter name="q" string="true">hi</'),
            (128825, "｜DSML｜"),
            (5, " parameter>\n</"),
            (128825, "｜DSML｜"),
            (6, " invoke>\n</"),
            (128825, "｜DSML｜"),
            (7, " calls>"),
        ]
        for idx, (tid, text) in enumerate(pieces):
            fin = FinishStatus(FinishStatus.FINISHED_STOP if idx == len(pieces) - 1 else FinishStatus.NO_FINISH)
            yield 0, text, {"id": tid, "prompt_tokens": 5}, fin

    args = StartArgs(reasoning_parser="deepseek-v4", tool_call_parser="deepseekv41")
    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=generate)
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(
        api_openai,
        "build_prompt",
        AsyncMock(return_value="<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n"),
    )
    monkeypatch.setattr(build_prompt, "tokenizer_supports_force_thinking", lambda: True)
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager))

    req_stream = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        tools=[Tool.model_validate({"type": "function", "function": {"name": "lookup", "parameters": {}}})],
        tool_choice="required",
        thinking={"type": "disabled"},
        stream=True,
    )

    async def collect():
        resp = await api_openai.chat_completions_impl(req_stream, None)
        out = []
        async for raw in resp.body_iterator:
            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
            for line in s.splitlines():
                if line.startswith("data: ") and line[6:] != "[DONE]":
                    out.append(json.loads(line[6:]))
        return out

    chunks = asyncio.run(collect())
    names, args_str, finish = [], "", None
    for c in chunks:
        if not c.get("choices"):
            continue
        ch = c["choices"][0]
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
        for tc in ch["delta"].get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name"):
                names.append(fn["name"])
            if fn.get("arguments"):
                args_str += fn["arguments"]
    assert names == ["lookup"]
    assert json.loads(args_str) == {"q": "hi"}
    assert finish == "tool_calls"

    # Non-streaming path
    req_non_stream = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        tools=[Tool.model_validate({"type": "function", "function": {"name": "lookup", "parameters": {}}})],
        tool_choice="required",
        thinking={"type": "disabled"},
        stream=False,
    )
    resp = asyncio.run(api_openai.chat_completions_impl(req_non_stream, None))
    assert resp.choices[0].finish_reason == "tool_calls"
    assert resp.choices[0].message.tool_calls[0].function.name == "lookup"
    assert json.loads(resp.choices[0].message.tool_calls[0].function.arguments) == {"q": "hi"}


def test_anthropic_mid_system_web_search_defer_loading_and_effort():
    chat_dict, _ = api_anthropic._anthropic_to_chat_request(
        {
            "model": "v41",
            "max_tokens": 128,
            "system": "Top system prompt.",
            "output_config": {"effort": "minimal"},
            "tools": [
                {
                    "name": "web_search",
                    "description": "Search the web",
                    "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
                },
                {
                    "name": "DeferredToolPlaceholder",
                    "description": "deferred",
                    "defer_loading": True,
                    "input_schema": {"type": "object", "properties": {}},
                },
                {
                    "name": "read_file",
                    "description": "Read",
                    "input_schema": {"type": "object", "properties": {}},
                },
            ],
            "messages": [
                {"role": "user", "content": "turn 1"},
                {"role": "system", "content": "mid-conversation environment update"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "turn 2"},
            ],
        }
    )
    assert chat_dict["reasoning_effort"] == "minimal"
    tool_names = [t["function"]["name"] for t in chat_dict["tools"]]
    assert tool_names == ["web_search", "read_file"]
    roles = [m["role"] for m in chat_dict["messages"]]
    assert roles == ["system", "user", "system", "assistant", "user"]
    assert chat_dict["messages"][2]["content"] == "mid-conversation environment update"


def test_responses_preserves_mid_system_when_tokenizer_supports_it(monkeypatch):
    fake_tok = SimpleNamespace(supports_mid_system=True)
    monkeypatch.setattr(build_prompt, "tokenizer", fake_tok)
    chat_dict = api_responses._responses_to_chat_request(
        {
            "model": "v41",
            "instructions": "Initial rules.",
            "input": [
                {"role": "user", "content": "hello"},
                {"role": "developer", "content": "Mid-convo update."},
                {"role": "assistant", "content": "ack"},
                {"role": "user", "content": "next"},
            ],
        }
    )
    roles = [m["role"] for m in chat_dict["messages"]]
    assert roles == ["system", "user", "system", "assistant", "user"]
    assert chat_dict["messages"][2]["content"] == "Mid-convo update."


def test_build_prompt_forwards_response_format_and_starts_in_tool_calls_preserving_custom_encoder(tmp_path, monkeypatch):
    encoder = tmp_path / "encoding"
    encoder.mkdir()
    (encoder / "encoding.py").write_text(
        "import json\n"
        "def encode_messages(messages, thinking_mode='thinking', **kwargs):\n"
        "    parts = []\n"
        "    for idx, m in enumerate(messages):\n"
        "        if m['role'] == 'system':\n"
        "            prefix = '<｜System｜>' if idx > 0 else 'CUSTOM_SENSENOVA_IDENTITY\\n'\n"
        "            s = prefix + (m.get('content') or '')\n"
        "            if m.get('response_format'):\n"
        "                s += '\\n## Response Format:\\n' + json.dumps(m['response_format'], sort_keys=True)\n"
        "            parts.append(s)\n"
        "        else:\n"
        "            parts.append(f\"<{m['role']}>{m.get('content', '')}\")\n"
        "    suffix = '<｜Assistant｜><think>' if thinking_mode == 'thinking' else '<｜Assistant｜></think>'\n"
        "    return ''.join(parts) + suffix\n"
    )
    tok = DeepSeekV41Tokenizer(SimpleNamespace(), str(tmp_path), {"model_type": "deepseek_v41", "text_config": {}})
    assert tok.supports_response_format_in_template is True
    assert tok.supports_mid_system is True

    main_tid = threading.get_ident()
    observed_tid = []
    orig_apply = tok.apply_chat_template

    def spy_apply(*a, **kw):
        observed_tid.append(threading.get_ident())
        return orig_apply(*a, **kw)

    monkeypatch.setattr(tok, "apply_chat_template", spy_apply)
    monkeypatch.setattr(build_prompt, "tokenizer", tok)
    monkeypatch.setattr(build_prompt, "tokenizer_supports_force_thinking", lambda: True)
    monkeypatch.setattr(build_prompt, "get_model_type_v1", lambda: "deepseek_v41")
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: StartArgs(reasoning_parser="deepseek-v4"))

    req = ChatCompletionRequest(
        model="v41",
        messages=[
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "weather in Tokyo"},
        ],
        tools=[Tool.model_validate({"type": "function", "function": {"name": "lookup", "parameters": {}}})],
        tool_choice="required",
        response_format={"type": "json_object"},
        thinking={"type": "disabled"},
    )
    prompt = asyncio.run(build_prompt.build_prompt(req, tools=[t.model_dump(exclude_none=True) for t in req.tools]))
    assert "CUSTOM_SENSENOVA_IDENTITY" in prompt
    assert "## Response Format:" in prompt
    assert '{"type": "json_object"}' in prompt
    assert prompt.endswith("<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n")
    assert observed_tid and observed_tid[0] != main_tid
