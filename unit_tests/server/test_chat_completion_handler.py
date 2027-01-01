import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.responses import JSONResponse

from lightllm.server import api_http
from lightllm.server.api_models import ChatCompletionRequest, Tool
from lightllm.server.chat_completion_handler import (
    ChatCompletionExecutionContext,
    ChatCompletionStreamPipeline,
    ChatStreamEvent,
    ChoiceFinishedEvent,
    ContentDeltaEvent,
    OpenAISseSink,
    ReasoningDeltaEvent,
    ReasoningStreamStage,
    RoleOpenedEvent,
    ToolCallDeltaEvent,
    ToolCallStreamStage,
    UsageEvent,
    collect_chat_completion_response,
)
from lightllm.server.core.objs import FinishStatus
from lightllm.server.function_call_parser import FunctionCallParser, ToolCallItem
from lightllm.utils.error_utils import GenerationError

DSML = "｜DSML｜ "
TOOLS = [
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    )
]


async def _yield_items(items: list[tuple[int, str, dict[str, Any], int]]):
    for sub_req_id, text, metadata, status in items:
        yield sub_req_id, text, metadata, FinishStatus(status)


async def _collect_sse_frames(pipeline: ChatCompletionStreamPipeline) -> list[str | bytes]:
    frames: list[str | bytes] = []
    async for frame in pipeline.stream_sse():
        frames.append(frame)
    return frames


async def _collect_events(pipeline: ChatCompletionStreamPipeline) -> list[ChatStreamEvent]:
    events: list[ChatStreamEvent] = []
    async for event in pipeline.stream_events():
        events.append(event)
    return events


def _parse_sse_payloads(frames: list[str | bytes]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for frame in frames:
        text = frame.decode("utf-8") if isinstance(frame, bytes) else frame
        for line in text.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                payloads.append(json.loads(line[6:]))
    return payloads


def test_stream_pipeline_null_fields_and_plain_content_final_merge() -> None:
    request = ChatCompletionRequest(model="demo", messages=[{"role": "user", "content": "hi"}], stream=True)
    items = [
        (0, "Hello", {"prompt_tokens": 5, "prompt_cache_len": 2}, FinishStatus.NO_FINISH),
        (0, " world", {"prompt_tokens": 5, "prompt_cache_len": 2}, FinishStatus.FINISHED_STOP),
    ]
    ctx = ChatCompletionExecutionContext(
        request=request,
        created_time=123456,
        reasoning_parser_name=None,
        force_thinking=False,
        tool_call_parser="llama3",
        logprob_buffer_factory=None,
        results_generator=_yield_items(items),
    )

    frames = asyncio.run(_collect_sse_frames(ChatCompletionStreamPipeline(ctx=ctx)))
    assert frames[-1] == b"data: [DONE]\n\n"

    payloads = _parse_sse_payloads(frames)
    # 1) role-only 首包  2) 中间 content  3) 合并终态 content  4) usage
    assert len(payloads) == 4

    first = payloads[0]
    assert first["prompt_token_ids"] is None
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert first["choices"][0]["logprobs"] is None
    assert first["choices"][0]["finish_reason"] is None
    assert "token_ids" not in first["choices"][0]

    middle = payloads[1]
    assert middle["choices"][0]["delta"] == {"content": "Hello"}
    assert middle["choices"][0]["token_ids"] is None
    assert middle["choices"][0]["finish_reason"] is None

    final_choice = payloads[2]["choices"][0]
    assert final_choice["delta"] == {"content": " world"}
    assert final_choice["finish_reason"] == "stop"
    assert final_choice["stop_reason"] is None
    assert final_choice["token_ids"] is None

    usage_payload = payloads[3]
    assert usage_payload["choices"] == []
    assert usage_payload["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 2, "audio_tokens": 0},
    }


def test_stream_events_and_stream_sse_are_byte_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda token: 128822)
    request = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        stream_reasoning=True,
        separate_reasoning=True,
        tools=TOOLS,
        tool_choice="auto",
    )
    items = [
        (0, "plan", {"id": 10, "prompt_tokens": 8, "prompt_cache_len": 3}, FinishStatus.NO_FINISH),
        (0, "</think>", {"id": 128822, "prompt_tokens": 8, "prompt_cache_len": 3}, FinishStatus.NO_FINISH),
        (
            0,
            f'pre <{DSML}calls><{DSML}invoke name="lookup">'
            f'<{DSML}parameter name="city" string="true">杭州</{DSML}parameter>'
            f"</{DSML}invoke></{DSML}calls>post <",
            {"id": 11, "prompt_tokens": 8, "prompt_cache_len": 3},
            FinishStatus.FINISHED_STOP,
        ),
    ]

    ctx_events = ChatCompletionExecutionContext(
        request=request,
        created_time=999,
        reasoning_parser_name="deepseek-r1",
        force_thinking=True,
        tool_call_parser="deepseekv41",
        logprob_buffer_factory=None,
        results_generator=_yield_items(items),
    )
    events = asyncio.run(_collect_events(ChatCompletionStreamPipeline(ctx=ctx_events)))
    assert isinstance(events[0], RoleOpenedEvent)
    assert any(isinstance(e, ReasoningDeltaEvent) and e.text == "plan" for e in events)
    content_texts = [e.text for e in events if isinstance(e, ContentDeltaEvent)]
    assert content_texts == ["pre post ", "<"]
    tool_events = [e for e in events if isinstance(e, ToolCallDeltaEvent)]
    assert tool_events[0].is_head is True
    assert tool_events[0].name == "lookup"
    assert tool_events[0].arguments == ""
    assert "".join(e.arguments or "" for e in tool_events[1:]) == '{"city": "杭州"}'
    assert isinstance(events[-2], ChoiceFinishedEvent)
    assert events[-2].finish_reason == "tool_calls"
    assert isinstance(events[-1], UsageEvent)

    # 验证 stream_events + OpenAISseSink.encode 与 stream_sse 完全逐帧一致（忽略随机 id）
    fixed_sink_1 = OpenAISseSink(created_time=999, model="v41")
    encoded_from_events: list[str | bytes] = [fixed_sink_1.encode(event=e) for e in events]
    encoded_from_events.append(fixed_sink_1.done_frame())

    ctx_sse = ChatCompletionExecutionContext(
        request=request,
        created_time=999,
        reasoning_parser_name="deepseek-r1",
        force_thinking=True,
        tool_call_parser="deepseekv41",
        logprob_buffer_factory=None,
        results_generator=_yield_items(items),
    )
    frames_from_sse = asyncio.run(_collect_sse_frames(ChatCompletionStreamPipeline(ctx=ctx_sse)))

    # 统一随机 chatcmpl/tool_call_id 后断言逐帧完全一致
    assert len(encoded_from_events) == len(frames_from_sse)
    assert encoded_from_events[-1] == frames_from_sse[-1] == b"data: [DONE]\n\n"
    for f1, f2 in zip(encoded_from_events[:-1], frames_from_sse[:-1]):
        p1 = json.loads(f1[6:])
        p2 = json.loads(f2[6:])
        assert p1["id"].startswith("chatcmpl-") and p2["id"].startswith("chatcmpl-")
        p1["id"] = p2["id"] = "chatcmpl-norm"
        for p in (p1, p2):
            for c in p.get("choices", []):
                for tc in c.get("delta", {}).get("tool_calls") or []:
                    if "id" in tc:
                        tc["id"] = "call_norm"
        assert p1 == p2


def test_stages_and_sink_work_synchronously_in_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "lightllm.server.reasoning_parser.get_token_id",
        lambda token: {"</think>": 128822, "｜DSML｜": 128825}.get(token),
    )
    reasoning_stage = ReasoningStreamStage(
        choice_index=0,
        parser_name="deepseek-v4",
        stream_reasoning=True,
        force_thinking=True,
        separate_reasoning=True,
    )
    r_events, delta = reasoning_stage.process(
        text="thought</th",
        metadata={"id": 10},
        logprob_buffer=None,
    )
    assert r_events == [ReasoningDeltaEvent(choice_index=0, text="thought", logprobs=None)]
    assert delta == ""
    flushed = reasoning_stage.flush(logprob_buffer=None)
    assert flushed == [ReasoningDeltaEvent(choice_index=0, text="</th", logprobs=None)]
    assert reasoning_stage.reasoning_tokens == 1

    tool_stage = ToolCallStreamStage(choice_index=0, tools=TOOLS, tool_call_parser="deepseekv41")
    t_events = tool_stage.process(
        text="answer <",
        finish_reason="stop",
        aborted=False,
        logprob_buffer=None,
    )
    assert t_events == [
        ContentDeltaEvent(choice_index=0, text="answer ", logprobs=None),
        ContentDeltaEvent(choice_index=0, text="<", logprobs=None),
    ]
    assert tool_stage.has_emitted_tool_calls is False

    sink = OpenAISseSink(created_time=1, model="demo")
    with pytest.raises(TypeError, match="Unsupported chat stream event"):
        sink.encode(event="bad_event")  # type: ignore[arg-type]


def test_stream_pipeline_first_token_error_raises_before_first_chunk() -> None:
    request = ChatCompletionRequest(model="demo", messages=[{"role": "user", "content": "hi"}], stream=True)
    items = [(0, "", {"prompt_tokens": 3}, FinishStatus.FINISHED_ERROR)]
    ctx = ChatCompletionExecutionContext(
        request=request,
        created_time=100,
        reasoning_parser_name=None,
        force_thinking=False,
        tool_call_parser="llama3",
        logprob_buffer_factory=None,
        results_generator=_yield_items(items),
    )

    emitted: list[str | bytes] = []

    async def _run() -> None:
        async for frame in ChatCompletionStreamPipeline(ctx=ctx).stream_sse():
            emitted.append(frame)

    with pytest.raises(GenerationError, match="Generation failed before producing output"):
        asyncio.run(_run())
    assert emitted == []


def test_multi_choice_non_stream_and_stream_accumulation() -> None:
    items = [
        (0, "A1", {"prompt_tokens": 4, "prompt_cache_len": 1}, FinishStatus.NO_FINISH),
        (1, "B1", {"prompt_tokens": 4, "prompt_cache_len": 1}, FinishStatus.NO_FINISH),
        (0, "A2", {"prompt_tokens": 4, "prompt_cache_len": 1}, FinishStatus.FINISHED_STOP),
        (1, "B2", {"prompt_tokens": 4, "prompt_cache_len": 1}, FinishStatus.FINISHED_LENGTH),
    ]

    req_ns = ChatCompletionRequest(model="demo", messages=[{"role": "user", "content": "hi"}], n=2, stream=False)
    ctx_ns = ChatCompletionExecutionContext(
        request=req_ns,
        created_time=200,
        reasoning_parser_name=None,
        force_thinking=False,
        tool_call_parser="llama3",
        logprob_buffer_factory=None,
        results_generator=_yield_items(items),
    )
    resp_ns = asyncio.run(collect_chat_completion_response(ctx=ctx_ns))
    assert len(resp_ns.choices) == 2
    assert resp_ns.choices[0].index == 0
    assert resp_ns.choices[0].message.content == "A1A2"
    assert resp_ns.choices[0].finish_reason == "stop"
    assert resp_ns.choices[1].index == 1
    assert resp_ns.choices[1].message.content == "B1B2"
    assert resp_ns.choices[1].finish_reason == "length"
    assert resp_ns.usage.completion_tokens == 4
    assert resp_ns.usage.prompt_tokens_details.cached_tokens == 1

    req_s = ChatCompletionRequest(model="demo", messages=[{"role": "user", "content": "hi"}], n=2, stream=True)
    ctx_s = ChatCompletionExecutionContext(
        request=req_s,
        created_time=200,
        reasoning_parser_name=None,
        force_thinking=False,
        tool_call_parser="llama3",
        logprob_buffer_factory=None,
        results_generator=_yield_items(items),
    )
    payloads = _parse_sse_payloads(asyncio.run(_collect_sse_frames(ChatCompletionStreamPipeline(ctx=ctx_s))))
    by_choice: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for payload in payloads:
        for choice in payload["choices"]:
            by_choice[choice["index"]].append(choice)

    assert by_choice[0][0]["delta"] == {"role": "assistant", "content": ""}
    assert "".join(c["delta"].get("content", "") for c in by_choice[0]) == "A1A2"
    assert by_choice[0][-1]["finish_reason"] == "stop"

    assert by_choice[1][0]["delta"] == {"role": "assistant", "content": ""}
    assert "".join(c["delta"].get("content", "") for c in by_choice[1]) == "B1B2"
    assert by_choice[1][-1]["finish_reason"] == "length"


def test_stream_pipeline_tool_head_split_and_kimi_k2_id() -> None:
    request = ChatCompletionRequest(
        model="kimi",
        messages=[
            {"role": "user", "content": "prev"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "functions.lookup:0",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
        ],
        stream=True,
        tools=TOOLS,
        tool_choice="auto",
    )
    single_call = (
        f'<{DSML}calls><{DSML}invoke name="lookup">'
        f'<{DSML}parameter name="city" string="true">上海</{DSML}parameter>'
        f"</{DSML}invoke></{DSML}calls>"
    )
    items = [(0, single_call, {"prompt_tokens": 6}, FinishStatus.FINISHED_STOP)]
    ctx = ChatCompletionExecutionContext(
        request=request,
        created_time=300,
        reasoning_parser_name=None,
        force_thinking=False,
        tool_call_parser="deepseekv41",
        logprob_buffer_factory=None,
        results_generator=_yield_items(items),
    )

    payloads = _parse_sse_payloads(asyncio.run(_collect_sse_frames(ChatCompletionStreamPipeline(ctx=ctx))))
    tool_deltas = [tc for p in payloads for c in p["choices"] for tc in (c["delta"].get("tool_calls") or [])]
    assert len(tool_deltas) == 4
    assert tool_deltas[0]["function"] == {"name": "lookup", "arguments": ""}
    assert tool_deltas[0]["type"] == "function"
    assert "".join(tc["function"]["arguments"] for tc in tool_deltas[1:]) == '{"city": "上海"}'
    assert payloads[-2]["choices"][0]["finish_reason"] == "tool_calls"

    for parser_name in FunctionCallParser.ToolCallParserEnum:
        parser = FunctionCallParser(tools=TOOLS, tool_call_parser=parser_name, messages=request.messages)
        call_id = parser.generate_tool_call_id(call_item=ToolCallItem(tool_index=0, name="lookup", parameters="{}"))
        if parser_name == "kimi_k2":
            assert call_id == "functions.lookup:1"
        else:
            assert call_id.startswith("call_")
            assert len(call_id) == len("call_") + 24


@pytest.mark.parametrize("separate_reasoning", [True, False])
def test_stream_pipeline_reasoning_flush_on_length_truncation(
    monkeypatch: pytest.MonkeyPatch, separate_reasoning: bool
) -> None:
    monkeypatch.setattr("lightllm.server.reasoning_parser.get_token_id", lambda token: 128822)
    request = ChatCompletionRequest(
        model="r1",
        messages=[{"role": "user", "content": "think"}],
        stream=True,
        stream_reasoning=False,
        separate_reasoning=separate_reasoning,
    )
    items = [
        (0, "step 1", {"id": 10, "prompt_tokens": 5}, FinishStatus.NO_FINISH),
        (0, " step 2", {"id": 11, "prompt_tokens": 5}, FinishStatus.FINISHED_LENGTH),
    ]
    ctx = ChatCompletionExecutionContext(
        request=request,
        created_time=400,
        reasoning_parser_name="deepseek-r1",
        force_thinking=True,
        tool_call_parser="llama3",
        logprob_buffer_factory=None,
        results_generator=_yield_items(items),
    )

    payloads = _parse_sse_payloads(asyncio.run(_collect_sse_frames(ChatCompletionStreamPipeline(ctx=ctx))))
    choices = [c for p in payloads for c in p["choices"]]
    reasoning_text = "".join(c["delta"].get("reasoning") or "" for c in choices)
    content_text = "".join(c["delta"].get("content") or "" for c in choices)

    if separate_reasoning:
        assert reasoning_text == "step 1 step 2"
        assert content_text == ""
    else:
        assert reasoning_text == ""
        assert content_text == "step 1 step 2"

    assert choices[-1]["finish_reason"] == "length"
    assert payloads[-1]["usage"]["completion_tokens_details"] == {"reasoning_tokens": 2}


def test_non_stream_reasoning_tool_calls_and_parse_error_400(monkeypatch: pytest.MonkeyPatch) -> None:
    text = (
        f'<{DSML}calls><{DSML}invoke name="lookup">'
        f'<{DSML}parameter name="city" string="true">北京</{DSML}parameter>'
        f"</{DSML}invoke></{DSML}calls>"
    )
    request = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        tools=TOOLS,
        tool_choice="auto",
    )
    ctx_ok = ChatCompletionExecutionContext(
        request=request,
        created_time=500,
        reasoning_parser_name=None,
        force_thinking=False,
        tool_call_parser="deepseekv41",
        logprob_buffer_factory=None,
        results_generator=_yield_items([(0, text, {"prompt_tokens": 7}, FinishStatus.FINISHED_STOP)]),
    )
    resp_ok = asyncio.run(collect_chat_completion_response(ctx=ctx_ok))
    assert resp_ok.choices[0].finish_reason == "tool_calls"
    assert len(resp_ok.choices[0].message.tool_calls) == 1
    assert resp_ok.choices[0].message.tool_calls[0].function.name == "lookup"
    assert json.loads(resp_ok.choices[0].message.tool_calls[0].function.arguments) == {"city": "北京"}

    def _boom(self, full_text: str):
        raise RuntimeError("broken parser")

    monkeypatch.setattr("lightllm.server.chat_completion_handler.FunctionCallParser.parse_non_stream", _boom)
    monkeypatch.setattr(api_http.g_objs, "metric_client", SimpleNamespace(counter_inc=lambda *_: None))
    ctx_err = ChatCompletionExecutionContext(
        request=request,
        created_time=500,
        reasoning_parser_name=None,
        force_thinking=False,
        tool_call_parser="deepseekv41",
        logprob_buffer_factory=None,
        results_generator=_yield_items([(0, text, {"prompt_tokens": 7}, FinishStatus.FINISHED_STOP)]),
    )
    resp_err = asyncio.run(collect_chat_completion_response(ctx=ctx_err))
    assert isinstance(resp_err, JSONResponse)
    assert resp_err.status_code == 400


def test_tool_call_stream_stage_throttled_keepalive_and_safety_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr("lightllm.server.chat_completion_handler.time.monotonic", lambda: now[0])

    with pytest.raises(AssertionError):
        ToolCallStreamStage(choice_index=0, tools=TOOLS, tool_call_parser="deepseekv41", keepalive_interval_seconds=0.0)

    stage = ToolCallStreamStage(
        choice_index=0,
        tools=TOOLS,
        tool_call_parser="deepseekv41",
    )
    sink = OpenAISseSink(created_time=600, model="v41")

    # 1. 工具名尚未解析完成前，即使超过保活间隔也绝不发无头空包
    now[0] = 10.0
    assert (
        stage.process(
            text=f'<{DSML}calls><{DSML}invoke name="loo', finish_reason=None, aborted=False, logprob_buffer=None
        )
        == []
    )

    # 2. 工具头发出后刷新基准时间
    now[0] = 10.0
    head_events = stage.process(text='kup">', finish_reason=None, aborted=False, logprob_buffer=None)
    assert len(head_events) == 1
    assert isinstance(head_events[0], ToolCallDeltaEvent)
    assert head_events[0].is_head is True
    assert head_events[0].tool_index == 0
    assert head_events[0].name == "lookup"

    # 3. 默认 2.0s 间隔内（1.9s）保持静默，不发多余空包
    now[0] = 11.9
    assert (
        stage.process(
            text=f'<{DSML}parameter name="city" string="true">上',
            finish_reason=None,
            aborted=False,
            logprob_buffer=None,
        )
        == []
    )

    # 4. 达到 2.0s 触发一次 arguments="" 保活包，且 SSE 序列化保留空串 arguments
    now[0] = 12.0
    ka1 = stage.process(text="海", finish_reason=None, aborted=False, logprob_buffer=None)
    assert len(ka1) == 1
    assert isinstance(ka1[0], ToolCallDeltaEvent)
    assert ka1[0].is_head is False
    assert ka1[0].tool_index == 0
    assert ka1[0].tool_call_id is None
    assert ka1[0].name is None
    assert ka1[0].arguments == ""
    ka_payload = json.loads(sink.encode(event=ka1[0]).removeprefix("data: ").strip())
    assert ka_payload["choices"][0]["delta"]["tool_calls"] == [{"index": 0, "function": {"arguments": ""}}]

    # 5. 13.9s（距上次保活 1.9s）不重复发；14.0s 触发第二次保活
    now[0] = 13.9
    assert stage.process(text="", finish_reason=None, aborted=False, logprob_buffer=None) == []
    now[0] = 14.0
    ka2 = stage.process(text="", finish_reason=None, aborted=False, logprob_buffer=None)
    assert len(ka2) == 1 and isinstance(ka2[0], ToolCallDeltaEvent) and ka2[0].arguments == ""

    # 6. 调用闭合吐出完整参数；闭合后即使超过 2s 也不再对已闭合 tool_index=0 发保活
    now[0] = 15.0
    done0 = stage.process(
        text=f"</{DSML}parameter></{DSML}invoke>",
        finish_reason=None,
        aborted=False,
        logprob_buffer=None,
    )
    assert len(done0) == 1 and isinstance(done0[0], ToolCallDeltaEvent)
    assert json.loads(done0[0].arguments) == {"city": "上海"}

    now[0] = 20.0
    assert stage.process(text=" ", finish_reason=None, aborted=False, logprob_buffer=None) == []

    # 7. 第二个工具调用开启后，保活包准确携带 tool_index=1
    now[0] = 21.0
    head1 = stage.process(text=f'<{DSML}invoke name="lookup">', finish_reason=None, aborted=False, logprob_buffer=None)
    assert len(head1) == 1 and isinstance(head1[0], ToolCallDeltaEvent) and head1[0].tool_index == 1
    now[0] = 23.0
    ka_tool1 = stage.process(text="", finish_reason=None, aborted=False, logprob_buffer=None)
    assert len(ka_tool1) == 1 and isinstance(ka_tool1[0], ToolCallDeltaEvent)
    assert ka_tool1[0].tool_index == 1 and ka_tool1[0].arguments == ""

    # 8. 流结束步（finish_reason="stop"）不额外注入保活包，正常走 flush 补齐 "{}"
    now[0] = 30.0
    end_events = stage.process(text="", finish_reason="stop", aborted=False, logprob_buffer=None)
    assert len(end_events) == 1 and isinstance(end_events[0], ToolCallDeltaEvent)
    assert end_events[0].tool_index == 1 and end_events[0].arguments == "{}"


@pytest.mark.parametrize(
    "parser_name,head_chunk,stall_chunk",
    [
        (
            "deepseekv4",
            '<｜DSML｜tool_calls><｜DSML｜invoke name="lookup">',
            '<｜DSML｜parameter name="city" string="true">long',
        ),
        ("qwen25", '<tool_call>\n{"name": "lookup", "arguments": {', '"city": "'),
        ("llama3", '<|python_tag|>{"name": "lookup", "parameters": {', '"city": "'),
        (
            "kimi_k2",
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:0<|tool_call_argument_begin|>{",
            "",
        ),
    ],
)
def test_tool_call_stream_stage_keepalive_works_across_parsers(
    monkeypatch: pytest.MonkeyPatch,
    parser_name: str,
    head_chunk: str,
    stall_chunk: str,
) -> None:
    now = [0.0]
    monkeypatch.setattr("lightllm.server.chat_completion_handler.time.monotonic", lambda: now[0])
    stage = ToolCallStreamStage(
        choice_index=0,
        tools=TOOLS,
        tool_call_parser=parser_name,
    )
    head_events = stage.process(text=head_chunk, finish_reason=None, aborted=False, logprob_buffer=None)
    assert any(isinstance(e, ToolCallDeltaEvent) and e.is_head for e in head_events)
    if parser_name == "kimi_k2":
        # kimi_k2 在发出工具头后下一次迭代会吐出已缓冲的 "{"，先消费掉再模拟静默保活
        brace_events = stage.process(text="", finish_reason=None, aborted=False, logprob_buffer=None)
        assert len(brace_events) == 1 and isinstance(brace_events[0], ToolCallDeltaEvent)
        assert brace_events[0].arguments == "{"

    now[0] = 2.0
    ka_events = stage.process(text=stall_chunk, finish_reason=None, aborted=False, logprob_buffer=None)
    assert len(ka_events) == 1
    assert isinstance(ka_events[0], ToolCallDeltaEvent)
    assert ka_events[0].is_head is False
    assert ka_events[0].tool_index == 0
    assert ka_events[0].arguments == ""


def test_tool_call_stream_stage_does_not_double_emit_for_qwen3_and_glm47(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr("lightllm.server.chat_completion_handler.time.monotonic", lambda: now[0])
    for parser_name, head_chunk, body_chunk in [
        ("qwen3_coder", "<tool_call>\n<function=lookup>\n<parameter=city>\n", "abc"),
        ("glm47", "<tool_call>lookup<arg_key>city</arg_key><arg_value>", "abc"),
    ]:
        stage = ToolCallStreamStage(
            choice_index=0,
            tools=TOOLS,
            tool_call_parser=parser_name,
        )
        head_events = stage.process(text=head_chunk, finish_reason=None, aborted=False, logprob_buffer=None)
        assert len(head_events) == 1 and isinstance(head_events[0], ToolCallDeltaEvent) and head_events[0].is_head
        now[0] = 10.0
        body_events = stage.process(text=body_chunk, finish_reason=None, aborted=False, logprob_buffer=None)
        assert (
            len(body_events) == 1 and isinstance(body_events[0], ToolCallDeltaEvent) and body_events[0].arguments == ""
        )


@pytest.mark.parametrize("enable_check", [False, True])
@pytest.mark.parametrize(
    "parser_name,unknown_chunks",
    [
        ("qwen25", ['<tool_call>\n{"name": "unknown_tool", ', '"arguments": {"city": "上海"}}\n</tool_call>']),
        ("mistral", ['[TOOL_CALLS] [{"name": "unknown_tool", ', '"arguments": {"city": "上海"}}]']),
        ("llama3", ['<|python_tag|>{"name": "unknown_tool", ', '"parameters": {"city": "上海"}}']),
        (
            "kimi_k2",
            [
                "<|tool_calls_section_begin|>",
                "<|tool_call_begin|>",
                "functions.unknown_tool:0",
                "<|tool_call_argument_begin|>",
                '{"city": "上海"}',
                "<|tool_call_end|>",
                "<|tool_calls_section_end|>",
            ],
        ),
        (
            "deepseekv3",
            [
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>unknown_tool\n",
                '```json\n{"city": "上海"}\n```<｜tool▁call▁end｜>',
                "<｜tool▁calls▁end｜>",
            ],
        ),
        (
            "deepseekv31",
            [
                '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>unknown_tool<｜tool▁sep｜>{"city": "上海"}',
                "<｜tool▁call▁end｜>",
                "<｜tool▁calls▁end｜>",
            ],
        ),
        (
            "deepseekv32",
            [
                '<｜DSML｜function_calls><｜DSML｜invoke name="unknown_tool">',
                '<｜DSML｜parameter name="city" string="true">上海</｜DSML｜parameter>',
                "</｜DSML｜invoke></｜DSML｜function_calls>",
            ],
        ),
        (
            "deepseekv4",
            [
                '<｜DSML｜tool_calls><｜DSML｜invoke name="unknown_tool">',
                '<｜DSML｜parameter name="city" string="true">上海</｜DSML｜parameter>',
                "</｜DSML｜invoke></｜DSML｜tool_calls>",
            ],
        ),
        (
            "deepseekv41",
            [
                f'<{DSML}calls><{DSML}invoke name="unknown_tool">',
                f'<{DSML}parameter name="city" string="true">上海</{DSML}parameter>',
                f"</{DSML}invoke></{DSML}calls>",
            ],
        ),
        (
            "qwen3_coder",
            [
                "<tool_call>\n<function=unknown_tool>\n",
                "<parameter=city>\n上海\n</parameter>\n</function>\n</tool_call>",
            ],
        ),
        (
            "glm47",
            [
                "<tool_call>unknown_tool\n<arg_key>city</arg_key>",
                "<arg_value>上海</arg_value></tool_call>",
            ],
        ),
    ],
)
def test_enable_tool_name_check_applies_uniformly_to_all_parsers(
    monkeypatch: pytest.MonkeyPatch,
    enable_check: bool,
    parser_name: str,
    unknown_chunks: list[str],
) -> None:
    import lightllm.server.function_call_parser as parser_module

    monkeypatch.setattr(parser_module, "ENABLE_TOOL_NAME_CHECK", enable_check)
    full_text = "".join(unknown_chunks)

    # 1. 非流式路径
    _, non_stream_calls = FunctionCallParser(tools=TOOLS, tool_call_parser=parser_name).parse_non_stream(full_text)
    if enable_check:
        assert non_stream_calls == []
    else:
        assert len(non_stream_calls) == 1
        assert non_stream_calls[0].tool_index == 0
        assert non_stream_calls[0].name == "unknown_tool"
        assert json.loads(non_stream_calls[0].parameters) == {"city": "上海"}

    # 2. 流式路径
    stream_parser = FunctionCallParser(tools=TOOLS, tool_call_parser=parser_name)
    emitted_names: list[str] = []
    emitted_args: list[str] = []
    for chunk in unknown_chunks:
        _, calls = stream_parser.parse_stream_chunk(chunk)
        for item in calls:
            if item.name:
                emitted_names.append(item.name)
            if item.parameters:
                emitted_args.append(item.parameters)
    _, flush_calls = stream_parser.flush(allow_unclosed=True)
    for item in flush_calls:
        if item.name:
            emitted_names.append(item.name)
        if item.parameters:
            emitted_args.append(item.parameters)

    if enable_check:
        assert emitted_names == []
        assert emitted_args == []
    else:
        assert emitted_names == ["unknown_tool"]
        assert json.loads("".join(emitted_args)) == {"city": "上海"}


@pytest.mark.parametrize(
    "parser_name, full_text",
    [
        (
            "qwen25",
            '<tool_call>\n{"name": "lookup", "arguments": {"city": "北京"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "unknown_tool", "arguments": {"city": "上海"}}\n</tool_call>',
        ),
        (
            "mistral",
            '[TOOL_CALLS] [{"name": "lookup", "arguments": {"city": "北京"}}, '
            '{"name": "unknown_tool", "arguments": {"city": "上海"}}]',
        ),
        (
            "llama3",
            '<|python_tag|>{"name": "lookup", "parameters": {"city": "北京"}}; '
            '{"name": "unknown_tool", "parameters": {"city": "上海"}}',
        ),
        (
            "kimi_k2",
            "<|tool_calls_section_begin|>"
            '<|tool_call_begin|>functions.lookup:0<|tool_call_argument_begin|>{"city": "北京"}<|tool_call_end|>'
            '<|tool_call_begin|>functions.unknown_tool:1<|tool_call_argument_begin|>{"city": "上海"}<|tool_call_end|>'
            "<|tool_calls_section_end|>",
        ),
        (
            "deepseekv3",
            "<｜tool▁calls▁begin｜>"
            '<｜tool▁call▁begin｜>function<｜tool▁sep｜>lookup\n```json\n{"city": "北京"}\n```<｜tool▁call▁end｜>\n'
            '<｜tool▁call▁begin｜>function<｜tool▁sep｜>unknown_tool\n```json\n{"city": "上海"}\n```<｜tool▁call▁end｜>'
            "<｜tool▁calls▁end｜>",
        ),
        (
            "deepseekv31",
            "<｜tool▁calls▁begin｜>"
            '<｜tool▁call▁begin｜>lookup<｜tool▁sep｜>{"city": "北京"}<｜tool▁call▁end｜>\n'
            '<｜tool▁call▁begin｜>unknown_tool<｜tool▁sep｜>{"city": "上海"}<｜tool▁call▁end｜>'
            "<｜tool▁calls▁end｜>",
        ),
        (
            "deepseekv32",
            "<｜DSML｜function_calls>"
            '<｜DSML｜invoke name="lookup">'
            '<｜DSML｜parameter name="city" string="true">北京</｜DSML｜parameter></｜DSML｜invoke>'
            '<｜DSML｜invoke name="unknown_tool">'
            '<｜DSML｜parameter name="city" string="true">上海</｜DSML｜parameter></｜DSML｜invoke>'
            "</｜DSML｜function_calls>",
        ),
        (
            "deepseekv4",
            "<｜DSML｜tool_calls>"
            '<｜DSML｜invoke name="lookup">'
            '<｜DSML｜parameter name="city" string="true">北京</｜DSML｜parameter></｜DSML｜invoke>'
            '<｜DSML｜invoke name="unknown_tool">'
            '<｜DSML｜parameter name="city" string="true">上海</｜DSML｜parameter></｜DSML｜invoke>'
            "</｜DSML｜tool_calls>",
        ),
        (
            "deepseekv41",
            f"<{DSML}calls>"
            f'<{DSML}invoke name="lookup">'
            f'<{DSML}parameter name="city" string="true">北京</{DSML}parameter></{DSML}invoke>'
            f'<{DSML}invoke name="unknown_tool">'
            f'<{DSML}parameter name="city" string="true">上海</{DSML}parameter></{DSML}invoke>'
            f"</{DSML}calls>",
        ),
        (
            "qwen3_coder",
            "<tool_call>\n<function=lookup>\n<parameter=city>\n北京\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=unknown_tool>\n<parameter=city>\n上海\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "glm47",
            "<tool_call>lookup\n<arg_key>city</arg_key><arg_value>北京</arg_value></tool_call>\n"
            "<tool_call>unknown_tool\n<arg_key>city</arg_key><arg_value>上海</arg_value></tool_call>",
        ),
    ],
)
def test_non_stream_tool_index_is_sequential_across_all_parsers(
    monkeypatch: pytest.MonkeyPatch,
    parser_name: str,
    full_text: str,
) -> None:
    import lightllm.server.function_call_parser as parser_module

    monkeypatch.setattr(parser_module, "ENABLE_TOOL_NAME_CHECK", False)
    _, calls = FunctionCallParser(tools=TOOLS, tool_call_parser=parser_name).parse_non_stream(full_text)
    assert [(call.tool_index, call.name) for call in calls] == [(0, "lookup"), (1, "unknown_tool")]


@pytest.mark.parametrize(
    "parser_name, blank_chunks",
    [
        (
            "deepseekv41",
            [f'<{DSML}calls><{DSML}invoke name="   ">', f"</{DSML}invoke></{DSML}calls>"],
        ),
        (
            "deepseekv32",
            ['<｜DSML｜function_calls><｜DSML｜invoke name=" \t ">', "</｜DSML｜invoke></｜DSML｜function_calls>"],
        ),
        (
            "qwen25",
            ['<tool_call>\n{"name": "   ", "arguments": {}}\n</tool_call>'],
        ),
        (
            "qwen25",
            ['<tool_call>\n{"name": ["bad"], "arguments": {}}\n</tool_call>'],
        ),
        (
            "mistral",
            ['[TOOL_CALLS] [{"name": "   ", "arguments": {}}]'],
        ),
        (
            "llama3",
            ['<|python_tag|>{"name": 123, "parameters": {}}'],
        ),
        (
            "qwen3_coder",
            ["<tool_call>\n<function=   >\n</function>\n</tool_call>"],
        ),
        (
            "glm47",
            ["<tool_call>   \n<arg_key>city</arg_key><arg_value>上海</arg_value></tool_call>"],
        ),
    ],
)
def test_blank_and_non_string_tool_names_rejected_even_when_check_disabled(
    monkeypatch: pytest.MonkeyPatch,
    parser_name: str,
    blank_chunks: list[str],
) -> None:
    import lightllm.server.function_call_parser as parser_module

    monkeypatch.setattr(parser_module, "ENABLE_TOOL_NAME_CHECK", False)
    full_text = "".join(blank_chunks)

    _, non_stream_calls = FunctionCallParser(tools=TOOLS, tool_call_parser=parser_name).parse_non_stream(full_text)
    assert non_stream_calls == []

    stream_parser = FunctionCallParser(tools=TOOLS, tool_call_parser=parser_name)
    stream_calls = []
    for chunk in blank_chunks:
        _, calls = stream_parser.parse_stream_chunk(chunk)
        stream_calls.extend(calls)
    _, flush_calls = stream_parser.flush(allow_unclosed=True)
    stream_calls.extend(flush_calls)
    assert stream_calls == []


@pytest.mark.parametrize(
    "enable_check, output_text",
    [
        (True, f'<{DSML}calls><{DSML}invoke name="unknown_tool"></{DSML}invoke></{DSML}calls>'),
        (False, f'<{DSML}calls><{DSML}invoke name=""></{DSML}invoke></{DSML}calls>'),
        (False, f'<{DSML}calls><{DSML}invoke name="   "></{DSML}invoke></{DSML}calls>'),
    ],
)
def test_non_stream_collector_omits_tool_calls_when_zero_valid_calls(
    monkeypatch: pytest.MonkeyPatch,
    enable_check: bool,
    output_text: str,
) -> None:
    import lightllm.server.function_call_parser as parser_module

    monkeypatch.setattr(parser_module, "ENABLE_TOOL_NAME_CHECK", enable_check)
    request = ChatCompletionRequest(
        model="v41",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOLS,
        stream=False,
    )
    items = [(0, output_text, {"prompt_tokens": 3, "prompt_cache_len": 0, "id": 1}, FinishStatus.FINISHED_STOP)]
    ctx = ChatCompletionExecutionContext(
        request=request,
        created_time=123456,
        reasoning_parser_name=None,
        force_thinking=False,
        tool_call_parser="deepseekv41",
        logprob_buffer_factory=None,
        results_generator=_yield_items(items),
    )
    response = asyncio.run(collect_chat_completion_response(ctx=ctx))
    assert not isinstance(response, JSONResponse)
    choice = response.choices[0]
    assert choice.finish_reason == "stop"
    assert choice.message.tool_calls is None
    dumped = response.model_dump(exclude_none=True)
    assert "tool_calls" not in dumped["choices"][0]["message"]
