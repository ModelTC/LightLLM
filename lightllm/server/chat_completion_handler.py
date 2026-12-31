from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any, AsyncGenerator, Callable, ClassVar, Literal, Optional, Sequence, Union
import uuid

import ujson as json
from fastapi.responses import Response

from lightllm.server.core.objs import FinishStatus
from lightllm.server.reasoning_parser import ReasoningParser
from lightllm.utils.error_utils import GenerationError
from lightllm.utils.log_utils import init_logger

from .api_errors import create_error_response
from .api_models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionStreamResponse,
    ChatCompletionStreamResponseChoice,
    ChatLogprobs,
    ChatMessage,
    CompletionTokensDetails,
    DeltaMessage,
    FunctionResponse,
    PromptTokensDetails,
    Tool,
    ToolCall,
    UsageInfo,
)
from .chat_logprob_buffer import ChatLogprobBuffer
from .function_call_parser import TOOLS_TAG_LIST, FunctionCallParser, ToolCallItem
from .httpserver.req_id_generator_server import convert_sub_id_to_group_id

logger = init_logger(__name__)


# --- 顶层执行上下文与公开入口 ---


@dataclass
class ChatCompletionExecutionContext:
    """`/v1/chat/completions` 响应执行阶段所需的只读上下文，隔离全局配置与请求准备逻辑。"""

    # 客户端提交的 OpenAI Chat Completion 请求对象，由非流式与流式执行器读取
    request: ChatCompletionRequest
    # 请求创建时间戳（单位：秒，非负 Unix 时间戳），写入响应的 created 字段
    created_time: int
    # 当前服务启用的思维链解析器名称，可选范围为 ReasoningParser.DetectorMap 的键（未启用时为 None），
    # 由 ReasoningStreamStage 与非流式解析消费
    reasoning_parser_name: Optional[str]
    # 当前请求是否处于强制思维链起始状态（True/False），透传给 ReasoningParser 决定初始 _in_reasoning 状态
    force_thinking: bool
    # 当前服务启用的工具调用解析器名称，可选范围为 FunctionCallParser.ToolCallParserEnum 的键（默认 "llama3"），
    # 由 ToolCallStreamStage 与非流式解析消费
    tool_call_parser: str
    # 按 sub_req_id 创建独立 ChatLogprobBuffer 的工厂函数（未开启 request.logprobs 时为 None；
    # 构造前已由调用方预检一次分隔符，避免流式响应开始后才抛出 ValueError）
    logprob_buffer_factory: Optional[Callable[[], ChatLogprobBuffer]]
    # 底层推理引擎产出的异步 token 流，每项为 (sub_req_id, request_output, metadata, finish_status)
    results_generator: AsyncGenerator[tuple[int, str, dict[str, Any], FinishStatus], None]


async def collect_chat_completion_response(ctx: ChatCompletionExecutionContext) -> Response:
    """按 sub_req_id 分流消费非流式结果，再汇总为完整 ChatCompletionResponse（解析异常返回 400）。"""
    collectors: dict[int, _SingleChoiceNonStreamCollector] = {}
    group_request_id: Any = None

    async for sub_req_id, request_output, metadata, finish_status in ctx.results_generator:
        finish_status = _convert_openai_finish_status(finish_status=finish_status, sub_req_id=sub_req_id)
        group_request_id = convert_sub_id_to_group_id(sub_req_id)

        collector = collectors.get(sub_req_id)
        if collector is None:
            collector = _SingleChoiceNonStreamCollector(ctx=ctx)
            collectors[sub_req_id] = collector
        collector.record(text=request_output, metadata=metadata, finish_status=finish_status)

    sub_ids = list(collectors.keys())[: ctx.request.n]
    selected = [collectors[sub_req_id] for sub_req_id in sub_ids]
    prompt_tokens = selected[0].prompt_tokens
    cached_tokens = selected[0].cached_tokens
    completion_tokens = sum(collector.output_tokens for collector in selected)
    reasoning_tokens: Optional[int] = (
        sum(collector.reasoning_tokens for collector in selected) if ctx.reasoning_parser_name else None
    )

    choices: list[ChatCompletionResponseChoice] = []
    for choice_index, collector in enumerate(selected):
        built_choice = collector.build_choice(choice_index=choice_index)
        if isinstance(built_choice, Response):
            return built_choice
        choices.append(built_choice)

    usage = _build_usage_info(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
    )
    return ChatCompletionResponse(
        id=group_request_id,
        created=ctx.created_time,
        model=ctx.request.model,
        choices=choices,
        usage=usage,
    )


class ChatCompletionStreamPipeline:
    """请求级流式分流管线：单 async for 按 sub_req_id 路由至独立的单 Choice 处理器，并汇总全局 Usage。"""

    def __init__(self, ctx: ChatCompletionExecutionContext) -> None:
        self._ctx: ChatCompletionExecutionContext = ctx
        self._choices: dict[int, SingleChoiceStreamProcessor] = {}
        self._prompt_tokens: int = 0
        self._completion_tokens: int = 0
        self._cached_tokens: int = 0

    async def stream_events(self) -> AsyncGenerator[ChatStreamEvent, None]:
        """消费底层 token 流并按序产出协议无关的强类型语义事件流。"""
        async for sub_req_id, request_output, metadata, finish_status in self._ctx.results_generator:
            events = self._process_token(
                sub_req_id=sub_req_id,
                request_output=request_output,
                metadata=metadata,
                finish_status=finish_status,
            )
            for event in events:
                yield event

        yield self._build_usage_event()

    async def stream_sse(self, sink: Optional[OpenAISseSink] = None) -> AsyncGenerator[Union[str, bytes], None]:
        """在单一 async for 内驱动同步分流并通过协议 Sink 直接产出 OpenAI SSE 帧。"""
        active_sink = sink or OpenAISseSink(
            created_time=self._ctx.created_time,
            model=self._ctx.request.model,
        )
        async for sub_req_id, request_output, metadata, finish_status in self._ctx.results_generator:
            events = self._process_token(
                sub_req_id=sub_req_id,
                request_output=request_output,
                metadata=metadata,
                finish_status=finish_status,
            )
            for event in events:
                yield active_sink.encode(event=event)

        usage_event = self._build_usage_event()
        yield active_sink.encode(event=usage_event)
        yield active_sink.done_frame()

    def _process_token(
        self,
        sub_req_id: int,
        request_output: str,
        metadata: dict[str, Any],
        finish_status: FinishStatus,
    ) -> list[ChatStreamEvent]:
        """完成请求级计数与首 token 错误检查，再按 sub_req_id 分流至对应的单 Choice 处理器。"""
        aborted = finish_status.status == FinishStatus.FINISHED_ABORTED
        finish_status = _convert_openai_finish_status(finish_status=finish_status, sub_req_id=sub_req_id)
        self._prompt_tokens = metadata["prompt_tokens"]
        self._cached_tokens = metadata.get("prompt_cache_len", 0)
        self._completion_tokens += 1

        if finish_status.get_finish_reason() == "error" and self._completion_tokens == 1:
            raise GenerationError("Generation failed before producing output")

        processor = self._choices.get(sub_req_id)
        if processor is None:
            group_request_id = convert_sub_id_to_group_id(sub_req_id)
            choice_index = sub_req_id - group_request_id
            processor = SingleChoiceStreamProcessor(ctx=self._ctx, choice_index=choice_index)
            self._choices[sub_req_id] = processor

        return processor.process_token(
            text=request_output,
            metadata=metadata,
            finish_status=finish_status,
            aborted=aborted,
        )

    def _build_usage_event(self) -> UsageEvent:
        """汇总全部 choice 的 token 用量并封装为 UsageEvent。"""
        reasoning_tokens: Optional[int] = (
            sum(processor.reasoning_tokens for processor in self._choices.values())
            if self._ctx.reasoning_parser_name
            else None
        )
        usage = _build_usage_info(
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            cached_tokens=self._cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )
        return UsageEvent(usage=usage)


# --- 单 Choice 流式处理器与同步 Stage ---


class SingleChoiceStreamProcessor:
    """单个 sub_req_id / choice 专属的同步流式管线，内部零跨 choice 字典。"""

    def __init__(self, ctx: ChatCompletionExecutionContext, choice_index: int) -> None:
        self._choice_index: int = choice_index
        self._has_opened: bool = False
        self._logprob_buffer: Optional[ChatLogprobBuffer] = (
            ctx.logprob_buffer_factory() if ctx.logprob_buffer_factory is not None else None
        )
        self._reasoning_stage: Optional[ReasoningStreamStage] = (
            ReasoningStreamStage(
                choice_index=choice_index,
                parser_name=ctx.reasoning_parser_name,
                stream_reasoning=bool(ctx.request.stream_reasoning),
                force_thinking=ctx.force_thinking,
                separate_reasoning=bool(ctx.request.separate_reasoning),
            )
            if ctx.reasoning_parser_name
            else None
        )
        self._tool_stage: Optional[ToolCallStreamStage] = (
            ToolCallStreamStage(
                choice_index=choice_index,
                tools=ctx.request.tools,
                tool_call_parser=ctx.tool_call_parser,
                messages=ctx.request.messages,
            )
            if ctx.request.tool_choice != "none" and ctx.request.tools
            else None
        )

    @property
    def reasoning_tokens(self) -> int:
        """当前 choice 累计消耗的思维链 token 数。"""
        return self._reasoning_stage.reasoning_tokens if self._reasoning_stage is not None else 0

    def process_token(
        self,
        text: str,
        metadata: dict[str, Any],
        finish_status: FinishStatus,
        aborted: bool,
    ) -> list[ChatStreamEvent]:
        """同步驱动当前 choice 的单个 token 依次经过首包声明、ReasoningStage、ToolCallStage 与终态收尾。"""
        delta = text
        if self._logprob_buffer is not None:
            self._logprob_buffer.record(text=delta, metadata=metadata, finish_status=finish_status)

        current_finish_reason: Optional[str] = finish_status.get_finish_reason()
        events: list[ChatStreamEvent] = []

        # 按 OpenAI SSE 规范为每个 choice 仅发送一次 role-only 首包
        if not self._has_opened:
            self._has_opened = True
            events.append(RoleOpenedEvent(choice_index=self._choice_index))

        if self._reasoning_stage is not None:
            reasoning_events, delta = self._reasoning_stage.process(
                text=delta,
                metadata=metadata,
                logprob_buffer=self._logprob_buffer,
            )
            events.extend(reasoning_events)

        if self._tool_stage is not None:
            tool_events = self._tool_stage.process(
                text=delta,
                finish_reason=current_finish_reason,
                aborted=aborted,
                logprob_buffer=self._logprob_buffer,
            )
            events.extend(tool_events)
        elif delta:
            content_logprobs = self._logprob_buffer.content_logprobs() if self._logprob_buffer is not None else None
            if current_finish_reason is not None:
                # 无 tools 路径的末 token 合并优化：将正文与 finish_reason 合为单帧并跳过末尾空 delta 帧
                events.append(
                    ContentDeltaEvent(
                        choice_index=self._choice_index,
                        text=delta,
                        finish_reason=current_finish_reason,
                        logprobs=content_logprobs,
                    )
                )
                return events
            events.append(
                ContentDeltaEvent(
                    choice_index=self._choice_index,
                    text=delta,
                    logprobs=content_logprobs,
                )
            )

        if current_finish_reason is not None:
            if self._reasoning_stage is not None:
                flush_events = self._reasoning_stage.flush(logprob_buffer=self._logprob_buffer)
                events.extend(flush_events)

            final_finish_reason = (
                "tool_calls"
                if self._tool_stage is not None
                and self._tool_stage.has_emitted_tool_calls
                and current_finish_reason == "stop"
                else current_finish_reason
            )
            final_logprobs: Optional[dict[str, Any]] = None
            if self._logprob_buffer is not None:
                content_tokens, reasoning_tokens = self._logprob_buffer.message_logprobs()
                if content_tokens or reasoning_tokens:
                    final_logprobs = {"content": content_tokens, "reasoning_content": reasoning_tokens}
            events.append(
                ChoiceFinishedEvent(
                    choice_index=self._choice_index,
                    finish_reason=final_finish_reason,
                    logprobs=final_logprobs,
                )
            )
        return events


class ReasoningStreamStage:
    """单个 choice 的流式思维链切分 Stage，独占一个 ReasoningParser 实例与流尾 flush。"""

    def __init__(
        self,
        choice_index: int,
        parser_name: str,
        stream_reasoning: bool,
        force_thinking: bool,
        separate_reasoning: bool,
    ) -> None:
        self._choice_index: int = choice_index
        self._separate_reasoning: bool = separate_reasoning
        self._parser: ReasoningParser = ReasoningParser(
            model_type=parser_name,
            stream_reasoning=stream_reasoning,
            force_reasoning=force_thinking,
        )

    @property
    def reasoning_tokens(self) -> int:
        """当前 choice 累计消耗的思维链 token 数。"""
        return self._parser.reasoning_tokens

    def process(
        self,
        text: str,
        metadata: dict[str, Any],
        logprob_buffer: Optional[ChatLogprobBuffer],
    ) -> tuple[list[ChatStreamEvent], str]:
        """切分单步思维链增量，返回产出的事件列表与继续流向下游的正文 delta。"""
        token_id = metadata.get("id")
        parsed_token_id = int(token_id) if token_id is not None else None
        if parsed_token_id is not None:
            self._parser.update_reasoning_token_count(parsed_token_id, text)
        reasoning_text, next_delta = self._parser.parse_stream_chunk(text, token_id=parsed_token_id)
        if not reasoning_text:
            return [], next_delta

        if self._separate_reasoning:
            choice_logprobs = logprob_buffer.reasoning_logprobs() if logprob_buffer is not None else None
            event = ReasoningDeltaEvent(
                choice_index=self._choice_index,
                text=reasoning_text,
                logprobs=choice_logprobs,
            )
            return [event], next_delta
        return [], reasoning_text + (next_delta or "")

    def flush(self, logprob_buffer: Optional[ChatLogprobBuffer]) -> list[ChatStreamEvent]:
        """在当前 choice 结束时刷出尚未释放的缓冲思维链与残余正文。"""
        events: list[ChatStreamEvent] = []
        flush_reasoning, flush_text = self._parser.flush()
        if flush_reasoning:
            if self._separate_reasoning:
                flush_logprobs = logprob_buffer.reasoning_logprobs() if logprob_buffer is not None else None
                events.append(
                    ReasoningDeltaEvent(
                        choice_index=self._choice_index,
                        text=flush_reasoning,
                        logprobs=flush_logprobs,
                    )
                )
            else:
                flush_logprobs = logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                # vLLM compat: emit buffered thinking as content
                events.append(
                    ContentDeltaEvent(
                        choice_index=self._choice_index,
                        text=flush_reasoning,
                        logprobs=flush_logprobs,
                    )
                )
        if flush_text:
            flush_logprobs = logprob_buffer.content_logprobs() if logprob_buffer is not None else None
            events.append(
                ContentDeltaEvent(
                    choice_index=self._choice_index,
                    text=flush_text,
                    logprobs=flush_logprobs,
                )
            )
        return events


class ToolCallStreamStage:
    """单个 choice 的流式工具调用解析 Stage，独占 FunctionCallParser、ID 缓存、流尾 flush 与参数分片。"""

    def __init__(
        self,
        choice_index: int,
        tools: list[Tool],
        tool_call_parser: str,
        messages: Optional[Sequence[Any]] = None,
    ) -> None:
        self._choice_index: int = choice_index
        self._parser: FunctionCallParser = FunctionCallParser(
            tools=tools,
            tool_call_parser=tool_call_parser,
            messages=messages,
        )
        self._tool_call_ids: dict[Optional[int], str] = {}
        self._emitted_tool_calls: bool = False

    @property
    def has_emitted_tool_calls(self) -> bool:
        """当前 choice 是否已经发出过工具调用事件，用于终态 finish_reason 映射。"""
        return self._emitted_tool_calls

    def process(
        self,
        text: str,
        finish_reason: Optional[str],
        aborted: bool,
        logprob_buffer: Optional[ChatLogprobBuffer],
    ) -> list[ChatStreamEvent]:
        """执行增量解析与流尾 flush，严格按 normal_text → tool_calls → trailing_text 顺序产出事件。"""
        normal_text, calls = self._parser.parse_stream_chunk(text)
        trailing_text = ""
        if finish_reason is not None:
            normal_stop = finish_reason == "stop" and not aborted
            trailing_text, pending_calls = self._parser.flush(allow_unclosed=normal_stop)
            if pending_calls:
                calls = [*calls, *pending_calls]

        events: list[ChatStreamEvent] = []
        if normal_text and (normal_text.strip() or not self._emitted_tool_calls):
            choice_logprobs = logprob_buffer.content_logprobs() if logprob_buffer is not None else None
            events.append(
                ContentDeltaEvent(
                    choice_index=self._choice_index,
                    text=normal_text,
                    logprobs=choice_logprobs,
                )
            )

        for call_item in calls:
            self._emitted_tool_calls = True
            item_events = self._build_tool_call_events(call_item=call_item, finish_reason=finish_reason)
            events.extend(item_events)

        if trailing_text and (trailing_text.strip() or not self._emitted_tool_calls):
            choice_logprobs = logprob_buffer.content_logprobs() if logprob_buffer is not None else None
            events.append(
                ContentDeltaEvent(
                    choice_index=self._choice_index,
                    text=trailing_text,
                    logprobs=choice_logprobs,
                )
            )
        return events

    def _build_tool_call_events(
        self,
        call_item: ToolCallItem,
        finish_reason: Optional[str],
    ) -> list[ToolCallDeltaEvent]:
        if finish_reason == "stop":
            det = self._parser.detector
            ti = call_item.tool_index
            if ti >= 0 and ti < len(det.prev_tool_call_arr) and ti < len(det.streamed_args_for_tool):
                latest_delta_len = len(call_item.parameters) if isinstance(call_item.parameters, str) else 0
                expected_call = json.dumps(
                    det.prev_tool_call_arr[ti].get("arguments", {}),
                    ensure_ascii=False,
                )
                actual_call = det.streamed_args_for_tool[ti]
                if latest_delta_len > 0:
                    actual_call = actual_call[:-latest_delta_len]
                call_item.parameters = expected_call.replace(actual_call, "", 1)

        stream_index: Optional[int] = getattr(call_item, "tool_index", None)
        if call_item.name:
            if stream_index not in self._tool_call_ids:
                self._tool_call_ids[stream_index] = self._parser.generate_tool_call_id(call_item=call_item)
            tool_call_id: Optional[str] = self._tool_call_ids[stream_index]
            function_name: Optional[str] = call_item.name
        else:
            tool_call_id = self._tool_call_ids.get(stream_index)
            function_name = None

        is_tool_head = call_item.name is not None
        if is_tool_head and call_item.parameters:
            events = [
                ToolCallDeltaEvent(
                    choice_index=self._choice_index,
                    tool_index=stream_index,
                    tool_call_id=tool_call_id,
                    name=function_name,
                    arguments="",
                    is_head=True,
                )
            ]
            for arg_delta in _split_tool_argument_delta(arguments=call_item.parameters):
                events.append(
                    ToolCallDeltaEvent(
                        choice_index=self._choice_index,
                        tool_index=stream_index,
                        tool_call_id=None,
                        name=None,
                        arguments=arg_delta,
                        is_head=False,
                    )
                )
            return events

        arguments = (
            (call_item.parameters if call_item.parameters is not None else "") if is_tool_head else call_item.parameters
        )
        return [
            ToolCallDeltaEvent(
                choice_index=self._choice_index,
                tool_index=stream_index,
                tool_call_id=tool_call_id if is_tool_head else None,
                name=function_name,
                arguments=arguments,
                is_head=is_tool_head,
            )
        ]


# --- 协议编码 Sink ---


class OpenAISseSink:
    """将内部强类型 ChatStreamEvent 编码为 OpenAI Chat Completions SSE 协议帧。"""

    # 普通中间流式 chunk 中需显式序列化为 null 的 choice 字段集合
    _CHOICE_NULLS: ClassVar[tuple[str, ...]] = ("logprobs", "token_ids", "finish_reason")
    # 终态 choice chunk 中需显式序列化为 null 的 choice 字段集合
    _FINAL_CHOICE_NULLS: ClassVar[tuple[str, ...]] = ("logprobs", "token_ids", "stop_reason")

    def __init__(self, created_time: int, model: str, chat_completion_id: Optional[str] = None) -> None:
        self._created_time: int = created_time
        self._model: str = model
        self._chat_completion_id: str = chat_completion_id or f"chatcmpl-{uuid.uuid4().hex}"

    def encode(self, event: ChatStreamEvent) -> str:
        """将单条语义事件编码为一条 `data: {...}\\n\\n` SSE 字符串。"""
        if isinstance(event, RoleOpenedEvent):
            return self._format_choice_frame(
                choice_index=event.choice_index,
                delta=DeltaMessage(role=event.role, content=""),
                choice_nulls=("logprobs", "finish_reason"),
                response_nulls=("prompt_token_ids",),
            )
        if isinstance(event, ReasoningDeltaEvent):
            return self._format_choice_frame(
                choice_index=event.choice_index,
                delta=DeltaMessage(reasoning=event.text),
                logprobs=event.logprobs,
            )
        if isinstance(event, ContentDeltaEvent):
            nulls = self._FINAL_CHOICE_NULLS if event.finish_reason is not None else self._CHOICE_NULLS
            return self._format_choice_frame(
                choice_index=event.choice_index,
                delta=DeltaMessage(content=event.text),
                finish_reason=event.finish_reason,
                choice_nulls=nulls,
                logprobs=event.logprobs,
            )
        if isinstance(event, ToolCallDeltaEvent):
            tool_call = ToolCall(
                id=event.tool_call_id if event.is_head else None,
                index=event.tool_index,
                type="function" if event.is_head else None,
                function=FunctionResponse(name=event.name, arguments=event.arguments),
            )
            return self._format_choice_frame(
                choice_index=event.choice_index,
                delta=DeltaMessage(tool_calls=[tool_call]),
            )
        if isinstance(event, ChoiceFinishedEvent):
            return self._format_choice_frame(
                choice_index=event.choice_index,
                delta=DeltaMessage(),
                finish_reason=event.finish_reason,
                choice_nulls=self._FINAL_CHOICE_NULLS,
                logprobs=event.logprobs,
            )
        if isinstance(event, UsageEvent):
            usage_chunk = ChatCompletionStreamResponse(
                id=self._chat_completion_id,
                created=self._created_time,
                choices=[],  # Empty choices array as per OpenAI spec
                model=self._model,
                usage=event.usage,
            )
            payload = json.dumps(usage_chunk.model_dump(exclude_none=True), ensure_ascii=False)
            return f"data: {payload}\n\n"
        raise TypeError(f"Unsupported chat stream event: {type(event).__name__}")

    def done_frame(self) -> bytes:
        """返回 OpenAI SSE 流结束标记帧。"""
        return "data: [DONE]\n\n".encode("utf-8")

    def _format_choice_frame(
        self,
        choice_index: int,
        delta: DeltaMessage,
        finish_reason: Optional[str] = None,
        choice_nulls: Optional[tuple[str, ...]] = None,
        response_nulls: tuple[str, ...] = (),
        logprobs: Optional[Any] = None,
    ) -> str:
        choice = ChatCompletionStreamResponseChoice(
            index=choice_index,
            delta=delta,
            finish_reason=finish_reason,
        )
        chunk = ChatCompletionStreamResponse(
            id=self._chat_completion_id,
            created=self._created_time,
            choices=[choice],
            model=self._model,
        )
        nulls = self._CHOICE_NULLS if choice_nulls is None else choice_nulls
        payload = _serialize_sse_chunk(
            chunk=chunk,
            choice_nulls=nulls,
            response_nulls=response_nulls,
            logprobs=logprobs,
        )
        return f"data: {payload}\n\n"


# --- 强类型语义流事件定义 ---


@dataclass(slots=True)
class RoleOpenedEvent:
    """单个 choice 首次产出时的角色声明事件。"""

    # 目标 choice 下标，范围 [0, request.n - 1]（0-based），由协议 Sink 写入 choices[0].index
    choice_index: int
    # 输出消息角色，按 OpenAI Chat Completions 响应规范固定取值范围 {"assistant"}，由协议 Sink 写入首包 delta.role
    role: Literal["assistant"] = "assistant"


@dataclass(slots=True)
class ReasoningDeltaEvent:
    """思维链文本增量事件（仅 separate_reasoning=True 时独立发射）。"""

    # 目标 choice 下标，范围 [0, request.n - 1]（0-based），由协议 Sink 写入 choices[0].index
    choice_index: int
    # 本步产出的非空思维链文本增量（来自 ReasoningStreamStage 切分或 flush），由协议 Sink 写入 delta.reasoning
    text: str
    # 本步思维链 token 的 logprobs 载荷，结构为 {"content": None, "reasoning_content": list[dict]}；未开启或缓冲为空时为 None
    logprobs: Optional[dict[str, Any]] = None


@dataclass(slots=True)
class ContentDeltaEvent:
    """正文文本增量事件；当 finish_reason 非空时表示同时携带终态结束原因的合并分片。"""

    # 目标 choice 下标，范围 [0, request.n - 1]（0-based），由协议 Sink 写入 choices[0].index
    choice_index: int
    # 本步产出的非空可见正文文本增量（含普通正文、tools 前/后置正文、separate_reasoning=False 时并入的思维链），
    # 由协议 Sink 写入 delta.content
    text: str
    # 可选终态结束原因，取值范围 {"stop", "length", "tool_calls", "error"} 或 None；
    # 仅无 tools 路径末 token 合并时非空，非空时 Sink 按终态 null 规则序列化
    finish_reason: Optional[str] = None
    # 本步正文 token 的 logprobs 载荷，结构为 {"content": list[dict], "reasoning_content": None}；未开启或缓冲为空时为 None
    logprobs: Optional[dict[str, Any]] = None


@dataclass(slots=True)
class ToolCallDeltaEvent:
    """单条工具调用头或参数增量事件。"""

    # 目标 choice 下标，范围 [0, request.n - 1]（0-based），由协议 Sink 写入 choices[0].index
    choice_index: int
    # 当前回复内工具调用的流式序号（通常从 0 递增，无索引时为 None），由协议 Sink 写入 tool_calls[0].index 供客户端聚合
    tool_index: Optional[int]
    # 工具调用唯一标识（默认 "call_<24位hex>"，kimi_k2 为 "functions.<name>:<全局idx>"）；仅 is_head=True 时非空，续传帧为 None
    tool_call_id: Optional[str]
    # 被调用函数名；仅 is_head=True 时为非空函数名，续传帧为 None
    name: Optional[str]
    # 函数参数 JSON 增量片段；首帧为 "" 或完整参数，续传帧为参数分片（允许 "" 保活帧），
    # 由协议 Sink 写入 tool_calls[0].function.arguments
    arguments: Optional[str]
    # 是否为工具调用首帧（True/False）；True 时协议 Sink 输出 id 与 type="function"，False 时二者均为 None
    is_head: bool


@dataclass(slots=True)
class ChoiceFinishedEvent:
    """单个 choice 结束事件，携带最终 finish_reason 与兜底刷出的残余 logprobs。"""

    # 目标 choice 下标，范围 [0, request.n - 1]（0-based），由协议 Sink 写入 choices[0].index
    choice_index: int
    # 最终结束原因，取值范围 {"stop", "length", "tool_calls", "error"}
    # （内部 FINISHED_ABORTED 已先映射为 "stop"，若有工具调用则映射为 "tool_calls"）
    finish_reason: str
    # 流结束时从 ChatLogprobBuffer 兜底刷出的残余 logprobs，结构为
    # {"content": list | None, "reasoning_content": list | None}；未开启或无残余时为 None
    logprobs: Optional[dict[str, Any]] = None


@dataclass(slots=True)
class UsageEvent:
    """整条流结束后的 token 用量汇总事件。"""

    # 全请求汇总的 OpenAI UsageInfo（prompt/completion/total/cached/reasoning tokens），
    # 由协议 Sink 写入末尾 choices=[] 帧
    usage: UsageInfo


ChatStreamEvent = Union[
    RoleOpenedEvent,
    ReasoningDeltaEvent,
    ContentDeltaEvent,
    ToolCallDeltaEvent,
    ChoiceFinishedEvent,
    UsageEvent,
]


# --- 单 Choice 非流式聚合器与底层辅助函数 ---


@dataclass
class _SingleChoiceNonStreamCollector:
    """单个 sub_req_id 专属的非流式聚合器，负责记录逐 token 输出并构造最终 Choice。"""

    # 当前请求的只读执行上下文，用于读取 request / parser 配置
    ctx: ChatCompletionExecutionContext
    # 该子请求累计产出的文本片段列表，流结束后拼接为完整文本
    output_parts: list[str] = field(default_factory=list)
    # 该子请求产出的输出 token 计数（单位：token，>= 0），用于汇总 completion_tokens
    output_tokens: int = 0
    # 该子请求终态结束原因，取值范围 {"stop", "length", "error"} 或未结束前为 None；
    # 有 tool_calls 时在 build_choice 中将 "stop" 映射为 "tool_calls"
    finish_reason: Optional[str] = None
    # 该子请求的 prompt token 数（单位：token，>= 0），取自终态 metadata["prompt_tokens"]
    prompt_tokens: int = 0
    # 该子请求命中的 prompt cache token 数（单位：token，>= 0），取自终态 metadata["prompt_cache_len"]
    cached_tokens: int = 0
    # 该子请求专属的 logprobs 缓冲实例（未开启 request.logprobs 时为 None）
    logprob_buffer: Optional[ChatLogprobBuffer] = field(init=False)
    # 该子请求专属的非流式 ReasoningParser 实例（未启用 reasoning_parser 时为 None）
    reasoning_parser: Optional[ReasoningParser] = field(init=False)

    def __post_init__(self) -> None:
        self.logprob_buffer = self.ctx.logprob_buffer_factory() if self.ctx.logprob_buffer_factory is not None else None
        self.reasoning_parser = (
            ReasoningParser(
                model_type=self.ctx.reasoning_parser_name,
                stream_reasoning=False,
                force_reasoning=self.ctx.force_thinking,
            )
            if self.ctx.reasoning_parser_name
            else None
        )

    @property
    def reasoning_tokens(self) -> int:
        """当前 choice 累计消耗的思维链 token 数。"""
        return self.reasoning_parser.reasoning_tokens if self.reasoning_parser is not None else 0

    def record(self, text: str, metadata: dict[str, Any], finish_status: FinishStatus) -> None:
        """记录单个生成 token 的文本、logprobs、思维链计数与终态元数据。"""
        self.output_tokens += 1
        self.output_parts.append(text)
        if self.logprob_buffer is not None:
            self.logprob_buffer.record(text=text, metadata=metadata, finish_status=finish_status)
        if self.reasoning_parser is not None:
            token_id = metadata.get("id")
            parsed_token_id = int(token_id) if token_id is not None else None
            if parsed_token_id is not None:
                self.reasoning_parser.update_reasoning_token_count(parsed_token_id, text)
            self.reasoning_parser.record_non_stream_token(text, token_id=parsed_token_id)
        if finish_status.is_finished():
            self.finish_reason = finish_status.get_finish_reason()
            self.prompt_tokens = metadata["prompt_tokens"]
            self.cached_tokens = metadata.get("prompt_cache_len", 0)

    def build_choice(self, choice_index: int) -> Union[ChatCompletionResponseChoice, Response]:
        """解析思维链、工具调用与 logprobs 并构造 ChatCompletionResponseChoice（解析失败返回 400）。"""
        finish_reason = self.finish_reason
        text = "".join(self.output_parts)

        reasoning_text: Optional[str] = None
        if self.reasoning_parser is not None:
            try:
                reasoning_text, text = self.reasoning_parser.parse_non_stream(text)
            except Exception as e:
                logger.error(f"Reasoning parsing error: {e}")
                return create_error_response(
                    HTTPStatus.BAD_REQUEST,
                    "Failed to parse fc related info to json format!",
                )
            if not self.ctx.request.separate_reasoning:
                text = (reasoning_text or "") + (text or "")
                reasoning_text = None

        tool_calls: Optional[list[ToolCall]] = None
        if self.ctx.request.tool_choice != "none" and any(tag in text for tag in TOOLS_TAG_LIST):
            try:
                parser = FunctionCallParser(
                    tools=self.ctx.request.tools,
                    tool_call_parser=self.ctx.tool_call_parser,
                    messages=self.ctx.request.messages,
                )
                text, call_info_list = parser.parse_non_stream(text)
                tool_calls = []
                for call_info in call_info_list:
                    tool_id = parser.generate_tool_call_id(call_item=call_info)
                    tool_calls.append(
                        ToolCall(
                            id=tool_id,
                            index=getattr(call_info, "tool_index", None),
                            type="function",
                            function=FunctionResponse(name=call_info.name, arguments=call_info.parameters),
                        )
                    )
            except Exception as e:
                logger.error(f"Exception: {e}")
                return create_error_response(
                    HTTPStatus.BAD_REQUEST,
                    "Failed to parse fc related info to json format!",
                )

        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        choice_logprobs: Optional[ChatLogprobs] = None
        if self.logprob_buffer is not None:
            content_logprobs, reasoning_logprobs = self.logprob_buffer.message_logprobs()
            choice_logprobs = ChatLogprobs(content=content_logprobs, reasoning_content=reasoning_logprobs)

        chat_message = ChatMessage(
            role="assistant",
            content=text if text else "",
            tool_calls=tool_calls,
            reasoning=reasoning_text if reasoning_text else "",
        )
        return ChatCompletionResponseChoice(
            index=choice_index,
            message=chat_message,
            finish_reason=finish_reason,
            logprobs=choice_logprobs,
        )


def _build_usage_info(
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    reasoning_tokens: Optional[int],
) -> UsageInfo:
    """组装 OpenAI UsageInfo（流式与非流式共用）。"""
    completion_tokens_details = (
        CompletionTokensDetails(reasoning_tokens=reasoning_tokens) if reasoning_tokens is not None else None
    )
    return UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
        completion_tokens_details=completion_tokens_details,
    )


def _serialize_sse_chunk(
    chunk: ChatCompletionStreamResponse,
    choice_nulls: tuple[str, ...] = (),
    response_nulls: tuple[str, ...] = (),
    logprobs: Optional[Any] = None,
) -> str:
    """Serialize a streaming chunk, explicitly including specified null fields."""
    d = chunk.model_dump(exclude_none=True)
    if choice_nulls and d.get("choices"):
        for choice in d["choices"]:
            for field_name in choice_nulls:
                choice[field_name] = None
    for field_name in response_nulls:
        d[field_name] = None
    if logprobs is not None:
        d["choices"][0]["logprobs"] = logprobs
    return json.dumps(d, ensure_ascii=False)


def _split_tool_argument_delta(arguments: Optional[str]) -> list[str]:
    """Split a complete JSON argument string into OpenAI-style deltas."""
    if not arguments:
        return []
    if len(arguments) <= 2:
        return [arguments]
    if arguments[0] in "{[" and arguments[-1] in "}]":
        middle = arguments[1:-1]
        chunks = [arguments[0]]
        if middle:
            chunks.append(middle)
        chunks.append(arguments[-1])
        return [chunk for chunk in chunks if chunk]
    return [arguments]


def _convert_openai_finish_status(finish_status: FinishStatus, sub_req_id: int) -> FinishStatus:
    """将内部 FINISHED_ABORTED 映射为 OpenAI 兼容的 FINISHED_STOP。"""
    if finish_status.status == FinishStatus.FINISHED_ABORTED:
        # TODO: OpenAI 响应模型暂不接受 abort，先映射为 stop；后续统一取消与应用侧 stop 的对外语义。
        logger.info(f"OpenAI maps finish_reason=abort to stop for compatibility, sub_req_id={sub_req_id}")
        return FinishStatus(FinishStatus.FINISHED_STOP)
    return finish_status
