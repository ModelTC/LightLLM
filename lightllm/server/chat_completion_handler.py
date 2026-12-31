"""OpenAI `/v1/chat/completions` 响应执行层：提供非流式聚合与流式同步 Stage 管道。

整体数据流：
- 非流式路径：`collect_chat_completion_response` 按 `sub_req_id` 分流至独立的
  `_SingleChoiceNonStreamCollector`，收集完成后组装 `ChatCompletionResponse`（解析失败统一返回 HTTP 400）。
- 流式路径：`ChatCompletionStreamPipeline` 在单一 `async for` 内按 `sub_req_id` 同步分流至
  `SingleChoiceStreamProcessor`（零跨 choice 字典），单步依次流经：
  `LogprobBuffer` -> `RoleOpenedEvent` -> `ReasoningStreamStage` -> `ToolCallStreamStage`（含流尾
  `flush` 与 2s 静默保活）-> `ChoiceFinishedEvent` -> 末尾 `UsageEvent`，最终由 `OpenAISseSink`
  编码为 OpenAI SSE 帧。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
import time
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
    """消费整条推理流并组装非流式 `/v1/chat/completions` 响应（解析异常时返回 HTTP 400）。

    Args:
        ctx: 当前请求的只读执行上下文，提供请求参数、解析器配置、logprobs 工厂与底层 token 流。

    Returns:
        成功时返回完整的 `ChatCompletionResponse`；若任意选中 choice 的思维链或工具调用解析失败，
        立即短路返回 HTTP 400 `JSONResponse`。

    - 按 `sub_req_id` 分流至独立的 `_SingleChoiceNonStreamCollector`，并按首次到达顺序截取前 `request.n` 条。
    - 用量统计口径：`prompt_tokens` / `cached_tokens` 取首个选中 choice，`completion_tokens` 与
      `reasoning_tokens` 对全部选中 choice 求和。
    - 内部 `FINISHED_ABORTED` 会在记录前映射为 OpenAI 兼容的 `FINISHED_STOP`。
    """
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

    try:
        choices: list[ChatCompletionResponseChoice] = [
            collector.build_choice(choice_index=choice_index) for choice_index, collector in enumerate(selected)
        ]
    except _ChoiceParseError:
        return create_error_response(
            HTTPStatus.BAD_REQUEST,
            "Failed to parse fc related info to json format!",
        )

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
        """消费底层 token 流并按序产出协议无关的强类型语义事件流。

        Yields:
            每个 choice 内部严格遵循以下生命周期顺序的 `ChatStreamEvent`，全流结束后追加 1 条 `UsageEvent`：
            - 示例（单 choice 含思考与工具调用）：
              `RoleOpenedEvent(0)` -> `ReasoningDeltaEvent(0, "分析")` -> `ToolCallDeltaEvent(0, name="ping", ...)`
              -> `ChoiceFinishedEvent(0, finish_reason="tool_calls")` -> `UsageEvent(usage=...)`。
        """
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
        """在单一 `async for` 内驱动同步分流并通过协议 Sink 直接产出 OpenAI SSE 帧。

        Args:
            sink: 可选的 SSE 编码器；为 `None` 时自动创建默认 `OpenAISseSink`。

        Yields:
            逐条编码后的 `data: {...}\\n\\n` 字符串帧，以及流末尾的 `UsageEvent` 帧与 `b"data: [DONE]\\n\\n"`。

        - 所有中间 Stage 均为同步调用，避免多层 `async for` 调度开销；当某 token 未产生可见输出时不会产出空帧。
        """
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
        """完成请求级计数与首 token 错误检查，再按 `sub_req_id` 分流至对应的单 Choice 处理器。

        Args:
            sub_req_id: 底层推理引擎分配的子请求 ID（用于区分 `n > 1` 时的不同 choice）。
            request_output: 当前步解码出的增量文本。
            metadata: 引擎附带的逐 token 元数据（包含 `prompt_tokens`、可选 `prompt_cache_len` / `id` / `logprob`）。
            finish_status: 当前步原始结束状态。

        Returns:
            该 token 在对应 choice 上触发的 0 到多条语义事件。

        Raises:
            GenerationError: 首 token（`completion_tokens == 1`）即返回 `FINISHED_ERROR` 时抛出，
                使外层在发送 HTTP 200 响应头前有机会返回真实错误码。

        - 必须在 `_convert_openai_finish_status` 改写状态之前记录 `aborted`，供下游 `ToolCallStreamStage`
          区分正常 `stop` 与被中止的 `abort`（禁止在中止时补全未闭合工具调用）。
        """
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
        """同步驱动单个 choice 的单步 token 经过首包、思维链、工具调用与终态收尾。

        Args:
            text: 当前步解码出的文本增量。
            metadata: 引擎附带的逐 token 元数据（供 `logprob_buffer` 与 `ReasoningStreamStage` 读取）。
            finish_status: 已经过 OpenAI 兼容转换后的结束状态（`FINISHED_ABORTED` 已映射为 `FINISHED_STOP`）。
            aborted: 原始状态是否为 `FINISHED_ABORTED`，用于门控未闭合工具调用的流尾恢复。

        Returns:
            本步按发送顺序排列的语义事件列表（缓冲中未产出内容时返回 `[]`）。

        - 单步执行链路：
          1. 若开启 `logprobs`，先 `record` 当前 token。
          2. 首次到达时产出 1 条 `RoleOpenedEvent`。
          3. 若启用思维链，由 `ReasoningStreamStage.process` 切出 `ReasoningDeltaEvent` 并将剩余正文继续下传。
          4. 若启用工具调用，交给 `ToolCallStreamStage.process`；否则走纯正文路径，并在末 token 非空时将正文与
             `finish_reason` 合并为单条 `ContentDeltaEvent` 直接返回（避免末尾再多发一条空 delta 帧）。
          5. 终态时依次执行 `ReasoningStreamStage.flush`、`"stop"` -> `"tool_calls"` 映射、残余 `logprobs`
             刷出，并追加 `ChoiceFinishedEvent`。
        - 示例（无工具流末 token `"!"`, `FINISHED_STOP`）：
          直接返回 `[ContentDeltaEvent(choice_index=0, text="!", finish_reason="stop")]`。
        """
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
        """切分单步思维链增量，返回产出的思维链事件与继续流向下游的非思维链正文。

        Args:
            text: 当前步到达的原始解码文本。
            metadata: 当前步 token 元数据；含 `"id"` 时用于按 token ID 统计 `reasoning_tokens` 并透传给解析器。
            logprob_buffer: 当前 choice 专属的 logprobs 缓冲；非 `None` 且分离输出思维链时从中取出思维链 logprobs。

        Returns:
            二元组 `(events, downstream_text)`：
            - `events`: 本步产出的 `ReasoningDeltaEvent` 列表（0 或 1 条）。
            - `downstream_text`: 剥离思维链与 `<think>`/`</think>` 标记后继续交给下游 Stage 的正文（可能为 `""` 或 `None`）。

        - 典型输入输出示例：
          - 思考中：`text="先分析"` (`separate_reasoning=True`) -> `([ReasoningDeltaEvent("先分析")], None)`
          - 跨结束标签：`text="完毕</think>答案"` (`separate_reasoning=True`) -> `([ReasoningDeltaEvent("完毕")], "答案")`
          - 已出思考区：`text="<tool_call>..."` -> `([], "<tool_call>...")`
          - 不拆思维链：`text="完毕</think>答案"` (`separate_reasoning=False`) -> `([], "完毕答案")`
        """
        token_id = metadata.get("id")
        parsed_token_id = int(token_id) if token_id is not None else None
        if parsed_token_id is not None:
            self._parser.update_reasoning_token_count(parsed_token_id, text)
        reasoning_text, normal_text = self._parser.parse_stream_chunk(text, token_id=parsed_token_id)
        if not reasoning_text:
            return [], normal_text

        if self._separate_reasoning:
            choice_logprobs = logprob_buffer.reasoning_logprobs() if logprob_buffer is not None else None
            event = ReasoningDeltaEvent(
                choice_index=self._choice_index,
                text=reasoning_text,
                logprobs=choice_logprobs,
            )
            return [event], normal_text
        return [], reasoning_text + (normal_text or "")

    def flush(self, logprob_buffer: Optional[ChatLogprobBuffer]) -> list[ChatStreamEvent]:
        """在当前 choice 结束时刷出解析器中尚未释放的缓冲思维链与残余正文。

        Args:
            logprob_buffer: 当前 choice 专属的 logprobs 缓冲；用于为刷出事件附带对应通道的 logprobs。

        Returns:
            残余的 `ReasoningDeltaEvent` / `ContentDeltaEvent` 列表；无残留时返回 `[]`。

        - 典型触发场景：`stream_reasoning=False` 且模型在输出 `</think>` 前即因 `max_tokens`（`FINISHED_LENGTH`）
          截断时，此处会刷出已缓存的思考文本——`separate_reasoning=True` 发 `ReasoningDeltaEvent`，
          `separate_reasoning=False` 按 vLLM 兼容语义转为 `ContentDeltaEvent` 发出。
        """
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
    """单个 choice 的流式工具调用解析 Stage，独占 FunctionCallParser、ID 缓存、流尾 flush、参数分片与静默保活。"""

    def __init__(
        self,
        choice_index: int,
        tools: list[Tool],
        tool_call_parser: str,
        messages: Optional[Sequence[Any]] = None,
        keepalive_interval_seconds: float = 2.0,
    ) -> None:
        assert keepalive_interval_seconds > 0, "keepalive_interval_seconds must be positive"
        self._choice_index: int = choice_index
        self._parser: FunctionCallParser = FunctionCallParser(
            tools=tools,
            tool_call_parser=tool_call_parser,
            messages=messages,
        )
        self._tool_call_ids: dict[Optional[int], str] = {}
        self._emitted_tool_calls: bool = False
        # 活跃未闭工具调用在缓冲期间的最大静默时长（单位：秒，> 0），超时后补发空 arguments="" 保活包
        self._keepalive_interval_seconds: float = keepalive_interval_seconds
        # 上一次向当前 choice 产出事件（含真实增量与保活包）的单调时钟时间戳（单位：秒）
        self._last_emit_time: float = time.monotonic()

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
        """执行增量工具解析与流尾 flush，严格按 `normal_text -> tool_calls -> trailing_text` 顺序产出事件。

        Args:
            text: 上游传入的非思维链正文增量（可能为空串）。
            finish_reason: 当前步转换后的结束原因（未结束时为 `None`；结束时如 `"stop"` / `"length"`）。
            aborted: 当前步原始状态是否为 `FINISHED_ABORTED`；仅当 `finish_reason == "stop" and not aborted` 时
                才向 `parser.flush(allow_unclosed=True)` 放行未闭合工具调用恢复（防止截断/中止伪造 `"{}"`）。
            logprob_buffer: 当前 choice 专属的 logprobs 缓冲；用于为 `normal_text` 与 `trailing_text` 附带正文 logprobs。

        Returns:
            本步按严格保序组装的 `ContentDeltaEvent` / `ToolCallDeltaEvent` 列表；解析器仍在缓冲且未达保活间隔时返回 `[]`。

        - 空白过滤规则：一旦本 choice 已发出过工具调用（`_emitted_tool_calls=True`），工具前后的纯空白片段
          （`not s.strip()`）会被抑制，避免向客户端发送无意义的空白 `content` 帧；未发出工具调用时保留空白。
        - 统一静默保活（覆盖全部工具解析器）：在流未结束且本步无事件产出时，若当前存在已发头且未闭合的活跃工具调用
          （`active_streaming_tool_index` 命中 `_tool_call_ids`）且距上次发包已达 `keepalive_interval_seconds`
          （默认 2 秒），兜底发一条 `arguments=""` 的 `ToolCallDeltaEvent` 防止长参数缓冲期间 HTTP 连接超时断联。
        - 保序示例（DeepSeek V4.1 末 chunk 收到 `"</｜DSML｜ invoke></｜DSML｜ calls><"`, `finish_reason="stop"`）：
          先产出工具参数 `ToolCallDeltaEvent`，再通过 `flush()` 产出尾部正文 `ContentDeltaEvent("<")`，避免 `"<"` 乱序。
        """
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

        if events:
            self._last_emit_time = time.monotonic()
        elif finish_reason is None:
            # 整块缓冲型或局部阻塞型工具解析器在攒长参数期间会持续无输出；
            # 仅对“已发工具头且尚未闭合”的活跃调用按间隔发空串 arguments=""，防止客户端/网关超时断联。
            now = time.monotonic()
            active_tool_index = self._parser.active_streaming_tool_index
            if (
                active_tool_index is not None
                and active_tool_index in self._tool_call_ids
                and now - self._last_emit_time >= self._keepalive_interval_seconds
            ):
                self._last_emit_time = now
                events.append(
                    ToolCallDeltaEvent(
                        choice_index=self._choice_index,
                        tool_index=active_tool_index,
                        tool_call_id=None,
                        name=None,
                        arguments="",
                        is_head=False,
                    )
                )
        return events

    def _build_tool_call_events(
        self,
        call_item: ToolCallItem,
        finish_reason: Optional[str],
    ) -> list[ToolCallDeltaEvent]:
        """将单个 `ToolCallItem` 转为 1 到多条 `ToolCallDeltaEvent`，处理尾差补齐、ID 复用与参数拆分。

        Args:
            call_item: 解析器单步或 `flush()` 产出的工具调用增量项。
            finish_reason: 当前步结束原因；为 `"stop"` 且底层解析器记录了 `prev_tool_call_arr` /
                `streamed_args_for_tool` 时，按完整 JSON 与已发送前缀的差值补齐末尾残留参数。

        Returns:
            按发送顺序排列的 `ToolCallDeltaEvent` 列表。

        - 三种典型转换示例：
          1. 仅工具头（`name="ping", parameters=""`）->
             `[ToolCallDeltaEvent(is_head=True, tool_call_id="call_...", name="ping", arguments="")]`
          2. 工具头 + 完整参数同包到达（`name="lookup", parameters='{"city": "上海"}'`）->
             先发 1 条 `is_head=True, arguments=""`，再按 `_split_tool_argument_delta` 拆成 3 条 `is_head=False`
             增量（`"{"`, `'"city": "上海"'`, `"}"`）
          3. 续传参数片段（`name=None, parameters='"上海"}'`）->
             `[ToolCallDeltaEvent(is_head=False, tool_call_id=None, name=None, arguments='"上海"}')]`
        """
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
        """将单条强类型语义事件编码为一条 `data: {...}\\n\\n` SSE 帧字符串。

        Args:
            event: 管线产出的 6 种 `ChatStreamEvent` 之一。

        Returns:
            可直接写入 HTTP 流的 OpenAI SSE 数据帧字符串。

        Raises:
            TypeError: 传入未注册的事件类型时抛出。

        - 各事件编码对照示例：
          - `RoleOpenedEvent(0)` -> `delta={"role":"assistant","content":""}`，
            补 `choice_nulls=("logprobs","finish_reason")` 与 `response_nulls=("prompt_token_ids",)`
          - `ReasoningDeltaEvent(0, "思考")` -> `delta={"reasoning":"思考"}`
          - `ContentDeltaEvent(0, "你好", finish_reason=None)` -> `delta={"content":"你好"}`；
            若带 `finish_reason`，自动切换为终态 `_FINAL_CHOICE_NULLS`
          - `ToolCallDeltaEvent(..., is_head=True)` -> 携带 `id`、`type="function"`、`function.name`；
            `is_head=False` 时省略 `id`/`type`/`name`，仅发送 `index` 与 `function.arguments`
          - `ChoiceFinishedEvent(0, "stop")` -> `delta={}`, `finish_reason="stop"`
          - `UsageEvent(usage)` -> `choices=[]`, `usage={...}`
        """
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


class _ChoiceParseError(Exception):
    """单个 choice 非流式解析失败时抛出的内部异常，由响应入口统一转为 HTTP 400。"""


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

    def build_choice(self, choice_index: int) -> ChatCompletionResponseChoice:
        """解析完整输出中的思维链、工具调用与 logprobs，组装单条 `ChatCompletionResponseChoice`。

        Args:
            choice_index: 该 choice 在响应 `choices` 数组中的 0-based 下标。

        Returns:
            组装完成的 `ChatCompletionResponseChoice`。

        Raises:
            _ChoiceParseError: 思维链或工具调用非流式解析抛出异常时记录错误日志并抛出，
                由 `collect_chat_completion_response` 统一转为 HTTP 400。

        - 组装顺序：拼接 `output_parts` -> 思维链非流式切分（`separate_reasoning=False` 时合并回 `text`）
          -> 命中 `TOOLS_TAG_LIST` 且 `tool_choice != "none"` 时解析 `tool_calls` 并生成各协议 `tool_call_id`
          -> 有工具调用且 `finish_reason == "stop"` 时改写为 `"tool_calls"` -> 附带 `logprob_buffer.message_logprobs()`。
        """
        finish_reason = self.finish_reason
        text = "".join(self.output_parts)

        reasoning_text: Optional[str] = None
        if self.reasoning_parser is not None:
            try:
                reasoning_text, text = self.reasoning_parser.parse_non_stream(text)
            except Exception as e:
                logger.error(f"Reasoning parsing error: {e}")
                raise _ChoiceParseError() from e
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
                raise _ChoiceParseError() from e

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
    """将流式响应块序列化为 OpenAI/vLLM 兼容的 SSE JSON，并定向补齐 null 字段与 logprobs。

    Args:
        chunk: 待序列化的单帧流式响应对象。
        choice_nulls: 需在每个 choice 字典中显式补为 `None`（JSON `null`）的字段名元组；
            首包、普通增量包与终态包会传入不同集合（如 `("logprobs", "token_ids", "finish_reason")`）。
        response_nulls: 需在顶层响应字典中显式补为 `None` 的字段名元组（如首包的 `("prompt_token_ids",)`）。
        logprobs: 当前帧附带的 `logprobs` 原始字典；非 `None` 时直接覆盖 `choices[0]["logprobs"]`，
            避免重复构造 Pydantic 模型。

    Returns:
        经 `ujson.dumps(..., ensure_ascii=False)` 编码后的单行 JSON 字符串（不含 `data: ` 前缀与尾部换行）。

    - 先通过 `model_dump(exclude_none=True)` 剔除 `delta` 中未设置的冗余键，再按协议补回指定 `null` 字段。
    - 传入非 `None` 的 `logprobs` 时，调用方需保证 `chunk.choices` 至少包含一个元素。
    """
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
    """将整段工具参数 JSON 字符串拆分为 OpenAI 风格的流式参数增量片段。

    Args:
        arguments: 单次解析产出的完整工具参数字符串，可为空串或 `None`。

    Returns:
        按发送顺序排列的参数分片列表，拼接后与原 `arguments` 完全一致。

    - 用于工具头与完整参数在同一 chunk 产出的场景，拆分后依次发送首括号、中间体与尾括号，
      使下游观察到“工具头(`arguments=""`) -> 分片参数”的增量流形态。
    - 拆分规则示例：
      - `None` / `""` -> `[]`
      - 长度 `<= 2`（如 `"{}"`）-> `["{}"]`
      - 外层由 `{...}` 或 `[...]` 包裹且长度 `> 2`（如 `'{"city": "上海"}'`）-> `["{", '"city": "上海"', "}"]`
      - 其他格式 -> 原样返回 `[arguments]`
    """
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
