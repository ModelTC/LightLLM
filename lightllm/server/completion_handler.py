"""OpenAI `/v1/completions` 请求执行层：支持单条与批量 prompt 的流式/非流式推理、echo 与 logprobs 组装。"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncGenerator, Iterator, Sequence
from contextlib import aclosing
from http import HTTPStatus
import time
from typing import Any, Literal, TypedDict, cast
import unicodedata
import uuid

import ujson as json
from fastapi import Request
from fastapi.responses import Response

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.core.objs.logprob_utils import PositionLogprobs, PromptLogprobs, TokenLogprobInfo
from lightllm.server.core.objs.sampling_params import MAX_STOP_SEQUENCES

from .api_errors import create_error_response, safe_sse_stream_wrapper
from .api_models import (
    CompletionChoice,
    CompletionChoiceWithTokenIds,
    CompletionRequest,
    CompletionResponse,
    CompletionStreamChoice,
    CompletionStreamResponse,
    PromptTokensDetails,
    UsageInfo,
)
from .api_stream_obj import CustomStreamingResponse
from .chat_completion_handler import convert_openai_finish_status
from .httpserver.req_id_generator_server import convert_sub_id_to_group_id
from .multimodal_params import MultimodalParams
from .tokenizer import encode_to_numpy


_GenerationStream = AsyncGenerator[tuple[int, str, dict[str, Any], FinishStatus], None]


class _OutputLogprobs(TypedDict):
    """流式分片和非流式 choice 共用的概率字段，四个列表按输出 token 位置对齐。"""

    # 回显和生成的 token 文本，开启 ID 表示时为 token_id:<id>。
    tokens: list[str]
    # 每个输出 token 的对数概率，未计算的位置为 None。
    token_logprobs: list[float | None]
    # 每个位置按 token 文本或 ID 标签索引的候选概率，缺失时为 None。
    top_logprobs: list[dict[str, float] | None]
    # 当前 choice 内按 logprobs.tokens 展示形式累计的字符偏移。
    text_offset: list[int]


async def completions_impl(request: CompletionRequest, raw_request: Request) -> CompletionResponse | Response:
    """先校验整批输入，再为每条 prompt 创建独立的生成流。"""
    from .api_http import g_objs

    manager = g_objs.httpserver_manager
    try:
        prompts = _validate_completion_request(request=request, vocab_size=getattr(manager, "vocab_size", None))
    except ValueError as exc:
        return create_error_response(status_code=HTTPStatus.BAD_REQUEST, message=str(exc))

    created = int(time.time())
    server_args = getattr(manager, "args", None)
    base_params, echo_only = _build_completion_sampling_params(
        request=request,
        tokenizer=manager.tokenizer,
        enable_prompt_logprobs=getattr(server_args, "enable_prompt_logprobs", False),
    )
    compiled_grammar = await base_params.verify_cpu_async(compiler=manager.output_grammar_compiler)

    completions: list[_PromptCompletion] = []
    for prompt in prompts:
        # 语法只编译一次。generate 会修改请求 ID 和最大生成长度，批内不能共享采样参数。
        sampling_params = SamplingParams.from_buffer_copy(base_params) if len(prompts) > 1 else base_params
        generator = manager.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            multimodal_params=MultimodalParams(),
            request=raw_request,
            compiled_grammar=compiled_grammar,
        )
        completions.append(
            _PromptCompletion(
                prompt=prompt, generator=generator, request=request, tokenizer=manager.tokenizer, echo_only=echo_only
            )
        )
    del compiled_grammar

    if request.stream:
        stream = completions[0].stream_sse(model=request.model, created=created)
        return CustomStreamingResponse(
            content=safe_sse_stream_wrapper(stream_generator=stream),
            media_type="text/event-stream",
        )

    return await _non_stream_batch_response(completions=completions, model=request.model, created=created)


def _validate_completion_request(request: CompletionRequest, vocab_size: int | None) -> Sequence[str | list[int]]:
    """验证请求并统一为 prompt 序列，原始 token ID 留给推理和回显。"""
    if request.logit_bias:
        raise ValueError("The logit_bias parameter is not currently supported")
    if request.suffix:
        raise ValueError("The suffix parameter is not currently supported")

    if request.n is None or request.ignore_eos is None:
        raise ValueError("n and ignore_eos must not be null")
    if request.temperature == 0 and request.n > 1:
        raise ValueError("Greedy sampling requires n=1")
    if request.logprobs is not None and not 0 <= request.logprobs <= 20:
        raise ValueError("logprobs must be between 0 and 20")
    if request.stream_options is not None and not request.stream:
        raise ValueError("stream_options requires stream=True")
    if request.stop == "" or (isinstance(request.stop, list) and "" in request.stop):
        raise ValueError("stop strings must not be empty")
    if request.stop_token_ids:
        # PD Master 没有本地词表，仍需保证 ID 能写入引擎的 int32 数组。
        id_limit = vocab_size if vocab_size is not None else 2 ** 31
        if any(not 0 <= token_id < id_limit for token_id in request.stop_token_ids):
            raise ValueError(f"stop_token_ids must contain token IDs in [0, {id_limit})")

    raw_prompt = request.prompt
    if isinstance(raw_prompt, str):
        return [raw_prompt]
    if not raw_prompt:
        raise ValueError("Prompt cannot be empty")

    # CompletionRequest 已保证列表同构，只有一维 ID 列表表示单条 prompt。
    prompts: Sequence[str | list[int]]
    if isinstance(raw_prompt[0], int):
        prompts = [cast(list[int], raw_prompt)]
    else:
        prompts = cast(Sequence[str | list[int]], raw_prompt)

    if isinstance(prompts[0], list):
        # PD Master 只接收文本。普通服务在发送 SSE 响应头之前校验整批 ID。
        if vocab_size is None:
            raise ValueError("This server only supports text prompts for completions.")
        for prompt_token_ids in cast(Sequence[list[int]], prompts):
            if not prompt_token_ids:
                raise ValueError("Prompt cannot be empty")
            if min(prompt_token_ids) < 0 or max(prompt_token_ids) >= vocab_size:
                raise ValueError("The input contains token IDs outside the model vocabulary.")

    if request.stream and len(prompts) > 1:
        raise ValueError("Streaming is not supported for batch requests")
    return prompts


def _build_completion_sampling_params(
    request: CompletionRequest, tokenizer: Any, enable_prompt_logprobs: bool
) -> tuple[SamplingParams, bool]:
    """返回引擎采样配置和是否只回显输入。显式 null 的可选采样项沿用引擎默认值。"""
    sampling_params_dict: dict[str, Any] = request.model_dump(
        include={
            "do_sample",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
            "temperature",
            "top_p",
            "top_k",
            "ignore_eos",
            "n",
            "seed",
            "include_stop_str_in_output",
        },
        exclude_none=True,
    )
    sampling_params_dict["add_special_tokens"] = False
    sampling_params_dict["best_of"] = request.n if request.best_of is None else request.best_of
    if request.top_k == 0:
        sampling_params_dict["top_k"] = -1

    max_tokens: int | None = (
        request.max_completion_tokens if request.max_completion_tokens is not None else request.max_tokens
    )
    # 只回显时仍需一次前向计算，内部采样的 token 不对外返回或计入用量。
    echo_only: bool = bool(request.echo and max_tokens == 0)
    if echo_only:
        max_tokens = 1
    if max_tokens is not None:
        sampling_params_dict["max_new_tokens"] = max_tokens
    if request.logprobs and not echo_only:
        sampling_params_dict["output_top_logprobs"] = request.logprobs
    # 输入分数随末帧到达。多步流式首帧无法使用，字符串 stop 等待末帧还会放行截断后的 token。
    can_use_final_metadata: bool = not request.stop and (not request.stream or max_tokens == 1)
    if (
        enable_prompt_logprobs
        and request.echo
        and not request.return_token_ids
        and request.logprobs is not None
        and can_use_final_metadata
    ):
        # 0 模式给出实际输入 token 的分数。复用 KV 会跳过前缀打分，仅对本请求重算。
        sampling_params_dict["prompt_logprobs"] = 0
        sampling_params_dict["disable_prompt_cache"] = True
    if request.stop or request.stop_token_ids:
        stop_strings = [request.stop] if isinstance(request.stop, str) else request.stop or []
        # 与 vLLM 一致，任一 ID 命中即停，顺序无关。重复 ID 只占用一组停止条件。
        stop_token_ids: set[int] = set(request.stop_token_ids or ())
        if len(stop_strings) + len(stop_token_ids) > MAX_STOP_SEQUENCES:
            raise ValueError(f"stop and stop_token_ids support at most {MAX_STOP_SEQUENCES} stop sequences in total")
        # 引擎按组匹配连续 ID，因此每个停止 ID 单独成组。
        stop_sequences: list[str | list[int]] = [*stop_strings]
        stop_sequences.extend([token_id] for token_id in stop_token_ids)
        sampling_params_dict["stop_sequences"] = stop_sequences

    response_format = request.response_format
    if response_format is not None:
        if response_format.type == "json_schema" and response_format.json_schema is not None:
            sampling_params_dict["guided_json"] = json.dumps(response_format.json_schema.json_schema)
        elif response_format.type == "json_object":
            sampling_params_dict["guided_grammar"] = "json"

    sampling_params = SamplingParams()
    sampling_params.init(tokenizer=tokenizer, **sampling_params_dict)
    return sampling_params, echo_only


async def _non_stream_batch_response(
    completions: list[_PromptCompletion], model: str, created: int
) -> CompletionResponse:
    """按输入顺序合并每条 prompt 的结果，choice 在整个响应中连续编号。"""
    if len(completions) == 1:
        choices = await completions[0].non_stream_collect_choices()
    else:
        tasks = [asyncio.create_task(completion.non_stream_collect_choices()) for completion in completions]
        try:
            batch_choices = await asyncio.gather(*tasks)
        except BaseException:
            # gather 在任一任务抛错时不会自动取消其余任务。
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        choices = [choice for prompt_choices in batch_choices for choice in prompt_choices]
        for index, choice in enumerate(choices):
            choice.index = index

    prefix = "cmpl-batch-" if len(completions) > 1 else "cmpl-"
    return CompletionResponse(
        id=f"{prefix}{uuid.uuid4().hex[:8]}",
        created=created,
        model=model,
        choices=choices,
        usage=_aggregate_usage(completions=completions),
    )


def _aggregate_usage(completions: Sequence[_PromptCompletion]) -> UsageInfo:
    """每条 prompt 的输入只计一次，汇总所有 choice 的生成量，排除仅回显时的内部采样。"""
    prompt_token_count = sum(completion.prompt_token_count for completion in completions)
    cached_prompt_token_count = sum(completion.cached_prompt_token_count for completion in completions)
    gen_token_count = sum(completion.gen_token_count for completion in completions if not completion.echo_only)
    return UsageInfo(
        prompt_tokens=prompt_token_count,
        completion_tokens=gen_token_count,
        total_tokens=prompt_token_count + gen_token_count,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_prompt_token_count),
    )


class _PromptCompletion:
    """管理一条 prompt 的输入、回显和用量。生成流只消费一次，所有 choice 共享输入。"""

    def __init__(
        self,
        prompt: str | list[int],
        generator: _GenerationStream,
        request: CompletionRequest,
        tokenizer: Any,
        echo_only: bool,
    ) -> None:
        # 输入原文。ID 输入只在需要回显时解码。
        self.prompt_str: str | None = None
        # 输入 token ID。文本输入优先采用后端分词。
        self.prompt_ids: list[int] | None = None
        if isinstance(prompt, str):
            self.prompt_str = prompt
        else:
            self.prompt_ids = prompt

        # 当前 prompt 的所有 choice 共用的引擎输出流。
        self.generator: _GenerationStream = generator
        # 回显时用于转换输入文本和 ID。
        self.tokenizer = tokenizer
        # 输入 ID 随每个 choice 的首帧返回，生成 ID 按分片返回。
        self.return_token_ids: bool = request.return_token_ids
        # 概率中的采样项和候选项共用同一种 token 表示。
        self.return_tokens_as_token_ids: bool = request.return_tokens_as_token_ids
        # 按 vLLM 约定，单独返回输入 ID 时不再把输入拼进正文和概率。
        self.echo: bool = bool(request.echo and not self.return_token_ids)
        # 仅回显模式隐藏引擎内部生成的一个 token。
        self.echo_only: bool = echo_only
        # 只有显式请求用量时，才在 [DONE] 前发送独立的统计帧。
        self.include_usage: bool = bool(request.stream_options and request.stream_options.include_usage)
        # 命中停止 ID 时默认只隐藏正文，保留采样 ID、概率和用量。
        self.hidden_stop_token_ids: Sequence[int] = (
            () if request.include_stop_str_in_output else request.stop_token_ids or ()
        )
        # logprobs=0 也需要返回采样 token 的概率。
        self.with_logprobs: bool = request.logprobs is not None
        # 仅当回显输入且请求概率时，才需要准备 prompt 的分词边界和候选概率。
        self.with_prompt_logprobs: bool = self.echo and self.with_logprobs
        # 输出 ID 或回显概率时才需要输入分词，普通文本回显不需要。
        self.needs_prompt_ids: bool = self.return_token_ids or self.with_prompt_logprobs
        # 非流式响应按子请求编号保留的 choice 个数。
        self.num_choices = request.n
        # 回显概率中的输入 token 文本或 ID 标签，供所有 choice 复用。
        self.prompt_logprob_tokens: list[str] = []

        # 后端统计的输入 token 数，同一条 prompt 只计一次。
        self.prompt_token_count = 0
        # 输入中命中前缀缓存的 token 数。
        self.cached_prompt_token_count = 0
        # 选中的所有 choice 的生成 token 总数，包含解码为空串的 token。
        self.gen_token_count = 0

    async def stream_sse(self, model: str, created: int) -> AsyncGenerator[str, None]:
        """每个 choice 的第一帧附带回显，后续帧直接输出生成内容。"""
        group_req_id: int | None = None
        prompt_prefix: str = ""
        choice_char_offsets: dict[int, int] = {}

        async with aclosing(self.generator):
            async for sub_req_id, gen_token_text, metadata, status in self.generator:
                if group_req_id is None:
                    group_req_id = convert_sub_id_to_group_id(sub_req_id=sub_req_id)
                    prompt_prefix = self._prepare_echo()
                    if self.needs_prompt_ids:
                        await self._prepare_prompt_ids(backend_prompt_ids=metadata.get("prompt_token_ids"))
                self.prompt_token_count = metadata["prompt_tokens"]
                self.cached_prompt_token_count = metadata.get("prompt_cache_len", 0)
                self.gen_token_count += 1

                # 即使首帧为空也要记录该 choice，不能用偏移是否为零判断首帧。
                first_frame: bool = sub_req_id not in choice_char_offsets
                echo_this_frame: bool = self.echo and first_frame
                gen_token_id: int | None = metadata.get("id")
                output_text: str = self._visible_gen_text(gen_token_text=gen_token_text, gen_token_id=gen_token_id)
                if echo_this_frame:
                    output_text = prompt_prefix + output_text
                output_char_offset: int = choice_char_offsets.get(sub_req_id, 0)
                output_logprobs: _OutputLogprobs | None = None
                if self.with_logprobs:
                    output_logprobs = _OutputLogprobs(tokens=[], token_logprobs=[], top_logprobs=[], text_offset=[])
                    self._append_gen_logprobs(output=output_logprobs, gen_token_text=gen_token_text, metadata=metadata)
                    choice_char_offsets[sub_req_id] = self._finalize_logprobs(
                        output=output_logprobs,
                        include_prompt=echo_this_frame,
                        prompt_logprob_candidates=metadata.get("prompt_logprobs") if echo_this_frame else None,
                        output_char_offset=output_char_offset,
                    )
                else:
                    choice_char_offsets[sub_req_id] = output_char_offset + len(output_text)

                index = sub_req_id - group_req_id
                finish_reason = _finish_reason(status=status, sub_req_id=sub_req_id)
                if self.return_token_ids:
                    choice = CompletionChoiceWithTokenIds(
                        index=index,
                        text=output_text,
                        finish_reason=finish_reason,
                        logprobs=output_logprobs,
                        prompt_token_ids=self.prompt_ids if first_frame else None,
                        token_ids=[gen_token_id] if gen_token_id is not None and not self.echo_only else [],
                    )
                else:
                    choice = CompletionStreamChoice(
                        index=index,
                        text=output_text,
                        finish_reason=finish_reason,
                        logprobs=output_logprobs,
                    )
                chunk = CompletionStreamResponse(id=group_req_id, created=created, model=model, choices=[choice])
                yield f"data: {json.dumps(chunk.model_dump(), ensure_ascii=False)}\n\n"

        if self.include_usage:
            usage = _aggregate_usage(completions=(self,))
            final = CompletionStreamResponse(id=group_req_id, created=created, model=model, choices=[], usage=usage)
            yield f"data: {json.dumps(final.model_dump(), ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    async def non_stream_collect_choices(self) -> list[CompletionChoice]:
        """按子请求收集交错分片，等输入元数据到齐后按 choice 顺序组装响应。"""
        gen_texts_by_choice: dict[int, list[str]] = defaultdict(list)
        gen_ids_by_choice: dict[int, list[int]] = defaultdict(list)
        gen_logprobs_by_choice: dict[int, _OutputLogprobs] = defaultdict(
            lambda: _OutputLogprobs(tokens=[], token_logprobs=[], top_logprobs=[], text_offset=[])
        )
        prompt_logprobs_by_choice: dict[int, PromptLogprobs] = {}
        finish_reasons: dict[int, Literal["stop", "length"] | None] = {}
        group_req_id: int | None = None
        backend_prompt_ids: list[int] | None = None

        async with aclosing(self.generator):
            async for sub_req_id, gen_token_text, metadata, status in self.generator:
                if group_req_id is None:
                    group_req_id = convert_sub_id_to_group_id(sub_req_id=sub_req_id)

                gen_token_id: int | None = metadata.get("id")
                output_text = self._visible_gen_text(gen_token_text=gen_token_text, gen_token_id=gen_token_id)
                gen_texts_by_choice[sub_req_id].append(output_text)
                if self.return_token_ids and not self.echo_only and gen_token_id is not None:
                    gen_ids_by_choice[sub_req_id].append(gen_token_id)
                if self.with_logprobs:
                    self._append_gen_logprobs(
                        output=gen_logprobs_by_choice[sub_req_id], gen_token_text=gen_token_text, metadata=metadata
                    )
                if self.with_prompt_logprobs and "prompt_logprobs" in metadata:
                    prompt_logprobs_by_choice[sub_req_id] = metadata["prompt_logprobs"]
                if self.needs_prompt_ids and "prompt_token_ids" in metadata:
                    backend_prompt_ids = metadata["prompt_token_ids"]
                finish_reasons[sub_req_id] = _finish_reason(status=status, sub_req_id=sub_req_id)

                # 多个 choice 可能命中不同的前缀缓存，按 choice 0 统计输入，不依赖完成顺序。
                if sub_req_id == group_req_id and finish_reasons[sub_req_id] is not None:
                    self.prompt_token_count = metadata["prompt_tokens"]
                    self.cached_prompt_token_count = metadata.get("prompt_cache_len", 0)

        if not gen_texts_by_choice:
            return []
        prompt_prefix: str = self._prepare_echo()
        if self.needs_prompt_ids:
            await self._prepare_prompt_ids(backend_prompt_ids=backend_prompt_ids)
        choices: list[CompletionChoice] = []
        for sub_req_id in sorted(gen_texts_by_choice)[: self.num_choices]:
            gen_token_texts: list[str] = gen_texts_by_choice[sub_req_id]
            self.gen_token_count += len(gen_token_texts)
            output_logprobs: _OutputLogprobs | None = None
            if self.with_logprobs:
                output_logprobs = gen_logprobs_by_choice[sub_req_id]
                self._finalize_logprobs(
                    output=output_logprobs,
                    include_prompt=self.echo,
                    prompt_logprob_candidates=prompt_logprobs_by_choice.get(sub_req_id),
                )
            output_text = prompt_prefix + "".join(gen_token_texts)
            if self.return_token_ids:
                choice = CompletionChoiceWithTokenIds(
                    index=len(choices),
                    text=output_text,
                    finish_reason=finish_reasons[sub_req_id],
                    logprobs=output_logprobs,
                    prompt_token_ids=self.prompt_ids,
                    token_ids=gen_ids_by_choice[sub_req_id],
                )
            else:
                choice = CompletionChoice(
                    index=len(choices),
                    text=output_text,
                    finish_reason=finish_reasons[sub_req_id],
                    logprobs=output_logprobs,
                )
            choices.append(choice)
        return choices

    def _visible_gen_text(self, gen_token_text: str, gen_token_id: int | None) -> str:
        if self.echo_only or gen_token_id in self.hidden_stop_token_ids:
            return ""
        return gen_token_text

    def _prepare_echo(self) -> str:
        """返回回显前缀。文本输入使用原文，ID 输入只解码整段一次。"""
        if not self.echo:
            return ""
        if self.prompt_str is None:
            self.prompt_str = self.tokenizer.decode(self.prompt_ids, skip_special_tokens=False)
        return self.prompt_str

    async def _prepare_prompt_ids(self, backend_prompt_ids: list[int] | None) -> None:
        """保留原始 ID，文本输入优先使用后端分词。只回传 ID 时无需逐 token 解码。"""
        if self.prompt_ids is None:
            if backend_prompt_ids is not None:
                self.prompt_ids = backend_prompt_ids
            else:
                assert self.prompt_str is not None
                prompt_ids = await asyncio.to_thread(
                    encode_to_numpy, tokenizer=self.tokenizer, prompt=self.prompt_str, add_special_tokens=False
                )
                self.prompt_ids = prompt_ids.tolist()
        if not self.with_prompt_logprobs:
            return
        if self.return_tokens_as_token_ids:
            self.prompt_logprob_tokens = [f"token_id:{token_id}" for token_id in self.prompt_ids]
        else:
            assert self.prompt_str is not None
            self.prompt_logprob_tokens = _decode_prompt_tokens(
                tokenizer=self.tokenizer, prompt_token_ids=self.prompt_ids, prompt_text=self.prompt_str
            )

    def _append_gen_logprobs(self, output: _OutputLogprobs, gen_token_text: str, metadata: dict[str, Any]) -> None:
        """在转换为字典前选择候选键，ID 模式无需解码，也不会合并同名候选。"""
        sampled_id: int | None = metadata.get("id")
        if self.echo_only or (sampled_id is None and (self.return_token_ids or self.return_tokens_as_token_ids)):
            return
        gen_token: str = f"token_id:{sampled_id}" if self.return_tokens_as_token_ids else gen_token_text
        gen_logprob: float | None = metadata.get("logprob")
        output["tokens"].append(gen_token)
        output["token_logprobs"].append(gen_logprob)
        if gen_logprob is None:
            output["top_logprobs"].append(None)
            return
        top_logprobs: dict[str, float] = {gen_token: gen_logprob}
        candidates: list[tuple[int, float]] = metadata.get("output_top_logprobs", [])
        for token_id, logprob in candidates:
            if token_id != sampled_id:
                candidate: str = (
                    f"token_id:{token_id}"
                    if self.return_tokens_as_token_ids
                    else self.tokenizer.decode([token_id], skip_special_tokens=False)
                )
                top_logprobs.setdefault(candidate, logprob)
        output["top_logprobs"].append(top_logprobs)

    def _finalize_logprobs(
        self,
        output: _OutputLogprobs,
        include_prompt: bool,
        prompt_logprob_candidates: PromptLogprobs | None,
        output_char_offset: int = 0,
    ) -> int:
        """补齐回显部分，按最终 token 表示计算偏移，返回下一帧的起点。"""
        if include_prompt and self.prompt_ids:
            # 后端可能只返回部分位置的概率，缺失的位置保留 None。
            prompt_token_logprobs: list[float | None] = [None] * len(self.prompt_ids)
            prompt_top_logprobs: list[dict[str, float] | None] = [None] * len(self.prompt_ids)
            prompt_rows: Iterator[tuple[int, PositionLogprobs | None]] = zip(
                self.prompt_ids, prompt_logprob_candidates or ()
            )
            for position, (prompt_token_id, candidates) in enumerate(prompt_rows):
                if not candidates:
                    continue
                token_info: TokenLogprobInfo | None = candidates.get(prompt_token_id)
                if token_info is not None:
                    prompt_token_logprobs[position] = token_info["logprob"]
                if self.return_tokens_as_token_ids:
                    prompt_top_logprobs[position] = {
                        f"token_id:{token_id}": info["logprob"] for token_id, info in candidates.items()
                    }
                elif token_info is not None:
                    prompt_top_logprobs[position] = {self.prompt_logprob_tokens[position]: token_info["logprob"]}
            output["tokens"][:0] = self.prompt_logprob_tokens
            output["token_logprobs"][:0] = prompt_token_logprobs
            output["top_logprobs"][:0] = prompt_top_logprobs

        for token_text in output["tokens"]:
            output["text_offset"].append(output_char_offset)
            output_char_offset += len(token_text)
        return output_char_offset


def _finish_reason(status: FinishStatus, sub_req_id: int) -> Literal["stop", "length"] | None:
    if not status.is_finished():
        return None
    status = convert_openai_finish_status(finish_status=status, sub_req_id=sub_req_id)
    return cast(Literal["stop", "length"] | None, status.get_finish_reason())


def _decode_prompt_tokens(tokenizer: Any, prompt_token_ids: list[int], prompt_text: str) -> list[str]:
    """每个 token 保留一个位置。跨 token 的 UTF-8 字符归到解码完整的那一项。"""
    prompt_token_texts: list[str] = []
    pending_token_ids: list[int] = []
    prompt_char_offset: int = 0
    for token_index, prompt_token_id in enumerate(prompt_token_ids):
        pending_token_ids.append(prompt_token_id)
        token_text: str = tokenizer.decode(pending_token_ids, skip_special_tokens=False)
        if (
            token_text.endswith("\ufffd")
            and token_index + 1 < len(prompt_token_ids)
            and not prompt_text.startswith(token_text, prompt_char_offset)
        ):
            prompt_token_texts.append("")
            continue
        pending_token_ids.clear()
        # 分词器可能执行 NFC 归一化，echo 的文本和字符偏移必须对应原请求。
        if not prompt_text.startswith(token_text, prompt_char_offset):
            decomposed_text: str = unicodedata.normalize("NFD", token_text)
            if prompt_text.startswith(decomposed_text, prompt_char_offset):
                token_text = decomposed_text
        prompt_token_texts.append(token_text)
        prompt_char_offset += len(token_text)
    return prompt_token_texts
