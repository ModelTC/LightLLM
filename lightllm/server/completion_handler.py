"""OpenAI `/v1/completions` 请求执行层：支持单条与批量 prompt 的流式/非流式推理、echo 与 logprobs 组装。"""

from __future__ import annotations

import asyncio
import collections
from http import HTTPStatus
import time
from typing import Any, AsyncGenerator, Optional, Union
import uuid

import ujson as json
from fastapi import BackgroundTasks, Request
from fastapi.responses import Response

from lightllm.server.core.objs.sampling_params import SamplingParams

from .api_errors import create_error_response, safe_sse_stream_wrapper
from .api_models import (
    CompletionChoice,
    CompletionLogprobs,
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


# --- 公开入口 ---


async def completions_impl(request: CompletionRequest, raw_request: Request) -> Union[CompletionResponse, Response]:
    """`/v1/completions` 主入口：校验参数、规范化单条/批量 prompt 并分发至流式或非流式执行。

    Args:
        request: OpenAI Legacy Completion 请求对象，支持 `str`、`list[str]`、`list[int]` 与 `list[list[int]]` 四种 prompt 形态。
        raw_request: FastAPI 原始请求对象，用于断连检测透传。

    Returns:
        非流式时返回 `CompletionResponse`；流式时返回包装了 `safe_sse_stream_wrapper` 的 `CustomStreamingResponse`；
        若传入不支持的 `logit_bias`、`suffix`、空 prompt 列表或批量流式请求，返回 HTTP 400 `JSONResponse`。
    """
    from .api_http import g_objs

    if request.logit_bias is not None:
        return create_error_response(
            HTTPStatus.BAD_REQUEST,
            "The logit_bias parameter is not currently supported",
        )

    created_time = int(time.time())

    # Parse and normalize prompts
    prompts: list[Union[str, list[int]]] = []
    if isinstance(request.prompt, list):
        if len(request.prompt) == 0:
            return create_error_response(
                HTTPStatus.BAD_REQUEST,
                "Prompt cannot be empty",
            )

        # Check if it's a list of integers (token IDs)
        if isinstance(request.prompt[0], int):
            prompts.append(request.prompt)
        elif isinstance(request.prompt[0], list):
            for token_list in request.prompt:
                prompts.append(token_list)
        else:
            # List of strings
            prompts = request.prompt
    else:
        # Single string
        prompts = [request.prompt]

    # Handle suffix for completion mode
    if request.suffix:
        return create_error_response(
            HTTPStatus.BAD_REQUEST,
            "The suffix parameter is not currently supported",
        )

    # Prepare sampling parameters - same as g_generate_stream_func pattern
    sampling_params_dict: dict[str, Any] = {
        "do_sample": request.do_sample,
        "presence_penalty": request.presence_penalty,
        "frequency_penalty": request.frequency_penalty,
        "repetition_penalty": request.repetition_penalty,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "ignore_eos": request.ignore_eos,
        "n": request.n,
        "best_of": request.best_of,
        "add_special_tokens": False,
        "seed": request.seed,
        "include_stop_str_in_output": request.include_stop_str_in_output,
    }
    if request.max_completion_tokens is not None:
        sampling_params_dict["max_new_tokens"] = request.max_completion_tokens
    elif request.max_tokens is not None:
        sampling_params_dict["max_new_tokens"] = request.max_tokens
    if request.stop is not None:
        sampling_params_dict["stop_sequences"] = request.stop

    if request.response_format:
        if request.response_format.type == "json_schema":
            obj = request.response_format.json_schema
            if obj:
                # guided_json takes str instead of dict obj
                sampling_params_dict["guided_json"] = json.dumps(obj.json_schema)
        elif request.response_format.type == "json_object":
            sampling_params_dict["guided_grammar"] = "json"

    sampling_params = SamplingParams()
    sampling_params.init(tokenizer=g_objs.httpserver_manager.tokenizer, **sampling_params_dict)

    # v1/completions does not support multimodal inputs, so we use an empty MultimodalParams
    multimodal_params = MultimodalParams()

    return await _process_prompts_completion(
        prompts=prompts,
        sampling_params=sampling_params,
        multimodal_params=multimodal_params,
        raw_request=raw_request,
        request=request,
        created_time=created_time,
    )


# --- 内部调度、流式与非流式聚合辅助 ---


async def _process_prompts_completion(
    prompts: list[Union[str, list[int]]],
    sampling_params: SamplingParams,
    multimodal_params: MultimodalParams,
    raw_request: Request,
    request: CompletionRequest,
    created_time: int,
) -> Union[CompletionResponse, Response]:
    from .api_http import g_objs

    if request.stream:
        if len(prompts) > 1:
            return create_error_response(
                HTTPStatus.BAD_REQUEST,
                "Streaming is not supported for batch requests",
            )

        return await _handle_streaming_completion(
            prompt=prompts[0],
            sampling_params=sampling_params,
            multimodal_params=multimodal_params,
            raw_request=raw_request,
            request=request,
            created_time=created_time,
        )

    compiled_grammar = await sampling_params.verify_cpu_async(g_objs.httpserver_manager.output_grammar_compiler)

    tasks = []
    for prompt in prompts:
        # 各 prompt 会并发调用 generate，后者会原地写入 group_request_id，
        # 并按各自的 prompt 长度调整 max_new_tokens；共用参数会导致请求 ID 相互覆盖，
        # 或使较长 prompt 缩减后的生成长度影响其他 prompt。
        # SamplingParams 是 ctypes.Structure，包含嵌套结构和数组；这里通过 from_buffer_copy
        # 深拷贝整个结构体缓冲区，确保每个 prompt 的参数（含嵌套字段）拥有独立内存，
        # 避免仅复制引用或创建共享缓冲区视图时，原地修改仍影响其他请求。
        individual_sampling_params = SamplingParams.from_buffer_copy(sampling_params)

        # Convert token array to string for _collect_generation_results
        prompt_str: str = (
            g_objs.httpserver_manager.tokenizer.decode(prompt, skip_special_tokens=False)
            if isinstance(prompt, list)
            else prompt
        )

        generator = g_objs.httpserver_manager.generate(
            prompt,
            individual_sampling_params,
            multimodal_params,
            request=raw_request,
            compiled_grammar=compiled_grammar,
        )

        tasks.append(
            asyncio.create_task(_collect_generation_results(generator=generator, request=request, prompt=prompt_str))
        )
    del compiled_grammar

    results_by_prompt = await asyncio.gather(*tasks)
    return _build_completion_response(
        results_by_prompt=results_by_prompt,
        request=request,
        created_time=created_time,
        is_batch=len(prompts) > 1,
    )


async def _handle_streaming_completion(
    prompt: Union[str, list[int]],
    sampling_params: SamplingParams,
    multimodal_params: MultimodalParams,
    raw_request: Request,
    request: CompletionRequest,
    created_time: int,
) -> Response:
    from .api_http import g_objs

    compiled_grammar = await sampling_params.verify_cpu_async(g_objs.httpserver_manager.output_grammar_compiler)
    results_generator = g_objs.httpserver_manager.generate(
        prompt,
        sampling_params,
        multimodal_params,
        request=raw_request,
        compiled_grammar=compiled_grammar,
    )

    async def stream_results() -> AsyncGenerator[str, None]:
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        group_request_id: Optional[int] = None

        async for sub_req_id, request_output, metadata, finish_status in results_generator:
            finish_status = convert_openai_finish_status(finish_status=finish_status, sub_req_id=sub_req_id)
            group_request_id = convert_sub_id_to_group_id(sub_req_id)
            choice_index = sub_req_id - group_request_id
            prompt_tokens = metadata["prompt_tokens"]
            cached_tokens = metadata.get("prompt_cache_len", 0)
            completion_tokens += 1
            current_finish_reason = finish_status.get_finish_reason() if finish_status.is_finished() else None

            output_text = request_output
            if request.echo and metadata.get("is_first_token", False):
                prompt_str: str = (
                    g_objs.httpserver_manager.tokenizer.decode(prompt, skip_special_tokens=False)
                    if isinstance(prompt, list)
                    else prompt
                )
                output_text = prompt_str + output_text

            stream_choice = CompletionStreamChoice(
                index=choice_index,
                text=output_text,
                finish_reason=current_finish_reason,
                logprobs=None if request.logprobs is None else {},
            )
            stream_resp = CompletionStreamResponse(
                id=group_request_id,
                created=created_time,
                model=request.model,
                choices=[stream_choice],
            )
            yield f"data: {json.dumps(stream_resp.model_dump(), ensure_ascii=False)}\n\n"

        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
        )
        usage_chunk = CompletionStreamResponse(
            id=group_request_id,
            created=created_time,
            choices=[],  # Empty choices array as per OpenAI spec
            model=request.model,
            usage=usage,
        )
        yield f"data: {json.dumps(usage_chunk.model_dump(), ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    stream = stream_results()
    wrapped_stream = safe_sse_stream_wrapper(stream_generator=stream)
    return CustomStreamingResponse(
        content=wrapped_stream,
        media_type="text/event-stream",
        background=BackgroundTasks(),
    )


async def _collect_generation_results(
    generator: AsyncGenerator[Any, None],
    request: CompletionRequest,
    prompt: str,
) -> list[dict[str, Any]]:
    final_outputs: dict[int, list[str]] = collections.defaultdict(list)
    output_token_counts: dict[int, int] = collections.defaultdict(int)
    finish_reasons: dict[int, Optional[str]] = {}
    prompt_tokens: dict[int, int] = {}
    prompt_cache_lens: dict[int, int] = {}
    token_infos: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    prompt_logprobs: dict[int, Any] = {}
    prompt_token_ids: dict[int, Any] = {}

    async for sub_req_id, request_output, metadata, finish_status in generator:
        finish_status = convert_openai_finish_status(finish_status=finish_status, sub_req_id=sub_req_id)
        if sub_req_id not in prompt_token_ids:
            prompt_logprobs[sub_req_id] = metadata.get("prompt_logprobs")
            prompt_token_ids[sub_req_id] = metadata.get("prompt_token_ids")

        output_token_counts[sub_req_id] += 1
        final_outputs[sub_req_id].append(request_output)

        if request.logprobs is not None:
            token_infos[sub_req_id].append(
                {
                    "text": request_output,
                    "logprob": metadata.get("logprob"),
                    "id": metadata.get("id"),
                }
            )

        if finish_status.is_finished():
            finish_reasons[sub_req_id] = finish_status.get_finish_reason()
            prompt_tokens[sub_req_id] = metadata["prompt_tokens"]
            prompt_cache_lens[sub_req_id] = metadata.get("prompt_cache_len", 0)

    results: list[dict[str, Any]] = []
    for sub_req_id in sorted(final_outputs)[: request.n]:
        final_text = "".join(final_outputs[sub_req_id])
        finish_reason = finish_reasons.get(sub_req_id)

        results.append(
            {
                "text": final_text,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens.get(sub_req_id, 0),
                "prompt_cache_len": prompt_cache_lens.get(sub_req_id, 0),
                "completion_tokens": output_token_counts[sub_req_id],
                "token_infos": (token_infos[sub_req_id] if request.logprobs is not None else None),
                "prompt_logprobs": prompt_logprobs[sub_req_id],
                "prompt_token_ids": prompt_token_ids[sub_req_id],
                "prompt_text": prompt,
            }
        )

    return results


def _build_completion_response(
    results_by_prompt: list[list[dict[str, Any]]],
    request: CompletionRequest,
    created_time: int,
    is_batch: bool,
) -> CompletionResponse:
    from .api_http import g_objs

    choices: list[CompletionChoice] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cached_tokens = 0

    for prompt_results in results_by_prompt:
        if not prompt_results:
            continue

        total_prompt_tokens += prompt_results[0]["prompt_tokens"]
        total_cached_tokens += prompt_results[0].get("prompt_cache_len", 0)

        for result in prompt_results:
            text = result["text"]
            if request.echo:
                text = result["prompt_text"] + text

            logprobs_data: Optional[dict[str, Any]] = _build_logprobs_data(
                result=result,
                request=request,
                tokenizer=g_objs.httpserver_manager.tokenizer,
            )
            choices.append(
                CompletionChoice(
                    index=len(choices),
                    text=text,
                    finish_reason=result["finish_reason"],
                    logprobs=CompletionLogprobs(**logprobs_data) if logprobs_data else None,
                )
            )
            total_completion_tokens += result["completion_tokens"]

    usage = UsageInfo(
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        total_tokens=total_prompt_tokens + total_completion_tokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=total_cached_tokens),
    )

    group_request_id = f"cmpl-batch-{uuid.uuid4().hex[:8]}" if is_batch else f"cmpl-{uuid.uuid4().hex[:8]}"

    return CompletionResponse(
        id=group_request_id,
        created=created_time,
        model=request.model,
        choices=choices,
        usage=usage,
    )


def _build_logprobs_data(
    result: dict[str, Any], request: CompletionRequest, tokenizer: Any
) -> Optional[dict[str, Any]]:
    """将单条非流式 completion 聚合结果组装为 OpenAI `CompletionLogprobs` 字段字典。

    Args:
        result: `_collect_generation_results` 产出的单条结果字典（含 `token_infos`、`prompt_logprobs`、
            `prompt_token_ids` 与 `prompt_text`）。
        request: 当前 Completion 请求对象（读取 `logprobs` 与 `echo` 开关）。
        tokenizer: 当前服务分词器，用于在 `echo=True` 时将 prompt token ID 解码或回退重分词。

    Returns:
        未开启 `request.logprobs` 时返回 `None`；否则返回包含 `tokens`、`token_logprobs`、`top_logprobs`
        与字符级 `text_offset` 的字典。

    - `echo=True` 时的三级回退顺序：
      1. 存在 `prompt_logprobs` 且有 `prompt_token_ids`：将 prompt token 及其 logprob 拼在生成 token 之前。
      2. 无 `prompt_logprobs` 但有 `prompt_token_ids`：解码 prompt token 并以 `None` 填充其 logprob。
      3. 两者均无：用 `tokenizer.encode(prompt_text, add_special_tokens=False)` 重分词后以 `None` 填充。
    """
    if request.logprobs is None:
        return None

    all_tokens: list[str] = []
    all_token_logprobs: list[Optional[float]] = []
    all_text_offsets: list[int] = []
    offset = 0

    def add_tokens_to_logprobs(
        token_ids: Optional[list[int]] = None,
        token_infos: Optional[list[dict[str, Any]]] = None,
        logprob_map: Optional[dict[int, float]] = None,
    ) -> None:
        def add_single_token(token_text: str, logprob: Optional[float]) -> None:
            nonlocal offset
            all_tokens.append(token_text)
            all_token_logprobs.append(logprob)
            all_text_offsets.append(offset)
            offset += len(token_text)

        if token_ids is not None:
            for token_id in token_ids:
                token_text = tokenizer.decode([token_id], skip_special_tokens=False)
                logprob = logprob_map.get(token_id, None) if logprob_map else None
                add_single_token(token_text, logprob)
        elif token_infos is not None:
            for token_info in token_infos:
                add_single_token(token_info["text"], token_info["logprob"])

    # 处理 echo 模式下的 prompt tokens
    if request.echo and result.get("prompt_logprobs") is not None:
        prompt_logprobs = result["prompt_logprobs"]
        prompt_token_ids = result.get("prompt_token_ids")

        # 创建 token_id 到 logprob 的映射
        logprob_map: dict[int, float] = {}
        for _current_token_id, logprobs_dict in prompt_logprobs:
            for next_token_id, logprob in logprobs_dict.items():
                logprob_map[int(next_token_id)] = logprob

        # 处理所有 prompt tokens
        if prompt_token_ids is not None:
            add_tokens_to_logprobs(token_ids=prompt_token_ids, logprob_map=logprob_map)

    elif request.echo:
        # echo=True 但没有 prompt logprobs
        prompt_token_ids = result.get("prompt_token_ids")
        if prompt_token_ids is not None:
            add_tokens_to_logprobs(token_ids=prompt_token_ids)
        else:
            # 回退：重新 tokenize prompt
            prompt_tokens = tokenizer.encode(result["prompt_text"], add_special_tokens=False)
            add_tokens_to_logprobs(token_ids=prompt_tokens)

    # 添加生成的 tokens 和 logprobs
    if result.get("token_infos"):
        add_tokens_to_logprobs(token_infos=result["token_infos"])

    top_logprobs_list: list[Optional[dict[str, float]]] = []
    for token, logprob in zip(all_tokens, all_token_logprobs):
        if logprob is not None:
            # TODO: 标准实现需要从后端获取top-k个logprobs数据
            # 目前后端不支持，只能获取所选token的logprobs
            top_logprobs_list.append({token: logprob})
        else:
            top_logprobs_list.append(None)

    return {
        "tokens": all_tokens,
        "token_logprobs": all_token_logprobs,
        "top_logprobs": top_logprobs_list,
        "text_offset": all_text_offsets,
    }
