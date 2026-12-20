from lightllm.server import ttft_probe as probe
import asyncio
import collections
import time
import uvloop
import requests
import base64
import os
from io import BytesIO
import pickle
import uuid
from contextlib import aclosing
from anyio import CancelScope

from lightllm.server.reasoning_parser import ReasoningParser

from .function_call_parser import (
    DSML_TOOL_CALL_PARSERS,
    TOOLS_TAG_LIST,
    DeepSeekV41Detector,
    FunctionCallParser,
    NoToolsDsmlLeakGuard,
    ToolCallItem,
    is_ban_dsml_without_tools_enabled,
    is_guard_dsml_without_tools_enabled,
)
from .build_prompt import build_prompt, init_tokenizer

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
import ujson as json
from http import HTTPStatus
from PIL import Image
import multiprocessing as mp
from typing import Any, AsyncGenerator, Optional, Union, List, Dict, Tuple
from typing import Callable
from lightllm.server import TokenLoad
from fastapi import BackgroundTasks, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response, JSONResponse
from lightllm.server.core.objs import FinishStatus
from lightllm.server.core.objs.sampling_params import SamplingParams, StopStrMatchMode
from .multimodal_params import MultimodalParams
from .httpserver.manager import HttpServerManager
from .httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from .api_lightllm import lightllm_get_score
from lightllm.utils.envs_utils import (
    get_env_start_args,
    get_lightllm_websocket_max_message_size,
    is_stop_matching_in_reasoning_enabled,
)
from lightllm.utils.error_utils import (
    ClientDisconnected,
    GenerationError,
    InvalidRequestError,
    SERVER_BUSY_MESSAGE,
    ServerBusyError,
)

from lightllm.utils.log_utils import init_logger
from lightllm.server.metrics.manager import MetricClient
from lightllm.utils.envs_utils import get_unique_server_name
from dataclasses import dataclass

from .api_errors import create_error_response
from .api_stream_obj import CustomStreamingResponse
from .api_models import (
    ChatCompletionRequest,
    CompletionRequest,
    CompletionResponse,
    CompletionChoice,
    CompletionLogprobs,
    CompletionStreamResponse,
    FunctionResponse,
    ToolCall,
    UsageInfo,
    PromptTokensDetails,
    CompletionTokensDetails,
    ChatMessage,
    ChatCompletionResponseChoice,
    ChatCompletionResponse,
    DeltaMessage,
    ChatCompletionStreamResponse,
    ChatCompletionStreamResponseChoice,
)

logger = init_logger(__name__)


async def _safe_stream_wrapper(stream_generator):
    """Convert generation errors to SSE events after the response has started."""
    first_chunk_sent = False
    try:
        async for item in stream_generator:
            first_chunk_sent = True
            yield item
    except InvalidRequestError as e:
        if not first_chunk_sent:
            raise
        error_data = json.dumps({"error": {"message": str(e), "type": "invalid_request_error"}}, ensure_ascii=False)
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except ValueError as e:
        if not first_chunk_sent:
            # Request setup is lazy for streaming responses, so validation
            # errors raised here bypass the endpoint's normal ValueError
            # handler. Convert them to the dedicated request-error type so
            # the application-level handler returns HTTP 400.
            raise InvalidRequestError(str(e)) from e
        error_data = json.dumps({"error": {"message": str(e), "type": "invalid_request_error"}}, ensure_ascii=False)
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except ServerBusyError as e:
        logger.debug("Server busy detail: %s", e.message)
        if not first_chunk_sent:
            raise
        error_data = json.dumps(
            {"error": {"message": SERVER_BUSY_MESSAGE, "type": "server_error", "code": "stream_error"}},
            ensure_ascii=False,
        )
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except ClientDisconnected as e:
        logger.warning(str(e))
        # Client is gone — there's no point yielding more SSE chunks. Stop quietly.
        return
    except GenerationError as e:
        if not first_chunk_sent:
            raise
        error_data = json.dumps({"error": {"message": str(e), "type": "server_error"}}, ensure_ascii=False)
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        with CancelScope(shield=True):
            await stream_generator.aclose()


def _serialize_sse_chunk(chunk, choice_nulls=(), response_nulls=()):
    """Serialize a streaming chunk, explicitly including specified null fields."""
    d = chunk.model_dump(exclude_none=True)
    if choice_nulls and d.get("choices"):
        for choice in d["choices"]:
            for field in choice_nulls:
                choice[field] = None
    for field in response_nulls:
        d[field] = None
    return json.dumps(d, ensure_ascii=False)


def _serialize_chat_sse_chunk(
    request_id,
    created,
    model,
    choice_index,
    delta,
    choice_nulls=(),
    response_nulls=(),
    finish_reason=None,
    stop_reason=None,
    usage=None,
):
    """Serialize a chat streaming chunk without constructing Pydantic models."""
    choice = {"index": int(choice_index), "delta": delta}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    for field in choice_nulls:
        choice[field] = None
    if stop_reason is not None:
        choice["stop_reason"] = stop_reason

    chunk = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [choice],
    }
    for field in response_nulls:
        chunk[field] = None
    if usage is not None:
        chunk["usage"] = usage
    return json.dumps(chunk, ensure_ascii=False)


def _process_tool_call_id(
    tool_call_parser,
    call_item: ToolCallItem,
    history_tool_calls_cnt: int,
) -> str:
    """Process for generating a new and unique `tool_call_id`"""
    if tool_call_parser != "kimi_k2":
        # A simple uuid is sufficient for all models except for Kimi-K2.
        tool_call_id = f"call_{uuid.uuid4().hex[:24]}"
        return tool_call_id
    else:
        # Align with Kimi-K2 format: functions.{name}:{index}
        # Kimi-K2 allows multiple tool_calls in one message;
        # SGLang sets call_item.tool_index to the *local* position inside that message.
        # Therefore, the index must be corrected by using
        # `history_tool_calls_cnt + call_item.tool_index` to ensure globally unique and properly ordered.
        tool_call_id = f"functions.{call_item.name}:{history_tool_calls_cnt + call_item.tool_index}"
        logger.debug(
            f"Process tool call idx, parser: {tool_call_parser}, \
            tool_call_id: {tool_call_id}, \
            history_cnt: {history_tool_calls_cnt}"
        )
        return tool_call_id


def _get_history_tool_calls_cnt(request: ChatCompletionRequest) -> int:
    """Counts the number of tool calls in the request's message history.

    NOTE: This method is only useful for models that include self-increasing
    history tool call idx in tool calls id, such as kimi-k2

    Args:
        request: The chat completion request object.

    Returns:
        The total number of tool calls in the history, or 0 if not applicable.
    """
    messages = getattr(request, "messages", [])
    idx = 0
    for msg in messages:
        if msg.role == "assistant":
            tool_calls = getattr(msg, "tool_calls", None)
            idx += len(list(tool_calls)) if tool_calls is not None else 0  # noqa
    return idx


def _is_force_thinking_mode(request: ChatCompletionRequest) -> bool:
    """Whether this request uses forced thinking / reasoning (parser + template)."""
    from .build_prompt import tokenizer_supports_force_thinking

    reasoning_parser = get_env_start_args().reasoning_parser
    if not reasoning_parser:
        return False
    # Always-thinking models may have no thinking switch in their chat template.
    # Their answer grammar must wait for the reasoning delimiter nonetheless.
    if reasoning_parser in ["deepseek-r1", "qwen3-thinking", "gpt-oss", "minimax"]:
        return True
    if reasoning_parser == "deepseek-v4":
        chat_template_kwargs = request.chat_template_kwargs or {}
        if "thinking" in chat_template_kwargs:
            return chat_template_kwargs["thinking"] is True
        if "enable_thinking" in chat_template_kwargs:
            return chat_template_kwargs["enable_thinking"] is True
        if request.reasoning_effort is not None:
            return request.reasoning_effort != "none"
        return True
    if not tokenizer_supports_force_thinking():
        return False
    if reasoning_parser == "deepseek-v3":
        return request.chat_template_kwargs is not None and request.chat_template_kwargs.get("thinking") is True
    if reasoning_parser in ["qwen3", "glm45", "nano_v3", "interns1", "gemma4"]:
        # qwen3, glm45, nano_v3, interns1, and gemma4 are reasoning by default;
        return not request.chat_template_kwargs or request.chat_template_kwargs.get("enable_thinking", True) is True
    return True  # default


def _get_guided_reasoning_end(request: ChatCompletionRequest, tokenizer) -> List[int]:
    """Use the same thinking mode as the chat template for grammar activation."""
    if not _is_force_thinking_mode(request):
        return []
    parser_name = get_env_start_args().reasoning_parser
    detector = ReasoningParser.DetectorMap[parser_name.lower()]()
    token_ids = tokenizer.encode(detector.grammar_start_token, add_special_tokens=False)
    return token_ids


def _process_reasoning_stream(
    index: int,
    delta: str,
    reasoning_parser_dict: Dict[int, ReasoningParser],
    metadata: Dict[str, Any],
    request: ChatCompletionRequest,
) -> tuple[Optional[str], str]:
    """Process reasoning content and update its token usage."""
    if index not in reasoning_parser_dict:
        reasoning_parser_dict[index] = ReasoningParser(
            get_env_start_args().reasoning_parser,
            request.stream_reasoning,
            _is_force_thinking_mode(request),
        )
    parser = reasoning_parser_dict[index]
    token_id = metadata.get("id")
    if token_id is not None:
        parser.update_reasoning_token_count(int(token_id), delta)
    parse_token_id = int(token_id) if token_id is not None else None
    return parser.parse_stream_chunk(delta, token_id=parse_token_id)


def _process_tools_stream(
    index: int,
    delta: str,
    parser_dict: Dict,
    request: ChatCompletionRequest,
    *,
    ordered=False,
    token_id=None,
    starts_in_tool_calls=False,
    text_only=False,
):
    from .api_http import g_objs

    if index not in parser_dict:
        # 为 tool_call_parser 提供默认值
        tool_parser = getattr(g_objs.args, "tool_call_parser", None) or "llama3"
        parser_dict[index] = FunctionCallParser(
            tools=request.tools,
            tool_call_parser=tool_parser,
            starts_in_tool_calls=starts_in_tool_calls,
            # Keep progressive arguments for callers that supply text-only canonical
            # chunks. Token-aware calls use the recovery parser and emit valid JSON.
            incremental_arguments=text_only and delta.lstrip().startswith("<｜DSML｜ calls>"),
        )
    parser = parser_dict[index]

    if ordered:
        result = parser.parse_stream_result(delta, token_id=token_id)
        if (
            delta
            and isinstance(parser.detector, DeepSeekV41Detector)
            and parser.detector.current_tool_name_sent
            and not result.calls
            and not result.normal_text
        ):
            # Preserve the existing SSE keepalive behavior while the recovery
            # parser buffers arguments until the invocation can be finalized.
            return [ToolCallItem(tool_index=parser.detector.current_tool_id, parameters="")]
        return result.events if result.events is not None else [result.normal_text, *result.calls]
    return parser.parse_stream_chunk(delta, token_id=token_id)


def _split_tool_argument_delta(arguments: Optional[str]) -> List[str]:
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


def _build_multimodal_params(request: ChatCompletionRequest) -> MultimodalParams:
    """Build LightLLM multimodal inputs from chat content parts."""
    multimodal_params_dict = {"images": [], "audios": []}
    for message in request.messages:
        if isinstance(message.content, list):
            texts = []
            for content in message.content:
                if content.type == "text" and content.text:
                    texts.append(content.text)
                elif content.type == "image_url" and content.image_url is not None:
                    img = content.image_url.url
                    if img.startswith("http://") or img.startswith("https://"):
                        multimodal_params_dict["images"].append({"type": "url", "data": img})
                    elif img.startswith("data:image"):
                        # "data:image/jpeg;base64,{base64_image}"
                        data_str = img.split(";", 1)[1]
                        if data_str.startswith("base64,"):
                            data = data_str[7:]
                            multimodal_params_dict["images"].append({"type": "base64", "data": data})
                        else:
                            raise ValueError("Unrecognized image input.")
                    elif img.startswith("file://"):
                        # Local file path with file:// prefix
                        file_path = img[7:]  # Remove "file://" prefix
                        with open(file_path, "rb") as f:
                            multimodal_params_dict["images"].append(
                                {"type": "base64", "data": base64.b64encode(f.read()).decode("utf-8")}
                            )
                    else:
                        raise ValueError(
                            "Unrecognized image input. Supports local path, http url, base64, and PIL.Image."
                        )
                elif content.type == "audio_url" and content.audio_url is not None:
                    audio = content.audio_url.url
                    if audio.startswith("http://") or audio.startswith("https://"):
                        multimodal_params_dict["audios"].append({"type": "url", "data": audio})
                    elif audio.startswith("data:audio"):
                        data_str = audio.split(";", 1)[1]
                        if data_str.startswith("base64,"):
                            data = data_str[7:]
                            multimodal_params_dict["audios"].append({"type": "base64", "data": data})
                        else:
                            raise ValueError("Unrecognized audio input.")
                    else:
                        raise ValueError("Unrecognized audio input. Supports local path, http url, base64.")

    return MultimodalParams(**multimodal_params_dict)


def _select_chat_template_tools(request: ChatCompletionRequest) -> Optional[List[dict]]:
    """Select the tool schemas exposed to the model's chat template."""
    tools = None
    if request.tools and request.tool_choice != "none":
        # request.skip_special_tokens = False
        # exclude_none=True so optional default-None fields (e.g. ``response``)
        # don't surface in the chat-template render — Function.model_dump()
        # otherwise emits {"response": None}, which chat.jinja's
        # render_extra_keys turns into ``<response>null</response>`` and adds
        # ~7 tokens per tool, drifting prompts away from other engines/clients
        # that pass tools without that field.
        if not isinstance(request.tool_choice, str):
            tools = [
                item.function.model_dump(exclude_none=True)
                for item in request.tools
                if item.function.name == request.tool_choice.function.name
            ]
        else:
            tools = [item.function.model_dump(exclude_none=True) for item in request.tools]

    return tools


def _get_dsml_ban_token_id(tool_parser: str) -> Optional[int]:
    if tool_parser not in DSML_TOOL_CALL_PARSERS or not is_ban_dsml_without_tools_enabled():
        return None
    try:
        from lightllm.utils.config_utils import get_token_id

        dsml_id = get_token_id("｜DSML｜")
        think_end_id = get_token_id("</think>")
    except Exception:
        return None
    if dsml_id is None or dsml_id < 0 or dsml_id == think_end_id:
        return None
    return int(dsml_id)


async def chat_completions_impl(
    request: ChatCompletionRequest,
    raw_request: Request,
    *,
    preserve_abort: bool = False,
    include_initial_usage: bool = False,
) -> Response:
    from .api_http import g_objs

    if request.logit_bias is not None:
        return create_error_response(
            HTTPStatus.BAD_REQUEST,
            "The logit_bias parameter is not currently supported",
        )

    if request.function_call != "none":
        return create_error_response(HTTPStatus.BAD_REQUEST, "The function call feature is not supported")

    created_time = int(time.time())
    multimodal_params = _build_multimodal_params(request)
    tools = _select_chat_template_tools(request)
    prompt = await build_prompt(request, tools)
    probe.remember(raw_request, "template")
    sampling_params_dict = {
        "do_sample": request.do_sample,
        "presence_penalty": request.presence_penalty,
        "frequency_penalty": request.frequency_penalty,
        "repetition_penalty": request.repetition_penalty,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "ignore_eos": request.ignore_eos,
        "n": request.n,
        "best_of": request.n,
        "add_special_tokens": False,
        "seed": request.seed,
        "include_stop_str_in_output": request.include_stop_str_in_output,
    }

    # Gemma-4's reasoning delimiters (<|channel>=100, <channel|>=101) are
    # special tokens. The default skip_special_tokens=True would drop them
    # from the decoded stream and the Gemma4Detector would be unable to
    # find the reasoning boundary. Mirrors vllm's
    # Gemma4ReasoningParser.adjust_request behaviour. Only applied when no
    # explicit value is supplied so callers can still opt back into the
    # default if they want.
    if get_env_start_args().reasoning_parser == "gemma4" and "skip_special_tokens" not in sampling_params_dict:
        sampling_params_dict["skip_special_tokens"] = False

    if request.max_completion_tokens is not None:
        sampling_params_dict["max_new_tokens"] = request.max_completion_tokens
    elif request.max_tokens is not None:
        sampling_params_dict["max_new_tokens"] = request.max_tokens
    if request.stop is not None:
        sampling_params_dict["stop_sequences"] = request.stop
        if get_env_start_args().reasoning_parser:
            # The prompt may already open reasoning; generated tokens may omit the opening marker.
            sampling_params_dict["_initial_reasoning_state"] = int(_is_force_thinking_mode(request))
            # Chat 接口提取 reasoning，按请求设置 stop 范围；通用 generate 接口不区分阶段。
            sampling_params_dict["stop_str_match_mode"] = (
                StopStrMatchMode.ALL_TEXT if is_stop_matching_in_reasoning_enabled() else StopStrMatchMode.CONTENT_ONLY
            )

    # Structured output handling
    if request.response_format:
        if request.response_format.type == "json_schema":
            obj = request.response_format.json_schema
            if obj:
                # guided_json takes str instead of dict obj
                sampling_params_dict["guided_json"] = json.dumps(obj.json_schema)
        elif request.response_format.type == "json_object":
            sampling_params_dict["guided_grammar"] = "json"

        if sampling_params_dict.get("guided_json") or sampling_params_dict.get("guided_grammar"):
            sampling_params_dict["guided_reasoning_end"] = _get_guided_reasoning_end(
                request, g_objs.httpserver_manager.tokenizer
            )

    tool_parser = getattr(g_objs.args, "tool_call_parser", None) or "llama3"
    has_active_tools = request.tool_choice != "none" and bool(request.tools)
    starts_in_tool_calls = (
        has_active_tools
        and tool_parser == "deepseekv41"
        and isinstance(prompt, str)
        and prompt.endswith("<｜DSML｜ calls>\n")
    )
    use_no_tools_dsml_guard = (
        not has_active_tools and tool_parser in DSML_TOOL_CALL_PARSERS and is_guard_dsml_without_tools_enabled()
    )
    if not has_active_tools:
        dsml_ban_token_id = _get_dsml_ban_token_id(tool_parser)
        if dsml_ban_token_id is not None:
            sampling_params_dict["logit_bias"] = {dsml_ban_token_id: -100.0}

    sampling_params = SamplingParams()
    sampling_params.init(tokenizer=g_objs.httpserver_manager.tokenizer, **sampling_params_dict)
    # Chat completions don't expose output-token logprobs. PD nodes use this
    # transport-only marker to avoid forwarding unused per-token metadata.
    sampling_params.return_output_logprobs = False
    await sampling_params.verify_cpu_async(g_objs.httpserver_manager.output_grammar_compiler)

    results_generator = g_objs.httpserver_manager.generate(
        prompt, sampling_params, multimodal_params, request=raw_request
    )

    # Non-streaming case
    if not request.stream:
        reasoning_parser = None if starts_in_tool_calls else get_env_start_args().reasoning_parser
        request_enable_reasoning = _is_force_thinking_mode(request) if reasoning_parser else False
        final_output_dict = collections.defaultdict(list)
        count_output_tokens_dict = collections.defaultdict(lambda: 0)
        finish_reason_dict = {}
        stop_reason_dict = {}
        prompt_tokens_dict = {}
        prompt_cache_len_dict = {}
        completion_tokens = 0
        reasoning_parser_dict: Dict[int, ReasoningParser] = {}
        async for sub_req_id, request_output, metadata, finish_status in results_generator:
            finish_status = _convert_openai_finish_status(finish_status, sub_req_id, preserve_abort=preserve_abort)
            from .httpserver.req_id_generator_server import convert_sub_id_to_group_id

            group_request_id = convert_sub_id_to_group_id(sub_req_id)
            count_output_tokens_dict[sub_req_id] += 1
            final_output_dict[sub_req_id].append(request_output)
            if reasoning_parser:
                parser = reasoning_parser_dict.get(sub_req_id)
                if parser is None:
                    parser = ReasoningParser(
                        reasoning_parser,
                        stream_reasoning=False,
                        force_reasoning=request_enable_reasoning,
                    )
                    reasoning_parser_dict[sub_req_id] = parser
                token_id = metadata.get("id")
                if token_id is not None:
                    parser.update_reasoning_token_count(int(token_id), request_output)
            if finish_status.is_finished():
                finish_reason_dict[sub_req_id] = finish_status.get_finish_reason()
                if (stop_sequence := metadata.get("stop_sequence")) is not None:
                    stop_reason_dict[sub_req_id] = stop_sequence
                prompt_tokens_dict[sub_req_id] = metadata["prompt_tokens"]
                prompt_cache_len_dict[sub_req_id] = metadata.get("prompt_cache_len", 0)
        if len(finish_reason_dict) < request.n:
            raise GenerationError("Generation ended without a finish status")
        choices = []
        sub_ids = list(final_output_dict.keys())[: request.n]
        prompt_tokens = prompt_tokens_dict[sub_ids[0]]
        completion_tokens = sum(count_output_tokens_dict[sub_req_id] for sub_req_id in sub_ids)
        cached_tokens = prompt_cache_len_dict.get(sub_ids[0], 0)

        for i in range(request.n):
            sub_req_id = sub_ids[i]
            finish_reason = finish_reason_dict[sub_req_id]
            text = "".join(final_output_dict[sub_req_id])

            # Handle reasoning content
            reasoning_text = None
            if reasoning_parser:
                try:
                    parser = reasoning_parser_dict[sub_req_id]
                    reasoning_text, text = parser.parse_non_stream(text)
                except Exception as e:
                    logger.error(f"Reasoning parsing error: {e}")
                    return create_error_response(
                        HTTPStatus.BAD_REQUEST,
                        "Failed to parse fc related info to json format!",
                    )
                if not request.separate_reasoning:
                    text = (reasoning_text or "") + (text or "")
                    reasoning_text = None

            if use_no_tools_dsml_guard:
                text = NoToolsDsmlLeakGuard().strip_text(text)

            # Handle tool_calls parsing
            tool_calls = None
            tools = request.tools
            if has_active_tools and (tool_parser == "deepseekv41" or any(i in text for i in TOOLS_TAG_LIST)):
                try:
                    # 为 tool_call_parser 提供默认值
                    tool_parser = getattr(g_objs.args, "tool_call_parser", None) or "llama3"
                    parser = FunctionCallParser(tools, tool_parser)
                    tool_text = text
                    if starts_in_tool_calls and not parser.has_tool_call(tool_text):
                        tool_text = "<｜DSML｜ calls>\n" + tool_text
                    text, call_info_list = parser.parse_non_stream(tool_text)
                    if starts_in_tool_calls and not call_info_list:
                        text = text.removeprefix("<｜DSML｜ calls>\n")
                    tool_calls = [] if call_info_list else None
                    history_tool_calls_cnt = _get_history_tool_calls_cnt(request)
                    for call_info in call_info_list:
                        tool_id = _process_tool_call_id(tool_parser, call_info, history_tool_calls_cnt)
                        tool_calls.append(
                            ToolCall(
                                id=tool_id,
                                index=getattr(call_info, "tool_index", None),
                                type="function",
                                function=FunctionResponse(name=call_info.name, arguments=call_info.parameters),
                            )
                        )
                except GenerationError:
                    raise
                except Exception as e:
                    logger.error(f"Exception: {e}")
                    return create_error_response(
                        HTTPStatus.BAD_REQUEST,
                        "Failed to parse fc related info to json format!",
                    )
            if tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"
            chat_message = ChatMessage(
                role="assistant",
                content=text if text else "",
                tool_calls=tool_calls,
                reasoning=reasoning_text if reasoning_text else "",
            )
            choice = ChatCompletionResponseChoice(
                index=i,
                message=chat_message,
                finish_reason=finish_reason,
                stop_reason=stop_reason_dict.get(sub_req_id),
            )
            choices.append(choice)
        completion_tokens_details = None
        if reasoning_parser:
            reasoning_tokens = sum(reasoning_parser_dict[sub_req_id].reasoning_tokens for sub_req_id in sub_ids)
            completion_tokens_details = CompletionTokensDetails(reasoning_tokens=reasoning_tokens)
        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
            completion_tokens_details=completion_tokens_details,
        )
        resp = ChatCompletionResponse(
            id=group_request_id, created=created_time, model=request.model, choices=choices, usage=usage
        )
        return resp

    parser_dict = {}
    reasoning_parser_dict = {}

    # Pre-generate a UUID-style request ID (matching the 36888 service format)
    chat_completion_id = f"chatcmpl-{uuid.uuid4().hex}"

    # Common null fields to include in every streamed choice chunk
    _choice_nulls = ("logprobs", "token_ids", "finish_reason")
    _first_choice_nulls = ("logprobs", "finish_reason")
    _final_choice_nulls = ("logprobs", "token_ids", "stop_reason")
    _first_resp_nulls = ("prompt_token_ids",)

    def make_chat_sse_chunk(
        choice_index, delta, choice_nulls=(), response_nulls=(), finish_reason=None, stop_reason=None, usage=None
    ):
        payload = _serialize_chat_sse_chunk(
            chat_completion_id,
            created_time,
            request.model,
            choice_index,
            delta,
            choice_nulls,
            response_nulls,
            finish_reason,
            stop_reason,
            usage,
        )
        return f"data: {payload}\n\n"

    pending_sse_chunks = []
    pending_sse_chars = 0

    def append_sse_chunk(chunk):
        nonlocal pending_sse_chars
        pending_sse_chunks.append(chunk)
        pending_sse_chars += len(chunk)

    def pending_sse_limit_reached():
        return len(pending_sse_chunks) >= 32 or pending_sse_chars >= 64 * 1024

    def pop_sse_chunk():
        nonlocal pending_sse_chars
        chunk_count = 0
        chunk_chars = 0
        for pending_chunk in pending_sse_chunks:
            if chunk_count and (chunk_count >= 32 or chunk_chars + len(pending_chunk) > 64 * 1024):
                break
            chunk_count += 1
            chunk_chars += len(pending_chunk)

        chunk = "".join(pending_sse_chunks[:chunk_count])
        del pending_sse_chunks[:chunk_count]
        pending_sse_chars -= chunk_chars
        return chunk

    # Streaming case
    async def stream_results_inner() -> AsyncGenerator[bytes, None]:
        has_emitted_tool_calls: Dict[int, bool] = collections.defaultdict(bool)
        has_emitted_first_chunk: Dict[int, bool] = collections.defaultdict(bool)
        stream_tool_call_ids: Dict[Tuple[int, int], str] = {}
        dsml_guard_dict: Dict[int, NoToolsDsmlLeakGuard] = {}
        tool_arguments_seen = set()
        tool_parser = getattr(g_objs.args, "tool_call_parser", None) or "llama3"
        history_tool_calls_cnt = _get_history_tool_calls_cnt(request) if tool_parser == "kimi_k2" else 0
        from .httpserver.req_id_generator_server import convert_sub_id_to_group_id

        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        async for sub_req_id, request_output, metadata, finish_status in results_generator:
            # Check before the OpenAI compatibility mapping turns abort into stop.
            is_normal_stop = finish_status.status == FinishStatus.FINISHED_STOP
            finish_status = _convert_openai_finish_status(finish_status, sub_req_id, preserve_abort=preserve_abort)
            prompt_tokens = metadata["prompt_tokens"]
            cached_tokens = metadata.get("prompt_cache_len", 0)
            completion_tokens += 1
            group_request_id = convert_sub_id_to_group_id(sub_req_id)
            choice_index = sub_req_id - group_request_id
            pd_stream_batch_end = metadata.pop("_pd_stream_batch_end", True)

            delta = request_output
            current_finish_reason = finish_status.get_finish_reason()
            if current_finish_reason == "error" and completion_tokens == 1:
                raise GenerationError("Generation failed before producing output")

            # Emit the initial role-only chunk once per choice, as required by the
            # OpenAI SSE spec: role appears only in the first delta with content="".
            if not has_emitted_first_chunk[choice_index]:
                has_emitted_first_chunk[choice_index] = True
                initial_usage = None
                if include_initial_usage:
                    initial_usage = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 0,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    }
                append_sse_chunk(
                    make_chat_sse_chunk(
                        choice_index,
                        {"role": "assistant", "content": ""},
                        _first_choice_nulls,
                        _first_resp_nulls,
                        usage=initial_usage,
                    )
                )

            # Handle reasoning content
            if get_env_start_args().reasoning_parser and not starts_in_tool_calls:
                reasoning_text, delta = _process_reasoning_stream(
                    choice_index, delta, reasoning_parser_dict, metadata, request
                )
                if current_finish_reason is not None:
                    # Release partial delimiter text before routing this final
                    # delta or emitting a chunk that already contains finish_reason.
                    flush_reasoning, flush_text = reasoning_parser_dict[choice_index].flush()
                    reasoning_text = (reasoning_text or "") + (flush_reasoning or "")
                    delta = (delta or "") + (flush_text or "")
                if reasoning_text:
                    if request.separate_reasoning:
                        append_sse_chunk(
                            make_chat_sse_chunk(choice_index, {"reasoning": reasoning_text}, _choice_nulls)
                        )
                    else:
                        delta = reasoning_text + (delta or "")

            if has_active_tools:
                # Token IDs describe only the original generated piece. When the
                # reasoning parser joins buffered fragments, feed it as text.
                delta = delta or ""
                token_id = metadata.get("id") if delta == request_output else None
                if token_id is not None:
                    token_id = int(token_id)
                if "｜DSML｜" in delta and delta != "｜DSML｜":
                    token_id = None
                events = _process_tools_stream(
                    index=choice_index,
                    delta=delta,
                    parser_dict=parser_dict,
                    request=request,
                    ordered=True,
                    token_id=token_id,
                    starts_in_tool_calls=starts_in_tool_calls,
                    text_only=metadata.get("id") is None,
                )
                if is_normal_stop and tool_parser == "deepseekv41":
                    tail = parser_dict[choice_index].flush_result()
                    events.extend(tail.events if tail.events is not None else [*tail.calls, tail.normal_text])
                for call_item in events:
                    if isinstance(call_item, str):
                        if call_item and (call_item.strip() or not has_emitted_tool_calls[sub_req_id]):
                            append_sse_chunk(make_chat_sse_chunk(choice_index, {"content": call_item}, _choice_nulls))
                        continue
                    has_emitted_tool_calls[sub_req_id] = True
                    # transform call_item -> FunctionResponse + ToolCall
                    # DSML detectors already emit complete argument deltas, including
                    # when the tool head and arguments arrive in the final chunk.
                    if current_finish_reason == "stop" and tool_parser not in (
                        "deepseekv32",
                        "deepseekv4",
                        "deepseekv41",
                    ):
                        det = parser_dict[choice_index].detector
                        ti = call_item.tool_index
                        if ti >= 0 and ti < len(det.prev_tool_call_arr) and ti < len(det.streamed_args_for_tool):
                            latest_delta_len = 0
                            if isinstance(call_item.parameters, str):
                                latest_delta_len = len(call_item.parameters)

                            expected_call = json.dumps(
                                det.prev_tool_call_arr[ti].get("arguments", {}),
                                ensure_ascii=False,
                            )
                            actual_call = det.streamed_args_for_tool[ti]
                            if latest_delta_len > 0:
                                actual_call = actual_call[:-latest_delta_len]
                            remaining_call = expected_call.replace(actual_call, "", 1)
                            call_item.parameters = remaining_call

                    stream_index = getattr(call_item, "tool_index", None)
                    id_key = (choice_index, stream_index)
                    if call_item.parameters:
                        tool_arguments_seen.add(id_key)
                    if call_item.name:
                        if id_key not in stream_tool_call_ids:
                            stream_tool_call_ids[id_key] = _process_tool_call_id(
                                tool_parser, call_item, history_tool_calls_cnt
                            )
                        tool_call_id = stream_tool_call_ids[id_key]
                        function_name = call_item.name
                    else:
                        tool_call_id = stream_tool_call_ids.get(id_key)
                        function_name = None

                    is_tool_head = call_item.name is not None

                    if is_tool_head and call_item.parameters:
                        head_tool_call = ToolCall(
                            id=tool_call_id,
                            index=stream_index,
                            type="function",
                            function=FunctionResponse(
                                name=function_name,
                                arguments="",
                            ),
                        )
                        head_choice = ChatCompletionStreamResponseChoice(
                            index=choice_index,
                            delta=DeltaMessage(tool_calls=[head_tool_call]),
                            finish_reason=None,
                        )
                        head_chunk = ChatCompletionStreamResponse(
                            id=chat_completion_id,
                            created=created_time,
                            choices=[head_choice],
                            model=request.model,
                        )
                        append_sse_chunk(f"data: {_serialize_sse_chunk(head_chunk, _choice_nulls)}\n\n")

                        for arg_delta in _split_tool_argument_delta(call_item.parameters):
                            arg_tool_call = ToolCall(
                                index=stream_index,
                                function=FunctionResponse(arguments=arg_delta),
                            )
                            arg_choice = ChatCompletionStreamResponseChoice(
                                index=choice_index,
                                delta=DeltaMessage(tool_calls=[arg_tool_call]),
                                finish_reason=None,
                            )
                            arg_chunk = ChatCompletionStreamResponse(
                                id=chat_completion_id,
                                created=created_time,
                                choices=[arg_choice],
                                model=request.model,
                            )
                            append_sse_chunk(f"data: {_serialize_sse_chunk(arg_chunk, _choice_nulls)}\n\n")
                    else:
                        tool_call = ToolCall(
                            id=tool_call_id if is_tool_head else None,
                            index=stream_index,
                            type="function" if is_tool_head else None,
                            function=FunctionResponse(
                                name=function_name,
                                arguments=(
                                    (call_item.parameters if call_item.parameters is not None else "")
                                    if is_tool_head
                                    else call_item.parameters
                                ),
                            ),
                        )
                        choice_data = ChatCompletionStreamResponseChoice(
                            index=choice_index,
                            delta=DeltaMessage(tool_calls=[tool_call]),
                            finish_reason=None,
                        )
                        chunk = ChatCompletionStreamResponse(
                            id=chat_completion_id,
                            created=created_time,
                            choices=[choice_data],
                            model=request.model,
                        )
                        append_sse_chunk(f"data: {_serialize_sse_chunk(chunk, _choice_nulls)}\n\n")
            else:
                if use_no_tools_dsml_guard:
                    guard = dsml_guard_dict.get(choice_index)
                    if guard is None:
                        guard = dsml_guard_dict[choice_index] = NoToolsDsmlLeakGuard()
                    delta = guard.feed(delta or "")
                    if current_finish_reason is not None:
                        delta += guard.flush()
                if delta:
                    # If this is the final token, merge content with finish_reason
                    if current_finish_reason is not None:
                        if has_emitted_tool_calls[sub_req_id] and current_finish_reason == "stop":
                            current_finish_reason = "tool_calls"
                        append_sse_chunk(
                            make_chat_sse_chunk(
                                choice_index,
                                {"content": delta},
                                _final_choice_nulls,
                                finish_reason=current_finish_reason,
                                stop_reason=metadata.get("stop_sequence"),
                            )
                        )
                        if pd_stream_batch_end:
                            while pending_sse_chunks:
                                yield pop_sse_chunk()
                        else:
                            while pending_sse_limit_reached():
                                yield pop_sse_chunk()
                        # Skip the separate final-chunk logic below
                        continue
                    else:
                        append_sse_chunk(make_chat_sse_chunk(choice_index, {"content": delta}, _choice_nulls))

            # Emit a per-choice final chunk with finish_reason (for tool_calls path
            # or when no delta was emitted alongside finish_reason).
            if current_finish_reason is not None:
                if is_normal_stop and has_active_tools:
                    for choice, index in stream_tool_call_ids:
                        if choice != choice_index or (choice, index) in tool_arguments_seen:
                            continue
                        missing_args = ToolCall(index=index, function=FunctionResponse(arguments="{}"))
                        choice_data = ChatCompletionStreamResponseChoice(
                            index=choice_index, delta=DeltaMessage(tool_calls=[missing_args]), finish_reason=None
                        )
                        chunk = ChatCompletionStreamResponse(
                            id=chat_completion_id, created=created_time, choices=[choice_data], model=request.model
                        )
                        append_sse_chunk(f"data: {_serialize_sse_chunk(chunk, _choice_nulls)}\n\n")
                if has_emitted_tool_calls[sub_req_id] and current_finish_reason == "stop" and is_normal_stop:
                    current_finish_reason = "tool_calls"
                append_sse_chunk(
                    make_chat_sse_chunk(
                        choice_index,
                        {},
                        _final_choice_nulls,
                        finish_reason=current_finish_reason,
                        stop_reason=metadata.get("stop_sequence"),
                    )
                )

            if pd_stream_batch_end:
                while pending_sse_chunks:
                    yield pop_sse_chunk()
            else:
                while pending_sse_limit_reached():
                    yield pop_sse_chunk()

        while pending_sse_chunks:
            yield pop_sse_chunk()

        reasoning_parser = get_env_start_args().reasoning_parser
        completion_tokens_details = None
        if reasoning_parser:
            reasoning_tokens = sum(parser.reasoning_tokens for parser in reasoning_parser_dict.values())
            completion_tokens_details = CompletionTokensDetails(reasoning_tokens=reasoning_tokens)
        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
            completion_tokens_details=completion_tokens_details,
        )
        usage_chunk = ChatCompletionStreamResponse(
            id=chat_completion_id,
            created=created_time,
            choices=[],  # Empty choices array as per OpenAI spec
            model=request.model,
            usage=usage,
        )
        yield f"data: {json.dumps(usage_chunk.model_dump(exclude_none=True), ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n".encode("utf-8")

    async def stream_results() -> AsyncGenerator[bytes, None]:
        async with aclosing(results_generator), aclosing(stream_results_inner()) as inner:
            try:
                async for chunk in inner:
                    yield chunk
            except ClientDisconnected:
                raise
            except Exception:
                while pending_sse_chunks:
                    yield pop_sse_chunk()
                raise

    background_tasks = BackgroundTasks()
    return CustomStreamingResponse(
        _safe_stream_wrapper(stream_results()), media_type="text/event-stream", background=background_tasks
    )


async def completions_impl(request: CompletionRequest, raw_request: Request) -> Response:
    from .api_http import g_objs

    if request.logit_bias is not None:
        return create_error_response(
            HTTPStatus.BAD_REQUEST,
            "The logit_bias parameter is not currently supported",
        )

    created_time = int(time.time())

    # Parse and normalize prompts
    prompts = []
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
    sampling_params_dict = {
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
    sampling_params.return_output_logprobs = request.logprobs is not None
    await sampling_params.verify_cpu_async(g_objs.httpserver_manager.output_grammar_compiler)

    # v1/completions does not support multimodal inputs, so we use an empty MultimodalParams
    multimodal_params = MultimodalParams()

    return await _process_prompts_completion(
        prompts, sampling_params, multimodal_params, raw_request, request, created_time
    )


async def _process_prompts_completion(
    prompts: Union[List[str], List[List[int]]],
    sampling_params: SamplingParams,
    multimodal_params: MultimodalParams,
    raw_request: Request,
    request: CompletionRequest,
    created_time: int,
) -> Response:
    from .api_http import g_objs
    import asyncio

    if request.stream:
        if len(prompts) > 1:
            return create_error_response(
                HTTPStatus.BAD_REQUEST,
                "Streaming is not supported for batch requests",
            )

        return await _handle_streaming_completion(
            prompts[0], sampling_params, multimodal_params, raw_request, request, created_time
        )

    async def process_single_prompt(prompt: Union[str, List[int]]):
        # 各 prompt 会并发调用 generate，后者会原地写入 group_request_id，
        # 并按各自的 prompt 长度调整 max_new_tokens；共用参数会导致请求 ID 相互覆盖，
        # 或使较长 prompt 缩减后的生成长度影响其他 prompt。
        # SamplingParams 是 ctypes.Structure，包含嵌套结构和数组；这里通过 from_buffer_copy
        # 深拷贝整个结构体缓冲区，确保每个 prompt 的参数（含嵌套字段）拥有独立内存，
        # 避免仅复制引用或创建共享缓冲区视图时，原地修改仍影响其他请求。
        individual_sampling_params = SamplingParams.from_buffer_copy(sampling_params)

        # Convert token array to string for _collect_generation_results
        prompt_str = prompt
        if isinstance(prompt, list):
            prompt_str = g_objs.httpserver_manager.tokenizer.decode(prompt, skip_special_tokens=False)

        generator = g_objs.httpserver_manager.generate(
            prompt, individual_sampling_params, multimodal_params, request=raw_request
        )

        return await _collect_generation_results(generator, request, prompt_str)

    tasks = [asyncio.create_task(process_single_prompt(prompt)) for prompt in prompts]

    results_by_prompt = await asyncio.gather(*tasks)
    return _build_completion_response(results_by_prompt, request, created_time, len(prompts) > 1)


async def _handle_streaming_completion(
    prompt: Union[str, List[int]],
    sampling_params: SamplingParams,
    multimodal_params: MultimodalParams,
    raw_request: Request,
    request: CompletionRequest,
    created_time: int,
) -> Response:
    from .api_http import g_objs

    results_generator = g_objs.httpserver_manager.generate(
        prompt, sampling_params, multimodal_params, request=raw_request
    )

    async def stream_results() -> AsyncGenerator[bytes, None]:
        from .httpserver.req_id_generator_server import convert_sub_id_to_group_id

        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0

        pending_choices = {}
        pending_tokens = 0
        pending_chars = 0
        emitted_choices = set()

        def pop_pending_chunk():
            nonlocal pending_tokens, pending_chars
            stream_resp = {
                "id": str(group_request_id),
                "object": "text_completion",
                "created": created_time,
                "model": request.model,
                "choices": list(pending_choices.values()),
                "usage": None,
            }
            pending_choices.clear()
            pending_tokens = 0
            pending_chars = 0
            return f"data: {json.dumps(stream_resp, ensure_ascii=False)}\n\n"

        try:
            async for sub_req_id, request_output, metadata, finish_status in results_generator:
                finish_status = _convert_openai_finish_status(finish_status, sub_req_id)
                group_request_id = convert_sub_id_to_group_id(sub_req_id)
                choice_index = sub_req_id - group_request_id
                prompt_tokens = metadata["prompt_tokens"]
                cached_tokens = metadata.get("prompt_cache_len", 0)
                completion_tokens += 1
                current_finish_reason = None
                if finish_status.is_finished():
                    current_finish_reason = finish_status.get_finish_reason()

                output_text = request_output
                if request.echo and metadata.get("is_first_token", False):
                    prompt_str = prompt
                    if isinstance(prompt, list):
                        prompt_str = g_objs.httpserver_manager.tokenizer.decode(prompt, skip_special_tokens=False)
                    output_text = prompt_str + output_text

                if choice_index not in pending_choices:
                    pending_choices[choice_index] = {
                        "text": output_text,
                        "index": int(choice_index),
                        "logprobs": None if request.logprobs is None else {},
                        "finish_reason": current_finish_reason,
                    }
                else:
                    choice = pending_choices[choice_index]
                    choice["text"] += output_text
                    choice["finish_reason"] = current_finish_reason
                pending_tokens += 1
                pending_chars += len(output_text)
                is_first_chunk = choice_index not in emitted_choices
                emitted_choices.add(choice_index)
                if (
                    is_first_chunk
                    or metadata.pop("_pd_stream_batch_end", True)
                    or current_finish_reason is not None
                    or pending_tokens >= 32
                    or pending_chars >= 64 * 1024
                ):
                    yield pop_pending_chunk()

        except Exception:
            if pending_choices:
                yield pop_pending_chunk()
            raise

        if pending_choices:
            yield pop_pending_chunk()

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

    background_tasks = BackgroundTasks()
    return CustomStreamingResponse(
        _safe_stream_wrapper(stream_results()), media_type="text/event-stream", background=background_tasks
    )


async def _collect_generation_results(generator, request: CompletionRequest, prompt: str):
    final_outputs = collections.defaultdict(list)
    output_token_counts = collections.defaultdict(int)
    finish_reasons = {}
    prompt_tokens = {}
    prompt_cache_lens = {}
    token_infos = collections.defaultdict(list)
    prompt_logprobs = {}
    prompt_token_ids = {}

    async for sub_req_id, request_output, metadata, finish_status in generator:
        finish_status = _convert_openai_finish_status(finish_status, sub_req_id)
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

    results = []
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
    results_by_prompt: List[List[Dict]], request: CompletionRequest, created_time: int, is_batch: bool
):
    from .api_http import g_objs

    choices = []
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

            logprobs_data = _build_logprobs_data(result, request, g_objs.httpserver_manager.tokenizer)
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

    if is_batch:
        group_request_id = f"cmpl-batch-{uuid.uuid4().hex[:8]}"
    else:
        group_request_id = f"cmpl-{uuid.uuid4().hex[:8]}"

    return CompletionResponse(
        id=group_request_id, created=created_time, model=request.model, choices=choices, usage=usage
    )


def _build_logprobs_data(result: Dict, request: CompletionRequest, tokenizer) -> Dict:
    if request.logprobs is None:
        return None

    all_tokens = []
    all_token_logprobs = []
    all_text_offsets = []
    offset = 0

    def add_tokens_to_logprobs(token_ids=None, token_infos=None, logprob_map=None):
        def add_single_token(token_text: str, logprob: float):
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
        logprob_map = {}
        for current_token_id, logprobs_dict in prompt_logprobs:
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

    top_logprobs_list = []
    for i, (token, logprob) in enumerate(zip(all_tokens, all_token_logprobs)):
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


def _convert_openai_finish_status(finish_status, sub_req_id, *, preserve_abort=False):
    if finish_status.status == FinishStatus.FINISHED_ABORTED and not preserve_abort:
        # 普通 Chat/Completions 保持既有行为；Responses 内部保留 abort 以报告生成失败。
        logger.info(f"OpenAI maps finish_reason=abort to stop for compatibility, sub_req_id={sub_req_id}")
        return FinishStatus(FinishStatus.FINISHED_STOP)
    return finish_status
