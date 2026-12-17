import asyncio
import collections
import time
import uvloop
import requests
import os
from io import BytesIO
import pickle
import uuid

from lightllm.server.reasoning_parser import ReasoningParser

from .chat_logprob_buffer import ChatLogprobBuffer
from .function_call_parser import (
    DSML_TOOL_CALL_PARSERS,
    TOOLS_TAG_LIST,
    FunctionCallParser,
    NoToolsDsmlLeakGuard,
    ToolCallItem,
    is_ban_dsml_without_tools_enabled,
    is_guard_dsml_without_tools_enabled,
)
from .build_prompt import build_prompt, init_tokenizer

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
import ujson as json

try:
    import orjson as _orjson
except ImportError:
    _orjson = None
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
from .multimodal_params import MultimodalParams, resolve_allowed_local_media_path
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
from .api_stream_obj import CustomStreamingResponse, aclose_if_possible, close_on_exit
from .api_models import (
    ChatCompletionRequest,
    CompletionRequest,
    CompletionResponse,
    CompletionChoice,
    CompletionLogprobs,
    CompletionStreamResponse,
    CompletionStreamChoice,
    FunctionResponse,
    ToolCall,
    UsageInfo,
    PromptTokensDetails,
    CompletionTokensDetails,
    ChatMessage,
    ChatCompletionResponseChoice,
    ChatCompletionResponse,
    ChatLogprobs,
    DeltaMessage,
    ChatCompletionStreamResponse,
    ChatCompletionStreamResponseChoice,
)

logger = init_logger(__name__)


def _dumps_json_bytes(obj: Any) -> bytes:
    if _orjson is not None:
        return _orjson.dumps(obj)
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _dumps_json_str(obj: Any) -> str:
    if _orjson is not None:
        return _orjson.dumps(obj).decode("utf-8")
    return json.dumps(obj, ensure_ascii=False)


def _has_stream_response_started(first_chunk_sent: bool) -> bool:
    if first_chunk_sent:
        return True
    try:
        return bool(get_env_start_args().disable_delay_response_start)
    except KeyError:
        return False


async def _safe_stream_wrapper(stream_generator):
    """Convert generation errors to SSE events after the response has started."""
    first_chunk_sent = False
    try:
        async for item in stream_generator:
            first_chunk_sent = True
            yield item
    except InvalidRequestError as e:
        if not _has_stream_response_started(first_chunk_sent):
            raise
        error_data = json.dumps({"error": {"message": str(e), "type": "invalid_request_error"}}, ensure_ascii=False)
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except ValueError as e:
        if not _has_stream_response_started(first_chunk_sent):
            # Request setup is lazy for streaming responses, so validation
            # errors raised here bypass the endpoint's normal ValueError
            # handler. Convert them to the dedicated request-error type so
            # the application-level handler returns HTTP 400.
            raise InvalidRequestError(str(e)) from e
        error_data = json.dumps({"error": {"message": str(e), "type": "invalid_request_error"}}, ensure_ascii=False)
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except GenerationError as e:
        # Early-header mode starts the response before the first body chunk.
        if not _has_stream_response_started(first_chunk_sent):
            raise
        error_data = json.dumps(
            {"error": {"message": str(e), "type": "server_error", "code": "stream_error"}}, ensure_ascii=False
        )
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except ServerBusyError as e:
        logger.debug("Server busy detail: %s", e.message)
        if not _has_stream_response_started(first_chunk_sent):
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
    finally:
        await aclose_if_possible(stream_generator)


def _serialize_sse_chunk(chunk, choice_nulls=(), response_nulls=(), logprobs: Optional[Any] = None):
    """Serialize a streaming chunk, explicitly including specified null fields."""
    d = chunk.model_dump(exclude_none=True)
    if choice_nulls and d.get("choices"):
        for choice in d["choices"]:
            for field in choice_nulls:
                choice[field] = None
    for field in response_nulls:
        d[field] = None
    if logprobs is not None:
        d["choices"][0]["logprobs"] = logprobs
    return _dumps_json_str(d)


def _make_tool_call_dict(
    *,
    tool_call_id: Optional[str] = None,
    index: Optional[int] = None,
    call_type: Optional[str] = None,
    name: Optional[str] = None,
    arguments: Optional[str] = None,
) -> Dict[str, Any]:
    fn: Dict[str, Any] = {}
    if name is not None:
        fn["name"] = name
    if arguments is not None:
        fn["arguments"] = arguments
    tc: Dict[str, Any] = {}
    if tool_call_id is not None:
        tc["id"] = tool_call_id
    if index is not None:
        tc["index"] = index
    if call_type is not None:
        tc["type"] = call_type
    tc["function"] = fn
    return tc


def _build_chat_stream_chunk_dict(
    *,
    chat_completion_id: str,
    created_time: int,
    model: str,
    choice_index: int,
    delta: Dict[str, Any],
    finish_reason: Optional[str] = None,
    choice_nulls: Tuple[str, ...] = (),
    response_nulls: Tuple[str, ...] = (),
    logprobs: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a chat.completion.chunk dict directly without per-token Pydantic model_dump."""
    choice: Dict[str, Any] = {
        "index": choice_index,
        "delta": delta,
    }
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    for field in choice_nulls:
        choice[field] = None
    if logprobs is not None:
        choice["logprobs"] = logprobs
    d: Dict[str, Any] = {
        "id": chat_completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model,
        "choices": [choice],
    }
    for field in response_nulls:
        d[field] = None
    return d


async def _safe_structured_stream_wrapper(
    chunk_generator: AsyncGenerator[Dict[str, Any], None],
) -> AsyncGenerator[Dict[str, Any], None]:
    """Convert generation errors to structured error dicts after the first chunk."""
    first_chunk_sent = False
    try:
        async for chunk in chunk_generator:
            first_chunk_sent = True
            yield chunk
    except InvalidRequestError as e:
        if not _has_stream_response_started(first_chunk_sent):
            raise
        yield {"error": {"message": str(e), "type": "invalid_request_error"}}
    except ValueError as e:
        if not _has_stream_response_started(first_chunk_sent):
            raise InvalidRequestError(str(e)) from e
        yield {"error": {"message": str(e), "type": "invalid_request_error"}}
    except GenerationError as e:
        if not _has_stream_response_started(first_chunk_sent):
            raise
        yield {"error": {"message": str(e), "type": "server_error", "code": "stream_error"}}
    except ServerBusyError as e:
        logger.debug("Server busy detail: %s", e.message)
        if not _has_stream_response_started(first_chunk_sent):
            raise
        yield {"error": {"message": SERVER_BUSY_MESSAGE, "type": "server_error", "code": "stream_error"}}
    except ClientDisconnected as e:
        logger.warning(str(e))
        return
    finally:
        await aclose_if_possible(chunk_generator)


async def _format_structured_chunks_as_sse(
    chunk_generator: AsyncGenerator[Dict[str, Any], None],
) -> AsyncGenerator[bytes, None]:
    """Serialize structured chunk dicts directly to UTF-8 SSE frames."""
    try:
        async for chunk in chunk_generator:
            yield b"data: " + _dumps_json_bytes(chunk) + b"\n\n"
        yield b"data: [DONE]\n\n"
    finally:
        await aclose_if_possible(chunk_generator)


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
    if not tokenizer_supports_force_thinking():
        return False
    if reasoning_parser in ["deepseek-v3"]:
        return request.chat_template_kwargs is not None and request.chat_template_kwargs.get("thinking") is True
    if reasoning_parser in ["deepseek-v4"]:
        chat_template_kwargs = request.chat_template_kwargs or {}
        if "thinking" in chat_template_kwargs:
            return chat_template_kwargs["thinking"] is True
        if request.reasoning_effort is not None:
            return request.reasoning_effort != "none"
        return True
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
    return parser.parse_stream_chunk(delta, token_id=int(token_id) if token_id is not None else None)


def _process_tools_stream(
    index: int,
    delta: str,
    parser_dict: Dict,
    request: ChatCompletionRequest,
    token_id: Optional[int] = None,
    starts_in_tool_calls: bool = False,
):
    from .api_http import g_objs

    if index not in parser_dict:
        # 为 tool_call_parser 提供默认值
        tool_parser = getattr(g_objs.args, "tool_call_parser", None) or "llama3"
        parser_dict[index] = FunctionCallParser(
            tools=request.tools,
            tool_call_parser=tool_parser,
            starts_in_tool_calls=starts_in_tool_calls,
        )
    parser = parser_dict[index]

    # parse_increment => returns (normal_text, calls)
    normal_text, calls = parser.parse_stream_chunk(delta, token_id=token_id)
    return normal_text, calls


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
                        if not os.getenv("LIGHTLLM_ALLOWED_LOCAL_MEDIA_PATH", "").strip():
                            raise ValueError("Image input must be an HTTP(S) URL or a base64 image data URL.")
                        target_path = resolve_allowed_local_media_path(img[7:])
                        multimodal_params_dict["images"].append({"type": "file", "data": str(target_path)})
                    else:
                        raise ValueError("Image input must be an HTTP(S) URL or a base64 image data URL.")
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
                        raise ValueError("Audio input must be an HTTP(S) URL or a base64 audio data URL.")

    return MultimodalParams(**multimodal_params_dict)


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


async def chat_completions_impl(request: ChatCompletionRequest, raw_request: Request) -> Response:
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
        "output_top_logprobs": (request.top_logprobs or 0) if request.logprobs else -1,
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

    if request.thinking_token_budget is not None and request.thinking_token_budget >= 0:
        if get_env_start_args().disable_thinking_budget:
            return create_error_response(
                HTTPStatus.BAD_REQUEST, "thinking_token_budget is disabled by --disable_thinking_budget"
            )
        if not get_env_start_args().reasoning_parser:
            return create_error_response(HTTPStatus.BAD_REQUEST, "thinking_token_budget requires a reasoning parser")
        if get_env_start_args().reasoning_parser.lower() == "gpt-oss":
            return create_error_response(
                HTTPStatus.BAD_REQUEST, "thinking_token_budget is not supported by the gpt-oss reasoning parser"
            )
        reasoning_end = _get_guided_reasoning_end(request, g_objs.httpserver_manager.tokenizer)
        if reasoning_end:
            sampling_params_dict["guided_reasoning_end"] = reasoning_end
            sampling_params_dict["thinking_token_budget"] = request.thinking_token_budget

    tool_parser = getattr(g_objs.args, "tool_call_parser", None) or "llama3"
    has_active_tools = request.tool_choice != "none" and bool(request.tools)
    if not has_active_tools:
        dsml_ban_token_id = _get_dsml_ban_token_id(tool_parser)
        if dsml_ban_token_id is not None:
            sampling_params_dict["logit_bias"] = {dsml_ban_token_id: -100.0}

    sampling_params = SamplingParams()
    sampling_params.init(tokenizer=g_objs.httpserver_manager.tokenizer, **sampling_params_dict)
    await sampling_params.verify_cpu_async(g_objs.httpserver_manager.output_grammar_compiler)

    logprob_model_type = get_env_start_args().reasoning_parser
    logprob_force_reasoning = _is_force_thinking_mode(request) if logprob_model_type else False

    def _new_logprob_buffer() -> ChatLogprobBuffer:
        return ChatLogprobBuffer(
            tokenizer=g_objs.httpserver_manager.tokenizer,
            model_type=logprob_model_type,
            force_reasoning=logprob_force_reasoning,
            separate_reasoning=bool(request.separate_reasoning),
            tools=request.tools if request.tool_choice != "none" else None,
            tool_call_parser=getattr(g_objs.args, "tool_call_parser", None) or "llama3",
        )

    logprob_buffers = None
    if request.logprobs:
        # 构造函数会检查思维链和工具调用的分隔符能不能编成稳定的 token 序列，不合法就抛 ValueError。
        # defaultdict 要等第一条输出 token 才创建 buffer。流式响应那时已经返回，这个错误进不了接口的 400 处理。
        # 这里先构造一次，只为在返回前完成检查；这个对象随即丢掉，真正使用的仍是下面按子请求创建的 buffer。
        # generate 放在这次检查之后，参数不合法时请求不会进入推理。
        _new_logprob_buffer()
        logprob_buffers = collections.defaultdict(_new_logprob_buffer)

    sampling_params.skip_output_logprobs_metadata = True
    results_generator = g_objs.httpserver_manager.generate(
        prompt, sampling_params, multimodal_params, request=raw_request
    )

    # Non-streaming case
    if not request.stream:
        reasoning_parser = get_env_start_args().reasoning_parser
        request_enable_reasoning = _is_force_thinking_mode(request) if reasoning_parser else False
        final_output_dict = collections.defaultdict(list)
        count_output_tokens_dict = collections.defaultdict(lambda: 0)
        finish_reason_dict = {}
        prompt_tokens_dict = {}
        prompt_cache_len_dict = {}
        completion_tokens = 0
        reasoning_parser_dict: Dict[int, ReasoningParser] = {}
        async for sub_req_id, request_output, metadata, finish_status in results_generator:
            finish_status = _convert_openai_finish_status(finish_status, sub_req_id)
            from .httpserver.req_id_generator_server import convert_sub_id_to_group_id

            group_request_id = convert_sub_id_to_group_id(sub_req_id)
            if sub_req_id not in prompt_cache_len_dict:
                prompt_cache_len_dict[sub_req_id] = metadata.get("prompt_cache_len", 0)
            count_output_tokens_dict[sub_req_id] += 1
            final_output_dict[sub_req_id].append(request_output)
            if logprob_buffers is not None:
                logprob_buffers[sub_req_id].record(text=request_output, metadata=metadata, finish_status=finish_status)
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
                    parser.update_reasoning_token_count(int(token_id))
            if finish_status.is_finished():
                finish_reason_dict[sub_req_id] = finish_status.get_finish_reason()
                prompt_tokens_dict[sub_req_id] = metadata["prompt_tokens"]
                prompt_cache_len_dict.setdefault(sub_req_id, metadata.get("prompt_cache_len", 0))
        choices = []
        sub_ids = list(final_output_dict.keys())[: request.n]
        prompt_tokens = prompt_tokens_dict[sub_ids[0]]
        completion_tokens = sum(count_output_tokens_dict[sub_req_id] for sub_req_id in sub_ids)
        cached_tokens = prompt_cache_len_dict.get(sub_ids[0], 0)
        reasoning_tokens = sum(
            getattr(reasoning_parser_dict.get(sub_req_id), "reasoning_tokens", 0) for sub_req_id in sub_ids
        )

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

            # Handle tool_calls parsing
            tool_calls = None
            tool_choice = request.tool_choice
            tools = request.tools
            starts_in_tool_calls = has_active_tools and isinstance(prompt, str) and prompt.endswith("<｜DSML｜ calls>\n")
            if has_active_tools and (starts_in_tool_calls or any([i in text for i in TOOLS_TAG_LIST])):
                try:
                    parser = FunctionCallParser(tools, tool_parser, starts_in_tool_calls=starts_in_tool_calls)
                    parse_text = (
                        "<｜DSML｜ calls>\n" + text
                        if starts_in_tool_calls and "<｜DSML｜ calls>" not in text
                        else text
                    )
                    text, call_info_list = parser.parse_non_stream(parse_text)
                    tool_calls = []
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
                except Exception as e:
                    logger.error(f"Exception: {e}")
                    return create_error_response(
                        HTTPStatus.BAD_REQUEST,
                        "Failed to parse fc related info to json format!",
                    )
            elif (
                not has_active_tools
                and tool_parser in DSML_TOOL_CALL_PARSERS
                and is_guard_dsml_without_tools_enabled()
                and text
            ):
                text = NoToolsDsmlLeakGuard().strip_text(text)
            if tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"
            choice_logprobs = None
            if logprob_buffers is not None:
                content_logprobs, reasoning_logprobs = logprob_buffers[sub_req_id].message_logprobs()
                choice_logprobs = ChatLogprobs(content=content_logprobs, reasoning_content=reasoning_logprobs)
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
                logprobs=choice_logprobs,
            )
            choices.append(choice)
        completion_tokens_details = None
        if reasoning_parser:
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

    # Streaming case: emit structured chunk dicts directly so Responses/Anthropic
    # consumers avoid double JSON encode+decode, and OpenAI SSE encodes once via orjson.
    stream_prompt_usage: Dict[str, int] = {"prompt_tokens": 0, "cached_tokens": 0}

    async def stream_chunk_dicts() -> AsyncGenerator[Dict[str, Any], None]:
        has_emitted_tool_calls: Dict[int, bool] = collections.defaultdict(bool)
        has_emitted_first_chunk: Dict[int, bool] = collections.defaultdict(bool)
        stream_tool_call_ids: Dict[Tuple[int, int], str] = {}
        tool_call_has_args: Dict[Tuple[int, int], bool] = collections.defaultdict(bool)
        from .httpserver.req_id_generator_server import convert_sub_id_to_group_id

        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens: Optional[int] = None
        reasoning_parser_name = get_env_start_args().reasoning_parser
        has_tools = has_active_tools
        use_no_tools_dsml_guard = (
            (not has_tools) and (tool_parser in DSML_TOOL_CALL_PARSERS) and is_guard_dsml_without_tools_enabled()
        )
        dsml_guard_dict: Dict[int, NoToolsDsmlLeakGuard] = {}
        starts_in_tool_calls = has_tools and isinstance(prompt, str) and prompt.endswith("<｜DSML｜ calls>\n")
        history_tool_calls_cnt = _get_history_tool_calls_cnt(request) if has_tools else 0
        model_name = request.model

        def _iter_tool_call_chunks(
            choice_idx: int, sub_id: int, call_item: ToolCallItem
        ) -> List[Dict[str, Any]]:
            has_emitted_tool_calls[sub_id] = True
            stream_index = getattr(call_item, "tool_index", None)
            id_key = (choice_idx, stream_index)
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
            emitted: List[Dict[str, Any]] = []
            if is_tool_head and call_item.parameters:
                head_tool_call = _make_tool_call_dict(
                    tool_call_id=tool_call_id,
                    index=stream_index,
                    call_type="function",
                    name=function_name,
                    arguments="",
                )
                emitted.append(
                    _build_chat_stream_chunk_dict(
                        chat_completion_id=chat_completion_id,
                        created_time=created_time,
                        model=model_name,
                        choice_index=choice_idx,
                        delta={"tool_calls": [head_tool_call]},
                        choice_nulls=_choice_nulls,
                    )
                )
                for arg_delta in _split_tool_argument_delta(call_item.parameters):
                    tool_call_has_args[id_key] = True
                    arg_tool_call = _make_tool_call_dict(
                        index=stream_index,
                        arguments=arg_delta,
                    )
                    emitted.append(
                        _build_chat_stream_chunk_dict(
                            chat_completion_id=chat_completion_id,
                            created_time=created_time,
                            model=model_name,
                            choice_index=choice_idx,
                            delta={"tool_calls": [arg_tool_call]},
                            choice_nulls=_choice_nulls,
                        )
                    )
            else:
                arg_val = (
                    (call_item.parameters if call_item.parameters is not None else "")
                    if is_tool_head
                    else call_item.parameters
                )
                if arg_val:
                    tool_call_has_args[id_key] = True
                tool_call = _make_tool_call_dict(
                    tool_call_id=tool_call_id if is_tool_head else None,
                    index=stream_index,
                    call_type="function" if is_tool_head else None,
                    name=function_name,
                    arguments=arg_val,
                )
                emitted.append(
                    _build_chat_stream_chunk_dict(
                        chat_completion_id=chat_completion_id,
                        created_time=created_time,
                        model=model_name,
                        choice_index=choice_idx,
                        delta={"tool_calls": [tool_call]},
                        choice_nulls=_choice_nulls,
                    )
                )
            return emitted

        async for sub_req_id, request_output, metadata, finish_status in results_generator:
            is_aborted_finish = finish_status.status == FinishStatus.FINISHED_ABORTED
            finish_status = _convert_openai_finish_status(finish_status, sub_req_id)
            prompt_tokens = metadata["prompt_tokens"]
            if cached_tokens is None:
                cached_tokens = metadata.get("prompt_cache_len", 0)
                stream_prompt_usage["cached_tokens"] = cached_tokens
            stream_prompt_usage["prompt_tokens"] = prompt_tokens
            completion_tokens += 1
            group_request_id = convert_sub_id_to_group_id(sub_req_id)
            choice_index = sub_req_id - group_request_id

            delta = request_output
            logprob_buffer = None
            if logprob_buffers is not None:
                logprob_buffer = logprob_buffers[sub_req_id]
                logprob_buffer.record(text=delta, metadata=metadata, finish_status=finish_status)
            current_finish_reason = finish_status.get_finish_reason()
            is_normal_stop = current_finish_reason == "stop" and not is_aborted_finish
            if current_finish_reason == "error":
                raise GenerationError(
                    "Generation failed before producing output"
                    if completion_tokens == 1
                    else "Generation failed during streaming"
                )

            # Emit the initial role-only chunk once per choice, as required by the
            # OpenAI SSE spec: role appears only in the first delta with content="".
            if not has_emitted_first_chunk[choice_index]:
                has_emitted_first_chunk[choice_index] = True
                yield _build_chat_stream_chunk_dict(
                    chat_completion_id=chat_completion_id,
                    created_time=created_time,
                    model=model_name,
                    choice_index=choice_index,
                    delta={"role": "assistant", "content": ""},
                    choice_nulls=_first_choice_nulls,
                    response_nulls=_first_resp_nulls,
                )

            # Handle reasoning content
            if reasoning_parser_name:
                reasoning_text, delta = _process_reasoning_stream(
                    choice_index, delta, reasoning_parser_dict, metadata, request
                )
                if reasoning_text:
                    if request.separate_reasoning:
                        choice_logprobs = logprob_buffer.reasoning_logprobs() if logprob_buffer is not None else None
                        yield _build_chat_stream_chunk_dict(
                            chat_completion_id=chat_completion_id,
                            created_time=created_time,
                            model=model_name,
                            choice_index=choice_index,
                            delta={"reasoning": reasoning_text},
                            choice_nulls=_choice_nulls,
                            logprobs=choice_logprobs,
                        )
                    else:
                        delta = reasoning_text + (delta or "")

            if has_tools:
                raw_tid = metadata.get("id")
                tool_token_id = int(raw_tid) if (raw_tid is not None and delta == request_output) else None
                # parse_increment => returns (normal_text, calls)
                normal_text, calls = _process_tools_stream(
                    index=choice_index,
                    delta=delta,
                    parser_dict=parser_dict,
                    request=request,
                    token_id=tool_token_id,
                    starts_in_tool_calls=starts_in_tool_calls,
                )

                # 1) if there's normal_text, output it as normal content
                if normal_text and (normal_text.strip() or not has_emitted_tool_calls[sub_req_id]):
                    choice_logprobs = logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                    yield _build_chat_stream_chunk_dict(
                        chat_completion_id=chat_completion_id,
                        created_time=created_time,
                        model=model_name,
                        choice_index=choice_index,
                        delta={"content": normal_text},
                        choice_nulls=_choice_nulls,
                        logprobs=choice_logprobs,
                    )

                # 2) if we found calls, we output them as separate chunk(s)
                if calls:
                    fc_parser = parser_dict[choice_index]
                    for call_item in calls:
                        if is_normal_stop:
                            det = fc_parser.detector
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

                        for chunk_dict in _iter_tool_call_chunks(choice_index, sub_req_id, call_item):
                            yield chunk_dict
            elif use_no_tools_dsml_guard:
                if delta:
                    guard = dsml_guard_dict.get(choice_index)
                    if guard is None:
                        guard = NoToolsDsmlLeakGuard(hold_leading_whitespace=logprob_buffers is None)
                        dsml_guard_dict[choice_index] = guard
                    safe_delta = guard.feed(delta)
                    if safe_delta:
                        content_logprobs = logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                        yield _build_chat_stream_chunk_dict(
                            chat_completion_id=chat_completion_id,
                            created_time=created_time,
                            model=model_name,
                            choice_index=choice_index,
                            delta={"content": safe_delta},
                            choice_nulls=_choice_nulls,
                            logprobs=content_logprobs,
                        )
            else:
                if delta:
                    content_logprobs = logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                    # If this is the final token, merge content with finish_reason
                    if current_finish_reason is not None:
                        if has_emitted_tool_calls[sub_req_id] and is_normal_stop:
                            current_finish_reason = "tool_calls"
                        yield _build_chat_stream_chunk_dict(
                            chat_completion_id=chat_completion_id,
                            created_time=created_time,
                            model=model_name,
                            choice_index=choice_index,
                            delta={"content": delta},
                            finish_reason=current_finish_reason,
                            choice_nulls=_final_choice_nulls,
                            logprobs=content_logprobs,
                        )
                        # Skip the separate final-chunk logic below
                        continue
                    else:
                        yield _build_chat_stream_chunk_dict(
                            chat_completion_id=chat_completion_id,
                            created_time=created_time,
                            model=model_name,
                            choice_index=choice_index,
                            delta={"content": delta},
                            choice_nulls=_choice_nulls,
                            logprobs=content_logprobs,
                        )

            # Emit a per-choice final chunk with finish_reason (for tool_calls path
            # or when no delta was emitted alongside finish_reason).
            if current_finish_reason is not None:
                # Flush any buffered reasoning content that was never released
                # (e.g., max_completion_tokens hit before </think/> was seen).
                if reasoning_parser_name:
                    parser = reasoning_parser_dict.get(choice_index)
                    if parser is not None:
                        flush_reasoning, flush_text = parser.flush()
                        if flush_reasoning:
                            if request.separate_reasoning:
                                flush_logprobs = (
                                    logprob_buffer.reasoning_logprobs() if logprob_buffer is not None else None
                                )
                                flush_delta = {"reasoning": flush_reasoning}
                            else:
                                flush_logprobs = (
                                    logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                                )
                                # vLLM compat: emit buffered thinking as content
                                flush_delta = {"content": flush_reasoning}
                            yield _build_chat_stream_chunk_dict(
                                chat_completion_id=chat_completion_id,
                                created_time=created_time,
                                model=model_name,
                                choice_index=choice_index,
                                delta=flush_delta,
                                choice_nulls=_choice_nulls,
                                logprobs=flush_logprobs,
                            )
                        if flush_text:
                            if has_tools and is_normal_stop and choice_index in parser_dict:
                                r_normal, r_calls = _process_tools_stream(
                                    index=choice_index,
                                    delta=flush_text,
                                    parser_dict=parser_dict,
                                    request=request,
                                    token_id=None,
                                    starts_in_tool_calls=starts_in_tool_calls,
                                )
                                if r_normal and (r_normal.strip() or not has_emitted_tool_calls[sub_req_id]):
                                    flush_logprobs = (
                                        logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                                    )
                                    yield _build_chat_stream_chunk_dict(
                                        chat_completion_id=chat_completion_id,
                                        created_time=created_time,
                                        model=model_name,
                                        choice_index=choice_index,
                                        delta={"content": r_normal},
                                        choice_nulls=_choice_nulls,
                                        logprobs=flush_logprobs,
                                    )
                                for call_item in r_calls:
                                    for chunk_dict in _iter_tool_call_chunks(choice_index, sub_req_id, call_item):
                                        yield chunk_dict
                            elif use_no_tools_dsml_guard:
                                guard = dsml_guard_dict.get(choice_index)
                                if guard is None:
                                    guard = NoToolsDsmlLeakGuard(hold_leading_whitespace=logprob_buffers is None)
                                    dsml_guard_dict[choice_index] = guard
                                safe_flush_text = guard.feed(flush_text)
                                if safe_flush_text:
                                    flush_logprobs = (
                                        logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                                    )
                                    yield _build_chat_stream_chunk_dict(
                                        chat_completion_id=chat_completion_id,
                                        created_time=created_time,
                                        model=model_name,
                                        choice_index=choice_index,
                                        delta={"content": safe_flush_text},
                                        choice_nulls=_choice_nulls,
                                        logprobs=flush_logprobs,
                                    )
                            else:
                                flush_logprobs = (
                                    logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                                )
                                yield _build_chat_stream_chunk_dict(
                                    chat_completion_id=chat_completion_id,
                                    created_time=created_time,
                                    model=model_name,
                                    choice_index=choice_index,
                                    delta={"content": flush_text},
                                    choice_nulls=_choice_nulls,
                                    logprobs=flush_logprobs,
                                )
                if use_no_tools_dsml_guard:
                    guard = dsml_guard_dict.get(choice_index)
                    if guard is not None:
                        guard_flush = guard.flush()
                        if guard_flush:
                            flush_logprobs = (
                                logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                            )
                            yield _build_chat_stream_chunk_dict(
                                chat_completion_id=chat_completion_id,
                                created_time=created_time,
                                model=model_name,
                                choice_index=choice_index,
                                delta={"content": guard_flush},
                                choice_nulls=_choice_nulls,
                                logprobs=flush_logprobs,
                            )
                if has_tools and is_normal_stop:
                    fc_parser = parser_dict.get(choice_index)
                    fc_flush_normal = ""
                    if fc_parser is not None:
                        fc_flush_normal, fc_flush_calls = fc_parser.flush()
                        # Emit flushed tool-call arguments BEFORE any trailing normal text so
                        # Responses / Anthropic consumers finish the open tool_use block cleanly.
                        for call_item in fc_flush_calls:
                            for chunk_dict in _iter_tool_call_chunks(choice_index, sub_req_id, call_item):
                                yield chunk_dict
                    # Defensive protocol invariant: on normal stop, never finish a streamed
                    # tool call with empty arguments (invalid JSON for OpenAI / Responses).
                    for c_idx, s_idx in list(stream_tool_call_ids.keys()):
                        if c_idx == choice_index and not tool_call_has_args[(c_idx, s_idx)]:
                            logger.warning(
                                "Closing streamed tool call choice=%s index=%s with empty arguments as '{}'",
                                c_idx,
                                s_idx,
                            )
                            tool_call_has_args[(c_idx, s_idx)] = True
                            fallback_tc = _make_tool_call_dict(index=s_idx, arguments="{}")
                            yield _build_chat_stream_chunk_dict(
                                chat_completion_id=chat_completion_id,
                                created_time=created_time,
                                model=model_name,
                                choice_index=choice_index,
                                delta={"tool_calls": [fallback_tc]},
                                choice_nulls=_choice_nulls,
                            )
                    if fc_flush_normal and (
                        fc_flush_normal.strip() or not has_emitted_tool_calls[sub_req_id]
                    ):
                        flush_logprobs = (
                            logprob_buffer.content_logprobs() if logprob_buffer is not None else None
                        )
                        yield _build_chat_stream_chunk_dict(
                            chat_completion_id=chat_completion_id,
                            created_time=created_time,
                            model=model_name,
                            choice_index=choice_index,
                            delta={"content": fc_flush_normal},
                            choice_nulls=_choice_nulls,
                            logprobs=flush_logprobs,
                        )
                if has_emitted_tool_calls[sub_req_id] and is_normal_stop:
                    current_finish_reason = "tool_calls"
                final_logprobs = None
                if logprob_buffer is not None:
                    content_tokens, reasoning_tokens = logprob_buffer.message_logprobs()
                    if content_tokens or reasoning_tokens:
                        final_logprobs = {"content": content_tokens, "reasoning_content": reasoning_tokens}
                yield _build_chat_stream_chunk_dict(
                    chat_completion_id=chat_completion_id,
                    created_time=created_time,
                    model=model_name,
                    choice_index=choice_index,
                    delta={},
                    finish_reason=current_finish_reason,
                    choice_nulls=_final_choice_nulls,
                    logprobs=final_logprobs,
                )

        usage_dict: Dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens or 0, "audio_tokens": 0},
        }
        if reasoning_parser_name:
            reasoning_tokens = sum(parser.reasoning_tokens for parser in reasoning_parser_dict.values())
            usage_dict["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
        yield {
            "id": chat_completion_id,
            "object": "chat.completion.chunk",
            "created": created_time,
            "model": model_name,
            "choices": [],
            "usage": usage_dict,
        }

    background_tasks = BackgroundTasks()
    structured_stream = _safe_structured_stream_wrapper(close_on_exit(stream_chunk_dicts(), results_generator))
    response = CustomStreamingResponse(
        _format_structured_chunks_as_sse(structured_stream),
        media_type="text/event-stream",
        background=background_tasks,
    )
    response._structured_chunk_iterator = structured_stream
    response._stream_prompt_usage = stream_prompt_usage
    return response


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

    tool_parser = getattr(g_objs.args, "tool_call_parser", None) or "llama3"
    has_active_tools = request.tool_choice != "none" and bool(request.tools)
    if not has_active_tools:
        dsml_ban_token_id = _get_dsml_ban_token_id(tool_parser)
        if dsml_ban_token_id is not None:
            sampling_params_dict["logit_bias"] = {dsml_ban_token_id: -100.0}

    sampling_params = SamplingParams()
    sampling_params.init(tokenizer=g_objs.httpserver_manager.tokenizer, **sampling_params_dict)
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
        individual_sampling_params.skip_output_logprobs_metadata = True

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

    sampling_params.skip_output_logprobs_metadata = True
    results_generator = g_objs.httpserver_manager.generate(
        prompt, sampling_params, multimodal_params, request=raw_request
    )

    async def stream_results() -> AsyncGenerator[bytes, None]:
        from .httpserver.req_id_generator_server import convert_sub_id_to_group_id

        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        group_request_id = ""
        model_name = request.model
        has_logprobs = request.logprobs is not None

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
                if current_finish_reason == "error":
                    raise GenerationError(
                        "Generation failed before producing output"
                        if completion_tokens == 1
                        else "Generation failed during streaming"
                    )

            output_text = request_output
            if request.echo and metadata.get("is_first_token", False):
                prompt_str = prompt
                if isinstance(prompt, list):
                    prompt_str = g_objs.httpserver_manager.tokenizer.decode(prompt, skip_special_tokens=False)
                output_text = prompt_str + output_text

            stream_resp_dict = {
                "id": str(group_request_id),
                "object": "text_completion",
                "created": created_time,
                "model": model_name,
                "choices": [
                    {
                        "text": output_text,
                        "index": choice_index,
                        "logprobs": {} if has_logprobs else None,
                        "finish_reason": current_finish_reason,
                    }
                ],
                "usage": None,
            }
            yield b"data: " + _dumps_json_bytes(stream_resp_dict) + b"\n\n"

        usage_chunk_dict = {
            "id": str(group_request_id),
            "object": "text_completion",
            "created": created_time,
            "model": model_name,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens, "audio_tokens": 0},
                "completion_tokens_details": None,
            },
        }
        yield b"data: " + _dumps_json_bytes(usage_chunk_dict) + b"\n\n"

        yield b"data: [DONE]\n\n"

    background_tasks = BackgroundTasks()
    return CustomStreamingResponse(
        _safe_stream_wrapper(close_on_exit(stream_results(), results_generator)),
        media_type="text/event-stream",
        background=background_tasks,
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


def _convert_openai_finish_status(finish_status, sub_req_id):
    if finish_status.status == FinishStatus.FINISHED_ABORTED:
        # TODO: OpenAI 响应模型暂不接受 abort，先映射为 stop；后续统一取消与应用侧 stop 的对外语义。
        logger.info(f"OpenAI maps finish_reason=abort to stop for compatibility, sub_req_id={sub_req_id}")
        return FinishStatus(FinishStatus.FINISHED_STOP)
    return finish_status
