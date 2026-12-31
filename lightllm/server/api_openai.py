import asyncio
import collections
import time
import uvloop
import requests
import os
from io import BytesIO
import pickle

from lightllm.server.reasoning_parser import ReasoningParser

from .chat_completion_handler import (
    ChatCompletionExecutionContext,
    ChatCompletionStreamPipeline,
    _serialize_sse_chunk,  # noqa: F401  # re-exported for existing unit tests
    collect_chat_completion_response,
)
from .chat_logprob_buffer import ChatLogprobBuffer
from .completion_handler import completions_impl  # noqa: F401  # re-exported for api_http and tests
from .function_call_parser import FunctionCallParser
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

from lightllm.utils.log_utils import init_logger
from lightllm.server.metrics.manager import MetricClient
from lightllm.utils.envs_utils import get_unique_server_name
from dataclasses import dataclass

from .api_errors import (
    create_error_response,
    safe_sse_stream_wrapper,
    safe_sse_stream_wrapper as _safe_stream_wrapper,  # noqa: F401  # re-exported for existing tests
)
from .api_stream_obj import CustomStreamingResponse
from .api_models import (
    ChatCompletionRequest,
    CompletionRequest,  # noqa: F401  # re-exported for existing unit tests
)

logger = init_logger(__name__)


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
    return [int(x) for x in token_ids]


def _process_tools_stream(index: int, delta: str, parser_dict: Dict, request: ChatCompletionRequest):
    from .api_http import g_objs

    if index not in parser_dict:
        # 为 tool_call_parser 提供默认值
        tool_parser = getattr(g_objs.args, "tool_call_parser", None) or "llama3"
        parser_dict[index] = FunctionCallParser(
            tools=request.tools,
            tool_call_parser=tool_parser,
        )
    parser = parser_dict[index]

    # parse_increment => returns (normal_text, calls)
    normal_text, calls = parser.parse_stream_chunk(delta)
    return normal_text, calls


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


async def chat_completions_impl(request: ChatCompletionRequest, raw_request: Request) -> Response:
    """`/v1/chat/completions` 主入口：完成请求校验、采样与缓冲准备，并分发至非流式或流式执行器。"""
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

    start_args = get_env_start_args()
    reasoning_parser_name: Optional[str] = start_args.reasoning_parser
    tokenizer = g_objs.httpserver_manager.tokenizer

    sampling_params = _build_chat_sampling_params(
        request=request,
        tokenizer=tokenizer,
        start_args=start_args,
    )
    if isinstance(sampling_params, Response):
        return sampling_params

    force_thinking = _is_force_thinking_mode(request) if reasoning_parser_name else False
    server_args = getattr(g_objs, "args", None)
    tool_call_parser: str = (
        getattr(server_args, "tool_call_parser", None) if server_args is not None else None
    ) or "llama3"

    logprob_buffer_factory = _build_chat_logprob_buffer_factory(
        request=request,
        tokenizer=tokenizer,
        reasoning_parser_name=reasoning_parser_name,
        force_thinking=force_thinking,
        tool_call_parser=tool_call_parser,
    )

    compiled_grammar = await sampling_params.verify_cpu_async(g_objs.httpserver_manager.output_grammar_compiler)
    results_generator = g_objs.httpserver_manager.generate(
        prompt,
        sampling_params,
        multimodal_params,
        request=raw_request,
        compiled_grammar=compiled_grammar,
    )

    ctx = ChatCompletionExecutionContext(
        request=request,
        created_time=created_time,
        reasoning_parser_name=reasoning_parser_name,
        force_thinking=force_thinking,
        tool_call_parser=tool_call_parser,
        logprob_buffer_factory=logprob_buffer_factory,
        results_generator=results_generator,
    )
    if not request.stream:
        return await collect_chat_completion_response(ctx=ctx)

    stream = ChatCompletionStreamPipeline(ctx=ctx).stream_sse()
    return CustomStreamingResponse(
        safe_sse_stream_wrapper(stream),
        media_type="text/event-stream",
        background=BackgroundTasks(),
    )


def _build_chat_sampling_params(
    request: ChatCompletionRequest,
    tokenizer: Any,
    start_args: Any,
) -> Union[SamplingParams, Response]:
    """根据请求参数、结构化输出与 `thinking_token_budget` 规则构造 `SamplingParams`。

    Args:
        request: OpenAI Chat Completion 请求对象。
        tokenizer: 当前服务加载的分词器，用于 `SamplingParams.init` 与提取思维链结束 token ID。
        start_args: 服务启动参数对象（读取 `reasoning_parser`、`disable_thinking_budget`）。

    Returns:
        校验通过时返回初始化完成的 `SamplingParams`；若 `thinking_token_budget` 与当前服务配置冲突，
        直接返回 HTTP 400 `JSONResponse`。

    - 关键映射规则：
      - `max_completion_tokens` 优先于已弃用的 `max_tokens`。
      - `reasoning_parser == "gemma4"` 时自动设置 `skip_special_tokens=False`，避免丢弃 `<|channel>` 边界标记。
      - 配置 `stop` 且启用 `reasoning_parser` 时，自动注入 `_initial_reasoning_state` 与 `stop_str_match_mode`。
      - 配置 `response_format`（`json_schema` / `json_object`）或 `thinking_token_budget >= 0` 时，自动填充 `guided_reasoning_end`。
    """
    sampling_params_dict: Dict[str, Any] = {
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
    if start_args.reasoning_parser == "gemma4" and "skip_special_tokens" not in sampling_params_dict:
        sampling_params_dict["skip_special_tokens"] = False

    if request.max_completion_tokens is not None:
        sampling_params_dict["max_new_tokens"] = request.max_completion_tokens
    elif request.max_tokens is not None:
        sampling_params_dict["max_new_tokens"] = request.max_tokens

    if request.stop is not None:
        sampling_params_dict["stop_sequences"] = request.stop
        if start_args.reasoning_parser:
            # The prompt may already open reasoning; generated tokens may omit the opening marker.
            sampling_params_dict["_initial_reasoning_state"] = int(_is_force_thinking_mode(request))
            # Chat 接口提取 reasoning，按请求设置 stop 范围；通用 generate 接口不区分阶段。
            sampling_params_dict["stop_str_match_mode"] = (
                StopStrMatchMode.ALL_TEXT if is_stop_matching_in_reasoning_enabled() else StopStrMatchMode.CONTENT_ONLY
            )

    if request.response_format:
        if request.response_format.type == "json_schema":
            obj = request.response_format.json_schema
            if obj:
                # guided_json takes str instead of dict obj
                sampling_params_dict["guided_json"] = json.dumps(obj.json_schema)
        elif request.response_format.type == "json_object":
            sampling_params_dict["guided_grammar"] = "json"

        if sampling_params_dict.get("guided_json") or sampling_params_dict.get("guided_grammar"):
            sampling_params_dict["guided_reasoning_end"] = _get_guided_reasoning_end(request, tokenizer)

    if request.thinking_token_budget is not None and request.thinking_token_budget >= 0:
        if start_args.disable_thinking_budget:
            return create_error_response(
                HTTPStatus.BAD_REQUEST, "thinking_token_budget is disabled by --disable_thinking_budget"
            )
        if not start_args.reasoning_parser:
            return create_error_response(HTTPStatus.BAD_REQUEST, "thinking_token_budget requires a reasoning parser")
        if start_args.reasoning_parser.lower() == "gpt-oss":
            return create_error_response(
                HTTPStatus.BAD_REQUEST, "thinking_token_budget is not supported by the gpt-oss reasoning parser"
            )
        reasoning_end = _get_guided_reasoning_end(request, tokenizer)
        if reasoning_end:
            sampling_params_dict["guided_reasoning_end"] = reasoning_end
            sampling_params_dict["thinking_token_budget"] = request.thinking_token_budget

    sampling_params = SamplingParams()
    sampling_params.init(tokenizer=tokenizer, **sampling_params_dict)
    return sampling_params


def _build_chat_logprob_buffer_factory(
    request: ChatCompletionRequest,
    tokenizer: Any,
    reasoning_parser_name: Optional[str],
    force_thinking: bool,
    tool_call_parser: str,
) -> Optional[Callable[[], ChatLogprobBuffer]]:
    """按需预检分隔符并返回按 choice 创建独立 `ChatLogprobBuffer` 的工厂函数。

    Args:
        request: 当前 Chat Completion 请求对象（仅在 `request.logprobs` 为真时启用）。
        tokenizer: 当前服务分词器，用于校验思维链与工具调用分隔符是否能稳定编码。
        reasoning_parser_name: 服务启用的思维链解析器名称（未启用时为 `None`）。
        force_thinking: 当前请求是否默认处于思考起始状态。
        tool_call_parser: 服务启用的工具调用解析器名称。

    Returns:
        未开启 `request.logprobs` 时返回 `None`；否则返回无参工厂函数，每次调用构造一个全新 `ChatLogprobBuffer`。

    Raises:
        ValueError: 分隔符编码不稳定或当前解析器（如 `mistral`）不支持 `logprobs` 时，
            在 `generate()` 调用前即刻抛出，确保流式与非流式接口均返回 HTTP 400。
    """
    if not request.logprobs:
        return None

    def _new_logprob_buffer() -> ChatLogprobBuffer:
        return ChatLogprobBuffer(
            tokenizer=tokenizer,
            model_type=reasoning_parser_name,
            force_reasoning=force_thinking,
            separate_reasoning=bool(request.separate_reasoning),
            tools=request.tools if request.tool_choice != "none" else None,
            tool_call_parser=tool_call_parser,
        )

    # 构造函数会检查思维链和工具调用的分隔符能不能编成稳定的 token 序列，不合法就抛 ValueError。
    # 真正使用的 buffer 在首次收到某个 sub_req_id 时才由工厂创建；若流式响应已返回，该错误将进不了接口的 400 处理。
    # 这里先调用一次工厂完成预检（随即丢弃），确保参数不合法时在 generate() 之前直接返回 400。
    _new_logprob_buffer()
    return _new_logprob_buffer
