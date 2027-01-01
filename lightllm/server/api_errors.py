"""OpenAI 兼容 API 的 HTTP JSON 错误响应与 SSE 流式错误包装公共辅助模块。"""

from http import HTTPStatus
from typing import Any, AsyncGenerator, AsyncIterable, Mapping, TypeVar, Union

import ujson as json
from fastapi.responses import JSONResponse

from lightllm.utils.error_utils import (
    ClientDisconnected,
    GenerationError,
    InvalidRequestError,
    SERVER_BUSY_MESSAGE,
    ServerBusyError,
)
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_RATE_LIMIT_ERROR_TYPES = {"RateLimitError", "rate_limit_error"}
_StreamChunkT = TypeVar("_StreamChunkT")


def is_rate_limit_error(error: Mapping[str, Any]) -> bool:
    return error.get("code") == HTTPStatus.TOO_MANY_REQUESTS or error.get("type") in _RATE_LIMIT_ERROR_TYPES


def create_error_response(
    status_code: HTTPStatus, message: str, err_type: str = None, param: str = None
) -> JSONResponse:
    if err_type is None:
        if status_code.value >= 500:
            err_type = "InternalServerError"
        elif status_code == HTTPStatus.NOT_FOUND:
            err_type = "NotFoundError"
        elif status_code == HTTPStatus.TOO_MANY_REQUESTS:
            err_type = "RateLimitError"
        else:
            err_type = "BadRequestError"

    from .api_http import g_objs

    g_objs.metric_client.counter_inc("lightllm_request_failure")
    return JSONResponse(
        {"error": {"message": message, "type": err_type, "param": param, "code": status_code.value}},
        status_code=status_code.value,
    )


def create_server_busy_response(exc: ServerBusyError) -> JSONResponse:
    logger.debug("Server busy detail: %s", exc.message)
    return create_error_response(HTTPStatus(exc.status_code), SERVER_BUSY_MESSAGE)


async def safe_sse_stream_wrapper(
    stream_generator: AsyncIterable[_StreamChunkT],
) -> AsyncGenerator[Union[_StreamChunkT, str], None]:
    """包装 SSE 异步流，在响应头发送后将生成异常转为 OpenAI 兼容的 SSE error 事件。

    Args:
        stream_generator: 底层业务异步生成器，按帧产出 SSE 文本或字节流。

    Yields:
        正常时原样透传上游分片；在响应已开始后捕获到业务/生成异常时，产出
        ``data: {"error": ...}\\n\\n`` 与 ``data: [DONE]\\n\\n`` 后结束流。

    Notes:
        - 与 ``CustomStreamingResponse`` 配合：响应头尚未发出（未产出首帧且未启用
          ``--disable_delay_response_start``）时直接向上抛出异常，交由 FastAPI
          全局异常处理器返回真实 HTTP 错误码（并将懒校验 ``ValueError`` 转为
          ``InvalidRequestError`` 以返回 400）。
        - 捕获 ``ClientDisconnected`` 时仅记录 warning 并静默终止流。
    """
    from . import api_stream_obj

    first_chunk_sent = False

    def response_started() -> bool:
        if first_chunk_sent:
            return True
        try:
            return api_stream_obj.get_env_start_args().disable_delay_response_start
        except KeyError:
            return False

    try:
        async for item in stream_generator:
            first_chunk_sent = True
            yield item
    except InvalidRequestError as e:
        if not response_started():
            raise
        error_data = json.dumps({"error": {"message": str(e), "type": "invalid_request_error"}}, ensure_ascii=False)
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except ValueError as e:
        if not response_started():
            # 流式响应的请求校验是惰性执行的，首帧前抛出的 ValueError 会绕过普通
            # 接口的校验分支，这里统一转为 InvalidRequestError 交由全局处理器返回 400。
            raise InvalidRequestError(str(e)) from e
        error_data = json.dumps({"error": {"message": str(e), "type": "invalid_request_error"}}, ensure_ascii=False)
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except GenerationError as e:
        if not response_started():
            raise
        error_data = json.dumps(
            {"error": {"message": str(e), "type": "server_error", "code": "stream_error"}}, ensure_ascii=False
        )
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except ServerBusyError as e:
        logger.debug("Server busy detail: %s", e.message)
        if not response_started():
            raise
        error_data = json.dumps(
            {"error": {"message": SERVER_BUSY_MESSAGE, "type": "server_error", "code": "stream_error"}},
            ensure_ascii=False,
        )
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"
    except ClientDisconnected as e:
        logger.warning(str(e))
        # 客户端已断开连接，无需继续发送 SSE 分片，静默结束即可。
        return
