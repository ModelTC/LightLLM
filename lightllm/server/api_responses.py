from __future__ import annotations

import time
import uuid
import ujson as json

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _dumps_json_bytes(obj: Any) -> bytes:
    if _orjson is not None:
        return _orjson.dumps(obj)
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")
from http import HTTPStatus
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import Request
from fastapi.responses import JSONResponse, Response

from lightllm.utils.log_utils import init_logger

from .api_errors import create_error_response, is_rate_limit_error
from .api_stream_obj import CustomStreamingResponse, close_on_exit

logger = init_logger(__name__)


def _content_parts_to_chat(parts: List[Any]) -> List[Dict[str, Any]]:
    chat_parts = []
    for part in parts:
        if isinstance(part, str):
            chat_parts.append({"type": "text", "text": part})
            continue
        ptype = part.get("type")
        if ptype in ("input_text", "output_text", "text"):
            chat_parts.append({"type": "text", "text": part.get("text", "")})
        elif ptype == "refusal":
            chat_parts.append({"type": "text", "text": part.get("refusal", "")})
        elif ptype == "input_image":
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not url:
                raise ValueError("input_image requires an image_url")
            chat_parts.append({"type": "image_url", "image_url": {"url": url}})
        elif ptype == "input_audio":
            audio = part.get("input_audio") or {}
            url = audio.get("url") or part.get("audio_url")
            if not url:
                raise ValueError("input_audio requires a url (raw audio data is not supported)")
            chat_parts.append({"type": "audio_url", "audio_url": {"url": url}})
        else:
            raise ValueError(f"Unsupported input content type: {ptype}")
    return chat_parts


def _reasoning_item_text(item: Dict[str, Any]) -> str:
    for field in ("content", "summary"):
        parts = item.get(field)
        if isinstance(parts, str):
            if parts:
                return parts
            continue
        if isinstance(parts, list):
            text = "".join(
                part if isinstance(part, str) else part.get("text", "")
                for part in parts
                if isinstance(part, (str, dict))
            )
            if text:
                return text
    return ""


def _input_items_to_messages(items: List[Any]) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    assistant_message: Optional[Dict[str, Any]] = None
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("input items must be objects")
        itype = item.get("type")
        if itype in ("function_call", "custom_tool_call"):
            if assistant_message is None:
                assistant_message = {"role": "assistant", "content": ""}
                messages.append(assistant_message)
            raw_args = item.get("arguments") if itype == "function_call" else item.get("input")
            if raw_args is None:
                raw_args = ""
            elif not isinstance(raw_args, str):
                raw_args = json.dumps(raw_args, ensure_ascii=False)
            assistant_message.setdefault("tool_calls", []).append(
                {
                    "id": item.get("call_id") or item.get("id"),
                    "type": "function",
                    "function": {"name": item.get("name"), "arguments": raw_args},
                }
            )
        elif itype in ("function_call_output", "custom_tool_call_output"):
            assistant_message = None
            output = item.get("output")
            if isinstance(output, list):
                output = _content_parts_to_chat(output)
            elif not isinstance(output, str):
                output = json.dumps(output, ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": item.get("call_id"), "content": output})
        elif itype == "reasoning":
            reasoning_text = _reasoning_item_text(item)
            if reasoning_text:
                if assistant_message is None:
                    assistant_message = {"role": "assistant", "content": ""}
                    messages.append(assistant_message)
                assistant_message["reasoning_content"] = assistant_message.get("reasoning_content", "") + reasoning_text
        elif itype in (None, "message"):
            role = item.get("role", "user")
            if role == "developer":
                role = "system"
            content = item.get("content")
            if isinstance(content, list):
                content = _content_parts_to_chat(content)
            if role == "assistant" and assistant_message is not None:
                assistant_message["content"] = content if content is not None else ""
            else:
                messages.append({"role": role, "content": content})
            assistant_message = None
        else:
            raise ValueError(f"Unsupported input item type: {itype}")
    return messages


def _tools_to_chat(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chat_tools = []
    for tool in tools:
        if tool.get("type") != "function":
            logger.warning("Ignoring unsupported tool type: %s", tool.get("type"))
            continue
        if "function" in tool:
            chat_tools.append(tool)
            continue
        chat_tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name"),
                    "description": tool.get("description"),
                    "parameters": tool.get("parameters"),
                },
            }
        )
    return chat_tools


def _text_format_to_response_format(body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    fmt = (body.get("text") or {}).get("format")
    if not fmt:
        return None
    ftype = fmt.get("type")
    if ftype == "text":
        return None
    if ftype == "json_object":
        return {"type": "json_object"}
    if ftype == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": fmt.get("name", "response"),
                "description": fmt.get("description"),
                "schema": fmt.get("schema"),
                "strict": fmt.get("strict"),
            },
        }
    raise ValueError(f"Unsupported text.format type: {ftype}")


def _responses_to_chat_request(body: Dict[str, Any]) -> Dict[str, Any]:
    truncation = body.get("truncation")
    if truncation not in (None, "disabled"):
        raise ValueError("Only truncation='disabled' is supported")

    effort = (body.get("reasoning") or {}).get("effort")
    if effort is not None and effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"):
        raise ValueError("Unsupported reasoning.effort")
    include = body.get("include")
    if include:
        if not isinstance(include, list):
            raise ValueError("Responses include must be a list")
        unsupported_includes = [item for item in include if item != "reasoning.encrypted_content"]
        if unsupported_includes:
            raise ValueError(f"Responses include is not supported: {unsupported_includes}")
    summary = (body.get("reasoning") or {}).get("summary")
    if summary not in (None, "auto", "concise", "detailed"):
        raise ValueError("Unsupported reasoning.summary")

    messages: List[Dict[str, Any]] = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})

    inp = body.get("input")
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        messages.extend(_input_items_to_messages(inp))
    else:
        raise ValueError("'input' must be a string or an array of input items")

    from . import build_prompt as _build_prompt_mod

    supports_mid_system = getattr(getattr(_build_prompt_mod, "tokenizer", None), "supports_mid_system", False)
    if supports_mid_system:
        for m in messages:
            if m["role"] == "system" and isinstance(m["content"], list):
                if all(isinstance(p, dict) and p.get("type") == "text" for p in m["content"]):
                    m["content"] = "\n\n".join(p.get("text", "") for p in m["content"])
    else:
        system_texts = []
        for m in messages:
            if m["role"] == "system":
                content = m["content"]
                if isinstance(content, list):
                    content = "\n".join(p.get("text", "") for p in content)
                if content:
                    system_texts.append(content)
        messages = [m for m in messages if m["role"] != "system"]
        if system_texts:
            messages.insert(0, {"role": "system", "content": "\n\n".join(system_texts)})

    chat: Dict[str, Any] = {
        "model": body.get("model", "default"),
        "messages": messages,
        "stream": bool(body.get("stream")),
        "n": 1,
    }
    if effort is not None:
        chat["reasoning_effort"] = effort
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("max_output_tokens", "max_completion_tokens"),
        ("parallel_tool_calls", "parallel_tool_calls"),
        ("user", "user"),
    ):
        if body.get(src) is not None:
            chat[dst] = body[src]

    if body.get("tools"):
        chat["tools"] = _tools_to_chat(body["tools"])
    tool_choice = body.get("tool_choice")
    if tool_choice is not None:
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            chat["tool_choice"] = {"type": "function", "function": {"name": tool_choice.get("name")}}
        else:
            chat["tool_choice"] = tool_choice

    response_format = _text_format_to_response_format(body)
    if response_format:
        chat["response_format"] = response_format

    extra_body = body.get("extra_body")
    if isinstance(extra_body, dict):
        for k, v in extra_body.items():
            chat.setdefault(k, v)

    return chat


def _new_ids() -> Dict[str, str]:
    return {
        "response": f"resp_{uuid.uuid4().hex}",
        "message": f"msg_{uuid.uuid4().hex}",
        "reasoning": f"rs_{uuid.uuid4().hex}",
    }


def _response_envelope(body: Dict[str, Any], response_id: str, created_at: int) -> Dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": "in_progress",
        "background": False,
        "error": None,
        "incomplete_details": None,
        "instructions": body.get("instructions"),
        "max_output_tokens": body.get("max_output_tokens"),
        "model": body.get("model", "default"),
        "output": [],
        "parallel_tool_calls": body.get("parallel_tool_calls", True),
        "previous_response_id": None,
        "reasoning": body.get("reasoning"),
        "store": False,
        "temperature": body.get("temperature"),
        "text": body.get("text") or {"format": {"type": "text"}},
        "tool_choice": body.get("tool_choice", "auto"),
        "tools": body.get("tools") or [],
        "top_p": body.get("top_p"),
        "truncation": body.get("truncation", "disabled"),
        "usage": None,
        "user": body.get("user"),
        "metadata": body.get("metadata") or {},
    }


def _usage_to_responses(usage: Dict[str, Any]) -> Dict[str, Any]:
    input_tokens = int(usage.get("prompt_tokens", 0))
    output_tokens = int(usage.get("completion_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": input_tokens + output_tokens,
    }


def _chat_response_to_responses(chat_response: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    if hasattr(chat_response, "model_dump"):
        openai_dict = chat_response.model_dump(exclude_none=True)
    else:
        openai_dict = dict(chat_response)

    ids = _new_ids()
    created_at = int(openai_dict.get("created") or time.time())
    result = _response_envelope(body, ids["response"], created_at)

    choice = (openai_dict.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    finish_reason = choice.get("finish_reason")
    output_status = "incomplete" if finish_reason == "length" else "completed"

    output: List[Dict[str, Any]] = []
    reasoning_text = message.get("reasoning") or message.get("reasoning_content")
    if reasoning_text:
        output.append(
            {
                "type": "reasoning",
                "id": ids["reasoning"],
                "summary": [],
                "content": [{"type": "reasoning_text", "text": reasoning_text}],
            }
        )
    text = message.get("content")
    if text:
        output.append(
            {
                "type": "message",
                "id": ids["message"],
                "status": output_status,
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        output.append(
            {
                "type": "function_call",
                "id": f"fc_{uuid.uuid4().hex}",
                "call_id": tc.get("id"),
                "name": fn.get("name"),
                "arguments": fn.get("arguments") or "",
                "status": output_status,
            }
        )

    result["output"] = output
    result["usage"] = _usage_to_responses(openai_dict.get("usage") or {})
    if finish_reason == "length":
        result["status"] = "incomplete"
        result["incomplete_details"] = {"reason": "max_output_tokens"}
    else:
        result["status"] = "completed"
    return result


async def _openai_sse_to_responses_events(
    openai_body_iterator,
    body: Dict[str, Any],
) -> AsyncGenerator[bytes, None]:
    seq = 0

    def event(event_type: str, data: Dict[str, Any]) -> bytes:
        nonlocal seq
        seq += 1
        data = {"type": event_type, "sequence_number": seq, **data}
        return f"event: {event_type}\ndata: ".encode("utf-8") + _dumps_json_bytes(data) + b"\n\n"

    ids = _new_ids()
    response = _response_envelope(body, ids["response"], int(time.time()))
    wants_summary = bool((body.get("reasoning") or {}).get("summary"))
    response_started = False

    def start_response_events():
        nonlocal response_started
        if response_started:
            return
        response_started = True
        yield event("response.created", {"response": response})
        yield event("response.in_progress", {"response": response})

    output_index = -1
    current: Optional[tuple] = None
    finish_reason = None
    usage: Dict[str, Any] = {}
    failed_error: Optional[Dict[str, Any]] = None

    def close_current():
        nonlocal current
        if current is None:
            return
        kind, item = current
        current = None
        if kind == "message":
            text = item["content"][0]["text"]
            yield event(
                "response.output_text.done",
                {"item_id": item["id"], "output_index": output_index, "content_index": 0, "text": text},
            )
            yield event(
                "response.content_part.done",
                {
                    "item_id": item["id"],
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": text, "annotations": []},
                },
            )
        elif kind == "reasoning":
            text = item["summary"][0]["text"] if wants_summary else item["content"][0]["text"]
            if wants_summary:
                yield event(
                    "response.reasoning_summary_text.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "summary_index": 0,
                        "text": text,
                    },
                )
                yield event(
                    "response.reasoning_summary_part.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "summary_index": 0,
                        "part": {"type": "summary_text", "text": text},
                    },
                )
            else:
                yield event(
                    "response.reasoning_text.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    },
                )
                yield event(
                    "response.content_part.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "part": {"type": "reasoning_text", "text": text},
                    },
                )
        elif kind == "function_call":
            yield event(
                "response.function_call_arguments.done",
                {
                    "item_id": item["id"],
                    "output_index": output_index,
                    "name": item["name"],
                    "arguments": item["arguments"],
                },
            )
        item["status"] = "incomplete" if finish_reason == "length" else "completed"
        response["output"].append(item)
        yield event("response.output_item.done", {"output_index": output_index, "item": item})

    def open_item(kind: str, item: Dict[str, Any]):
        nonlocal current, output_index
        yield from close_current()
        output_index += 1
        current = (kind, item)
        if kind == "message":
            added_item = {**item, "content": []}
        elif kind == "reasoning":
            added_item = {**item, "summary": [], "content": []}
        else:
            added_item = item
        yield event("response.output_item.added", {"output_index": output_index, "item": added_item})
        if kind == "message":
            yield event(
                "response.content_part.added",
                {
                    "item_id": item["id"],
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            )
        elif kind == "reasoning":
            if wants_summary:
                yield event(
                    "response.reasoning_summary_part.added",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "summary_index": 0,
                        "part": {"type": "summary_text", "text": ""},
                    },
                )
            else:
                yield event(
                    "response.content_part.added",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "part": {"type": "reasoning_text", "text": ""},
                    },
                )

    async for raw_chunk in openai_body_iterator:
        if not raw_chunk:
            continue
        if isinstance(raw_chunk, dict):
            parsed_chunks = (raw_chunk,)
        else:
            if isinstance(raw_chunk, (bytes, bytearray)):
                raw_chunk = raw_chunk.decode("utf-8", errors="replace")
            parsed_chunks = []
            for line in raw_chunk.split("\n"):
                line = line.strip()
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: ") :]
                if payload == "[DONE]":
                    continue
                try:
                    parsed_chunks.append(json.loads(payload))
                except Exception:
                    logger.debug("Skipping non-JSON SSE payload: %r", payload)
                    continue

        for chunk in parsed_chunks:
            if "error" in chunk and "choices" not in chunk:
                failed_error = chunk["error"]
                break

            for e in start_response_events():
                yield e

            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

            reasoning_piece = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning_piece:
                if current is None or current[0] != "reasoning":
                    item = {
                        "type": "reasoning",
                        "id": f"rs_{uuid.uuid4().hex}",
                        "summary": [{"type": "summary_text", "text": ""}] if wants_summary else [],
                        "content": [] if wants_summary else [{"type": "reasoning_text", "text": ""}],
                        "status": "in_progress",
                    }
                    for e in open_item("reasoning", item):
                        yield e
                item = current[1]
                if wants_summary:
                    item["summary"][0]["text"] += reasoning_piece
                    yield event(
                        "response.reasoning_summary_text.delta",
                        {
                            "item_id": item["id"],
                            "output_index": output_index,
                            "summary_index": 0,
                            "delta": reasoning_piece,
                        },
                    )
                else:
                    item["content"][0]["text"] += reasoning_piece
                    yield event(
                        "response.reasoning_text.delta",
                        {
                            "item_id": item["id"],
                            "output_index": output_index,
                            "content_index": 0,
                            "delta": reasoning_piece,
                        },
                    )

            content_piece = delta.get("content")
            if content_piece:
                if current is None or current[0] != "message":
                    item = {
                        "type": "message",
                        "id": f"msg_{uuid.uuid4().hex}",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "", "annotations": []}],
                    }
                    for e in open_item("message", item):
                        yield e
                item = current[1]
                item["content"][0]["text"] += content_piece
                yield event(
                    "response.output_text.delta",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "delta": content_piece,
                    },
                )

            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name"):
                    item = {
                        "type": "function_call",
                        "id": f"fc_{uuid.uuid4().hex}",
                        "call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                        "name": fn["name"],
                        "arguments": "",
                        "status": "in_progress",
                    }
                    for e in open_item("function_call", item):
                        yield e
                args = fn.get("arguments")
                if args and current is not None and current[0] == "function_call":
                    item = current[1]
                    item["arguments"] += args
                    yield event(
                        "response.function_call_arguments.delta",
                        {"item_id": item["id"], "output_index": output_index, "delta": args},
                    )
        if failed_error is not None:
            break

    if failed_error is not None:
        for e in start_response_events():
            yield e
        response["status"] = "failed"
        error_code = "rate_limit_error" if is_rate_limit_error(failed_error) else "server_error"
        response["error"] = {"code": error_code, "message": failed_error.get("message", "generation failed")}
        yield event("response.failed", {"response": response})
        return

    for e in start_response_events():
        yield e

    for e in close_current():
        yield e

    response["usage"] = _usage_to_responses(usage)
    if finish_reason == "length":
        response["status"] = "incomplete"
        response["incomplete_details"] = {"reason": "max_output_tokens"}
        yield event("response.incomplete", {"response": response})
    else:
        response["status"] = "completed"
        yield event("response.completed", {"response": response})


async def responses_impl(raw_request: Request) -> Response:
    from .api_models import ChatCompletionRequest, ChatCompletionResponse
    from .api_openai import chat_completions_impl

    try:
        body = await raw_request.json()
    except Exception as exc:
        return create_error_response(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc}")
    if not isinstance(body, dict):
        return create_error_response(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object")

    if body.get("previous_response_id"):
        return create_error_response(
            HTTPStatus.BAD_REQUEST,
            "previous_response_id is not supported (this server is stateless); "
            "resend the full conversation in 'input' instead",
            param="previous_response_id",
        )
    if body.get("background"):
        return create_error_response(
            HTTPStatus.BAD_REQUEST, "background responses are not supported", param="background"
        )

    try:
        chat_dict = _responses_to_chat_request(body)
        chat_request = ChatCompletionRequest(**chat_dict)
    except ValueError as exc:
        return create_error_response(HTTPStatus.BAD_REQUEST, str(exc))
    except Exception as exc:
        logger.exception("Failed to translate Responses API request")
        return create_error_response(HTTPStatus.BAD_REQUEST, f"Invalid request: {exc}")

    downstream = await chat_completions_impl(chat_request, raw_request)

    if chat_request.stream:
        if not isinstance(downstream, CustomStreamingResponse):
            return downstream
        source_iterator = getattr(downstream, "_structured_chunk_iterator", None) or downstream.body_iterator
        return CustomStreamingResponse(
            close_on_exit(_openai_sse_to_responses_events(source_iterator, body), source_iterator),
            media_type="text/event-stream",
        )

    if not isinstance(downstream, ChatCompletionResponse):
        return downstream

    try:
        return JSONResponse(_chat_response_to_responses(downstream, body))
    except Exception as exc:
        logger.error("Failed to translate response to Responses API format: %s", exc, exc_info=True)
        return create_error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
