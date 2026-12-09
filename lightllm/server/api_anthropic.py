"""Anthropic Messages API compatibility layer.

Translates incoming /v1/messages requests into LightLLM's internal chat
completions pipeline by delegating the hard parts (content-block parsing,
tool schema normalisation, stop-reason mapping) to LiteLLM's adapter.

The streaming path intercepts the OpenAI-format SSE stream from
chat_completions_impl and re-emits it as the Anthropic event sequence
(message_start, content_block_*, message_delta, message_stop).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import os
import select
import shutil
import subprocess
import tempfile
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
from collections import OrderedDict
from http import HTTPStatus
from threading import Lock
from typing import Any, Dict, Optional, Tuple

from fastapi import Request
from fastapi.responses import JSONResponse, Response

from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger

from .api_errors import is_rate_limit_error

logger = init_logger(__name__)

_cached_adapter: Any = None
_PDF_MAX_BYTES = 20 * 1024 * 1024
_PDF_MAX_DOCUMENTS = 20
_PDF_MAX_RENDER_PAGES = 20
_PDF_MAX_TEXT_BYTES = 10 * 1024 * 1024
_PDF_MAX_RENDER_DIMENSION = 2048
_PDF_MAX_RENDER_PAGE_BYTES = 10 * 1024 * 1024
_PDF_MAX_RENDERED_BYTES = 20 * 1024 * 1024
_PDF_MAX_CONVERTED_BYTES = 28 * 1024 * 1024
_PDF_SUBPROCESS_TIMEOUT_SECONDS = 30
_PDF_PARSING_ENV = "LIGHTLLM_ANTHROPIC_ENABLE_PDF_PARSING"
_PDF_REQUIRED_TOOLS = ("pdftotext", "pdftoppm", "pdfinfo")
_PDF_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024
_PDF_CACHE: OrderedDict[tuple[str, bytes, int], tuple[int, Any]] = OrderedDict()
_PDF_CACHE_BYTES = 0
_PDF_CACHE_LOCK = Lock()
_PDF_CACHE_MISS = object()


def get_anthropic_messages_adapter() -> Any:
    """Return a cached instance of LiteLLM's Anthropic<->OpenAI adapter.

    The returned object exposes ``translate_anthropic_to_openai`` and
    ``translate_openai_response_to_anthropic`` methods.
    """
    global _cached_adapter
    if _cached_adapter is not None:
        return _cached_adapter

    # Avoid blocking the event loop on an outbound GitHub cost-map fetch
    # in air-gapped or restricted container environments.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    try:
        from litellm.llms.anthropic.experimental_pass_through.adapters.transformation import (
            LiteLLMAnthropicMessagesAdapter,
        )
    except ImportError as exc:
        raise RuntimeError(
            "The Anthropic Messages API (/v1/messages) requires the 'litellm' package. "
            "Install it with: pip install 'lightllm[anthropic]' "
            "(or directly: pip install 'litellm>=1.52.0,<1.85'). "
            f"Original error: {exc}"
        ) from exc

    _cached_adapter = LiteLLMAnthropicMessagesAdapter()
    return _cached_adapter


# ---------------------------------------------------------------------------
# Request translation
# ---------------------------------------------------------------------------


def _preserve_replayed_thinking(openai_dict: Dict[str, Any]) -> None:
    """Move LiteLLM's thinking blocks to a field understood by LightLLM."""
    for message in openai_dict.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        thinking_blocks = message.pop("thinking_blocks", None)
        if not isinstance(thinking_blocks, list):
            continue
        reasoning_text = "".join(
            block.get("thinking", "")
            for block in thinking_blocks
            if isinstance(block, dict) and block.get("type") == "thinking" and isinstance(block.get("thinking"), str)
        )
        if reasoning_text and not message.get("reasoning_content"):
            message["reasoning_content"] = reasoning_text


def _normalize_anthropic_mid_system_content(content: Any) -> Any:
    """Convert Anthropic system message content (str or content blocks) to OpenAI format."""
    if isinstance(content, str) or content is None:
        return content or ""
    if not isinstance(content, list):
        return str(content)
    parts = []
    has_non_text = False
    for block in content:
        if isinstance(block, str):
            parts.append({"type": "text", "text": block})
        elif isinstance(block, dict):
            btype = block.get("type")
            if btype == "text":
                parts.append({"type": "text", "text": block.get("text") or ""})
            elif btype == "image":
                src = block.get("source") or {}
                if src.get("type") == "base64" and src.get("data"):
                    media_type = src.get("media_type") or "image/png"
                    url = f"data:{media_type};base64,{src['data']}"
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                    has_non_text = True
                elif src.get("type") == "url" and src.get("url"):
                    parts.append({"type": "image_url", "image_url": {"url": src["url"]}})
                    has_non_text = True
            elif "text" in block:
                parts.append({"type": "text", "text": block.get("text") or ""})
    if not has_non_text:
        return "\n\n".join(p["text"] for p in parts)
    return parts


def _anthropic_to_chat_request(anthropic_body: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Translate an Anthropic Messages request body into a dict suitable
    for constructing a LightLLM ``ChatCompletionRequest``.

    Returns ``(chat_request_dict, tool_name_mapping)``. The mapping must
    be passed back to ``_chat_response_to_anthropic`` so that tool names
    truncated by LiteLLM's 64-character limit can be restored.
    """
    adapter = get_anthropic_messages_adapter()

    # LiteLLM's Anthropic request schema does not accept the native
    # ``thinking`` parameter.  Translate it to the LightLLM controls before
    # handing the request to LiteLLM, then remove the Anthropic-only field.
    # This also makes the native Anthropic spelling behave the same as the
    # existing ``extra_body.chat_template_kwargs`` escape hatch.
    anthropic_body = dict(anthropic_body)
    thinking = anthropic_body.pop("thinking", None)
    if isinstance(thinking, dict) and thinking.get("type") in {"enabled", "disabled", "adaptive"}:
        extra_body = dict(anthropic_body.get("extra_body") or {})
        chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
        chat_template_kwargs["enable_thinking"] = thinking["type"] != "disabled"
        extra_body["chat_template_kwargs"] = chat_template_kwargs
        # Anthropic has a separate thinking content block, so make sure the
        # downstream response keeps reasoning separate from normal text.
        extra_body["separate_reasoning"] = True
        anthropic_body["extra_body"] = extra_body

    raw_tool_choice = anthropic_body.get("tool_choice")
    if isinstance(raw_tool_choice, str) and raw_tool_choice in {"auto", "any", "none"}:
        anthropic_body["tool_choice"] = {"type": raw_tool_choice}

    preserved_web_search_tools: list[tuple[int, Dict[str, Any]]] = []
    raw_tools = anthropic_body.get("tools")
    if isinstance(raw_tools, list):
        filtered_tools = []
        for tool in raw_tools:
            if isinstance(tool, dict) and tool.get("defer_loading") is True:
                continue
            if (
                isinstance(tool, dict)
                and tool.get("name") == "web_search"
                and "input_schema" in tool
                and not str(tool.get("type") or "").startswith("web_search_")
            ):
                preserved_web_search_tools.append(
                    (
                        len(filtered_tools),
                        {
                            "type": "function",
                            "function": {
                                "name": tool["name"],
                                "description": tool.get("description") or "",
                                "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                            },
                        },
                    )
                )
            filtered_tools.append(tool)
        anthropic_body["tools"] = filtered_tools

    mid_system_sentinels: Dict[str, Any] = {}
    raw_messages = anthropic_body.get("messages")
    if isinstance(raw_messages, list) and any(
        isinstance(m, dict) and m.get("role") == "system" for m in raw_messages
    ):
        sentinel_prefix = f"__LIGHTLLM_MID_SYSTEM_{uuid.uuid4().hex}_"
        rewritten_messages = []
        for idx, msg in enumerate(raw_messages):
            if isinstance(msg, dict) and msg.get("role") == "system":
                token = f"{sentinel_prefix}{idx}__"
                mid_system_sentinels[token] = _normalize_anthropic_mid_system_content(msg.get("content"))
                rewritten_messages.append({"role": "user", "content": token})
            else:
                rewritten_messages.append(msg)
        anthropic_body["messages"] = rewritten_messages

    _replace_anthropic_pdf_documents(anthropic_body)
    tool_result_image_urls = _tool_result_image_urls(anthropic_body)
    openai_request, tool_name_mapping = adapter.translate_anthropic_to_openai(anthropic_body)

    if hasattr(openai_request, "model_dump"):
        openai_dict = openai_request.model_dump(exclude_none=True)
    else:
        openai_dict = dict(openai_request)

    if mid_system_sentinels:
        for msg in openai_dict.get("messages") or []:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content in mid_system_sentinels:
                msg["role"] = "system"
                msg["content"] = mid_system_sentinels[content]

    if preserved_web_search_tools:
        existing_tools = list(openai_dict.get("tools") or [])
        existing_names = {
            (t.get("function") or {}).get("name") for t in existing_tools if isinstance(t, dict)
        }
        for insert_idx, tool_def in preserved_web_search_tools:
            if tool_def["function"]["name"] not in existing_names:
                existing_tools.insert(min(insert_idx, len(existing_tools)), tool_def)
                existing_names.add(tool_def["function"]["name"])
        openai_dict["tools"] = existing_tools

    _preserve_replayed_thinking(openai_dict)

    if "max_tokens" not in openai_dict and "max_completion_tokens" not in openai_dict:
        if "max_tokens" in anthropic_body:
            openai_dict["max_tokens"] = anthropic_body["max_tokens"]

    _restore_tool_result_image_urls(openai_dict, tool_result_image_urls)

    # Forward LightLLM-specific fields nested under ``extra_body`` (OpenAI SDK
    # convention) so clients hitting /v1/messages can reach ChatCompletionRequest
    # options Anthropic's own schema does not expose — notably chat_template_kwargs
    # for models with optional thinking modes (Qwen3, DeepSeek). Fields already
    # produced by the Anthropic->OpenAI translation take precedence; unknown keys
    # are silently dropped by Pydantic (extra='ignore').
    extra_body = anthropic_body.get("extra_body")
    if isinstance(extra_body, dict):
        for k, v in extra_body.items():
            openai_dict.setdefault(k, v)

    output_config = anthropic_body.get("output_config")
    if isinstance(output_config, dict):
        effort = output_config.get("effort")
        if effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"):
            openai_dict.setdefault("reasoning_effort", effort)

    _UNKNOWN_FIELDS = {"extra_body", "metadata", "anthropic_version", "cache_control"}
    dropped = [k for k in anthropic_body if k in _UNKNOWN_FIELDS]
    if dropped:
        logger.debug("Dropping Anthropic-only fields not forwarded to chat pipeline: %s", dropped)
    for key in dropped:
        openai_dict.pop(key, None)

    return openai_dict, tool_name_mapping


def _restore_tool_result_image_urls(openai_dict: Dict[str, Any], tool_result_image_urls: Dict[str, set[str]]) -> None:
    """LiteLLM flattens Anthropic tool_result image blocks into data URL text.

    LightLLM's multimodal path only sees OpenAI image_url content parts, so
    restore image-only tool results to that shape before constructing the
    ChatCompletionRequest.
    """
    for msg in openai_dict.get("messages") or []:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        if content not in tool_result_image_urls.get(msg.get("tool_call_id"), set()):
            continue
        msg["content"] = [{"type": "image_url", "image_url": {"url": content}}]


def _pdf_data_url_to_anthropic_parts(data_url: str, deadline: float | None = None) -> list[Dict[str, Any]]:
    _ensure_pdf_parsing_supported()
    pdf_bytes = _decode_pdf_data_url(data_url)
    if deadline is None:
        deadline = time.monotonic() + _PDF_SUBPROCESS_TIMEOUT_SECONDS
    page_count = _ensure_pdf_page_limit(pdf_bytes, deadline)
    return _pdf_bytes_to_anthropic_parts(pdf_bytes, page_count, deadline)


def _pdf_bytes_to_anthropic_parts(pdf_bytes: bytes, page_count: int, deadline: float) -> list[Dict[str, Any]]:
    if _is_vision_enabled():
        pages = _render_pdf_pages_to_png_b64(pdf_bytes, page_count, deadline)
        if pages:
            return [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": page}}
                for page in pages
            ]
    return [_pdf_bytes_to_text_part(pdf_bytes, deadline)]


def check_pdf_parsing_supported_at_startup() -> None:
    if _is_pdf_parsing_enabled():
        _ensure_pdf_tools_installed()


def _ensure_pdf_parsing_supported() -> None:
    if not _is_pdf_parsing_enabled():
        raise RuntimeError(
            f"PDF document parsing is disabled. Set {_PDF_PARSING_ENV}=1 to enable it; "
            "requires Poppler tools: pdftotext, pdftoppm, pdfinfo."
        )
    _ensure_pdf_tools_installed()


def _is_pdf_parsing_enabled() -> bool:
    return os.getenv(_PDF_PARSING_ENV, "False").upper() in {"1", "TRUE", "ON"}


def _ensure_pdf_tools_installed() -> None:
    missing = [tool for tool in _PDF_REQUIRED_TOOLS if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"PDF document parsing requires Poppler tools when {_PDF_PARSING_ENV}=1. "
            f"Missing: {', '.join(missing)}. Required: {', '.join(_PDF_REQUIRED_TOOLS)}."
        )


def _ensure_pdf_page_limit(pdf_bytes: bytes, deadline: float | None = None) -> int:
    page_count = _pdf_page_count(pdf_bytes, deadline)
    if page_count is None:
        raise ValueError("Unable to determine PDF page count")
    if page_count > _PDF_MAX_RENDER_PAGES:
        raise ValueError(
            f"PDF document has {page_count} pages and exceeds configured page limit of {_PDF_MAX_RENDER_PAGES}"
        )
    return page_count


def _pdf_page_count(pdf_bytes: bytes, deadline: float | None = None) -> int | None:
    pdfinfo = shutil.which("pdfinfo")
    if not pdfinfo:
        return None
    timeout = _remaining_pdf_time(deadline)
    if timeout <= 0:
        return None
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name
    try:
        try:
            proc = subprocess.run(
                [pdfinfo, tmp_path],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
        except Exception:
            return None
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    if proc.returncode != 0:
        return None
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        key, _, value = line.partition(":")
        if key == "Pages":
            try:
                return int(value.strip())
            except ValueError:
                return None
    return None


def _pdf_bytes_to_text_part(pdf_bytes: bytes, deadline: float | None = None) -> Dict[str, str]:
    text = _extract_pdf_text(pdf_bytes, deadline).strip()
    if not text:
        text = (
            "[PDF document attached, but no extractable text was found. "
            "This backend does not OCR scanned PDFs in the Anthropic adapter. "
            "Ask the client to read specific pages or use an OCR/vision-enabled backend.]"
        )
    return {"type": "text", "text": f"[PDF extracted text]\n{text}"}


def _is_vision_enabled() -> bool:
    try:
        args = get_env_start_args()
    except Exception:
        return False
    return bool(getattr(args, "enable_multimodal", False) and not getattr(args, "disable_vision", True))


def _decode_pdf_data_url(data_url: str) -> bytes:
    try:
        _, encoded = data_url.split("base64,", 1)
    except ValueError as exc:
        raise ValueError("Invalid base64 PDF document block") from exc
    if len(encoded) > ((_PDF_MAX_BYTES + 2) // 3 * 4 + 4):
        raise ValueError("PDF document block exceeds configured size limit")
    try:
        pdf_bytes = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise ValueError("Invalid base64 PDF document block") from exc
    if len(pdf_bytes) > _PDF_MAX_BYTES:
        raise ValueError("PDF document block exceeds configured size limit")
    return pdf_bytes


def _remaining_pdf_time(deadline: float | None) -> float:
    if deadline is None:
        return _PDF_SUBPROCESS_TIMEOUT_SECONDS
    return max(0.0, deadline - time.monotonic())


def _kill_pdf_process(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait()
    except OSError:
        pass


def _extract_pdf_text(pdf_bytes: bytes, deadline: float | None = None) -> str:
    key = _pdf_cache_key("text", pdf_bytes)
    cached = _pdf_cache_get(key)
    if cached is not _PDF_CACHE_MISS:
        return cached

    pdftotext = shutil.which("pdftotext")
    if not pdftotext:
        text = ""
    else:
        try:
            text = _extract_pdf_text_with_pdftotext(pdftotext, pdf_bytes, deadline)
        except Exception:
            text = ""
        text = text if text.strip() else ""
    if text:
        _pdf_cache_set(key, text)
    return text


def _extract_pdf_text_with_pdftotext(pdftotext: str, pdf_bytes: bytes, deadline: float | None = None) -> str:
    if deadline is None:
        deadline = time.monotonic() + _PDF_SUBPROCESS_TIMEOUT_SECONDS
    if _remaining_pdf_time(deadline) <= 0:
        return ""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name
    try:
        proc = subprocess.Popen(
            [pdftotext, "-layout", tmp_path, "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        try:
            output_parts = []
            output_size = 0
            while True:
                timeout = _remaining_pdf_time(deadline)
                if timeout <= 0:
                    _kill_pdf_process(proc)
                    return ""
                readable, _, _ = select.select([proc.stdout], [], [], timeout)
                if not readable:
                    _kill_pdf_process(proc)
                    return ""
                chunk = os.read(
                    proc.stdout.fileno(),
                    min(64 * 1024, _PDF_MAX_TEXT_BYTES + 1 - output_size),
                )
                if not chunk:
                    break
                output_parts.append(chunk)
                output_size += len(chunk)
                if output_size > _PDF_MAX_TEXT_BYTES:
                    _kill_pdf_process(proc)
                    return ""
            try:
                proc.wait(timeout=_remaining_pdf_time(deadline))
            except subprocess.TimeoutExpired:
                _kill_pdf_process(proc)
                return ""
        except Exception:
            _kill_pdf_process(proc)
            return ""
        finally:
            proc.stdout.close()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    if proc.returncode != 0:
        return ""
    output = b"".join(output_parts)
    return output.decode("utf-8", "replace")


def _render_pdf_pages_to_png_b64(
    pdf_bytes: bytes,
    page_count: int = _PDF_MAX_RENDER_PAGES,
    deadline: float | None = None,
) -> tuple[str, ...]:
    key = _pdf_cache_key("vision", pdf_bytes)
    cached = _pdf_cache_get(key)
    if cached is not _PDF_CACHE_MISS:
        return cached

    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        return ()
    if deadline is None:
        deadline = time.monotonic() + _PDF_SUBPROCESS_TIMEOUT_SECONDS
    timeout = _remaining_pdf_time(deadline)
    if timeout <= 0:
        return ()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name
    try:
        with tempfile.TemporaryDirectory() as out_dir:
            prefix = os.path.join(out_dir, "page")
            pages = []
            rendered_bytes = 0
            try:
                proc = subprocess.run(
                    [
                        pdftoppm,
                        "-png",
                        "-scale-to",
                        str(_PDF_MAX_RENDER_DIMENSION),
                        "-f",
                        "1",
                        "-l",
                        str(page_count),
                        tmp_path,
                        prefix,
                    ],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout,
                )
            except Exception:
                return ()
            if proc.returncode != 0:
                return ()
            for page_path in _rendered_pdf_page_paths(out_dir):
                try:
                    page_size = os.path.getsize(page_path)
                except OSError:
                    break
                if page_size > _PDF_MAX_RENDER_PAGE_BYTES or rendered_bytes + page_size > _PDF_MAX_RENDERED_BYTES:
                    return ()
                with open(page_path, "rb") as f:
                    page = f.read()
                if len(page) != page_size:
                    return ()
                rendered_bytes += page_size
                pages.append(base64.b64encode(page).decode("ascii"))
            pages = tuple(pages)
            if pages:
                _pdf_cache_set(key, pages)
            return pages
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _rendered_pdf_page_paths(out_dir: str) -> list[str]:
    numbered_paths = []
    for name in os.listdir(out_dir):
        if not name.startswith("page-") or not name.endswith(".png"):
            continue
        try:
            page_number = int(name[len("page-") : -len(".png")])
        except ValueError:
            continue
        numbered_paths.append((page_number, os.path.join(out_dir, name)))
    return [path for _, path in sorted(numbered_paths)]


def _pdf_cache_key(kind: str, pdf_bytes: bytes) -> tuple[str, bytes, int]:
    return (kind, hashlib.sha256(pdf_bytes).digest(), len(pdf_bytes))


def _pdf_cache_get(key: tuple[str, bytes, int]) -> Any:
    with _PDF_CACHE_LOCK:
        item = _PDF_CACHE.get(key)
        if item is None:
            return _PDF_CACHE_MISS
        _PDF_CACHE.move_to_end(key)
        return item[1]


def _pdf_cache_set(key: tuple[str, bytes, int], value: Any) -> None:
    global _PDF_CACHE_BYTES
    size = _pdf_cache_size(value)
    if size == 0 or size > _PDF_CACHE_MAX_BYTES:
        return
    with _PDF_CACHE_LOCK:
        old = _PDF_CACHE.pop(key, None)
        if old is not None:
            _PDF_CACHE_BYTES -= old[0]
        while _PDF_CACHE_BYTES + size > _PDF_CACHE_MAX_BYTES and _PDF_CACHE:
            _, (old_size, _) = _PDF_CACHE.popitem(last=False)
            _PDF_CACHE_BYTES -= old_size
        _PDF_CACHE[key] = (size, value)
        _PDF_CACHE_BYTES += size


def _pdf_cache_size(value: Any) -> int:
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, tuple):
        return sum(len(item.encode("utf-8")) for item in value if isinstance(item, str))
    return 0


def _clear_pdf_cache() -> None:
    global _PDF_CACHE_BYTES
    with _PDF_CACHE_LOCK:
        _PDF_CACHE.clear()
        _PDF_CACHE_BYTES = 0


_extract_pdf_text.cache_clear = _clear_pdf_cache
_render_pdf_pages_to_png_b64.cache_clear = _clear_pdf_cache


def _replace_anthropic_pdf_documents(anthropic_body: Dict[str, Any]) -> None:
    pdf_blocks = list(_iter_anthropic_pdf_documents(anthropic_body))
    if not pdf_blocks:
        return
    if any(block["source"].get("type") == "url" for block in pdf_blocks):
        raise ValueError("URL-backed PDF document blocks are not supported; send the PDF as base64 instead")
    _ensure_pdf_parsing_supported()
    if len(pdf_blocks) > _PDF_MAX_DOCUMENTS:
        raise ValueError(
            f"Request contains {len(pdf_blocks)} PDF documents and exceeds configured document limit "
            f"of {_PDF_MAX_DOCUMENTS}"
        )

    pdf_bytes_list = []
    total_bytes = 0
    for block in pdf_blocks:
        pdf_bytes = _decode_pdf_data_url(f"data:application/pdf;base64,{block['source']['data']}")
        total_bytes += len(pdf_bytes)
        if total_bytes > _PDF_MAX_BYTES:
            raise ValueError("PDF documents exceed configured request size limit")
        pdf_bytes_list.append(pdf_bytes)

    deadline = time.monotonic() + _PDF_SUBPROCESS_TIMEOUT_SECONDS
    page_counts = []
    total_pages = 0
    for pdf_bytes in pdf_bytes_list:
        page_count = _ensure_pdf_page_limit(pdf_bytes, deadline)
        total_pages += page_count
        if total_pages > _PDF_MAX_RENDER_PAGES:
            raise ValueError(
                f"PDF documents have {total_pages} pages and exceed configured request page limit "
                f"of {_PDF_MAX_RENDER_PAGES}"
            )
        page_counts.append(page_count)

    replacements = {}
    converted_bytes = 0
    for block, pdf_bytes, page_count in zip(pdf_blocks, pdf_bytes_list, page_counts):
        replacement = _pdf_bytes_to_anthropic_parts(pdf_bytes, page_count, deadline)
        converted_bytes += _pdf_converted_size(replacement)
        if converted_bytes > _PDF_MAX_CONVERTED_BYTES:
            raise ValueError("PDF conversions exceed configured request output size limit")
        replacements[id(block)] = replacement
    for message in anthropic_body.get("messages") or []:
        if isinstance(message, dict):
            _replace_pdf_documents_in_content(message.get("content"), replacements)


def _pdf_converted_size(parts: list[Dict[str, Any]]) -> int:
    size = 0
    for part in parts:
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            size += len(part["text"].encode("utf-8"))
            continue
        source = part.get("source")
        if (
            part.get("type") == "image"
            and isinstance(source, dict)
            and source.get("type") == "base64"
            and isinstance(source.get("data"), str)
        ):
            size += len(source["data"])
    return size


def _replace_pdf_documents_in_content(value: Any, replacements: Dict[int, list[Dict[str, Any]]]) -> None:
    if isinstance(value, list):
        new_items = []
        changed = False
        for item in value:
            replacement = replacements.get(id(item))
            if replacement is not None:
                new_items.extend(replacement)
                changed = True
            else:
                if isinstance(item, dict) and item.get("type") == "tool_result":
                    _replace_pdf_documents_in_content(item.get("content"), replacements)
                new_items.append(item)
        if changed:
            value[:] = new_items


def _iter_anthropic_pdf_documents(
    anthropic_body: Dict[str, Any],
):
    for message in anthropic_body.get("messages") or []:
        if isinstance(message, dict):
            yield from _iter_pdf_documents_in_content(message.get("content"))


def _iter_pdf_documents_in_content(value: Any):
    if not isinstance(value, list):
        return
    for item in value:
        if _is_anthropic_pdf_document(item):
            yield item
        elif isinstance(item, dict) and item.get("type") == "tool_result":
            yield from _iter_pdf_documents_in_content(item.get("content"))


def _tool_result_image_urls(anthropic_body: Dict[str, Any]) -> Dict[str, set[str]]:
    image_urls: Dict[str, set[str]] = {}
    for message in anthropic_body.get("messages") or []:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            tool_use_id = block.get("tool_use_id")
            content = block.get("content")
            if not isinstance(tool_use_id, str) or not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                source = item.get("source")
                if not isinstance(source, dict):
                    continue
                if source.get("type") == "url" and isinstance(source.get("url"), str) and source["url"]:
                    image_urls.setdefault(tool_use_id, set()).add(source["url"])
                elif (
                    source.get("type") == "base64"
                    and isinstance(source.get("media_type"), str)
                    and source["media_type"].startswith("image/")
                    and isinstance(source.get("data"), str)
                ):
                    image_urls.setdefault(tool_use_id, set()).add(
                        f"data:{source['media_type']};base64,{source['data']}"
                    )
    return image_urls


def _is_anthropic_pdf_document(value: Any) -> bool:
    if not isinstance(value, dict) or value.get("type") != "document":
        return False
    source = value.get("source")
    return isinstance(source, dict) and (
        (
            source.get("type") == "base64"
            and source.get("media_type") == "application/pdf"
            and isinstance(source.get("data"), str)
        )
        or (source.get("type") == "url" and isinstance(source.get("url"), str) and bool(source["url"]))
    )


# ---------------------------------------------------------------------------
# Response translation
# ---------------------------------------------------------------------------


_FINISH_REASON_TO_STOP_REASON = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    None: "end_turn",
}
_SYNTHETIC_THINKING_SIGNATURE = "lightllm"


def _extract_reasoning_text(openai_dict: Dict[str, Any]) -> str:
    """Return reasoning emitted by either of LightLLM's response fields."""
    choice = (openai_dict.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _prepend_thinking_block(result: Dict[str, Any], reasoning_text: str) -> None:
    """Expose OpenAI reasoning as the Anthropic extended-thinking block."""
    if not reasoning_text:
        return
    content = result.setdefault("content", [])
    if any(isinstance(block, dict) and block.get("type") == "thinking" for block in content):
        return
    content.insert(
        0,
        {
            "type": "thinking",
            "thinking": reasoning_text,
            "signature": _SYNTHETIC_THINKING_SIGNATURE,
        },
    )


def _extract_anthropic_usage_counts(usage: Any) -> Tuple[int, int, int]:
    """Translate an OpenAI usage dict to Anthropic ``(input_tokens, output_tokens, cache_read_input_tokens)``.

    Anthropic's Messages API defines ``input_tokens`` as non-cached input tokens so that
    ``input_tokens + cache_read_input_tokens + cache_creation_input_tokens == prompt_tokens``.
    """
    if not isinstance(usage, dict):
        return 0, 0, 0
    try:
        prompt_tokens = max(0, int(usage.get("prompt_tokens") or 0))
    except (TypeError, ValueError):
        prompt_tokens = 0
    try:
        output_tokens = max(0, int(usage.get("completion_tokens") or 0))
    except (TypeError, ValueError):
        output_tokens = 0
    details = usage.get("prompt_tokens_details")
    raw_cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    try:
        cached_tokens = max(0, int(raw_cached or 0))
    except (TypeError, ValueError):
        cached_tokens = 0
    if cached_tokens > prompt_tokens:
        cached_tokens = prompt_tokens
    return prompt_tokens - cached_tokens, output_tokens, cached_tokens


def _chat_response_to_anthropic(
    chat_response: Any,
    tool_name_mapping: Dict[str, str],
    requested_model: str,
) -> Dict[str, Any]:
    """Wrap a LightLLM ``ChatCompletionResponse`` into an Anthropic
    Messages response dict.

    LiteLLM's ``translate_openai_response_to_anthropic`` requires a
    ``litellm.ModelResponse`` object (discovered via Task 3's characterisation
    test). We construct one from the LightLLM response's dict form.
    """
    adapter = get_anthropic_messages_adapter()
    if hasattr(chat_response, "model_dump"):
        openai_dict = chat_response.model_dump(exclude_none=True)
    else:
        openai_dict = dict(chat_response)
    reasoning_text = _extract_reasoning_text(openai_dict)

    # LiteLLM currently consumes ``reasoning_content`` but not LightLLM's
    # legacy ``reasoning`` field.  Normalise both names before translation;
    # the post-translation guard below covers adapters that drop the field.
    if reasoning_text:
        message = ((openai_dict.get("choices") or [{}])[0]).get("message") or {}
        message.setdefault("reasoning_content", reasoning_text)

    try:
        # Lazy import so this module stays importable when litellm is absent.
        from litellm import ModelResponse  # type: ignore

        model_response = ModelResponse(**openai_dict)
        anthropic_obj = adapter.translate_openai_response_to_anthropic(model_response, tool_name_mapping)
    except Exception as exc:
        logger.warning("LiteLLM response translation failed (%s); using fallback", exc)
        return _fallback_openai_to_anthropic(openai_dict, requested_model)

    if hasattr(anthropic_obj, "model_dump"):
        result = anthropic_obj.model_dump(exclude_none=True)
    else:
        result = dict(anthropic_obj)

    result = _normalize_anthropic_response(result, requested_model, openai_usage=openai_dict.get("usage"))
    _prepend_thinking_block(result, reasoning_text)
    return result


def _normalize_anthropic_response(
    result: Dict[str, Any],
    requested_model: str,
    openai_usage: Any = None,
) -> Dict[str, Any]:
    """Cosmetic clean-ups applied to every non-streaming Anthropic response:

    - echo the client-supplied model name (LiteLLM sometimes emits the
      upstream model id instead);
    - force the Anthropic ``msg_`` id prefix (LiteLLM passes LightLLM's
      raw numeric request id through, which confuses strict clients);
    - set default ``type`` / ``role`` / ``stop_sequence`` when missing;
    - drop empty text blocks (LiteLLM sometimes produces a leading
      ``{"type":"text","text":""}`` before a tool_use block);
    - strip the LiteLLM-specific ``provider_specific_fields`` leak from
      every content block.
    """
    result["model"] = requested_model

    if not str(result.get("id", "")).startswith("msg_"):
        result["id"] = f"msg_{uuid.uuid4().hex[:24]}"
    result.setdefault("type", "message")
    result.setdefault("role", "assistant")
    result.setdefault("stop_sequence", None)

    cleaned_content = []
    for block in result.get("content") or []:
        if not isinstance(block, dict):
            cleaned_content.append(block)
            continue
        if block.get("type") == "text" and not block.get("text"):
            continue
        if block.get("type") == "thinking":
            signature = block.get("signature")
            if not isinstance(signature, str) or not signature:
                block["signature"] = _SYNTHETIC_THINKING_SIGNATURE
        block.pop("provider_specific_fields", None)
        cleaned_content.append(block)
    result["content"] = cleaned_content

    if isinstance(openai_usage, dict) and openai_usage:
        input_tokens, output_tokens, cached_tokens = _extract_anthropic_usage_counts(openai_usage)
        usage_out = result.get("usage")
        if not isinstance(usage_out, dict):
            usage_out = {}
            result["usage"] = usage_out
        usage_out["input_tokens"] = input_tokens
        usage_out["output_tokens"] = output_tokens
        usage_out["cache_creation_input_tokens"] = 0
        usage_out["cache_read_input_tokens"] = cached_tokens

    return result


def _fallback_openai_to_anthropic(openai_dict: Dict[str, Any], requested_model: str) -> Dict[str, Any]:
    """Minimal hand-built OpenAI->Anthropic translation for text-only responses.

    Used only when LiteLLM's adapter raises on the response path. Does
    not support tool_use; errors out loudly if tool calls are present
    since silently dropping them would corrupt the response.
    """
    choice = (openai_dict.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    if message.get("tool_calls"):
        raise RuntimeError("Fallback translator cannot handle tool_calls; LiteLLM adapter path is required.")
    text = message.get("content") or ""
    reasoning_text = _extract_reasoning_text(openai_dict)
    content = []
    if reasoning_text:
        content.append(
            {
                "type": "thinking",
                "thinking": reasoning_text,
                "signature": _SYNTHETIC_THINKING_SIGNATURE,
            }
        )
    if text:
        content.append({"type": "text", "text": text})
    input_tokens, output_tokens, cached_tokens = _extract_anthropic_usage_counts(openai_dict.get("usage"))
    finish_reason = choice.get("finish_reason")
    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content,
        "stop_reason": _FINISH_REASON_TO_STOP_REASON.get(finish_reason, "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached_tokens,
        },
    }


# ---------------------------------------------------------------------------
# Streaming bridge
# ---------------------------------------------------------------------------


def _sse_event(event_type: str, data_obj: Dict[str, Any]) -> bytes:
    """Encode an Anthropic-style SSE event."""
    return f"event: {event_type}\ndata: ".encode("utf-8") + _dumps_json_bytes(data_obj) + b"\n\n"


def _content_block_close_events(current_open: tuple[str, int]) -> list[bytes]:
    """Return the protocol events required to close an Anthropic block."""
    block_type, block_index = current_open
    events = []
    if block_type == "thinking":
        events.append(
            _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": block_index,
                    "delta": {
                        "type": "signature_delta",
                        "signature": _SYNTHETIC_THINKING_SIGNATURE,
                    },
                },
            )
        )
    events.append(
        _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": block_index},
        )
    )
    return events


def _anthropic_error_type(error: Dict[str, Any]) -> str:
    error_type = error.get("type")
    if is_rate_limit_error(error):
        return "rate_limit_error"
    if error_type == "invalid_request_error":
        return error_type
    return "api_error"


async def _openai_sse_to_anthropic_events(
    openai_body_iterator,
    requested_model: str,
    message_id: str,
    initial_prompt_usage: Optional[Dict[str, Any]] = None,
):
    """Async generator: consume OpenAI-format SSE bytes and yield
    Anthropic-format SSE event bytes.

    Handles both text deltas (emitted as text_delta content blocks) and
    tool-call deltas (emitted as tool_use content blocks whose arguments
    stream as input_json_delta events). Anthropic's protocol opens one
    content block at a time — when switching between a text block and a
    tool_use block (or between tool_use blocks) the current block is
    closed before the next is opened.
    """
    message_started = False
    next_content_index = 0

    # Currently open content block, if any.
    # current_open is either None or a tuple
    # ("thinking"|"text"|"tool_use", anthropic_index).
    current_open = None

    text_block_index = None  # Anthropic index of the active text block.

    # Per-tool-call state keyed by OpenAI streaming tool_calls[i].index.
    # Each entry: {anthropic_index, id, name, started, buffered_args}
    tool_state: Dict[int, Dict[str, Any]] = {}

    final_stop_reason = "end_turn"
    final_output_tokens = 0
    final_input_tokens = 0
    final_cached_tokens = 0
    saw_usage_chunk = False

    _OPENAI_TO_ANTHROPIC_STOP = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
    }

    async for raw_chunk in openai_body_iterator:
        if not raw_chunk:
            continue
        if isinstance(raw_chunk, dict):
            parsed_chunks = (raw_chunk,)
        else:
            # chat_completions_impl yields bytes/str ("data: {...}\n\n") when invoked
            # via legacy/test SSE mocks; normalise to str and split lines.
            if isinstance(raw_chunk, (bytes, bytearray)):
                raw_chunk = raw_chunk.decode("utf-8", errors="replace")
            parsed_chunks = []
            for line in raw_chunk.split("\n"):
                line = line.strip()
                if not line or not line.startswith("data: "):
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
                error = chunk["error"]
                yield _sse_event(
                    "error",
                    {
                        "type": "error",
                        "error": {
                            "type": _anthropic_error_type(error),
                            "message": error.get("message", "generation failed"),
                        },
                    },
                )
                return

            # final_output_tokens is sourced exclusively from the trailing usage
            # chunk emitted by chat_completions_impl; we intentionally do not
            # estimate it per delta because that would diverge from the
            # tokenizer-accurate count on any upstream change.
            usage = chunk.get("usage")
            if isinstance(usage, dict) and usage:
                inp_tokens, out_tokens, cached_tokens = _extract_anthropic_usage_counts(usage)
                final_input_tokens = inp_tokens
                final_cached_tokens = cached_tokens
                if usage.get("completion_tokens") is not None:
                    final_output_tokens = out_tokens
                saw_usage_chunk = True

            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            finish_reason = choice.get("finish_reason")

            # Emit message_start the first time we see any content. When backed by
            # chat_completions_impl's structured stream, initial_prompt_usage is
            # already populated from the first token's metadata (prompt_tokens and
            # prompt_cache_len) without buffering any extra chunks.
            if not message_started:
                message_started = True
                if not saw_usage_chunk and isinstance(initial_prompt_usage, dict):
                    init_inp, _, init_cached = _extract_anthropic_usage_counts(
                        {
                            "prompt_tokens": initial_prompt_usage.get("prompt_tokens", 0),
                            "prompt_tokens_details": {
                                "cached_tokens": initial_prompt_usage.get("cached_tokens", 0),
                            },
                        }
                    )
                    final_input_tokens = init_inp
                    final_cached_tokens = init_cached
                yield _sse_event(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": message_id,
                            "type": "message",
                            "role": "assistant",
                            "model": requested_model,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {
                                "input_tokens": final_input_tokens,
                                "output_tokens": 0,
                                "cache_creation_input_tokens": 0,
                                "cache_read_input_tokens": final_cached_tokens,
                            },
                        },
                    },
                )

            # ---- Thinking delta ----
            reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning_piece:
                if current_open is None or current_open[0] != "thinking":
                    if current_open is not None:
                        for event in _content_block_close_events(current_open):
                            yield event
                    thinking_block_index = next_content_index
                    next_content_index += 1
                    current_open = ("thinking", thinking_block_index)
                    yield _sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": thinking_block_index,
                            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                        },
                    )
                yield _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": current_open[1],
                        "delta": {"type": "thinking_delta", "thinking": reasoning_piece},
                    },
                )

            # ---- Text delta ----
            content_piece = delta.get("content")
            if content_piece:
                if current_open is None or current_open[0] != "text":
                    if current_open is not None:
                        for event in _content_block_close_events(current_open):
                            yield event
                    text_block_index = next_content_index
                    next_content_index += 1
                    current_open = ("text", text_block_index)
                    yield _sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": text_block_index,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                yield _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": text_block_index,
                        "delta": {"type": "text_delta", "text": content_piece},
                    },
                )

            # ---- Tool-call deltas ----
            for tc in delta.get("tool_calls") or []:
                tc_idx = tc.get("index", 0)
                fn = tc.get("function") or {}
                state = tool_state.setdefault(
                    tc_idx,
                    {
                        "anthropic_index": None,
                        "id": None,
                        "name": None,
                        "started": False,
                        "buffered_args": "",
                    },
                )
                if tc.get("id"):
                    state["id"] = tc["id"]
                if fn.get("name"):
                    state["name"] = fn["name"]
                new_args = fn.get("arguments") or ""

                if not state["started"]:
                    # Buffer args until we know the tool name (required for
                    # content_block_start).
                    state["buffered_args"] += new_args
                    if not state["name"]:
                        continue
                    # Close whatever block is currently open (text or a
                    # previous tool_use) before opening this one.
                    if current_open is not None:
                        for event in _content_block_close_events(current_open):
                            yield event
                    state["anthropic_index"] = next_content_index
                    next_content_index += 1
                    current_open = ("tool_use", state["anthropic_index"])
                    state["started"] = True
                    yield _sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": state["anthropic_index"],
                            "content_block": {
                                "type": "tool_use",
                                "id": state["id"] or f"toolu_{uuid.uuid4().hex[:24]}",
                                "name": state["name"],
                                "input": {},
                            },
                        },
                    )
                    if state["buffered_args"]:
                        yield _sse_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": state["anthropic_index"],
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": state["buffered_args"],
                                },
                            },
                        )
                        state["buffered_args"] = ""
                else:
                    # Already started. A delta for this tool-call index may
                    # arrive after a later tool-call has opened its own block.
                    # Anthropic's protocol forbids emitting deltas against a
                    # non-open index, so close whatever is currently open and
                    # reopen THIS block before emitting.
                    if new_args:
                        if current_open is None or current_open != ("tool_use", state["anthropic_index"]):
                            if current_open is not None:
                                for event in _content_block_close_events(current_open):
                                    yield event
                            current_open = ("tool_use", state["anthropic_index"])
                            yield _sse_event(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": state["anthropic_index"],
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": state["id"] or f"toolu_{uuid.uuid4().hex[:24]}",
                                        "name": state["name"],
                                        "input": {},
                                    },
                                },
                            )
                        yield _sse_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": state["anthropic_index"],
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": new_args,
                                },
                            },
                        )

            if finish_reason:
                final_stop_reason = _OPENAI_TO_ANTHROPIC_STOP.get(finish_reason, "end_turn")

    # Close any still-open content block.
    if current_open is not None:
        for event in _content_block_close_events(current_open):
            yield event

    # message_delta carries the final stop_reason and cumulative usage.
    if message_started:
        yield _sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": final_stop_reason, "stop_sequence": None},
                "usage": {
                    "input_tokens": final_input_tokens,
                    "output_tokens": final_output_tokens,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": final_cached_tokens,
                },
            },
        )
        yield _sse_event("message_stop", {"type": "message_stop"})


# ---------------------------------------------------------------------------
# Error response helper
# ---------------------------------------------------------------------------


# HTTP status → Anthropic error type. Derived from
# https://docs.anthropic.com/en/api/errors ; values outside this map fall
# back to "api_error".
_STATUS_TO_ERROR_TYPE = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    500: "api_error",
    529: "overloaded_error",
}


def _anthropic_error_response(status: HTTPStatus, message: str) -> JSONResponse:
    """Return an Anthropic-shaped error envelope.

    Anthropic clients (including Claude Code) parse the {"type":"error",
    "error":{"type":..., "message":...}} shape; the OpenAI-style envelope
    from create_error_response hides the real message from them.
    """
    err_type = _STATUS_TO_ERROR_TYPE.get(int(status), "api_error")
    return JSONResponse(
        {"type": "error", "error": {"type": err_type, "message": message}},
        status_code=int(status),
    )


def _rewrap_openai_error_as_anthropic(resp: JSONResponse) -> JSONResponse:
    """Convert an OpenAI-format JSONResponse produced by create_error_response
    into Anthropic's error envelope. Best-effort: if we can't decode the body
    we leave the response alone so the caller still sees something."""
    try:
        body = json.loads(bytes(resp.body).decode("utf-8"))
        inner = (body or {}).get("error") or {}
        message = inner.get("message") or "request failed"
    except Exception:
        return resp
    return _anthropic_error_response(HTTPStatus(resp.status_code), message)


# ---------------------------------------------------------------------------
# HTTP entry point
# ---------------------------------------------------------------------------


async def anthropic_messages_impl(raw_request: Request) -> Response:
    # Lazy imports to avoid pulling in heavy server deps at module import time.
    from .api_models import ChatCompletionRequest, ChatCompletionResponse
    from .api_openai import chat_completions_impl

    try:
        raw_body = await raw_request.json()
    except Exception as exc:
        return _anthropic_error_response(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc}")

    if not isinstance(raw_body, dict):
        return _anthropic_error_response(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object")

    requested_model = raw_body.get("model", "default")
    is_stream = bool(raw_body.get("stream"))

    try:
        chat_dict, tool_name_mapping = await asyncio.to_thread(_anthropic_to_chat_request, raw_body)
    except Exception as exc:
        logger.exception("Failed to translate Anthropic request")
        return _anthropic_error_response(HTTPStatus.BAD_REQUEST, f"Request translation failed: {exc}")

    # Force the downstream path to stream if the client asked for stream.
    chat_dict["stream"] = is_stream

    try:
        chat_request = ChatCompletionRequest(**chat_dict)
    except Exception as exc:
        logger.exception("Failed to build ChatCompletionRequest")
        return _anthropic_error_response(HTTPStatus.BAD_REQUEST, f"Invalid request after translation: {exc}")

    downstream = await chat_completions_impl(chat_request, raw_request)

    if is_stream:
        from .api_stream_obj import CustomStreamingResponse, close_on_exit

        if not isinstance(downstream, CustomStreamingResponse):
            # chat_completions_impl returned an OpenAI-format error — rewrap it.
            if isinstance(downstream, JSONResponse):
                return _rewrap_openai_error_as_anthropic(downstream)
            return downstream

        message_id = f"msg_{uuid.uuid4().hex[:24]}"
        source_iterator = getattr(downstream, "_structured_chunk_iterator", None) or downstream.body_iterator
        anthropic_stream = _openai_sse_to_anthropic_events(
            source_iterator,
            requested_model=requested_model,
            message_id=message_id,
            initial_prompt_usage=getattr(downstream, "_stream_prompt_usage", None),
        )
        return CustomStreamingResponse(
            close_on_exit(anthropic_stream, source_iterator), media_type="text/event-stream"
        )

    if not isinstance(downstream, ChatCompletionResponse):
        if isinstance(downstream, JSONResponse):
            return _rewrap_openai_error_as_anthropic(downstream)
        return downstream

    try:
        anthropic_dict = _chat_response_to_anthropic(downstream, tool_name_mapping, requested_model)
    except Exception as exc:
        logger.error("Failed to translate response to Anthropic format: %s", exc)
        return _anthropic_error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
    return JSONResponse(anthropic_dict)


async def anthropic_count_tokens_impl(raw_request: Request) -> Response:
    """Count the fully rendered input for Anthropic's Messages API."""
    from .api_http import g_objs
    from .api_models import ChatCompletionRequest
    from .api_openai import _build_multimodal_params, _select_chat_template_tools
    from .build_prompt import build_prompt
    from .core.objs.sampling_params import SamplingParams

    raw_body = await raw_request.json()
    # LiteLLM validates the body as a Messages creation request, where
    # max_tokens is required. Anthropic's count_tokens request omits it;
    # the value has no effect on prompt rendering, so provide a sentinel.
    raw_body.setdefault("max_tokens", 1)
    chat_dict, _ = await asyncio.to_thread(_anthropic_to_chat_request, raw_body)
    chat_request = ChatCompletionRequest(**chat_dict)

    multimodal_params = _build_multimodal_params(chat_request)
    prompt = await build_prompt(chat_request, _select_chat_template_tools(chat_request))
    await multimodal_params.verify_and_preload(raw_request)

    sampling_params = SamplingParams()
    sampling_params.init(tokenizer=g_objs.httpserver_manager.tokenizer, add_special_tokens=False)
    input_tokens = g_objs.httpserver_manager.tokens(
        prompt,
        multimodal_params,
        sampling_params,
        {"add_special_tokens": False},
    )

    return JSONResponse(
        {
            "input_tokens": input_tokens,
            "context_management": {"original_input_tokens": input_tokens},
        }
    )
