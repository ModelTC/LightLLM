import asyncio
from typing import Any, Dict, List, Tuple

import pytest
import ujson as json

from lightllm.server.api_anthropic import (
    _fallback_openai_to_anthropic,
    _normalize_anthropic_response,
    _openai_sse_to_anthropic_events,
)


async def _chunks(*payloads: Dict[str, Any]):
    for payload in payloads:
        yield f"data: {json.dumps(payload)}\n\n"


def _collect_events(*payloads: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    async def collect() -> List[bytes]:
        return [
            event
            async for event in _openai_sse_to_anthropic_events(
                _chunks(*payloads),
                requested_model="test-model",
                message_id="msg_test",
            )
        ]

    events = []
    for raw in asyncio.run(collect()):
        text = raw.decode("utf-8")
        event_type = text.split("event: ", 1)[1].split("\n", 1)[0]
        data = json.loads(text.split("data: ", 1)[1])
        events.append((event_type, data))
    return events


@pytest.mark.parametrize(
    ("usage", "expected_input", "expected_output", "expected_cached", "expected_total"),
    [
        (None, 0, 0, 0, 0),
        ({}, 0, 0, 0, 0),
        ({"prompt_tokens": 100, "completion_tokens": 12}, 100, 12, 0, 100),
        (
            {"prompt_tokens": 100, "completion_tokens": 12, "prompt_tokens_details": None},
            100,
            12,
            0,
            100,
        ),
        (
            {
                "prompt_tokens": 100,
                "completion_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            100,
            12,
            0,
            100,
        ),
        (
            {
                "prompt_tokens": 100,
                "completion_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 64},
            },
            36,
            12,
            64,
            100,
        ),
        (
            {
                "prompt_tokens": 100,
                "completion_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 150},
            },
            0,
            12,
            100,
            100,
        ),
    ],
)
def test_fallback_non_streaming_usage_counts(
    usage: Any,
    expected_input: int,
    expected_output: int,
    expected_cached: int,
    expected_total: int,
) -> None:
    openai_dict: Dict[str, Any] = {
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
    }
    if usage is not None:
        openai_dict["usage"] = usage

    response = _fallback_openai_to_anthropic(openai_dict, requested_model="test-model")
    out = response["usage"]

    assert out == {
        "input_tokens": expected_input,
        "output_tokens": expected_output,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": expected_cached,
    }
    assert out["input_tokens"] + out["cache_read_input_tokens"] + out["cache_creation_input_tokens"] == expected_total


def test_normalize_anthropic_response_overrides_adapter_usage() -> None:
    result = {
        "id": "msg_123",
        "model": "upstream-model",
        "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 100, "output_tokens": 8},
    }
    openai_usage = {
        "prompt_tokens": 100,
        "completion_tokens": 8,
        "prompt_tokens_details": {"cached_tokens": 75},
    }

    normalized = _normalize_anthropic_response(result, "client-model", openai_usage=openai_usage)

    assert normalized["model"] == "client-model"
    assert normalized["usage"] == {
        "input_tokens": 25,
        "output_tokens": 8,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 75,
    }


def test_normalize_anthropic_response_preserves_usage_when_openai_usage_empty() -> None:
    result = {
        "id": "msg_123",
        "model": "client-model",
        "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    normalized = _normalize_anthropic_response(result, "client-model", openai_usage={})

    assert normalized["usage"] == {"input_tokens": 10, "output_tokens": 5}


@pytest.mark.parametrize(
    ("cached_tokens", "expected_input", "expected_cached"),
    [
        (0, 120, 0),
        (80, 40, 80),
        (200, 0, 120),
    ],
)
def test_stream_message_delta_restores_cached_usage(
    cached_tokens: int,
    expected_input: int,
    expected_cached: int,
) -> None:
    events = _collect_events(
        {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 7,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        },
    )

    message_start = next(data for etype, data in events if etype == "message_start")
    message_delta = next(data for etype, data in events if etype == "message_delta")

    assert message_start["message"]["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    assert message_delta["usage"] == {
        "input_tokens": expected_input,
        "output_tokens": 7,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": expected_cached,
    }
    total = (
        message_delta["usage"]["input_tokens"]
        + message_delta["usage"]["cache_read_input_tokens"]
        + message_delta["usage"]["cache_creation_input_tokens"]
    )
    assert total == 120


def test_stream_usage_before_content_populates_message_start_and_delta() -> None:
    events = _collect_events(
        {
            "choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 20},
            },
        }
    )

    message_start = next(data for etype, data in events if etype == "message_start")
    message_delta = next(data for etype, data in events if etype == "message_delta")

    assert message_start["message"]["usage"] == {
        "input_tokens": 30,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 20,
    }
    assert message_delta["usage"] == {
        "input_tokens": 30,
        "output_tokens": 3,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 20,
    }


def test_stream_empty_usage_and_missing_completion_tokens() -> None:
    events = _collect_events(
        {"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}], "usage": {}},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 40,
                "completion_tokens": 9,
                "prompt_tokens_details": {"cached_tokens": 10},
            },
        },
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": 10},
            },
        },
    )

    message_delta = next(data for etype, data in events if etype == "message_delta")
    assert message_delta["usage"] == {
        "input_tokens": 30,
        "output_tokens": 9,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 10,
    }
