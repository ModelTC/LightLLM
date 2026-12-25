import asyncio

import pytest
import ujson as json

from lightllm.server.api_responses import (
    _chat_response_to_responses,
    _openai_sse_to_responses_events,
    _responses_to_chat_request,
)
from lightllm.server.api_models import ChatCompletionRequest


async def _chunks(*payloads):
    for payload in payloads:
        yield f"data: {json.dumps(payload)}\n\n"


def _collect_events(*payloads):
    async def collect():
        return [event async for event in _openai_sse_to_responses_events(_chunks(*payloads), {"input": "hi"})]

    raw_events = asyncio.run(collect())
    return [json.loads(event.decode().split("data: ", 1)[1]) for event in raw_events]


def test_function_call_arguments_done_includes_name():
    events = _collect_events(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                            }
                        ]
                    }
                }
            ]
        }
    )

    done = next(event for event in events if event["type"] == "response.function_call_arguments.done")
    assert done["name"] == "get_weather"


def test_content_array_function_output_is_preserved():
    request = _responses_to_chat_request(
        {
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [
                        {"type": "input_text", "text": "sunny"},
                        {"type": "input_image", "image_url": "https://example.com/weather.png"},
                    ],
                }
            ]
        }
    )

    assert request["messages"] == [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "sunny"},
                {"type": "image_url", "image_url": {"url": "https://example.com/weather.png"}},
            ],
        }
    ]


def test_text_only_content_reaches_the_chat_template_as_strings():
    # Text-only chat templates (Qwen3, DeepSeek-V3, Qwen3-Coder) concatenate content as a string.
    request = _responses_to_chat_request(
        {
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "<environment_context>"},
                        {"type": "input_text", "text": "List the files."},
                    ],
                },
                {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": '{"command": ["ls"]}'},
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [{"type": "input_text", "text": "a.py"}],
                },
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "One file."}]},
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "What is in it?"},
                        {"type": "input_image", "image_url": "https://example.com/a.png"},
                    ],
                },
            ]
        }
    )

    messages = request["messages"]
    assert messages[0] == {"role": "user", "content": "<environment_context>\nList the files."}
    assert messages[2] == {"role": "tool", "tool_call_id": "call_1", "content": "a.py"}
    assert messages[3] == {"role": "assistant", "content": "One file."}
    assert messages[4]["content"] == [
        {"type": "text", "text": "What is in it?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]
    ChatCompletionRequest(**request)


def test_replayed_function_call_preserves_content_after_validation():
    request = _responses_to_chat_request(
        {
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city":"Paris"}',
                }
            ]
        }
    )

    chat_request = ChatCompletionRequest(**request)
    message = chat_request.messages[0].model_dump(exclude_none=True)
    assert message["content"] == ""


def test_parallel_function_calls_share_one_assistant_message():
    request = _responses_to_chat_request(
        {
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_paris",
                    "name": "get_weather",
                    "arguments": '{"city":"Paris"}',
                },
                {
                    "type": "function_call",
                    "call_id": "call_tokyo",
                    "name": "get_weather",
                    "arguments": '{"city":"Tokyo"}',
                },
                {"type": "function_call_output", "call_id": "call_paris", "output": "sunny"},
                {"type": "function_call_output", "call_id": "call_tokyo", "output": "rainy"},
            ]
        }
    )

    assert request["messages"] == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_paris",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                },
                {
                    "id": "call_tokyo",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_paris", "content": "sunny"},
        {"role": "tool", "tool_call_id": "call_tokyo", "content": "rainy"},
    ]


@pytest.mark.parametrize(
    ("field", "part_type"),
    [("content", "reasoning_text"), ("summary", "summary_text")],
)
def test_replayed_reasoning_is_attached_to_assistant_tool_call(field, part_type):
    request = _responses_to_chat_request(
        {
            "input": [
                {
                    "type": "reasoning",
                    field: [{"type": part_type, "text": "I should check the weather."}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city":"Paris"}',
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
            ]
        }
    )

    assert request["messages"][0]["reasoning_content"] == "I should check the weather."
    assert request["messages"][0]["tool_calls"][0]["id"] == "call_1"
    assert len(request["messages"]) == 2


def test_replayed_reasoning_is_attached_to_assistant_message():
    request = _responses_to_chat_request(
        {
            "input": [
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "I found the answer."}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "It is sunny."}],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Thanks"}],
                },
            ]
        }
    )

    assert request["messages"] == [
        {
            "role": "assistant",
            "content": "It is sunny.",
            "reasoning_content": "I found the answer.",
        },
        {"role": "user", "content": "Thanks"},
    ]


def test_non_streamed_truncated_function_call_is_incomplete():
    response = _chat_response_to_responses(
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {"name": "get_weather", "arguments": '{"city":'},
                            }
                        ]
                    },
                }
            ]
        },
        {"input": "hi"},
    )

    assert response["status"] == "incomplete"
    assert response["output"][0]["status"] == "incomplete"


def test_streamed_truncated_function_call_is_incomplete():
    events = _collect_events(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {"name": "get_weather", "arguments": '{"city":'},
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    )

    item_done = next(event for event in events if event["type"] == "response.output_item.done")
    response_done = events[-1]
    assert item_done["item"]["status"] == "incomplete"
    assert response_done["type"] == "response.incomplete"
    assert response_done["response"]["output"][0]["status"] == "incomplete"


def test_streamed_message_adds_text_content_once():
    events = _collect_events({"choices": [{"delta": {"content": "hello"}, "finish_reason": "stop"}]})

    item_added = next(event for event in events if event["type"] == "response.output_item.added")
    part_added = next(event for event in events if event["type"] == "response.content_part.added")
    assert item_added["item"]["content"] == []
    assert part_added["part"] == {"type": "output_text", "text": "", "annotations": []}


def test_route_maps_downstream_value_error_to_bad_request(monkeypatch):
    from types import SimpleNamespace

    from lightllm.server import api_http, api_responses

    async def raise_value_error(raw_request):
        raise ValueError("Unrecognized image input.")

    monkeypatch.setattr(api_http, "get_env_start_args", lambda: SimpleNamespace(run_mode="normal"))
    monkeypatch.setattr(api_http.g_objs, "metric_client", SimpleNamespace(counter_inc=lambda *args: None))
    monkeypatch.setattr(api_responses, "responses_impl", raise_value_error)

    response = asyncio.run(api_http.openai_responses(None))
    assert response.status_code == 400


@pytest.mark.parametrize(
    "partial_payload",
    [
        {"choices": [{"delta": {"content": "partial"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {"name": "get_weather", "arguments": '{"city":'},
                            }
                        ]
                    }
                }
            ]
        },
    ],
)
def test_stream_failure_does_not_complete_partial_item(partial_payload):
    events = _collect_events(partial_payload, {"error": {"message": "generation failed"}})
    event_types = [event["type"] for event in events]

    assert "response.output_text.done" not in event_types
    assert "response.function_call_arguments.done" not in event_types
    assert "response.output_item.done" not in event_types
    assert event_types[-1] == "response.failed"


@pytest.mark.parametrize("effort", ["low", "medium", "high", "none", "minimal", "xhigh"])
def test_reasoning_effort_is_rejected(effort):
    with pytest.raises(ValueError, match="reasoning.effort is not supported"):
        _responses_to_chat_request({"input": "hi", "reasoning": {"effort": effort}})


def test_automatic_truncation_is_rejected():
    with pytest.raises(ValueError, match="truncation"):
        _responses_to_chat_request({"input": "hi", "truncation": "auto"})


def test_replayed_custom_tool_call_and_output_translate_cleanly():
    patch_text = "*** Begin Patch\n*** Update File: /tmp/foo.py\n@@\n-old\n+new\n*** End Patch\n"
    request = _responses_to_chat_request(
        {
            "input": [
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "Need to patch foo.py."}],
                },
                {
                    "type": "custom_tool_call",
                    "id": "ctc_1",
                    "call_id": "call_patch_1",
                    "name": "apply_patch",
                    "input": patch_text,
                    "status": "completed",
                },
                {
                    "type": "custom_tool_call_output",
                    "id": "ctco_1",
                    "call_id": "call_patch_1",
                    "output": "Success. Updated /tmp/foo.py",
                },
            ]
        }
    )

    assert len(request["messages"]) == 2
    assistant_msg, tool_msg = request["messages"]
    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["reasoning_content"] == "Need to patch foo.py."
    assert len(assistant_msg["tool_calls"]) == 1
    tc = assistant_msg["tool_calls"][0]
    assert tc["id"] == "call_patch_1"
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "apply_patch"
    assert json.loads(tc["function"]["arguments"]) == {"input": patch_text}
    assert tool_msg == {
        "role": "tool",
        "tool_call_id": "call_patch_1",
        "content": "Success. Updated /tmp/foo.py",
    }

    chat_request = ChatCompletionRequest(**request)
    assert len(chat_request.messages) == 2


@pytest.mark.parametrize(
    ("raw_input", "expected_input"),
    [
        (None, ""),
        ("*** Begin Patch\n*** End Patch\n", "*** Begin Patch\n*** End Patch\n"),
        ({"patch": "*** Begin Patch"}, {"patch": "*** Begin Patch"}),
    ],
)
def test_custom_tool_call_input_variants_fall_back_to_id(raw_input, expected_input):
    request = _responses_to_chat_request(
        {
            "input": [
                {
                    "type": "custom_tool_call",
                    "id": "ctc_1",
                    "name": "apply_patch",
                    "input": raw_input,
                }
            ]
        }
    )

    tool_call = request["messages"][0]["tool_calls"][0]
    assert tool_call["id"] == "ctc_1"
    assert tool_call["function"]["name"] == "apply_patch"
    assert json.loads(tool_call["function"]["arguments"]) == {"input": expected_input}
    ChatCompletionRequest(**request)


def test_custom_tool_call_parallel_with_function_call_and_multimodal_output():
    request = _responses_to_chat_request(
        {
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_fn",
                    "name": "exec_command",
                    "arguments": '{"cmd":"ls"}',
                },
                {
                    "type": "custom_tool_call",
                    "call_id": "call_custom",
                    "name": "apply_patch",
                    "input": None,
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_fn",
                    "output": "ok",
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_custom",
                    "output": [
                        {"type": "input_text", "text": "patched"},
                        {"type": "input_image", "image_url": "https://example.com/diff.png"},
                    ],
                },
            ]
        }
    )

    assert len(request["messages"]) == 3
    tool_calls = request["messages"][0]["tool_calls"]
    assert [tc["id"] for tc in tool_calls] == ["call_fn", "call_custom"]
    assert json.loads(tool_calls[1]["function"]["arguments"]) == {"input": ""}
    assert request["messages"][2] == {
        "role": "tool",
        "tool_call_id": "call_custom",
        "content": [
            {"type": "text", "text": "patched"},
            {"type": "image_url", "image_url": {"url": "https://example.com/diff.png"}},
        ],
    }
    ChatCompletionRequest(**request)


@pytest.mark.parametrize(
    ("item_type", "extra"),
    [
        ("function_call", {"arguments": '{"cmd":"ls"}'}),
        ("custom_tool_call", {"input": "*** Begin Patch\n*** End Patch\n"}),
    ],
)
def test_namespaced_tool_call_is_rejected(item_type, extra):
    with pytest.raises(ValueError, match="namespaced tool calls are not supported"):
        _responses_to_chat_request(
            {
                "input": [
                    {
                        "type": item_type,
                        "call_id": "call_1",
                        "name": "apply_patch",
                        "namespace": "repo_a",
                        **extra,
                    }
                ]
            }
        )
