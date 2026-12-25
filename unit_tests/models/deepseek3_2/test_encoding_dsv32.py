from types import SimpleNamespace

import pytest

from lightllm.models.deepseek3_2.encoding_dsv32 import (
    drop_thinking_messages,
    encode_messages,
    render_message,
)
from lightllm.models.deepseek3_2.tokenizer import DeepSeekV32Tokenizer


def test_render_message_accepts_reasoning_content_fallback():
    messages = [
        {"role": "user", "content": "Solve 1 + 1"},
        {
            "role": "assistant",
            "reasoning_content": "Compute the sum of integers.",
            "content": "2",
        },
    ]

    rendered = render_message(1, messages, thinking_mode="thinking")
    assert "Compute the sum of integers." in rendered
    assert "</think>" in rendered
    assert "2" in rendered


def test_render_message_prefers_reasoning_over_reasoning_content():
    messages = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "reasoning": "primary reasoning",
            "reasoning_content": "fallback reasoning",
            "content": "Hello",
        },
    ]

    rendered = render_message(1, messages, thinking_mode="thinking")
    assert "primary reasoning" in rendered
    assert "fallback reasoning" not in rendered


def test_render_message_still_rejects_missing_reasoning_after_last_user():
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]

    with pytest.raises(ValueError, match="invalid message without reasoning/tool_calls"):
        render_message(1, messages, thinking_mode="thinking")


def test_encode_messages_and_drop_thinking_handle_reasoning_content():
    messages = [
        {"role": "user", "content": "Previous turn"},
        {
            "role": "assistant",
            "reasoning_content": "old private chain of thought",
            "content": "Old answer",
        },
        {"role": "user", "content": "What is the weather?"},
        {
            "role": "assistant",
            "reasoning": None,
            "reasoning_content": "Need to call get_weather first.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": '{"temp": 72}',
        },
        {
            "role": "assistant",
            "reasoning_content": "Observed 72F from tool response.",
            "content": "It is 72F in NYC.",
        },
    ]

    stripped = drop_thinking_messages(messages)
    assert "reasoning_content" not in stripped[1]
    assert "reasoning_content" in messages[1]
    assert stripped[3]["reasoning_content"] == "Need to call get_weather first."
    assert stripped[5]["reasoning_content"] == "Observed 72F from tool response."

    encoded = encode_messages(messages, thinking_mode="thinking", drop_thinking=True)
    assert "old private chain of thought" not in encoded
    assert "Need to call get_weather first." in encoded
    assert "Observed 72F from tool response." in encoded
    assert "It is 72F in NYC." in encoded


def test_deepseek_v32_tokenizer_apply_chat_template_with_reasoning_content():
    raw_tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: [len(text)])
    tok = DeepSeekV32Tokenizer(raw_tokenizer)

    conversation = [
        {"role": "user", "content": "Calculate 2 + 2"},
        {
            "role": "assistant",
            "reasoning_content": "Adding two and two gives four.",
            "content": "4",
        },
    ]

    rendered = tok.apply_chat_template(conversation, tokenize=False, thinking=True)
    assert "Adding two and two gives four.</think>4" in rendered

    token_ids = tok.apply_chat_template(conversation, tokenize=True, thinking=True)
    assert token_ids == [len(rendered)]
