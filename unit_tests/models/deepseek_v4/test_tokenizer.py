import copy
from types import SimpleNamespace

import pytest

from lightllm.models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer
from lightllm.models.deepseek_v41.tokenizer import DeepSeekV41Tokenizer


IMAGE_TOKEN = "<｜deepseek_image｜>"


class _Tokenizer:
    def convert_tokens_to_ids(self, token):
        assert token == IMAGE_TOKEN
        return 99

    def encode(self, prompt, **kwargs):
        ids = []
        for index, text in enumerate(prompt.split(IMAGE_TOKEN)):
            if index:
                ids.append(99)
            ids.extend([7] * len(text))
        return ids


@pytest.fixture
def tokenizer(tmp_path):
    # An empty model directory selects the bundled encoder used by default.
    return DeepSeekV4Tokenizer(_Tokenizer(), str(tmp_path), {"vision_n_layers": 1})


@pytest.mark.parametrize("tokenize", [False, True])
def test_mixed_content_preserves_image_order_and_expands_placeholders(tokenizer, tokenize):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "before"},
                {"type": "image_url", "image_url": {"url": "first"}},
                {"type": "text", "text": "between"},
                {"type": "image_url", "image_url": {"url": "second"}},
                {"type": "text", "text": "after"},
            ],
        }
    ]
    original = copy.deepcopy(messages)

    def encode_messages(messages, **kwargs):
        assert messages == original
        return f"before{IMAGE_TOKEN}between{IMAGE_TOKEN}after"

    tokenizer._encoding_module = SimpleNamespace(encode_messages=encode_messages)
    prompt = tokenizer.apply_chat_template(messages=messages, tokenize=tokenize)
    if not tokenize:
        assert f"before{IMAGE_TOKEN}between{IMAGE_TOKEN}after" in prompt
    images = [SimpleNamespace(token_id=1000, token_num=13), SimpleNamespace(token_id=2000, token_num=17)]
    ids = tokenizer.encode(prompt, SimpleNamespace(images=images))
    for image in images:
        expected = list(range(image.token_id + image.start_idx % 4, image.token_id + image.token_num))
        assert ids[image.start_idx : image.start_idx + len(expected)] == expected
    assert images[0].start_idx < images[1].start_idx
    assert 99 not in ids
    assert messages == original


@pytest.mark.parametrize(
    "kwargs,thinking",
    [
        ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "none", "thinking": False}, False),
        ({"reasoning_effort": "none", "enable_thinking": False}, False),
        ({"reasoning_effort": "none", "thinking": True}, True),
        ({"reasoning_effort": "high"}, True),
        ({"reasoning_effort": "max"}, True),
        ({}, True),
    ],
)
def test_reasoning_effort_uses_encoder_modes(tokenizer, kwargs, thinking):
    prompt = tokenizer.apply_chat_template(messages=[{"role": "user", "content": "hello"}], **kwargs)
    assert prompt.endswith("<think>" if thinking else "</think>")


def test_unknown_reasoning_effort_is_not_silently_replaced(tokenizer):
    with pytest.raises(AssertionError, match="Invalid reasoning effort: low"):
        tokenizer.apply_chat_template(messages=[{"role": "user", "content": "hello"}], reasoning_effort="low")


@pytest.mark.parametrize("leading_system", [False, True])
def test_v41_developer_messages_use_system_instructions_in_place(tmp_path, leading_system):
    tokenizer = DeepSeekV41Tokenizer(_Tokenizer(), str(tmp_path), {"text_config": {}})
    messages = [
        {"role": "developer", "content": "Use fixed labels."},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "first"}}]},
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_1", "function": {"name": "lookup", "arguments": {"label": "red"}}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "red"},
        {"role": "developer", "content": [{"type": "text", "text": "Return one label."}]},
        {"role": "user", "content": "Which label?"},
    ]
    if leading_system:
        messages.insert(0, {"role": "system", "content": "Follow this format."})
    tools = [{"name": "lookup", "parameters": {"type": "object"}}]
    original = copy.deepcopy(messages)
    expected = copy.deepcopy(messages)
    for msg in expected:
        if msg["role"] == "developer":
            msg["role"] = "system"
        elif msg["role"] == "assistant":
            msg["tool_calls"][0]["function"]["arguments"] = '{"label": "red"}'
    expected[0]["tools"] = [{"type": "function", "function": tools[0]}]

    def encode_messages(messages, **kwargs):
        assert messages == expected
        return "prompt"

    tokenizer._encoding_module = SimpleNamespace(encode_messages=encode_messages)
    assert tokenizer.apply_chat_template(conversation=messages, tools=tools) == "prompt"
    assert messages == original
