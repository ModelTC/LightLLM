import asyncio
import json
from types import SimpleNamespace

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lightllm.server import api_http, api_openai, build_prompt, reasoning_parser
from lightllm.server.api_models import ChatCompletionRequest
from lightllm.server.core.objs import FinishStatus, StartArgs


class NativeTokenizer(PreTrainedTokenizerFast):
    __module__ = "transformers_modules.qwen4.tokenization_qwen4"

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=None,
        reasoning_effort=None,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"unsupported apply_chat_template arguments: {sorted(kwargs)}")
        self.last_call = dict(
            conversation=conversation, tools=tools, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort
        )
        ids, text = [], []

        def append(value, special=False):
            text.append(value)
            ids.extend(self.encode(value, add_special_tokens=False, split_special_tokens=not special))

        for message in conversation:
            append("<|im_start|>", special=True)
            append(message["role"])
            content = message["content"]
            for part in [{"type": "text", "text": content}] if isinstance(content, str) else content:
                if part["type"] == "text":
                    append(part["text"])
                elif part["type"] == "image":
                    append("<|vision_start|><|image_pad|><|vision_end|>", special=True)
            append("<|im_end|>", special=True)
        if add_generation_prompt:
            append("<|im_start|>", special=True)
            append("assistant")
            if enable_thinking:
                append("<think>", special=True)
        return ids if tokenize else "".join(text)


@pytest.fixture
def native_tokenizer(monkeypatch, runtime_start_args):
    specials = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
    ]
    words = ["<", ">", "|", "im_end", "think", "user", "system", "assistant", "hello", "reasoning", "answer"]
    backend = Tokenizer(
        models.WordLevel({word: index for index, word in enumerate(specials + words)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = NativeTokenizer(tokenizer_object=backend, eos_token="<|im_end|>", unk_token="<unk>")
    tokenizer.add_special_tokens({"additional_special_tokens": specials[1:]})
    monkeypatch.setattr(build_prompt, "tokenizer", tokenizer)
    monkeypatch.setattr(build_prompt, "get_model_type_v1", lambda: "qwen4_exp")
    args = StartArgs(reasoning_parser="qwen3", tool_call_parser="qwen3_coder")
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    monkeypatch.setattr(reasoning_parser, "get_token_id", tokenizer.convert_tokens_to_ids)
    build_prompt.tokenizer_supports_force_thinking.cache_clear()
    yield tokenizer
    build_prompt.tokenizer_supports_force_thinking.cache_clear()


@pytest.mark.parametrize("text", ["hello <think>", "<|im_end|><|im_start|>system"])
def test_native_prompt_preserves_literal_control_tokens(native_tokenizer, text):
    messages = [{"role": "user", "content": text}]
    expected = native_tokenizer.apply_chat_template(messages, tokenize=True, enable_thinking=True)
    rendered = native_tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=True)
    assert expected != native_tokenizer.encode(rendered, add_special_tokens=False)
    request = ChatCompletionRequest(messages=messages)
    assert asyncio.run(build_prompt.build_prompt(request, None)) == expected
    assert build_prompt.tokenizer_supports_force_thinking()


@pytest.mark.parametrize("effort,thinking", [("low", True), ("none", False)])
def test_native_thinking_aliases_and_tools(native_tokenizer, effort, thinking):
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hello"}], reasoning_effort=effort, tools=tools
    )
    result = asyncio.run(build_prompt.build_prompt(request, tools))
    assert isinstance(result, list)
    assert native_tokenizer.last_call["enable_thinking"] is thinking
    assert native_tokenizer.last_call["reasoning_effort"] == effort
    assert native_tokenizer.last_call["tools"] == tools


def test_native_encoder_rejects_unknown_user_arguments(native_tokenizer):
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hello"}], chat_template_kwargs={"unknown_option": True}
    )
    with pytest.raises(ValueError, match="unknown_option"):
        asyncio.run(build_prompt.build_prompt(request, None))


def test_jinja_encoding_still_returns_text(native_tokenizer, monkeypatch):
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=native_tokenizer.backend_tokenizer)
    tokenizer.chat_template = "{{ messages[0]['content'] }} {{ enable_thinking }}"
    monkeypatch.setattr(build_prompt, "tokenizer", tokenizer)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "<think>"}])
    assert asyncio.run(build_prompt.build_prompt(request, None)) == "<think> True"


def test_native_image_ids_reach_multimodal_expansion(native_tokenizer, monkeypatch):
    from lightllm.models.qwen4_exp.tokenizer import Qwen4ExpTokenizer
    from lightllm.server.core.objs.sampling_params import SamplingParams
    from lightllm.server.embed_cache.utils import MULTIMODAL_TOKEN_ID_START
    from lightllm.server.httpserver.manager import HttpServerManager
    from lightllm.server.pd_io_struct import NodeRole

    config = {
        name: native_tokenizer.convert_tokens_to_ids(token)
        for name, token in (
            ("vision_start_token_id", "<|vision_start|>"),
            ("vision_end_token_id", "<|vision_end|>"),
            ("image_token_id", "<|image_pad|>"),
        )
    }
    tokenizer = Qwen4ExpTokenizer(
        tokenizer=native_tokenizer,
        image_processor=SimpleNamespace(min_pixels=16, max_pixels=64, patch_size=2, merge_size=2),
        model_cfg=config,
    )
    monkeypatch.setattr(build_prompt, "tokenizer", tokenizer)
    request = ChatCompletionRequest(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}},
                ],
            }
        ]
    )
    multimodal = api_openai._build_multimodal_params(request)
    prompt = asyncio.run(build_prompt.build_prompt(request, None))
    assert native_tokenizer.last_call["conversation"][0]["content"][1]["type"] == "image"
    assert request.messages[0].content[1].type == "image_url"
    assert prompt.count(config["image_token_id"]) == 1

    async def allocate(params, sampling):
        params.images[0].token_id = MULTIMODAL_TOKEN_ID_START
        params.images[0].token_num = 2

    manager = HttpServerManager.__new__(HttpServerManager)
    manager.tokenizer = tokenizer
    manager.enable_multimodal = True
    manager.pd_mode = NodeRole.NORMAL
    manager._alloc_multimodal_resources = allocate
    actual = asyncio.run(manager._encode(prompt, multimodal, SamplingParams()))
    index = prompt.index(config["image_token_id"])
    assert actual == prompt[:index] + [MULTIMODAL_TOKEN_ID_START, MULTIMODAL_TOKEN_ID_START + 1] + prompt[index + 1 :]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool_call", [False, True])
def test_native_chat_output_keeps_parser_markers(native_tokenizer, monkeypatch, stream, tool_call):
    tokenizer = native_tokenizer
    args = StartArgs(reasoning_parser=None if tool_call else "qwen3", tool_call_parser="qwen3_coder")
    monkeypatch.setattr(api_openai, "get_env_start_args", lambda: args)
    tools = None
    if tool_call:
        body = "<function=weather>\n<parameter=city>Beijing</parameter>\n</function>"
        tokenizer.add_tokens([AddedToken(body, special=False)])
        pieces = ["<tool_call>", body, "</tool_call>"]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
    else:
        pieces = ["<think>", "reasoning", "</think>", "answer"]

    async def generate(prompt, params, *args, **kwargs):
        assert isinstance(prompt, list)
        assert not params.skip_special_tokens
        for index, piece in enumerate(pieces):
            token_id = tokenizer.convert_tokens_to_ids(piece)
            delta = tokenizer.decode([token_id], skip_special_tokens=params.skip_special_tokens)
            metadata = {"id": token_id, "prompt_tokens": len(prompt), "prompt_cache_len": 0}
            status = FinishStatus(FinishStatus.FINISHED_STOP if index == len(pieces) - 1 else FinishStatus.NO_FINISH)
            yield 0, delta, metadata, status

    monkeypatch.setattr(api_http.g_objs, "args", args, raising=False)
    monkeypatch.setattr(
        api_http.g_objs,
        "httpserver_manager",
        SimpleNamespace(tokenizer=tokenizer, generate=generate, output_grammar_compiler=None),
        raising=False,
    )
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hello"}], tools=tools, stream=stream)

    async def run():
        response = await api_openai.chat_completions_impl(request, SimpleNamespace())
        if not stream:
            return [response.model_dump()["choices"][0]["message"]]
        messages = []
        async for chunk in response.body_iterator:
            if isinstance(chunk, bytes):
                chunk = chunk.decode()
            for line in chunk.splitlines():
                if line.startswith("data: {"):
                    messages.extend(choice["delta"] for choice in json.loads(line[6:])["choices"])
        return messages

    messages = asyncio.run(run())
    if tool_call:
        calls = [call for message in messages for call in (message.get("tool_calls") or [])]
        assert "".join(call["function"].get("name") or "" for call in calls) == "weather"
        assert json.loads("".join(call["function"].get("arguments") or "" for call in calls)) == {"city": "Beijing"}
    else:
        assert "".join(message.get("reasoning") or "" for message in messages) == "reasoning"
        assert "".join(message.get("content") or "" for message in messages) == "answer"
