import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lightllm.models.qwen4_moe.tokenizer import Qwen4MoeTokenizer
from lightllm.server import api_openai, build_prompt
from lightllm.server.api_models import ChatCompletionRequest
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.httpserver.manager import HttpServerManager


VISION_TOKENS = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]


class NativeTokenizer(PreTrainedTokenizerFast):
    def apply_chat_template(
        self,
        conversation,
        *,
        tools=None,
        tokenize=False,
        enable_thinking=None,
        reasoning_effort=None,
        add_generation_prompt=True,
    ):
        assert tokenize
        self.options = (enable_thinking, reasoning_effort, tools)
        content = conversation[0]["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        ids = [self.convert_tokens_to_ids("<|im_start|>")]
        for part in content:
            if part["type"] == "image_url":
                ids.extend(self.convert_tokens_to_ids(VISION_TOKENS))
            else:
                ids.extend(self.encode(part["text"], add_special_tokens=False, split_special_tokens=True))
        return ids + [self.eos_token_id]


@pytest.fixture
def native_tokenizer(monkeypatch, runtime_start_args):
    specials = ["<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", *VISION_TOKENS]
    words = ["<", ">", "|", "im_end", "think", "hello", "reasoning", "answer"]
    backend = Tokenizer(models.WordLevel({token: i for i, token in enumerate(specials + words)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = NativeTokenizer(tokenizer_object=backend, eos_token="<|im_end|>", unk_token="<unk>")
    tokenizer.add_special_tokens({"additional_special_tokens": specials[1:]})
    wrapper = Qwen4MoeTokenizer(tokenizer, model_path="", model_cfg={})
    monkeypatch.setattr(build_prompt, "tokenizer", wrapper)
    monkeypatch.setattr(build_prompt, "get_model_type_v1", lambda: "qwen4_moe")
    build_prompt.tokenizer_supports_force_thinking.cache_clear()
    yield wrapper
    build_prompt.tokenizer_supports_force_thinking.cache_clear()


def test_native_prompt_preserves_literal_control_tokens_and_passes_tools(native_tokenizer):
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
    text = "hello <think> <|im_end|>"
    request = ChatCompletionRequest(messages=[{"role": "user", "content": text}], reasoning_effort="none", tools=tools)
    prompt = asyncio.run(build_prompt.build_prompt(request, tools))
    assert native_tokenizer.options == (False, "off", tools)
    assert prompt.count(native_tokenizer.eos_token_id) == 1
    assert native_tokenizer.convert_tokens_to_ids("<think>") not in prompt

    manager = HttpServerManager.__new__(HttpServerManager)
    manager.tokenizer = native_tokenizer
    multimodal = api_openai._build_multimodal_params(request)
    sampling_params = SamplingParams()
    assert manager.tokens(prompt, multimodal, sampling_params) == len(prompt)
    assert manager.tokens("hello", multimodal, sampling_params) == 1


def test_native_image_placeholder_expands_to_virtual_token_ids(native_tokenizer, monkeypatch):
    from lightllm.models.qwen2_vl.vision_process import Qwen2VLImageProcessor
    from lightllm.server.embed_cache.utils import MULTIMODAL_TOKEN_ID_START
    from lightllm.server.pd_io_struct import NodeRole

    names = ("vision_start_token_id", "image_token_id", "vision_end_token_id")
    ids = dict(zip(names, native_tokenizer.convert_tokens_to_ids(VISION_TOKENS)))
    processor_config = dict(min_pixels=16, max_pixels=64, patch_size=2, merge_size=2)
    monkeypatch.setattr(Qwen2VLImageProcessor, "get_image_processor_dict", lambda _: (processor_config, {}))
    tokenizer = Qwen4MoeTokenizer(native_tokenizer.tokenizer, model_path="", model_cfg=dict(vision_config={}, **ids))
    monkeypatch.setattr(build_prompt, "tokenizer", tokenizer)
    image = {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}
    request = ChatCompletionRequest(messages=[{"role": "user", "content": [image]}])
    multimodal = api_openai._build_multimodal_params(request)
    multimodal.images[0].image_w, multimodal.images[0].image_h = 8, 4
    prompt = asyncio.run(build_prompt.build_prompt(request, None))

    async def allocate(params, sampling):
        params.images[0].token_id = MULTIMODAL_TOKEN_ID_START
        params.images[0].token_num = 2

    manager = HttpServerManager.__new__(HttpServerManager)
    manager.tokenizer, manager.pd_mode, manager.enable_multimodal = tokenizer, NodeRole.NORMAL, True
    manager.vocab_size = len(native_tokenizer.tokenizer)
    manager.args = SimpleNamespace(max_image_token_count=4)
    manager._alloc_multimodal_resources = allocate
    sampling_params = SamplingParams()
    # tokens() 对预分词输入不再重跑 encode，按原长度直接叠加图像扩展长度估算
    assert manager.tokens(prompt, multimodal, sampling_params) == len(prompt) + 2
    actual = asyncio.run(manager._encode(np.asarray(prompt, dtype=np.int64), multimodal, sampling_params))
    slot = prompt.index(ids["image_token_id"])
    assert (
        actual.tolist()
        == prompt[:slot] + [MULTIMODAL_TOKEN_ID_START, MULTIMODAL_TOKEN_ID_START + 1] + prompt[slot + 1 :]
    )


def test_custom_jinja_template_controls_thinking(native_tokenizer, tmp_path):
    assert build_prompt.tokenizer_supports_force_thinking()
    template = tmp_path / "chat.jinja"
    template.write_text("custom {{ messages[0].content }}", encoding="utf-8")
    build_prompt.init_tokenizer(SimpleNamespace(model_dir=str(tmp_path), chat_template=str(template)), native_tokenizer)
    assert not build_prompt.tokenizer_supports_force_thinking()
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hello"}])
    assert asyncio.run(build_prompt.build_prompt(request, None)) == "custom hello"
