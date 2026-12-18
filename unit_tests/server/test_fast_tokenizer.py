from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from lightllm.models.deepseek3_2.tokenizer import DeepSeekV32Tokenizer
from lightllm.server import fast_tokenizer
from lightllm.server.tokenizer import encode_to_numpy


def _make_bytelevel_chat_tokenizer():
    unit = "Hello world! 你好世界 🚀\r\n  def foo(x):\n    return x + 1\n"
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        [unit],
        trainers.BpeTrainer(
            vocab_size=400,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<unk>", "<bos>", "<eos>", "<|im_start|>", "<|im_end|>"],
        ),
    )
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[("<bos>", backend.token_to_id("<bos>")), ("<eos>", backend.token_to_id("<eos>"))],
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", bos_token="<bos>", eos_token="<eos>")


@pytest.mark.parametrize("add_special_tokens", [False, True])
def test_encode_to_numpy_multiturn_and_long_chunk_exact_parity(add_special_tokens):
    tok = _make_bytelevel_chat_tokenizer()
    turns = [
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
        "<|im_start|>user\n" + ("Hello world! 你好世界 🚀\r\n  def foo(x):\n    return x + 1\n" * 700) + "<|im_end|>\n",
        "<|im_start|>assistant\n" + ("café naïve résumé 日本語テスト\n\n" * 500) + "<|im_end|>\n",
        "<|im_start|>user\nFollow up question?<|im_end|>\n<|im_start|>assistant\n",
    ]
    prompt = "".join(turns)
    expected = tok.encode(prompt, add_special_tokens=add_special_tokens)

    # 1st call: cold cache + multi-core chunking
    actual_cold = encode_to_numpy(tok, prompt, add_special_tokens=add_special_tokens)
    assert isinstance(actual_cold, np.ndarray)
    assert actual_cold.dtype == np.int64
    assert actual_cold.tolist() == expected

    # 2nd call with appended turn: hits LRU cache on history turns
    prompt_turn2 = prompt + "Here is the answer.<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n"
    expected_turn2 = tok.encode(prompt_turn2, add_special_tokens=add_special_tokens)
    actual_warm = encode_to_numpy(tok, prompt_turn2, add_special_tokens=add_special_tokens)
    assert actual_warm.tolist() == expected_turn2


def test_encode_to_numpy_plain_long_text_without_added_tokens():
    tok = _make_bytelevel_chat_tokenizer()
    long_text = "def bar(a, b):\n    return a * b + 42\nHello 你好!\n" * 1500
    expected = tok.encode(long_text, add_special_tokens=True)
    actual = encode_to_numpy(tok, long_text, add_special_tokens=True)
    assert actual.tolist() == expected


@pytest.mark.parametrize("scheme", ["always", "first", "never"])
def test_encode_to_numpy_metaspace_schemes_exact_parity(scheme):
    vocab = {
        "<unk>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "▁hello": 3,
        "▁world": 4,
        "hello": 5,
        "world": 6,
        "▁": 7,
        "x": 8,
        "▁x": 9,
        "▁user": 10,
        "user": 11,
    }
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.add_special_tokens([AddedToken("<|im_start|>", special=True), AddedToken("<|im_end|>", special=True)])
    backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme=scheme)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")

    long_body = ("hello world " * 3000).strip()
    prompt = f"<|im_start|>user {long_body}<|im_end|><|im_start|>hello world<|im_end|>"
    expected = tok.encode(prompt, add_special_tokens=False)
    actual = encode_to_numpy(tok, prompt, add_special_tokens=False)
    assert actual.tolist() == expected


def test_encode_to_numpy_respects_lstrip_added_tokens_and_split_special_tokens():
    vocab = {"<unk>": 0, "<|im_start|>": 1, "<|pad|>": 2, "hello": 3, " ": 4, "world": 5}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.add_special_tokens(
        [
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|pad|>", special=True, lstrip=True),
        ]
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")

    prompt = "<|im_start|>hello   <|pad|>   world"
    assert encode_to_numpy(tok, prompt, add_special_tokens=False).tolist() == tok.encode(
        prompt, add_special_tokens=False
    )

    tok_split = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", split_special_tokens=True)
    assert encode_to_numpy(tok_split, prompt, add_special_tokens=False).tolist() == tok_split.encode(
        prompt, add_special_tokens=False
    )


def test_encode_to_numpy_deepseek_wrapper_and_concurrency():
    base_tok = _make_bytelevel_chat_tokenizer()
    wrapper = DeepSeekV32Tokenizer(base_tok)
    turns = [f"<|im_start|>user\nMessage {i}: " + ("hello world " * 400) + "<|im_end|>\n" for i in range(6)]
    prompt = "".join(turns)
    expected = wrapper.encode(prompt, add_special_tokens=False)

    def run_once(idx):
        sub_prompt = "".join(turns[: (idx % len(turns)) + 1])
        return encode_to_numpy(wrapper, sub_prompt, add_special_tokens=False)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_once, range(24)))

    for idx, res in enumerate(results):
        sub_prompt = "".join(turns[: (idx % len(turns)) + 1])
        assert res.tolist() == wrapper.encode(sub_prompt, add_special_tokens=False)
    assert encode_to_numpy(wrapper, prompt, add_special_tokens=False).tolist() == expected


def test_segment_lru_cache_eviction_and_immutability():
    cache = fast_tokenizer._SegmentLRUCache(max_bytes=32, max_entries=2)
    a = np.array([1, 2], dtype=np.int64)  # 16 bytes
    b = np.array([3, 4], dtype=np.int64)  # 16 bytes
    c = np.array([5, 6], dtype=np.int64)  # 16 bytes
    cache.put_many([("a", a), ("b", b)])
    assert cache.get_many(["a"])[0] is not None  # touch "a" so "b" becomes LRU
    cache.put_many([("c", c)])
    got_a, got_b, got_c = cache.get_many(["a", "b", "c"])
    assert got_a is not None and got_b is None and got_c is not None


def test_qwen4_and_fast_tokenizer_subclass_support(monkeypatch):
    from lightllm.models.qwen2_vl.vision_process import Qwen2VLImageProcessor
    from lightllm.models.qwen4_moe.tokenizer import Qwen4MoeTokenizer

    class _QwenLikeFastTokenizer(PreTrainedTokenizerFast):
        pass

    class _CustomEncodeTokenizer(PreTrainedTokenizerFast):
        def encode(self, text, **kwargs):
            return [999]

    base_tok = _make_bytelevel_chat_tokenizer()
    qwen_like = _QwenLikeFastTokenizer(
        tokenizer_object=base_tok._tokenizer,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    custom_tok = _CustomEncodeTokenizer(
        tokenizer_object=base_tok._tokenizer,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    assert fast_tokenizer.get_fast_tokenizer_accelerator(tokenizer=qwen_like) is not None
    assert fast_tokenizer.get_fast_tokenizer_accelerator(tokenizer=custom_tok) is None

    # Qwen4 纯文本路径支持 FastTokenizerAccelerator
    qwen4_text = Qwen4MoeTokenizer(qwen_like, model_path="", model_cfg={})
    assert fast_tokenizer.get_fast_tokenizer_accelerator(tokenizer=qwen4_text) is not None
    prompt = "<|im_start|>user\n" + ("hello world! " * 300) + "<|im_end|>\n"
    expected = base_tok.encode(prompt, add_special_tokens=False)
    assert encode_to_numpy(tokenizer=qwen4_text, prompt=prompt, add_special_tokens=False).tolist() == expected

    # Qwen4 视觉路径内部的文本编码同样走 FastTokenizerAccelerator 并保留精确分词等价性
    processor_cfg = dict(min_pixels=16, max_pixels=64, patch_size=2, merge_size=2)
    monkeypatch.setattr(Qwen2VLImageProcessor, "get_image_processor_dict", lambda _: (processor_cfg, {}))
    qwen4_vl = Qwen4MoeTokenizer(
        qwen_like,
        model_path="",
        model_cfg={"vision_config": {}, "vision_start_token_id": 1, "image_token_id": 2, "vision_end_token_id": 3},
    )
    assert fast_tokenizer.get_fast_tokenizer_accelerator(tokenizer=qwen4_vl) is None
    assert qwen4_vl.encode(prompt=prompt, add_special_tokens=False).tolist() == expected


def test_parallel_chunk_splitter_respects_min_chars_and_max_chunks(monkeypatch):
    tok = _make_bytelevel_chat_tokenizer()
    splitter = fast_tokenizer.ParallelChunkSplitter(backend=tok._tokenizer)
    text = "hello world " * 600  # 7200 chars

    monkeypatch.setattr(fast_tokenizer, "_CHUNK_MIN_CHARS", 1000)
    monkeypatch.setattr(fast_tokenizer, "_MAX_CHUNKS", 4)
    assert splitter.num_chunks_for(seg_len=500) == 1
    assert splitter.num_chunks_for(seg_len=1999) == 1
    assert splitter.num_chunks_for(seg_len=2000) == 2
    assert splitter.num_chunks_for(seg_len=len(text)) == 4
    chunks = splitter.split(segment=text)
    assert len(chunks) == 4
    assert "".join(chunks) == text

    monkeypatch.setattr(fast_tokenizer, "_MAX_CHUNKS", 1)
    assert splitter.split(segment=text) == [text]
