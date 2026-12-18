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
    expected = base_tok.encode(prompt, add_special_tokens=False)
    assert fast_tokenizer.FastTokenizerAccelerator.get_or_create(tokenizer=wrapper) is None

    def run_once(idx):
        sub_prompt = "".join(turns[: (idx % len(turns)) + 1])
        return encode_to_numpy(wrapper, sub_prompt, add_special_tokens=False)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_once, range(24)))

    for idx, res in enumerate(results):
        sub_prompt = "".join(turns[: (idx % len(turns)) + 1])
        assert res.tolist() == base_tok.encode(sub_prompt, add_special_tokens=False)
    assert encode_to_numpy(wrapper, prompt, add_special_tokens=False).tolist() == expected
    assert wrapper.encode(prompt, add_special_tokens=False).tolist() == expected
    # 验证 HttpServerManager.tokens() 走 encode_to_numpy 可正常兼容 DeepSeekV32Tokenizer
    from lightllm.server.core.objs import SamplingParams
    from lightllm.server.httpserver.manager import HttpServerManager
    from lightllm.server.multimodal_params import MultimodalParams

    mgr = HttpServerManager.__new__(HttpServerManager)
    mgr.tokenizer = wrapper
    params = SamplingParams()
    params.init(None, add_special_tokens=False)
    assert mgr.tokens(prompt, MultimodalParams(), params, kwargs={"add_special_tokens": False}) == len(expected)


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
    assert fast_tokenizer.FastTokenizerAccelerator.get_or_create(tokenizer=qwen_like) is not None
    assert fast_tokenizer.FastTokenizerAccelerator.get_or_create(tokenizer=custom_tok) is None

    # Qwen4 纯文本与视觉路径均不绕过外层包装，而在内部底层 qwen_like 上自动走 FastTokenizerAccelerator
    qwen4_text = Qwen4MoeTokenizer(qwen_like, model_path="", model_cfg={})
    assert fast_tokenizer.FastTokenizerAccelerator.get_or_create(tokenizer=qwen4_text) is None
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
    assert fast_tokenizer.FastTokenizerAccelerator.get_or_create(tokenizer=qwen4_vl) is None
    assert qwen4_vl.encode(prompt=prompt, add_special_tokens=False).tolist() == expected


def test_added_token_segmenter_exact_equivalence_traps():
    # 1. 短 added token ("<|", len=2) 与安全长 token ("|im|", len=4) 首尾交错重叠：必须按 LeftmostLongest 消费跳过
    vocab_short = {"<unk>": 0, "<|": 1, "|im|": 2, "<": 3, "|": 4, "i": 5, "m": 6, ">": 7}
    backend_short = Tokenizer(models.WordLevel(vocab=vocab_short, unk_token="<unk>"))
    backend_short.add_special_tokens([AddedToken("<|", special=True), AddedToken("|im|", special=True)])
    backend_short.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok_short = PreTrainedTokenizerFast(tokenizer_object=backend_short, unk_token="<unk>")
    assert encode_to_numpy(tok_short, "<|im|>", add_special_tokens=False).tolist() == tok_short.encode(
        "<|im|>", add_special_tokens=False
    )

    # 2. 不安全 lstrip token ("<|a") 与安全 token ("a|>") 存在部分重叠（互不包含）：必须排除切分保证一致
    vocab_overlap = {"<unk>": 0, "<|a": 1, "a|>": 2, "<": 3, "|": 4, "a": 5, ">": 6, " ": 7}
    backend_overlap = Tokenizer(models.WordLevel(vocab=vocab_overlap, unk_token="<unk>"))
    backend_overlap.add_special_tokens([AddedToken("<|a", special=True, lstrip=True), AddedToken("a|>", special=True)])
    backend_overlap.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok_overlap = PreTrainedTokenizerFast(tokenizer_object=backend_overlap, unk_token="<unk>")
    assert encode_to_numpy(tok_overlap, "  <|a|>", add_special_tokens=False).tolist() == tok_overlap.encode(
        "  <|a|>", add_special_tokens=False
    )

    # 3. single_word=True token ("def") 紧邻词字符开头的 added token ("abc") vs 非词字符开头的 special token ("<|im|>")
    vocab_sw = {
        "<unk>": 0,
        "def": 1,
        "abc": 2,
        "<|im|>": 3,
        "d": 4,
        "e": 5,
        "f": 6,
        "a": 7,
        "b": 8,
        "c": 9,
    }
    backend_sw = Tokenizer(models.WordLevel(vocab=vocab_sw, unk_token="<unk>"))
    backend_sw.add_special_tokens(
        [
            AddedToken("def", special=False, single_word=True),
            AddedToken("abc", special=True),
            AddedToken("<|im|>", special=True),
        ]
    )
    backend_sw.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok_sw = PreTrainedTokenizerFast(tokenizer_object=backend_sw, unk_token="<unk>")
    seg_sw = fast_tokenizer.AddedTokenSegmenter(backend=backend_sw, min_segment_chars=1)
    assert seg_sw.split("defabc") == ["defabc"]
    assert seg_sw.split("def<|im|>abc") == ["def", "<|im|>abc"]
    for text in ("defabc", "def<|im|>abc", "abc<|im|>def"):
        assert encode_to_numpy(tok_sw, text, add_special_tokens=False).tolist() == tok_sw.encode(
            text, add_special_tokens=False
        )

    # 4. Prepend("▁") normalizer 与 Metaspace(first/always/never) 下在 special token 前切分严格等价
    vocab_norm = {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "▁hello": 3, "hello": 4, "▁world": 5, "world": 6}
    backend_norm = Tokenizer(models.WordLevel(vocab=vocab_norm, unk_token="<unk>"))
    backend_norm.add_special_tokens([AddedToken("<|im_start|>", special=True), AddedToken("<|im_end|>", special=True)])
    backend_norm.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    backend_norm.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never")
    tok_norm = PreTrainedTokenizerFast(tokenizer_object=backend_norm, unk_token="<unk>")
    sample = "hello<|im_start|>world<|im_end|>hello"
    assert encode_to_numpy(tok_norm, sample, add_special_tokens=False).tolist() == tok_norm.encode(
        sample, add_special_tokens=False
    )


def test_added_token_segmenter_min_segment_chars_and_prefix_invariance(monkeypatch):
    tok = _make_bytelevel_chat_tokenizer()
    segmenter = fast_tokenizer.AddedTokenSegmenter(backend=tok._tokenizer)

    # 1. 短文本低于默认最小段长（16K）时直接返回单段
    short_prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nok<|im_end|>\n"
    assert segmenter.split(short_prompt) == [short_prompt]

    # 2. 贪心最小段长合并 <|im_end|>\n 微碎段，且末尾追加新 turn 时历史切点严格不变
    monkeypatch.setattr(fast_tokenizer, "_MIN_SEGMENT_CHARS", 64)
    turn1 = "<|im_start|>user\n" + ("hello world " * 8) + "<|im_end|>\n"
    turn2 = "<|im_start|>assistant\n" + ("answer text " * 8) + "<|im_end|>\n"
    turn3 = "<|im_start|>user\n" + ("follow up " * 8) + "<|im_end|>\n<|im_start|>assistant\n"

    segs_before = segmenter.split(turn1 + turn2)
    segs_after = segmenter.split(turn1 + turn2 + turn3)
    assert len(segs_before) == 3  # turn1 正文 + (<|im_end|>\n + turn2 正文) + 末尾 <|im_end|>\n
    assert segs_after[: len(segs_before) - 1] == segs_before[:-1]
    assert "".join(segs_after) == turn1 + turn2 + turn3

    # 3. 合并微碎段后编码结果仍与原生 tokenizer.encode 严格等价，且短文本与短尾段不污染 LRU 缓存
    prompt = turn1 + turn2 + turn3
    accel = fast_tokenizer.FastTokenizerAccelerator(tokenizer=tok)
    assert accel.encode_to_numpy(prompt="short text", add_special_tokens=True) is None
    assert len(accel.cache._entries) == 0

    out = accel.encode_to_numpy(prompt=prompt, add_special_tokens=True)
    assert out is not None and out.tolist() == tok.encode(prompt, add_special_tokens=True)
    # 所有写入 LRU 的分段都满足 >= _MIN_SEGMENT_CHARS，末尾短尾段（< 64 字符）被跳过不写入缓存
    assert len(accel.cache._entries) > 0
    assert all(len(seg_key) >= 64 for seg_key in accel.cache._entries)
