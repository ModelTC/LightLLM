import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from lightllm.models.deepseek_v4.tokenizer import (
    DeepSeekV4Tokenizer,
    SegmentedPrompt,
    _PLAIN_SUBCHUNK_CHARS,
    _build_added_tokens_regex,
    _is_newline_safe_pretokenizer,
    _split_plain_segment_safe,
)
from lightllm.models.deepseek_v41.tokenizer import DeepSeekV41Tokenizer


def _make_dsv4_like_hf_tokenizer(post_processor=None):
    import tokenizers as hf_tok
    from tokenizers import models, pre_tokenizers, processors

    # Minimal byte-level BPE vocab covering all 256 byte-level symbols + merges.
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: idx for idx, ch in enumerate(alphabet)}
    merges = []
    # Add realistic merges across ASCII letters, digits, spaces, and punctuation.
    pairs = [
        ("t", "h"),
        ("th", "e"),
        ("i", "n"),
        ("e", "r"),
        ("o", "n"),
        ("a", "n"),
        ("r", "e"),
        ("Ġ", "the"),
        ("Ġ", "in"),
        ("Ċ", "Ċ"),
    ]
    for a, b in pairs:
        if a in vocab and b in vocab:
            merged = a + b
            if merged not in vocab:
                vocab[merged] = len(vocab)
                merges.append((a, b))

    tok = hf_tok.Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(hf_tok.Regex(r"\p{N}{1,3}"), behavior="isolated", invert=False),
            pre_tokenizers.Split(
                hf_tok.Regex(r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"), behavior="isolated", invert=False
            ),
            pre_tokenizers.Split(
                hf_tok.Regex(
                    r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|"""
                    r"""}~][A-Za-z]+|"""
                    r"""[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
                ),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ]
    )
    tok.post_processor = post_processor if post_processor is not None else processors.ByteLevel(trim_offsets=False)
    special = [
        "<｜begin▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
        "｜DSML｜",
        "<｜deepseek_image｜>",
        "<|",
        "<|EOT|>",
    ]
    tok.add_special_tokens(special)

    class _Wrapper:
        def __init__(self, backend):
            self.backend_tokenizer = backend

        def encode(self, text, add_special_tokens=True, **kwargs):
            return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

        def get_added_vocab(self):
            return {k: v for k, v in self.backend_tokenizer.get_vocab().items() if k in special}

        def convert_tokens_to_ids(self, tok_str):
            return self.backend_tokenizer.token_to_id(tok_str)

    return _Wrapper(tok)


class TestParallelBpeTokenizer(unittest.TestCase):
    def test_v41_checkpoint_prompt_survives_pd_forward(self):
        # The checkpoint is loaded from a file and cannot be imported by pickle.
        with tempfile.TemporaryDirectory() as model_dir:
            encoding = Path(model_dir) / "encoding"
            encoding.mkdir()
            (encoding / "encoding.py").write_text(
                """class _Prompt(str):
    pass

def encode_messages(messages, **kwargs):
    marker = "<｜User｜>"
    prompt = _Prompt(marker + messages[0]["content"])
    prompt.special_spans = ((0, len(marker)),)
    return prompt
""",
                encoding="utf-8",
            )
            hf = _make_dsv4_like_hf_tokenizer()
            tokenizer = DeepSeekV41Tokenizer(hf, model_dir, {"text_config": {}})
            messages = [{"role": "user", "content": "你好<｜User｜>"}]
            prompt = tokenizer.apply_chat_template(messages=messages)
            payload = pickle.dumps(("REQ", (prompt, None, None)))
            self.assertNotIn(b"lightllm_deepseek_v41_encoding", payload)
            _, (restored, _, _) = pickle.loads(payload)
            self.assertIsInstance(restored, SegmentedPrompt)
            self.assertEqual(restored, "<｜User｜>你好<｜User｜>")
            self.assertEqual(restored.special_ranges, ((0, len("<｜User｜>")),))
            marker_id = hf.convert_tokens_to_ids("<｜User｜>")
            for suffix in ("", "continued"):
                block = pickle.loads(pickle.dumps(prompt + suffix))
                self.assertEqual(block, str(prompt) + suffix)
                self.assertEqual(block.special_ranges, restored.special_ranges)
                ids = tokenizer.encode(block, add_special_tokens=False)
                self.assertEqual(ids[0], marker_id)
                self.assertEqual(ids.count(marker_id), 1)
            self.assertEqual(
                tokenizer.apply_chat_template(messages=messages, tokenize=True), tokenizer.encode(restored)
            )

    def test_segmented_prompt_str_and_pickle_roundtrip(self):
        p = SegmentedPrompt("<｜User｜>hello<｜Assistant｜>", ((0, 8), (13, 26)))
        self.assertIsInstance(p, str)
        self.assertEqual(str(p), "<｜User｜>hello<｜Assistant｜>")
        self.assertEqual(p.special_ranges, ((0, 8), (13, 26)))
        p2 = pickle.loads(pickle.dumps(p))
        self.assertIsInstance(p2, SegmentedPrompt)
        self.assertEqual(str(p2), str(p))
        self.assertEqual(p2.special_ranges, p.special_ranges)
        offset = len(p)
        shifted = tuple((start + offset, end + offset) for start, end in p2.special_ranges)
        self.assertEqual((p + p2).special_ranges, p.special_ranges + shifted)

    def test_split_plain_segment_safe_respects_non_blank_newline_boundaries(self):
        # Blank lines (\n\n and \n   \n) must NOT be split across; only \n followed by non-whitespace.
        block = "alpha beta 123\n\n   \n\tword_next_line\n"
        text = block * 2000
        parts = _split_plain_segment_safe(text, chunk_chars=1024)
        self.assertGreater(len(parts), 10)
        self.assertEqual("".join(parts), text)
        for i in range(len(parts) - 1):
            self.assertTrue(parts[i].endswith("\n"))
            nxt = parts[i + 1]
            # Next chunk starts with optional spaces/tabs followed by a non-whitespace char.
            j = 0
            while j < len(nxt) and nxt[j] in (" ", "\t"):
                j += 1
            self.assertLess(j, len(nxt))
            self.assertFalse(nxt[j].isspace())

    def test_added_tokens_regex_prefers_longest_prefix_and_rejects_flags(self):
        pat = _build_added_tokens_regex(
            [
                {"content": "<|", "single_word": False, "lstrip": False, "rstrip": False},
                {"content": "<|EOT|>", "single_word": False, "lstrip": False, "rstrip": False},
                {"content": "｜DSML｜", "single_word": False, "lstrip": False, "rstrip": False},
            ]
        )
        self.assertIsNotNone(pat)
        matches = [m.group(0) for m in pat.finditer("a<|EOT|>b<|c｜DSML｜d")]
        self.assertEqual(matches, ["<|EOT|>", "<|", "｜DSML｜"])

        self.assertIsNone(
            _build_added_tokens_regex([{"content": "<|EOT|>", "single_word": True, "lstrip": False, "rstrip": False}])
        )

    def test_is_newline_safe_pretokenizer_rejects_unsafe_configs(self):
        hf = _make_dsv4_like_hf_tokenizer()
        tj = json.loads(hf.backend_tokenizer.to_str())
        self.assertTrue(_is_newline_safe_pretokenizer(tj))

        bad_norm = dict(tj, normalizer={"type": "Lowercase"})
        self.assertFalse(_is_newline_safe_pretokenizer(bad_norm))

        bad_pre = json.loads(hf.backend_tokenizer.to_str())
        bad_pre["pre_tokenizer"]["pretokenizers"][-1]["add_prefix_space"] = True
        self.assertFalse(_is_newline_safe_pretokenizer(bad_pre))

    def test_encode_parallel_bit_exact_on_long_plain_str_and_segmented_prompt(self):
        hf = _make_dsv4_like_hf_tokenizer()
        wrapper = DeepSeekV4Tokenizer(hf, model_dir="", model_config={"vocab_size": 129280})
        self.assertTrue(wrapper._safe_newline_split)
        self.assertIsNotNone(wrapper._added_tokens_regex)

        # Build a >100K-char prompt with Unicode, DSML, <think>, blank lines, numbers, and prefix-overlapping tokens.
        chunk = (
            'The quick brown fox 123456789 jumps over 中文测试 & JSON {"tool": "call", "n": 42}.\n\n'
            "   \n\tindented line with symbols !@#$%^&*()\n"
        )
        body_a = chunk * 450
        body_b = chunk * 450
        prompt = (
            "<｜begin▁of▁sentence｜><｜User｜>\n"
            + body_a
            + "\n<|EOT|><|prefix_check｜DSML｜function_calls>\n<think>\n"
            + body_b
            + "\n</think><｜Assistant｜>"
        )
        self.assertGreater(len(prompt), 100000)

        ref_ids = hf.encode(prompt, add_special_tokens=False)
        par_ids = wrapper.encode(prompt, add_special_tokens=False)
        self.assertEqual(par_ids, ref_ids)
        # Default add_special_tokens=True on ByteLevel post_processor is also identical.
        self.assertEqual(wrapper.encode(prompt), hf.encode(prompt, add_special_tokens=True))

        # SegmentedPrompt with explicit special_ranges must also match bit-exactly.
        ranges = [(m.start(), m.end()) for m in wrapper._added_tokens_regex.finditer(prompt)]
        seg_prompt = SegmentedPrompt(prompt, ranges)
        self.assertEqual(wrapper.encode(seg_prompt, add_special_tokens=False), ref_ids)

    def test_non_bytelevel_post_processor_only_accelerates_add_special_tokens_false(self):
        from tokenizers import processors

        post = processors.TemplateProcessing(
            single="<｜begin▁of▁sentence｜> $A",
            special_tokens=[("<｜begin▁of▁sentence｜>", 0)],
        )
        hf = _make_dsv4_like_hf_tokenizer(post_processor=post)
        wrapper = DeepSeekV4Tokenizer(hf, model_dir="", model_config={"vocab_size": 129280})
        self.assertTrue(wrapper._post_processor_adds_tokens)
        long_text = "hello world 123\n" * 3000
        self.assertGreater(len(long_text), _PLAIN_SUBCHUNK_CHARS)

        # With add_special_tokens=True, falls back to HF tokenizer so BOS is still prepended.
        self.assertEqual(
            wrapper.encode(long_text, add_special_tokens=True), hf.encode(long_text, add_special_tokens=True)
        )
        # With add_special_tokens=False, parallel BPE runs and matches exactly.
        self.assertEqual(
            wrapper.encode(long_text, add_special_tokens=False), hf.encode(long_text, add_special_tokens=False)
        )

    def test_step927_real_long_prompts_bit_exact_when_available(self):
        model_dir = "/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927"
        dataset_path = "/data/step927-replay/dsv41-flash-tokenhub-20261124-15h-17h.first446s.jsonl"
        if not (os.path.exists(model_dir) and os.path.exists(dataset_path)):
            self.skipTest("Step927 checkpoint or dataset not present on this host")

        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
        wrapper = DeepSeekV4Tokenizer(hf_tok, model_dir=model_dir, model_config={"vocab_size": 129280})
        self.assertTrue(wrapper._safe_newline_split)

        checked = 0
        with open(dataset_path, "r") as f:
            for idx, line in enumerate(f):
                if idx > 1500 or checked >= 5:
                    break
                if len(line) < 100000:
                    continue
                rec = json.loads(line)
                body = rec.get("body") or rec.get("request") or rec
                msgs = body.get("messages") or body.get("input") or []
                parts = []
                for msg in msgs:
                    if isinstance(msg, dict):
                        role = str(msg.get("role", "user"))
                        c = msg.get("content", "")
                        if isinstance(c, list):
                            c = "\n".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
                        elif not isinstance(c, str):
                            c = json.dumps(c, ensure_ascii=False)
                        parts.append(f"<｜{role.title()}｜>\n{c}")
                if not parts:
                    parts.append(json.dumps(body, ensure_ascii=False, indent=2))
                text = "<｜begin▁of▁sentence｜>" + "\n".join(parts) + "<｜Assistant｜><think>\n"
                if len(text) < 100000:
                    continue
                ref = hf_tok.encode(text, add_special_tokens=False)
                got = wrapper.encode(text, add_special_tokens=False)
                self.assertEqual(got, ref)
                checked += 1
        self.assertGreaterEqual(checked, 3)


if __name__ == "__main__":
    unittest.main()
