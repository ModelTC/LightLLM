"""Incremental detokenization must ignore virtual image/audio cache IDs."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.detokenization import decode_req as decode_req_module
from lightllm.server.detokenization.decode import decode_token
from lightllm.server.detokenization.decode_req import DecodeReq
from lightllm.server.embed_cache.utils import MULTIMODAL_TOKEN_ID_START


class TestDetokenization(unittest.TestCase):
    def setUp(self):
        vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
        backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]")
        self.tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
        self.tokenizer.add_tokens(["added_text"])
        prefix_length = patch.object(decode_req_module, "LIGHTLLM_DECODE_PREFIX_LENGTH", 5)
        prefix_length.start()
        self.addCleanup(prefix_length.stop)

    def make_decode_req(self, prompt_ids, output_ids, **sampling_params):
        params = SamplingParams()
        params.init(None, **sampling_params)
        req = SimpleNamespace(
            request_id=1,
            group_req_id=1,
            input_len=len(prompt_ids),
            shm_prompt_ids=SimpleNamespace(arr=np.array(prompt_ids + output_ids, dtype=np.int64)),
            sample_params=params,
            finish_status=FinishStatus(),
            finish_token_index=-1,
        )
        return DecodeReq(req)

    def decode_stream(self, decode_req, output_ids, eos_ids=()):
        pieces = []
        for token_id in output_ids:
            decode_req.output_ids.append(token_id)
            pieces.append(decode_token(self.tokenizer, decode_req, token_id, eos_ids))
        return pieces

    def test_suppressed_eos_does_not_leak_into_next_chunk(self):
        prompt_ids = self.tokenizer.encode("prompt", add_special_tokens=False)
        eos_id = self.tokenizer.convert_tokens_to_ids("<image>")
        output_ids = (
            self.tokenizer.encode("hello", add_special_tokens=False)
            + [eos_id]
            + self.tokenizer.encode(" world", add_special_tokens=False)
        )
        decode_req = self.make_decode_req(prompt_ids, output_ids, skip_special_tokens=False)
        self.assertEqual("".join(self.decode_stream(decode_req, output_ids, [eos_id])), "hello world")

    def test_printed_eos_keeps_decoding_the_next_chunk(self):
        prompt_ids = self.tokenizer.encode("prompt", add_special_tokens=False)
        eos_id = self.tokenizer.convert_tokens_to_ids("<image>")
        output_ids = (
            self.tokenizer.encode("hello", add_special_tokens=False)
            + [eos_id]
            + self.tokenizer.encode(" world", add_special_tokens=False)
        )
        decode_req = self.make_decode_req(prompt_ids, output_ids, print_eos_token=True, skip_special_tokens=False)
        expected = self.tokenizer.decode(output_ids, skip_special_tokens=False)
        self.assertEqual("".join(self.decode_stream(decode_req, output_ids, [eos_id])), expected)

    def test_init_leaves_long_prompt_in_shared_memory(self):
        prompt_len = 128_000
        # Only attach the token array after initialization to catch eager reads.
        req = SimpleNamespace(request_id=1, group_req_id=1, input_len=prompt_len)
        decode_req = DecodeReq(req)
        self.assertEqual((decode_req.prefix_offset, decode_req.read_offset), (prompt_len - 5, prompt_len))

        req.shm_prompt_ids = SimpleNamespace(arr=np.arange(prompt_len + 1, dtype=np.int64))
        self.assertEqual(decode_req.get_next_token_id_and_index(), (prompt_len, prompt_len))

    def test_virtual_prompt_ids_at_boundary_and_large_values(self):
        output_ids = self.tokenizer.encode("hello world", add_special_tokens=False)
        for virtual_id in (MULTIMODAL_TOKEN_ID_START, 2 ** 31, 2 ** 32, 2 ** 63 - 2):
            with self.subTest(virtual_id=virtual_id):
                prompt_ids = self.tokenizer.encode("prompt", add_special_tokens=False) + [virtual_id]
                decode_req = self.make_decode_req(prompt_ids, output_ids)
                self.assertEqual("".join(self.decode_stream(decode_req, output_ids)), "hello world")

    def test_five_token_prompt_tail_and_partial_utf8_keep_original_positions(self):
        prompt_ids = self.tokenizer.encode("prompt", add_special_tokens=False) + [2 ** 40 + i for i in range(5)]
        output_ids = self.tokenizer.encode("你 world", add_special_tokens=False)
        decode_req = self.make_decode_req(prompt_ids, output_ids)
        original_tokens = decode_req.req.shm_prompt_ids.arr.copy()
        initial_offsets = (len(prompt_ids) - 5, len(prompt_ids))
        self.assertEqual((decode_req.prefix_offset, decode_req.read_offset), initial_offsets)

        pieces = []
        for index, token_id in enumerate(output_ids):
            shared_token_id, shared_index = decode_req.get_next_token_id_and_index()
            self.assertEqual(shared_token_id, token_id)
            self.assertEqual(shared_index, len(prompt_ids) + index)
            decode_req.output_ids.append(shared_token_id)
            pieces.append(decode_token(self.tokenizer, decode_req, token_id, []))
            if index < 2:
                self.assertEqual((decode_req.prefix_offset, decode_req.read_offset), initial_offsets)
            elif index == 2:
                self.assertEqual(
                    (decode_req.prefix_offset, decode_req.read_offset), (len(prompt_ids), len(prompt_ids) + 3)
                )

        self.assertEqual(pieces[:2], ["", ""])
        self.assertEqual("".join(pieces), "你 world")
        self.assertEqual(decode_req.output_ids, output_ids)
        np.testing.assert_array_equal(decode_req.req.shm_prompt_ids.arr, original_tokens)
        self.assertEqual(decode_req.read_offset, len(original_tokens))
        self.assertEqual(decode_req.prefix_offset, len(original_tokens) - 1)

    def test_added_and_special_tokens_keep_tokenizer_options(self):
        output_ids = self.tokenizer.encode("hello", add_special_tokens=False)
        output_ids += self.tokenizer.convert_tokens_to_ids(["<image>", "added_text"])
        for skip_special_tokens in (False, True):
            for add_spaces in (False, True):
                with self.subTest(skip_special_tokens=skip_special_tokens, add_spaces=add_spaces):
                    decode_req = self.make_decode_req(
                        [2 ** 40],
                        output_ids,
                        skip_special_tokens=skip_special_tokens,
                        add_spaces_between_special_tokens=add_spaces,
                    )
                    expected = self.tokenizer.decode(
                        output_ids,
                        skip_special_tokens=skip_special_tokens,
                        spaces_between_special_tokens=add_spaces,
                    )
                    self.assertEqual("".join(self.decode_stream(decode_req, output_ids)), expected)

    def test_text_only_prompt(self):
        prompt_ids = self.tokenizer.encode("prompt", add_special_tokens=False)
        output_ids = self.tokenizer.encode("你 world", add_special_tokens=False)
        decode_req = self.make_decode_req(prompt_ids, output_ids)
        self.assertEqual("".join(self.decode_stream(decode_req, output_ids)), "你 world")

    def test_length_limit_flushes_only_the_last_byte_token(self):
        char_ids = self.tokenizer.encode("你", add_special_tokens=False)
        for limit, expected in ((1, ["\ufffd"]), (2, ["", "\ufffd"]), (3, ["", "", "你"])):
            with self.subTest(limit=limit):
                output_ids = char_ids[:limit]
                decode_req = self.make_decode_req([1], output_ids, max_new_tokens=limit)
                decode_req.req.finish_status = FinishStatus(FinishStatus.FINISHED_LENGTH)
                decode_req.req.finish_token_index = limit
                self.assertEqual(self.decode_stream(decode_req, output_ids), expected)
                self.assertEqual(decode_req.read_offset, 1 + limit)

    def test_hidden_eos_in_generated_tokens(self):
        first, second, third = self.tokenizer.encode("你", add_special_tokens=False)
        eos = self.tokenizer.eos_token_id
        for ids, expected in (
            ([eos, eos], ["", ""]),
            ([first, eos, eos], ["", "", "\ufffd"]),
            ([first, eos, second, third], ["", "", "", "你"]),
            ([eos, first, second, third, first], ["", "", "", "你", "\ufffd"]),
        ):
            with self.subTest(ids=ids):
                decode_req = self.make_decode_req(
                    [eos], ids, ignore_eos=True, skip_special_tokens=False, max_new_tokens=len(ids)
                )
                decode_req.req.finish_status = FinishStatus(FinishStatus.FINISHED_LENGTH)
                decode_req.req.finish_token_index = len(ids)
                self.assertEqual(self.decode_stream(decode_req, ids, [eos]), expected)
                self.assertEqual(decode_req.output_ids, ids)
                if ids[-1] != eos:
                    self.assertEqual(decode_req.read_offset, 1 + len(ids))

    def test_prompt_eos_is_kept_and_print_eos_is_respected(self):
        eos = self.tokenizer.eos_token_id
        for show in (False, True):
            ids = [eos] + self.tokenizer.encode("x", add_special_tokens=False)
            decode_req = self.make_decode_req([eos], ids, print_eos_token=show, ignore_eos=True)
            with patch.object(self.tokenizer, "decode", wraps=self.tokenizer.decode) as decode:
                pieces = self.decode_stream(decode_req, ids, [eos])
            self.assertEqual(decode.call_args_list[0].args[0], [eos])
            self.assertEqual(pieces, ["[EOS]" if show else "", "x"])

    def test_stop_flushes_pending_bytes_without_repeating_complete_text(self):
        eos = self.tokenizer.eos_token_id
        char_ids = self.tokenizer.encode("你", add_special_tokens=False)
        for ids, expected in ((char_ids[:1], ["", "\ufffd"]), (char_ids, ["", "", "你", ""])):
            decode_req = self.make_decode_req([1], ids + [eos])
            decode_req.req.finish_status = FinishStatus(FinishStatus.FINISHED_STOP)
            decode_req.req.finish_token_index = 1 + len(ids)
            self.assertEqual(self.decode_stream(decode_req, ids + [eos], [eos]), expected)

    def test_simulated_finish_releases_without_flushing(self):
        eos = self.tokenizer.eos_token_id
        ids = self.tokenizer.encode("你", add_special_tokens=False)[:1] + [eos]
        for status in (
            FinishStatus.FINISHED_ABORTED,
            FinishStatus.FINISHED_ERROR,
            FinishStatus.FINISHED_PD_DECODE_CAPACITY,
        ):
            decode_req = self.make_decode_req([1], ids)
            decode_req.req.finish_status = FinishStatus(status)
            decode_req.req.finish_token_index = decode_req.req.candetoken_out_len = len(ids)
            self.assertEqual(self.decode_stream(decode_req, ids, [eos]), ["", ""])
            self.assertTrue(decode_req.can_set_release_mark())


if __name__ == "__main__":
    unittest.main()
