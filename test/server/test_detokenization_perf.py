"""CPU unit tests for detokenization fast path, busy-spin fix, and HTTP token draining."""

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lightllm.models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer
from lightllm.server.core.objs import FinishStatus, Req, SamplingParams
from lightllm.server.core.objs.out_token_circlequeue import CircularQueue
from lightllm.server.detokenization import decode as decode_module
from lightllm.server.detokenization.decode import _resolve_fast_rust_decoder, decode_token
from lightllm.server.detokenization.decode_req import DecodeReq
from lightllm.server.detokenization.manager import DeTokenizationManager
from lightllm.server.httpserver.manager import HttpServerManager


def _make_fast_bpe_tokenizer():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=False)
    tok.add_special_tokens({"additional_special_tokens": ["<｜deepseek_image｜>", "<｜end▁of▁sentence｜>"]})
    tok.add_tokens(["<|tool_call|>"])
    return tok


def _make_fake_req(prompt_ids, output_ids, *, stop_sequences=None, finish=FinishStatus.NO_FINISH):
    params = SamplingParams()
    params.init(
        tokenizer=None,
        stop_sequences=stop_sequences or [],
        skip_special_tokens=True,
        add_spaces_between_special_tokens=True,
    )
    arr = np.array(prompt_ids + output_ids, dtype=np.int64)
    return SimpleNamespace(
        request_id=42,
        group_req_id=42,
        input_len=len(prompt_ids),
        sample_params=params,
        shm_prompt_ids=SimpleNamespace(arr=arr),
        shm_logprobs=SimpleNamespace(arr={"logprob": np.zeros(len(arr), dtype=np.float32)}),
        finish_token_index=len(arr) - 1 if finish != FinishStatus.NO_FINISH else -1,
        finish_status=FinishStatus(finish),
        candetoken_out_len=len(output_ids),
        out_tokens_queue=CircularQueue(),
        can_released_mark=False,
        ref_count=1,
        cumlogprob=0.0,
        prompt_cache_len=0,
        cpu_prompt_cache_len=0,
        disk_prompt_cache_len=0,
        mtp_accepted_token_num=0,
        mtp_verify_token_num=0,
        mtp_verify_step_num=0,
        get_output_logprobs_metadata=lambda *args: {},
        merge_final_token_metadata=AsyncMock(),
    )


class TestDetokenizationPerf(unittest.TestCase):
    def test_fast_rust_decoder_parity_with_hf_decode(self):
        tok = _make_fast_bpe_tokenizer()
        self.assertIsNotNone(_resolve_fast_rust_decoder(tok))

        text = "Hello, world! 你好世界 🙂 123\n\tdef foo(x): return x + 1"
        output_ids = tok.encode(text, add_special_tokens=False)
        output_ids += tok.convert_tokens_to_ids(["<｜deepseek_image｜>", "<|tool_call|>"])
        prompt_ids = tok.encode("Prompt:", add_special_tokens=False)

        for skip_special in (False, True):
            for add_spaces in (False, True):
                req_fast = _make_fake_req(prompt_ids, output_ids)
                req_fast.sample_params.skip_special_tokens = skip_special
                req_fast.sample_params.add_spaces_between_special_tokens = add_spaces
                dreq_fast = DecodeReq(req_fast)

                req_ref = _make_fake_req(prompt_ids, output_ids)
                req_ref.sample_params.skip_special_tokens = skip_special
                req_ref.sample_params.add_spaces_between_special_tokens = add_spaces
                dreq_ref = DecodeReq(req_ref)

                # Reference wrapper with custom decode forces legacy tokenizer.decode path.
                class _RefTok:
                    def decode(self, ids, **kwargs):
                        return tok.decode(ids, **kwargs)

                ref_tok = _RefTok()
                self.assertIsNone(_resolve_fast_rust_decoder(ref_tok))

                fast_pieces = []
                ref_pieces = []
                for tid in output_ids:
                    dreq_fast.output_ids.append(tid)
                    dreq_ref.output_ids.append(tid)
                    fast_pieces.append(decode_token(tok, dreq_fast, int(tid), []))
                    ref_pieces.append(decode_token(ref_tok, dreq_ref, int(tid), []))

                self.assertEqual(fast_pieces, ref_pieces)

    def test_deepseek_v4_wrapper_vision_oov_remapping_parity(self):
        base_tok = _make_fast_bpe_tokenizer()
        vocab_size = len(base_tok)
        wrapper = DeepSeekV4Tokenizer(
            base_tok,
            model_dir="/tmp",
            model_config={"vision_n_layers": 2, "vocab_size": vocab_size},
        )
        self.assertIsNotNone(_resolve_fast_rust_decoder(wrapper))

        prompt_ids = base_tok.encode("img:", add_special_tokens=False) + [vocab_size + 5]
        output_ids = base_tok.encode("ok 你好", add_special_tokens=False)

        req_fast = _make_fake_req(prompt_ids, output_ids)
        req_fast.sample_params.skip_special_tokens = False
        dreq_fast = DecodeReq(req_fast)

        class _RefWrapper:
            def decode(self, ids, **kwargs):
                return wrapper.decode(ids, **kwargs)

        req_ref = _make_fake_req(prompt_ids, output_ids)
        req_ref.sample_params.skip_special_tokens = False
        dreq_ref = DecodeReq(req_ref)

        fast_pieces = []
        ref_pieces = []
        for tid in output_ids:
            dreq_fast.output_ids.append(tid)
            dreq_ref.output_ids.append(tid)
            fast_pieces.append(decode_token(wrapper, dreq_fast, int(tid), []))
            ref_pieces.append(decode_token(_RefWrapper(), dreq_ref, int(tid), []))

        self.assertEqual(fast_pieces, ref_pieces)
        self.assertEqual("".join(fast_pieces), "ok 你好")

    def test_prefix_cache_skips_redecode_on_partial_utf8(self):
        tok = _make_fast_bpe_tokenizer()
        calls = []

        class _CountingTok:
            def decode(self, ids, **kwargs):
                calls.append(tuple(ids))
                return tok.decode(ids, **kwargs)

        prompt_ids = tok.encode("hi", add_special_tokens=False)
        output_ids = tok.encode("你", add_special_tokens=False)
        self.assertGreaterEqual(len(output_ids), 3)

        req = _make_fake_req(prompt_ids, output_ids)
        dreq = DecodeReq(req)
        ctok = _CountingTok()

        pieces = []
        for tid in output_ids:
            dreq.output_ids.append(tid)
            pieces.append(decode_token(ctok, dreq, int(tid), []))

        self.assertEqual("".join(pieces), "你")
        # 1 prefix decode on token 0 + 3 read decodes = 4 calls (instead of 6 without prefix caching).
        self.assertEqual(len(calls), len(output_ids) + 1)

    def test_gen_token_out_drains_mtp_burst_and_avoids_full_queue_busyspin(self):
        tok = _make_fast_bpe_tokenizer()
        prompt_ids = tok.encode("p", add_special_tokens=False)
        # 4 ready MTP tokens -> drained in 1 call with 1 ZMQ wakeup.
        output_ids = tok.encode("abcd", add_special_tokens=False)
        req = _make_fake_req(prompt_ids, output_ids)
        dreq = DecodeReq(req)

        wakeups = []
        manager = object.__new__(DeTokenizationManager)
        manager.req_id_to_out = {42: dreq}
        manager.tokenizer = tok
        manager.eos_id = []
        manager.all_special_ids = set()
        manager.pub_to_httpserver = SimpleNamespace(send_pyobj=lambda *a, **kw: wakeups.append(a))
        manager.shm_req_manager = SimpleNamespace(put_back_req_obj=lambda r: None)

        need_more = manager.gen_token_out()
        self.assertFalse(need_more)
        self.assertEqual(len(dreq.output_ids), len(output_ids))
        self.assertEqual(len(wakeups), 1)

        # Now test backpressure: 12 ready tokens exceed CircularQueue capacity (7).
        long_output = tok.encode("abcdefghijkl", add_special_tokens=False)
        req_full = _make_fake_req(prompt_ids, long_output)
        dreq_full = DecodeReq(req_full)
        manager.req_id_to_out = {42: dreq_full}
        wakeups.clear()

        need_more = manager.gen_token_out()
        self.assertTrue(dreq_full.out_queue_is_full())
        self.assertTrue(dreq_full.need_detoken())
        # Must return False when blocked solely on full out_tokens_queue so handle_loop sleeps instead of spinning.
        self.assertFalse(need_more)
        self.assertEqual(len(wakeups), 1)

        # Calling again while still full must not spin or emit spurious wakeups.
        need_more_again = manager.gen_token_out()
        self.assertFalse(need_more_again)
        self.assertEqual(len(wakeups), 1)

        # Stop-sequence request filling out_tokens_queue must still emit decoded_count wakeups
        # to avoid stranding tokens if httpserver pops 1 item right before seeing is_full()==False.
        req_stop_full = _make_fake_req(prompt_ids, long_output, stop_sequences=["END"])
        dreq_stop_full = DecodeReq(req_stop_full)
        manager.req_id_to_out = {42: dreq_stop_full}
        wakeups.clear()

        need_more_stop = manager.gen_token_out()
        self.assertTrue(dreq_stop_full.out_queue_is_full())
        self.assertFalse(need_more_stop)
        self.assertEqual(len(wakeups), len(dreq_stop_full.output_ids))
        self.assertGreater(len(wakeups), 1)

    def test_http_handle_loop_drains_ready_tokens_and_skips_idle_wakeups(self):
        async def run():
            manager = HttpServerManager.__new__(HttpServerManager)
            manager.tokenizer = None
            manager.args = SimpleNamespace(
                use_reward_model=False, enable_rl=False, enable_return_routed_experts=False, reasoning_parser=None
            )
            manager.pd_mode = SimpleNamespace(is_P_or_D=lambda: False)
            manager.is_multinode_tp_slave = False
            manager.recycle_resource_loop = AsyncMock()

            active_req = _make_fake_req([1, 2], [10, 11, 12, 13])
            for idx, ch in enumerate(("a", "b", "c", "d")):
                active_req.out_tokens_queue.push(ch, 2 + idx, False, idx + 1)

            idle_req = _make_fake_req([1, 2], [])
            idle_req.request_id = 43
            idle_req.group_req_id = 43

            active_status = SimpleNamespace(
                group_req_objs=SimpleNamespace(shm_req_objs=[active_req]),
                out_token_info_list=[],
                output_consumer_closed=False,
                return_output_logprobs=False,
                event=asyncio.Event(),
                lock=asyncio.Lock(),
            )
            idle_status = SimpleNamespace(
                group_req_objs=SimpleNamespace(shm_req_objs=[idle_req]),
                out_token_info_list=[],
                output_consumer_closed=False,
                return_output_logprobs=False,
                event=asyncio.Event(),
                lock=asyncio.Lock(),
            )
            manager.req_id_to_out_inf = {42: active_status, 43: idle_status}
            manager.zmq_recv_socket = SimpleNamespace(recv_pyobj=AsyncMock(side_effect=[None, StopAsyncIteration()]))

            with self.assertRaises(StopAsyncIteration):
                await manager.handle_loop()

            self.assertEqual([t[1] for t in active_status.out_token_info_list], ["a", "b", "c", "d"])
            self.assertTrue(active_status.event.is_set())
            self.assertEqual(idle_status.out_token_info_list, [])
            self.assertFalse(idle_status.event.is_set())

        asyncio.run(run())

    def test_step927_real_tokenizer_parity_if_present(self):
        model_dir = "/nvme/sensetime-sensenova-v69-flash-763b-fp8-v56-step927"
        if not os.path.isdir(model_dir):
            self.skipTest("Step927 checkpoint not present on this host")

        from lightllm.server.tokenizer import get_tokenizer

        tok = get_tokenizer(model_dir, "fast", trust_remote_code=True)
        self.assertIsNotNone(_resolve_fast_rust_decoder(tok))

        sample = (
            "Hello world! 你好，DeepSeek-V4.1！🚀\n"
            "```python\ndef f(x):\n    return {'k': [1, 2, 3]}\n```\n"
            "Special tokens check & emojis: 👨‍👩‍👧‍👦 café naïve."
        )
        prompt_ids = tok.encode("System prompt 中文", add_special_tokens=False)
        output_ids = tok.encode(sample, add_special_tokens=False)

        for skip_special in (False, True):
            req_fast = _make_fake_req(prompt_ids, output_ids)
            req_fast.sample_params.skip_special_tokens = skip_special
            dreq_fast = DecodeReq(req_fast)

            req_ref = _make_fake_req(prompt_ids, output_ids)
            req_ref.sample_params.skip_special_tokens = skip_special
            dreq_ref = DecodeReq(req_ref)

            class _RefTok:
                def decode(self, ids, **kwargs):
                    return tok.decode(ids, **kwargs)

            fast_pieces = []
            ref_pieces = []
            for tid in output_ids:
                dreq_fast.output_ids.append(tid)
                dreq_ref.output_ids.append(tid)
                fast_pieces.append(decode_token(tok, dreq_fast, int(tid), []))
                ref_pieces.append(decode_token(_RefTok(), dreq_ref, int(tid), []))

            self.assertEqual(fast_pieces, ref_pieces)
            self.assertEqual("".join(fast_pieces), sample)


if __name__ == "__main__":
    unittest.main()
