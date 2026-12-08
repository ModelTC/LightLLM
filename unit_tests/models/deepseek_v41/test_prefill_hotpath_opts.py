from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lightllm.common.basemodel.layer_weights.meta_weights.embedding_weight import LMHeadWeight
from lightllm.common.basemodel.triton_kernel.local_vocab_topk import local_vocab_topk
from lightllm.models.deepseek_v4.layer_infer import post_layer_infer as dsv4_post
from lightllm.models.llama.layer_infer import post_layer_infer as llama_post


class TestAlignedTargetLmHeadAndVocabTopk(unittest.TestCase):
    def _make_lm_head_weight(self, vocab_size, hidden_size, dtype):
        lm = LMHeadWeight.__new__(LMHeadWeight)
        lm.vocab_size = vocab_size
        lm.tp_vocab_start_id = 0
        lm.weight = torch.randn((vocab_size, hidden_size), dtype=dtype)
        lm.called = 0

        def _call(input, out=None, alloc_func=torch.empty):
            lm.called += 1
            return torch.mm(lm.weight, input)

        lm._forward = _call
        return lm

    def test_tp1_aligned_lm_head_parity_and_layout(self):
        torch.manual_seed(42)
        vocab_size, hidden_size = 128, 32
        args = SimpleNamespace(target_vocab_topk_sampling=None, draft_vocab_topk_sampling=None)

        for dtype in (torch.float32, torch.bfloat16):
            lm = self._make_lm_head_weight(vocab_size, hidden_size, dtype)
            layer_weight = SimpleNamespace(lm_head_weight_=lm)
            head = llama_post.LlamaPostLayerInfer.__new__(llama_post.LlamaPostLayerInfer)
            head.tp_world_size_ = 1
            head.alloc_tensor = lambda shape, dtype, device=None: torch.empty(shape, dtype=dtype, device=device)
            head._norm = lambda hidden, state, weight: hidden
            state = SimpleNamespace(is_draft_model=False, dist_group=None)

            for token_num in (1, 2, 3, 7, 8, 15, 16, 17, 100):
                hidden = torch.randn((token_num, hidden_size), dtype=dtype)
                local_logits = head._project_local_logits(hidden, token_num, layer_weight, state)
                self.assertEqual(lm.called, 0)
                self.assertEqual(local_logits.shape, (vocab_size, token_num))
                self.assertTrue(local_logits.T.is_contiguous())

                ref = torch.mm(lm.weight, hidden.t())
                torch.testing.assert_close(local_logits, ref, rtol=1e-2 if dtype == torch.bfloat16 else 1e-5, atol=1e-2 if dtype == torch.bfloat16 else 1e-5)

                with patch.object(llama_post, "get_env_start_args", return_value=args):
                    out = head._target_lm_head_and_gather(hidden, token_num, layer_weight, state)
                self.assertEqual(out.logits.shape, (token_num, vocab_size))
                self.assertEqual(out.logits.dtype, torch.float32)
                torch.testing.assert_close(
                    out.logits,
                    ref.t().float(),
                    rtol=1e-2 if dtype == torch.bfloat16 else 1e-5,
                    atol=1e-2 if dtype == torch.bfloat16 else 1e-5,
                )

                top_k = 16
                values, token_ids = head._vocab_parallel_topk(hidden, token_num, layer_weight, state, top_k)
                expected_vals = torch.topk(local_logits.T, k=top_k, dim=1, sorted=True).values.float()
                self.assertEqual(values.shape, (token_num, top_k))
                self.assertEqual(token_ids.shape, (token_num, top_k))
                self.assertTrue(token_ids.is_contiguous())
                torch.testing.assert_close(values, local_logits.T.gather(1, token_ids).float(), rtol=0, atol=0)
                torch.testing.assert_close(values.sort(dim=1, descending=True).values, expected_vals, rtol=0, atol=0)

    def test_tp_gt_1_falls_back_to_contiguous_vt_path(self):
        torch.manual_seed(7)
        lm = self._make_lm_head_weight(64, 16, torch.float32)
        layer_weight = SimpleNamespace(lm_head_weight_=lm)
        head = llama_post.LlamaPostLayerInfer.__new__(llama_post.LlamaPostLayerInfer)
        head.tp_world_size_ = 2
        head.alloc_tensor = lambda shape, dtype, device=None: torch.empty(shape, dtype=dtype, device=device)
        head._norm = lambda hidden, state, weight: hidden
        hidden = torch.randn((5, 16), dtype=torch.float32)
        local_logits = head._project_local_logits(hidden, 5, layer_weight, SimpleNamespace())
        self.assertEqual(lm.called, 1)
        self.assertTrue(local_logits.is_contiguous())
        self.assertEqual(local_logits.shape, (64, 5))

    def test_local_vocab_topk_fast_path_for_transposed_contiguous_tv(self):
        torch.manual_seed(11)
        logits_tv = torch.randn((9, 64), dtype=torch.float32)
        logits_vt = logits_tv.t()
        self.assertTrue(logits_vt.T.is_contiguous())
        vals, ids = local_vocab_topk(logits_vt, top_k=8)
        ref_vals = torch.topk(logits_tv, k=8, dim=1, sorted=True).values
        self.assertEqual(vals.shape, (9, 8))
        self.assertEqual(ids.shape, (9, 8))
        self.assertTrue(ids.is_contiguous())
        torch.testing.assert_close(vals, logits_tv.gather(1, ids), rtol=0, atol=0)
        torch.testing.assert_close(vals.sort(dim=1, descending=True).values, ref_vals, rtol=0, atol=0)


class TestDeepseekV4PostLayerPreSliceHcHead(unittest.TestCase):
    def _make_setup(self, vocab_size=32, hidden_size=8, hc_mult=4):
        head = dsv4_post.DeepseekV4PostLayerInfer.__new__(dsv4_post.DeepseekV4PostLayerInfer)
        head.tp_world_size_ = 1
        head.alloc_tensor = lambda shape, dtype, device=None: torch.empty(shape, dtype=dtype, device=device)
        head._norm = lambda hidden, state, weight: hidden

        lm = LMHeadWeight.__new__(LMHeadWeight)
        lm.vocab_size = vocab_size
        lm.tp_vocab_start_id = 0
        lm.weight = torch.randn((vocab_size, hidden_size), dtype=torch.float32)

        layer_weight = SimpleNamespace(
            network_config_={"hidden_size": hidden_size, "hc_mult": hc_mult, "rms_norm_eps": 1e-6},
            hc_head_fn_=SimpleNamespace(weight=torch.randn((hc_mult, hidden_size))),
            hc_head_scale_=SimpleNamespace(weight=torch.ones((1,))),
            hc_head_base_=SimpleNamespace(weight=torch.zeros((hc_mult,))),
            lm_head_weight_=lm,
        )
        return head, layer_weight

    def _fake_hc_head_factory(self, recorded_rows):
        def _fake_hc_head(x, fn, scale, base, streams, rms_eps, hc_eps, out):
            recorded_rows.append(x.shape[0])
            hidden = out.shape[1]
            # Deterministic row-wise stream collapse.
            reshaped = x.reshape(x.shape[0], streams, hidden)
            out.copy_((reshaped * fn.unsqueeze(0)).sum(dim=1))
            return out

        return _fake_hc_head

    def test_prefill_preslices_before_hc_head_and_preserves_parity(self):
        torch.manual_seed(123)
        head, layer_weight = self._make_setup()
        args = SimpleNamespace(target_vocab_topk_sampling=None, draft_vocab_topk_sampling=None)

        total_tokens = 32
        x = torch.randn((total_tokens, 4 * 8), dtype=torch.float32)
        state = SimpleNamespace(
            is_prefill=True,
            is_draft_model=False,
            return_all_prompt_logics=False,
            prompt_logics=None,
            batch_size=3,
            b_seq_len=torch.tensor([5, 12, 15], dtype=torch.long),
            b_ready_cache_len=torch.tensor([0, 0, 0], dtype=torch.long),
            dist_group=None,
        )

        recorded_rows = []
        with patch.object(dsv4_post, "hc_head", side_effect=self._fake_hc_head_factory(recorded_rows)), patch.object(
            llama_post, "get_env_start_args", return_value=args
        ):
            out = head.token_forward(x, state, layer_weight)

        self.assertEqual(recorded_rows, [3])
        self.assertIsNone(state.prompt_logics)
        self.assertEqual(out.logits.shape, (3, 32))

        # Reference: collapse all 32 rows first, then slice [4, 16, 31] and project.
        ref_collapsed = (x.reshape(total_tokens, 4, 8) * layer_weight.hc_head_fn_.weight.unsqueeze(0)).sum(dim=1)
        ref_logits = torch.mm(ref_collapsed[[4, 16, 31]], layer_weight.lm_head_weight_.weight.t())
        torch.testing.assert_close(out.logits, ref_logits, rtol=1e-5, atol=1e-5)

    def test_prefill_return_all_prompt_logics_collapses_all_tokens(self):
        torch.manual_seed(124)
        head, layer_weight = self._make_setup()
        args = SimpleNamespace(target_vocab_topk_sampling=None, draft_vocab_topk_sampling=None)

        total_tokens = 32
        x = torch.randn((total_tokens, 4 * 8), dtype=torch.float32)
        state = SimpleNamespace(
            is_prefill=True,
            is_draft_model=False,
            return_all_prompt_logics=True,
            prompt_logics=None,
            batch_size=3,
            b_seq_len=torch.tensor([5, 12, 15], dtype=torch.long),
            b_ready_cache_len=torch.tensor([0, 0, 0], dtype=torch.long),
            dist_group=None,
        )

        recorded_rows = []
        with patch.object(dsv4_post, "hc_head", side_effect=self._fake_hc_head_factory(recorded_rows)), patch.object(
            llama_post, "get_env_start_args", return_value=args
        ):
            out = head.token_forward(x, state, layer_weight)

        self.assertEqual(recorded_rows, [32])
        self.assertEqual(out.logits.shape, (3, 32))
        self.assertIsNotNone(state.prompt_logics)
        self.assertEqual(state.prompt_logics.shape, (32, 32))

        ref_collapsed = (x.reshape(total_tokens, 4, 8) * layer_weight.hc_head_fn_.weight.unsqueeze(0)).sum(dim=1)
        ref_all = torch.mm(ref_collapsed, layer_weight.lm_head_weight_.weight.t())
        torch.testing.assert_close(state.prompt_logics, ref_all, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out.logits, ref_all[[4, 16, 31]], rtol=1e-5, atol=1e-5)

    def test_decode_slices_last_batch_rows_before_hc_head(self):
        torch.manual_seed(125)
        head, layer_weight = self._make_setup()
        args = SimpleNamespace(target_vocab_topk_sampling=None, draft_vocab_topk_sampling=None)

        x = torch.randn((6, 4 * 8), dtype=torch.float32)
        state = SimpleNamespace(
            is_prefill=False,
            is_draft_model=False,
            return_all_prompt_logics=False,
            prompt_logics=None,
            batch_size=4,
            dist_group=None,
        )

        recorded_rows = []
        with patch.object(dsv4_post, "hc_head", side_effect=self._fake_hc_head_factory(recorded_rows)), patch.object(
            llama_post, "get_env_start_args", return_value=args
        ):
            out = head.token_forward(x, state, layer_weight)

        self.assertEqual(recorded_rows, [4])
        ref_collapsed = (x[-4:].reshape(4, 4, 8) * layer_weight.hc_head_fn_.weight.unsqueeze(0)).sum(dim=1)
        ref_logits = torch.mm(ref_collapsed, layer_weight.lm_head_weight_.weight.t())
        torch.testing.assert_close(out.logits, ref_logits, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
