"""CPU-runnable unittest suite for FlashMLA `out=` keyword compatibility."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lightllm.common.basemodel.attention.nsa import dsv4_fp8_flashmla_sparse as mod


def _make_backend():
    backend = object.__new__(mod.DeepseekV4FlashMlaFp8SparseAttBackend)
    backend.tp_q_head_num = 16
    backend.padded_q_head_num = 64
    backend.swa_config = SimpleNamespace(get_attention_view=lambda packed_kv: packed_kv)
    backend.compressed_configs = {4: SimpleNamespace(get_attention_view=lambda packed_kv: packed_kv)}
    return backend


def _make_nsa_dict():
    return {
        "compress_ratio": 4,
        "head_dim_v": 8,
        "softmax_scale": 0.25,
        "swa_indices": None,
        "attn_sink": None,
        "swa_lengths": None,
        "extra_indices": None,
        "extra_lengths": None,
    }


class TestDsv4FlashMlaOutCompat(unittest.TestCase):
    def test_check_flashmla_supports_out_detection(self):
        def fn_with_out(q, k_cache, out=None):
            return q, None

        def fn_without_out(q, k_cache):
            return q, None

        self.assertTrue(mod._check_flashmla_supports_out(SimpleNamespace(flash_mla_with_kvcache=fn_with_out)))
        self.assertFalse(mod._check_flashmla_supports_out(SimpleNamespace(flash_mla_with_kvcache=fn_without_out)))
        self.assertFalse(mod._check_flashmla_supports_out(None))

    def test_prefill_and_decode_when_out_unsupported(self):
        backend = _make_backend()
        q = torch.randn((3, 64, 8))
        expected_full = torch.arange(3 * 64 * 8, dtype=torch.float32).view(3, 64, 8)
        seen_kwargs = []
        alloc_calls = []

        def fake_flashmla(**kwargs):
            seen_kwargs.append(kwargs)
            if "out" in kwargs:
                raise TypeError("flash_mla_with_kvcache() got an unexpected keyword argument 'out'")
            return expected_full.unsqueeze(1).clone(), None

        def spy_alloc(shape, **kw):
            alloc_calls.append(shape)
            return torch.empty(shape, **kw)

        prefill_state = mod._PrefillAttState(backend=backend, sched_meta_by_ratio={4: "meta"})
        decode_state = mod._DecodeAttState(
            backend=backend, sched_meta_by_ratio={4: "meta"}, capture_sched_meta_by_ratio={4: "meta"}
        )
        nsa = _make_nsa_dict()

        with (
            patch.object(mod, "flashmla", SimpleNamespace(flash_mla_with_kvcache=fake_flashmla)),
            patch.object(mod, "_FLASHMLA_SUPPORTS_OUT", False),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            # 1) prefill_att with out=None: no `out` kwarg, no redundant alloc_func call.
            res1 = prefill_state.prefill_att(
                q, (torch.empty(1), torch.empty(1)), None,
                att_control=mod.AttControl(nsa_prefill=True, nsa_prefill_dict=nsa),
                alloc_func=spy_alloc,
                out=None,
            )
            self.assertEqual(alloc_calls, [])
            self.assertNotIn("out", seen_kwargs[-1])
            torch.testing.assert_close(res1, expected_full[:, :16])

            # 2) prefill_att with caller-supplied out=: copies result into caller buffer in-place!
            caller_out = torch.full((3, 64, 8), -1.0)
            res2 = prefill_state.prefill_att(
                q, (torch.empty(1), torch.empty(1)), None,
                att_control=mod.AttControl(nsa_prefill=True, nsa_prefill_dict=nsa),
                alloc_func=spy_alloc,
                out=caller_out,
            )
            self.assertEqual(alloc_calls, [])
            self.assertNotIn("out", seen_kwargs[-1])
            self.assertEqual(res2.data_ptr(), caller_out.data_ptr())
            torch.testing.assert_close(caller_out, expected_full)
            torch.testing.assert_close(res2, expected_full[:, :16])

            # 3) decode_att: no `out` kwarg, no redundant alloc_func call.
            res3 = decode_state.decode_att(
                q, (torch.empty(1), torch.empty(1)), None,
                att_control=mod.AttControl(nsa_decode=True, nsa_decode_dict=nsa),
                alloc_func=spy_alloc,
            )
            self.assertEqual(alloc_calls, [])
            self.assertNotIn("out", seen_kwargs[-1])
            torch.testing.assert_close(res3, expected_full[:, :16])

    def test_prefill_and_decode_when_out_supported(self):
        backend = _make_backend()
        q = torch.randn((2, 64, 8))
        expected_full = torch.arange(2 * 64 * 8, dtype=torch.float32).view(2, 64, 8)
        seen_kwargs = []
        alloc_calls = []

        def fake_flashmla_with_out(**kwargs):
            seen_kwargs.append(kwargs)
            out_buf = kwargs["out"]
            out_buf.copy_(expected_full.unsqueeze(1))
            return out_buf, None

        def spy_alloc(shape, **kw):
            buf = torch.empty(shape, **kw)
            alloc_calls.append(buf)
            return buf

        prefill_state = mod._PrefillAttState(backend=backend, sched_meta_by_ratio={4: "meta"})
        decode_state = mod._DecodeAttState(
            backend=backend, sched_meta_by_ratio={4: "meta"}, capture_sched_meta_by_ratio={4: "meta"}
        )
        nsa = _make_nsa_dict()

        with (
            patch.object(mod, "flashmla", SimpleNamespace(flash_mla_with_kvcache=fake_flashmla_with_out)),
            patch.object(mod, "_FLASHMLA_SUPPORTS_OUT", True),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            res1 = prefill_state.prefill_att(
                q, (torch.empty(1), torch.empty(1)), None,
                att_control=mod.AttControl(nsa_prefill=True, nsa_prefill_dict=nsa),
                alloc_func=spy_alloc,
                out=None,
            )
            self.assertEqual(len(alloc_calls), 1)
            self.assertIn("out", seen_kwargs[-1])
            self.assertEqual(res1.data_ptr(), alloc_calls[0].data_ptr())
            torch.testing.assert_close(res1, expected_full[:, :16])

            res2 = decode_state.decode_att(
                q, (torch.empty(1), torch.empty(1)), None,
                att_control=mod.AttControl(nsa_decode=True, nsa_decode_dict=nsa),
                alloc_func=spy_alloc,
            )
            self.assertEqual(len(alloc_calls), 2)
            self.assertIn("out", seen_kwargs[-1])
            self.assertEqual(res2.data_ptr(), alloc_calls[1].data_ptr())
            torch.testing.assert_close(res2, expected_full[:, :16])


if __name__ == "__main__":
    unittest.main()
