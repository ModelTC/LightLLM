import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import DeepseekV4TransformerLayerInfer


class TestWoAZeroCopyAndStep927MhcConfigs(unittest.TestCase):
    def test_get_o_zero_copy_bmm_layout_matches_baseline(self):
        torch.manual_seed(0)
        T, G, K, R, H = 7, 4, 16, 8, 12
        o_in = torch.randn(T, G * K, dtype=torch.float32)
        wo_a_w = torch.randn(G, K, R, dtype=torch.float32)
        wo_b_w = torch.randn(G * R, H, dtype=torch.float32)

        bmm_out_strides = []

        class _FakeWoA:
            def __init__(self, w):
                self.weight = w

            def bmm(self, inp, out=None, use_custom_tensor_mananger=True):
                self_out = out
                if self_out is not None:
                    bmm_out_strides.append(self_out.stride())
                return torch.bmm(inp, self.weight, out=self_out)

        class _FakeWoB:
            def __init__(self, w):
                self.weight = w

            def mm(self, inp):
                assert inp.is_contiguous(), "wo_b input must be contiguous without extra copy"
                return inp @ self.weight

        infer = object.__new__(DeepseekV4TransformerLayerInfer)
        infer.tp_groups = G
        infer.qk_rope_head_dim = 4
        infer._select_rope = lambda _state: (None, None)
        infer.alloc_tensor = lambda shape, dtype, **kwargs: torch.empty(shape, dtype=dtype)
        infer._tpsp_reduce = lambda input, infer_state: input

        lw = SimpleNamespace(o_proj_use_mm=False, wo_a_=_FakeWoA(wo_a_w), wo_b_=_FakeWoB(wo_b_w))

        with patch(
            "lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer.inverse_rotary_emb",
            lambda *args, **kwargs: None,
        ):
            out = infer._get_o(o_in.clone(), SimpleNamespace(), lw)

        ref = torch.bmm(o_in.reshape(T, G, K).transpose(0, 1), wo_a_w).transpose(0, 1).reshape(T, G * R) @ wo_b_w
        self.assertTrue(torch.allclose(out, ref, atol=1e-5, rtol=1e-5))
        self.assertEqual(len(bmm_out_strides), 1)
        # out=o_out.transpose(0, 1) has strides (R, G*R, 1) matching contiguous [T, G, R]
        self.assertEqual(bmm_out_strides[0], (R, G * R, 1))

    def test_step927_h200_mhc_json_configs_present_and_valid(self):
        base = "lightllm/common/triton_utils/autotune_kernel_configs/triton_3.6.0/NVIDIA_H200"
        expected = [
            "mhc_post:v1/{hidden=5120,post_mix_dtype=torch.float32,residual_mix_dtype=torch.float32,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
            "mhc_prenorm_projection:v1/{K=20480,M=24,fn_dtype=torch.float32,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
            "mhc_pre_norm:v1/{hidden=5120,n_splits=1,norm_dtype=torch.bfloat16,sinkhorn_iters=20,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
            "mhc_pre_norm:v1/{hidden=5120,n_splits=2,norm_dtype=torch.bfloat16,sinkhorn_iters=20,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
            "mhc_pre_norm:v1/{hidden=5120,n_splits=4,norm_dtype=torch.bfloat16,sinkhorn_iters=20,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
            "mhc_pre_norm:v1/{hidden=5120,n_splits=8,norm_dtype=torch.bfloat16,sinkhorn_iters=20,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
            "mhc_pre_norm:v1/{hidden=5120,n_splits=16,norm_dtype=torch.bfloat16,sinkhorn_iters=20,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
            "mhc_pre_norm:v1/{hidden=5120,n_splits=32,norm_dtype=torch.bfloat16,sinkhorn_iters=20,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json",
        ]
        for rel in expected:
            path = os.path.join(base, rel)
            self.assertTrue(os.path.isfile(path), f"missing config {path}")
            with open(path) as f:
                data = json.load(f)
            self.assertIsInstance(data, dict)
            self.assertGreater(len(data), 0)


if __name__ == "__main__":
    unittest.main()
