import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lightllm.models.deepseek_v4.layer_weights.quant_utils import (
    prepare_fp8_weights,
    requant_fp8_block_to_block,
)
from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel
from lightllm.common.quantization import Quantcfg


def _dequant_block(weight_e4m3: torch.Tensor, scale: torch.Tensor, block_size: int) -> torch.Tensor:
    n, k = weight_e4m3.shape
    w = weight_e4m3.to(torch.float32).reshape(n // block_size, block_size, k // block_size, block_size)
    s = scale.to(torch.float32).reshape(n // block_size, 1, k // block_size, 1)
    return (w * s).reshape(n, k)


def _quantize_b32_ue8m0(x_bf16: torch.Tensor):
    n, k = x_bf16.shape
    x = x_bf16.float().reshape(n // 32, 32, k // 32, 32)
    amax = x.abs().amax(dim=(1, 3))
    scale_f32 = torch.exp2(torch.ceil(torch.log2(torch.clamp(amax, min=1e-4) / 448.0)))
    scale_e8m0 = scale_f32.to(torch.float8_e8m0fnu)
    q = torch.clamp(x / scale_e8m0.float().reshape(n // 32, 1, k // 32, 1), -448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(n, k).contiguous(), scale_e8m0.contiguous()


class TestDsparkDenseB128Requant(unittest.TestCase):
    def test_requant_b32_to_b128_accuracy_and_zero_tile_safety(self):
        torch.manual_seed(2026)
        n, k = 256, 384
        # Realistic neural-net weight distribution with an all-zero 128x128 tile to verify NaN/Inf safety.
        ref_bf16 = torch.randn((n, k), dtype=torch.bfloat16) * 0.05
        ref_bf16[:128, :128] = 0.0

        w_b32, s_b32 = _quantize_b32_ue8m0(ref_bf16)
        deq_b32 = _dequant_block(w_b32, s_b32, 32)

        w_b128, s_b128 = requant_fp8_block_to_block(
            w_b32, s_b32, src_block_size=32, dst_block_size=128, use_ue8m0_scales=True
        )
        self.assertEqual(w_b128.shape, (n, k))
        self.assertEqual(w_b128.dtype, torch.float8_e4m3fn)
        self.assertEqual(s_b128.shape, (n // 128, k // 128))
        self.assertEqual(s_b128.dtype, torch.float32)
        self.assertFalse(torch.isnan(s_b128).any())
        self.assertFalse(torch.isinf(s_b128).any())
        # UE8M0 scales must be exact powers of two.
        log2_s = torch.log2(s_b128)
        torch.testing.assert_close(log2_s, torch.round(log2_s), rtol=0, atol=0)

        deq_b128 = _dequant_block(w_b128, s_b128, 128)
        # All-zero tile stays exactly zero.
        self.assertEqual(deq_b128[:128, :128].abs().max().item(), 0.0)

        # Accuracy vs dequantized B32 reference.
        a = deq_b32.double().reshape(-1)
        b = deq_b128.double().reshape(-1)
        cos = ((a @ b) / (a.norm() * b.norm())).item()
        rel_l2 = ((a - b).norm() / a.norm()).item()
        self.assertGreater(cos, 0.9999)
        self.assertLess(rel_l2, 0.01)

        # Accuracy vs original BF16 reference (within normal FP8 E4M3 quantization noise).
        r = ref_bf16.double().reshape(-1)
        cos_bf16 = ((r @ b) / (r.norm() * b.norm())).item()
        self.assertGreater(cos_bf16, 0.998)

    def test_requant_accepts_uint8_e8m0_scale_view(self):
        torch.manual_seed(7)
        w_b32, s_b32 = _quantize_b32_ue8m0(torch.randn((128, 256), dtype=torch.bfloat16) * 0.1)
        w1, s1 = requant_fp8_block_to_block(w_b32, s_b32, 32, 128, use_ue8m0_scales=True)
        w2, s2 = requant_fp8_block_to_block(w_b32, s_b32.view(torch.uint8), 32, 128, use_ue8m0_scales=True)
        torch.testing.assert_close(s1, s2, rtol=0, atol=0)
        torch.testing.assert_close(w1.float(), w2.float(), rtol=0, atol=0)

    def test_prepare_fp8_weights_requantizes_b32_to_b128_in_place(self):
        torch.manual_seed(9)
        w_b32, s_b32 = _quantize_b32_ue8m0(torch.randn((128, 256), dtype=torch.bfloat16) * 0.05)
        weights = {
            "mtp.0.main_proj.weight": w_b32,
            "mtp.0.main_proj.scale": s_b32,
            "mtp.0.ffn.experts.0.w1.scale": torch.ones((4, 4), dtype=torch.float8_e8m0fnu),
        }
        matrix = SimpleNamespace(
            weight_names=["mtp.0.main_proj.weight"],
            weight_scale_names=["mtp.0.main_proj.weight_scale_inv"],
            quant_method=SimpleNamespace(block_size=128, use_ue8m0_scales=True),
        )
        prepare_fp8_weights(weights, (matrix,), torch.bfloat16, block_size=32, mxfp8=False)

        self.assertNotIn("mtp.0.main_proj.scale", weights)
        self.assertIn("mtp.0.main_proj.weight_scale_inv", weights)
        self.assertEqual(weights["mtp.0.main_proj.weight"].shape, (128, 256))
        self.assertEqual(weights["mtp.0.main_proj.weight_scale_inv"].shape, (1, 2))
        self.assertEqual(weights["mtp.0.main_proj.weight_scale_inv"].dtype, torch.float32)
        # Unrelated expert scale untouched.
        self.assertIn("mtp.0.ffn.experts.0.w1.scale", weights)

    def test_dspark_init_quant_opt_in_gating_and_mxfp4_preservation(self):
        cfg = {
            "model_type": "deepseek_v41",
            "n_layer": 40,
            "compress_ratios": [0] * 43,
            "expert_dtype": "fp4",
            "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            },
        }

        def _run_init_quant(env_val):
            model = DeepseekV4DSparkModel.__new__(DeepseekV4DSparkModel)
            model.config = cfg
            model.quant_cfg = Quantcfg(
                network_config=cfg,
                quant_type="none",
                enable_ep_moe=True,
                ep_moe_backend="deepep_v2_humming",
            )
            with patch.dict(os.environ, {"LIGHTLLM_DSPARK_DENSE_B128": env_val}), patch(
                "lightllm.models.deepseek_v4.model.DeepseekV4TpPartModel._init_quant", return_value=None
            ), patch("lightllm.common.quantization.deepgemm.HAS_DEEPGEMM", True):
                DeepseekV4DSparkModel._init_quant(model)
            return model.quant_cfg

        # Default OFF: keeps Triton B32 dense + Humming MXFP4 MoE.
        q_off = _run_init_quant("0")
        self.assertEqual(q_off.get_quant_type(40, "main_proj"), "fp8w8a8-b32-triton")
        self.assertEqual(q_off.get_quant_type(40, "wq_a"), "fp8w8a8-b32-triton")
        self.assertEqual(q_off.get_quant_type(40, "fused_moe"), "mxfp4w4a8-moe-1x32-humming")

        # Opt-in ON: upgrades all DSpark dense GEMMs to B128 DeepGEMM while keeping MoE on Humming MXFP4.
        q_on = _run_init_quant("1")
        self.assertEqual(q_on.get_quant_type(40, "main_proj"), "fp8w8a8-b128-deepgemm")
        self.assertEqual(q_on.get_quant_type(40, "wq_a"), "fp8w8a8-b128-deepgemm")
        self.assertEqual(q_on.get_quant_type(41, "wo_b"), "fp8w8a8-b128-deepgemm")
        self.assertEqual(q_on.get_quant_type(42, "shared_gate"), "fp8w8a8-b128-deepgemm")
        self.assertEqual(q_on.get_quant_type(40, "fused_moe"), "mxfp4w4a8-moe-1x32-humming")
        self.assertEqual(q_on.get_quant_type(42, "fused_moe"), "mxfp4w4a8-moe-1x32-humming")

    def test_dspark_super_init_quant_forwards_humming_ep_args_on_sm90(self):
        cfg = {
            "model_type": "deepseek_v41",
            "n_layer": 3,
            "draft_layer_start_id": 40,
            "compress_ratios": [0] * 43,
            "expert_dtype": "fp4",
            "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            },
        }

        def _make_model(enable_ep_moe: bool, ep_moe_backend: str):
            model = DeepseekV4DSparkModel.__new__(DeepseekV4DSparkModel)
            model.config = cfg
            model.quant_type = "none"
            model.quant_cfg_path = None
            model.expert_dtype = None
            model.args = SimpleNamespace(enable_ep_moe=enable_ep_moe, ep_moe_backend=ep_moe_backend)
            return model

        # Real DeepseekV4TpPartModel._init_quant path (unmocked) on SM90 with Humming EP MoE:
        model_ok = _make_model(enable_ep_moe=True, ep_moe_backend="deepep_v2_humming")
        with (
            patch.dict(os.environ, {"LIGHTLLM_DSPARK_DENSE_B128": "1"}),
            patch("lightllm.common.quantization.is_sm100_gpu", return_value=False),
            patch("lightllm.common.quantization.deepgemm.HAS_DEEPGEMM", True),
        ):
            DeepseekV4DSparkModel._init_quant(model_ok)
        self.assertEqual(model_ok.quant_cfg.get_quant_type(40, "fused_moe"), "mxfp4w4a8-moe-1x32-humming")
        self.assertEqual(model_ok.quant_cfg.get_quant_type(42, "fused_moe"), "mxfp4w4a8-moe-1x32-humming")
        self.assertEqual(model_ok.quant_cfg.get_quant_type(40, "wq_a"), "fp8w8a8-b128-deepgemm")

        # Without Humming EP MoE on non-SM100, fp4 experts still raise loudly:
        model_fail = _make_model(enable_ep_moe=False, ep_moe_backend="auto")
        with (
            patch("lightllm.common.quantization.is_sm100_gpu", return_value=False),
            self.assertRaisesRegex(RuntimeError, "SM100"),
        ):
            DeepseekV4DSparkModel._init_quant(model_fail)


if __name__ == "__main__":
    unittest.main()
