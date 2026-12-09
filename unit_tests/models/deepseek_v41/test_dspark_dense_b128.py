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


class TestDsparkMoeB128(unittest.TestCase):
    def test_mxfp4_unpack_and_pow2_tile_b128_accuracy_and_validation(self):
        from lightllm.common.quantization.w8a8 import _MXFP4_E2M1_LUT, _mxfp4_unpack_and_pow2_tile_b128_

        torch.manual_seed(11)
        experts, n, k = 2, 256, 256
        raw_u8 = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8)
        base_exp = torch.randint(120, 126, (experts, n // 128, 1, k // 128, 1), dtype=torch.int32)
        delta_exp = torch.randint(-2, 1, (experts, n // 128, 128, k // 128, 4), dtype=torch.int32)
        scale_u8 = (base_exp + delta_exp).reshape(experts, n, k // 32).to(torch.uint8)

        lut = torch.tensor(_MXFP4_E2M1_LUT, dtype=torch.float32)
        lo = (raw_u8 & 0x0F).to(torch.int64)
        hi = ((raw_u8 >> 4) & 0x0F).to(torch.int64)
        ref = (
            torch.stack((lut[lo], lut[hi]), dim=-1).view(experts, n, k // 32, 32)
            * torch.exp2(scale_u8.float() - 127.0).unsqueeze(-1)
        ).view(experts, n, k)

        fp8_w, tile_s = _mxfp4_unpack_and_pow2_tile_b128_(raw_u8, scale_u8)
        self.assertEqual(fp8_w.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(fp8_w.shape), (experts, n, k))
        self.assertEqual(tile_s.dtype, torch.float32)
        self.assertEqual(tuple(tile_s.shape), (experts, n // 128, k // 128))
        reconstructed = (
            fp8_w.float().view(experts, n // 128, 128, k // 128, 128)
            * tile_s.view(experts, n // 128, 1, k // 128, 1)
        ).view(experts, n, k)
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), reconstructed.flatten(), dim=0).item()
        self.assertGreater(cos, 0.9999)
        self.assertTrue(torch.isfinite(reconstructed).all())

        # Zero-tile safety: all-zero nibbles and zero exponent produce finite zero output.
        z_w, z_s = _mxfp4_unpack_and_pow2_tile_b128_(
            torch.zeros((1, 128, 64), dtype=torch.uint8),
            torch.zeros((1, 128, 4), dtype=torch.uint8),
        )
        self.assertTrue(torch.isfinite(z_w.float()).all())
        self.assertTrue(torch.isfinite(z_s).all())
        self.assertEqual(z_w.float().abs().max().item(), 0.0)

        # Wide intra-tile exponent spread (117 vs 127): E2M1 0.5 at exp=117 must NOT underflow to 0.
        spread_w = torch.full((1, 128, 64), 0x77, dtype=torch.uint8)  # 6.0 in all nibbles
        spread_w[0, 0, 0] = 0x11  # 0.5 in first two elements
        spread_s = torch.full((1, 128, 4), 127, dtype=torch.uint8)
        spread_s[0, 0, 0] = 117
        sw_fp8, ss_fp32 = _mxfp4_unpack_and_pow2_tile_b128_(spread_w, spread_s)
        val0 = (sw_fp8[0, 0, 0].float() * ss_fp32[0, 0, 0]).item()
        self.assertAlmostEqual(val0, 2.0**-11, places=8)

        # UE8M0 byte 255 (NaN) must be rejected loudly before tile reduction.
        nan_s = torch.full((1, 128, 4), 127, dtype=torch.uint8)
        nan_s[0, 0, 0] = 255
        with self.assertRaisesRegex(ValueError, "255"):
            _mxfp4_unpack_and_pow2_tile_b128_(torch.zeros((1, 128, 64), dtype=torch.uint8), nan_s)

        # Validation guards.
        with self.assertRaises(ValueError):
            _mxfp4_unpack_and_pow2_tile_b128_(
                torch.zeros((1, 128, 64), dtype=torch.float8_e4m3fn),
                torch.zeros((1, 128, 4), dtype=torch.uint8),
            )
        with self.assertRaises(ValueError):
            _mxfp4_unpack_and_pow2_tile_b128_(
                torch.zeros((1, 160, 64), dtype=torch.uint8),
                torch.zeros((1, 160, 4), dtype=torch.uint8),
            )

    def test_dspark_moe_b128_opt_in_gating_and_prefill_skip(self):
        from lightllm.common.quantization.w8a8 import (
            STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD,
            STEP927_POW2_B128_MOE_QUANT_METHOD,
        )

        def _make_model(expert_dtype: str, run_mode: str, expert_block_size=None):
            qcfg = {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": expert_dtype,
            }
            if expert_block_size is not None:
                qcfg["expert_weight_block_size"] = list(expert_block_size)
            cfg = {
                "model_type": "deepseek_v41",
                "n_layer": 3,
                "draft_layer_start_id": 40,
                "compress_ratios": [0] * 43,
                "expert_dtype": expert_dtype,
                "quantization_config": qcfg,
            }
            model = DeepseekV4DSparkModel.__new__(DeepseekV4DSparkModel)
            model.config = cfg
            model.quant_type = "none"
            model.quant_cfg_path = None
            model.expert_dtype = None
            model.args = SimpleNamespace(
                enable_ep_moe=True,
                ep_moe_backend="deepep_v2_humming",
                run_mode=run_mode,
            )
            return model

        # Default OFF: keeps Humming MXFP4.
        m_off = _make_model("fp4", "decode")
        with (
            patch.dict(os.environ, {"LIGHTLLM_DSPARK_MOE_B128": "0", "LIGHTLLM_DSPARK_DENSE_B128": "1"}),
            patch("lightllm.common.quantization.is_sm100_gpu", return_value=False),
            patch("lightllm.common.quantization.deepgemm.HAS_DEEPGEMM", True),
            patch("lightllm.utils.device_utils.is_sm90_gpu", return_value=True),
        ):
            DeepseekV4DSparkModel._init_quant(m_off)
        self.assertEqual(m_off.quant_cfg.get_quant_type(40, "fused_moe"), "mxfp4w4a8-moe-1x32-humming")

        # Opt-in ON on SM90 decode: upgrades MXFP4 -> mxfp4w4a8-moe-1x32-pow2tile-b128.
        m_dec = _make_model("fp4", "decode")
        with (
            patch.dict(os.environ, {"LIGHTLLM_DSPARK_MOE_B128": "1", "LIGHTLLM_DSPARK_DENSE_B128": "1"}),
            patch("lightllm.common.quantization.is_sm100_gpu", return_value=False),
            patch("lightllm.common.quantization.deepgemm.HAS_DEEPGEMM", True),
            patch("lightllm.utils.device_utils.is_sm90_gpu", return_value=True),
        ):
            DeepseekV4DSparkModel._init_quant(m_dec)
        self.assertEqual(m_dec.quant_cfg.get_quant_type(40, "fused_moe"), STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD)
        self.assertEqual(m_dec.quant_cfg.get_quant_type(42, "fused_moe"), STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD)
        self.assertEqual(m_dec.quant_cfg.get_quant_type(40, "wq_a"), "fp8w8a8-b128-deepgemm")

        # Opt-in ON on SM90 decode with 1x32 FP8 experts: upgrades to fp8w8a8-moe-1x32-pow2tile-b128.
        m_fp8 = _make_model("fp8", "decode", expert_block_size=[1, 32])
        with (
            patch.dict(os.environ, {"LIGHTLLM_DSPARK_MOE_B128": "1"}),
            patch("lightllm.common.quantization.is_sm100_gpu", return_value=False),
            patch("lightllm.common.quantization.deepgemm.HAS_DEEPGEMM", True),
            patch("lightllm.utils.device_utils.is_sm90_gpu", return_value=True),
        ):
            DeepseekV4DSparkModel._init_quant(m_fp8)
        self.assertEqual(m_fp8.quant_cfg.get_quant_type(40, "fused_moe"), STEP927_POW2_B128_MOE_QUANT_METHOD)

        # Prefill mode skips upgrade (prefill only runs kv_commit, never draft MoE).
        m_pre = _make_model("fp4", "prefill")
        with (
            patch.dict(os.environ, {"LIGHTLLM_DSPARK_MOE_B128": "1"}),
            patch("lightllm.common.quantization.is_sm100_gpu", return_value=False),
            patch("lightllm.common.quantization.deepgemm.HAS_DEEPGEMM", True),
            patch("lightllm.utils.device_utils.is_sm90_gpu", return_value=True),
        ):
            DeepseekV4DSparkModel._init_quant(m_pre)
        self.assertEqual(m_pre.quant_cfg.get_quant_type(40, "fused_moe"), "mxfp4w4a8-moe-1x32-humming")

        # Non-SM90 skips upgrade.
        m_non_sm90 = _make_model("fp4", "decode")
        with (
            patch.dict(os.environ, {"LIGHTLLM_DSPARK_MOE_B128": "1"}),
            patch("lightllm.common.quantization.is_sm100_gpu", return_value=False),
            patch("lightllm.common.quantization.deepgemm.HAS_DEEPGEMM", True),
            patch("lightllm.utils.device_utils.is_sm90_gpu", return_value=False),
        ):
            DeepseekV4DSparkModel._init_quant(m_non_sm90)
        self.assertEqual(m_non_sm90.quant_cfg.get_quant_type(40, "fused_moe"), "mxfp4w4a8-moe-1x32-humming")

    def test_mxfp4_pow2tile_b128_load_finalize_and_decode_gemm_gpu(self):
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import deepgemm as dg_mod
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.common import (
            check_ep_expert_dtype,
        )
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.humming import (
            get_ep_expert_alignment,
        )
        from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
            per_token_group_quant_fp8,
        )
        from lightllm.common.quantization.w8a8 import (
            _MXFP4_E2M1_LUT,
            Step927Mxfp4Pow2TileB128MoEQuantizationMethod,
        )

        if not torch.cuda.is_available() or not dg_mod.HAS_DEEPGEMM or not dg_mod.is_sm90_gpu():
            self.skipTest("Requires SM90 GPU with DeepGEMM")

        torch.manual_seed(17)
        device = torch.device("cuda", 0)
        E, H, I = 4, 256, 128
        qm = Step927Mxfp4Pow2TileB128MoEQuantizationMethod()
        check_ep_expert_dtype(qm)
        self.assertEqual(get_ep_expert_alignment(qm), 128)

        w13, (w1, w3) = qm.create_moe_weight(out_dims=[I, I], in_dim=H, dtype=torch.bfloat16, device_id=0, num_experts=E)
        w2, _ = qm.create_moe_weight(out_dims=[H], in_dim=I, dtype=torch.bfloat16, device_id=0, num_experts=E)
        self.assertEqual(tuple(w13.weight.shape), (E, 2 * I, H // 2))
        self.assertEqual(w13.weight.dtype, torch.uint8)

        raw_w13 = torch.randint(0, 256, (E, 2 * I, H // 2), device=device, dtype=torch.uint8)
        raw_s13 = torch.randint(122, 125, (E, 2 * I, H // 32), device=device, dtype=torch.uint8)
        raw_w2 = torch.randint(0, 256, (E, H, I // 2), device=device, dtype=torch.uint8)
        raw_s2 = torch.randint(122, 125, (E, H, I // 32), device=device, dtype=torch.uint8)

        qm.load_weight(raw_w13, w13)
        qm.load_weight_scale(raw_s13.view(torch.float8_e8m0fnu), w13)
        qm.load_weight(raw_w2, w2)
        qm.load_weight_scale(raw_s2.view(torch.float8_e8m0fnu), w2)

        moe_weight = SimpleNamespace(
            w13=w13,
            w2=w2,
            w1=w1,
            w3=w3,
            local_n_routed_experts=E,
            _get_expert_weight_list=lambda wp: [wp.get_expert(i) for i in range(E)],
        )
        qm.finalize_moe_weight(moe_weight)
        self.assertEqual(moe_weight.w13.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(moe_weight.w13.weight.shape), (E, 2 * I, H))
        self.assertEqual(tuple(moe_weight.w13.weight_scale.shape), (E, 2 * I // 128, H // 128))
        self.assertEqual(moe_weight.w1.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(moe_weight.w3.weight.dtype, torch.float8_e4m3fn)
        self.assertTrue(all(all(wp.load_ok) for wp in moe_weight.w1_list + moe_weight.w3_list + moe_weight.w2_list))

        # Verify decode_masked_group_gemm with align=64 matches exact FP32 MXFP4 reference.
        lut = torch.tensor(_MXFP4_E2M1_LUT, device=device, dtype=torch.float32)

        def _deq(raw, sc):
            lo, hi = (raw & 0x0F).long(), ((raw >> 4) & 0x0F).long()
            return (
                torch.stack((lut[lo], lut[hi]), dim=-1).view(raw.shape[0], raw.shape[1], -1, 32)
                * torch.exp2(sc.float() - 127.0).unsqueeze(-1)
            ).view(raw.shape[0], raw.shape[1], raw.shape[2] * 2)

        w13_ref, w2_ref = _deq(raw_w13, raw_s13), _deq(raw_w2, raw_s2)
        counts = [16, 20, 12, 18]
        align = 64
        max_rows = E * align
        x_bf16 = torch.randn((sum(counts), H), device=device, dtype=torch.bfloat16)
        xq, xs = per_token_group_quant_fp8(x_bf16, 128, dtype=torch.float8_e4m3fn, use_ue8m0_scales=True)
        recv_x = torch.zeros((max_rows, H), device=device, dtype=torch.float8_e4m3fn)
        sf_buf = torch.ones((H // 128, max_rows), device=device, dtype=torch.float32)
        recv_sf = sf_buf[:, :max_rows].T
        ends, starts, cur, off = [], [], 0, 0
        ref_rows = []
        for e, c in enumerate(counts):
            starts.append(cur)
            ends.append(cur + c)
            recv_x[cur : cur + c].copy_(xq[off : off + c])
            recv_sf[cur : cur + c].copy_(xs[off : off + c].float())
            xe = x_bf16[off : off + c].float()
            h = xe @ w13_ref[e].T
            gate, up = h[:, :I].clamp(max=10.0), h[:, I:].clamp(min=-10.0, max=10.0)
            ref_rows.append((torch.nn.functional.silu(gate) * up) @ w2_ref[e].T)
            cur += align
            off += c
        ref = torch.cat(ref_rows)
        out = dg_mod.decode_masked_group_gemm(
            recv_x=(recv_x, recv_sf),
            expert_token_psum=torch.tensor(ends, device=device, dtype=torch.int32),
            expert_alignment=align,
            dtype=torch.bfloat16,
            w1=moe_weight.w13.weight,
            w1_scale=moe_weight.w13.weight_scale,
            w2=moe_weight.w2.weight,
            w2_scale=moe_weight.w2.weight_scale,
            expected_m=16,
            alpha=1.0,
            limit=10.0,
            clamp_up_add_one=False,
            block_size_k=128,
            use_ue8m0_scales=True,
        )
        got = torch.cat([out[starts[e] : starts[e] + counts[e]].float() for e in range(E)])
        cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
        self.assertGreater(cos, 0.998, f"unexpected MXFP4->B128 GEMM cosine drop: {cos}")


if __name__ == "__main__":
    unittest.main()
