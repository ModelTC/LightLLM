import os
import unittest
from unittest import mock
import torch

import lightllm.common.basemodel  # noqa: F401
from lightllm.common.quantization import Quantcfg
from lightllm.common.quantization.humming import HUMMING_FP4_QUANT_METHOD, HUMMING_FP8_QUANT_METHOD
from lightllm.common.quantization.w8a8 import (
    STEP927_POW2_B128_MOE_QUANT_METHOD,
    _pow2_tile_b128_,
    use_pow2_b128_moe,
)


def _deepseek_v41_config(expert_dtype="fp8", expert_block_size=(1, 32)):
    qcfg = {
        "quant_method": "fp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": [128, 128],
    }
    if expert_block_size is not None:
        qcfg["expert_weight_block_size"] = list(expert_block_size)
    return {
        "model_type": "deepseek_v41",
        "n_layer": 2,
        "expert_dtype": expert_dtype,
        "quantization_config": qcfg,
    }


class TestPow2TileB128MoE(unittest.TestCase):
    def test_pow2_tile_b128_preserves_dequantized_weights(self):
        torch.manual_seed(0)
        experts, n, k = 2, 256, 256
        raw_fp8 = (torch.randn(experts, n, k) * 4.0).to(torch.float8_e4m3fn)
        # Realistic UE8M0 exponents with small per-block variation inside each 128x128 tile
        base_exp = torch.randint(120, 128, (experts, n // 128, 1, k // 128, 1), dtype=torch.int32)
        delta_exp = torch.randint(-2, 1, (experts, n // 128, 128, k // 128, 4), dtype=torch.int32)
        exp_u8 = (base_exp + delta_exp).reshape(experts, n, k // 32).to(torch.uint8)

        ref = (
            raw_fp8.float().view(experts, n, k // 32, 32)
            * torch.exp2(exp_u8.float() - 127.0).unsqueeze(-1)
        ).view(experts, n, k)

        weight = raw_fp8.clone()
        tile_scale = _pow2_tile_b128_(weight, exp_u8)

        self.assertEqual(tuple(tile_scale.shape), (experts, n // 128, k // 128))
        self.assertEqual(tile_scale.dtype, torch.float32)
        reconstructed = (
            weight.float().view(experts, n // 128, 128, k // 128, 128)
            * tile_scale.view(experts, n // 128, 1, k // 128, 1)
        ).view(experts, n, k)

        cos = torch.nn.functional.cosine_similarity(ref.flatten(), reconstructed.flatten(), dim=0).item()
        self.assertGreater(cos, 0.9995, f"unexpected cosine similarity drop: {cos}")

    def test_pow2_tile_b128_validates_shapes(self):
        w = torch.zeros((1, 160, 256), dtype=torch.float8_e4m3fn)
        s = torch.full((1, 160, 8), 127, dtype=torch.uint8)
        with self.assertRaises(ValueError):
            _pow2_tile_b128_(w, s)

        w_ok = torch.zeros((1, 128, 256), dtype=torch.float8_e4m3fn)
        s_bad = torch.full((1, 128, 4), 127, dtype=torch.uint8)
        with self.assertRaises(ValueError):
            _pow2_tile_b128_(w_ok, s_bad)

    def test_quantcfg_prefill_b128_opt_in_and_draft_isolation(self):
        cfg_main = _deepseek_v41_config(expert_dtype="fp8", expert_block_size=(1, 32))
        q_default = Quantcfg(
            cfg_main,
            enable_ep_moe=True,
            ep_moe_backend="deepep_v2_humming",
            prefill_b128=False,
        )
        self.assertEqual(q_default.get_quant_type(0, "fused_moe"), HUMMING_FP8_QUANT_METHOD)

        q_optin = Quantcfg(
            cfg_main,
            enable_ep_moe=True,
            ep_moe_backend="deepep_v2_humming",
            prefill_b128=True,
        )
        self.assertEqual(q_optin.get_quant_type(0, "fused_moe"), STEP927_POW2_B128_MOE_QUANT_METHOD)

        # FP4 draft checkpoint must never be switched to pow2tile-b128 even if prefill_b128=True.
        cfg_draft = _deepseek_v41_config(expert_dtype="fp4", expert_block_size=None)
        q_draft = Quantcfg(
            cfg_draft,
            enable_ep_moe=True,
            ep_moe_backend="deepep_v2_humming",
            prefill_b128=True,
        )
        self.assertEqual(q_draft.get_quant_type(0, "fused_moe"), HUMMING_FP4_QUANT_METHOD)

    def test_env_gating_separates_prefill_and_decode_and_excludes_draft(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTLLM_PREFILL_MOE_B128", None)
            os.environ.pop("LIGHTLLM_DECODE_MOE_B128", None)
            for mode in ("prefill", "normal", "decode"):
                self.assertFalse(use_pow2_b128_moe(mode, is_mtp_draft_model=False))

        with mock.patch.dict(os.environ, {"LIGHTLLM_PREFILL_MOE_B128": "1"}, clear=False):
            os.environ.pop("LIGHTLLM_DECODE_MOE_B128", None)
            self.assertTrue(use_pow2_b128_moe("prefill", is_mtp_draft_model=False))
            self.assertTrue(use_pow2_b128_moe("normal", is_mtp_draft_model=False))
            self.assertFalse(use_pow2_b128_moe("decode", is_mtp_draft_model=False))
            self.assertFalse(use_pow2_b128_moe("prefill", is_mtp_draft_model=True))

        with mock.patch.dict(os.environ, {"LIGHTLLM_DECODE_MOE_B128": "1"}, clear=False):
            os.environ.pop("LIGHTLLM_PREFILL_MOE_B128", None)
            self.assertFalse(use_pow2_b128_moe("prefill", is_mtp_draft_model=False))
            self.assertFalse(use_pow2_b128_moe("normal", is_mtp_draft_model=False))
            self.assertTrue(use_pow2_b128_moe("decode", is_mtp_draft_model=False))
            self.assertFalse(use_pow2_b128_moe("decode", is_mtp_draft_model=True))


if __name__ == "__main__":
    unittest.main()
