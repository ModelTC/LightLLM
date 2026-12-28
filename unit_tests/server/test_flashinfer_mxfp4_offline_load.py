import threading
from types import SimpleNamespace

import pytest
import torch

import lightllm.common.basemodel  # noqa: F401
import lightllm.common.quantization as quant_mod
from lightllm.common.quantization import (
    FLASHINFER_SM90_MXFP4_MOE_METHOD,
    FLASHINFER_SM90_NVFP4_MOE_METHOD,
    Quantcfg,
)
from lightllm.common.quantization.flashinfer_fp4_moe import FlashInferSm90Mxfp4MoeQuantizationMethod
from lightllm.common.quantization.quantize_method import WeightPack


def _make_v41_cfg(expert_dtype="mxfp4"):
    return {
        "model_type": "deepseek_v41",
        "n_layer": 2,
        "num_hidden_layers": 2,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "scale_fmt": "ue8m0",
            "expert_dtype": expert_dtype,
        },
    }


def test_quantcfg_selects_sm90_mxfp4_for_prepacked_checkpoint(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN", "1")
    monkeypatch.delenv("LIGHTLLM_FLASHINFER_GIN_FP4", raising=False)
    monkeypatch.setattr(quant_mod, "is_sm90_gpu", lambda: True)
    monkeypatch.setattr(quant_mod, "is_sm100_gpu", lambda: False)

    # Pre-packed mxfp4 auto-selects SM90 FlashInfer MXFP4 even without LIGHTLLM_FLASHINFER_GIN_FP4.
    qcfg = Quantcfg(_make_v41_cfg("mxfp4"), enable_ep_moe=True)
    assert qcfg.quant_cfg[0]["fused_moe"] == FLASHINFER_SM90_MXFP4_MOE_METHOD

    # Pre-packed fp4 normalized to mxfp4 also selects SM90 FlashInfer MXFP4.
    qcfg_fp4 = Quantcfg(_make_v41_cfg("fp4"), enable_ep_moe=True)
    assert qcfg_fp4.quant_cfg[0]["fused_moe"] == FLASHINFER_SM90_MXFP4_MOE_METHOD

    # Explicit mxfp4 env var works for both pre-packed mxfp4 and online fp8 checkpoints.
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN_FP4", "mxfp4")
    assert (
        Quantcfg(_make_v41_cfg("mxfp4"), enable_ep_moe=True).quant_cfg[0]["fused_moe"]
        == FLASHINFER_SM90_MXFP4_MOE_METHOD
    )
    assert (
        Quantcfg(_make_v41_cfg("fp8"), enable_ep_moe=True).quant_cfg[0]["fused_moe"] == FLASHINFER_SM90_MXFP4_MOE_METHOD
    )

    # nvfp4 env var is allowed for online fp8, but rejected for pre-packed mxfp4.
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN_FP4", "nvfp4")
    assert (
        Quantcfg(_make_v41_cfg("fp8"), enable_ep_moe=True).quant_cfg[0]["fused_moe"] == FLASHINFER_SM90_NVFP4_MOE_METHOD
    )
    with pytest.raises(ValueError, match="Pre-packed MXFP4"):
        Quantcfg(_make_v41_cfg("mxfp4"), enable_ep_moe=True)


def test_load_weight_and_e8m0_scale_bit_exact(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    qm = FlashInferSm90Mxfp4MoeQuantizationMethod()
    wp = WeightPack(
        weight=torch.zeros((16, 32), dtype=torch.uint8),
        weight_scale=torch.zeros((16, 2), dtype=torch.uint8),
    )
    raw_w = torch.randint(0, 256, (16, 32), dtype=torch.uint8)
    raw_s_u8 = torch.tensor([[120, 127]] * 16, dtype=torch.uint8)
    raw_s_e8m0 = raw_s_u8.view(torch.float8_e8m0fnu)

    qm.load_weight(raw_w, wp)
    qm.load_weight_scale(raw_s_e8m0, wp)
    assert wp.load_ok[:2] == [True, True]
    assert torch.equal(wp.weight, raw_w)
    # Must preserve raw UE8M0 exponent bytes (120, 127), NOT float-cast 2^(e-127)!
    assert torch.equal(wp.weight_scale, raw_s_u8)

    # Also accepts int8 weight and uint8 scale.
    wp2 = WeightPack(
        weight=torch.zeros((16, 32), dtype=torch.uint8),
        weight_scale=torch.zeros((16, 2), dtype=torch.uint8),
    )
    qm.load_weight(raw_w.view(torch.int8), wp2)
    qm.load_weight_scale(raw_s_u8, wp2)
    assert torch.equal(wp2.weight, raw_w)
    assert torch.equal(wp2.weight_scale, raw_s_u8)

    with pytest.raises(ValueError):
        qm.load_weight(torch.zeros((16, 32), dtype=torch.float8_e4m3fn), wp)
    with pytest.raises(ValueError):
        qm.load_weight_scale(torch.zeros((16, 2), dtype=torch.float32), wp)


def test_convert_skips_prepacked_mxfp4_even_across_shards(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    qm = FlashInferSm90Mxfp4MoeQuantizationMethod()
    wp1 = WeightPack(
        weight=torch.zeros((16, 32), dtype=torch.uint8),
        weight_scale=torch.zeros((16, 2), dtype=torch.uint8),
    )
    wp2 = WeightPack(
        weight=torch.zeros((64, 8), dtype=torch.uint8),
        weight_scale=torch.zeros((64, 1), dtype=torch.uint8),
    )
    experts = SimpleNamespace(
        get_hf_expert_ids=lambda: {0},
        expert_idx_to_local_idx={0: 0},
        w13=SimpleNamespace(weight=torch.zeros((1, 32, 32), dtype=torch.uint8)),
        w1_list=[wp1],
        w3_list=[wp1],
        w2_list=[wp2],
    )
    pending = {}
    lock = threading.Lock()
    # Shard 1 delivers ONLY the pre-packed scale (weight is in another shard).
    shard1 = {"layers.0.ffn.experts.0.w1.scale": torch.full((16, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)}
    qm.convert_fp8_b128_expert_weights(experts, "layers.0.ffn.experts", shard1, pending, lock)
    assert "layers.0.ffn.experts.0.w1.scale" in shard1
    assert pending == {}
    # Shard 2 delivers ONLY the pre-packed uint8 weight.
    shard2 = {"layers.0.ffn.experts.0.w1.weight": torch.zeros((16, 32), dtype=torch.uint8)}
    qm.convert_fp8_b128_expert_weights(experts, "layers.0.ffn.experts", shard2, pending, lock)
    assert "layers.0.ffn.experts.0.w1.weight" in shard2
    assert pending == {}
