import threading
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.quantization import Quantcfg
from lightllm.common.quantization.flashinfer_fp4_moe import (
    FLASHINFER_SM90_FP4_MOE_METHODS,
    FLASHINFER_SM90_MXFP4_MOE_METHOD,
    FLASHINFER_SM90_NVFP4_MOE_METHOD,
    FlashInferSm90Mxfp4MoeQuantizationMethod,
    FlashInferSm90Nvfp4MoeQuantizationMethod,
    _e2m1_lut,
    dequant_fp8_b128,
    fold_nvfp4_scales,
    get_flashinfer_gin_fp4_mode,
    interleave_fp4_fp8,
    interleave_gate_up_8,
    nvfp4_kperm_payload,
    nvfp4_kperm_tensor,
    nvfp4_swap_kperm_scale_pairs,
    preprocess_humming_mxfp4_chunk,
    quantize_mxfp4_matrix,
    quantize_nvfp4_matrix,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_fp8_b128_matrix(m: int, k: int, *, seed: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_f32 = torch.randn((m, k), generator=gen, dtype=torch.float32).to(device)
    blocks = w_f32.reshape(m // 128, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0)
    scale_u8 = (exp + 127.0).to(torch.uint8)
    scale_f32 = torch.exp2(scale_u8.float() - 127.0)
    w_fp8 = (blocks / scale_f32[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(m, k)
    return w_fp8.contiguous(), scale_u8.contiguous()


def _dequant_mxfp4(payload: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    m, half_k = payload.shape
    k = half_k * 2
    codes = torch.empty((m, k), dtype=torch.uint8, device=payload.device)
    codes[..., 0::2] = payload & 0x0F
    codes[..., 1::2] = payload >> 4
    vals = _e2m1_lut(payload.device)[codes.to(torch.int32)]
    scale = torch.exp2(scale_e8m0.float() - 127.0)
    return (vals.reshape(m, k // 32, 32) * scale.unsqueeze(-1)).reshape(m, k)


def _dequant_nvfp4(payload: torch.Tensor, scale_e4m3_u8: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    m, half_k = payload.shape
    k = half_k * 2
    codes = torch.empty((m, k), dtype=torch.uint8, device=payload.device)
    codes[..., 0::2] = payload & 0x0F
    codes[..., 1::2] = payload >> 4
    vals = _e2m1_lut(payload.device)[codes.to(torch.int32)]
    scale_f32 = scale_e4m3_u8.view(torch.float8_e4m3fn).float() * global_scale.float()
    return (vals.reshape(m, k // 16, 16) * scale_f32.unsqueeze(-1)).reshape(m, k)


def test_fp8_b128_to_mxfp4_roundtrip_accuracy() -> None:
    device = torch.device("cuda")
    w_fp8, s_u8 = _make_fp8_b128_matrix(m=256, k=512, seed=7, device=device)
    ref = dequant_fp8_b128(weight_fp8=w_fp8, scale=s_u8, block_size=128)
    payload, scale_e8m0 = quantize_mxfp4_matrix(ref)

    assert payload.shape == (256, 256) and payload.dtype == torch.uint8
    assert scale_e8m0.shape == (256, 16) and scale_e8m0.dtype == torch.uint8

    recon = _dequant_mxfp4(payload, scale_e8m0)
    rel_l2 = (recon - ref).norm() / ref.norm()
    assert float(rel_l2) < 0.14


def test_fp8_b128_to_nvfp4_roundtrip_accuracy() -> None:
    device = torch.device("cuda")
    w1_fp8, s1_u8 = _make_fp8_b128_matrix(m=256, k=512, seed=11, device=device)
    w3_fp8, s3_u8 = _make_fp8_b128_matrix(m=256, k=512, seed=13, device=device)
    ref1 = dequant_fp8_b128(weight_fp8=w1_fp8, scale=s1_u8, block_size=128)
    ref3 = dequant_fp8_b128(weight_fp8=w3_fp8, scale=s3_u8, block_size=128)

    shared_amax = torch.maximum(ref1.abs().amax(), ref3.abs().amax())
    shared_g = (shared_amax / (6.0 * 448.0)).clamp_min(1e-30).to(torch.float32)

    p1, sc1, g1 = quantize_nvfp4_matrix(ref1, global_scale=shared_g)
    p3, sc3, g3 = quantize_nvfp4_matrix(ref3, global_scale=shared_g)

    assert p1.shape == (256, 256) and p1.dtype == torch.uint8
    assert sc1.shape == (256, 32) and sc1.dtype == torch.uint8
    assert torch.equal(g1, shared_g) and torch.equal(g3, shared_g)

    rel_l2_1 = (_dequant_nvfp4(payload=p1, scale_e4m3_u8=sc1, global_scale=g1) - ref1).norm() / ref1.norm()
    rel_l2_3 = (_dequant_nvfp4(payload=p3, scale_e4m3_u8=sc3, global_scale=g3) - ref3).norm() / ref3.norm()
    assert float(rel_l2_1) < 0.11
    assert float(rel_l2_3) < 0.11


def test_humming_mxfp4_preprocessing_and_clamped_exp_range() -> None:
    device = torch.device("cuda")
    # 2 experts, M=128, K=256 -> half_k=128, K//32=8
    payload = torch.randint(0, 256, (2, 128, 128), dtype=torch.uint8, device=device)
    # Deliberately create exponent spread > HUMMING_MAX_EXP_RANGE (11) to exercise delta > 0 rescaling.
    raw_e8m0 = torch.full((2, 128, 8), 120, dtype=torch.uint8, device=device)
    raw_e8m0[0, 0, 0] = 140  # spread = 20 > 11
    raw_e8m0[1, 1, 1] = 125  # spread = 5 <= 11

    interleaved, folded_offset, residual_x64 = preprocess_humming_mxfp4_chunk(payload, raw_e8m0)

    assert interleaved.shape == (2, 128, 128) and interleaved.dtype == torch.uint8
    assert folded_offset.shape == (2, 2, 2, 16, 16) and folded_offset.dtype == torch.uint8
    assert int(folded_offset.min()) >= 1 and int(folded_offset.max()) <= 12
    assert residual_x64.shape == (2,) and residual_x64.dtype == torch.float32
    assert bool((torch.isfinite(residual_x64) & (residual_x64 > 0)).all())


def test_nvfp4_kperm_interleave_and_scale_folding() -> None:
    device = torch.device("cuda")
    p = torch.randint(0, 256, (1, 128, 128), dtype=torch.uint8, device=device)
    s = torch.randint(1, 120, (1, 128, 16), dtype=torch.uint8, device=device)

    for kperm in (32, 64):
        pk = nvfp4_kperm_payload(p, kperm)
        assert pk.shape == p.shape
        sk = nvfp4_kperm_tensor(tensor=s, dim=1, kperm=kperm)
        assert sk.shape == s.shape

    p_gu = interleave_gate_up_8(p, intermediate=64)
    s_gu = interleave_gate_up_8(s, intermediate=64)
    assert p_gu.shape == p.shape and s_gu.shape == s.shape

    s_swapped = nvfp4_swap_kperm_scale_pairs(s_gu)
    assert s_swapped.shape == s.shape
    p_int = interleave_fp4_fp8(p_gu)
    s_fold = fold_nvfp4_scales(s_swapped)
    assert p_int.shape == p.shape
    assert s_fold.shape == (1, 2, 2, 32, 16)


@pytest.mark.parametrize("mode", ["mxfp4", "nvfp4"])
def test_convert_fp8_b128_expert_weights_split_shards_and_redundant_slot(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    qmethod = (
        FlashInferSm90Mxfp4MoeQuantizationMethod() if mode == "mxfp4" else FlashInferSm90Nvfp4MoeQuantizationMethod()
    )

    # 3 local slots mapping logical experts [2, 5, 2] (expert 2 duplicated as redundant slot).
    local_eids = [2, 5, 2]
    inter, hidden = 128, 256
    w13, w13_list = qmethod.create_moe_weight(
        out_dims=[inter, inter], in_dim=hidden, dtype=torch.bfloat16, device_id=0, num_experts=len(local_eids)
    )
    w2, _ = qmethod.create_moe_weight(
        out_dims=[hidden], in_dim=inter, dtype=torch.bfloat16, device_id=0, num_experts=len(local_eids)
    )
    experts_weight = SimpleNamespace(
        layer_num_=0,
        local_logic_expert_ids_list=local_eids,
        lock=threading.Lock(),
        row_slicer=None,
        col_slicer=None,
        w13=w13,
        w2=w2,
        w1_list=[w13_list[0].get_expert(i) for i in range(len(local_eids))],
        w3_list=[w13_list[1].get_expert(i) for i in range(len(local_eids))],
        w2_list=[w2.get_expert(i) for i in range(len(local_eids))],
    )

    prefix = "layers.0.ffn.experts"
    shard1 = {}
    shard2 = {}
    # Put weights in shard 1 and scales in shard 2 (plus an unowned expert 99 that must remain untouched).
    for eid in (2, 5, 99):
        for proj, (m, k) in (("w1", (inter, hidden)), ("w3", (inter, hidden)), ("w2", (hidden, inter))):
            w_fp8, s_u8 = _make_fp8_b128_matrix(m=m, k=k, seed=eid * 10 + ord(proj[1]), device=torch.device("cpu"))
            shard1[f"{prefix}.{eid}.{proj}.weight"] = w_fp8
            shard2[f"{prefix}.{eid}.{proj}.scale"] = s_u8

    pending = {}
    lock = threading.Lock()
    qmethod.convert_fp8_b128_expert_weights(
        experts_weight=experts_weight, weight_prefix=prefix, weights=shard1, pending=pending, lock=lock
    )
    # Unowned expert 99 stays in shard1; owned experts moved to pending awaiting scales.
    assert f"{prefix}.99.w1.weight" in shard1
    assert f"{prefix}.2.w1.weight" not in shard1 and len(pending) == 6

    qmethod.convert_fp8_b128_expert_weights(
        experts_weight=experts_weight, weight_prefix=prefix, weights=shard2, pending=pending, lock=lock
    )
    assert len(pending) == 0
    assert f"{prefix}.99.w1.scale" in shard2

    for wp in experts_weight.w1_list + experts_weight.w3_list + experts_weight.w2_list:
        assert all(wp.load_ok)

    # Redundant slot 2 must equal slot 0 (both logical expert 2).
    assert torch.equal(w13.weight[0], w13.weight[2])
    assert torch.equal(w13.weight_scale[0], w13.weight_scale[2])
    assert torch.equal(w2.weight[0], w2.weight[2])
    assert torch.equal(w2.weight_scale[0], w2.weight_scale[2])

    # finalize_moe_weight validates NVFP4 global_scale and safely no-ops when fi_gin is None.
    import lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.entry as ep_entry

    monkeypatch.setattr(ep_entry.dist_group_manager, "fi_gin", None, raising=False)
    qmethod.finalize_moe_weight(experts_weight)
    if mode == "nvfp4":
        assert torch.equal(w13.global_scale[0], w13.global_scale[2])
        assert torch.equal(w2.global_scale[0], w2.global_scale[2])


def test_flashinfer_gin_fp4_env_and_quantcfg_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    import lightllm.common.quantization as quant_mod
    from lightllm.utils import envs_utils

    monkeypatch.delenv("LIGHTLLM_FLASHINFER_GIN", raising=False)
    monkeypatch.delenv("LIGHTLLM_FLASHINFER_GIN_FP4", raising=False)
    assert get_flashinfer_gin_fp4_mode() is None

    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN_FP4", "1")
    assert get_flashinfer_gin_fp4_mode() == "mxfp4"
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN_FP4", "nvfp4")
    assert get_flashinfer_gin_fp4_mode() == "nvfp4"
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN_FP4", "invalid_fmt")
    with pytest.raises(ValueError, match="Unsupported LIGHTLLM_FLASHINFER_GIN_FP4"):
        get_flashinfer_gin_fp4_mode()

    cfg = {
        "model_type": "deepseek_v41",
        "n_layer": 2,
        "expert_dtype": "fp8",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    monkeypatch.setattr(quant_mod, "is_sm90_gpu", lambda: True)
    monkeypatch.setattr(quant_mod, "get_env_start_args", lambda: SimpleNamespace(enable_ep_moe=True))

    # Default (LIGHTLLM_FLASHINFER_GIN off): stays fp8w8a8-b128-deepgemm.
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN", "0")
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN_FP4", "mxfp4")
    envs_utils.enable_env_vars.cache_clear()
    try:
        assert Quantcfg(cfg).get_quant_method(0, "fused_moe").method_name == "fp8w8a8-b128-deepgemm"

        # Opt-in MXFP4 on SM90 EP.
        monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN", "1")
        envs_utils.enable_env_vars.cache_clear()
        assert Quantcfg(cfg).get_quant_method(0, "fused_moe").method_name == FLASHINFER_SM90_MXFP4_MOE_METHOD

        # Opt-in NVFP4 on SM90 EP.
        monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN_FP4", "nvfp4")
        assert Quantcfg(cfg).get_quant_method(0, "fused_moe").method_name == FLASHINFER_SM90_NVFP4_MOE_METHOD
    finally:
        envs_utils.enable_env_vars.cache_clear()


@pytest.mark.parametrize("mode", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("model_kind", ["v41_dspark", "v4_mtp"])
def test_v41_dspark_and_mtp_layer_weight_load_fp8_to_fp4_p0(
    monkeypatch: pytest.MonkeyPatch, mode: str, model_kind: str
) -> None:
    """P0 regression: DeepseekV41DSparkTransformerLayerWeight & MTP must convert FP8-B128 experts to FP4 on load."""
    from lightllm.models.deepseek_v41_dspark.layer_weights.transformer_layer_weight import (
        DeepseekV41DSparkTransformerLayerWeight,
    )
    from lightllm.models.deepseek_v4_mtp.layer_weights.transformer_layer_weight import (
        DeepseekV4MTPTransformerLayerWeight,
    )
    from lightllm.utils import envs_utils

    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_GLOBAL_RANK", "0")
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", "0")
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN", "1")
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN_FP4", mode)
    envs_utils.enable_env_vars.cache_clear()

    import lightllm.common.quantization as quant_mod
    import lightllm.models.deepseek_v41_dspark.layer_weights.transformer_layer_weight as dspark_mod
    import lightllm.models.deepseek_v4_mtp.layer_weights.transformer_layer_weight as mtp_mod

    fake_args = SimpleNamespace(
        enable_ep_moe=True,
        enable_fused_shared_experts=False,
        ep_redundancy_expert_config_path=None,
    )
    monkeypatch.setattr(quant_mod, "is_sm90_gpu", lambda: True)
    monkeypatch.setattr(quant_mod, "get_env_start_args", lambda: fake_args)
    monkeypatch.setattr(dspark_mod, "get_env_start_args", lambda: fake_args)
    monkeypatch.setattr(mtp_mod, "get_env_start_args", lambda: fake_args)

    cfg = {
        "model_type": "deepseek_v41",
        "n_layer": 2,
        "hidden_size": 256,
        "num_attention_heads": 4,
        "head_dim": 128,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 128,
        "o_lora_rank": 128,
        "o_groups": 2,
        "index_n_heads": 4,
        "index_head_dim": 64,
        "n_routed_experts": 2,
        "moe_intermediate_size": 128,
        "num_experts_per_tok": 2,
        "num_hash_layers": 0,
        "vocab_size": 1024,
        "hc_mult": 2,
        "compress_ratios": [0, 0],
        "draft_layer_start_id": 1,
        "expert_dtype": "fp8",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    try:
        qcfg = Quantcfg(cfg)
        if model_kind == "v41_dspark":
            lw = DeepseekV41DSparkTransformerLayerWeight(
                layer_num=1, data_type=torch.bfloat16, network_config=cfg, quant_cfg=qcfg
            )
        else:
            lw = DeepseekV4MTPTransformerLayerWeight(
                layer_num=1, data_type=torch.bfloat16, network_config=cfg, quant_cfg=qcfg
            )
        assert lw.experts.quant_method.method_name in FLASHINFER_SM90_FP4_MOE_METHODS

        weights = {}
        for eid in range(2):
            for proj, (m, k) in (("w1", (128, 256)), ("w3", (128, 256)), ("w2", (256, 128))):
                w_fp8, s_u8 = _make_fp8_b128_matrix(m=m, k=k, seed=eid * 31 + ord(proj[1]), device=torch.device("cpu"))
                weights[f"mtp.0.ffn.experts.{eid}.{proj}.weight"] = w_fp8
                weights[f"mtp.0.ffn.experts.{eid}.{proj}.scale"] = s_u8

        lw.load_hf_weights(weights)
        assert len(lw._pending_fp4_experts) == 0
        for wp in lw.experts.w1_list + lw.experts.w3_list + lw.experts.w2_list:
            assert all(wp.load_ok)
        if mode == "nvfp4":
            assert lw.experts.w13.global_scale_loaded == [True, True]
            assert lw.experts.w2.global_scale_loaded == [True, True]
    finally:
        envs_utils.enable_env_vars.cache_clear()


@pytest.mark.parametrize("mode", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("model_kind", ["v4_vision", "v41_vision"])
def test_v4_and_v41_vision_layer_weight_load_fp8_to_fp4_p0(
    monkeypatch: pytest.MonkeyPatch, mode: str, model_kind: str
) -> None:
    """P0 regression: multimodal V4/V4.1 vision weight classes must convert FP8-B128 experts to FP4 on load."""
    from lightllm.models.deepseek_v4.layer_weights.vision_transformer_layer_weight import (
        DeepseekV4VisionTransformerLayerWeight,
    )
    from lightllm.models.deepseek_v41.layer_weights.vision_transformer_layer_weight import (
        DeepseekV41VisionTransformerLayerWeight,
    )
    from lightllm.utils import envs_utils

    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_GLOBAL_RANK", "0")
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", "0")
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN", "1")
    monkeypatch.setenv("LIGHTLLM_FLASHINFER_GIN_FP4", mode)
    envs_utils.enable_env_vars.cache_clear()

    import lightllm.common.quantization as quant_mod
    import lightllm.models.deepseek_v4.layer_weights.vision_transformer_layer_weight as v4_vis_mod
    import lightllm.models.deepseek_v41.layer_weights.vision_transformer_layer_weight as v41_vis_mod

    fake_args = SimpleNamespace(
        enable_ep_moe=True,
        enable_fused_shared_experts=False,
        ep_redundancy_expert_config_path=None,
    )
    monkeypatch.setattr(quant_mod, "is_sm90_gpu", lambda: True)
    monkeypatch.setattr(quant_mod, "get_env_start_args", lambda: fake_args)
    monkeypatch.setattr(v4_vis_mod, "get_env_start_args", lambda: fake_args)
    monkeypatch.setattr(v41_vis_mod, "get_env_start_args", lambda: fake_args)

    cfg = {
        "model_type": "deepseek_v4" if model_kind == "v4_vision" else "deepseek_v41",
        "n_layer": 2,
        "hidden_size": 256,
        "num_attention_heads": 4,
        "head_dim": 128,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 128,
        "o_lora_rank": 128,
        "o_groups": 2,
        "index_n_heads": 4,
        "index_head_dim": 64,
        "n_routed_experts": 2,
        "moe_intermediate_size": 128,
        "num_experts_per_tok": 2,
        "num_hash_layers": 0,
        "vocab_size": 1024,
        "hc_mult": 2,
        "compress_ratios": [0, 0],
        "kv_source_layer_ids": [],
        "index_source_layer_ids": [],
        "engram_layer_ids": [],
        "vision_n_layers": 1,
        "expert_dtype": "fp8",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    try:
        qcfg = Quantcfg(cfg)
        if model_kind == "v4_vision":
            lw = DeepseekV4VisionTransformerLayerWeight(
                layer_num=0, data_type=torch.bfloat16, network_config=cfg, quant_cfg=qcfg
            )
        else:
            lw = DeepseekV41VisionTransformerLayerWeight(
                layer_num=0, data_type=torch.bfloat16, network_config=cfg, quant_cfg=qcfg
            )
        assert lw.experts.quant_method.method_name in FLASHINFER_SM90_FP4_MOE_METHODS

        weights = {}
        for eid in range(2):
            for proj, (m, k) in (("w1", (128, 256)), ("w3", (128, 256)), ("w2", (256, 128))):
                w_fp8, s_u8 = _make_fp8_b128_matrix(m=m, k=k, seed=eid * 37 + ord(proj[1]), device=torch.device("cpu"))
                weights[f"layers.0.ffn.experts.{eid}.{proj}.weight"] = w_fp8
                weights[f"layers.0.ffn.experts.{eid}.{proj}.scale"] = s_u8

        lw.load_hf_weights(weights)
        assert len(lw._pending_fp4_experts) == 0
        for wp in lw.experts.w1_list + lw.experts.w3_list + lw.experts.w2_list:
            assert all(wp.load_ok)
        if mode == "nvfp4":
            assert lw.experts.w13.global_scale_loaded == [True, True]
            assert lw.experts.w2.global_scale_loaded == [True, True]
    finally:
        envs_utils.enable_env_vars.cache_clear()


def test_flashinfer_gin_prefill_cluster_scale_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils.envs_utils import get_flashinfer_gin_prefill_cluster_scale

    monkeypatch.delenv("LIGHTLLM_FI_GIN_PREFILL_CLUSTER_SCALE", raising=False)
    assert get_flashinfer_gin_prefill_cluster_scale() == 0.95

    monkeypatch.setenv("LIGHTLLM_FI_GIN_PREFILL_CLUSTER_SCALE", "0.85")
    assert get_flashinfer_gin_prefill_cluster_scale() == 0.85

    for bad in ("0", "-0.1", "1.5", "nan", "inf", "abc"):
        monkeypatch.setenv("LIGHTLLM_FI_GIN_PREFILL_CLUSTER_SCALE", bad)
        with pytest.raises(ValueError, match="LIGHTLLM_FI_GIN_PREFILL_CLUSTER_SCALE"):
            get_flashinfer_gin_prefill_cluster_scale()
