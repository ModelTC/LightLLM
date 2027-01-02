from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightllm.common.basemodel.layer_weights.meta_weights.mm_weight.mm_weight import BMMWeightTpl
from lightllm.models.deepseek_v4.layer_infer import transformer_layer_infer


@pytest.mark.parametrize("rows", [1, 128])
@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.float32),
        pytest.param(
            "cuda",
            torch.bfloat16,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_grouped_output_projection_writes_directly_to_token_major_buffer(monkeypatch, rows, device, dtype):
    groups, width, rank = 4, 32, 16
    attention_output = torch.randn(rows, groups, width, device=device, dtype=dtype)
    projection = BMMWeightTpl.__new__(BMMWeightTpl)
    projection.weight = torch.randn(groups, width, rank, device=device, dtype=dtype)
    expected = torch.bmm(attention_output.transpose(0, 1), projection.weight).transpose(0, 1).reshape(rows, -1)

    output_buffer = torch.empty(rows, groups, rank, device=device, dtype=dtype)
    layer = transformer_layer_infer.DeepseekV4TransformerLayerInfer.__new__(
        transformer_layer_infer.DeepseekV4TransformerLayerInfer
    )
    layer.tp_groups = groups
    layer.qk_rope_head_dim = 4
    layer.rope = Mock()
    layer._tpsp_reduce = lambda input, infer_state: input
    layer.alloc_tensor = Mock(return_value=output_buffer)
    monkeypatch.setattr(transformer_layer_infer, "inverse_rotary_emb", Mock())
    weights = SimpleNamespace(
        o_proj_use_mm=False, wo_a_is_fp8_grouped=False, wo_a_=projection, wo_b_=SimpleNamespace(mm=lambda value: value)
    )

    state = SimpleNamespace(position_ids=torch.arange(rows, device=device))
    actual = layer._get_o(attention_output, state, weights)

    assert actual.is_contiguous()
    assert actual.data_ptr() == output_buffer.data_ptr()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _quantize_b128(weight_bf16: torch.Tensor, use_ue8m0: bool):
    from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_quant_kernel import weight_quant

    return weight_quant(x=weight_bf16, block_size=128, use_ue8m0_scales=use_ue8m0)


def _dequantize_b128(weight_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_dim, in_dim = weight_fp8.shape
    w = weight_fp8.float().view(out_dim // 128, 128, in_dim // 128, 128)
    s = scale.float().view(out_dim // 128, 1, in_dim // 128, 1)
    return (w * s).reshape(out_dim, in_dim)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens", [0, 1, 7, 64, 160, 257])
@pytest.mark.parametrize("num_groups", [4, 8])
@pytest.mark.parametrize("use_ue8m0", [False, True])
def test_fp8_b128_grouped_wo_a_wo_b_matches_reference(tokens, num_groups, use_ue8m0):
    from lightllm.common.quantization.deepgemm import (
        HAS_DEEPGEMM,
        apply_fp8_b128_wo_a_wo_b,
        build_wo_a_m_indices_cache,
    )
    from lightllm.common.quantization.quantize_method import WeightPack
    from lightllm.utils.device_utils import is_hopper

    if not HAS_DEEPGEMM or not is_hopper():
        pytest.skip("Requires Hopper GPU with DeepGEMM")

    torch.manual_seed(42)
    per_group_in, o_lora, out_dim = 256, 128, 256
    device = torch.device("cuda")
    o = torch.randn((tokens, num_groups, per_group_in), device=device, dtype=torch.bfloat16) * 0.25
    wa_bf16 = torch.randn((num_groups * o_lora, per_group_in), device=device, dtype=torch.bfloat16) * 0.1
    wb_bf16 = torch.randn((out_dim, num_groups * o_lora), device=device, dtype=torch.bfloat16) * 0.1

    wa_q, wa_s = _quantize_b128(wa_bf16, use_ue8m0=use_ue8m0)
    wb_q, wb_s = _quantize_b128(wb_bf16, use_ue8m0=use_ue8m0)
    qm = SimpleNamespace(use_ue8m0_scales=use_ue8m0)
    wo_a = SimpleNamespace(mm_param=WeightPack(weight=wa_q, weight_scale=wa_s), quant_method=qm)
    wo_b = SimpleNamespace(mm_param=WeightPack(weight=wb_q, weight_scale=wb_s), quant_method=qm)
    cache = build_wo_a_m_indices_cache(device=device, num_groups=num_groups, max_decode_tokens=384)

    alloc = lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device)
    actual = apply_fp8_b128_wo_a_wo_b(
        o=o,
        wo_a=wo_a,
        wo_b=wo_b,
        num_groups=num_groups,
        alloc_func=alloc,
        m_indices_cache=cache,
    )
    assert actual.shape == (tokens, out_dim)
    assert actual.dtype == torch.bfloat16
    if tokens == 0:
        return

    wa_ref = _dequantize_b128(wa_q, wa_s).view(num_groups, o_lora, per_group_in)
    wb_ref = _dequantize_b128(wb_q, wb_s)
    mid_ref = torch.bmm(o.float().transpose(0, 1), wa_ref.transpose(1, 2)).transpose(0, 1).reshape(tokens, -1)
    expected = (mid_ref @ wb_ref.t()).to(torch.bfloat16)

    cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
    assert cos.item() > 0.998, f"cosine similarity too low: {cos.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_b128_grouped_wo_a_wo_b_cuda_graph_capture_and_dispatch(monkeypatch):
    from lightllm.common.quantization.deepgemm import (
        HAS_DEEPGEMM,
        apply_fp8_b128_wo_a_wo_b,
        build_wo_a_m_indices_cache,
    )
    from lightllm.common.quantization.quantize_method import WeightPack
    from lightllm.utils.device_utils import is_hopper

    if not HAS_DEEPGEMM or not is_hopper():
        pytest.skip("Requires Hopper GPU with DeepGEMM")

    torch.manual_seed(7)
    tokens, num_groups, per_group_in, o_lora, out_dim = 64, 4, 256, 128, 256
    device = torch.device("cuda")
    o_static = torch.randn((tokens, num_groups, per_group_in), device=device, dtype=torch.bfloat16) * 0.2
    wa_q, wa_s = _quantize_b128(
        torch.randn((num_groups * o_lora, per_group_in), device=device, dtype=torch.bfloat16) * 0.1,
        use_ue8m0=True,
    )
    wb_q, wb_s = _quantize_b128(
        torch.randn((out_dim, num_groups * o_lora), device=device, dtype=torch.bfloat16) * 0.1,
        use_ue8m0=True,
    )
    qm = SimpleNamespace(use_ue8m0_scales=True)
    wo_a = SimpleNamespace(mm_param=WeightPack(weight=wa_q, weight_scale=wa_s), quant_method=qm)
    wo_b = SimpleNamespace(mm_param=WeightPack(weight=wb_q, weight_scale=wb_s), quant_method=qm)
    cache = build_wo_a_m_indices_cache(device=device, num_groups=num_groups, max_decode_tokens=256)
    alloc = lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device)

    # Warmup kernels before capture.
    eager_ref = apply_fp8_b128_wo_a_wo_b(
        o=o_static, wo_a=wo_a, wo_b=wo_b, num_groups=num_groups, alloc_func=alloc, m_indices_cache=cache
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = apply_fp8_b128_wo_a_wo_b(
            o=o_static, wo_a=wo_a, wo_b=wo_b, num_groups=num_groups, alloc_func=alloc, m_indices_cache=cache
        )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graph_out, eager_ref, rtol=0, atol=0)

    # Verify _get_o routes through the FP8-grouped path when wo_a_is_fp8_grouped=True.
    layer = transformer_layer_infer.DeepseekV4TransformerLayerInfer.__new__(
        transformer_layer_infer.DeepseekV4TransformerLayerInfer
    )
    layer.tp_groups = num_groups
    layer.qk_rope_head_dim = 4
    layer.rope = Mock()
    layer._tpsp_reduce = lambda input, infer_state: input
    layer.alloc_tensor = alloc
    monkeypatch.setattr(transformer_layer_infer, "inverse_rotary_emb", Mock())
    weights = SimpleNamespace(
        o_proj_use_mm=False,
        wo_a_is_fp8_grouped=True,
        wo_a_m_indices_cache=cache,
        wo_a_=wo_a,
        wo_b_=wo_b,
    )
    state = SimpleNamespace(position_ids=torch.arange(tokens, device=device))
    dispatched = layer._get_o(o=o_static.clone(), infer_state=state, layer_weight=weights)
    torch.testing.assert_close(dispatched, eager_ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "weight_cls_path",
    [
        "lightllm.models.deepseek_v4.layer_weights.transformer_layer_weight:DeepseekV4TransformerLayerWeight",
        "lightllm.models.deepseek_v4.layer_weights.vision_transformer_layer_weight:"
        "DeepseekV4VisionTransformerLayerWeight",
        "lightllm.models.deepseek_v41.layer_weights.transformer_layer_weight:DeepseekV41TransformerLayerWeight",
        "lightllm.models.deepseek_v41.layer_weights.vision_transformer_layer_weight:"
        "DeepseekV41VisionTransformerLayerWeight",
        "lightllm.models.deepseek_v4_dspark.layer_weights.transformer_layer_weight:"
        "DeepseekV4DSparkTransformerLayerWeight",
        "lightllm.models.deepseek_v41_dspark.layer_weights.transformer_layer_weight:"
        "DeepseekV41DSparkTransformerLayerWeight",
        "lightllm.models.deepseek_v4_mtp.layer_weights.transformer_layer_weight:DeepseekV4MTPTransformerLayerWeight",
    ],
)
def test_all_deepseek_v4_family_layer_weights_define_wo_a_fp8_flag(weight_cls_path, monkeypatch, runtime_start_args):
    """Every v4* layer weight sharing DeepseekV4TransformerLayerInfer._get_o must expose wo_a_is_fp8_grouped."""
    import importlib
    from lightllm.common.quantization.deepgemm import HAS_DEEPGEMM
    from lightllm.utils import envs_utils
    from lightllm.utils.device_utils import is_hopper

    mod_name, cls_name = weight_cls_path.split(":")
    cls = getattr(importlib.import_module(mod_name), cls_name)

    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_GLOBAL_RANK", "0")
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", "0")
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    monkeypatch.delenv("LIGHTLLM_DSV4_FP8_WO_A", raising=False)
    envs_utils.enable_env_vars.cache_clear()
    try:
        cfg = {
            "hidden_size": 256,
            "num_attention_heads": 4,
            "head_dim": 128,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 128,
            "o_lora_rank": 128,
            "o_groups": 2,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "n_routed_experts": 4,
            "moe_intermediate_size": 128,
            "num_experts_per_tok": 2,
            "num_hash_layers": 0,
            "vocab_size": 256,
            "hc_mult": 4,
            "compress_ratios": [0, 0, 0, 0],
            "draft_layer_start_id": 1,
            "engram_layer_ids": [],
            "n_layer": 2,
            "kv_source_layer_ids": [],
            "index_source_layer_ids": [],
            "k_index_norm_eps": 1e-6,
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        }
        from lightllm.common.quantization import Quantcfg

        qcfg = Quantcfg(cfg)
        layer_num = 1 if "dspark" in mod_name else 0
        lw = cls(layer_num=layer_num, data_type=torch.bfloat16, network_config=cfg, quant_cfg=qcfg)
        assert lw.wo_a_is_fp8_grouped is False
        assert isinstance(lw.wo_a_m_indices_cache, dict)

        monkeypatch.setenv("LIGHTLLM_DSV4_FP8_WO_A", "1")
        envs_utils.enable_env_vars.cache_clear()
        lw_on = cls(layer_num=layer_num, data_type=torch.bfloat16, network_config=cfg, quant_cfg=qcfg)
        if HAS_DEEPGEMM and is_hopper():
            assert lw_on.wo_a_is_fp8_grouped is True
            assert len(lw_on.wo_a_m_indices_cache) > 0
        else:
            assert lw_on.wo_a_is_fp8_grouped is False
    finally:
        envs_utils.enable_env_vars.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_wo_a_tp_weight_loading_and_numerical_parity(monkeypatch, runtime_start_args):
    """Verify TP=2 checkpoint .scale loading into ROWMMWeight wo_a matches dequantized BF16 reference."""
    from lightllm.common.quantization import Quantcfg
    from lightllm.common.quantization.deepgemm import HAS_DEEPGEMM, apply_fp8_b128_wo_a_wo_b
    from lightllm.models.deepseek_v4.layer_weights.transformer_layer_weight import DeepseekV4TransformerLayerWeight
    from lightllm.utils import envs_utils
    from lightllm.utils.device_utils import is_hopper

    if not HAS_DEEPGEMM or not is_hopper():
        pytest.skip("Requires Hopper GPU with DeepGEMM")

    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "2")
    monkeypatch.setenv("LIGHTLLM_GLOBAL_RANK", "0")
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "2")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", "0")
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    monkeypatch.setenv("LIGHTLLM_DSV4_FP8_WO_A", "1")
    envs_utils.enable_env_vars.cache_clear()
    try:
        cfg = {
            "hidden_size": 256,
            "num_attention_heads": 8,
            "head_dim": 128,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 128,
            "o_lora_rank": 128,
            "o_groups": 4,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "n_routed_experts": 4,
            "moe_intermediate_size": 256,
            "num_experts_per_tok": 2,
            "num_hash_layers": 0,
            "vocab_size": 256,
            "hc_mult": 4,
            "compress_ratios": [0, 0],
            "n_layer": 2,
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        }
        qcfg = Quantcfg(cfg)
        lw = DeepseekV4TransformerLayerWeight(layer_num=0, data_type=torch.bfloat16, network_config=cfg, quant_cfg=qcfg)
        assert lw.wo_a_is_fp8_grouped is True

        torch.manual_seed(11)
        device = torch.device("cuda")
        per_group_in = 8 * 128 // 4
        wa_q, wa_s = _quantize_b128(
            torch.randn((4 * 128, per_group_in), device=device, dtype=torch.bfloat16) * 0.1,
            use_ue8m0=True,
        )
        wb_q, wb_s = _quantize_b128(
            torch.randn((256, 4 * 128), device=device, dtype=torch.bfloat16) * 0.1,
            use_ue8m0=True,
        )
        lw.load_hf_weights(
            {
                "layers.0.attn.wo_a.weight": wa_q.cpu(),
                "layers.0.attn.wo_a.scale": wa_s.cpu(),
                "layers.0.attn.wo_b.weight": wb_q.cpu(),
                "layers.0.attn.wo_b.scale": wb_s.cpu(),
            }
        )
        assert lw.wo_a_.verify_load()
        assert lw.wo_b_.verify_load()

        o_local = torch.randn((17, 2, per_group_in), device=device, dtype=torch.bfloat16) * 0.2
        alloc = lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device)
        actual = apply_fp8_b128_wo_a_wo_b(
            o=o_local,
            wo_a=lw.wo_a_,
            wo_b=lw.wo_b_,
            num_groups=2,
            alloc_func=alloc,
            m_indices_cache=lw.wo_a_m_indices_cache,
        )
        wa_ref = _dequantize_b128(wa_q[:256], wa_s[:2]).view(2, 128, per_group_in)
        wb_ref = _dequantize_b128(wb_q[:, :256], wb_s[:, :2])
        mid_ref = torch.bmm(o_local.float().transpose(0, 1), wa_ref.transpose(1, 2)).transpose(0, 1).reshape(17, -1)
        expected = (mid_ref @ wb_ref.t()).to(torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
        assert cos.item() > 0.998, f"TP=2 cosine similarity too low: {cos.item()}"
    finally:
        envs_utils.enable_env_vars.cache_clear()
