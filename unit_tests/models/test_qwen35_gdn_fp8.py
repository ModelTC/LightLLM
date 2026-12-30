import pytest
import torch

from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_quant_kernel import weight_quant
from lightllm.common.quantization import Quantcfg
from lightllm.common.quantization.deepgemm import HAS_DEEPGEMM
from lightllm.models.qwen3_5.layer_weights.transformer_layer_weight import Qwen35TransformerLayerWeight


@pytest.mark.skipif(not torch.cuda.is_available() or not HAS_DEEPGEMM, reason="requires CUDA and DeepGEMM")
@pytest.mark.parametrize("tp,rank", [(1, 0), (2, 0), (2, 1), (4, 3), (8, 0), (8, 7)])
def test_gdn_block_fp8_packs_ba_after_tp_split(monkeypatch, tp, rank):
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", str(tp))
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", str(rank))
    monkeypatch.delenv("LIGHTLLM_USE_UE8M0_SCALES", raising=False)
    layer = Qwen35TransformerLayerWeight.__new__(Qwen35TransformerLayerWeight)
    layer.tp_world_size_ = tp
    layer.data_type_ = torch.bfloat16
    layer.network_config_ = {"n_layer": 1, "hidden_size": 256}
    layer.quant_cfg = Quantcfg(layer.network_config_, quant_type="fp8w8a8-b128-deepgemm")
    dims = [2048, 2048, 6144, 6144, 48, 48]
    names = [f"linear_attn.in_proj_{part}.weight" for part in "qkvzba"]
    layer._init_gdn_in_proj(dims, names, layer.quant_cfg.get_quant_method(0, "in_proj_weight"))
    projection = layer.linear_in_proj

    parts = [torch.randn(d, 256, dtype=torch.bfloat16) for d in dims]
    # A is in an earlier file, and the rank-local output still needs B before A.
    projection.load_hf_weights({names[-1]: parts[-1]})
    assert not projection.verify_load()
    projection.load_hf_weights(dict(zip(names[:-1], parts[:-1])))
    assert projection.verify_load()
    merged = torch.cat([part.chunk(tp)[rank] for part in parts], dim=0).cuda()
    expected, scales = weight_quant(merged)
    width = merged.shape[0]
    weight = projection.mm_param.weight.view(torch.uint8)
    assert weight.shape[0] == (2064 if tp == 8 else width)
    assert torch.equal(weight[:width], expected.view(torch.uint8))
    assert not weight[width:].any()
    torch.testing.assert_close(projection.mm_param.weight_scale, scales, rtol=0, atol=0)

    # TP8 下未补齐的 2060 列能通过权重检查，但会在实际执行 DeepGEMM 时失败。
    x = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
    result = projection.mm(x)
    assert result.shape == (32, width)
    reference = x @ merged.T
    assert torch.nn.functional.cosine_similarity(result.float(), reference.float(), dim=1).min() > 0.99
    out = torch.empty_like(reference)
    assert projection.mm(x, out=out) is out
    torch.testing.assert_close(out, result, rtol=0, atol=0)
