from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel import TpPartBaseModel
from lightllm.common.basemodel.layer_weights.meta_weights import ROWMMWeight
from lightllm.common.quantization import deepgemm
from lightllm.common.quantization.quantize_method import WeightPack
from lightllm.utils import device_utils


@pytest.mark.parametrize("max_m", [1, 4, 17, 33, 65, 513, 8192])
def test_dense_warmup_covers_partial_tiles_without_changing_weights(monkeypatch, max_m):
    for name in ("zeros", "ones", "empty"):
        original = getattr(torch, name)

        def cpu_tensor(*args, _original=original, **kwargs):
            kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_tensor)
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    weight = WeightPack(torch.ones((128, 256), dtype=torch.float8_e4m3fn), torch.ones((1, 2)))
    before = weight.weight.float().clone()

    def gemm(lhs, rhs, output):
        quant, scale = lhs
        m = quant.shape[0]
        assert quant.shape == (m, 256) and output.shape == (m, 128)
        assert output.dtype == torch.bfloat16
        assert scale.shape == (m, 2) and scale.stride() == (1, (m + 3) // 4 * 4)
        assert torch.all(quant.float() == 0) and torch.all(scale == 1)
        assert rhs[0] is weight.weight and rhs[1] is weight.weight_scale
        events.append(m)

    monkeypatch.setattr(deepgemm, "_deepgemm_fp8_nt", gemm)
    method = deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod.__new__(deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod)
    method.block_size = 128
    method.warmup(weight, max_m, torch.bfloat16)
    covered = set(events[:-1])
    assert events[-1] == "sync" and min(covered) >= 1 and max(covered) == max_m
    for m in range(1, max_m + 1):
        representative = 16 if m <= 16 else 32 if m <= 32 else (m + 63) // 64 * 64
        assert min(representative, max_m) in covered
    assert torch.equal(weight.weight.float(), before)


@pytest.mark.parametrize("mode,sm90", [("prefill", True), ("decode", True), ("prefill", False)])
def test_model_warms_selected_dense_shapes_once_and_propagates_failures(monkeypatch, mode, sm90):
    monkeypatch.setattr(device_utils, "is_sm90_gpu", lambda: sm90)
    calls = []
    method = deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod.__new__(deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod)

    def dense(n, k):
        weight = ROWMMWeight.__new__(ROWMMWeight)
        weight.quant_method = method
        weight.mm_param = WeightPack(torch.empty((n, k)))
        weight.data_type_ = torch.bfloat16
        return weight

    first, duplicate, other = dense(128, 256), dense(128, 256), dense(256, 128)
    unquantized = dense(64, 128)
    unquantized.quant_method = object()
    model = TpPartBaseModel.__new__(TpPartBaseModel)
    model.args = SimpleNamespace(run_mode=mode)
    model.batch_max_tokens = 513
    model.pre_post_weight = SimpleNamespace(named_weights=lambda: {"proj": first})
    model.trans_layers_weight = [
        SimpleNamespace(
            named_weights=lambda: {"duplicate": duplicate, "other": other, "bf16": unquantized, "experts": object()}
        )
    ]
    monkeypatch.setattr(method, "warmup", lambda pack, rows, dtype: calls.append((pack, rows, dtype)))
    model._kernel_warmup()
    if mode != "prefill" or not sm90:
        assert calls == []
        return
    assert [pack for pack, _, _ in calls] == [first.mm_param, other.mm_param]
    assert all(rows == 513 and dtype == torch.bfloat16 for _, rows, dtype in calls)

    def fail(*args):
        raise RuntimeError("native compilation failed")

    monkeypatch.setattr(method, "warmup", fail)
    with pytest.raises(RuntimeError, match="native compilation failed"):
        model._kernel_warmup()


def test_dspark_model_owned_projection_is_warmed_and_keeps_resident_filter(monkeypatch):
    from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel

    monkeypatch.setattr(device_utils, "is_sm90_gpu", lambda: True)
    method = deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod.__new__(deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod)
    projection = ROWMMWeight.__new__(ROWMMWeight)
    projection.quant_method = method
    projection.mm_param = WeightPack(torch.empty((1536, 5120)))
    projection.data_type_ = torch.bfloat16
    host = SimpleNamespace(supports_resident_cache=False)
    model = DeepseekV4DSparkModel.__new__(DeepseekV4DSparkModel)
    model.args = SimpleNamespace(run_mode="prefill")
    model.batch_max_tokens = 8192
    model.pre_post_weight = SimpleNamespace(named_weights=lambda: {"host": host})
    model.trans_layers_weight = []
    model.context_wkv_weight = projection
    calls = []
    monkeypatch.setattr(method, "warmup", lambda pack, rows, dtype: calls.append((pack, rows, dtype)))

    TpPartBaseModel._kernel_warmup(model)

    assert calls == [(projection.mm_param, 8192, torch.bfloat16)]
    assert model.named_weights() == {"pre_post.host": host, "context_wkv": projection}
    assert model.named_resident_weights() == {"context_wkv": projection}


def test_dense_warmup_includes_48_and_96_subtile_boundaries():
    lengths = deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod.warmup_lengths(512)
    for expected in (1, 16, 32, 48, 64, 96, 128, 256, 384, 448, 512):
        assert expected in lengths
    assert deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod.warmup_lengths(40) == [1, 16, 32, 40]


def test_moe_grouped_warmup_covers_128_row_steps(monkeypatch):
    for name in ("zeros", "ones", "empty"):
        original = getattr(torch, name)

        def cpu_tensor(*args, _original=original, **kwargs):
            kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_tensor)

    import lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep as grouped_moe

    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(deepgemm, "HAS_DEEPGEMM", False)
    weight = WeightPack(torch.ones((16, 256, 512), dtype=torch.float8_e4m3fn), torch.ones((16, 2, 4)))

    def fake_grouped(lhs, rhs, out, m_indices):
        quant, scale = lhs
        m = quant.shape[0]
        assert quant.shape == (m, 512) and out.shape == (m, 256)
        assert m_indices.shape == (m,) and m_indices.dtype == torch.int32
        assert scale.shape == (m, 4) and scale.stride() == (1, (m + 3) // 4 * 4)
        assert rhs[0] is weight.weight and rhs[1] is weight.weight_scale
        events.append(m)

    monkeypatch.setattr(grouped_moe, "deepgemm_grouped_fp8_nt_contiguous", fake_grouped)
    method = deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod.__new__(deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod)
    method.block_size = 128
    method.warmup_moe_grouped(weight, 512, torch.bfloat16)
    assert events == [128, 256, 384, 512, "sync"]


def test_model_kernel_warmup_includes_moe_grouped_and_shards_across_node_ranks(monkeypatch):
    from lightllm.common.basemodel.layer_weights.meta_weights import FusedMoeWeight
    from lightllm.utils import dist_utils

    monkeypatch.setattr(device_utils, "is_sm90_gpu", lambda: True)
    method = deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod.__new__(deepgemm.DeepGEMMFP8w8a8B128QuantizationMethod)

    dense = ROWMMWeight.__new__(ROWMMWeight)
    dense.quant_method = method
    dense.mm_param = WeightPack(torch.empty((128, 256)))
    dense.data_type_ = torch.bfloat16

    moe = FusedMoeWeight.__new__(FusedMoeWeight)
    moe.quant_method = method
    moe.data_type_ = torch.bfloat16
    moe.w13 = WeightPack(torch.empty((16, 512, 256)))
    moe.w2 = WeightPack(torch.empty((16, 256, 256)))

    model = TpPartBaseModel.__new__(TpPartBaseModel)
    model.args = SimpleNamespace(run_mode="prefill")
    model.batch_max_tokens = 256
    model.pre_post_weight = SimpleNamespace(named_weights=lambda: {"proj": dense})
    model.trans_layers_weight = [SimpleNamespace(named_weights=lambda: {"experts": moe})]

    # Single-rank path warms dense + both MoE packs
    calls = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(method, "warmup", lambda pack, rows, dtype: calls.append(("dense", pack.weight.shape, rows)))
    monkeypatch.setattr(
        method,
        "warmup_moe_grouped",
        lambda pack, rows, dtype, lengths=None: calls.append(("moe", pack.weight.shape, rows, lengths)),
    )
    model._kernel_warmup()
    assert calls == [
        ("dense", (128, 256), 256),
        ("moe", (16, 512, 256), 4096, None),
        ("moe", (16, 256, 256), 4096, None),
    ]

    # Multi-rank node-local sharding runs mine -> barrier -> rest
    events = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(dist_utils, "get_node_world_size", lambda: 2)
    monkeypatch.setattr(dist_utils, "get_current_rank_in_node", lambda: 1)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(
        method,
        "_warmup_dense_lengths",
        lambda pack, rows, dtype, lengths: events.append(("dense", list(lengths))),
    )
    monkeypatch.setattr(
        method,
        "warmup_moe_grouped",
        lambda pack, rows, dtype, lengths=None: events.append(("moe", pack.weight.shape[1], list(lengths))),
    )
    model._kernel_warmup()
    b_idx = events.index("barrier")
    before_dense = [x[1] for x in events[:b_idx] if x[0] == "dense"][0]
    after_dense = [x[1] for x in events[b_idx + 1 :] if x[0] == "dense"][0]
    all_dense = method.warmup_lengths(256)
    assert before_dense == all_dense[1::2]
    assert after_dense == all_dense[0::2]
    assert sorted(before_dense + after_dense) == all_dense


def test_dsv4_and_v41_kernel_warmup_warms_mhc_pre_norm_and_dspark_gin_kv_commit(monkeypatch):
    from lightllm.common.basemodel.triton_kernel.mhc import pre_norm
    from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
    from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel
    from lightllm.models.deepseek_v4_dspark import model as dspark_mod

    assert 512 in TpPartBaseModel.autotune_lengths(SimpleNamespace(batch_max_tokens=4096))
    mhc_lengths = pre_norm.mhc_pre_norm_warmup_lengths(4096)
    for expected in (1, 32, 64, 128, 385, 512, 576, 640, 704, 768, 4096):
        assert expected in mhc_lengths

    seen = []
    monkeypatch.setattr(TpPartBaseModel, "_kernel_warmup", lambda self: seen.append(("base", type(self).__name__)))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(
        pre_norm,
        "warmup_mhc_pre_norm",
        lambda **kw: seen.append(("mhc", kw["shifted"], kw["max_tokens"], len(kw["lengths"]))),
    )

    for cls, expected_shifted in ((DeepseekV4TpPartModel, False), (DeepseekV41TpPartModel, True)):
        m = cls.__new__(cls)
        m.args = SimpleNamespace(run_mode="prefill")
        m.batch_max_tokens = 4096
        m.config = {"hc_mult": 4, "rms_norm_eps": 1e-6, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20}
        layer0 = SimpleNamespace(
            hc_attn_fn_=SimpleNamespace(weight=torch.empty((24, 20480))),
            hc_attn_scale_=SimpleNamespace(weight=torch.empty((3,))),
            hc_attn_base_=SimpleNamespace(weight=torch.empty((24,))),
            attn_norm_=SimpleNamespace(weight=torch.empty((5120,))),
        )
        m.trans_layers_weight = [layer0]
        m._kernel_warmup()
        assert ("mhc", expected_shifted, 4096, len(mhc_lengths)) in seen

    # Verify GIN-only P node DSpark still warms main_proj_weight_ and context_wkv_weight
    warmed_dspark = []
    dspark = dspark_mod.DeepseekV4DSparkModel.__new__(dspark_mod.DeepseekV4DSparkModel)
    dspark.args = SimpleNamespace(run_mode="prefill")
    dspark.main_model = SimpleNamespace(batch_max_tokens=4096, autotune_lengths=lambda: [])
    dspark.pre_post_weight = SimpleNamespace(main_proj_weight_="MAIN_PROJ")
    dspark.context_wkv_weight = "CONTEXT_WKV"
    monkeypatch.setattr(dspark_mod, "dist_group_manager", SimpleNamespace(fi_gin=object()))
    monkeypatch.setattr(
        dspark,
        "_warm_sm90_fp8_weights",
        lambda weights, max_m, **kw: warmed_dspark.append((list(weights), max_m)),
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    dspark._kernel_warmup()
    assert warmed_dspark == [(["MAIN_PROJ", "CONTEXT_WKV"], 4096)]
