import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton

from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.common.basemodel.triton_kernel.mhc import (
    hc_head,
    hc_post,
    hc_post_pre_norm,
    shifted_hc_pre_norm,
)
from lightllm.common.basemodel.triton_kernel.mhc import pre_norm as mhc_pre_norm_mod
from lightllm.common.triton_utils.autotuner import AutotuneKernelType, Autotuner
from lightllm.models.deepseek_v41.infer_struct import (
    DeepseekV41InferStateInfo,
    INDEXER_PREFILL_LOGITS_BUDGET_BYTES,
    INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES,
    _resolve_prefill_indexer_rows_per_chunk,
)
from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import (
    DeepseekV41TransformerLayerInfer,
)
from lightllm.models.deepseek_v41.model import DeepseekV41LayerHiddenCollector
from lightllm.models.deepseek_v41.triton_kernel.attention import (
    compress_and_normalize_kv_pairs,
)
from lightllm.models.deepseek_v41_dspark.layer_infer.post_layer_infer import (
    DeepseekV41DSparkPostLayerInfer,
)
from lightllm.models.deepseek_v41_dspark.layer_infer.transformer_layer_infer import (
    DeepseekV41DSparkTransformerLayerInfer,
)
from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel


def _total_waves(num_rows: int, rpc: int, num_sms: int, block_q: int = 4) -> int:
    n_full, rem = divmod(num_rows, rpc)
    waves = n_full * (((rpc + block_q - 1) // block_q + num_sms - 1) // num_sms)
    if rem:
        waves += ((rem + block_q - 1) // block_q + num_sms - 1) // num_sms
    return waves


@pytest.mark.parametrize(
    "ctx_k",
    [64, 96, 124, 160, 192, 256, 320, 384, 448, 512, 768, 1024],
)
def test_prefill_indexer_wave_align_minimizes_sm_waves(ctx_k, monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PREFILL_INDEXER_WAVE_ALIGN", raising=False)
    num_rows = 8192
    num_sms = 132
    cap = ((ctx_k * 1024 // 2 + 63) // 64) * 64
    aligned_cap = ((cap + 255) // 256) * 256

    opt_rpc = _resolve_prefill_indexer_rows_per_chunk(num_rows, cap, num_sms, wave_align=True)
    raw_rpc = _resolve_prefill_indexer_rows_per_chunk(num_rows, cap, num_sms, wave_align=False)

    assert 1 <= opt_rpc <= num_rows
    # Optimal chunking achieves the theoretical minimum 16 SM waves for T=8192 on 132 SMs across 64K..1024K.
    assert _total_waves(num_rows, opt_rpc, num_sms) == 16
    assert _total_waves(num_rows, opt_rpc, num_sms) <= _total_waves(num_rows, raw_rpc, num_sms)
    # Peak logits memory stays within the 2 GiB safety ceiling even at 1M context.
    assert opt_rpc * aligned_cap * 4 <= INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES
    if cap <= 256 * 1024:
        assert opt_rpc * aligned_cap * 4 <= INDEXER_PREFILL_LOGITS_BUDGET_BYTES + 256 * 1024 * 4


def test_prefill_indexer_wave_align_env_and_edge_cases(monkeypatch):
    # Env=0 reverts to raw budget division.
    monkeypatch.setenv("LIGHTLLM_PREFILL_INDEXER_WAVE_ALIGN", "0")
    cap_124k = 63488
    aligned = ((cap_124k + 255) // 256) * 256
    expected_raw = INDEXER_PREFILL_LOGITS_BUDGET_BYTES // (aligned * 4)
    assert _resolve_prefill_indexer_rows_per_chunk(8192, cap_124k, 132, wave_align=True) == expected_raw

    monkeypatch.setenv("LIGHTLLM_PREFILL_INDEXER_WAVE_ALIGN", "invalid")
    with pytest.raises(ValueError, match="must be boolean"):
        _resolve_prefill_indexer_rows_per_chunk(8192, cap_124k, 132, wave_align=True)

    monkeypatch.setenv("LIGHTLLM_PREFILL_INDEXER_WAVE_ALIGN", "1")
    # Small batch fits in 1 chunk.
    assert _resolve_prefill_indexer_rows_per_chunk(128, cap_124k, 132, wave_align=True) == 128
    # num_sms=0 falls back cleanly without division by zero.
    assert _resolve_prefill_indexer_rows_per_chunk(8192, cap_124k, 0, wave_align=True) == expected_raw


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_save_pending_kv_pair_early_exit_preserves_unfinished_pairs():
    device = torch.device("cuda")
    kv_dim = 512
    # 3 requests: req 0 ends on odd pos (complete pair), req 1 ends on even pos (pending), req 2 is HOLD.
    req_ids = torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.int32, device=device)
    pos_ids = torch.tensor([0, 1, 0, 1, 2, 0, 2], dtype=torch.int32, device=device)
    kv = torch.randn((7, kv_dim), dtype=torch.float32, device=device)
    logits = torch.randn((7, kv_dim), dtype=torch.float32, device=device)
    norm_w = torch.randn((kv_dim,), dtype=torch.bfloat16, device=device)
    pending = torch.full((4, 2 * kv_dim), -99.0, dtype=torch.float32, device=device)

    _ = compress_and_normalize_kv_pairs(kv, logits, req_ids, pos_ids, pending, 2, norm_w, 1e-6)
    # Req 0 untouched (completed pair), req 2 untouched (HOLD), req 1 saved token row 4.
    assert torch.all(pending[0] == -99.0)
    assert torch.all(pending[2] == -99.0)
    assert torch.equal(pending[1, :kv_dim], kv[4])
    assert torch.equal(pending[1, kv_dim:], logits[4])


def _bf16_signed_order_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    au = a.view(torch.uint16).to(torch.int32)
    bu = b.view(torch.uint16).to(torch.int32)
    ao = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), au + 0x8000)
    bo = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), bu + 0x8000)
    return (ao - bo).abs()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens", [2048, 4096, 8192])
@pytest.mark.parametrize("hidden", [4096, 5120])
def test_fused_shifted_prefill_mhc_matches_unfused(tokens, hidden, monkeypatch):
    device = torch.device("cuda")
    torch.manual_seed(314159)
    streams = 4
    layer_out = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    residual = torch.randn((tokens, streams * hidden), dtype=torch.bfloat16, device=device)
    res_mix = torch.rand((tokens, streams, streams), dtype=torch.float32, device=device) * 0.25
    post_mix = torch.rand((tokens, streams), dtype=torch.float32, device=device)
    prev_pre = torch.rand((tokens, streams), dtype=torch.float32, device=device)
    fn = torch.randn((24, streams * hidden), dtype=torch.float32, device=device) * 0.02
    scale = torch.ones((3,), dtype=torch.float32, device=device) * 0.1
    base = torch.zeros((24,), dtype=torch.float32, device=device)
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device)

    monkeypatch.setenv("LIGHTLLM_MHC_FUSED_SHIFTED_PREFILL", "1")
    fused = hc_post_pre_norm(
        layer_out, residual, res_mix, post_mix, fn, scale, base, norm_w,
        streams, 1e-20, 1e-20, 1e-6, 20, previous_pre=prev_pre,
    )

    monkeypatch.setenv("LIGHTLLM_MHC_FUSED_SHIFTED_PREFILL", "0")
    unfused = hc_post_pre_norm(
        layer_out, residual, res_mix, post_mix, fn, scale, base, norm_w,
        streams, 1e-20, 1e-20, 1e-6, 20, previous_pre=prev_pre,
    )

    # Updated residual streams must be bit-identical; mix weights match to FP32 precision
    # (<=1e-6 across different split-K reduction warp counts).
    assert torch.equal(fused[1], unfused[1])
    torch.testing.assert_close(fused[2], unfused[2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fused[3], unfused[3], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fused[4], unfused[4], atol=1e-6, rtol=1e-6)
    # Layer input must stay strictly within <= 1 BF16 ULP everywhere (including near zero).
    ulps = _bf16_signed_order_ulp_diff(fused[0], unfused[0])
    assert int(ulps.max().item()) <= 1
    if hidden <= 4096:
        assert int(ulps.max().item()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_shifted_prefill_mhc_empty_and_decode_t16():
    device = torch.device("cuda")
    hidden, streams = 5120, 4
    fn = torch.randn((24, streams * hidden), dtype=torch.float32, device=device) * 0.02
    scale = torch.ones((3,), dtype=torch.float32, device=device) * 0.1
    base = torch.zeros((24,), dtype=torch.float32, device=device)
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device)

    # Empty tokens edge case for _hc_post_shifted_pre_norm_prefill.
    out0 = mhc_pre_norm_mod._hc_post_shifted_pre_norm_prefill(
        torch.empty((0, hidden), dtype=torch.bfloat16, device=device),
        torch.empty((0, streams * hidden), dtype=torch.bfloat16, device=device),
        torch.empty((0, streams, streams), dtype=torch.float32, device=device),
        torch.empty((0, streams), dtype=torch.float32, device=device),
        fn, scale, base, norm_w, streams, 1e-20, 1e-20, 1e-6, 20, 2.0,
        torch.empty((0, streams), dtype=torch.float32, device=device),
    )
    assert out0[0].shape == (0, hidden)
    assert out0[1].shape == (0, streams * hidden)

    # T=16 decode fused path matches unfused hc_post + shifted_hc_pre_norm.
    t = 16
    lo = torch.randn((t, hidden), dtype=torch.bfloat16, device=device)
    res = torch.randn((t, streams * hidden), dtype=torch.bfloat16, device=device)
    rm = torch.rand((t, streams, streams), dtype=torch.float32, device=device) * 0.25
    pm = torch.rand((t, streams), dtype=torch.float32, device=device)
    pp = torch.rand((t, streams), dtype=torch.float32, device=device)
    got = hc_post_pre_norm(lo, res, rm, pm, fn, scale, base, norm_w, streams, 1e-20, 1e-20, 1e-6, 20, previous_pre=pp)
    upd_ref = hc_post(lo, res, rm, pm, streams)
    x_ref, rm_ref, pm_ref, np_ref = shifted_hc_pre_norm(
        upd_ref, fn, scale, base, norm_w, streams, 1e-20, 1e-20, 1e-6, 20, previous_pre=pp
    )
    torch.testing.assert_close(got[1], upd_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got[0], x_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got[2], rm_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got[3], pm_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got[4], np_ref, atol=1e-4, rtol=1e-4)


def test_v41_defer_ffn_post_guards_and_collector_materialization(monkeypatch):
    cfg = {
        "n_layer": 40,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "engram_layer_ids": [1, 14],
        "dspark_target_layer_ids": [37, 38, 39],
    }

    def _compute_can_defer(layer_num):
        is_last_layer = layer_num == cfg["n_layer"] - 1
        decoder_start_layer = max(cfg["kv_source_layer_ids"])
        next_layer = layer_num + 1
        return (
            not is_last_layer
            and next_layer not in set(cfg["engram_layer_ids"])
            and next_layer != decoder_start_layer
            and next_layer not in set(cfg["dspark_target_layer_ids"])
        )

    # Layers immediately preceding Engram (0->1, 13->14), decoder_start (19->20),
    # DSpark targets (36->37, 37->38, 38->39), and last layer (39) must NOT defer.
    non_defer = {0, 13, 19, 36, 37, 38, 39}
    for i in range(40):
        assert _compute_can_defer(i) == (i not in non_defer), f"layer {i}"

    # Verify _hc_ffn_out defers only when _can_defer_ffn_post is True and not is_last_layer.
    layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    layer.hc_mult = 4
    layer.is_last_layer = False
    layer._can_defer_ffn_post = True
    t = torch.zeros((2, 4))
    res = torch.zeros((2, 16))
    rm = torch.zeros((2, 4, 4))
    pm = torch.zeros((2, 4))
    fp = torch.ones((2, 4))
    deferred = layer._hc_ffn_out(t, res, rm, pm, fp)
    assert isinstance(deferred, tuple) and len(deferred) == 5

    # Verify DeepseekV41LayerHiddenCollector materializes even if handed a deferred 5-tuple.
    collector = DeepseekV41LayerHiddenCollector.__new__(DeepseekV41LayerHiddenCollector)
    collector.layer_ids = frozenset({36})
    collector.layer_num = 40
    collector.model = SimpleNamespace(config={"hc_mult": 4})
    collector.layer_hiddens = []
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.model.hc_post",
        lambda x, r, m, p, streams: torch.full((2, 16), 2.0),
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.model.hc_contract",
        lambda s, mult: s[:, :4],
    )
    collector.add(36, deferred)
    assert len(collector.layer_hiddens) == 1
    assert torch.equal(collector.layer_hiddens[0], torch.full((2, 4), 2.0))


def test_h200_mhc_shipped_json_schemas():
    base = (
        Path(__file__).resolve().parents[3]
        / "lightllm"
        / "common"
        / "triton_utils"
        / "autotune_kernel_configs"
        / "triton_3.6.0"
        / "NVIDIA_H200"
    )
    head_path = base / "mhc_head:v1" / "{fn_dtype=torch.float32,hidden=5120,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json"
    dec_path = (
        base
        / "mhc_post_pre_norm_decode:v1"
        / "{fn_dtype=torch.float32,hidden=5120,norm_dtype=torch.bfloat16,sinkhorn_iters=20,x_dtype=torch.bfloat16}_NVIDIA_H200.json"
    )
    prenorm32_path = (
        base
        / "mhc_pre_norm:v1"
        / "{hidden=5120,n_splits=32,norm_dtype=torch.bfloat16,sinkhorn_iters=20,streams=4,x_dtype=torch.bfloat16}_NVIDIA_H200.json"
    )
    assert head_path.is_file()
    assert dec_path.is_file()
    assert prenorm32_path.is_file()

    head_cfg = json.loads(head_path.read_text())
    assert head_cfg["128"] == {"BLOCK_K": 8192, "num_warps": 8}
    assert head_cfg["8192"] == {"BLOCK_K": 1024, "num_warps": 4}

    dec_cfg = json.loads(dec_path.read_text())
    assert dec_cfg["16"] == {"BLOCK_M": 8, "n_splits": 8, "norm_num_warps": 8, "num_warps": 4}

    pn_cfg = json.loads(prenorm32_path.read_text())
    assert pn_cfg["16"] == {"num_warps": 8, "unroll_sinkhorn": True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_h200_mhc_shipped_configs_runtime_lookup():
    if "H200" not in torch.cuda.get_device_name(0) or triton.__version__ != "3.6.0":
        pytest.skip("H200 + Triton 3.6.0 runtime autotune cache check")
    device = torch.device("cuda")
    x = torch.randn((16, 4 * 5120), dtype=torch.bfloat16, device=device)
    fn_head = torch.randn((4, 4 * 5120), dtype=torch.float32, device=device)
    assert hc_head.get_cached_config(x=x, fn=fn_head, streams=4) == {"BLOCK_K": 8192, "num_warps": 8}

    lo = torch.randn((16, 5120), dtype=torch.bfloat16, device=device)
    fn_mhc = torch.randn((24, 4 * 5120), dtype=torch.float32, device=device)
    norm_w = torch.randn((5120,), dtype=torch.bfloat16, device=device)
    assert mhc_pre_norm_mod._hc_post_pre_norm_decode.get_cached_config(
        layer_output=lo, fn=fn_mhc, norm_weight=norm_w, sinkhorn_iters=20
    ) == {"BLOCK_M": 8, "n_splits": 8, "norm_num_warps": 8, "num_warps": 4}


def test_prefill_indexer_wave_align_hard_cap_heads_and_dense_flag(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PREFILL_INDEXER_WAVE_ALIGN", raising=False)
    # Ratio-1 ultra-long context: wave_rows=528 would exceed the 2 GiB safety ceiling, so rpc must stay <= cap.
    cap_ratio1 = 1_048_576
    aligned_cap = ((cap_ratio1 + 255) // 256) * 256
    rpc = _resolve_prefill_indexer_rows_per_chunk(528, cap_ratio1, 132, wave_align=True, index_n_heads=32)
    block_q = max(1, 128 // 32)
    aligned_rows = ((rpc + block_q - 1) // block_q) * block_q
    assert aligned_rows * aligned_cap * 4 <= INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES
    # 528 rows > eff_budget=512 -> 2 balanced chunks of 264 rows (both <= 512, <= 2 GiB cap).
    assert rpc == 264

    # Oversized budget_bytes override (e.g. 3 GiB) is still hard-clamped to the 2 GiB ceiling.
    rpc_oversized = _resolve_prefill_indexer_rows_per_chunk(
        768, cap_ratio1, 132, wave_align=True, index_n_heads=32, budget_bytes=3 * 1024**3
    )
    aligned_oversized = ((rpc_oversized + block_q - 1) // block_q) * block_q
    assert aligned_oversized * aligned_cap * 4 <= INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES
    assert rpc_oversized <= 512

    # wave_align=False must also apply block_q-rounded max_safe_rows so DeepGEMM row padding
    # cannot push a 2 GiB budget over the ceiling (cap=983040 -> 546 raw rounds down to 544).
    cap_pad_edge = 983040
    aligned_pad_edge = ((cap_pad_edge + 255) // 256) * 256
    rpc_unaligned = _resolve_prefill_indexer_rows_per_chunk(
        8192,
        cap_pad_edge,
        132,
        wave_align=False,
        index_n_heads=32,
        budget_bytes=INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES,
    )
    aligned_unaligned = ((rpc_unaligned + block_q - 1) // block_q) * block_q
    assert rpc_unaligned == 544
    assert aligned_unaligned * aligned_pad_edge * 4 <= INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES

    # Non-default index_n_heads=64 uses block_q=2 (wave_rows=264 on 132 SMs).
    cap_124k = 63488
    rpc_h64 = _resolve_prefill_indexer_rows_per_chunk(8192, cap_124k, 132, wave_align=True, index_n_heads=64)
    assert _total_waves(8192, rpc_h64, 132, block_q=2) <= _total_waves(
        8192, _resolve_prefill_indexer_rows_per_chunk(8192, cap_124k, 132, wave_align=False, index_n_heads=64), 132, block_q=2
    )
    aligned_rows_h64 = ((rpc_h64 + 1) // 2) * 2
    assert aligned_rows_h64 * (((cap_124k + 255) // 256) * 256) * 4 <= INDEXER_PREFILL_LOGITS_MAX_WAVE_BUDGET_BYTES

    # Verify get_indexer_metadata distinguishes dense_mqa=True vs dense_mqa=False in cache & chunk sizing.
    import sys

    state = DeepseekV41InferStateInfo.__new__(DeepseekV41InferStateInfo)
    state.is_prefill = True
    state.indexer_metadata = None
    state.req_manager = SimpleNamespace(HOLD_REQUEST_ID=999, req_to_token_indexs=torch.zeros((4, 1024), dtype=torch.int32))
    state.b_req_idx = torch.tensor([0], dtype=torch.int32)
    state.b_seq_len = torch.tensor([124 * 1024], dtype=torch.int32)
    state.indexer_b_req_idx = None
    state.indexer_b_seq_len = None
    state.indexer_token_to_batch_idx = None
    state._dsv4_token_to_batch_idx = torch.zeros(8192, dtype=torch.int32)
    state.position_ids = torch.arange(124 * 1024 - 8192, 124 * 1024, dtype=torch.int32)
    state.dsv4_sparse_req_idx = torch.zeros(8192, dtype=torch.int32)
    state.get_compressed_kv_state = lambda _lid: SimpleNamespace(
        config=SimpleNamespace(compress_ratio=2, block_token_size=128)
    )
    fake_deep_gemm = SimpleNamespace(
        get_num_sms=lambda: 132,
        get_paged_mqa_logits_metadata=lambda *_a, **_kw: "sched",
    )
    monkeypatch.setitem(sys.modules, "deep_gemm", fake_deep_gemm)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.infer_struct.build_c4_indexer_page_table",
        lambda *_a, **_kw: torch.zeros((1, 1), dtype=torch.int32),
    )

    meta_sparse = state.get_indexer_metadata(
        logical_layer_id=2, capacity=63488, request_pages=True, dense_mqa=False, index_n_heads=32
    )
    meta_dense = state.get_indexer_metadata(
        logical_layer_id=2, capacity=63488, request_pages=True, dense_mqa=True, index_n_heads=32
    )
    assert meta_sparse.dense_mqa is False
    assert meta_dense.dense_mqa is True
    assert meta_sparse.rows_per_chunk == _resolve_prefill_indexer_rows_per_chunk(
        8192, 63488, 132, wave_align=False, index_n_heads=32
    )
    assert meta_dense.rows_per_chunk == _resolve_prefill_indexer_rows_per_chunk(
        8192, 63488, 132, wave_align=True, index_n_heads=32
    )
    assert meta_dense.rows_per_chunk != meta_sparse.rows_per_chunk


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_save_pending_kv_pair_two_call_split_views():
    device = torch.device("cuda")
    kv_dim = 512
    norm_w = torch.ones((kv_dim,), dtype=torch.bfloat16, device=device)
    pending = torch.full((4, 2 * kv_dim), -77.0, dtype=torch.float32, device=device)

    # Use production non-contiguous .split(kv_dim, dim=-1) views from a concatenated [T, 2 * kv_dim] tensor.
    proj1 = torch.randn((3, 2 * kv_dim), dtype=torch.float32, device=device)
    kv1, logits1 = proj1.split(kv_dim, dim=-1)
    assert not kv1.is_contiguous() and not logits1.is_contiguous()
    req1 = torch.tensor([1, 1, 1], dtype=torch.int32, device=device)
    pos1 = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    _ = compress_and_normalize_kv_pairs(kv1, logits1, req1, pos1, pending, 2, norm_w, 1e-6)
    assert torch.equal(pending[1, :kv_dim], kv1[2])
    assert torch.equal(pending[1, kv_dim:], logits1[2])

    # Call 2 continues req 1 at odd position 3 (consumes pending from call 1) and ends at even position 4 (saved).
    proj2 = torch.randn((2, 2 * kv_dim), dtype=torch.float32, device=device)
    kv2, logits2 = proj2.split(kv_dim, dim=-1)
    req2 = torch.tensor([1, 1], dtype=torch.int32, device=device)
    pos2 = torch.tensor([3, 4], dtype=torch.int32, device=device)
    out2 = compress_and_normalize_kv_pairs(kv2, logits2, req2, pos2, pending, 2, norm_w, 1e-6)

    # Verify token 0 of call 2 (pos 3) compressed (kv1[2], kv2[0]) with softmax(logits1[2], logits2[0]).
    w = torch.softmax(torch.stack([logits1[2], logits2[0]], dim=0), dim=0)
    mixed = w[0] * kv1[2] + w[1] * kv2[0]
    ref_normed = (mixed * torch.rsqrt(mixed.pow(2).mean() + 1e-6)).to(torch.bfloat16)
    torch.testing.assert_close(out2[0], ref_normed, atol=1e-2, rtol=1e-2)
    assert torch.equal(pending[1, :kv_dim], kv2[1])
    assert torch.equal(pending[1, kv_dim:], logits2[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens", [9, 16])
def test_hc_post_pre_norm_decode_cudagraph_capture_and_replay(tokens):
    device = torch.device("cuda")
    hidden, streams = 5120, 4
    lo = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    res = torch.randn((tokens, streams * hidden), dtype=torch.bfloat16, device=device)
    rm = torch.rand((tokens, streams, streams), dtype=torch.float32, device=device) * 0.25
    pm = torch.rand((tokens, streams), dtype=torch.float32, device=device)
    pp = torch.rand((tokens, streams), dtype=torch.float32, device=device)
    fn = torch.randn((24, streams * hidden), dtype=torch.float32, device=device) * 0.02
    scale = torch.ones((3,), dtype=torch.float32, device=device) * 0.1
    base = torch.zeros((24,), dtype=torch.float32, device=device)
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device)

    # Warm up Triton kernel before CUDA graph capture.
    _ = hc_post_pre_norm(lo, res, rm, pm, fn, scale, base, norm_w, streams, 1e-20, 1e-20, 1e-6, 20, previous_pre=pp)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = hc_post_pre_norm(
            lo, res, rm, pm, fn, scale, base, norm_w, streams, 1e-20, 1e-20, 1e-6, 20, previous_pre=pp
        )

    # Mutate all dynamic inputs in-place and replay.
    lo.copy_(torch.randn_like(lo))
    res.copy_(torch.randn_like(res))
    rm.copy_(torch.rand_like(rm) * 0.25)
    pm.copy_(torch.rand_like(pm))
    pp.copy_(torch.rand_like(pp))
    graph.replay()
    torch.cuda.synchronize()

    upd_ref = hc_post(lo, res, rm, pm, streams)
    x_ref, rm_ref, pm_ref, np_ref = shifted_hc_pre_norm(
        upd_ref, fn, scale, base, norm_w, streams, 1e-20, 1e-20, 1e-6, 20, previous_pre=pp
    )
    torch.testing.assert_close(captured[0], x_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(captured[1], upd_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(captured[2], rm_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(captured[3], pm_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(captured[4], np_ref, atol=1e-4, rtol=1e-4)


def test_v41_real_constructor_and_dspark_stage_defer_safety(monkeypatch):
    monkeypatch.setattr(
        "lightllm.common.basemodel.layer_infer.base_layer_infer.get_current_device_id",
        lambda: 0,
        raising=False,
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer.get_env_start_args",
        lambda: SimpleNamespace(enable_ep_moe=False),
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer.is_deepseek_v41_prefill_cp_enabled",
        lambda dp_world_size=1: False,
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer.DeepseekV41IndexInfer",
        lambda layer_num, cfg: SimpleNamespace(layer_num=layer_num),
    )

    base_cfg = {
        "n_layer": 40,
        "rms_norm_eps": 1e-6,
        "hidden_size": 5120,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "o_groups": 8,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "compress_ratios": [0] * 40,
        "num_hash_layers": 0,
        "vocab_size": 128000,
        "num_experts_per_tok": 8,
        "routed_scaling_factor": 1.0,
        "swiglu_limit": 0.0,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "engram_layer_ids": [1, 14],
        "dspark_target_layer_ids": [37, 38, 39],
    }
    monkeypatch.setattr(
        "lightllm.common.basemodel.layer_infer.transformer_layer_infer.get_global_world_size",
        lambda: 1,
        raising=False,
    )

    # Real DeepseekV41TransformerLayerInfer across all 40 layers.
    expected_non_defer = {0, 13, 19, 36, 37, 38}
    for i in range(40):
        layer = DeepseekV41TransformerLayerInfer(i, base_cfg)
        assert layer.is_last_layer == (i == 39)
        if i == 39:
            assert layer.is_last_layer is True
        else:
            assert layer._can_defer_ffn_post == (i not in expected_non_defer), f"layer {i}"

    # Real DeepseekV41DSparkTransformerLayerInfer for 3 draft stages (layer_num 40, 41, 42; n_layer=3).
    dspark_cfg = dict(
        base_cfg,
        n_layer=3,
        draft_layer_start_id=40,
        engram_layer_ids=[],
        dspark_target_layer_ids=[],
    )
    stages = [DeepseekV41DSparkTransformerLayerInfer(40 + s, dspark_cfg) for s in range(3)]
    assert [st.stage_id for st in stages] == [0, 1, 2]
    assert [st.is_last_layer for st in stages] == [False, False, True]

    t = torch.zeros((2, 4))
    res = torch.zeros((2, 16))
    rm = torch.zeros((2, 4, 4))
    pm = torch.zeros((2, 4))
    fp = torch.ones((2, 4))
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer.hc_post",
        lambda x, r, m, p, streams: torch.full((2, 16), 3.0),
    )
    # Stages 0 and 1 may defer (5-tuple); final stage 2 MUST materialize (2-tuple) for post_layer_infer.
    assert len(stages[0]._hc_ffn_out(t, res, rm, pm, fp)) == 5
    assert len(stages[1]._hc_ffn_out(t, res, rm, pm, fp)) == 5
    final_out = stages[2]._hc_ffn_out(t, res, rm, pm, fp)
    assert isinstance(final_out, tuple) and len(final_out) == 2

    post = DeepseekV41DSparkPostLayerInfer.__new__(DeepseekV41DSparkPostLayerInfer)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41_dspark.layer_infer.post_layer_infer.hc_combine",
        lambda streams, pre_mix: streams[:, :4] + pre_mix,
    )
    mixed = post._mix_hc_streams(final_out, None)
    assert torch.equal(mixed, torch.full((2, 4), 4.0))


def test_dspark_warmup_sync_before_free_on_exception(monkeypatch):
    events = []

    class FakeReqTable:
        def __setitem__(self, _idx, _val):
            events.append("req_table_write")
            raise RuntimeError("post-write failure")

    class FakeReqMgr:
        def __init__(self):
            self.req_to_token_indexs = FakeReqTable()

        def alloc(self):
            return 7

        def free(self, ids):
            events.append(("req_free", list(ids)))

    class FakeMem:
        def __init__(self, n):
            self._n = n

        def __len__(self):
            return self._n

        def cuda(self):
            return torch.zeros(self._n, dtype=torch.int32)

    class FakeAlloc:
        page_size = 64

        def alloc(self, n):
            return FakeMem(n)

        def free(self, _mem):
            events.append("mem_free")

    def _make_model():
        m = DeepseekV4DSparkModel.__new__(DeepseekV4DSparkModel)
        m.args = SimpleNamespace(run_mode="prefill")
        m.main_model = SimpleNamespace(autotune_lengths=lambda: [64])
        m.att_state_manager = SimpleNamespace(full_att_allocator=FakeAlloc())
        m.req_manager = FakeReqMgr()
        return m

    monkeypatch.setattr(TpPartBaseModel, "_kernel_warmup", lambda _self: None)
    monkeypatch.setattr("lightllm.models.deepseek_v4_dspark.model.torch.distributed.barrier", lambda: None)

    # Case 1: Failure during/after req_to_token_indexs write -> synchronize runs BEFORE req_free/mem_free.
    monkeypatch.setattr(
        "lightllm.models.deepseek_v4_dspark.model.torch.cuda.synchronize",
        lambda: events.append("cuda_sync"),
    )
    with pytest.raises(RuntimeError, match="post-write failure"):
        _make_model()._kernel_warmup()
    assert events == ["req_table_write", "cuda_sync", ("req_free", [7]), "mem_free"]

    # Case 2: If cuda.synchronize itself fails, slots must NOT be freed while GPU writes may still be in flight.
    events.clear()

    def _failing_sync():
        events.append("cuda_sync_fail")
        raise RuntimeError("device-side assert")

    monkeypatch.setattr("lightllm.models.deepseek_v4_dspark.model.torch.cuda.synchronize", _failing_sync)
    with pytest.raises(RuntimeError, match="post-write failure"):
        _make_model()._kernel_warmup()
    assert events == ["req_table_write", "cuda_sync_fail"]


def test_basemodel_autotune_and_eager_cache_env_exception_safety(monkeypatch):
    # 1) _autotune_warmup restores layers_num and Autotuner warmup mode even when body raises.
    model = TpPartBaseModel.__new__(TpPartBaseModel)
    model.layers_num = 40
    model.autotune_layers = lambda: 4
    observed_in_warmup = []

    def _boom_lengths():
        observed_in_warmup.append((model.layers_num, Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL)))
        raise RuntimeError("warmup boom")

    model.autotune_lengths = _boom_lengths
    monkeypatch.setattr("lightllm.common.basemodel.basemodel.torch.distributed.barrier", lambda: None)
    monkeypatch.setattr("lightllm.common.basemodel.basemodel.torch.cuda.empty_cache", lambda: None)
    assert not Autotuner.is_autotune_warmup()
    with pytest.raises(RuntimeError, match="warmup boom"):
        model._autotune_warmup()
    assert observed_in_warmup == [(4, True)]
    assert model.layers_num == 40
    assert not Autotuner.is_autotune_warmup()

    # 2) Eager prefill path in _context_forward always calls g_cache_manager.cache_env_out() on exception.
    env_events = []
    fake_cache_mgr = SimpleNamespace(
        cache_env_in=lambda: env_events.append("in"),
        cache_env_out=lambda: env_events.append("out"),
    )
    monkeypatch.setattr("lightllm.common.basemodel.basemodel.g_cache_manager", fake_cache_mgr)

    m2 = TpPartBaseModel.__new__(TpPartBaseModel)
    m2.args = SimpleNamespace(enable_dp_prefill_balance=False)
    m2.prefill_graph = None
    m2.layers_num = 1
    m2.trans_layers_weight = [None]
    m2.pre_post_weight = None
    m2.pre_infer = SimpleNamespace(
        context_forward=lambda ids, st, w: torch.zeros((2, 4)),
        _tpsp_sp_split=lambda input, infer_state: input,
    )

    def _layer_boom(_x, _st, _w):
        raise RuntimeError("layer boom")

    m2.layers_infer = [SimpleNamespace(context_forward=_layer_boom)]
    infer_state = SimpleNamespace(
        input_ids=torch.zeros(2, dtype=torch.int64),
        need_dp_prefill_balance=False,
        hidden_collector=SimpleNamespace(add=lambda **_kw: None),
    )
    with pytest.raises(RuntimeError, match="layer boom"):
        m2._context_forward(infer_state)
    assert env_events == ["in", "out"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_deterministic_topk_padded_logits():
    from lightllm.models.deepseek_v41.triton_kernel.attention import select_paged_topk

    # DeepGEMM can return rows wider than the requested 64-aligned capacity.
    logits = torch.arange(1024, device="cuda", dtype=torch.float32).repeat(3, 1)[:, :960]
    assert not logits.is_contiguous()
    valid = torch.tensor([960, 701, 0], device="cuda", dtype=torch.int32)
    pages = torch.arange(15, dtype=torch.int32, device="cuda").repeat(3, 1)
    slots = torch.empty((3, 512), dtype=torch.int32, device="cuda")
    lengths = torch.empty_like(valid)
    select_paged_topk(logits, valid, pages, slots, lengths, deterministic=True)
    assert lengths.tolist() == [512, 512, 0]
    assert slots.tolist() == [list(range(448, 960)), list(range(189, 701)), [-1] * 512]
