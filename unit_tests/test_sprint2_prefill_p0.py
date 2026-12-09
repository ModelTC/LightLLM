"""CPU-runnable unit test suite for Sprint 2 Prefill P0 optimizations (impl-prefill-p0)."""

from __future__ import annotations

import copy
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from lightllm.common.attention_state.bounded_att.sliding_window import fp8_e8m0_swa_transfer as swa_transfer_mod
from lightllm.common.attention_state.bounded_att.sliding_window.fp8_e8m0_swa_state import (
    FP8E8M0SlidingWindowConfig,
    FP8E8M0SlidingWindowState,
)
from lightllm.common.attention_state.bounded_att.window_compressor.window_compressor_state import (
    WindowCompressorState,
    WindowCompressorStateConfig,
)
from lightllm.common.attention_state.dp_shared_operator import DPSharedOperator
from lightllm.common.attention_state.full_att.packed_mla import packed_transfer as packed_transfer_mod
from lightllm.common.attention_state.types import StateTransferLayout, TransferRegion
from lightllm.common.basemodel.attention.nsa import dsv4_fp8_flashmla_sparse as flashmla_mod
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import deepgemm as dg_mod
from lightllm.models.deepseek_v41 import engram as engram_mod
from lightllm.models.deepseek_v41.triton_kernel import attention as v41_att_mod
from lightllm.server.core.objs import FinishStatus
from lightllm.server.router.batch import Batch
from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy import (
    ENV_PREFILL_QUEUE_STRATEGIES,
    create_prefill_queue_strategy,
)
from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy.strategies import (
    AdaptiveSLASRPTPrefillStrategy,
    SLASRPTPrefillStrategy,
)
from lightllm.server.router.model_infer.mode_backend.yoco_phase_batcher import (
    LocalYoCoPhaseStats,
    YoCoPhaseBatcher,
    create_yoco_phase_batcher,
)
from lightllm.server.router.req_queue.adaptive_chunk import AdaptiveChunkBudgetPlanner, AdaptiveChunkConfig
from lightllm.server.router.req_queue.chunked_prefill.impl_for_pd_prefill import PDPrefillQueue
from lightllm.server.router.req_queue.dp_balancer import get_dp_balancer
from lightllm.server.router.req_queue.dp_balancer.dualpath import DpTieredCacheAwareBalancer
from lightllm.server.router.req_queue.dp_base_queue import DpQueue


# ============================================================================
# 1. Deliverable 1: Prefill Top-K Kernel Switch (top_k_per_row_prefill)
# ============================================================================


def test_prefill_topk_uses_top_k_per_row_prefill_and_falls_back_safely(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_INDEXER_USE_PREFILL_TOPK", raising=False)
    calls = []

    class _FakeVllmOps:
        def top_k_per_row_prefill(self, logits, ks, ke, out, num_rows, s0, s1, topk):
            calls.append(("prefill", num_rows, s0, s1, topk, ks.tolist(), ke.tolist()))

        def top_k_per_row_decode(self, logits, next_n, lengths, out, num_rows, s0, s1, topk):
            calls.append(("decode", num_rows, next_n, topk, lengths.tolist()))

    ops = _FakeVllmOps()
    logits = torch.zeros((4, 64), dtype=torch.float32)
    lengths = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    out = torch.empty((4, 8), dtype=torch.int32)

    # Prefill (page_rows is not None) -> selects top_k_per_row_prefill with ks=0, ke=lengths.
    v41_att_mod._run_vllm_top_k_per_row(ops, logits, lengths, out, 8, page_rows=torch.zeros(4, dtype=torch.int32))
    assert calls[-1] == ("prefill", 4, 64, 1, 8, [0, 0, 0, 0], [10, 20, 30, 40])

    # Large batch (> 128 rows, e.g. select_indexer_candidates in Prefill) -> selects prefill kernel.
    big_logits = torch.zeros((256, 64), dtype=torch.float32)
    big_lengths = torch.full((256,), 32, dtype=torch.int32)
    big_out = torch.empty((256, 8), dtype=torch.int32)
    v41_att_mod._run_vllm_top_k_per_row(ops, big_logits, big_lengths, big_out, 8)
    assert calls[-1][0] == "prefill" and calls[-1][1] == 256

    # Eager Decode (run_mode="decode"): NEVER routes to prefill top-k even with page_rows (MTP next_n=2) or >128 rows!
    monkeypatch.setattr(v41_att_mod, "get_env_start_args", lambda: SimpleNamespace(run_mode="decode"))
    v41_att_mod._run_vllm_top_k_per_row(ops, logits, lengths, out, 8, page_rows=torch.zeros(4, dtype=torch.int32))
    assert calls[-1][0] == "decode"
    v41_att_mod._run_vllm_top_k_per_row(ops, big_logits, big_lengths, big_out, 8, page_rows=None)
    assert calls[-1][0] == "decode"

    # Dedicated Prefill (run_mode="prefill", even small num_rows) -> uses prefill kernel.
    monkeypatch.setattr(v41_att_mod, "get_env_start_args", lambda: SimpleNamespace(run_mode="prefill"))
    v41_att_mod._run_vllm_top_k_per_row(ops, logits, lengths, out, 8, page_rows=None)
    assert calls[-1][0] == "prefill"

    # Explicit disable via env -> decode fallback.
    monkeypatch.setenv("LIGHTLLM_INDEXER_USE_PREFILL_TOPK", "0")
    v41_att_mod._run_vllm_top_k_per_row(ops, logits, lengths, out, 8, page_rows=torch.zeros(4, dtype=torch.int32))
    assert calls[-1][0] == "decode"
    monkeypatch.delenv("LIGHTLLM_INDEXER_USE_PREFILL_TOPK", raising=False)

    # Missing attribute fallback -> safely calls decode kernel.
    class _DecodeOnlyOps:
        def top_k_per_row_decode(self, logits, next_n, lengths, out, num_rows, s0, s1, topk):
            calls.append(("decode_only", num_rows, topk))

    v41_att_mod._run_vllm_top_k_per_row(
        _DecodeOnlyOps(), logits, lengths, out, 8, page_rows=torch.zeros(4, dtype=torch.int32)
    )
    assert calls[-1] == ("decode_only", 4, 8)


# ============================================================================
# 2. Deliverable 2: Engram Persistent CTA Cap + 2-Socket NUMA-Local SHM
# ============================================================================


def test_engram_cta_cap_and_prefetch_default(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS", raising=False)
    monkeypatch.delenv("LIGHTLLM_ENGRAM_GATHER_MAX_CTAS", raising=False)
    assert engram_mod.get_engram_prefill_prefetch_max_rows() == 16384
    assert engram_mod.get_engram_gather_max_ctas() == 16

    monkeypatch.setenv("LIGHTLLM_ENGRAM_GATHER_MAX_CTAS", "8")
    assert engram_mod.get_engram_gather_max_ctas() == 8

    monkeypatch.setenv("LIGHTLLM_ENGRAM_GATHER_MAX_CTAS", "0")
    assert engram_mod.get_engram_gather_max_ctas() == 0

    monkeypatch.setenv("LIGHTLLM_ENGRAM_GATHER_MAX_CTAS", "-2")
    with pytest.raises(ValueError, match="must be >= 0"):
        engram_mod.get_engram_gather_max_ctas()

    # Verify gather_local caps grid CTAs to min(total_rows, max_ctas) and skips empty input.
    launched_grids = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched_grids.append((grid, args[4]))  # (grid, total_rows)

            return _launch

    monkeypatch.setattr(engram_mod, "_lookup_fp8_embedding_shard_kernel", _FakeKernel())
    w = engram_mod.EngramEmbeddingWeight.__new__(engram_mod.EngramEmbeddingWeight)
    w.embedding_dim = 256
    w._shard_row_start = 0
    w._shard_row_end = 100
    w._host_fp8_weights = torch.zeros((100, 256), dtype=torch.float8_e4m3fn)
    w._host_e8m0_scales = torch.zeros((100, 8), dtype=torch.uint8)

    monkeypatch.delenv("LIGHTLLM_ENGRAM_GATHER_MAX_CTAS", raising=False)
    w.gather_local(torch.zeros((8192, 24), dtype=torch.int64))
    assert launched_grids[-1] == ((16,), 196608)

    # Small decode batch: grid = min(6, 16) = 6.
    w.gather_local(torch.zeros((3, 2), dtype=torch.int64))
    assert launched_grids[-1] == ((6,), 6)

    # Unbounded legacy override (= 0): grid = total_rows.
    monkeypatch.setenv("LIGHTLLM_ENGRAM_GATHER_MAX_CTAS", "0")
    w.gather_local(torch.zeros((4, 8), dtype=torch.int64))
    assert launched_grids[-1] == ((32,), 32)

    # Empty input: zero kernel launches.
    prev_len = len(launched_grids)
    out = w.gather_local(torch.zeros((0, 8), dtype=torch.int64))
    assert out.shape == (0, 8, 256)
    assert len(launched_grids) == prev_len


def test_engram_numa_local_shm_resolution_and_fallbacks(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "test_engram_svc")
    w = engram_mod.EngramEmbeddingWeight.__new__(engram_mod.EngramEmbeddingWeight)
    w.weight_prefix = "test_engram_layer1"
    w.tp_rank_ = 0

    # Default OFF -> base shared shm, no mbind.
    monkeypatch.delenv("LIGHTLLM_ENGRAM_NUMA_LOCAL_SHM", raising=False)
    assert w._resolve_dp_shm_target(1024) == ("test_engram_layer1_tp0", None)

    # Opt-in ON with 2 sockets, sufficient /dev/shm (>= 420 GiB), mbind supported -> socket-local shm!
    monkeypatch.setenv("LIGHTLLM_ENGRAM_NUMA_LOCAL_SHM", "1")
    monkeypatch.setattr(engram_mod, "_detect_local_gpu_numa_node", lambda: 1)
    monkeypatch.setattr(engram_mod, "_get_shm_free_bytes", lambda _p="/dev/shm": 600 * (1024 ** 3))
    monkeypatch.setattr(engram_mod, "_probe_mbind_supported", lambda node: node == 1)
    assert w._resolve_dp_shm_target(1024) == ("test_engram_layer1_tp0_numa1", 1)

    # Low /dev/shm free (< 420 GiB) -> clean fallback to single shared replica!
    monkeypatch.setattr(engram_mod, "_get_shm_free_bytes", lambda _p="/dev/shm": 300 * (1024 ** 3))
    assert w._resolve_dp_shm_target(1024) == ("test_engram_layer1_tp0", None)

    # mbind failure (e.g. seccomp EPERM) -> clean fallback to single shared replica!
    monkeypatch.setattr(engram_mod, "_get_shm_free_bytes", lambda _p="/dev/shm": 600 * (1024 ** 3))
    monkeypatch.setattr(engram_mod, "_probe_mbind_supported", lambda _node: False)
    assert w._resolve_dp_shm_target(1024) == ("test_engram_layer1_tp0", None)

    # Single NUMA socket -> clean fallback.
    monkeypatch.setattr(engram_mod, "_detect_local_gpu_numa_node", lambda: None)
    assert w._resolve_dp_shm_target(1024) == ("test_engram_layer1_tp0", None)

    # 4-socket host -> _detect_local_gpu_numa_node returns None (strictly 2-socket bound!).
    monkeypatch.delenv("LIGHTLLM_ENGRAM_NUMA_NODE", raising=False)
    monkeypatch.setattr(engram_mod, "_get_online_numa_nodes", lambda: [0, 1, 2, 3])
    assert engram_mod._detect_local_gpu_numa_node() is None

    # Dynamic replica byte check rejects even when static min_free_gib is lowered below 2 * table_bytes!
    monkeypatch.setenv("LIGHTLLM_ENGRAM_NUMA_MIN_FREE_GIB", "0")
    monkeypatch.setattr(engram_mod, "_get_online_numa_nodes", lambda: [0, 1])
    monkeypatch.setattr(engram_mod, "_detect_local_gpu_numa_node", lambda: 0)
    monkeypatch.setattr(engram_mod, "_probe_mbind_supported", lambda _node: True)
    monkeypatch.setattr(engram_mod, "_get_shm_free_bytes", lambda _p="/dev/shm": 1500)
    assert w._resolve_dp_shm_target(1000) == ("test_engram_layer1_tp0", None)  # needs 2*(1000+2)=2004 > 1500


# ============================================================================
# 3. Deliverable 3: Tiled use_b128_psum Above 65,536 Rows (Bit-Exact Parity)
# ============================================================================


def test_tiled_b128_psum_above_65536_and_bit_exact_expert_assignment(monkeypatch):
    # Case A: Verify all_tokens = 98,304 (> 65,536) stays on use_b128_psum=True and tiles into 65536 + 32768.
    monkeypatch.delenv("LIGHTLLM_B128_PSUM_MAX_CHUNK_ROWS", raising=False)
    all_tokens = 98_304
    local_e, hidden, inter, blk = 4, 128, 128, 128
    # Experts 0..3: 32768, 40960 (straddles 65536!), 0 (empty!), 24576 -> total 98,304
    counts_aligned = [32768, 40960, 0, 24576]
    unaligned = torch.tensor([32700, 40900, 0, 24500], dtype=torch.int32)
    expert_ends = torch.tensor([32700, 32768 + 40900, 32768 + 40960, 32768 + 40960 + 24500], dtype=torch.int32)

    recv_x = (
        torch.zeros((all_tokens, hidden), dtype=torch.float8_e4m3fn),
        torch.ones((all_tokens, hidden // blk), dtype=torch.float32),
    )
    recv_w = torch.ones((all_tokens,), dtype=torch.float32)
    recv_meta = torch.zeros((4, 8), dtype=torch.int32)
    w1 = torch.zeros((local_e, 2 * inter, hidden), dtype=torch.float8_e4m3fn)
    w1_s = torch.ones((local_e, (2 * inter) // blk, hidden // blk), dtype=torch.float32)
    w2 = torch.zeros((local_e, hidden, inter), dtype=torch.float8_e4m3fn)
    w2_s = torch.ones((local_e, hidden // blk, inter // blk), dtype=torch.float32)

    recorded_chunks = []

    def _fake_gemm(inp, w, out, m_idx, use_psum_layout=False, expected_m_for_psum_layout=None):
        recorded_chunks.append((use_psum_layout, out.shape[0], m_idx.tolist(), expected_m_for_psum_layout))
        out.zero_()

    def _fake_fused(input, group_size, dtype, limit=None, alpha=None, use_ue8m0_scales=True, **kw):
        return (
            torch.zeros((input.shape[0], inter), dtype=dtype),
            torch.ones((input.shape[0], inter // group_size), dtype=torch.float32),
        )

    with (
        patch.object(dg_mod, "is_sm90_gpu", return_value=True),
        patch.object(dg_mod, "is_hopper", return_value=True),
        patch.object(dg_mod, "get_mk_alignment_for_contiguous_layout", return_value=128),
        patch.object(dg_mod, "ep_build_m_indices", side_effect=AssertionError("must stay on psum path")),
        patch.object(dg_mod, "ep_zero_padding"),
        patch.object(dg_mod, "ep_gather_chunk"),
        patch.object(dg_mod, "ep_compact_metadata"),
        patch.object(dg_mod, "deepgemm_grouped_fp8_nt_contiguous", side_effect=_fake_gemm),
        patch.object(dg_mod, "silu_and_mul_quant_fp8", side_effect=_fake_fused),
        patch.object(dg_mod.deep_gemm, "m_grouped_gemm_fp8_fp8_bf16_nt_contiguous", object(), create=True),
    ):
        dg_mod.chunked_expanded_moe_forward(
            num_recv_tokens_per_expert_list=counts_aligned,
            num_unaligned_recv_tokens_per_expert=unaligned,
            recv_x=recv_x,
            recv_topk_weights=recv_w,
            recv_src_metadata=recv_meta,
            w1=w1,
            w1_scale=w1_s,
            w2=w2,
            w2_scale=w2_s,
            block_size_k=blk,
            hidden_dtype=torch.bfloat16,
            alpha=1.0,
            limit=10.0,
            clamp_up_add_one=False,
            expert_ends=expert_ends,
            use_ue8m0_scales=True,
        )

    # 2 chunks (w1+w2 each = 4 GEMM calls), all use_psum_layout=True!
    assert len(recorded_chunks) == 4
    assert all(c[0] is True for c in recorded_chunks)
    # Chunk 0: 65536 rows; Chunk 1: 32768 rows.
    assert recorded_chunks[0][1] == 65536 and recorded_chunks[1][1] == 65536
    assert recorded_chunks[2][1] == 32768 and recorded_chunks[3][1] == 32768
    # Verify exact row-to-expert assignment parity between tiled chunk_ends and full expert_ends!
    align = 128

    def _decode_psum_rows(ends_list, total_rows):
        row_expert = [-1] * total_rows
        prev_end = 0
        for e, end in enumerate(ends_list):
            start = ((prev_end + align - 1) // align) * align if e > 0 else 0
            for r in range(start, min(end, total_rows)):
                row_expert[r] = e
            prev_end = end
        return row_expert

    ref_rows = _decode_psum_rows(expert_ends.tolist(), all_tokens)
    tiled_rows = _decode_psum_rows(recorded_chunks[0][2], 65536) + _decode_psum_rows(recorded_chunks[2][2], 32768)
    assert tiled_rows == ref_rows


# ============================================================================
# 4. Deliverable 4: Rank-0 Borrow, YoCoPhaseBatcher, sla_srpt, Late-Binding
# ============================================================================


def _make_router_req(req_id, input_len, dp=-1, cur_kv=0, high_prio=False, aborted=False):
    arr = np.arange(max(1, min(input_len, 2048)), dtype=np.int64)
    return SimpleNamespace(
        request_id=req_id,
        input_len=input_len,
        shm_cur_kv_len=cur_kv,
        shm_prompt_ids=arr,
        is_aborted=aborted,
        sample_params=SimpleNamespace(
            suggested_dp_index=dp,
            disable_prompt_cache=False,
            high_priority_request=high_prio,
        ),
        get_prompt_ids_numpy=lambda: arr,
        get_tuple_tokens=lambda is_busy, ema: (input_len, 1),
        get_host_cache_match_len=lambda: 0,
        mark_simulated_finished=lambda *a, **kw: None,
    )


def test_dualpath_chunk_budget_from_args_and_rank0_underfilled_borrow(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_DP_TIERED_IDLE_SHORT_BORROW", "1")
    args = SimpleNamespace(
        dp_balancer="tiered_cache_aware",
        run_mode="prefill",
        disable_dynamic_prompt_cache=False,
        chunked_prefill_size=10_240,
        batch_max_tokens=10_240,
    )
    queues = [
        SimpleNamespace(
            waiting_req_list=[],
            running_max_req_size=64,
            max_total_tokens=2_000_000,
            args=args,
            extend=lambda grp, q=None: None,
        )
        for _ in range(4)
    ]
    for q in queues:
        q.extend = q.waiting_req_list.extend

    bal = get_dp_balancer(args, 4, queues)
    assert isinstance(bal, DpTieredCacheAwareBalancer)
    assert bal.tiered_config.next_step_chunk_budget == 10_240

    # Ranks 1..3 are saturated (>= 10240), while Rank 0 only has a tiny 2K short req (under-filled, 0 long reqs).
    queues[0].waiting_req_list.append(_make_router_req("s0", 2_000, dp=0))
    for dp in (1, 2, 3):
        queues[dp].waiting_req_list.append(_make_router_req(f"sat_{dp}", 16_000, dp=dp))

    # First cold long req borrows Rank 0 to fill its remaining 8240-token step!
    long1 = _make_router_req("long1", 128_000)
    bal.assign_reqs_to_dp(None, [[long1]])
    assert long1.sample_params.suggested_dp_index == 0

    # Second cold long req must NOT pile onto Rank 0 now that Rank 0 already holds 1 long req!
    long2 = _make_router_req("long2", 128_000)
    bal.assign_reqs_to_dp(None, [[long2]])
    assert long2.sample_params.suggested_dp_index != 0


def test_yoco_phase_batcher_slack_flush_and_work_weighted_selection(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_YOCO_PHASE_BATCHING", "1")
    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "1")
    for k in (
        "LIGHTLLM_YOCO_PHASE_MAX_ENCODER_STREAK",
        "LIGHTLLM_YOCO_PHASE_MIN_ENCODER_RANKS",
        "LIGHTLLM_YOCO_PB_MAX_FINAL_WAIT_MS",
        "LIGHTLLM_YOCO_PB_TTFT_SLACK_FLUSH_MS",
        "LIGHTLLM_YOCO_PB_ENC_VS_DEC_WORK_RATIO",
    ):
        monkeypatch.delenv(k, raising=False)

    backend = SimpleNamespace(
        run_mode="prefill",
        dp_size=8,
        disable_chunked_prefill=False,
        batch_max_tokens=8192,
        model=SimpleNamespace(return_all_prompt_logics=False),
    )
    batcher = create_yoco_phase_batcher(backend)
    assert batcher is not None
    assert batcher.max_encoder_streak == 3
    assert batcher.min_encoder_ranks == 7
    assert batcher.max_final_wait_ms == 800.0
    assert batcher.ttft_slack_flush_ms == 1500.0
    assert batcher.enc_vs_dec_work_ratio == 0.89

    # Work-weighted break-even: 7/8 full inter ranks (57344) vs 8/8 combined (65536) = 0.875 < 0.89 -> reject!
    assert not batcher.decide_from_global_stats(
        global_inter_toks=7 * 8192,
        global_final_toks=8192,
        global_inter_ranks=7,
        global_final_ranks=1,
        max_final_wait_ms=100.0,
        global_combined_toks=8 * 8192,
    )
    # 7/8 full inter ranks (57344) + 1 rank with 2048 final -> 57344 / 59392 = 0.966 >= 0.89 -> accept up to streak=3!
    for expected_streak in (1, 2, 3):
        assert batcher.decide_from_global_stats(
            global_inter_toks=7 * 8192,
            global_final_toks=2048,
            global_inter_ranks=7,
            global_final_ranks=1,
            max_final_wait_ms=100.0,
            global_combined_toks=7 * 8192 + 2048,
        )
        assert batcher.encoder_streak == expected_streak
    # 4th consecutive -> flush Decoder round!
    assert not batcher.decide_from_global_stats(
        global_inter_toks=7 * 8192,
        global_final_toks=2048,
        global_inter_ranks=7,
        global_final_ranks=1,
        max_final_wait_ms=100.0,
        global_combined_toks=7 * 8192 + 2048,
    )

    # Arrival-based TTFT-slack flush: short final waited 3.8s -> 1.2s slack <= 1.5s -> urgent flush!
    short_req = SimpleNamespace(
        req_id=10,
        cur_kv_len=0,
        filter_mark=False,
        infer_aborted=False,
        finish_status=SimpleNamespace(is_finished=lambda: False),
        wait_pause=False,
        paused=False,
        is_slave_req=lambda: False,
        shm_req=SimpleNamespace(input_len=4096),
        get_cur_total_len=lambda: 4096,
        get_chuncked_input_token_len=lambda: 4096,
        arrival_monotonic_time=100.0,
    )
    stats = batcher.summarize_local_ready_reqs({10: short_req}, [10], no_decode=True, strict_prefill=False, now_s=103.8)
    assert stats.has_urgent_final is True
    assert not batcher.decide_from_global_stats(
        global_inter_toks=8 * 8192,
        global_final_toks=4096,
        global_inter_ranks=8,
        global_final_ranks=1,
        max_final_wait_ms=50.0,
        has_urgent_final=True,
    )


def _make_infer_req(req_id, input_len, kv_len=0, priority=0, arrival_t=None, resume_toks=None):
    request = InferReq.__new__(InferReq)
    request.req_id = req_id
    request.cur_kv_len = kv_len
    request.cur_output_len = 0
    request.mm_input_spans = []
    request.finish_status = FinishStatus(FinishStatus.NO_FINISH)
    request.infer_aborted = False
    request.filter_mark = False
    request.wait_pause = False
    request.paused = False
    request.pd_resume_processed_tokens = resume_toks
    if arrival_t is not None:
        request.arrival_monotonic_time = arrival_t
    request.shm_req = SimpleNamespace(
        input_len=input_len,
        shm_prompt_ids=SimpleNamespace(arr=[0] * min(input_len, 16)),
        group_req_id=req_id,
        sample_params=SimpleNamespace(high_priority_request=False, infer_high_priority=priority),
    )
    request.get_cur_total_len = lambda: input_len
    return request


def test_sla_srpt_four_tiers_and_anti_starvation(monkeypatch):
    monkeypatch.setattr(g_infer_context, "backend", SimpleNamespace(model=SimpleNamespace(prefill_replay_window=0)))
    monkeypatch.setenv("LIGHTLLM_PREFILL_QUEUE_STRATEGY", "sla_srpt")
    backend = ModeBackend.__new__(ModeBackend)
    backend.args = SimpleNamespace(prefill_queue_strategy="hrrn_resume", batch_max_tokens=8192, chunked_prefill_size=8192)
    backend.batch_max_tokens = 8192
    backend.processed_prefill_tokens = 0
    policy = create_prefill_queue_strategy(backend)
    assert isinstance(policy, SLASRPTPrefillStrategy)
    assert "sla_srpt" in ENV_PREFILL_QUEUE_STRATEGIES

    # Also check adaptive_sla_srpt env selection & calibrated quad default = 0.10.
    monkeypatch.setenv("LIGHTLLM_PREFILL_QUEUE_STRATEGY", "adaptive_sla_srpt")
    adaptive_policy = create_prefill_queue_strategy(backend)
    assert isinstance(adaptive_policy, AdaptiveSLASRPTPrefillStrategy)
    assert adaptive_policy.use_adaptive_chunk_budget is True
    assert adaptive_policy.chunk_planner.config.quad_cost_per_100k == 0.10

    now = 200.0
    # High-priority req (-1)
    hp = _make_infer_req(1, 50_000, priority=-1, arrival_t=199.0)
    # Tier 3 infeasible monster (600K cold, est_rem > 40s > 30s L budget, wait=10s -> wait+est_rem < 80s)
    monster_infeasible = _make_infer_req(2, 600_000, arrival_t=190.0)
    # Tier 2 feasible S (4K, fresh -> slack ~ 4.3s >= 1.5s) and feasible M (40K, fresh -> slack ~ 6.7s >= 2.5s)
    feas_m = _make_infer_req(3, 40_000, arrival_t=200.0)
    feas_s = _make_infer_req(4, 4_000, arrival_t=200.0)
    # Tier 1 salvageable urgent S (6K, waited 3.5s -> slack ~ 0.66s in [0, 1.5))
    urgent_s = _make_infer_req(5, 6_000, arrival_t=196.5)
    # Tier 0 hard-deadline monster (700K, waited 50s -> wait + est_rem > 100s >= 80s!)
    hard_monster = _make_infer_req(6, 700_000, arrival_t=150.0)

    # First call: processed=0 >= next_hard_deadline_tokens(0) -> Tier 0 promotes hard_monster right after hp!
    order1 = policy.reorder_prefill([monster_infeasible, feas_m, feas_s, urgent_s, hard_monster, hp], now_s=now)
    assert [r.req_id for r in order1] == [1, 6, 5, 4, 3, 2]

    # If hard_monster was skipped (cur_kv_len did NOT advance, e.g. Encoder-Only step), cooldown is NOT charged!
    backend.processed_prefill_tokens = 8192
    order1_retry = policy.reorder_prefill([monster_infeasible, feas_m, feas_s, urgent_s, hard_monster, hp], now_s=now)
    assert [r.req_id for r in order1_retry] == [1, 6, 5, 4, 3, 2]

    # Once hard_monster actually advances cur_kv_len (+8192), cooldown engages for 2 batches -> Tier 1 urgent_s leads!
    hard_monster.cur_kv_len = 8192
    backend.processed_prefill_tokens = 16384
    order2 = policy.reorder_prefill([monster_infeasible, feas_m, feas_s, urgent_s, hard_monster, hp], now_s=now)
    assert [r.req_id for r in order2] == [1, 5, 4, 3, 2, 6]

    # After 2 more batches (processed=32768): Tier 0 fires again -> guarantees bounded max_TTFT (<120s vs 180s timeout)!
    backend.processed_prefill_tokens = 32768
    order3 = policy.reorder_prefill([monster_infeasible, feas_m, feas_s, urgent_s, hard_monster, hp], now_s=now)
    assert [r.req_id for r in order3] == [1, 6, 5, 4, 3, 2]

    # Verify router_arrival_time in shm_req is honored across router late-binding wait.
    held_req = _make_infer_req(99, 6_000, arrival_t=None)
    held_req.shm_req.router_arrival_time = 196.2
    fresh_req = _make_infer_req(100, 2_000, arrival_t=None)
    fresh_req.shm_req.router_arrival_time = 200.0
    order4 = policy.reorder_prefill([fresh_req, held_req], now_s=200.0)
    assert order4[0].req_id == 99  # held_req is Tier 1 urgent (waited 3.8s), beats fresh_req (Tier 2)!

    # Verify _sync_tp_now resolves real DistributeGroupManager.groups[0].device_group when dp_world_size > 1!
    from lightllm.distributed.communication_op import DistributeGroupManager

    fake_dgm = DistributeGroupManager()
    sentinel_pg = object()
    fake_dgm.groups.append(SimpleNamespace(device_group=sentinel_pg))
    backend.dp_world_size = 2
    synced_groups = []

    def _fake_all_reduce(tensor, op=None, group=None):
        synced_groups.append(group)
        tensor.fill_(555.25)

    with (
        patch("lightllm.distributed.communication_op.dist_group_manager", fake_dgm),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_backend", return_value="gloo"),
        patch("torch.distributed.all_reduce", side_effect=_fake_all_reduce),
    ):
        assert policy._sync_tp_now(123.0) == 555.25
    assert synced_groups == [sentinel_pg]


def test_dp_late_binding_work_stealing_and_oversized_progress(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_DP_LATE_BINDING", "1")
    monkeypatch.setenv("LIGHTLLM_DP_LATE_BINDING_TOKEN_MULT", "2.0")
    monkeypatch.delenv("LIGHTLLM_DP_TIERED_IDLE_SHORT_BORROW", raising=False)

    args = SimpleNamespace(
        dp_balancer="tiered_cache_aware",
        run_mode="prefill",
        disable_dynamic_prompt_cache=False,
        chunked_prefill_size=8192,
        batch_max_tokens=8192,
        max_total_token_num=4_000_000,
        running_max_req_size=64,
        router_token_ratio=0.9,
        enable_cpu_cache=False,
        prefill_queue_strategy="hrrn_resume",
        diverse_mode=False,
        enable_dp_prompt_cache_fetch=False,
    )
    released = []
    router = SimpleNamespace(
        is_multinode_tp=False,
        max_total_token_num=4_000_000,
        get_used_tokens=lambda _dp: 0,
        router_statics=SimpleNamespace(ema_req_out_len=1.0),
        shared_token_load=SimpleNamespace(
            set_estimated_peak_token_count=lambda *a: None,
            set_dynamic_max_load=lambda *a: None,
        ),
        shm_req_manager=SimpleNamespace(put_back_req_obj=lambda r: released.append(r.request_id)),
    )
    with patch("lightllm.server.router.req_queue.base_queue.get_running_max_req_size_per_dp", return_value=64):
        dp_q = DpQueue(args, router, PDPrefillQueue, dp_size_in_node=4)

    assert dp_q.late_binding_enabled is True
    assert dp_q.late_binding_token_cap == 16_384

    # Enqueue 5 oversized 200K requests (ranks 1..3 are non-reserved; rank 0 is short-reserved).
    long_reqs = [_make_router_req(f"L{i}", 200_000) for i in range(5)]
    for r in long_reqs:
        dp_q.extend([r])
    assert dp_q.get_wait_req_num() == 5

    # First tick: 3 non-reserved ranks each admit 1 oversized 200K req (progress exception);
    # remaining 2 stay UNBOUND in reqs_waiting_for_dp_index for work-stealing!
    batch1 = dp_q.generate_new_batch(None)
    assert batch1 is not None and len(batch1.reqs) == 3
    assert len(dp_q.reqs_waiting_for_dp_index) == 2
    assert dp_q.get_wait_req_num() == 2

    # Short request arriving while L3/L4 are held binds immediately to idle Rank 0!
    short_r = _make_router_req("S0", 2_000)
    dp_q.extend([short_r])
    batch2 = dp_q.generate_new_batch(batch1)
    assert batch2 is not None and [r.request_id for r in batch2.reqs] == ["S0"]
    assert short_r.sample_params.suggested_dp_index == 0
    assert len(dp_q.reqs_waiting_for_dp_index) == 2

    # Abort one held unbound req -> cleaned up without assertion error!
    dp_q.release_aborted_req(long_reqs[4])
    assert "L4" in released
    assert len(dp_q.reqs_waiting_for_dp_index) == 1

    # When rank 2 finishes its 200K req, rank 2 immediately steals L3!
    batch_after_r2_done = Batch(2, [r for r in batch1.reqs if r.sample_params.suggested_dp_index != 2], dp_size_in_node=4)
    batch3 = dp_q.generate_new_batch(batch_after_r2_done)
    assert batch3 is not None and [r.request_id for r in batch3.reqs] == ["L3"]
    assert long_reqs[3].sample_params.suggested_dp_index == 2

    # Partial abort of slave inside a 3-req group keeps master + surviving slave together in ONE group!
    g0 = _make_router_req("G0", 200_000, aborted=False)
    g1 = _make_router_req("G1", 200_000, aborted=True)
    g2 = _make_router_req("G2", 200_000, aborted=False)
    dp_q.reqs_waiting_for_dp_index = [[g0, g1, g2]]
    with patch("lightllm.server.router.req_queue.dp_base_queue.time.sleep"):
        dp_q._filter_aborted_unbound_groups()
    assert "G1" in released
    assert dp_q.reqs_waiting_for_dp_index == [[g0, g2]]

    # Partial abort of MASTER (grp[0]) drops the entire group so slaves are NEVER orphaned!
    m0 = _make_router_req("M0", 200_000, aborted=True)
    m1 = _make_router_req("M1", 200_000, aborted=False)
    dp_q.reqs_waiting_for_dp_index = [[m0, m1]]
    with patch("lightllm.server.router.req_queue.dp_base_queue.time.sleep"):
        dp_q._filter_aborted_unbound_groups()
    assert "M0" in released and "M1" in released
    assert dp_q.reqs_waiting_for_dp_index == []

    # With idle short borrow enabled + a short req queued AFTER a long req, the long req must NOT steal Rank 0!
    monkeypatch.setenv("LIGHTLLM_DP_TIERED_IDLE_SHORT_BORROW", "1")
    with patch("lightllm.server.router.req_queue.base_queue.get_running_max_req_size_per_dp", return_value=64):
        dp_q_b = DpQueue(args, router, PDPrefillQueue, dp_size_in_node=4)
    sat_batch = Batch(
        3,
        [_make_router_req(f"sat{dp}", 20_000, dp=dp) for dp in (1, 2, 3)],
        dp_size_in_node=4,
    )
    long_first = _make_router_req("LF", 128_000)
    short_second = _make_router_req("SS", 2_000)
    dp_q_b.extend([long_first])
    dp_q_b.extend([short_second])
    batch_b = dp_q_b.generate_new_batch(sat_batch)
    # Short req MUST claim Rank 0 (extra_pending_short_groups prevents long_first from stealing Rank 0!).
    assert short_second.sample_params.suggested_dp_index == 0
    assert batch_b is not None and "SS" in [r.request_id for r in batch_b.reqs]

    # When Rank 0 is ALREADY full for the next chunk step (next_step_runnable[0] == 8192) and Ranks 1..3 are over cap,
    # a cold long req MUST NOT be forced onto Rank 0!
    r0_full = _make_router_req("R0F", 8192, dp=0)
    sat_batch_r0_full = Batch(4, list(sat_batch.reqs) + [r0_full], dp_size_in_node=4)
    long_wait = _make_router_req("LW", 128_000)
    dp_q_b.reqs_waiting_for_dp_index = [[long_wait]]
    batch_none = dp_q_b.generate_new_batch(sat_batch_r0_full)
    assert batch_none is None
    assert long_wait.sample_params.suggested_dp_index == -1
    assert dp_q_b.reqs_waiting_for_dp_index == [[long_wait]]

    # PDPrefillQueue never splits a multi-request group mid-group under late-binding cap!
    pd_q = dp_q_b.inner_queues[1]
    grp_master = _make_router_req("GM", 20_000, dp=1)
    grp_slave = _make_router_req("GS", 20_000, dp=1)
    grp_master.group_req_id = 777
    grp_slave.group_req_id = 777
    other_req = _make_router_req("OT", 2_000, dp=1)
    other_req.group_req_id = 888
    pd_q.waiting_req_list = [grp_master, grp_slave, other_req]
    admitted_grp = pd_q.generate_new_batch(None)
    assert admitted_grp is not None
    assert [r.request_id for r in admitted_grp.reqs] == ["GM", "GS"]
    assert [r.request_id for r in pd_q.waiting_req_list] == ["OT"]


# ============================================================================
# 5. Deliverable 5: SWA M2 (1L Scratch + mtp_step=0 Ring) & K1/K3 Fast Paths
# ============================================================================


def test_swa_1l_scratch_lazy_staging_and_decoder_state_copy(monkeypatch):
    cfg = FP8E8M0SlidingWindowConfig(
        logical_layer_ids=tuple(range(4)),
        window_size=128,
        kv_dim=512,
        rope_dim=64,
        page_token_size=128,
    )
    model = SimpleNamespace(
        batch_max_tokens=256,
        max_req_num=4,
        tp_world_size_=1,
        att_state_role="test_1l",
        args=SimpleNamespace(run_mode="prefill", enable_prefill_microbatch_overlap=False),
    )

    # Patch workspace allocator to CPU for CPU-only testing.
    def _fake_ws(key_name, workspace_size, dtype):
        return torch.zeros(workspace_size, dtype=dtype)

    monkeypatch.setattr(flashmla_mod.DeepseekV4FlashMlaFp8SparseAttBackend, "get_gpu_workspace_buffer", staticmethod(_fake_ws))

    # Default OFF -> 4 layers allocated.
    monkeypatch.delenv("LIGHTLLM_PREFILL_SWA_1L_SCRATCH", raising=False)
    ws_4l, _ = flashmla_mod.DeepseekV4FlashMlaFp8SparseAttBackend.get_swa_prefill_workspace(model, cfg)
    assert ws_4l.shape[0] == 4

    # Opt-in ON -> 1 layer allocated (reclaims 3/4 = 75%; 39/40 = 97.5% on 40L V4.1)!
    monkeypatch.setenv("LIGHTLLM_PREFILL_SWA_1L_SCRATCH", "1")
    ws_1l, cap = flashmla_mod.DeepseekV4FlashMlaFp8SparseAttBackend.get_swa_prefill_workspace(model, cfg)
    assert ws_1l.shape[0] == 1 and cap > 0

    # Prefill CUDA graph enabled -> MUST reject 1L scratch and keep full 4 layers!
    cg_model = SimpleNamespace(
        batch_max_tokens=256,
        max_req_num=4,
        tp_world_size_=1,
        att_state_role="test_1l_cg",
        args=SimpleNamespace(run_mode="prefill", enable_prefill_microbatch_overlap=False, enable_prefill_cudagraph=True),
    )
    ws_cg, _ = flashmla_mod.DeepseekV4FlashMlaFp8SparseAttBackend.get_swa_prefill_workspace(cg_model, cfg)
    assert ws_cg.shape[0] == 4

    # Verify lazy staging copies each layer ONCE on first access and survives decoder_state shallow copy.
    staged_calls = []
    monkeypatch.setattr(
        "lightllm.models.deepseek_v4.triton_kernel.swa_cache.prepare_swa_prefill_workspace_offsets",
        lambda **kw: None,
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v4.triton_kernel.swa_cache.copy_swa_prefix_layer_to_workspace",
        lambda **kw: staged_calls.append(kw["storage_layer"]),
    )
    backend = flashmla_mod.DeepseekV4FlashMlaFp8SparseAttBackend.__new__(
        flashmla_mod.DeepseekV4FlashMlaFp8SparseAttBackend
    )
    backend.model = model
    backend.layer_compress_ratios = {i: 0 for i in range(4)}

    swa_state = FP8E8M0SlidingWindowState(config=cfg, request_capacity=4, mtp_step=0, device="cpu")
    pstate = flashmla_mod._PrefillAttState(backend=backend)
    infer_state = SimpleNamespace(
        is_prefill=True,
        decoder_is_dummy=False,
        swa_state=swa_state,
        prefill_att_state=pstate,
        b_req_idx=torch.tensor([0], dtype=torch.int32),
        b_ready_cache_len=torch.tensor([128], dtype=torch.int32),
        b_seq_len=torch.tensor([256], dtype=torch.int32),
        microbatch_index=0,
    )
    pstate.prepare_swa_workspace(infer_state)
    assert staged_calls == []

    # Layer 0 accessed twice (_norm_rope_and_cache_kv + _context_attention_kernel) -> staged ONCE!
    backend.get_att_input_params(infer_state, 0)
    backend.get_att_input_params(infer_state, 0)
    assert staged_calls == [0]

    # Layer 1 -> staged ONCE!
    backend.get_att_input_params(infer_state, 1)
    assert staged_calls == [0, 1]

    # Shallow copy for YoCo decoder_state (layers 2..3) -> stages layer 2 ONCE!
    dec_state = copy.copy(infer_state)
    dec_state.prefill_att_state = copy.copy(pstate)
    backend.get_att_input_params(dec_state, 2)
    backend.get_att_input_params(dec_state, 2)
    assert staged_calls == [0, 1, 2]

    # Parent state with decoder_is_dummy=True (real encoder on mixed DP step!) MUST still stage prefix!
    mixed_parent = copy.copy(infer_state)
    mixed_parent.decoder_is_dummy = True
    mixed_parent.dsv4_swa_runtime_write_slots = torch.zeros((4,), dtype=torch.int32)
    mixed_parent.prefill_att_state = copy.copy(pstate)
    mixed_parent.prefill_att_state._lazy_staged_layer = None
    backend.get_att_input_params(mixed_parent, 0)
    assert staged_calls == [0, 1, 2, 0]

    # Shallow-copied 1-row HOLD dummy decoder child (dsv4_swa_runtime_write_slots=None) skips prefix copy!
    dummy_state = copy.copy(infer_state)
    dummy_state.decoder_is_dummy = True
    dummy_state.dsv4_swa_runtime_write_slots = None
    dummy_state.prefill_att_state = copy.copy(pstate)
    backend.get_att_input_params(dummy_state, 3)
    assert staged_calls == [0, 1, 2, 0]


def test_swa_ring_mtp_zero_and_k1_k3_fast_paths(monkeypatch):
    cfg = FP8E8M0SlidingWindowConfig(
        logical_layer_ids=tuple(range(40)),
        window_size=128,
        kv_dim=512,
        rope_dim=64,
        page_token_size=128,
        checkpoint_layer_count=20,
    )
    # M2: mtp_step=0 ring on dedicated Prefill halves swa_capacity_tokens 256 -> 128!
    monkeypatch.setenv("LIGHTLLM_PREFILL_SWA_RING_MTP_ZERO", "1")
    monkeypatch.setattr(
        "lightllm.common.attention_state.bounded_att.sliding_window.fp8_e8m0_swa_state.get_env_start_args",
        lambda: SimpleNamespace(run_mode="prefill"),
    )
    p_state = FP8E8M0SlidingWindowState(config=cfg, request_capacity=4, mtp_step=5, device="cpu")
    assert p_state.mtp_step == 0
    assert p_state.swa_capacity_tokens == 128

    # Decode keeps full mtp_step=5 (256 ring)!
    monkeypatch.setattr(
        "lightllm.common.attention_state.bounded_att.sliding_window.fp8_e8m0_swa_state.get_env_start_args",
        lambda: SimpleNamespace(run_mode="decode"),
    )
    d_state = FP8E8M0SlidingWindowState(config=cfg, request_capacity=4, mtp_step=5, device="cpu")
    assert d_state.mtp_step == 5
    assert d_state.swa_capacity_tokens == 256

    # K1: CPU copy_big_pages_from_dp (zero GPU Triton launch) + skip remote small/big pin reg.
    monkeypatch.delenv("LIGHTLLM_DP_CPU_COPY_BIG_PAGES", raising=False)
    monkeypatch.delenv("LIGHTLLM_DP_SKIP_REMOTE_SMALL_PAGES_REG", raising=False)
    monkeypatch.setattr(
        "lightllm.common.attention_state.bounded_att.utils.get_env_start_args",
        lambda: SimpleNamespace(enable_dp_prompt_cache_fetch=False),
    )
    p_state.initialize_page_pools(big_page_capacity=4, small_page_capacity=4, device="cpu", pin_memory=False)
    p_remote = FP8E8M0SlidingWindowState(config=cfg, request_capacity=4, mtp_step=0, device="cpu")
    p_remote.initialize_page_pools(big_page_capacity=4, small_page_capacity=4, device="cpu", pin_memory=False)
    p_remote.big_pages_pool.buffer[2].fill_(77)
    p_remote.big_pages_pool.buffer[3].fill_(99)

    with patch(
        "lightllm.common.attention_state.bounded_att.sliding_window.fp8_e8m0_swa_state.copy_bounded_att_tensors",
        side_effect=AssertionError("CPU big-page copy must not launch GPU kernel"),
    ):
        p_state.copy_big_pages_from_dp([2, 3], [0, 1], p_remote)
    assert torch.equal(p_state.big_pages_pool.buffer[0], p_remote.big_pages_pool.buffer[2])
    assert torch.equal(p_state.big_pages_pool.buffer[1], p_remote.big_pages_pool.buffer[3])

    # Verify WindowCompressorState CPU big-page copy too (window_size > compress_stride -> non-empty overlap).
    comp_cfg = WindowCompressorStateConfig(
        logical_layer_ids=(2, 8, 14),
        window_size=8,
        compress_stride=4,
        candidate_dim=16,
        dtype=torch.float32,
    )
    c_local = WindowCompressorState(config=comp_cfg, request_capacity=4, mtp_step=0, device="cpu")
    c_remote = WindowCompressorState(config=comp_cfg, request_capacity=4, mtp_step=0, device="cpu")
    c_local.initialize_page_pools(big_page_capacity=2, small_page_capacity=2, device="cpu", pin_memory=False)
    c_remote.initialize_page_pools(big_page_capacity=2, small_page_capacity=2, device="cpu", pin_memory=False)
    c_remote.big_pages_pool.buffer[1].fill_(42)
    with patch(
        "lightllm.common.attention_state.bounded_att.window_compressor.window_compressor_state.copy_bounded_att_tensors",
        side_effect=AssertionError("CPU compressor big-page copy must not launch GPU kernel"),
    ):
        c_local.copy_big_pages_from_dp([1], [0], c_remote)
    assert torch.equal(c_local.big_pages_pool.buffer[0], c_remote.big_pages_pool.buffer[1])

    # DPSharedOperator skips remote small_pages_pool & CPU-copied big_pages_pool pin registration!
    reg_calls = []
    p_state.big_pages_pool.register_pin_memory = lambda: reg_calls.append("big")
    p_state.small_pages_pool.register_pin_memory = lambda: reg_calls.append("small")
    fake_mgr = SimpleNamespace(get_bounded_attention_states=lambda: [p_state])
    DPSharedOperator(fake_mgr).register_page_pools_pin_memory()
    assert reg_calls == []

    # K3a: copy_runtime_state_from_dp copies only effective_checkpoint_layer_count (20L instead of 40L)!
    copied_shapes = []
    with patch(
        "lightllm.common.attention_state.bounded_att.sliding_window.fp8_e8m0_swa_state.copy_bounded_att_tensors",
        side_effect=lambda copies: copied_shapes.extend([s.shape for s, _ in copies]),
    ):
        p_state.copy_runtime_state_from_dp([1], [2], p_remote)
    assert copied_shapes == [(20, 128, p_state.swa_buffer.shape[-1])]

    # K3b: uint64 _copy_swa_window selects ELEM_BYTES=8 on aligned Step927 V4.1 layout!
    launched_swa = []

    class _FakeSwaKernel:
        def __getitem__(self, grid):
            def _launch(**kw):
                launched_swa.append(kw)

            return _launch

    monkeypatch.setattr(swa_transfer_mod, "_copy_swa_window", _FakeSwaKernel())
    ext = torch.zeros((20, 128, cfg.kv_bytes), dtype=torch.uint8)
    swa_transfer_mod.copy_swa_window(p_state.swa_buffer[:20, 0], ext, state_token_len=200, config=cfg, write=True)
    assert launched_swa[-1]["ELEM_BYTES"] == 8
    assert launched_swa[-1]["KV_UNITS"] == cfg.kv_bytes // 8
    assert launched_swa[-1]["KV_DATA_UNITS"] == cfg.kv_data_bytes // 8

    # K3c: transfer_packed_pages uses scalar single_page_id without allocating pinned page_ids tensor!
    launched_packed = []

    class _FakePackedKernel:
        def __getitem__(self, grid):
            def _launch(**kw):
                launched_packed.append(kw)

            return _launch

    monkeypatch.setattr(packed_transfer_mod, "_copy_packed_pages", _FakePackedKernel())
    kv = MagicMock(spec=torch.Tensor)
    kv.is_cuda = True
    kv.dtype = torch.uint8
    kv.element_size.return_value = 1
    kv.shape = (2, 16, 1, 64)
    kv.stride.return_value = (1024, 64, 64, 1)
    kv.__getitem__.return_value = kv

    tok_ids = MagicMock(spec=torch.Tensor)
    tok_ids.is_cuda = True
    tok_ids.numel.return_value = 4
    tok_ids.stride.return_value = 1

    page_bufs = torch.zeros((4, 2 * 8 * 1 * 64), dtype=torch.uint8)
    page_bufs_mock = MagicMock(wraps=page_bufs)
    page_bufs_mock.device = SimpleNamespace(type="cuda")
    page_bufs_mock.ndim = 2
    page_bufs_mock.shape = page_bufs.shape
    page_bufs_mock.view.return_value = page_bufs

    layout = StateTransferLayout(
        state_name="packed_mla",
        byte_start=0,
        byte_end=2 * 8 * 1 * 64,
        tokens_per_page=8,
        regions=(
            TransferRegion(
                field="kv",
                byte_start=0,
                byte_end=2 * 8 * 1 * 64,
                dtype=torch.uint8,
                axes=("layer", "token", "head", "dim"),
                shape=(2, 8, 1, 64),
                axis_mappings=(),
                write_enabled=True,
            ),
        ),
    )
    with (
        patch.object(
            packed_transfer_mod,
            "merge_contiguous_tail_dims",
            side_effect=lambda copies, **kw: copies,
        ),
        patch.object(
            packed_transfer_mod,
            "view_max_copy_dtype",
            side_effect=lambda copies: copies,
        ),
        patch.object(
            packed_transfer_mod.torch,
            "tensor",
            side_effect=AssertionError("single-page PD transfer must not allocate pinned page_ids"),
        ),
    ):
        packed_transfer_mod.transfer_packed_pages(
            kv_storage=kv,
            token_indices=tok_ids,
            page_buffers=page_bufs_mock,
            page_indices=[3],
            layout=layout,
            write=True,
        )
    assert len(launched_packed) == 1
    assert launched_packed[0]["SINGLE_PAGE"] is True
    assert launched_packed[0]["single_page_id"] == 3
