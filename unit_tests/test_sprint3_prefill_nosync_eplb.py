"""Sprint 3 tests for Zero-Sync Prefill DeepEP Dispatch and Static Full-Permutation R=0 Prefill EPLB."""

from __future__ import annotations

import json
import os
import socket
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.expert_parallel_state import (
    disable_eplb_model_init,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight import (
    FusedMoeWeight,
    STATIC_PREFILL_EPLB_ENV,
    get_prefill_static_eplb_path,
    is_prefill_static_eplb_enabled,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.static_decode_eplb import (
    PLACEMENT_MODE_FULL_PERMUTATION,
    PLACEMENT_MODE_REDUNDANT_ONLY,
    STATIC_DECODE_EPLB_ENV,
    _load_static_decode_eplb_cached,
    plan_static_decode_eplb_placement,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_build_chunk_psum_ends,
    ep_compact_metadata,
    ep_copy_chunk_sf_async,
    ep_gather_chunk,
    ep_gather_chunk_async,
    ep_silu_and_mul_psum_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
    deepgemm as dg_mod,
    prefill_decode_sync as pds_mod,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_quant_fp8,
)
from lightllm.server.router.model_infer.mode_backend.eplb_manager import EPLBManager
from lightllm.utils.device_utils import is_sm90_gpu


HAS_SM90_DEEPGEMM = (
    torch.cuda.is_available()
    and is_sm90_gpu()
    and pds_mod._deepgemm_supports_psum_layout()
)


def _has_deepep() -> bool:
    try:
        import deep_ep  # noqa: F401

        return True
    except Exception:
        return False


HAS_DEEPEP_2GPU = HAS_SM90_DEEPGEMM and torch.cuda.device_count() >= 2 and _has_deepep()


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _build_psum_ends(counts: list[int], alignment: int = 128) -> tuple[list[int], int]:
    ends = []
    offset = 0
    for c in counts:
        ends.append(offset + c)
        offset += _align_up(c, alignment)
    return ends, offset


def _make_args(**overrides):
    defaults = dict(
        run_mode="prefill",
        enable_ep_moe=True,
        enable_prefill_eplb=False,
        eplb_num_redundant_experts_per_rank=2,
        ep_moe_backend="deepep_v2_humming",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
        enable_prefill_decode_mixed=False,
        batch_max_tokens=1024,
        dp=8,
        tp=1,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_fused_moe_shell(
    *,
    layer_num: int = 0,
    n_routed_experts: int = 384,
    global_rank: int = 0,
    global_world_size: int = 8,
    enable_ep_moe: bool = True,
) -> FusedMoeWeight:
    obj = FusedMoeWeight.__new__(FusedMoeWeight)
    obj.layer_num_ = layer_num
    obj.n_routed_experts = n_routed_experts
    obj.num_fused_shared_experts = 0
    obj.global_rank_ = global_rank
    obj.global_world_size = global_world_size
    obj.enable_ep_moe = enable_ep_moe
    obj.moe_intermediate_size = 2304
    obj.tp_rank_ = 0
    obj.tp_world_size_ = 1
    obj.quant_method = SimpleNamespace(method_name="fp8w8a8-moe-1x32-pow2tile-b128")
    return obj


# =====================================================================
# 1. Kernel-level H200 GPU parity & boundary tests
# =====================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ep_build_chunk_psum_ends_boundaries_and_tail():
    device = torch.device("cuda")
    alignment = 128
    # Mix empty leading/middle/trailing experts, {0, 1, 127, 128, 129}, and a chunk-crossing expert.
    counts = [0, 1, 127, 128, 129, 0, 65000, 0, 500, 0]
    ends_list, total_aligned = _build_psum_ends(counts, alignment=alignment)
    all_capacity_rows = 143360  # 65536 + 65536 + 12288 tail
    assert total_aligned <= all_capacity_rows
    expert_ends = torch.tensor(ends_list, dtype=torch.int32, device=device)

    chunk_ends = ep_build_chunk_psum_ends(expert_ends, 65536, all_capacity_rows)
    assert tuple(chunk_ends.shape) == (3, len(counts))
    for idx, (cs, cr) in enumerate([(0, 65536), (65536, 65536), (131072, 12288)]):
        ref = (expert_ends - cs).clamp(0, cr).to(torch.int32)
        assert torch.equal(chunk_ends[idx], ref)

    # All-zero expert ends (empty rank).
    zeros = torch.zeros(48, dtype=torch.int32, device=device)
    z_out = ep_build_chunk_psum_ends(zeros, 65536, all_capacity_rows)
    assert torch.equal(z_out, torch.zeros((3, 48), dtype=torch.int32, device=device))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "alpha,limit,clamp_up_add_one,use_ue8m0",
    [
        (1.0, 7.0, False, True),  # Step927 production setting
        (None, None, True, True),  # Unclamped SwiGLU + UE8M0
        (1.0, 10.0, False, False),  # Clamped SwiGLU + FP32 scale
    ],
)
def test_ep_silu_and_mul_psum_quant_fp8_bit_exact_parity(alpha, limit, clamp_up_add_one, use_ue8m0):
    device = torch.device("cuda")
    torch.manual_seed(42)
    alignment = 128
    inter_size = 2304
    group_size = 128
    counts = [0, 1, 127, 128, 129, 0, 255, 17, 0]
    ends_list, total_aligned = _build_psum_ends(counts, alignment=alignment)
    chunk_rows = total_aligned + 256  # extra trailing unused capacity
    expert_ends = torch.tensor(ends_list, dtype=torch.int32, device=device)

    inp = torch.randn((chunk_rows, inter_size * 2), device=device, dtype=torch.bfloat16) * 3.0
    # Inject exact edge cases: zeros, clamp boundaries, huge values.
    inp[0] = 0.0
    inp[128, :inter_size] = 7.0
    inp[128, inter_size:] = -7.0
    inp[129, :inter_size] = 100.0
    inp[129, inter_size:] = -100.0

    ref_q, ref_s = silu_and_mul_quant_fp8(
        inp,
        group_size=group_size,
        dtype=torch.float8_e4m3fn,
        limit=limit,
        alpha=alpha,
        use_ue8m0_scales=use_ue8m0,
    )

    # Pre-poison output buffers with NaN/non-zero bytes to prove valid rows & alignment tails are overwritten.
    out_q = torch.full((chunk_rows, inter_size), 1.5, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    aligned_m = _align_up(chunk_rows, 4)
    out_s = torch.full((inter_size // group_size, aligned_m), float("nan"), device=device, dtype=torch.float32).T[
        :chunk_rows
    ]
    total_end = expert_ends[-1:]

    ep_silu_and_mul_psum_quant_fp8(
        input=inp,
        output=out_q,
        output_scale=out_s,
        expert_ends=expert_ends,
        expert_alignment=alignment,
        group_size=group_size,
        total_expanded_end=total_end,
        chunk_start=0,
        skip_if_empty=False,
        alpha=alpha,
        limit=limit,
        clamp_up_add_one=clamp_up_add_one,
        use_ue8m0_scales=use_ue8m0,
    )

    # Verify bit-exact match on every valid row and clean zeroing on alignment gaps.
    offset = 0
    for c in counts:
        if c > 0:
            assert torch.equal(
                out_q[offset : offset + c].view(torch.uint8),
                ref_q[offset : offset + c].view(torch.uint8),
            )
            assert torch.equal(
                out_s[offset : offset + c].contiguous().view(torch.int32),
                ref_s[offset : offset + c].contiguous().view(torch.int32),
            )
            aligned_c = _align_up(c, alignment)
            if aligned_c > c:
                assert torch.equal(
                    out_q[offset + c : offset + aligned_c].view(torch.uint8),
                    torch.zeros((aligned_c - c, inter_size), dtype=torch.uint8, device=device),
                )
                assert torch.equal(
                    out_s[offset + c : offset + aligned_c],
                    torch.zeros((aligned_c - c, inter_size // group_size), dtype=torch.float32, device=device),
                )
        offset += _align_up(c, alignment)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ep_gather_chunk_async_poisoned_tails_late_chunks_and_empty_rank():
    device = torch.device("cuda")
    torch.manual_seed(7)
    hidden = 5120
    topk = 6
    max_recv_tokens = 256
    num_valid = 80
    chunk_rows = 256
    total_expanded_cap = 768  # 3 chunks: [0,256), [256,512), [512,768)

    full_chunk = torch.randn((total_expanded_cap, hidden), device=device, dtype=torch.bfloat16)
    weights = torch.rand((total_expanded_cap,), device=device, dtype=torch.float32)

    # Construct valid metadata with:
    # - token 0: only has slots in chunk 2 (no chunk 0 contribution!)
    # - token 1: slots spanning chunks 0, 1, 2
    # - token 2: all -1 slots (zero contributions)
    # - remaining valid tokens: random slots across chunks 0..2
    meta = torch.full((max_recv_tokens, topk + 2), -1, dtype=torch.int32, device=device)
    for t in range(num_valid):
        meta[t, 0] = t * 3 + 11
        meta[t, 1] = t % 8
    meta[0, 2] = 520
    meta[0, 3] = 600
    meta[1, 2] = 10
    meta[1, 3] = 300
    meta[1, 4] = 550
    for t in range(3, num_valid):
        meta[t, 2:] = torch.randint(-1, 640, (topk,), dtype=torch.int32, device=device)

    # Poison tail metadata >= num_valid with dangerous OOB slot indices that would crash if ever read!
    meta[num_valid:, 0] = 999999
    meta[num_valid:, 1] = 888888
    meta[num_valid:, 2:] = 99999999

    # Reference using sync ep_gather_chunk + ep_compact_metadata on exact valid slice [:num_valid]
    ref_meta = meta[:num_valid].clone()
    ref_out = torch.empty((num_valid, hidden), device=device, dtype=torch.bfloat16)
    for idx, cs in enumerate(range(0, total_expanded_cap, chunk_rows)):
        ep_gather_chunk(
            full_chunk[cs : cs + chunk_rows],
            cs,
            weights,
            ref_meta,
            ref_out,
            init_output=(idx == 0),
        )
    ep_compact_metadata(ref_meta)

    # Async path with pre-poisoned dense_output & compact_metadata
    async_out = torch.full((max_recv_tokens, hidden), float("nan"), device=device, dtype=torch.bfloat16)
    async_compact = torch.full_like(meta, -777)
    num_valid_gpu = torch.tensor([num_valid], dtype=torch.int32, device=device)
    total_end_gpu = torch.tensor([640], dtype=torch.int32, device=device)

    for idx, cs in enumerate(range(0, total_expanded_cap, chunk_rows)):
        ep_gather_chunk_async(
            chunk=full_chunk[cs : cs + chunk_rows],
            chunk_start=cs,
            weights=weights,
            recv_src_metadata=meta,
            num_valid_recv_tokens=num_valid_gpu,
            total_expanded_end=total_end_gpu,
            output=async_out,
            compact_metadata=async_compact if idx == 0 else None,
            init_output=(idx == 0),
        )

    assert torch.equal(async_out[:num_valid], ref_out)
    assert torch.equal(async_compact[:num_valid], ref_meta)

    # Empty receiver rank (num_valid == 0, total_end == 0): must not crash or touch OOB poison!
    empty_valid = torch.tensor([0], dtype=torch.int32, device=device)
    empty_end = torch.tensor([0], dtype=torch.int32, device=device)
    empty_out = torch.zeros((max_recv_tokens, hidden), device=device, dtype=torch.bfloat16)
    empty_compact = torch.zeros_like(meta)
    for idx, cs in enumerate(range(0, total_expanded_cap, chunk_rows)):
        ep_gather_chunk_async(
            chunk=full_chunk[cs : cs + chunk_rows],
            chunk_start=cs,
            weights=weights,
            recv_src_metadata=meta,
            num_valid_recv_tokens=empty_valid,
            total_expanded_end=empty_end,
            output=empty_out,
            compact_metadata=empty_compact if idx == 0 else None,
            init_output=(idx == 0),
        )
    torch.cuda.synchronize()


@pytest.mark.skipif(not HAS_SM90_DEEPGEMM, reason="SM90 H200 + deep_gemm required")
@pytest.mark.parametrize("scenario", ["tiled_gt_65536", "extreme_single_hot_expert", "empty_rank"])
def test_prefill_async_expanded_moe_forward_sm90_parity(scenario, monkeypatch):
    """Compare _prefill_async_expanded_moe_forward against chunked_expanded_moe_forward on real H200."""
    device = torch.device("cuda")
    torch.manual_seed(123)
    num_local_experts = 48
    hidden = 5120
    inter = 2304
    block_k = 128
    alignment = 128
    topk = 6

    if scenario == "tiled_gt_65536":
        # 48 experts totaling > 65,536 rows so chunks 0, 1, and tail chunk 2 (12,288) are exercised,
        # with an expert crossing 65,536!
        counts = [1450 if i % 4 != 0 else 1501 for i in range(num_local_experts)]
        counts[0] = 0
        counts[-1] = 0
        all_capacity_rows = 143360  # 65536 + 65536 + 12288 tail
    elif scenario == "extreme_single_hot_expert":
        # Extreme skew: 1 expert gets 66,000 rows (>65,536!), 47 experts get 0 rows!
        counts = [0] * num_local_experts
        counts[7] = 66000
        all_capacity_rows = 143360
    else:
        counts = [0] * num_local_experts
        all_capacity_rows = 143360

    ends_list, total_active_aligned = _build_psum_ends(counts, alignment=alignment)
    assert total_active_aligned <= all_capacity_rows

    # Build FP8 activations & weights (keep scale moderate so bf16 GEMM outputs are finite and well-conditioned)
    w1 = (torch.randn((num_local_experts, inter * 2, hidden), device=device, dtype=torch.bfloat16) * 0.05).to(
        torch.float8_e4m3fn
    )
    w1_scale = torch.full(
        (num_local_experts, (inter * 2) // block_k, hidden // block_k), 0.25, device=device, dtype=torch.float32
    )
    w2 = (torch.randn((num_local_experts, hidden, inter), device=device, dtype=torch.bfloat16) * 0.05).to(
        torch.float8_e4m3fn
    )
    w2_scale = torch.full(
        (num_local_experts, hidden // block_k, inter // block_k), 0.25, device=device, dtype=torch.float32
    )

    recv_x_full = torch.zeros((all_capacity_rows, hidden), device=device, dtype=torch.float8_e4m3fn)
    sf_pitch = _align_up(all_capacity_rows, 4)
    recv_sf_full = torch.zeros((hidden // block_k, sf_pitch), device=device, dtype=torch.float32).T[:all_capacity_rows]
    recv_w_full = torch.zeros((all_capacity_rows,), device=device, dtype=torch.float32)

    valid_slots = []
    offset = 0
    for c in counts:
        if c > 0:
            recv_x_full[offset : offset + c] = (
                torch.randn((c, hidden), device=device, dtype=torch.bfloat16) * 0.5
            ).to(torch.float8_e4m3fn)
            recv_sf_full[offset : offset + c] = 0.5
            recv_w_full[offset : offset + c] = torch.rand((c,), device=device, dtype=torch.float32) * 0.5 + 0.1
            valid_slots.extend(range(offset, offset + c))
        offset += _align_up(c, alignment)

    # Pack valid slots into dense tokens (up to topk slots per token)
    max_recv_tokens = max(128, (len(valid_slots) // 2) + 64)
    meta_full = torch.full((max_recv_tokens, topk + 2), -1, dtype=torch.int32, device=device)
    if valid_slots:
        num_valid = min(max_recv_tokens - 16, max(1, (len(valid_slots) + topk - 1) // topk))
        for t in range(num_valid):
            meta_full[t, 0] = t
            meta_full[t, 1] = t % 8
        # Assign slots into valid tokens (wrapping across multiple chunks)
        for idx, slot in enumerate(valid_slots):
            t = idx % num_valid
            k = (idx // num_valid) % topk
            meta_full[t, 2 + k] = slot
    else:
        num_valid = 0

    # Poison tail metadata >= num_valid
    meta_full[num_valid:, 2:] = 99999999

    expert_ends = torch.tensor(ends_list, dtype=torch.int32, device=device)
    num_valid_gpu = torch.tensor([num_valid], dtype=torch.int32, device=device)
    expected_m = max(1, total_active_aligned // num_local_experts)

    monkeypatch.setenv("LIGHTLLM_B128_PSUM_MAX_CHUNK_ROWS", "65536")
    async_out, async_compact = pds_mod._prefill_async_expanded_moe_forward(
        recv_x=(recv_x_full, recv_sf_full),
        recv_topk_weights=recv_w_full,
        recv_src_metadata=meta_full,
        expert_ends=expert_ends,
        num_valid_recv_tokens=num_valid_gpu,
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        block_size_k=block_k,
        hidden_dtype=torch.bfloat16,
        alignment=alignment,
        expected_m_base=expected_m,
        alpha=1.0,
        limit=7.0,
        clamp_up_add_one=False,
        use_ue8m0_scales=True,
    )

    if total_active_aligned > 0:
        ref_meta = meta_full[:num_valid].clone()
        ref_sf_pitch = _align_up(total_active_aligned, 4)
        ref_sf = torch.zeros((hidden // block_k, ref_sf_pitch), device=device, dtype=torch.float32).T[
            :total_active_aligned
        ]
        ref_sf.copy_(recv_sf_full[:total_active_aligned])
        ref_out = dg_mod.chunked_expanded_moe_forward(
            num_recv_tokens_per_expert_list=[_align_up(c, alignment) for c in counts],
            num_unaligned_recv_tokens_per_expert=torch.tensor(counts, dtype=torch.int32, device=device),
            recv_x=(recv_x_full[:total_active_aligned], ref_sf),
            recv_topk_weights=recv_w_full[:total_active_aligned],
            recv_src_metadata=ref_meta,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            block_size_k=block_k,
            hidden_dtype=torch.bfloat16,
            alpha=1.0,
            limit=7.0,
            clamp_up_add_one=False,
            expert_ends=expert_ends,
            expert_alignment=alignment,
            use_ue8m0_scales=True,
        )
        assert torch.equal(async_compact[:num_valid], ref_meta)
        # Bit-exact parity with identical chunking & expected_m!
        assert torch.equal(async_out[:num_valid], ref_out), (
            f"max_abs_diff={(async_out[:num_valid] - ref_out).abs().max().item()}"
        )
    else:
        assert async_out.shape == (max_recv_tokens, hidden)
        assert async_compact.shape == meta_full.shape
    torch.cuda.synchronize()


# =====================================================================
# 2. Real Multi-GPU H200 DeepEP ElasticBuffer End-to-End Parity + Zero-Sync
# =====================================================================


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _deepep_e2e_worker(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["EP_DISABLE_GIN"] = "1"
    os.environ["LIGHTLLM_GLOBAL_RANK"] = str(rank)
    os.environ["LIGHTLLM_GLOBAL_WORLD_SIZE"] = str(world_size)
    os.environ["LIGHTLLM_NODE_WORLD_SIZE"] = str(world_size)
    os.environ["LIGHTLLM_CURRENT_RANK_IN_NODE"] = str(rank)
    os.environ["LIGHTLLM_CURRENT_DEVICE_ID"] = str(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    group = dist.new_group(list(range(world_size)))
    dist.barrier(group=group, device_ids=[rank])

    import deep_ep

    num_max_tokens = 1024
    hidden = 5120
    inter = 2304
    num_topk = 6
    num_experts = 96
    num_local = num_experts // world_size
    block_k = 128

    dg_mod.set_mk_alignment_for_contiguous_layout(128)
    buf = deep_ep.ElasticBuffer(
        group,
        num_max_tokens_per_rank=num_max_tokens,
        hidden=hidden,
        num_topk=num_topk,
        use_fp8_dispatch=True,
        allow_multiple_reduction=True,
        explicitly_destroy=True,
    )

    try:
        torch.manual_seed(1000 + rank)
        w1 = (torch.randn((num_local, inter * 2, hidden), device="cuda", dtype=torch.bfloat16) * 0.05).to(
            torch.float8_e4m3fn
        )
        w1_scale = torch.full((num_local, (inter * 2) // block_k, hidden // block_k), 0.25, device="cuda")
        w2 = (torch.randn((num_local, hidden, inter), device="cuda", dtype=torch.bfloat16) * 0.05).to(
            torch.float8_e4m3fn
        )
        w2_scale = torch.full((num_local, hidden // block_k, inter // block_k), 0.25, device="cuda")

        fake_args = _make_args(batch_max_tokens=num_max_tokens)

        cases = [
            # (name, num_tokens, route_mode, with_shared, chunk_limit)
            ("unequal_ranks_no_shared", 256 if rank == 0 else 768, "balanced", False, "65536"),
            ("unequal_ranks_with_shared", 192 if rank == 0 else 640, "balanced", True, "65536"),
            ("empty_rank0_receiver", 128 if rank == 0 else 256, "all_to_rank1", False, "65536"),
            ("multi_chunk_tiled", 512, "balanced", False, "2048"),
        ]

        with (
            patch.object(pds_mod, "get_env_start_args", return_value=fake_args),
            patch.object(pds_mod, "get_deepep_num_max_dispatch_tokens_per_rank_prefill", return_value=num_max_tokens),
            patch.object(pds_mod, "get_ep_num_sms", return_value=16),
        ):
            for name, m_toks, route_mode, with_shared, chunk_limit in cases:
                os.environ["LIGHTLLM_B128_PSUM_MAX_CHUNK_ROWS"] = chunk_limit
                torch.manual_seed(2026 + rank + len(name))
                x = torch.randn((m_toks, hidden), device="cuda", dtype=torch.bfloat16) * 0.5
                if route_mode == "all_to_rank1":
                    # All tokens from BOTH ranks route strictly to rank 1's experts [48..95].
                    topk_idx = torch.stack(
                        [torch.randperm(num_local, device="cuda")[:num_topk] + num_local for _ in range(m_toks)]
                    ).to(torch.int64)
                else:
                    topk_idx = torch.stack(
                        [torch.randperm(num_experts, device="cuda")[:num_topk] for _ in range(m_toks)]
                    ).to(torch.int64)
                topk_w = torch.softmax(torch.randn((m_toks, num_topk), device="cuda"), dim=-1)
                shared_tensor = (
                    torch.randn((m_toks, hidden), device="cuda", dtype=torch.bfloat16) * 0.25 if with_shared else None
                )
                shared_fn = (lambda t=shared_tensor: t.clone()) if with_shared else None

                # Sync reference (do_cpu_sync=True)
                os.environ["LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH"] = "0"
                ref_out = pds_mod.fused_experts_impl(
                    hidden_states=x,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_w,
                    topk_idx=topk_idx,
                    num_experts=num_experts,
                    buffer=buf,
                    is_prefill=True,
                    use_fp8_w8a8=True,
                    use_fp8_all2all=True,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    alpha=1.0,
                    limit=7.0,
                    clamp_up_add_one=False,
                    block_size_k=block_k,
                    shared_expert_func=shared_fn,
                    use_ue8m0_scales=True,
                    expert_alignment=128,
                )

                # Async candidate (do_cpu_sync=False) — spy on buffer.dispatch to confirm do_cpu_sync=False!
                os.environ["LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH"] = "1"
                dispatch_calls = []
                orig_dispatch = buf.dispatch

                def spy_dispatch(*args, **kwargs):
                    dispatch_calls.append(kwargs.get("do_cpu_sync"))
                    return orig_dispatch(*args, **kwargs)

                with patch.object(buf, "dispatch", side_effect=spy_dispatch):
                    async_out = pds_mod.fused_experts_impl(
                        hidden_states=x,
                        w1=w1,
                        w2=w2,
                        topk_weights=topk_w,
                        topk_idx=topk_idx,
                        num_experts=num_experts,
                        buffer=buf,
                        is_prefill=True,
                        use_fp8_w8a8=True,
                        use_fp8_all2all=True,
                        w1_scale=w1_scale,
                        w2_scale=w2_scale,
                        alpha=1.0,
                        limit=7.0,
                        clamp_up_add_one=False,
                        block_size_k=block_k,
                        shared_expert_func=shared_fn,
                        use_ue8m0_scales=True,
                        expert_alignment=128,
                    )

                torch.cuda.synchronize()
                assert dispatch_calls == [False], f"{name}: expected do_cpu_sync=False, got {dispatch_calls}"
                assert async_out.shape == ref_out.shape and async_out.dtype == ref_out.dtype
                assert torch.isfinite(async_out).all(), f"{name}: non-finite values in async_out"
                max_diff = (async_out.float() - ref_out.float()).abs().max().item()
                # Tolerance accounts only for potential DeepGEMM tile-config difference from expected_m
                # or non-deterministic atomic token ordering inside DeepEP combine.
                assert max_diff <= 1e-2, f"{name} rank={rank}: max_abs_diff={max_diff}"

            # Prove zero host-device CUDA syncs on a warmed async prefill MoE forward using PyTorch sync debug mode!
            os.environ["LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH"] = "1"
            os.environ["LIGHTLLM_B128_PSUM_MAX_CHUNK_ROWS"] = "65536"
            x_warm = torch.randn((256, hidden), device="cuda", dtype=torch.bfloat16) * 0.5
            topk_idx_warm = torch.stack(
                [torch.randperm(num_experts, device="cuda")[:num_topk] for _ in range(256)]
            ).to(torch.int64)
            topk_w_warm = torch.softmax(torch.randn((256, num_topk), device="cuda"), dim=-1)
            # Warmup run first (populates JIT/autotuner caches)
            _ = pds_mod.fused_experts_impl(
                hidden_states=x_warm,
                w1=w1,
                w2=w2,
                topk_weights=topk_w_warm,
                topk_idx=topk_idx_warm,
                num_experts=num_experts,
                buffer=buf,
                is_prefill=True,
                use_fp8_w8a8=True,
                use_fp8_all2all=True,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                alpha=1.0,
                limit=7.0,
                clamp_up_add_one=False,
                block_size_k=block_k,
                use_ue8m0_scales=True,
                expert_alignment=128,
            )
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                out_nosync = pds_mod.fused_experts_impl(
                    hidden_states=x_warm,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_w_warm,
                    topk_idx=topk_idx_warm,
                    num_experts=num_experts,
                    buffer=buf,
                    is_prefill=True,
                    use_fp8_w8a8=True,
                    use_fp8_all2all=True,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    alpha=1.0,
                    limit=7.0,
                    clamp_up_add_one=False,
                    block_size_k=block_k,
                    use_ue8m0_scales=True,
                    expert_alignment=128,
                )
            finally:
                torch.cuda.set_sync_debug_mode("default")
            torch.cuda.synchronize()
            assert out_nosync.shape == (256, hidden) and torch.isfinite(out_nosync).all()
    finally:
        torch.cuda.synchronize()
        dist.barrier(group=group, device_ids=[rank])
        buf.destroy()
        del buf
        dist.destroy_process_group()


@pytest.mark.skipif(not HAS_DEEPEP_2GPU, reason="Requires >=2 SM90 H200 GPUs + deep_ep + deep_gemm")
def test_deepep_prefill_async_dispatch_e2e_2gpu_parity():
    port = _find_free_port()
    mp.spawn(_deepep_e2e_worker, args=(2, port), nprocs=2, join=True)


# =====================================================================
# 3. Static Full-Permutation R=0 Prefill EPLB tests (CPU + GPU safe)
# =====================================================================


class TestStaticPrefillEPLB:
    def setup_method(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_env = {
            k: os.environ.get(k) for k in (STATIC_PREFILL_EPLB_ENV, STATIC_DECODE_EPLB_ENV)
        }
        for k in self._orig_env:
            os.environ.pop(k, None)
        _load_static_decode_eplb_cached.cache_clear()

    def teardown_method(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _load_static_decode_eplb_cached.cache_clear()
        self._tmpdir.cleanup()

    def _write_fullperm_json(
        self,
        *,
        num_layers: int = 40,
        num_experts: int = 384,
        world_size: int = 8,
        redundant: int = 0,
        mode: str = PLACEMENT_MODE_FULL_PERMUTATION,
    ):
        counts = torch.full((num_layers, num_experts), 10.0, dtype=torch.float64)
        for layer in range(num_layers):
            hot_base = (layer % world_size) * (num_experts // world_size)
            counts[layer, hot_base : hot_base + 8] = 1000.0
        payload = plan_static_decode_eplb_placement(
            counts,
            world_size=world_size,
            num_redundant_experts_per_rank=redundant,
            placement_mode=mode,
        )
        path = os.path.join(self._tmpdir.name, f"eplb_{mode}_r{redundant}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path, payload

    def test_mode_gating_and_conflict_validation(self):
        path_r0, _ = self._write_fullperm_json(num_layers=2, num_experts=32, world_size=8, redundant=0)
        os.environ[STATIC_PREFILL_EPLB_ENV] = path_r0
        assert get_prefill_static_eplb_path() == path_r0

        assert is_prefill_static_eplb_enabled(_make_args(run_mode="prefill")) is True
        assert is_prefill_static_eplb_enabled(_make_args(run_mode="normal")) is True
        # Decode workers ignore LIGHTLLM_PREFILL_STATIC_EPLB_PATH.
        assert is_prefill_static_eplb_enabled(_make_args(run_mode="decode")) is False

        # Conflict checks must fire even when enable_prefill_eplb=True (resolved BEFORE online branch!).
        with pytest.raises(ValueError, match="cannot be combined with --enable_prefill_eplb"):
            moe = _make_fused_moe_shell(layer_num=0, n_routed_experts=32, global_rank=0, global_world_size=8)
            with patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
                return_value=_make_args(run_mode="prefill", enable_prefill_eplb=True),
            ):
                moe._init_expert_parallel_state()

        # Normal mode rejects simultaneous prefill + decode static paths.
        os.environ[STATIC_DECODE_EPLB_ENV] = path_r0
        with pytest.raises(ValueError, match="run_mode='normal'"):
            is_prefill_static_eplb_enabled(_make_args(run_mode="normal"))
        os.environ.pop(STATIC_DECODE_EPLB_ENV, None)

        with pytest.raises(ValueError, match="requires --enable_ep_moe"):
            is_prefill_static_eplb_enabled(_make_args(enable_ep_moe=False))
        with pytest.raises(ValueError, match="triton"):
            is_prefill_static_eplb_enabled(_make_args(ep_moe_backend="triton"))

    def test_rejects_redundant_only_and_nonzero_r(self):
        path_ro, _ = self._write_fullperm_json(
            num_layers=2, num_experts=32, world_size=8, redundant=2, mode=PLACEMENT_MODE_REDUNDANT_ONLY
        )
        os.environ[STATIC_PREFILL_EPLB_ENV] = path_ro
        moe = _make_fused_moe_shell(layer_num=0, n_routed_experts=32, global_rank=0, global_world_size=8)
        with (
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
                return_value=_make_args(run_mode="prefill"),
            ),
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_node_world_size",
                return_value=8,
            ),
        ):
            with pytest.raises(ValueError, match="full_permutation"):
                moe._init_expert_parallel_state()

        path_r2, _ = self._write_fullperm_json(
            num_layers=2, num_experts=32, world_size=8, redundant=2, mode=PLACEMENT_MODE_FULL_PERMUTATION
        )
        os.environ[STATIC_PREFILL_EPLB_ENV] = path_r2
        moe2 = _make_fused_moe_shell(layer_num=0, n_routed_experts=32, global_rank=0, global_world_size=8)
        with (
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
                return_value=_make_args(run_mode="prefill"),
            ),
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_node_world_size",
                return_value=8,
            ),
        ):
            with pytest.raises(ValueError, match="requires R=0"):
                moe2._init_expert_parallel_state()

    def test_static_prefill_40x8x0_exact_slot_order_zero_extra_hbm_and_draft_safety(self):
        path_r0, payload = self._write_fullperm_json(num_layers=40, num_experts=384, world_size=8, redundant=0)
        assert payload["placement_mode"] == PLACEMENT_MODE_FULL_PERMUTATION
        assert payload["num_redundant_experts_per_rank"] == 0
        assert payload["metrics"]["planned_imbalance_ratio"] < 1.02

        os.environ[STATIC_PREFILL_EPLB_ENV] = path_r0
        args = _make_args(run_mode="prefill")

        # Verify all 8 ranks on layer 0: exact bijective 384-expert mapping, zero extra HBM slots,
        # exact slot ordering for weights AND scales!
        seen_logical = set()
        for rank in range(8):
            moe = _make_fused_moe_shell(layer_num=0, n_routed_experts=384, global_rank=rank, global_world_size=8)
            with (
                patch(
                    "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
                    return_value=args,
                ),
                patch(
                    "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_node_world_size",
                    return_value=8,
                ),
                patch("torch.cuda.is_available", return_value=False),
            ):
                moe._init_expert_parallel_state()
                moe._init_weight_partition()

            assert moe.local_n_routed_experts == 48  # ZERO extra HBM slots!
            assert moe.expert_parallel_state.num_total_physical_experts == 384
            eplb = moe.expert_parallel_state.eplb
            assert eplb is not None
            assert eplb.num_redundant_experts_per_rank == 0
            assert eplb.recording is False
            assert eplb.enable_decode is True
            assert tuple(eplb.route_counter.shape) == (1, 384)
            assert torch.all(eplb.logical_replica_count == 1).item()

            expected_row = payload["layers"]["0"][rank]
            assert moe._static_full_permutation_expert_ids == expected_row
            assert moe.get_hf_expert_ids() == set(expected_row)

            # Check exact physical slot index matches row position in JSON
            for local_idx, logical_id in enumerate(expected_row):
                assert moe.expert_idx_to_local_idx[logical_id] == local_idx
                assert int(eplb.logical_to_physical_map[logical_id, 0].item()) == rank * 48 + local_idx
                assert int(eplb.logical_to_physical_map[logical_id, 1].item()) == -1
                seen_logical.add(logical_id)

            # Verify distinguishable W1/W3/W2 weights & scales land in exact permuted local slots
            moe.lock = __import__("threading").Lock()
            moe.weight_prefix = "experts"
            moe.w1_weight_name = "gate_proj"
            moe.w2_weight_name = "down_proj"
            moe.w3_weight_name = "up_proj"
            moe.e_score_correction_bias_name = ""
            moe.per_expert_scale_name = ""
            moe.e_score_correction_bias = None
            moe.per_expert_scale = None
            moe.row_slicer = SimpleNamespace(_slice_weight=lambda t: t, _slice_weight_scale=lambda t: t, _slice_weight_zero_point=lambda t: t)
            moe.col_slicer = SimpleNamespace(_slice_weight=lambda t: t, _slice_weight_scale=lambda t: t, _slice_weight_zero_point=lambda t: t)
            moe.w1_list = [SimpleNamespace(w=None, s=None) for _ in range(48)]
            moe.w3_list = [SimpleNamespace(w=None, s=None) for _ in range(48)]
            moe.w2_list = [SimpleNamespace(w=None, s=None) for _ in range(48)]
            moe.quant_method = SimpleNamespace(
                weight_suffix="weight",
                weight_scale_suffix="weight_scale_inv",
                weight_zero_point_suffix="weight_zp",
                load_weight=lambda src, dst: setattr(dst, "w", src.clone()),
                load_weight_scale=lambda src, dst: setattr(dst, "s", src.clone()),
                load_weight_zero_point=lambda src, dst: None,
            )
            fake_hf = {}
            for eid in expected_row:
                fake_hf[f"experts.{eid}.gate_proj.weight"] = torch.tensor([eid * 10 + 1])
                fake_hf[f"experts.{eid}.up_proj.weight"] = torch.tensor([eid * 10 + 3])
                fake_hf[f"experts.{eid}.down_proj.weight"] = torch.tensor([eid * 10 + 2])
                fake_hf[f"experts.{eid}.gate_proj.weight_scale_inv"] = torch.tensor([float(eid) + 0.1])
                fake_hf[f"experts.{eid}.up_proj.weight_scale_inv"] = torch.tensor([float(eid) + 0.3])
                fake_hf[f"experts.{eid}.down_proj.weight_scale_inv"] = torch.tensor([float(eid) + 0.2])
            moe.load_hf_weights(fake_hf)
            for local_idx, eid in enumerate(expected_row):
                assert int(moe.w1_list[local_idx].w.item()) == eid * 10 + 1
                assert int(moe.w3_list[local_idx].w.item()) == eid * 10 + 3
                assert int(moe.w2_list[local_idx].w.item()) == eid * 10 + 2
                assert moe.w1_list[local_idx].s.item() == pytest.approx(float(eid) + 0.1)
                assert moe.w3_list[local_idx].s.item() == pytest.approx(float(eid) + 0.3)
                assert moe.w2_list[local_idx].s.item() == pytest.approx(float(eid) + 0.2)

        assert seen_logical == set(range(384))

        # Draft model inside disable_eplb_model_init() must stay completely untouched!
        draft_moe = _make_fused_moe_shell(layer_num=0, n_routed_experts=16, global_rank=0, global_world_size=8)
        with (
            disable_eplb_model_init(),
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
                return_value=args,
            ),
        ):
            draft_moe._init_expert_parallel_state()
            draft_moe._init_weight_partition()
        assert draft_moe.expert_parallel_state.eplb is None
        assert draft_moe.local_n_routed_experts == 2

    def test_eplb_manager_rejects_static_full_permutation_weights(self):
        path_r0, _ = self._write_fullperm_json(num_layers=2, num_experts=32, world_size=8, redundant=0)
        os.environ[STATIC_PREFILL_EPLB_ENV] = path_r0
        args = _make_args(run_mode="prefill")
        moe = _make_fused_moe_shell(layer_num=0, n_routed_experts=32, global_rank=0, global_world_size=8)
        with (
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_env_start_args",
                return_value=args,
            ),
            patch(
                "lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight.get_node_world_size",
                return_value=8,
            ),
            patch("torch.cuda.is_available", return_value=False),
        ):
            moe._init_expert_parallel_state()
            moe._init_weight_partition()

        fake_model = SimpleNamespace(trans_layers_weight=[SimpleNamespace(experts=moe)])
        with pytest.raises(ValueError, match="static full-permutation EPLB"):
            EPLBManager(fake_model)


def test_prefill_async_dispatch_env_and_eligibility_gates(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH", raising=False)
    assert pds_mod._prefill_deepep_async_dispatch() is False
    monkeypatch.setenv("LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH", "1")
    assert pds_mod._prefill_deepep_async_dispatch() is True
    monkeypatch.setenv("LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH", "true")
    assert pds_mod._prefill_deepep_async_dispatch() is True
    monkeypatch.setenv("LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH", "off")
    assert pds_mod._prefill_deepep_async_dispatch() is False
    monkeypatch.setenv("LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH", "bogus")
    with pytest.raises(ValueError, match="LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH"):
        pds_mod._prefill_deepep_async_dispatch()

    w1 = torch.empty((4, 512, 256), dtype=torch.float8_e4m3fn)
    w1s = torch.empty((4, 4, 2), dtype=torch.float32)
    w2 = torch.empty((4, 256, 256), dtype=torch.float8_e4m3fn)
    w2s = torch.empty((4, 2, 2), dtype=torch.float32)

    ok, reason = pds_mod._can_use_prefill_async_dispatch(
        hidden_dtype=torch.bfloat16,
        q_dtype=torch.float8_e4m3fn,
        w1=w1,
        w1_scale=w1s,
        w2=w2,
        w2_scale=w2s,
        block_size_k=128,
        alignment=128,
        previous_event=object(),
        humming_gemms=None,
    )
    assert ok is False and "previous_event" in reason

    ok, reason = pds_mod._can_use_prefill_async_dispatch(
        hidden_dtype=torch.float16,
        q_dtype=torch.float8_e4m3fn,
        w1=w1,
        w1_scale=w1s,
        w2=w2,
        w2_scale=w2s,
        block_size_k=128,
        alignment=128,
        previous_event=None,
        humming_gemms=None,
    )
    assert ok is False and "hidden_dtype" in reason

    ok, reason = pds_mod._can_use_prefill_async_dispatch(
        hidden_dtype=torch.bfloat16,
        q_dtype=torch.float8_e4m3fn,
        w1=w1,
        w1_scale=w1s,
        w2=w2,
        w2_scale=w2s,
        block_size_k=32,
        alignment=32,
        previous_event=None,
        humming_gemms=None,
    )
    assert ok is False and "block_size_k" in reason

    ok, reason = pds_mod._can_use_prefill_async_dispatch(
        hidden_dtype=torch.bfloat16,
        q_dtype=torch.float8_e4m3fn,
        w1=w1,
        w1_scale=w1s,
        w2=w2,
        w2_scale=w2s,
        block_size_k=128,
        alignment=128,
        previous_event=None,
        humming_gemms=None,
        alpha=1.0,
        limit=7.0,
        clamp_up_add_one=True,
    )
    assert ok is False and "clamp_up_add_one" in reason

    # Verify _callable_supports_psum_layout distinguishes psum-capable ops from legacy TorchBind ops.
    def py_with_psum(a, b, d, grouped_layout, use_psum_layout=False):
        return None

    def py_without_psum(a, b, d, m_indices):
        return None

    fake_torchbind_no_psum = SimpleNamespace(default=SimpleNamespace(_schema="deep_gemm::m_grouped_fp8_gemm_nt_contiguous(Tensor a, Tensor b, Tensor d, Tensor m_indices) -> ()"))

    def wrapped_no_psum(*args, **kwargs):
        return fake_torchbind_no_psum(*args, **kwargs)

    fake_torchbind_with_psum = SimpleNamespace(default=SimpleNamespace(_schema="deep_gemm::m_grouped_fp8_gemm_nt_contiguous(Tensor a, Tensor b, Tensor d, Tensor grouped_layout, bool use_psum_layout=False) -> ()"))

    def wrapped_with_psum(*args, **kwargs):
        return fake_torchbind_with_psum(*args, **kwargs)

    class _FakePybindWithDoc:
        __doc__ = "m_grouped_fp8_fp4_gemm_nt_contiguous(a, b, d, grouped_layout, use_psum_layout: bool = False) -> None"

    assert pds_mod._callable_supports_psum_layout(py_with_psum, "m_grouped_fp8_gemm_nt_contiguous") is True
    assert pds_mod._callable_supports_psum_layout(py_without_psum, "m_grouped_fp8_gemm_nt_contiguous") is False
    assert pds_mod._callable_supports_psum_layout(wrapped_no_psum, "m_grouped_fp8_gemm_nt_contiguous") is False
    assert pds_mod._callable_supports_psum_layout(wrapped_with_psum, "m_grouped_fp8_gemm_nt_contiguous") is True
    assert pds_mod._callable_supports_psum_layout(_FakePybindWithDoc(), "m_grouped_fp8_gemm_nt_contiguous") is True

