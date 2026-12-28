"""Tensor Core prefill over NVFP4 KV, decoding E2M1 and E4M3 scales within each tile."""

from typing import NamedTuple

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4 import decode_e2m1


class NVFP4PrefillPlan(NamedTuple):
    # 每个程序处理的查询行数。
    bm: int
    # 一次扫描的 KV 行数。
    bn: int
    # 预填充内核每个程序使用的 warp 数。
    num_warps: int
    # 单个请求可以占用的查询块数上界。
    tiles: int
    # 沿 KV 维度的分片数，单片直接写最终输出。
    splits: int


def plan_nvfp4_prefill(
    batch: int, heads: int, dim: int, max_q_len: int, max_kv_len: int, sliding_window: tuple[int, int]
):
    """Choose the grid once per attention configuration and prefill step."""
    bm = 64
    bn = 32 if dim >= 256 else 64
    num_warps = 4 if dim <= 128 else 8
    if max_q_len >= 128 and dim in (128, 256):
        bm = 128
        bn = 128 if dim == 128 else 32
        num_warps = 8
    # Only grid.x can exceed 65535. Both the batch and the tile count can grow.
    tiles = triton.cdiv(max_q_len, bm)
    # Long prefixes with few query tiles otherwise serialize all KV work per head.
    # Keep at least 512 KV tokens per split and at most 1024 partial tiles in total.
    programs = tiles * batch * heads
    splits = 1
    # Once a grid fills the SMs, the second launch and reduction can cost more
    # than the extra parallelism saves. A short or windowed scan also stays direct.
    if 0 < programs <= 64 and max_kv_len >= 4096 and sliding_window[0] < 0:
        splits = min(128, 1024 // programs, max_kv_len // 512)
    if splits > 1 and max_q_len <= 16:
        bm = 16  # Still one query tile.
    return NVFP4PrefillPlan(bm=bm, bn=bn, num_warps=num_warps, tiles=tiles, splits=splits)


@torch.no_grad()
def context_attention_nvfp4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    req: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    ready: torch.Tensor,
    table: torch.Tensor,
    plan: NVFP4PrefillPlan,
    *,
    alloc_func: Callable = torch.empty,
    causal: bool = True,
    sliding_window: tuple[int, int] = (-1, -1),
):
    dim = q.shape[-1]
    assert dim in (16, 32, 64, 128, 256) and k.shape[-1] == dim // 2 + dim // 16
    assert q.shape[1] % k.shape[1] == 0 and q.dtype in (torch.float16, torch.bfloat16)
    bm, bn, num_warps, tiles, splits = plan
    partial, lse = out, None
    if splits > 1:
        shape = (q.shape[0], q.shape[1], splits)
        partial = alloc_func((*shape, dim), dtype=q.dtype, device=q.device)
        lse = alloc_func(shape, dtype=torch.float32, device=q.device)
    _prefill[(tiles * len(lengths), q.shape[1], splits)](
        q_ptr=q,
        q_stride_t=q.stride(0),
        q_stride_h=q.stride(1),
        q_stride_d=q.stride(2),
        k_ptr=k,
        k_stride_t=k.stride(0),
        k_stride_h=k.stride(1),
        k_stride_d=k.stride(2),
        v_ptr=v,
        v_stride_t=v.stride(0),
        v_stride_h=v.stride(1),
        v_stride_d=v.stride(2),
        out=partial,
        out_stride_t=out.stride(0),
        out_stride_h=out.stride(1),
        out_stride_d=out.stride(2),
        lse=lse,
        req_ptr=req,
        start_ptr=starts,
        length_ptr=lengths,
        ready_ptr=ready,
        table=table,
        table_stride_r=table.stride(0),
        table_stride_t=table.stride(1),
        tiles=tiles,
        HEADS=q.shape[1],
        KV_HEADS=k.shape[1],
        DIM=dim,
        CAUSAL=causal,
        LEFT=sliding_window[0],
        RIGHT=sliding_window[1],
        BM=bm,
        BN=bn,
        num_warps=num_warps,
        num_stages=2,
    )

    if splits > 1:
        from .decode import reduce_splits

        reduce_splits(mid=partial, lse=lse, out=out, block=128, mask_empty=True)


@triton.jit(do_not_specialize=["tiles"])
def _prefill(
    q_ptr: tl.tensor,
    q_stride_t: int,
    q_stride_h: int,
    q_stride_d: int,
    k_ptr: tl.tensor,
    k_stride_t: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_d: tl.constexpr,
    v_ptr: tl.tensor,
    v_stride_t: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_d: tl.constexpr,
    out: tl.tensor,
    out_stride_t: int,
    out_stride_h: int,
    out_stride_d: int,
    lse: tl.tensor,
    req_ptr: tl.tensor,
    start_ptr: tl.tensor,
    length_ptr: tl.tensor,
    ready_ptr: tl.tensor,
    table: tl.tensor,
    table_stride_r: tl.constexpr,
    table_stride_t: tl.constexpr,
    tiles: int,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
    LEFT: tl.constexpr,
    RIGHT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    batch, tile = tl.program_id(0) // tiles, tl.program_id(0) % tiles
    head = tl.program_id(1)
    kv_head = head // (HEADS // KV_HEADS)
    length = tl.load(length_ptr + batch)
    ready = tl.load(ready_ptr + batch)
    q_length = length - ready
    if tile * BM >= q_length:
        return
    start = tl.load(start_ptr + batch).to(tl.int64)
    req = tl.load(req_ptr + batch).to(tl.int64)
    m = tile * BM + tl.arange(0, BM)
    d = tl.arange(0, DIM)
    n = tl.arange(0, BN)
    end = tl.minimum(length, ready + (tile + 1) * BM) if CAUSAL else length
    begin = tl.maximum(0, ready + tile * BM - LEFT) if LEFT >= 0 else 0
    split = tl.program_id(2) if lse is not None else 0
    splits = tl.num_programs(2) if lse is not None else 1
    if lse is not None:
        entry = ((start + m) * HEADS + head) * splits + split
        if begin + split * BN >= end:
            tl.store(lse + entry, -float("inf"), m < q_length)
            return
    q = tl.load(
        q_ptr + (start + m[:, None]) * q_stride_t + head * q_stride_h + d[None, :] * q_stride_d,
        m[:, None] < q_length,
        other=0,
    )
    sm_scale = 1.4426950408889634 / tl.sqrt(float(DIM))
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DIM), tl.float32)
    ks0 = tl.cast(k_stride_t, tl.int64)
    vs0 = tl.cast(v_stride_t, tl.int64)
    for offset in range(begin + split * BN, end, splits * BN):
        positions = offset + n
        cache_valid = positions < end
        slots = tl.load(table + req * table_stride_r + positions * table_stride_t, cache_valid, other=0)
        kp = tl.load(
            k_ptr + slots[None, :] * ks0 + kv_head * k_stride_h + (d[:, None] // 2) * k_stride_d,
            cache_valid[None, :],
            other=0,
        )
        k = decode_e2m1(packed=kp, feature_offsets=d[:, None]).to(tl.float32)
        sf = tl.load(
            k_ptr + slots[None, :] * ks0 + kv_head * k_stride_h + (DIM // 2 + d[:, None] // 16) * k_stride_d,
            cache_valid[None, :],
            other=0,
        )
        k = k * sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        k = k.to(q.dtype)
        logits = tl.dot(q, k) * sm_scale
        valid = positions[None, :] < length
        if CAUSAL:
            valid = valid & (positions[None, :] <= (ready + m[:, None]))
        if LEFT >= 0:
            valid = valid & (positions[None, :] >= (ready + m[:, None] - LEFT))
        if RIGHT >= 0:
            valid = valid & (positions[None, :] <= (ready + m[:, None] + RIGHT))
        logits = tl.where(valid, logits, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        # Empty rows in an initial sliding-window tile must not introduce NaNs.
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2(maximum - safe_max)
        p = tl.exp2(logits - safe_max[:, None])
        denominator = denominator * alpha + tl.sum(p, 1)
        vp = tl.load(
            v_ptr + slots[:, None] * vs0 + kv_head * v_stride_h + (d[None, :] // 2) * v_stride_d,
            cache_valid[:, None],
            other=0,
        )
        v = decode_e2m1(packed=vp, feature_offsets=d[None, :]).to(tl.float32)
        sf = tl.load(
            v_ptr + slots[:, None] * vs0 + kv_head * v_stride_h + (DIM // 2 + d[None, :] // 16) * v_stride_d,
            cache_valid[:, None],
            other=0,
        )
        v = v * sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        v = v.to(q.dtype)
        acc = tl.dot(p.to(q.dtype), v, acc * alpha[:, None])
        maximum = new_max
    if lse is not None:
        # An empty split contributes zero mass, including causal tail tiles.
        result = acc * (1.0 / tl.where(denominator > 0, denominator, 1.0)[:, None])
        logsum = tl.where(denominator > 0, maximum * 0.6931471805599453 + tl.log(denominator), -float("inf"))
        tl.store(out + entry[:, None] * DIM + d[None, :], result, (m[:, None] < q_length) & (denominator[:, None] > 0))
        tl.store(lse + entry, logsum, m < q_length)
    else:
        result = acc * (1.0 / denominator[:, None])
        tl.store(
            out + (start + m[:, None]) * out_stride_t + head * out_stride_h + d[None, :] * out_stride_d,
            result,
            m[:, None] < q_length,
        )
