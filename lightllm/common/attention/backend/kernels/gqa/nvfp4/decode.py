"""Split-K Tensor Core decode over packed FP4, sharing KV tiles across MTP rows."""

from collections.abc import Callable
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4 import decode_e2m1
from lightllm.utils.envs_utils import get_diverse_max_batch_shared_group_size


class NVFP4DecodePlan(NamedTuple):
    # 每个分片一次读取的 KV token 数。
    split: int
    # 沿 KV 方向并行的程序数，图回放时按捕获容量固定。
    blocks: int
    # 每个 KV 头对应的查询头数量，向上对齐到 2 的幂。
    bh: int
    # 共用 KV 块的查询行数，包含投机行以及对齐填充。
    rows: int


def plan_nvfp4_decode(
    batch: int, group: int, max_kv_len: int, max_group_size: int = 1, sliding_window: tuple[int, int] = (-1, -1)
) -> NVFP4DecodePlan:
    """Bound the grid by visible KV and the amount of batch parallelism."""
    split = 256
    max_visible = min(max_kv_len, sliding_window[0] + max_group_size) if sliding_window[0] >= 0 else max_kv_len
    blocks = max(1, min(triton.cdiv(max_visible, split), 128 if batch <= 16 else (64 if batch <= 64 else 32)))
    bh = triton.next_power_of_2(group)
    shared_rows = min(max_group_size, get_diverse_max_batch_shared_group_size()) if max_group_size > 1 else 1
    rows = max(16, bh * triton.next_power_of_2(shared_rows))
    return NVFP4DecodePlan(split=split, blocks=blocks, bh=bh, rows=rows)


@torch.no_grad()
def decode_attention_nvfp4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    table: torch.Tensor,
    req: torch.Tensor,
    visible: torch.Tensor,
    original_lengths: torch.Tensor,
    plan: NVFP4DecodePlan,
    *,
    out: torch.Tensor | None = None,
    markers: torch.Tensor | None = None,
    sliding_window: tuple[int, int] = (-1, -1),
    alloc_func: Callable = torch.empty,
):
    batch, heads, dim = q.shape
    assert dim in (16, 32, 64, 128, 256) and k.shape[-1] == dim // 2 + dim // 16
    assert heads % k.shape[1] == 0 and q.dtype in (torch.bfloat16, torch.float16)
    split, blocks, bh, rows = plan
    if out is None:
        out = alloc_func(q.shape, dtype=q.dtype, device=q.device)
    mid, lse = out, None
    if blocks > 1:
        mid = alloc_func((batch, heads, blocks, dim), dtype=q.dtype, device=q.device)
        lse = alloc_func((batch, heads, blocks), dtype=torch.float32, device=q.device)
    group = heads // k.shape[1]
    _decode[(batch, k.shape[1], blocks)](
        q_ptr=q,
        q_stride_b=q.stride(0),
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
        table=table,
        table_stride_r=table.stride(0),
        table_stride_t=table.stride(1),
        req_ptr=req,
        req_stride=req.stride(0),
        visible_ptr=visible,
        visible_stride=visible.stride(0),
        positions_ptr=original_lengths,
        positions_stride=original_lengths.stride(0),
        markers=markers,
        markers_stride=markers.stride(0) if markers is not None else 0,
        mid=mid,
        out_stride_b=out.stride(0),
        out_stride_h=out.stride(1),
        out_stride_d=out.stride(2),
        lse_ptr=lse,
        KV_HEADS=k.shape[1],
        GROUP=group,
        DIM=dim,
        SHARED=markers is not None,
        LEFT=sliding_window[0],
        RIGHT=sliding_window[1],
        BH=bh,
        ROWS=rows,
        BN=32 if dim == 256 else 64,
        SPLIT=split,
        num_warps=4 if rows <= 32 else 8,
        num_stages=2,
    )
    if blocks > 1:
        reduce_splits(mid=mid, lse=lse, out=out, block=triton.next_power_of_2(blocks))
    return out


def reduce_splits(mid: torch.Tensor, lse: torch.Tensor, out: torch.Tensor, block: int, mask_empty: bool = False):
    """Merge contiguous [row, head, split, dim] partials for prefill or decode."""
    batch, heads, blocks, dim = mid.shape
    _reduce_splits[(batch, heads)](
        mid=mid,
        lse_ptr=lse,
        out=out,
        out_stride_b=out.stride(0),
        out_stride_h=out.stride(1),
        out_stride_d=out.stride(2),
        splits=blocks,
        DIM=dim,
        BLOCK=block,
        MASK_EMPTY=mask_empty,
        num_warps=4 if dim <= 128 else 8,
    )


@triton.jit
def _decode(
    q_ptr: tl.tensor,
    q_stride_b: int,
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
    table: tl.tensor,
    table_stride_r: tl.constexpr,
    table_stride_t: tl.constexpr,
    req_ptr: tl.tensor,
    req_stride: int,
    visible_ptr: tl.tensor,
    visible_stride: int,
    positions_ptr: tl.tensor,
    positions_stride: int,
    markers: tl.tensor,
    markers_stride: int,
    mid: tl.tensor,
    out_stride_b: int,
    out_stride_h: int,
    out_stride_d: int,
    lse_ptr: tl.tensor,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    SHARED: tl.constexpr,
    LEFT: tl.constexpr,
    RIGHT: tl.constexpr,
    BH: tl.constexpr,
    ROWS: tl.constexpr,
    BN: tl.constexpr,
    SPLIT: tl.constexpr,
):
    batch, kv_head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    size = tl.load(markers + batch * markers_stride) if SHARED else 1
    if size == 0:
        return
    lanes = tl.arange(0, ROWS)
    batch_lanes = lanes // BH
    head_lanes = lanes % BH
    valid = (batch_lanes < size) & (head_lanes < GROUP)
    batches = (batch - size + 1 + tl.minimum(batch_lanes, size - 1)).to(tl.int64)
    heads = kv_head * GROUP + tl.where(head_lanes < GROUP, head_lanes, 0)
    d = tl.arange(0, DIM)
    n = tl.arange(0, BN)
    q = tl.load(q_ptr + batches[:, None] * q_stride_b + heads[:, None] * q_stride_h + d[None, :] * q_stride_d)
    visible = tl.load(visible_ptr + batches * visible_stride)
    positions = tl.load(positions_ptr + batches * positions_stride) - 1
    maximum_length = tl.max(tl.where(batch_lanes < size, visible, 0), 0)
    req = tl.load(req_ptr + batch * req_stride).to(tl.int64)
    sm_scale = 1.4426950408889634 / tl.sqrt(float(DIM))
    maximum = tl.full((ROWS,), -float("inf"), tl.float32)
    denominator = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, DIM), tl.float32)
    first_visible = tl.maximum(0, tl.min(tl.where(valid, positions, 0x7FFFFFFF), 0) - LEFT) if LEFT >= 0 else 0
    ks0 = tl.cast(k_stride_t, tl.int64)
    vs0 = tl.cast(v_stride_t, tl.int64)
    for block_start in range(first_visible + split * SPLIT, maximum_length, tl.num_programs(2) * SPLIT):
        end = tl.minimum(block_start + SPLIT, maximum_length)
        for offset in range(block_start, end, BN):
            tokens = offset + n
            slots = tl.load(table + req * table_stride_r + tokens * table_stride_t, tokens < end, other=0)
            kp = tl.load(
                k_ptr + slots[None, :] * ks0 + kv_head * k_stride_h + (d[:, None] // 2) * k_stride_d,
                tokens[None, :] < end,
                other=0,
            )
            k = decode_e2m1(packed=kp, feature_offsets=d[:, None]).to(tl.float32)
            sf = tl.load(
                k_ptr + slots[None, :] * ks0 + kv_head * k_stride_h + (DIM // 2 + d[:, None] // 16) * k_stride_d,
                tokens[None, :] < end,
                other=0,
            )
            k = k * sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            k = k.to(q.dtype)
            logits = tl.dot(q, k) * sm_scale
            allowed = (tokens[None, :] < visible[:, None]) & (tokens[None, :] < end)
            if LEFT >= 0:
                allowed = allowed & (tokens[None, :] >= positions[:, None] - LEFT)
            if RIGHT >= 0:
                allowed = allowed & (tokens[None, :] <= positions[:, None] + RIGHT)
            logits = tl.where(allowed, logits, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(logits, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2(maximum - safe_max)
            p = tl.exp2(logits - safe_max[:, None])
            denominator = denominator * alpha + tl.sum(p, 1)
            vp = tl.load(
                v_ptr + slots[:, None] * vs0 + kv_head * v_stride_h + (d[None, :] // 2) * v_stride_d,
                tokens[:, None] < end,
                other=0,
            )
            v = decode_e2m1(packed=vp, feature_offsets=d[None, :]).to(tl.float32)
            sf = tl.load(
                v_ptr + slots[:, None] * vs0 + kv_head * v_stride_h + (DIM // 2 + d[None, :] // 16) * v_stride_d,
                tokens[:, None] < end,
                other=0,
            )
            v = v * sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            v = v.to(q.dtype)
            acc = tl.dot(p.to(q.dtype), v, acc * alpha[:, None])
            maximum = new_max
    result = acc * (1.0 / tl.where(denominator > 0, denominator, 1.0)[:, None])
    if lse_ptr is None:
        dst = batches[:, None] * out_stride_b + heads[:, None] * out_stride_h + d[None, :] * out_stride_d
        tl.store(mid + dst, result, valid[:, None])
    else:
        lse = tl.where(denominator > 0, maximum * 0.6931471805599453 + tl.log(denominator), -float("inf"))
        entries = (batches * (KV_HEADS * GROUP) + heads) * tl.num_programs(2) + split
        offsets = entries[:, None] * DIM + d[None, :]
        tl.store(mid + offsets, result, valid[:, None])
        tl.store(lse_ptr + entries, lse, valid)


@triton.jit(do_not_specialize=["splits"])
def _reduce_splits(
    mid: tl.tensor,
    lse_ptr: tl.tensor,
    out: tl.tensor,
    out_stride_b: int,
    out_stride_h: int,
    out_stride_d: int,
    splits: int,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    MASK_EMPTY: tl.constexpr,
):
    batch, head = tl.program_id(0).to(tl.int64), tl.program_id(1)
    split = tl.arange(0, BLOCK)
    d = tl.arange(0, DIM)
    valid = split < splits
    entries = (batch * tl.num_programs(1) + head) * splits + split
    lse = tl.load(lse_ptr + entries, valid, other=-float("inf"))
    maximum = tl.max(lse, 0)
    safe_max = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp(lse - safe_max)
    # Prefill may skip empty tiles without materializing their partials.
    active = lse != -float("inf") if MASK_EMPTY else valid
    values = tl.load(mid + entries[:, None] * DIM + d[None, :], active[:, None], other=0).to(tl.float32)
    denominator = tl.sum(weights, 0)
    result = tl.sum(values * weights[:, None], 0) / tl.where(denominator > 0, denominator, 1.0)
    tl.store(out + batch * out_stride_b + head * out_stride_h + d * out_stride_d, result)
