"""Dense MLA attention directly on block16 NVFP4, with bounded split-K scratch.

K and V share the same compressed latent. Historical values are unpacked
inside each attention tile; no sequence-sized BF16 cache is materialized.
"""

from collections.abc import Callable
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4 import decode_e2m1


class NVFP4MLAPlan(NamedTuple):
    # 本步实际长度上界，图捕获时固定为图容量上界。
    width: int
    # 头维度的块数，每个程序最多处理 16 个头。
    head_tiles: int
    # 每片处理的 KV 长度，按块对齐。
    per_split: int
    # 每行并行的分片数，单片直接写输出。
    splits: int
    # 归并用的二次幂块长。
    reduce_block: int


def plan_nvfp4_mla(rows: int, heads: int, max_seq_len: int) -> NVFP4MLAPlan:
    width = max_seq_len
    # Keep enough CTAs as the batch grows, without a small-batch cutoff that
    # would abruptly serialize K on a partially occupied GPU.
    head_tiles = triton.cdiv(heads, 16)
    desired_splits = max(1, min(triton.cdiv(width, 128), triton.cdiv(128, max(rows, 1) * head_tiles)))
    per_split = max(32, triton.cdiv(width, desired_splits * 32) * 32)
    splits = max(1, triton.cdiv(width, per_split))
    return NVFP4MLAPlan(
        width=width,
        head_tiles=head_tiles,
        per_split=per_split,
        splits=splits,
        reduce_block=triton.next_power_of_2(splits),
    )


def prepare_prefill_queries(
    req_indices: torch.Tensor,
    cu_q: torch.Tensor,
    seq_lens: torch.Tensor,
    num_queries: int,
    max_q_len: int,
    causal: bool,
):
    """Expand request IDs and causal lengths to one entry per prefill query."""
    query_req, lengths, history, starts = torch.empty(
        (4, num_queries), dtype=torch.int32, device=req_indices.device
    ).unbind()
    _prefill_queries[(req_indices.numel(), triton.cdiv(max_q_len, 128))](
        Req=req_indices,
        CuQ=cu_q,
        SeqLen=seq_lens,
        OutReq=query_req,
        OutLen=lengths,
        History=history,
        Starts=starts,
        CAUSAL=causal,
        BLOCK=128,
    )
    return query_req, lengths, history, starts


def nvfp4_mla_attention(
    q: torch.Tensor,
    packed_kv: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    q_rope: torch.Tensor,
    current_kv: torch.Tensor | None = None,
    *,
    history: torch.Tensor | None = None,
    starts: torch.Tensor | None = None,
    query_req: torch.Tensor,
    lengths: torch.Tensor,
    plan: NVFP4MLAPlan,
    out: torch.Tensor,
    alloc_func: Callable = torch.empty,
):
    assert q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and q.ndim == 3
    assert packed_kv.dtype == torch.uint8 and packed_kv.ndim == 3 and packed_kv.shape[1] == 1
    assert packed_kv.is_cuda and packed_kv.device == q.device and packed_kv.stride(-1) == 1
    assert indices.ndim == 2
    assert indices.dtype in (torch.int32, torch.int64) and indices.device == q.device
    rows, heads, dim = q.shape
    rope = q_rope.shape[-1]
    assert rope > 0
    assert dim > 0 and dim % 32 == 0 and heads > 0
    assert packed_kv.shape[-1] == dim // 2 + dim // 16 + rope * 2
    assert q_rope.shape[:2] == q.shape[:2] and q_rope.dtype == q.dtype and q_rope.device == q.device
    assert rope % 16 == 0 and packed_kv.data_ptr() % 2 == packed_kv.stride(0) % 2 == 0
    if current_kv is not None:
        assert current_kv.ndim == 3 and current_kv.shape[1:] == (1, dim + rope)
        assert current_kv.dtype == q.dtype and current_kv.device == q.device
        assert current_kv.shape[0] == rows
        assert history is not None and starts is not None and history.shape == starts.shape == (rows,)
    assert query_req.shape == lengths.shape == (rows,)
    assert query_req.dtype in (torch.int32, torch.int64) and lengths.dtype in (torch.int32, torch.int64)
    assert query_req.device == lengths.device == q.device
    assert query_req.is_contiguous() and lengths.is_contiguous()
    assert 0 <= plan.width <= indices.shape[1]
    output = out
    assert output.shape == q.shape and output.dtype == q.dtype and output.device == q.device
    if not rows:
        return output
    width, head_tiles, per_split, splits, reduce_block = plan
    partial, lse = output, None
    if splits > 1:
        partial = alloc_func((rows, splits, heads, dim), dtype=torch.float32, device=q.device)
        lse = alloc_func((rows, splits, heads), dtype=torch.float32, device=q.device)
    qr = q_rope
    _attention[(rows, splits, head_tiles)](
        Q=q,
        QR=qr,
        KV=packed_kv,
        Indices=indices,
        Current=current_kv,
        History=history,
        Starts=starts,
        QueryReq=query_req,
        Lengths=lengths,
        Partial=partial,
        Lse=lse,
        # BMM returns [heads, rows, dim]. Its transposed view has a runtime head stride.
        QS=(q.stride(0), q.stride(2)),
        Q_HEAD_STRIDE=q.stride(1),
        QRS=(qr.stride(0), qr.stride(2)),
        QR_HEAD_STRIDE=qr.stride(1),
        KS=packed_kv.stride(0),
        TS=indices.stride(),
        CS=current_kv.stride() if current_kv is not None else (0, 0, 0),
        ROWS=packed_kv.shape[0],
        WIDTH=width,
        HEADS=heads,
        DIM=dim,
        ROPE=rope,
        BD=triton.next_power_of_2(dim),
        BR=max(16, triton.next_power_of_2(rope)),
        SCALE=float(softmax_scale),
        HAS_CURRENT=current_kv is not None,
        SPLITS=splits,
        PER_SPLIT=per_split,
        BH=16,
        BK=32,
        OS=output.stride() if splits == 1 else (),
        num_warps=8,
        num_stages=1,
    )
    if splits == 1:
        return output
    _reduce[(rows, heads, triton.cdiv(dim, 128))](
        Partial=partial,
        Lse=lse,
        Out=output,
        OS=output.stride(),
        HEADS=heads,
        DIM=dim,
        SPLITS=splits,
        BS=reduce_block,
        BD=128,
        num_warps=4,
    )
    return output


@triton.jit
def _prefill_queries(
    Req: tl.tensor,
    CuQ: tl.tensor,
    SeqLen: tl.tensor,
    OutReq: tl.tensor,
    OutLen: tl.tensor,
    History: tl.tensor,
    Starts: tl.tensor,
    CAUSAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start, end = tl.load(CuQ + batch), tl.load(CuQ + batch + 1)
    req, length = tl.load(Req + batch), tl.load(SeqLen + batch)
    history = length - (end - start)
    visible = history + offset + 1 if CAUSAL else length
    tl.store(History + start + offset, history, offset < end - start)
    tl.store(Starts + start + offset, start, offset < end - start)
    tl.store(OutReq + start + offset, req, offset < end - start)
    tl.store(OutLen + start + offset, visible, offset < end - start)


@triton.jit(do_not_specialize=["WIDTH", "SPLITS", "PER_SPLIT", "Q_HEAD_STRIDE", "QR_HEAD_STRIDE"])
def _attention(
    Q: tl.tensor,
    QR: tl.tensor,
    KV: tl.tensor,
    Indices: tl.tensor,
    Current: tl.tensor,
    History: tl.tensor,
    Starts: tl.tensor,
    QueryReq: tl.tensor,
    Lengths: tl.tensor,
    Partial: tl.tensor,
    Lse: tl.tensor,
    QS: tl.constexpr,
    Q_HEAD_STRIDE: tl.tensor,
    QRS: tl.constexpr,
    QR_HEAD_STRIDE: tl.tensor,
    KS: tl.constexpr,
    TS: tl.constexpr,
    CS: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.tensor,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROPE: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CURRENT: tl.constexpr,
    SPLITS: tl.tensor,
    PER_SPLIT: tl.tensor,
    BH: tl.constexpr,
    BK: tl.constexpr,
    OS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    h = tl.program_id(2) * BH + tl.arange(0, BH)
    split_end = tl.minimum(tl.minimum(WIDTH, (split + 1) * PER_SPLIT), tl.load(Lengths + row))
    if Lse is not None:
        entry = (row * SPLITS + split) * HEADS + h
        if split * PER_SPLIT >= split_end:
            tl.store(Lse + entry, -float("inf"), h < HEADS)
            return
    d = tl.arange(0, BD)
    q = tl.load(
        Q + row * QS[0] + h[:, None].to(tl.int64) * Q_HEAD_STRIDE + d[None, :] * QS[1],
        (h[:, None] < HEADS) & (d[None, :] < DIM),
        0,
    )
    r = tl.arange(0, BR)
    qr = tl.load(
        QR + row * QRS[0] + h[:, None].to(tl.int64) * QR_HEAD_STRIDE + r[None, :] * QRS[1],
        (h[:, None] < HEADS) & (r[None, :] < ROPE),
        0,
    )
    maximum = tl.full((BH,), -float("inf"), tl.float32)
    denom = tl.full((BH,), 0.0, tl.float32)
    acc = tl.full((BH, BD), 0.0, tl.float32)
    req = tl.load(QueryReq + row).to(tl.int64)
    if HAS_CURRENT:
        history = tl.load(History + row)
        first_row = tl.load(Starts + row).to(tl.int64)
    else:
        history = split_end
    for start in range(split * PER_SPLIT, split_end, BK):
        n = start + tl.arange(0, BK)
        values = tl.full((BK, BD), 0, Q.dtype.element_ty)
        kr = tl.full((BK, BR), 0, Q.dtype.element_ty)
        valid = (n < split_end) & (n >= history)
        if start < history:
            past = n < tl.minimum(history, split_end)
            index = tl.load(Indices + req * TS[0] + n * TS[1], past, -1).to(tl.int64)
            past = past & (index >= 0) & (index < ROWS)
            valid = valid | past
            base = KV + index[:, None] * KS
            mask = past[:, None] & (d[None, :] < DIM)
            packed = tl.load(base + d[None, :] // 2, mask, 0)
            scale = tl.load(base + DIM // 2 + d[None, :] // 16, mask, 0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            values = (decode_e2m1(packed=packed, feature_offsets=d[None, :]).to(tl.float32) * scale).to(
                Q.dtype.element_ty
            )
            kr = tl.load(
                (base + DIM // 2 + DIM // 16).to(tl.pointer_type(Q.dtype.element_ty)) + r[None, :],
                past[:, None] & (r[None, :] < ROPE),
                0,
            )
        if HAS_CURRENT:
            if start + BK > history:
                current = (n >= history) & (n < split_end)
                src = Current + (first_row + n - history)[:, None] * CS[0]
                values = tl.load(src + d[None, :] * CS[2], current[:, None] & (d[None, :] < DIM), values)
                kr = tl.load(src + (DIM + r[None, :]) * CS[2], current[:, None] & (r[None, :] < ROPE), kr)
        logits = tl.dot(q, tl.trans(values))
        logits += tl.dot(qr, tl.trans(kr))
        logits = tl.where(valid[None, :], logits * SCALE, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp(maximum - safe_max)
        p = tl.exp(logits - safe_max[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), values)
        denom = denom * alpha + tl.sum(p, 1)
        maximum = new_max
    result = acc / tl.where(denom > 0, denom, 1.0)[:, None]
    valid_out = (h[:, None] < HEADS) & (d[None, :] < DIM)
    if Lse is None:
        offset = row * OS[0] + h[:, None] * OS[1] + d[None, :] * OS[2]
        tl.store(Partial + offset, result, valid_out)
    else:
        tl.store(Partial + entry[:, None] * DIM + d[None, :], result, valid_out & (denom[:, None] > 0))
        tl.store(Lse + entry, tl.where(denom > 0, maximum + tl.log(denom), -float("inf")), h < HEADS)


@triton.jit(do_not_specialize=["SPLITS"])
def _reduce(
    Partial: tl.tensor,
    Lse: tl.tensor,
    Out: tl.tensor,
    OS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS: tl.tensor,
    BS: tl.constexpr,
    BD: tl.constexpr,
):
    row, head, block = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    s, d = tl.arange(0, BS), block * BD + tl.arange(0, BD)
    lse = tl.load(Lse + (row * SPLITS + s) * HEADS + head, s < SPLITS, -float("inf"))
    maximum = tl.max(lse, 0)
    safe = tl.where(maximum == -float("inf"), 0.0, maximum)
    weight = tl.exp(lse - safe)
    denom = tl.sum(weight, 0)
    partial = tl.load(
        Partial + ((row * SPLITS + s[:, None]) * HEADS + head) * DIM + d[None, :],
        (lse[:, None] != -float("inf")) & (d[None, :] < DIM),
        0,
    )
    value = tl.sum(partial * weight[:, None], 0) / tl.where(denom > 0, denom, 1.0)
    tl.store(Out + row * OS[0] + head * OS[1] + d * OS[2], value, d < DIM)
