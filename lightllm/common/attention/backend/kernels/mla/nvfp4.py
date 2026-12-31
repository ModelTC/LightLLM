"""稠密 MLA 的 block16 NVFP4 注意力算子，支持有界 split-K 与原精度当前块融合。

K 与 V 共享同一压缩 latent；历史槽位在计算 tile 内按需反量化，不物化序列级 BF16/FP16 展开缓存。
"""

from collections.abc import Callable
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4 import decode_e2m1
from lightllm.platform import assert_on_device


class NVFP4MLAPlan(NamedTuple):
    """单步或图捕获期的 split-K 分片计划，同配置各层共用。"""

    # 本步实际 KV 长度上界，CUDA Graph 捕获期固定为图容量上界。
    width: int
    # 头维度的分块数，每个程序最多处理 16 个查询头。
    head_tiles: int
    # 每个分片扫描的 KV 长度，按 32 token 块对齐。
    per_split: int
    # 每行并行的分片数，为 1 时直接写出结果，无需归并临时区。
    splits: int
    # 归并 kernel 使用的 2 的幂分片块大小。
    reduce_block: int


def plan_nvfp4_mla(rows: int, heads: int, max_seq_len: int) -> NVFP4MLAPlan:
    """按查询行数、头数和最大可见长度计算 split-K 并行分片计划。"""
    width = max_seq_len
    # 随 batch 增长平滑收敛 split 数，避免在固定小 batch 阈值处骤降并行度。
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """将按请求排列的 prefill 元信息展开到每条查询行。

    Args:
        req_indices: 每个请求的请求池编号，形状 ``[batch]``。
        cu_q: 查询行前缀和，形状 ``[batch + 1]``。
        seq_lens: 每个请求包含当前块的总序列长度，形状 ``[batch]``。
        num_queries: 本步总查询行数。
        max_q_len: 本步单请求最大新查询长度。
        causal: 是否启用因果掩码。

    Returns:
        四元组 ``(query_req, lengths, history, starts)``，每个张量形状均为 ``[num_queries]``、dtype=int32。
    """
    query_req, lengths, history, starts = torch.empty(
        (4, num_queries), dtype=torch.int32, device=req_indices.device
    ).unbind()
    if num_queries and req_indices.numel() and max_q_len:
        _prefill_queries[(req_indices.numel(), triton.cdiv(max_q_len, 128))](
            req_ptr=req_indices,
            cu_q_ptr=cu_q,
            seq_len_ptr=seq_lens,
            out_req_ptr=query_req,
            out_len_ptr=lengths,
            history_ptr=history,
            starts_ptr=starts,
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
) -> torch.Tensor:
    """在 block16 NVFP4 历史缓存（以及可选原精度当前块）上执行稠密 MLA 注意力并原地写入 ``out``。

    Args:
        q: 吸收后的 latent query，形状 ``[rows, heads, kv_lora_rank]``，dtype 为 FP16/BF16。
        packed_kv: 打包字节 KV 缓存，形状 ``[slots, 1, row_bytes]``，dtype 为 uint8。
        indices: 请求逻辑位置到物理槽位的映射表，形状 ``[max_req, max_seq_len]``。
        softmax_scale: 注意力分数缩放系数。
        q_rope: 旋转 query，形状 ``[rows, heads, rope_dim]``，与 ``q`` 同 dtype/device。
        current_kv: 可选本步原精度 KV，形状 ``[rows, 1, kv_lora_rank + rope_dim]``；预填充时用于跳过当前块量化误差。
        history: 传入 ``current_kv`` 时必填，每行所属请求已缓存的历史长度，形状 ``[rows]``。
        starts: 传入 ``current_kv`` 时必填，每行所属请求首个新 token 在本步输入中的行号，形状 ``[rows]``。
        query_req: 每行查询对应的请求池编号，形状 ``[rows]``。
        lengths: 每行查询可见的 KV 长度，形状 ``[rows]``。
        plan: 由 ``plan_nvfp4_mla`` 预计算的 split-K 分片计划。
        out: 预分配输出张量，形状、dtype、device 与 ``q`` 一致，原地写入。
        alloc_func: 分配 split-K 临时缓冲区的回调，默认 ``torch.empty``。

    Returns:
        原地写入完成的 ``out`` 张量。
    """
    assert_on_device(tensor=q, name="q")
    assert q.dtype in (torch.bfloat16, torch.float16) and q.ndim == 3
    assert packed_kv.dtype == torch.uint8 and packed_kv.ndim == 3 and packed_kv.shape[1] == 1
    assert_on_device(tensor=packed_kv, name="packed_kv")
    assert packed_kv.device == q.device and packed_kv.stride(-1) == 1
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
    _attention[(rows, splits, head_tiles)](
        q_ptr=q,
        q_stride_t=q.stride(0),
        q_stride_h=q.stride(1),
        q_stride_d=q.stride(2),
        q_rope_ptr=q_rope,
        q_rope_stride_t=q_rope.stride(0),
        q_rope_stride_h=q_rope.stride(1),
        q_rope_stride_d=q_rope.stride(2),
        kv_ptr=packed_kv,
        kv_stride_t=packed_kv.stride(0),
        indices_ptr=indices,
        indices_stride_r=indices.stride(0),
        indices_stride_t=indices.stride(1),
        current_ptr=current_kv,
        current_stride_t=current_kv.stride(0) if current_kv is not None else 0,
        current_stride_d=current_kv.stride(2) if current_kv is not None else 0,
        history_ptr=history,
        starts_ptr=starts,
        query_req_ptr=query_req,
        lengths_ptr=lengths,
        partial_ptr=partial,
        out_stride_t=output.stride(0) if splits == 1 else 0,
        out_stride_h=output.stride(1) if splits == 1 else 0,
        out_stride_d=output.stride(2) if splits == 1 else 0,
        lse_ptr=lse,
        kv_rows=packed_kv.shape[0],
        width=width,
        splits=splits,
        per_split=per_split,
        HEADS=heads,
        DIM=dim,
        ROPE=rope,
        BD=triton.next_power_of_2(dim),
        BR=max(16, triton.next_power_of_2(rope)),
        SCALE=float(softmax_scale),
        HAS_CURRENT=current_kv is not None,
        BH=16,
        BK=32,
        num_warps=8,
        num_stages=1,
    )
    if splits == 1:
        return output
    _reduce[(rows, heads, triton.cdiv(dim, 128))](
        partial_ptr=partial,
        lse_ptr=lse,
        out_ptr=output,
        out_stride_t=output.stride(0),
        out_stride_h=output.stride(1),
        out_stride_d=output.stride(2),
        splits=splits,
        HEADS=heads,
        DIM=dim,
        BS=reduce_block,
        BD=128,
        num_warps=4,
    )
    return output


@triton.jit
def _prefill_queries(
    req_ptr: tl.tensor,
    cu_q_ptr: tl.tensor,
    seq_len_ptr: tl.tensor,
    out_req_ptr: tl.tensor,
    out_len_ptr: tl.tensor,
    history_ptr: tl.tensor,
    starts_ptr: tl.tensor,
    CAUSAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start, end = tl.load(cu_q_ptr + batch), tl.load(cu_q_ptr + batch + 1)
    req, length = tl.load(req_ptr + batch), tl.load(seq_len_ptr + batch)
    history = length - (end - start)
    visible = history + offset + 1 if CAUSAL else length
    valid = offset < end - start
    tl.store(history_ptr + start + offset, history, valid)
    tl.store(starts_ptr + start + offset, start, valid)
    tl.store(out_req_ptr + start + offset, req, valid)
    tl.store(out_len_ptr + start + offset, visible, valid)


@triton.jit(do_not_specialize=["q_stride_h", "q_rope_stride_h", "kv_rows", "width", "splits", "per_split"])
def _attention(
    q_ptr: tl.tensor,
    q_stride_t: tl.constexpr,
    q_stride_h: tl.int64,
    q_stride_d: tl.constexpr,
    q_rope_ptr: tl.tensor,
    q_rope_stride_t: tl.constexpr,
    q_rope_stride_h: tl.int64,
    q_rope_stride_d: tl.constexpr,
    kv_ptr: tl.tensor,
    kv_stride_t: tl.constexpr,
    indices_ptr: tl.tensor,
    indices_stride_r: tl.constexpr,
    indices_stride_t: tl.constexpr,
    current_ptr: tl.tensor,
    current_stride_t: tl.constexpr,
    current_stride_d: tl.constexpr,
    history_ptr: tl.tensor,
    starts_ptr: tl.tensor,
    query_req_ptr: tl.tensor,
    lengths_ptr: tl.tensor,
    partial_ptr: tl.tensor,
    out_stride_t: tl.constexpr,
    out_stride_h: tl.constexpr,
    out_stride_d: tl.constexpr,
    lse_ptr: tl.tensor,
    kv_rows: int,
    width: int,
    splits: int,
    per_split: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROPE: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CURRENT: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    h = tl.program_id(2) * BH + tl.arange(0, BH)
    split_end = tl.minimum(tl.minimum(width, (split + 1) * per_split), tl.load(lengths_ptr + row))
    if lse_ptr is not None:
        entry_base = (row * splits + split) * HEADS
        if split * per_split >= split_end:
            tl.store(lse_ptr + entry_base + h, -float("inf"), h < HEADS)
            return
    d = tl.arange(0, BD)
    q = tl.load(
        q_ptr + row * tl.cast(q_stride_t, tl.int64) + h[:, None] * q_stride_h + d[None, :] * q_stride_d,
        (h[:, None] < HEADS) & (d[None, :] < DIM),
        0,
    )
    r = tl.arange(0, BR)
    qr = tl.load(
        q_rope_ptr
        + row * tl.cast(q_rope_stride_t, tl.int64)
        + h[:, None] * q_rope_stride_h
        + r[None, :] * q_rope_stride_d,
        (h[:, None] < HEADS) & (r[None, :] < ROPE),
        0,
    )
    maximum = tl.full((BH,), -float("inf"), tl.float32)
    denom = tl.full((BH,), 0.0, tl.float32)
    acc = tl.full((BH, BD), 0.0, tl.float32)
    req = tl.load(query_req_ptr + row)
    req_row_offset = req * tl.cast(indices_stride_r, tl.int64)
    kv_stride_t_i64 = tl.cast(kv_stride_t, tl.int64)
    if HAS_CURRENT:
        history = tl.load(history_ptr + row)
        first_row = tl.load(starts_ptr + row)
        current_stride_t_i64 = tl.cast(current_stride_t, tl.int64)
    else:
        history = split_end
    for start in range(split * per_split, split_end, BK):
        n = start + tl.arange(0, BK)
        values = tl.full((BK, BD), 0, q_ptr.dtype.element_ty)
        kr = tl.full((BK, BR), 0, q_ptr.dtype.element_ty)
        valid = (n < split_end) & (n >= history)
        if start < history:
            past = n < tl.minimum(history, split_end)
            index = tl.load(indices_ptr + req_row_offset + n * indices_stride_t, past, -1)
            past = past & (index >= 0) & (index < kv_rows)
            valid = valid | past
            base = kv_ptr + index[:, None] * kv_stride_t_i64
            mask = past[:, None] & (d[None, :] < DIM)
            packed = tl.load(base + d[None, :] // 2, mask, 0)
            scale = tl.load(base + DIM // 2 + d[None, :] // 16, mask, 0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            values = (decode_e2m1(packed=packed, feature_offsets=d[None, :]).to(tl.float32) * scale).to(
                q_ptr.dtype.element_ty
            )
            kr = tl.load(
                (base + DIM // 2 + DIM // 16).to(tl.pointer_type(q_ptr.dtype.element_ty)) + r[None, :],
                past[:, None] & (r[None, :] < ROPE),
                0,
            )
        if HAS_CURRENT:
            if start + BK > history:
                current = (n >= history) & (n < split_end)
                src = current_ptr + (first_row + n - history)[:, None] * current_stride_t_i64
                values = tl.load(src + d[None, :] * current_stride_d, current[:, None] & (d[None, :] < DIM), values)
                kr = tl.load(src + (DIM + r[None, :]) * current_stride_d, current[:, None] & (r[None, :] < ROPE), kr)
        logits = tl.dot(q, tl.trans(values))
        logits += tl.dot(qr, tl.trans(kr))
        logits = tl.where(valid[None, :], logits * SCALE, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp(maximum - safe_max)
        p = tl.exp(logits - safe_max[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(q_ptr.dtype.element_ty), values)
        denom = denom * alpha + tl.sum(p, 1)
        maximum = new_max
    result = acc / tl.where(denom > 0, denom, 1.0)[:, None]
    valid_out = (h[:, None] < HEADS) & (d[None, :] < DIM)
    if lse_ptr is None:
        offset = (
            row * tl.cast(out_stride_t, tl.int64)
            + h[:, None] * tl.cast(out_stride_h, tl.int64)
            + d[None, :] * out_stride_d
        )
        tl.store(partial_ptr + offset, result, valid_out)
    else:
        entry = entry_base + h
        tl.store(partial_ptr + entry[:, None] * DIM + d[None, :], result, valid_out & (denom[:, None] > 0))
        tl.store(lse_ptr + entry, tl.where(denom > 0, maximum + tl.log(denom), -float("inf")), h < HEADS)


@triton.jit(do_not_specialize=["splits"])
def _reduce(
    partial_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    out_ptr: tl.tensor,
    out_stride_t: tl.constexpr,
    out_stride_h: tl.constexpr,
    out_stride_d: tl.constexpr,
    splits: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BS: tl.constexpr,
    BD: tl.constexpr,
):
    row, head, block = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    s, d = tl.arange(0, BS), block * BD + tl.arange(0, BD)
    lse = tl.load(lse_ptr + (row * splits + s) * HEADS + head, s < splits, -float("inf"))
    maximum = tl.max(lse, 0)
    safe = tl.where(maximum == -float("inf"), 0.0, maximum)
    weight = tl.exp(lse - safe)
    denom = tl.sum(weight, 0)
    partial = tl.load(
        partial_ptr + ((row * splits + s[:, None]) * HEADS + head) * DIM + d[None, :],
        (lse[:, None] != -float("inf")) & (d[None, :] < DIM),
        0,
    )
    value = tl.sum(partial * weight[:, None], 0) / tl.where(denom > 0, denom, 1.0)
    out_offset = row * tl.cast(out_stride_t, tl.int64) + head * tl.cast(out_stride_h, tl.int64) + d * out_stride_d
    tl.store(out_ptr + out_offset, value, d < DIM)
