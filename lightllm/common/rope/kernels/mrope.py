from typing import Tuple

import torch
import triton
import triton.language as tl

from .rope import _launch_config, _rotate_heads


@triton.jit
def _mrope_kernel(
    Q,
    K,
    Cos,
    Sin,
    Positions,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_cos,
    stride_sin,
    stride_pos_axis,
    stride_pos_t,
    num_tokens,
    HEAD_Q,
    HEAD_K,
    HALF_DIM: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    IS_INTERLEAVED: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    head_range = tl.program_id(0) * BLOCK_HEAD + tl.arange(0, BLOCK_HEAD)
    seq_range = tl.program_id(1) * BLOCK_SEQ + tl.arange(0, BLOCK_SEQ)
    half_range = tl.arange(0, BLOCK_HALF)
    seq_mask = seq_range < num_tokens

    # Frequency ``i`` takes its angle from the temporal, height or width position of the token:
    # interleaved across frequencies (Qwen3-VL) or in consecutive sections (Qwen2-VL).
    if IS_INTERLEAVED:
        h_mask = ((half_range % 3) == 1) & (half_range < 3 * SECTION_H)
        w_mask = ((half_range % 3) == 2) & (half_range < 3 * SECTION_W)
    else:
        h_mask = (SECTION_T <= half_range) & (half_range < SECTION_T + SECTION_H)
        w_mask = SECTION_T + SECTION_H <= half_range
    pos_t = tl.load(Positions + seq_range * stride_pos_t, mask=seq_mask, other=0)
    pos_h = tl.load(Positions + stride_pos_axis + seq_range * stride_pos_t, mask=seq_mask, other=0)
    pos_w = tl.load(Positions + 2 * stride_pos_axis + seq_range * stride_pos_t, mask=seq_mask, other=0)
    rows = tl.where(h_mask[None, :], pos_h[:, None], tl.where(w_mask[None, :], pos_w[:, None], pos_t[:, None]))

    table_mask = seq_mask[:, None] & (half_range < HALF_DIM)[None, :]
    cos = tl.load(Cos + rows * stride_cos + half_range[None, :], mask=table_mask, other=0.0).to(tl.float32)
    sin = tl.load(Sin + rows * stride_sin + half_range[None, :], mask=table_mask, other=0.0).to(tl.float32)
    cos = cos[:, None, :]
    sin = sin[:, None, :]

    _rotate_heads(
        Q,
        seq_range,
        head_range,
        seq_mask,
        stride_qt,
        stride_qh,
        stride_qd,
        HEAD_Q,
        cos,
        sin,
        HALF_DIM,
        True,
        BLOCK_HEAD,
        BLOCK_SEQ,
        BLOCK_HALF,
    )
    _rotate_heads(
        K,
        seq_range,
        head_range,
        seq_mask,
        stride_kt,
        stride_kh,
        stride_kd,
        HEAD_K,
        cos,
        sin,
        HALF_DIM,
        True,
        BLOCK_HEAD,
        BLOCK_SEQ,
        BLOCK_HALF,
    )
    return


@torch.no_grad()
def mrope_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    mrope_section: Tuple[int, int, int],
    is_interleaved: bool,
):
    num_tokens, head_num_q, head_num_k = q.shape[0], q.shape[1], k.shape[1]
    if num_tokens == 0:
        return
    half_dim = rotary_dim // 2

    # Small batches (decode) are latency bound: one token per program, as each token gathers three rows.
    num_heads = max(head_num_q, head_num_k)
    if num_tokens * num_heads <= 8192:
        tile = (1, 8, 4)
    else:
        tile = (16, 4, 8 if rotary_dim >= 128 else 4)
    grid, launch = _launch_config(num_tokens, num_heads, rotary_dim, *tile)
    _mrope_kernel[grid](
        q,
        k,
        cos,
        sin,
        positions,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        cos.stride(0),
        sin.stride(0),
        positions.stride(0),
        positions.stride(1),
        num_tokens,
        head_num_q,
        head_num_k,
        HALF_DIM=half_dim,
        SECTION_T=mrope_section[0],
        SECTION_H=mrope_section[1],
        SECTION_W=mrope_section[2],
        IS_INTERLEAVED=is_interleaved,
        **launch,
    )
    return


@triton.jit
def _gather_mrope_cos_sin_kernel(
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_cos_ptr,
    out_sin_ptr,
    num_tokens,
    stride_cos_row,
    stride_cos_dim: tl.constexpr,
    stride_sin_row,
    stride_sin_dim: tl.constexpr,
    stride_pos_axis,
    stride_pos_t: tl.constexpr,
    HALF_DIM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    IS_INTERLEAVED: tl.constexpr,
    HAS_MROPE_AXES: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    row = index // OUT_DIM
    col = index % HALF_DIM
    valid = row < num_tokens
    axis = tl.full((BLOCK_ELEMENTS,), 0, tl.int32)
    if HAS_MROPE_AXES:
        if IS_INTERLEAVED:
            height = (col % 3 == 1) & (col < 3 * SECTION_H)
            width = (col % 3 == 2) & (col < 3 * SECTION_W)
        else:
            height = (SECTION_T <= col) & (col < SECTION_T + SECTION_H)
            width = SECTION_T + SECTION_H <= col
        axis = tl.where(height, 1, tl.where(width, 2, 0))
    pos = tl.load(pos_ptr + axis * stride_pos_axis + row * stride_pos_t, valid, 0).to(tl.int64)
    c = tl.load(cos_ptr + pos * stride_cos_row + col * stride_cos_dim, valid, 0)
    s = tl.load(sin_ptr + pos * stride_sin_row + col * stride_sin_dim, valid, 0)
    tl.store(out_cos_ptr + index, c, valid)
    tl.store(out_sin_ptr + index, s, valid)


@torch.no_grad()
def gather_mrope_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    mrope_section: Tuple[int, int, int],
    is_interleaved: bool,
    *,
    repeat_half: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_tokens = positions.shape[-1]
    half_dim = cos.shape[1]
    out_dim = 2 * half_dim if repeat_half else half_dim
    out_cos = cos.new_empty((num_tokens, out_dim))
    out_sin = torch.empty_like(out_cos)
    if num_tokens == 0:
        return out_cos, out_sin
    has_axes = positions.ndim == 2
    _gather_mrope_cos_sin_kernel[(triton.cdiv(num_tokens * out_dim, 256),)](
        cos,
        sin,
        positions,
        out_cos,
        out_sin,
        num_tokens,
        cos.stride(0),
        cos.stride(1),
        sin.stride(0),
        sin.stride(1),
        positions.stride(0) if has_axes else 0,
        positions.stride(-1),
        HALF_DIM=half_dim,
        OUT_DIM=out_dim,
        SECTION_T=mrope_section[0] if has_axes else 0,
        SECTION_H=mrope_section[1] if has_axes else 0,
        SECTION_W=mrope_section[2] if has_axes else 0,
        IS_INTERLEAVED=is_interleaved,
        HAS_MROPE_AXES=has_axes,
        BLOCK_ELEMENTS=256,
    )
    return out_cos, out_sin
