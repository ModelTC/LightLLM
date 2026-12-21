"""Three-axis rotary embeddings."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .rope import _rotate_heads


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
    IS_NEOX: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    seq_range = tl.program_id(0).to(tl.int64) * BLOCK_SEQ + tl.arange(0, BLOCK_SEQ).to(tl.int64)
    head_range = tl.program_id(1).to(tl.int64) * BLOCK_HEAD + tl.arange(0, BLOCK_HEAD).to(tl.int64)
    half_range = tl.arange(0, BLOCK_HALF)
    seq_mask = seq_range < num_tokens

    # Qwen3-VL interleaves the three axes. Qwen2-VL groups them into consecutive sections.
    if IS_INTERLEAVED:
        h_mask = ((half_range % 3) == 1) & (half_range < 3 * SECTION_H)
        w_mask = ((half_range % 3) == 2) & (half_range < 3 * SECTION_W)
    else:
        h_mask = (SECTION_T <= half_range) & (half_range < SECTION_T + SECTION_H)
        w_mask = SECTION_T + SECTION_H <= half_range
    pos_t = tl.load(Positions + seq_range * stride_pos_t, mask=seq_mask, other=0).to(tl.int64)
    pos_h = tl.load(Positions + stride_pos_axis + seq_range * stride_pos_t, mask=seq_mask, other=0).to(tl.int64)
    pos_w = tl.load(Positions + 2 * stride_pos_axis + seq_range * stride_pos_t, mask=seq_mask, other=0).to(tl.int64)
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
        HALF_DIM=HALF_DIM,
        IS_NEOX=IS_NEOX,
        BLOCK_HEAD=BLOCK_HEAD,
        BLOCK_SEQ=BLOCK_SEQ,
        BLOCK_HALF=BLOCK_HALF,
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
        HALF_DIM=HALF_DIM,
        IS_NEOX=IS_NEOX,
        BLOCK_HEAD=BLOCK_HEAD,
        BLOCK_SEQ=BLOCK_SEQ,
        BLOCK_HALF=BLOCK_HALF,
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
    mrope_section: tuple[int, int, int],
    is_interleaved: bool,
    is_neox_style: bool = True,
) -> None:
    num_tokens, head_num_q, head_num_k = q.shape[0], q.shape[1], k.shape[1]
    if num_tokens == 0:
        return
    half_dim = rotary_dim // 2

    # Each token gathers three rows, so small batches use one token per program.
    num_heads = max(head_num_q, head_num_k)
    if num_tokens * num_heads <= 8192:
        block_seq, block_head, num_warps = 1, 8, 4
    else:
        block_seq, block_head = 16, 4
        num_warps = 8 if rotary_dim >= 128 else 4

    grid = (triton.cdiv(num_tokens, block_seq), triton.cdiv(num_heads, block_head))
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
        IS_NEOX=is_neox_style,
        BLOCK_HEAD=block_head,
        BLOCK_SEQ=block_seq,
        BLOCK_HALF=triton.next_power_of_2(half_dim),
        num_warps=num_warps,
        num_stages=1,
    )
    return
