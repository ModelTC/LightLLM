from typing import Tuple

import torch
import triton
import triton.language as tl

from .rope import _rotate_heads, launch_config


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
        h_mask = ((half_range % 3) == 1) & (half_range <= 3 * SECTION_H)
        w_mask = ((half_range % 3) == 2) & (half_range <= 3 * SECTION_W)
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
    """Multimodal RoPE: rotates the first ``rotary_dim`` channels of q and k in place (NeoX layout).

    Args:
        q: ``[T, Hq, head_dim]``.
        k: ``[T, Hk, head_dim]``.
        cos, sin: ``[rows, rotary_dim // 2]`` tables in the dtype of ``q``.
        positions: integer ``[3, T]``, the temporal / height / width table row of each token.
        rotary_dim: number of rotated channels per head.
        mrope_section: number of frequencies taken from each position axis.
        is_interleaved: whether the axes are interleaved across frequencies (Qwen3-VL) or in
            consecutive sections (Qwen2-VL).
    """
    num_tokens, head_num_q, head_num_k = q.shape[0], q.shape[1], k.shape[1]
    half_dim = rotary_dim // 2
    assert rotary_dim <= q.shape[2] and rotary_dim <= k.shape[2] and k.shape[0] == num_tokens, (q.shape, k.shape)
    assert cos.shape[1] == half_dim and sin.shape == cos.shape and cos.stride(1) == 1 and sin.stride(1) == 1
    assert positions.shape == (3, num_tokens), (positions.shape, q.shape)
    assert len(mrope_section) == 3 and sum(mrope_section) == half_dim, (mrope_section, rotary_dim)
    if num_tokens == 0:
        return

    # Small batches (decode) are latency bound: one token per program, as each token gathers three rows.
    num_heads = max(head_num_q, head_num_k)
    if num_tokens * num_heads <= 8192:
        tile = (1, 8, 4)
    else:
        tile = (16, 4, 8 if rotary_dim >= 128 else 4)
    grid, launch = launch_config(num_tokens, num_heads, rotary_dim, *tile)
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
