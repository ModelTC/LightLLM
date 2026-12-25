import torch
import triton
import triton.language as tl


@triton.jit
def _inverse_rotary_kernel(
    X,
    Cos,
    Sin,
    PositionIds,
    stride_xt,
    stride_xh,
    stride_xd,
    stride_ct,
    stride_cd,
    stride_st,
    stride_sd,
    stride_pos,
    HEADS: tl.constexpr,
    HEAD_TILES_PER_TOKEN: tl.constexpr,
    PAIRS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
    PACKED: tl.constexpr,
):
    tile = tl.program_id(0)
    token = (tile // HEAD_TILES_PER_TOKEN).to(tl.int64)
    head = (tile % HEAD_TILES_PER_TOKEN) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    pair = tl.arange(0, BLOCK_PAIRS)
    pos = tl.load(PositionIds + token * stride_pos)
    base = token * stride_xt + head[:, None] * stride_xh
    if PACKED:
        dim = tl.arange(0, 2 * BLOCK_PAIRS)
        dim_mask = head[:, None] < HEADS
        offset = base + dim[None, :]
        values = tl.load(X + offset, dim_mask, 0).to(tl.float32)
        real, imag = tl.split(tl.reshape(values, (BLOCK_HEADS, BLOCK_PAIRS, 2)))
    else:
        pair_mask = (head[:, None] < HEADS) & (pair[None, :] < PAIRS)
        offset = base + pair[None, :] * 2 * stride_xd
        real = tl.load(X + offset, mask=pair_mask, other=0).to(tl.float32)
        imag = tl.load(X + offset + stride_xd, mask=pair_mask, other=0).to(tl.float32)

    # All heads in the tile share one frequency row.
    cos = tl.load(Cos + pos * stride_ct + pair * stride_cd, pair < PAIRS, 1).to(tl.float32)
    sin = tl.load(Sin + pos * stride_st + pair * stride_sd, pair < PAIRS, 0).to(tl.float32)
    out_real = real * cos[None, :] + imag * sin[None, :]
    out_imag = imag * cos[None, :] - real * sin[None, :]
    if PACKED:
        rotated = tl.join(out_real, out_imag)
        tl.store(X + offset, tl.reshape(rotated, (BLOCK_HEADS, 2 * BLOCK_PAIRS)), dim_mask)
    else:
        tl.store(X + offset, out_real, mask=pair_mask)
        tl.store(X + offset + stride_xd, out_imag, mask=pair_mask)


@torch.no_grad()
def inverse_rotary_emb(
    x: torch.Tensor, cos_table: torch.Tensor, sin_table: torch.Tensor, position_ids: torch.Tensor
) -> None:
    """Apply inverse interleaved RoPE in place using each token's absolute position."""
    tokens, heads, dim = x.shape
    if x.numel() == 0 or cos_table.numel() == 0 or sin_table.numel() == 0 or position_ids.numel() == 0:
        return
    packed = x.dtype == torch.bfloat16 and dim == 64 and x.stride(-1) == 1
    block_heads = min(triton.next_power_of_2(heads), 16 if packed else 4)
    head_tiles = triton.cdiv(heads, block_heads)
    _inverse_rotary_kernel[(tokens * head_tiles,)](
        x,
        cos_table,
        sin_table,
        position_ids,
        *x.stride(),
        *cos_table.stride(),
        *sin_table.stride(),
        position_ids.stride(0),
        HEADS=heads,
        HEAD_TILES_PER_TOKEN=head_tiles,
        PAIRS=dim // 2,
        BLOCK_HEADS=block_heads,
        BLOCK_PAIRS=triton.next_power_of_2(dim // 2),
        PACKED=packed,
        num_warps=min(4, block_heads),
    )
