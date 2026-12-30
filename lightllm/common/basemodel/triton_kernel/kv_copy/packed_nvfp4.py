"""NVFP4 writes into pages with separate KV-data and block-scale regions."""

import triton
import triton.language as tl

from .nvfp4 import encode_e2m1


@triton.jit
def quantize_packed_nvfp4(
    value: tl.tensor,
    BLOCK: tl.constexpr,
):
    """Quantize a vector into block16 packed E2M1 nibbles and E4M3 scale bytes."""
    pairs = tl.reshape(value, (BLOCK // 16, 8, 2))
    x0, x1 = tl.split(pairs)
    amax = tl.max(tl.maximum(tl.abs(x0), tl.abs(x1)), 1)
    scale = tl.minimum(amax / 6.0, 448.0).to(tl.float8e4nv)
    inverse = tl.where(amax != 0, tl.minimum(tl.div_rn(1.0, scale.to(tl.float32)), 3.4028234663852886e38), 0.0)
    packed = encode_e2m1(value=x0 * inverse[:, None]) | (encode_e2m1(value=x1 * inverse[:, None]) << 4)
    return packed, scale.to(tl.uint8, bitcast=True)


@triton.jit
def write_packed_nvfp4(
    packed: tl.tensor,
    scale_u8: tl.tensor,
    rotated: tl.tensor,
    out: tl.tensor,
    page_bytes: tl.constexpr,
    slot: tl.tensor,
    valid: tl.tensor,
    DIM: tl.constexpr,
    ROPE: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Store pre-quantized NVFP4 NoPE bytes, zero-padded scales, and BF16 RoPE into one page slot."""
    NOPE: tl.constexpr = DIM - ROPE
    DATA_BYTES: tl.constexpr = NOPE // 2 + ROPE * 2
    SCALE_BYTES: tl.constexpr = triton.cdiv(NOPE // 16, 8) * 8
    page = slot // PAGE_TOKENS
    token = slot % PAGE_TOKENS
    page_offset = page * tl.cast(page_bytes, tl.int64)
    data = out + page_offset + token * DATA_BYTES
    scales = out + page_offset + PAGE_TOKENS * DATA_BYTES + token * SCALE_BYTES
    group = tl.arange(0, BLOCK // 16)
    pair = tl.arange(0, 8)
    tl.store(data + group[:, None] * 8 + pair[None, :], packed, valid & (group[:, None] < NOPE // 16))
    # Scale padding is part of the byte contract and must not retain old data.
    tl.store(scales + group, scale_u8, valid & (group < NOPE // 16))
    padding = NOPE // 16 + tl.arange(0, 8)
    tl.store(scales + padding, 0, valid & (padding < SCALE_BYTES))
    dim = tl.arange(0, BLOCK)
    tail = (data + NOPE // 2).to(tl.pointer_type(tl.bfloat16))
    tl.store(tail + dim - NOPE, rotated.to(tl.bfloat16), valid & (dim >= NOPE) & (dim < DIM))


@triton.jit
def store_packed_nvfp4(
    value: tl.tensor,
    rotated: tl.tensor,
    out: tl.tensor,
    page_bytes: tl.constexpr,
    slot: tl.tensor,
    valid: tl.tensor,
    DIM: tl.constexpr,
    ROPE: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Encode NoPE in block16 E2M1/E4M3 and retain the rotated BF16 tail."""
    packed, scale_u8 = quantize_packed_nvfp4(value=value, BLOCK=BLOCK)
    write_packed_nvfp4(
        packed=packed,
        scale_u8=scale_u8,
        rotated=rotated,
        out=out,
        page_bytes=page_bytes,
        slot=slot,
        valid=valid,
        DIM=DIM,
        ROPE=ROPE,
        PAGE_TOKENS=PAGE_TOKENS,
        BLOCK=BLOCK,
    )
