"""Fused NVFP4 block16 quantization and indexed KV writes."""

import torch
import triton
import triton.language as tl


@triton.jit
def encode_e2m1(value):
    value = value.to(tl.float32)
    magnitude = tl.abs(value)
    code = (
        (magnitude > 0.25).to(tl.int32)
        + (magnitude >= 0.75).to(tl.int32)
        + (magnitude > 1.25).to(tl.int32)
        + (magnitude >= 1.75).to(tl.int32)
        + (magnitude > 2.5).to(tl.int32)
        + (magnitude >= 3.5).to(tl.int32)
        + (magnitude > 5.0).to(tl.int32)
    )
    sign = (value.to(tl.uint32, bitcast=True) >> 28) & 8
    return (code | sign).to(tl.uint8)


@triton.jit
def _quantize_mla(
    X,
    Indices,
    Out,
    XS: tl.constexpr,
    OS: tl.constexpr,
    IS: tl.constexpr,
    DIM: tl.constexpr,
    GROUPS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, GROUPS)
    pair = tl.arange(0, 8)
    d = group[:, None] * 16 + pair[None, :] * 2
    x0 = tl.load(X + token * XS[0] + d * XS[2], d < DIM, 0).to(tl.float32)
    x1 = tl.load(X + token * XS[0] + (d + 1) * XS[2], d < DIM, 0).to(tl.float32)
    amax = tl.max(tl.maximum(tl.abs(x0), tl.abs(x1)), 1)
    scale = tl.minimum(amax / 6.0, 448.0).to(tl.float8e4nv)
    inverse = tl.where(amax != 0, tl.minimum(tl.div_rn(1.0, scale.to(tl.float32)), 3.4028234663852886e38), 0.0)
    packed = encode_e2m1(x0 * inverse[:, None]) | (encode_e2m1(x1 * inverse[:, None]) << 4)
    slot = tl.load(Indices + token * IS).to(tl.int64)
    row = Out + slot * OS
    tl.store(row + d // 2, packed, d < DIM)
    tl.store(row + DIM // 2 + group, scale.to(tl.uint8, bitcast=True), group < DIM // 16)


@torch.no_grad()
def write_nvfp4_packed_kv(kv: torch.Tensor, token_indices: torch.Tensor, packed_kv: torch.Tensor) -> None:
    """Write only the latent payload. The strided indexer and padding stay intact."""
    assert kv.is_cuda and kv.device == token_indices.device == packed_kv.device
    assert kv.shape == (token_indices.numel(), 1, 512) and kv.dtype == torch.bfloat16
    assert token_indices.ndim == 1 and token_indices.dtype in (torch.int32, torch.int64)
    assert packed_kv.shape[1:] == (1, 288) and packed_kv.stride(-1) == 1 and packed_kv.dtype == torch.uint8
    if token_indices.numel():
        _quantize_mla[(kv.shape[0],)](
            kv, token_indices, packed_kv, kv.stride(), packed_kv.stride(0), token_indices.stride(0), 512, 32
        )
