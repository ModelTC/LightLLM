"""Fused NVFP4 block16 quantization and indexed KV writes."""

import torch
import triton
import triton.language as tl


@triton.jit
def encode_e2m1(value: tl.tensor):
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
def decode_e2m1(packed: tl.tensor, feature_offsets: tl.tensor):
    code = (packed >> ((feature_offsets & 1) * 4)) & 15
    magnitude = code & 7
    bits = tl.where(magnitude < 2, magnitude * 0x3F00, (magnitude << 6) + 0x3F00)
    bits = bits | ((code & 8).to(tl.uint16) << 12)
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@torch.no_grad()
def quantize_nvfp4_kv(kv: torch.Tensor, token_indices: torch.Tensor, k_out: torch.Tensor, v_out: torch.Tensor):
    assert kv.is_cuda and token_indices.is_cuda and k_out.is_cuda and v_out.is_cuda
    assert kv.ndim == 3 and kv.dtype in (torch.bfloat16, torch.float16)
    assert token_indices.ndim == 1 and token_indices.dtype in (torch.int32, torch.int64)
    count, both_heads, dim = kv.shape
    heads = k_out.shape[1]
    assert dim % 16 == 0 and both_heads == 2 * heads and count == token_indices.numel()
    assert k_out.shape == v_out.shape and k_out.shape[2] == dim // 2 + dim // 16
    assert k_out.dtype == v_out.dtype == torch.uint8
    if count:
        _quantize[(count, heads)](
            kv=kv,
            kv_stride_t=kv.stride(0),
            kv_stride_h=kv.stride(1),
            kv_stride_d=kv.stride(2),
            indices=token_indices,
            indices_stride=token_indices.stride(0),
            k=k_out,
            k_stride_t=k_out.stride(0),
            k_stride_h=k_out.stride(1),
            k_stride_d=k_out.stride(2),
            v=v_out,
            v_stride_t=v_out.stride(0),
            v_stride_h=v_out.stride(1),
            v_stride_d=v_out.stride(2),
            count=count,
            HEADS=heads,
            DIM=dim,
            GROUPS=triton.next_power_of_2(dim // 16),
            num_warps=4,
        )


@triton.jit(do_not_specialize=["count"])
def _quantize(
    kv: tl.tensor,
    kv_stride_t: int,
    kv_stride_h: int,
    kv_stride_d: int,
    indices: tl.tensor,
    indices_stride: int,
    k: tl.tensor,
    k_stride_t: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_d: tl.constexpr,
    v: tl.tensor,
    v_stride_t: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_d: tl.constexpr,
    count: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    GROUPS: tl.constexpr,
):
    token, head = tl.program_id(0).to(tl.int64), tl.program_id(1)
    group = tl.arange(0, GROUPS)
    pair = tl.arange(0, 8)
    d = group[:, None] * 16 + pair[None, :] * 2
    valid = (token < count) & (d < DIM)
    offset = token * kv_stride_t + head * kv_stride_h + d * kv_stride_d
    k0 = tl.load(kv + offset, valid, other=0).to(tl.float32)
    k1 = tl.load(kv + offset + kv_stride_d, valid, other=0).to(tl.float32)
    v0 = tl.load(kv + offset + HEADS * kv_stride_h, valid, other=0).to(tl.float32)
    v1 = tl.load(kv + offset + HEADS * kv_stride_h + kv_stride_d, valid, other=0).to(tl.float32)
    ka = tl.max(tl.maximum(tl.abs(k0), tl.abs(k1)), 1)
    va = tl.max(tl.maximum(tl.abs(v0), tl.abs(v1)), 1)
    # Saturate E4M3 block scales, then normalize using a finite FP32 reciprocal.
    ksf = tl.minimum(ka * (1.0 / 6.0), 448.0).to(tl.float8e4nv)
    vsf = tl.minimum(va * (1.0 / 6.0), 448.0).to(tl.float8e4nv)
    ki = tl.where(ka != 0, tl.minimum(tl.div_rn(1.0, ksf.to(tl.float32)), 3.4028234663852886e38), 0.0)
    vi = tl.where(va != 0, tl.minimum(tl.div_rn(1.0, vsf.to(tl.float32)), 3.4028234663852886e38), 0.0)
    ks, vs = ksf.to(tl.uint8, bitcast=True), vsf.to(tl.uint8, bitcast=True)
    kp = encode_e2m1(value=k0 * ki[:, None]) | (encode_e2m1(value=k1 * ki[:, None]) << 4)
    vp = encode_e2m1(value=v0 * vi[:, None]) | (encode_e2m1(value=v1 * vi[:, None]) << 4)
    slot = tl.load(indices + token * indices_stride)
    ks0 = tl.cast(k_stride_t, tl.int64)
    vs0 = tl.cast(v_stride_t, tl.int64)
    tl.store(k + slot * ks0 + head * k_stride_h + (d // 2) * k_stride_d, kp, valid)
    tl.store(v + slot * vs0 + head * v_stride_h + (d // 2) * v_stride_d, vp, valid)
    tl.store(k + slot * ks0 + head * k_stride_h + (DIM // 2 + group) * k_stride_d, ks, group < DIM // 16)
    tl.store(v + slot * vs0 + head * v_stride_h + (DIM // 2 + group) * v_stride_d, vs, group < DIM // 16)
