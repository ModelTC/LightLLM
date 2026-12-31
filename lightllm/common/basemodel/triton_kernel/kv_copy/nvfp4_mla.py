"""稠密 MLA 的索引式 block16 NVFP4 写入算子，末尾保留可选原精度 RoPE。"""

import torch
import triton
import triton.language as tl

from lightllm.platform import assert_on_device

from .nvfp4 import encode_e2m1


@torch.no_grad()
def quantize_nvfp4_mla(
    kv: torch.Tensor,
    token_indices: torch.Tensor,
    out: torch.Tensor,
    rope_dim: int = 0,
) -> None:
    """将 MLA 压缩 latent 按 16 元素分组动态量化为 E2M1/E4M3，并按索引写入物理缓存槽位。

    Args:
        kv: 原精度输入张量，形状 ``[num_tokens, 1, dim + rope_dim]``，dtype 为 FP16/BF16。
        token_indices: 目标物理槽位索引，形状 ``[num_tokens]``，dtype 为 int32/int64。
        out: 目标打包字节缓存，形状 ``[slots, 1, dim // 2 + dim // 16 + rope_dim * 2]``，dtype 为 uint8。
        rope_dim: 末尾保留原始精度的 RoPE 通道数，可为 0。
    """
    assert_on_device(tensor=kv, name="kv")
    assert_on_device(tensor=token_indices, name="token_indices")
    assert_on_device(tensor=out, name="out")
    assert kv.device == token_indices.device == out.device
    assert kv.ndim == out.ndim == 3 and kv.shape[1] == out.shape[1] == 1
    assert kv.dtype in (torch.bfloat16, torch.float16) and out.dtype == torch.uint8
    assert token_indices.ndim == 1 and token_indices.dtype in (torch.int32, torch.int64)
    assert kv.shape[0] == token_indices.numel() and out.stride(-1) == 1
    dim = kv.shape[-1] - rope_dim
    assert dim > 0 and dim % 32 == 0 and rope_dim >= 0
    assert out.shape[-1] == dim // 2 + dim // 16 + rope_dim * 2
    assert out.data_ptr() % 2 == out.stride(0) % 2 == 0
    if token_indices.numel():
        _quantize_mla[(kv.shape[0],)](
            kv_ptr=kv,
            kv_stride_t=kv.stride(0),
            kv_stride_d=kv.stride(2),
            indices_ptr=token_indices,
            indices_stride=token_indices.stride(0),
            out_ptr=out,
            out_stride_t=out.stride(0),
            DIM=dim,
            ROPE=rope_dim,
            GROUPS=triton.next_power_of_2(dim // 16),
            RB=triton.next_power_of_2(max(rope_dim, 1)),
        )


@triton.jit
def _quantize_mla(
    kv_ptr: tl.tensor,
    kv_stride_t: int,
    kv_stride_d: int,
    indices_ptr: tl.tensor,
    indices_stride: int,
    out_ptr: tl.tensor,
    out_stride_t: tl.constexpr,
    DIM: tl.constexpr,
    ROPE: tl.constexpr,
    GROUPS: tl.constexpr,
    RB: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, GROUPS)
    pair = tl.arange(0, 8)
    d = group[:, None] * 16 + pair[None, :] * 2
    kv_base = kv_ptr + token * tl.cast(kv_stride_t, tl.int64)
    x0 = tl.load(kv_base + d * kv_stride_d, d < DIM, 0).to(tl.float32)
    x1 = tl.load(kv_base + (d + 1) * kv_stride_d, d < DIM, 0).to(tl.float32)
    amax = tl.max(tl.maximum(tl.abs(x0), tl.abs(x1)), 1)
    scale = tl.minimum(amax * (1.0 / 6.0), 448.0).to(tl.float8e4nv)
    inverse = tl.where(amax != 0, tl.minimum(tl.div_rn(1.0, scale.to(tl.float32)), 3.4028234663852886e38), 0.0)
    packed = encode_e2m1(value=x0 * inverse[:, None]) | (encode_e2m1(value=x1 * inverse[:, None]) << 4)
    slot = tl.load(indices_ptr + token * tl.cast(indices_stride, tl.int64))
    row = out_ptr + slot * tl.cast(out_stride_t, tl.int64)
    tl.store(row + d // 2, packed, d < DIM)
    tl.store(row + DIM // 2 + group, scale.to(tl.uint8, bitcast=True), group < DIM // 16)
    if ROPE:
        r = tl.arange(0, RB)
        value = tl.load(kv_base + (DIM + r) * kv_stride_d, r < ROPE, 0)
        rope_out = (row + DIM // 2 + DIM // 16).to(tl.pointer_type(kv_ptr.dtype.element_ty))
        tl.store(rope_out + r, value, r < ROPE)
