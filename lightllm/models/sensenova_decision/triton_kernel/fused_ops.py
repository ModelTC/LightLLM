"""Fused Triton kernels tailored for stateless prefill-only SenseNova-Decision-4B.

1. ``fused_causal_conv1d_split_qk_l2norm_v``:
   Fuses 6 separate GDN prefill memory passes into 1 kernel launch per layer:
     - strided transpose [T, 8192] -> [8192, T]
     - varlen depthwise causal conv1d (width=4, zero initial state) + SiLU
     - strided transpose [8192, T] -> [T, 8192]
     - contiguous split into Q [1, T, H_k, D], K [1, T, H_k, D], V [1, T, H_v, D]
     - L2 normalization of Q and K along head dim D
   Reduces GDN pre-chunk HBM traffic by ~4.5x (144 KB/tok -> 32 KB/tok) and eliminates
   120 kernel launches per forward pass across 24 GDN layers.

2. ``fused_add_rmsnorm_fwd`` & ``rmsnorm_single_pass_fwd``:
   Single-pass int64-indexed Triton RMSNorm and fused residual-add + RMSNorm kernels
   (safe up to 256K+ tokens). Eliminates separate residual-add HBM passes and double reads.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.index import (
    prepare_chunk_indices,
)


@triton.jit
def _fused_conv1d_split_qk_l2norm_v_kernel(
    X,  # [T, qkv_dim], stride (stride_xt, 1)
    W,  # [qkv_dim, 4], stride (stride_wc, stride_ww)
    B,  # [qkv_dim] or dummy
    Q,  # [T, H_k, D] contiguous
    K,  # [T, H_k, D] contiguous
    V,  # [T, H_v, D] contiguous
    cu_seqlens,  # [N + 1] int32
    chunk_indices,  # [NT, 2] int32
    stride_xt: tl.int64,
    stride_wc: tl.int64,
    stride_ww: tl.int64,
    eps,
    H_K: tl.constexpr,
    H_V: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    SUB_BT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_SILU: tl.constexpr,
):
    pid_chunk = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    i_n = tl.load(chunk_indices + pid_chunk * 2).to(tl.int64)
    i_c = tl.load(chunk_indices + pid_chunk * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)

    t_chunk_start = bos + i_c * BT
    offs_d = tl.arange(0, D).to(tl.int64)
    chan = pid_h * D + offs_d

    # Load depthwise conv weights [4, D] once per chunk-head block (fits in registers)
    w_base = chan * stride_wc
    w0 = tl.load(W + w_base + 0 * stride_ww).to(tl.float32)
    w1 = tl.load(W + w_base + 1 * stride_ww).to(tl.float32)
    w2 = tl.load(W + w_base + 2 * stride_ww).to(tl.float32)
    w3 = tl.load(W + w_base + 3 * stride_ww).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(B + chan).to(tl.float32)
    else:
        bias = tl.zeros([D], dtype=tl.float32)

    is_q = pid_h < H_K
    is_k = (pid_h >= H_K) & (pid_h < 2 * H_K)
    needs_l2norm = pid_h < 2 * H_K

    for sub in tl.static_range(0, BT, SUB_BT):
        t = t_chunk_start + sub + tl.arange(0, SUB_BT).to(tl.int64)
        valid_t = t < eos

        # Load x[t-3], x[t-2], x[t-1], x[t] with coalesced D=128 vector loads (hits L1)
        t0 = t - 3
        m0 = (t0 >= bos) & (t0 < eos)
        x0 = tl.load(X + t0[:, None] * stride_xt + chan[None, :], mask=m0[:, None], other=0.0).to(tl.float32)

        t1 = t - 2
        m1 = (t1 >= bos) & (t1 < eos)
        x1 = tl.load(X + t1[:, None] * stride_xt + chan[None, :], mask=m1[:, None], other=0.0).to(tl.float32)

        t2 = t - 1
        m2 = (t2 >= bos) & (t2 < eos)
        x2 = tl.load(X + t2[:, None] * stride_xt + chan[None, :], mask=m2[:, None], other=0.0).to(tl.float32)

        x3 = tl.load(X + t[:, None] * stride_xt + chan[None, :], mask=valid_t[:, None], other=0.0).to(tl.float32)

        acc = bias[None, :] + w0[None, :] * x0 + w1[None, :] * x1 + w2[None, :] * x2 + w3[None, :] * x3

        if USE_SILU:
            y = acc * tl.sigmoid(acc)
        else:
            y = acc

        if needs_l2norm:
            rstd = tl.rsqrt(tl.sum(y * y, axis=1) + eps)
            y = y * rstd[:, None]

        if is_q:
            q_off = (t[:, None] * H_K + pid_h) * D + offs_d[None, :]
            tl.store(Q + q_off, y.to(Q.dtype.element_ty), mask=valid_t[:, None])
        elif is_k:
            k_h = pid_h - H_K
            k_off = (t[:, None] * H_K + k_h) * D + offs_d[None, :]
            tl.store(K + k_off, y.to(K.dtype.element_ty), mask=valid_t[:, None])
        else:
            v_h = pid_h - 2 * H_K
            v_off = (t[:, None] * H_V + v_h) * D + offs_d[None, :]
            tl.store(V + v_off, y.to(V.dtype.element_ty), mask=valid_t[:, None])


def fused_causal_conv1d_split_qk_l2norm_v(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    activation: str = "silu",
    eps: float = 1e-6,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused varlen depthwise causal_conv1d(W=4) + SiLU + split(Q,K,V) + L2Norm(Q,K).

    Args:
        mixed_qkv: ``[T, (2*H_k + H_v)*D]`` with ``stride(-1) == 1`` (may be a strided slice).
        weight: ``[qkv_dim, 4]`` conv1d weight.
        bias: Optional ``[qkv_dim]`` bias.
        cu_seqlens: ``[B + 1]`` int32 cumulative sequence lengths.
        num_k_heads: Number of K (and Q) heads (per TP rank).
        num_v_heads: Number of V heads (per TP rank).
        head_dim: Head dimension (must be a power of 2, e.g. 128).

    Returns:
        ``(q, k, v)`` contiguous tensors of shapes ``[1, T, H_k, D]``, ``[1, T, H_k, D]``,
        and ``[1, T, H_v, D]``.
    """
    assert mixed_qkv.dim() == 2 and mixed_qkv.stride(1) == 1
    assert weight.shape[1] == 4, f"Expected conv width 4, got {weight.shape}"
    assert (head_dim & (head_dim - 1)) == 0, f"head_dim must be power of 2, got {head_dim}"

    T = mixed_qkv.shape[0]
    dtype = mixed_qkv.dtype
    device = mixed_qkv.device

    q = torch.empty((1, T, num_k_heads, head_dim), dtype=dtype, device=device)
    k = torch.empty((1, T, num_k_heads, head_dim), dtype=dtype, device=device)
    v = torch.empty((1, T, num_v_heads, head_dim), dtype=dtype, device=device)
    if T == 0:
        return q, k, v

    # Reuse the exact chunk_indices tensor cached by FLA chunk_gated_delta_rule_fwd (chunk_size=64)
    chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = chunk_indices.shape[0]
    total_heads = 2 * num_k_heads + num_v_heads

    has_bias = bias is not None
    bias_tensor = bias if has_bias else weight  # dummy valid ptr when HAS_BIAS=False
    use_silu = activation in ("silu", "swish")

    _fused_conv1d_split_qk_l2norm_v_kernel[(NT, total_heads)](
        mixed_qkv,
        weight,
        bias_tensor,
        q,
        k,
        v,
        cu_seqlens,
        chunk_indices,
        mixed_qkv.stride(0),
        weight.stride(0),
        weight.stride(1),
        eps,
        H_K=num_k_heads,
        H_V=num_v_heads,
        D=head_dim,
        BT=chunk_size,
        SUB_BT=16,
        HAS_BIAS=has_bias,
        USE_SILU=use_silu,
        num_warps=4,
        num_stages=2,
    )
    return q, k, v


@triton.jit
def _fused_add_rmsnorm_kernel(
    DELTA,  # [M, N] (input delta to add)
    RESIDUAL,  # [M, N] (updated in-place: residual += delta)
    OUT,  # [M, N] (normalized output; may alias DELTA)
    WEIGHT,  # [N]
    stride_d: tl.int64,
    stride_r: tl.int64,
    stride_o: tl.int64,
    N: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    d = tl.load(DELTA + row * stride_d + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(RESIDUAL + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    x = r + d
    tl.store(RESIDUAL + row * stride_r + cols, x.to(RESIDUAL.dtype.element_ty), mask=mask)

    # Match PyTorch/LightLLM RMSNorm precision: cast residual back to input dtype before norm
    x_bf = x.to(RESIDUAL.dtype.element_ty).to(tl.float32)
    var = tl.sum(x_bf * x_bf, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(WEIGHT + cols, mask=mask, other=0.0).to(tl.float32)
    y = x_bf * rstd * w
    tl.store(OUT + row * stride_o + cols, y.to(OUT.dtype.element_ty), mask=mask)


def fused_add_rmsnorm_fwd(
    delta: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place ``residual += delta`` fused with single-pass RMSNorm(residual, weight, eps).

    ``out`` may alias ``delta`` to avoid allocating a temporary tensor.
    """
    d_2d = delta.view(-1, delta.shape[-1])
    r_2d = residual.view(-1, residual.shape[-1])
    if out is None:
        out = torch.empty_like(d_2d)
    o_2d = out.view(-1, out.shape[-1])
    M, N = d_2d.shape
    if M == 0:
        return out
    block_size = triton.next_power_of_2(N)
    _fused_add_rmsnorm_kernel[(M,)](
        d_2d,
        r_2d,
        o_2d,
        weight,
        d_2d.stride(0),
        r_2d.stride(0),
        o_2d.stride(0),
        N=N,
        eps=eps,
        BLOCK_SIZE=block_size,
        num_warps=4 if block_size <= 4096 else 8,
    )
    return out


@triton.jit
def _rmsnorm_single_pass_kernel(
    X,
    OUT,
    WEIGHT,
    stride_x: tl.int64,
    stride_o: tl.int64,
    N: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(WEIGHT + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(OUT + row * stride_o + cols, y.to(OUT.dtype.element_ty), mask=mask)


def rmsnorm_single_pass_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-pass int64-indexed Triton RMSNorm (1 HBM read instead of 2)."""
    x_2d = x.view(-1, x.shape[-1])
    if out is None:
        out = torch.empty_like(x_2d)
    o_2d = out.view(-1, out.shape[-1])
    M, N = x_2d.shape
    if M == 0:
        return out
    block_size = triton.next_power_of_2(N)
    _rmsnorm_single_pass_kernel[(M,)](
        x_2d,
        o_2d,
        weight,
        x_2d.stride(0),
        o_2d.stride(0),
        N=N,
        eps=eps,
        BLOCK_SIZE=block_size,
        num_warps=4 if block_size <= 4096 else 8,
    )
    return out
