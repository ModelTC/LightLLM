"""In-place Qwen3 QK RMSNorm followed by full, split-half RoPE."""

import torch
import triton
import triton.language as tl


@triton.jit
def _qk_rmsnorm_rope_kernel(
    Q,
    K,
    WQ,
    WK,
    Cos,
    Sin,
    stride_q_row,
    stride_q_col,
    stride_k_row,
    stride_k_col,
    stride_cos_row,
    stride_cos_col,
    stride_sin_row,
    stride_sin_col,
    eps,
    Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    cols = tl.arange(0, HEAD_DIM)
    if head < Q_HEADS:
        ptrs = Q + row * stride_q_row + (head * HEAD_DIM + cols) * stride_q_col
        weight = tl.load(WQ + cols)
    else:
        ptrs = K + row * stride_k_row + ((head - Q_HEADS) * HEAD_DIM + cols) * stride_k_col
        weight = tl.load(WK + cols)

    x = tl.load(ptrs).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / HEAD_DIM
    rstd = 1 / tl.sqrt(variance + eps)
    # Match qk_rmsnorm_fused_forward(fp32_multiply=False), including the
    # rounding before multiplying the learned weight and before applying RoPE.
    normalized = (x * rstd).to(Q.dtype.element_ty)
    normalized = (normalized * weight).to(Q.dtype.element_ty)

    half_cols = tl.arange(0, HEAD_DIM // 2)
    low = tl.gather(normalized, half_cols, axis=0)
    high = tl.gather(normalized, half_cols + HEAD_DIM // 2, axis=0)
    cos = tl.load(Cos + row * stride_cos_row + half_cols * stride_cos_col)
    sin = tl.load(Sin + row * stride_sin_row + half_cols * stride_sin_col)
    # Keep the operand order and dtype of rotary_emb_fwd for both halves.
    out_low = low * cos - high * sin
    out_high = low * sin + high * cos
    low_ptrs = tl.gather(ptrs, half_cols, axis=0)
    high_ptrs = tl.gather(ptrs, half_cols + HEAD_DIM // 2, axis=0)
    tl.store(low_ptrs, out_low)
    tl.store(high_ptrs, out_high)


@torch.no_grad()
def qk_rmsnorm_rope_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
):
    """Normalize and rotate Q/K in one launch, returning the original tensors.

    Q/K are non-overlapping 2D views [tokens, heads * head_dim]. Different
    Q/K head counts and strided KV slices are supported; V is never written.
    Weights are contiguous [head_dim] tensors. Cos/sin are [tokens, head_dim/2]
    with independent strides. All inputs must share a CUDA device and FP16 or
    BF16 dtype. Only full split-half RoPE and head dimensions 64/128/256 are
    supported. This implements the existing Qwen3 low-precision weight multiply,
    not the fp32_multiply variant used by other normalization schemes.
    """
    assert q.ndim == k.ndim == 2
    assert w_q.ndim == w_k.ndim == 1
    assert cos.ndim == sin.ndim == 2
    assert q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
    assert all(t.device == q.device and t.dtype == q.dtype for t in (k, w_q, w_k, cos, sin))
    head_dim = w_q.numel()
    assert head_dim in (64, 128, 256), "Supported head dimensions are 64, 128 and 256"
    assert w_k.numel() == head_dim and w_q.is_contiguous() and w_k.is_contiguous()
    tokens = q.shape[0]
    assert k.shape[0] == tokens
    assert q.shape[1] > 0 and q.shape[1] % head_dim == 0
    assert k.shape[1] > 0 and k.shape[1] % head_dim == 0
    assert cos.shape == sin.shape == (tokens, head_dim // 2)
    for tensor in (q, k):
        assert tensor.stride(1) > 0
        assert tensor.stride(0) >= (tensor.shape[1] - 1) * tensor.stride(1) + 1
    if tokens == 0:
        return q, k

    _qk_rmsnorm_rope_kernel[(tokens, (q.shape[1] + k.shape[1]) // head_dim)](
        q,
        k,
        w_q,
        w_k,
        cos,
        sin,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        cos.stride(0),
        cos.stride(1),
        sin.stride(0),
        sin.stride(1),
        eps,
        Q_HEADS=q.shape[1] // head_dim,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return q, k
