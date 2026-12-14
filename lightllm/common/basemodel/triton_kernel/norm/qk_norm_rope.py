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
    half_cols = tl.arange(0, HEAD_DIM // 2)
    if head < Q_HEADS:
        head_ptr = Q + row * stride_q_row + head * HEAD_DIM * stride_q_col
        stride_col = stride_q_col
        weight_ptr = WQ
    else:
        head_ptr = K + row * stride_k_row + (head - Q_HEADS) * HEAD_DIM * stride_k_col
        stride_col = stride_k_col
        weight_ptr = WK

    # Each lane owns matching RoPE halves, avoiding gathers and the layout
    # conversions between HEAD_DIM and HEAD_DIM // 2 tensors.
    low_ptrs = head_ptr + half_cols * stride_col
    high_ptrs = low_ptrs + (HEAD_DIM // 2) * stride_col
    low = tl.load(low_ptrs).to(tl.float32)
    high = tl.load(high_ptrs).to(tl.float32)
    variance = (tl.sum(low * low, axis=0) + tl.sum(high * high, axis=0)) / HEAD_DIM
    rstd = 1 / tl.sqrt(variance + eps)
    # Match qk_rmsnorm_fused_forward(fp32_multiply=False), including the
    # rounding before multiplying the learned weight and before applying RoPE.
    low = (low * rstd).to(Q.dtype.element_ty)
    high = (high * rstd).to(Q.dtype.element_ty)
    weight_low = tl.load(weight_ptr + half_cols)
    weight_high = tl.load(weight_ptr + half_cols + HEAD_DIM // 2)
    low = (low * weight_low).to(Q.dtype.element_ty)
    high = (high * weight_high).to(Q.dtype.element_ty)

    cos = tl.load(Cos + row * stride_cos_row + half_cols * stride_cos_col)
    sin = tl.load(Sin + row * stride_sin_row + half_cols * stride_sin_col)
    # Keep the operand order and dtype of rotary_emb_fwd for both halves.
    out_low = low * cos - high * sin
    out_high = low * sin + high * cos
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
        # Supported heads contain at most 128 pairs; a single warp keeps the
        # reductions and both halves local without cross-warp communication.
        num_warps=1,
    )
    return q, k
