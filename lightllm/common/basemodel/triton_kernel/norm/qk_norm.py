import torch

import triton
import triton.language as tl


def _heads_per_program(x, rows, heads, dim):
    if x.dtype in (torch.float16, torch.bfloat16) and dim in (64, 128) and heads >= 4 and rows * heads >= 2048:
        return 8
    return 1


@triton.jit
def _norm_heads(
    X,
    W,
    row_stride,
    col_stride,
    group,
    eps,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
    FP32_MULTIPLY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = group * TILE + tl.arange(0, TILE)
    cols = tl.arange(0, DIM)
    offsets = row * row_stride + (heads[:, None] * DIM + cols[None, :]) * col_stride
    valid = heads[:, None] < HEADS
    x = tl.load(X + offsets, mask=valid, other=0.0).to(tl.float32)
    rstd = 1 / tl.sqrt(tl.sum(x * x, axis=1) / DIM + eps)
    weight = tl.load(W + cols)
    normalized = x * rstd[:, None]
    if FP32_MULTIPLY:
        weight = weight.to(tl.float32)
    else:
        normalized = normalized.to(X.dtype.element_ty)
    tl.store(X + offsets, normalized * weight[None, :], mask=valid)


@triton.jit
def _rms_norm_fwd_fused(
    X,
    W,
    row_stride,
    col_stride,
    eps,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    _norm_heads(X, W, row_stride, col_stride, tl.program_id(1), eps, HEADS, DIM, TILE, True)


def qk_rmsnorm_forward(x: torch.Tensor, weight: torch.Tensor, eps):
    """
    This function is used to perform in-place RMSNorm on the input tensor,
    and to adapt the head_dim norm for Qwen3 MoE and the splited qk tensor layout.
    x: (M, N)
    weight: (head_dim,)
    eps: float
    return: x
    """
    assert weight.is_contiguous()
    # reshape input data into 2D tensor
    x_arg = x.view(-1, x.shape[-1])
    M, N = x_arg.shape
    head_dim = weight.shape[0]
    assert x.shape[-1] % head_dim == 0
    BLOCK_SIZE = triton.next_power_of_2(head_dim)
    assert BLOCK_SIZE <= head_dim, "head_dim must be the power of 2"
    # enqueue kernel
    heads = N // head_dim
    tile = _heads_per_program(x, M, heads, head_dim)
    _rms_norm_fwd_fused[(M, triton.cdiv(heads, tile))](
        x_arg,
        weight,
        x_arg.stride(0),
        x_arg.stride(1),
        eps,
        heads,
        head_dim,
        tile,
        num_warps=4,
    )
    return x


@triton.jit
def _qk_rms_norm_fused_kernel(
    # Q Pointers & Strides
    Q_ptr,
    WQ_ptr,
    stride_q_row,
    stride_q_col,
    # K Pointers & Strides
    K_ptr,
    WK_ptr,
    stride_k_row,
    stride_k_col,
    eps,
    # Dimensions
    num_heads_q: tl.constexpr,
    num_heads_k: tl.constexpr,
    head_dim: tl.constexpr,
    Q_TILE: tl.constexpr,
    K_TILE: tl.constexpr,
    FP32_MULTIPLY: tl.constexpr,
):
    group = tl.program_id(1)
    # Q and K can have different head counts, pitches and tile sizes.
    if group < tl.cdiv(num_heads_q, Q_TILE):
        _norm_heads(Q_ptr, WQ_ptr, stride_q_row, stride_q_col, group, eps, num_heads_q, head_dim, Q_TILE, FP32_MULTIPLY)
    else:
        k_group = group - tl.cdiv(num_heads_q, Q_TILE)
        _norm_heads(
            K_ptr, WK_ptr, stride_k_row, stride_k_col, k_group, eps, num_heads_k, head_dim, K_TILE, FP32_MULTIPLY
        )


def qk_rmsnorm_fused_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    eps: float = 1e-6,
    fp32_multiply: bool = False,
):
    """
    In-place RMSNorm for both Q and K in a single kernel launch.
    Supports GQA (different number of heads for Q and K).

    Args:
        q: (Total_Tokens, Hidden_Q) or (B, S, H_q, D) -> flattend to 2D inside
        k: (Total_Tokens, Hidden_K)
        w_q: (head_dim,) Scale parameter for Q
        w_k: (head_dim,) Scale parameter for K
    """
    # 1. 维度与连续性检查
    # 将输入统一视为 (Total_Tokens, Hidden_Size) 的 2D 视图
    q_view = q.view(-1, q.shape[-1])
    k_view = k.view(-1, k.shape[-1])

    assert w_q.is_contiguous() and w_k.is_contiguous()

    M = q_view.shape[0]  # Total Tokens
    assert k_view.shape[0] == M, "Q and K must have the same number of tokens"

    head_dim = w_q.shape[0]
    assert w_k.shape[0] == head_dim, "Head dim of Q and K must match"

    # 计算 Head 数量
    N_q = q_view.shape[1]
    N_k = k_view.shape[1]

    assert N_q % head_dim == 0
    assert N_k % head_dim == 0

    num_heads_q = N_q // head_dim
    num_heads_k = N_k // head_dim

    # 2. Block Size 设置
    BLOCK_SIZE = triton.next_power_of_2(head_dim)
    assert BLOCK_SIZE == head_dim, "Currently only supports head_dim power of 2 (e.g., 64, 128)"

    # 3. 启动 Kernel
    # Grid: (Token数量, Q头数 + K头数)
    q_tile = _heads_per_program(q, M, num_heads_q, head_dim)
    k_tile = _heads_per_program(k, M, num_heads_k, head_dim)
    grid = (M, triton.cdiv(num_heads_q, q_tile) + triton.cdiv(num_heads_k, k_tile))

    _qk_rms_norm_fused_kernel[grid](
        q_view,
        w_q,
        q_view.stride(0),
        q_view.stride(1),
        k_view,
        w_k,
        k_view.stride(0),
        k_view.stride(1),
        num_heads_q=num_heads_q,
        head_dim=head_dim,
        eps=eps,
        FP32_MULTIPLY=fp32_multiply,
        num_heads_k=num_heads_k,
        Q_TILE=q_tile,
        K_TILE=k_tile,
        num_warps=4,
    )

    return q, k
