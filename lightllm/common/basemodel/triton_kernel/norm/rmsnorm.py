import torch

import triton
import triton.language as tl
import os

rmsnorm_num_warps = int(os.getenv("RMSNORM_WARPS", "8"))


@triton.jit
def _rms_norm_fwd_fused(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    x_stride0,  # how much to increase the pointer when moving by 1 row
    x_stride1,
    y_stride0,
    y_stride1,
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    HAS_WEIGHT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    row = tl.program_id(0)
    Y += row * y_stride0
    X += row * x_stride0
    # Compute variance
    _var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + cols * x_stride1, mask=cols < N, other=0.0).to(tl.float32)
        _var += x * x
    var = tl.sum(_var, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    # Normalize and optionally apply linear transformation
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        if HAS_WEIGHT:
            w = tl.load(W + cols, mask=mask).to(tl.float32)
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = x * rstd
        y = x_hat
        if HAS_WEIGHT:
            y = x_hat * w
        # Write output
        tl.store(Y + cols * y_stride1, y.to(Y.dtype.element_ty), mask=mask)


def rmsnorm_forward(x: torch.Tensor, weight: torch.Tensor, eps: float, out=None):
    # allocate output
    y = torch.empty_like(x) if out is None else out
    # reshape input data into 2D tensor
    x_arg = x.view(-1, x.shape[-1])
    y_arg = y.view(-1, x.shape[-1])
    assert x_arg.shape == y_arg.shape
    if weight is not None:
        assert x_arg.shape[-1] == weight.shape[0]
    assert y.data_ptr() == y_arg.data_ptr()
    M, N = x_arg.shape
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
    # print("BLOCK_SIZE:", BLOCK_SIZE)
    if N > BLOCK_SIZE:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # Head normalization in long prefills has many short rows. Keep each tile
    # in registers and share the scale vector across those rows.
    if (
        M >= 2048
        and 32 <= N <= 512
        and x.dtype in (torch.float16, torch.bfloat16)
        and x_arg.stride(1) == 1
        and y_arg.stride(1) == 1
        and (weight is None or weight.is_contiguous())
    ):
        block_rows = min(16, max(4, 1024 // BLOCK_SIZE))
        _rms_norm_short_rows[(triton.cdiv(M, block_rows),)](
            x=x_arg,
            x_stride_m=x_arg.stride(0),
            y=y_arg,
            y_stride_m=y_arg.stride(0),
            weight=weight,
            m=M,
            n=N,
            eps=eps,
            BLOCK_M=block_rows,
            BLOCK_N=BLOCK_SIZE,
            num_warps=rmsnorm_num_warps,
        )
        return y
    # heuristics for number of warps
    if BLOCK_SIZE > 16384:
        BLOCK_SIZE = 16384
    # enqueue kernel
    _rms_norm_fwd_fused[(M,)](
        x_arg,
        y_arg,
        weight,
        x_arg.stride(0),
        x_arg.stride(1),
        y_arg.stride(0),
        y_arg.stride(1),
        N,
        eps,
        HAS_WEIGHT=weight is not None,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=rmsnorm_num_warps,
    )
    return y


@triton.jit
def _rms_norm_short_rows(
    x,
    x_stride_m,
    y,
    y_stride_m,
    weight,
    m,
    n,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < m) & (cols[None, :] < n)
    offsets = rows[:, None] * x_stride_m.to(tl.int64) + cols[None, :]
    values = tl.load(x + offsets, mask=mask, other=0.0).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(values * values, axis=1) / n + eps)
    result = values * inv[:, None]
    if weight is not None:
        scale = tl.load(weight + cols, mask=cols < n, other=0.0).to(tl.float32)
        result *= scale[None, :]
    out_offsets = rows[:, None] * y_stride_m.to(tl.int64) + cols[None, :]
    tl.store(y + out_offsets, result, mask=mask)


@triton.jit
def _grouped_gemma_rmsnorm(
    input_ptr,
    norm_weight_ptr,
    output_ptr,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    RMS_NORM_EPS: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    row = tl.program_id(0)
    branch = tl.program_id(1)
    col = tl.arange(0, BLOCK_HIDDEN)
    offset = row * NUM_STREAMS * HIDDEN_SIZE + branch * HIDDEN_SIZE + col
    x = tl.load(input_ptr + offset, col < HIDDEN_SIZE, other=0).to(tl.float32)
    weight = tl.load(norm_weight_ptr + branch * HIDDEN_SIZE + col, col < HIDDEN_SIZE, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN_SIZE + RMS_NORM_EPS)
    tl.store(output_ptr + offset, (x * inv) * (1.0 + weight), col < HIDDEN_SIZE)


def grouped_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, branches: int, eps: float) -> torch.Tensor:
    output = torch.empty_like(x)
    rows = x.numel() // x.shape[-1]
    dim = x.shape[-1] // branches
    if rows:
        _grouped_gemma_rmsnorm[(rows, branches)](
            x, weight, output, dim, branches, eps, triton.next_power_of_2(dim), enable_fp_fusion=False
        )
    return output


def torch_rms_norm(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def test_rms_norm(M, N, dtype, eps=1e-5, device="cuda"):
    # create data
    x_shape = (M, N)
    w_shape = (x_shape[-1],)
    weight = torch.rand(w_shape, dtype=dtype, device="cuda")
    x = -2.3 + 0.5 * torch.randn(x_shape, dtype=dtype, device="cuda")
    # forward pass
    y_tri = rmsnorm_forward(x, weight, eps)
    y_ref = torch_rms_norm(x.to(torch.float32), weight.to(torch.float32), eps).to(dtype)

    # compare
    print("type:", y_tri.dtype, y_ref.dtype)
    print("max delta:", torch.max(torch.abs(y_tri - y_ref)))
    assert torch.allclose(y_tri, y_ref, atol=1e-2, rtol=0)
    return
