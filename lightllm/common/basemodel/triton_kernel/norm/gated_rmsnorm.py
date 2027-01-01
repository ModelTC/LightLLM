import triton
import triton.language as tl
import torch
from lightllm.common.triton_utils.autotuner import autotune


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
    }
)
@triton.jit
def gated_rmsnorm_forward_kernel(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch (required, not optional)
    stride_x_row,  # how much to increase the pointer when moving by 1 row
    stride_y_row,
    stride_z_token,
    stride_z_head,
    M,  # number of rows in X
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    SIGMOID_GATE: tl.constexpr,
    Z_HEADS: tl.constexpr,
    ROUND_BEFORE_GATE: tl.constexpr,
):
    # Map each row independently, including tiles that cross a token boundary.
    row = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M))[:, None].to(tl.int64)
    group = tl.program_id(1)
    X = X + row * stride_x_row + group * N
    Y = Y + row * stride_y_row + group * N
    # X is flattened to [tokens * heads, N], while GDN can keep Z as a
    # zero-copy [tokens, heads, N] slice of its packed projection output.
    z_token = row // Z_HEADS
    z_head = row % Z_HEADS
    Z = Z + z_token * stride_z_token + z_head * stride_z_head + group * N
    W += group * N
    if HAS_BIAS:
        B += group * N
    # Compute variance (RMS norm doesn't use mean)
    cols = tl.arange(0, BLOCK_N)
    valid = (row < M) & (cols[None, :] < N)
    x = tl.load(X + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    if not NORM_BEFORE_GATE:
        z = tl.load(Z + cols[None, :], mask=valid, other=0.0).to(tl.float32)
        x *= tl.sigmoid(z) if SIGMOID_GATE else z * tl.sigmoid(z)
    # RMS norm: compute variance directly without mean subtraction
    var = tl.sum(x * x, axis=1) / N
    rstd = tl.rsqrt(var + eps) if ROUND_BEFORE_GATE else 1 / tl.sqrt(var + eps)
    # Normalize and apply linear transformation
    mask = cols < N
    w = tl.load(W + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + cols, mask=mask).to(tl.float32)
    # RMS norm: normalize without mean subtraction
    x_hat = x * rstd[:, None]
    if ROUND_BEFORE_GATE:
        # Qwen4 rounds the normalized value and its weighting before applying the gate.
        x_hat = x_hat.to(X.dtype.element_ty).to(tl.float32)
    y = x_hat * w + b if HAS_BIAS else x_hat * w
    if NORM_BEFORE_GATE:
        if ROUND_BEFORE_GATE:
            y = y.to(X.dtype.element_ty).to(tl.float32)
        z = tl.load(Z + cols[None, :], mask=valid, other=0.0).to(tl.float32)
        y *= tl.sigmoid(z) if SIGMOID_GATE else z * tl.sigmoid(z)
    # Write output
    tl.store(Y + cols[None, :], y, mask=valid)


def _get_gated_rmsnorm_configs():
    """Generate configurations for autotuning gated RMSNorm kernel."""
    configs = []
    # Different BLOCK_N sizes (powers of 2)
    for block_n in [64, 128, 256, 512, 1024, 2048, 4096]:
        # Different number of warps
        for num_warps in [1, 2, 4, 8]:
            # Skip configurations that are likely to be inefficient
            if block_n >= 2048 and num_warps > 4:
                continue
            if block_n <= 128 and num_warps > 2:
                continue
            configs.append({"BLOCK_N": block_n, "num_warps": num_warps})
    return configs


def _get_gated_rmsnorm_static_key(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, round_before_gate: bool = False
):
    """Generate static key for caching autotuned configurations."""
    M, N = x.shape
    key = {
        "x_dtype": str(x.dtype),
        "weight_dtype": str(weight.dtype),
        "N": N,
        "has_bias": bias is not None,
    }
    if round_before_gate:
        key["round_before_gate"] = True
    return key


@autotune(
    kernel_name="gated_rmsnorm_forward:v1",
    configs_gen_func=_get_gated_rmsnorm_configs,
    static_key_func=_get_gated_rmsnorm_static_key,
    run_key_func=lambda x: x.shape[0],
)
def gated_rmsnorm_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    z: torch.Tensor,
    out: torch.Tensor = None,
    group_size: int = None,
    norm_before_gate: bool = True,
    run_config: dict = None,
    gate_type: str = "silu",
    round_before_gate: bool = False,
):
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size
    assert x.stride(-1) == 1
    # z is required for gated_rmsnorm
    assert z is not None, "z cannot be None for gated_rmsnorm_forward"
    assert gate_type in ("silu", "sigmoid"), f"unsupported gate type: {gate_type}"
    # Accept GDN's strided 3D gate without materializing a flattened copy.
    assert z.ndim in (2, 3), f"z must be [M, N] or [tokens, heads, N], got shape={z.shape}"
    assert z.stride(-1) == 1
    if z.ndim == 2:
        assert z.shape == (M, N)
        z_heads = 1
        stride_z_token = z.stride(0)
        stride_z_head = 0
    else:
        assert z.shape[-1] == N, f"z.shape[-1]={z.shape[-1]} must match N={N}"
        assert z.shape[0] * z.shape[1] == M, f"z token/head rows={z.shape[0] * z.shape[1]} must match M={M}"
        z_heads = z.shape[1]
        stride_z_token = z.stride(0)
        stride_z_head = z.stride(1)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    # Default heuristic when autotune is disabled or no config provided
    use_default = not run_config
    if use_default:
        # Less than 64KB per feature: enqueue fused kernel
        MAX_FUSED_SIZE = 65536 // x.element_size()
        BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
        if group_size > BLOCK_N:
            raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
        # heuristics for number of warps
        num_warps = min(max(BLOCK_N // 256, 1), 8)
        run_config = {"BLOCK_N": BLOCK_N, "num_warps": num_warps}

    BLOCK_N = run_config["BLOCK_N"]
    num_warps = run_config["num_warps"]

    # Validate BLOCK_N against group_size
    if group_size > BLOCK_N:
        # Fall back to largest valid BLOCK_N
        MAX_FUSED_SIZE = 65536 // x.element_size()
        BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
        if group_size > BLOCK_N:
            raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")

    # Only change the heuristic launch. A tuned configuration owns its warp count.
    pack = use_default and M >= 2048 and 32 <= group_size <= 256 and x.dtype in (torch.float16, torch.bfloat16)
    block_m = min(16, 1024 // BLOCK_N) if pack else 1
    grid = (triton.cdiv(M, block_m), ngroups)
    gated_rmsnorm_forward_kernel[grid](
        x,
        out,
        weight,
        bias,
        z,
        x.stride(0),
        out.stride(0),
        stride_z_token,
        stride_z_head,
        M,
        group_size,
        eps,
        BLOCK_M=block_m,
        BLOCK_N=BLOCK_N,
        NORM_BEFORE_GATE=norm_before_gate,
        SIGMOID_GATE=gate_type == "sigmoid",
        Z_HEADS=z_heads,
        ROUND_BEFORE_GATE=round_before_gate,
        num_warps=4 if block_m > 1 else num_warps,
    )
    return out
