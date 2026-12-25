import torch
import triton
import triton.language as tl


def _extract_row_layout(t: torch.Tensor) -> tuple[torch.Tensor, int, int, int, int, int, int]:
    """Return (base_view, d1, d2, stride_0, stride_1, stride_2, stride_n) without copying."""
    n = t.shape[-1]
    if t.ndim == 2:
        return t, 1, 1, t.stride(0), 0, 0, t.stride(1)
    try:
        t_2d = t.view(-1, n)
        return t_2d, 1, 1, t_2d.stride(0), 0, 0, t_2d.stride(1)
    except RuntimeError:
        pass
    if t.ndim == 3:
        return t, t.shape[1], 1, t.stride(0), t.stride(1), 0, t.stride(2)
    if t.ndim == 4:
        return t, t.shape[1], t.shape[2], t.stride(0), t.stride(1), t.stride(2), t.stride(3)
    raise ValueError(f"Unsupported non-collapsible tensor rank {t.ndim} with shape {tuple(t.shape)}")


@triton.jit
def _sigmoid_mul_kernel(
    x,
    gate,
    stride_x_0: tl.constexpr,
    stride_x_1: tl.constexpr,
    stride_x_2: tl.constexpr,
    stride_x_n: tl.constexpr,
    stride_g_0: tl.constexpr,
    stride_g_1: tl.constexpr,
    stride_g_2: tl.constexpr,
    stride_g_n: tl.constexpr,
    X_D1: tl.constexpr,
    X_D2: tl.constexpr,
    G_D1: tl.constexpr,
    G_D2: tl.constexpr,
    N: tl.constexpr,
    GATE_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < N

    if X_D1 == 1 and X_D2 == 1:
        x_row_off = row * stride_x_0
    elif X_D2 == 1:
        x_row_off = (row // X_D1) * stride_x_0 + (row % X_D1) * stride_x_1
    else:
        x_tmp = row // X_D2
        x_row_off = (x_tmp // X_D1) * stride_x_0 + (x_tmp % X_D1) * stride_x_1 + (row % X_D2) * stride_x_2

    if G_D1 == 1 and G_D2 == 1:
        g_row_off = row * stride_g_0
    elif G_D2 == 1:
        g_row_off = (row // G_D1) * stride_g_0 + (row % G_D1) * stride_g_1
    else:
        g_tmp = row // G_D2
        g_row_off = (g_tmp // G_D1) * stride_g_0 + (g_tmp % G_D1) * stride_g_1 + (row % G_D2) * stride_g_2

    x_ptrs = x + x_row_off + offs * stride_x_n
    x_vals = tl.load(x_ptrs, mask=mask, other=0.0)
    if GATE_N == 1:
        gate_vals = tl.load(gate + g_row_off).to(tl.float32)
    else:
        gate_vals = tl.load(gate + g_row_off + offs * stride_g_n, mask=mask, other=0.0).to(tl.float32)
    # Match the official Qwen3.5 implementation, ``output * torch.sigmoid(gate)``:
    # materialize the sigmoid result in the gate dtype before multiplication.
    gate_vals = tl.sigmoid(gate_vals).to(gate.dtype.element_ty)
    # Qwen3.5 uses BF16, so keep both rounded operands in BF16 for the direct
    # multiply.
    tl.store(x_ptrs, (x_vals * gate_vals).to(x.dtype.element_ty), mask=mask)


@torch.no_grad()
def sigmoid_mul_(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    assert x.ndim >= 2 and gate.ndim >= 2, f"Expected x and gate with ndim >= 2, got {x.ndim} and {gate.ndim}"
    n = x.shape[-1]
    gate_n = gate.shape[-1]
    x_rows = x.numel() // n if n > 0 else 0
    g_rows = gate.numel() // gate_n if gate_n > 0 else 0
    assert g_rows == x_rows and gate_n in (
        1,
        n,
    ), f"Incompatible x shape {tuple(x.shape)} and gate shape {tuple(gate.shape)}"
    if x.numel() == 0:
        return x

    x_arg, x_d1, x_d2, sx0, sx1, sx2, sxn = _extract_row_layout(x)
    gate_arg, g_d1, g_d2, sg0, sg1, sg2, sgn = _extract_row_layout(gate)
    block_n = triton.next_power_of_2(n)
    _sigmoid_mul_kernel[(x_rows,)](
        x=x_arg,
        gate=gate_arg,
        stride_x_0=sx0,
        stride_x_1=sx1,
        stride_x_2=sx2,
        stride_x_n=sxn,
        stride_g_0=sg0,
        stride_g_1=sg1,
        stride_g_2=sg2,
        stride_g_n=sgn,
        X_D1=x_d1,
        X_D2=x_d2,
        G_D1=g_d1,
        G_D2=g_d2,
        N=n,
        GATE_N=gate_n,
        BLOCK_N=block_n,
        num_warps=8,
    )
    return x
