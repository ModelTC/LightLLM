import torch
import triton
import triton.language as tl
from torch import Tensor
from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager


def _extract_input_row_layout(t: Tensor) -> tuple[Tensor, int, int, int, int, int, int]:
    """Return (base_view, d1, d2, stride_0, stride_1, stride_2, col_stride) without copying."""
    hidden_dim = t.shape[-1]
    if t.ndim == 2:
        return t, 1, 1, t.stride(0), 0, 0, t.stride(1)
    try:
        t_2d = t.view(-1, hidden_dim)
        return t_2d, 1, 1, t_2d.stride(0), 0, 0, t_2d.stride(1)
    except RuntimeError:
        pass
    if t.ndim == 3:
        return t, t.shape[1], 1, t.stride(0), t.stride(1), 0, t.stride(2)
    if t.ndim == 4:
        return t, t.shape[1], t.shape[2], t.stride(0), t.stride(1), t.stride(2), t.stride(3)
    raise ValueError(f"Unsupported non-collapsible tensor rank {t.ndim} with shape {tuple(t.shape)}")


@triton.jit
def rms_norm_kernel(
    input,
    weight,
    output,
    in_stride_0: tl.constexpr,
    in_stride_1: tl.constexpr,
    in_stride_2: tl.constexpr,
    in_col_stride: tl.constexpr,
    weight_stride: tl.constexpr,
    out_row_stride: tl.constexpr,
    out_col_stride: tl.constexpr,
    IN_D1: tl.constexpr,
    IN_D2: tl.constexpr,
    eps: tl.constexpr,
    N_COLS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROUND_NORM_BEFORE_WEIGHT: tl.constexpr,
):
    """Rms norm kernel."""
    prog_id = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_N).to(tl.int64)

    w = tl.load(weight + offsets * weight_stride, mask=offsets < N_COLS, other=0.0)

    if IN_D1 == 1 and IN_D2 == 1:
        in_row_off = prog_id * in_stride_0
    elif IN_D2 == 1:
        in_row_off = (prog_id // IN_D1) * in_stride_0 + (prog_id % IN_D1) * in_stride_1
    else:
        tmp = prog_id // IN_D2
        in_row_off = (tmp // IN_D1) * in_stride_0 + (tmp % IN_D1) * in_stride_1 + (prog_id % IN_D2) * in_stride_2

    x_ptr = input + in_row_off
    x = tl.load(x_ptr + offsets * in_col_stride, mask=offsets < N_COLS, other=0.0)
    xf = x.to(tl.float32)

    var = tl.sum(xf * xf, 0) * float(1.0 / N_COLS)
    out = xf / tl.sqrt(var + eps)
    if ROUND_NORM_BEFORE_WEIGHT:
        out = out.to(x.dtype)
    out = (w * out).to(x.dtype)

    out_ptr = output + prog_id * out_row_stride
    tl.store(out_ptr + offsets * out_col_stride, out, mask=offsets < N_COLS)


def rms_norm(
    hidden_states: Tensor,
    weight: Tensor,
    eps: float = 1e-5,
    use_custom_tensor_mananger: bool = False,
    round_norm_before_weight: bool = False,
):
    """Rms norm."""
    assert hidden_states.ndim >= 2, f"Expected hidden_states with ndim >= 2, got {hidden_states.ndim}"
    assert weight.ndim == 1, f"Expected 1D weight, got {tuple(weight.shape)}"

    origin_shape = hidden_states.shape
    hidden_dim = weight.shape[0]
    assert hidden_dim == origin_shape[-1], f"hidden_dim {hidden_dim} != {origin_shape[-1]}"

    rows = hidden_states.numel() // hidden_dim if hidden_dim > 0 else 0
    out_2d_shape = (rows, hidden_dim)
    if use_custom_tensor_mananger:
        dtype = hidden_states.dtype
        device = hidden_states.device
        output = g_cache_manager.alloc_tensor(out_2d_shape, dtype, device=device)
    else:
        output = torch.empty(out_2d_shape, dtype=hidden_states.dtype, device=hidden_states.device)

    if rows == 0 or hidden_dim == 0:
        return output.reshape(origin_shape)

    in_view, in_d1, in_d2, in_s0, in_s1, in_s2, in_col_stride = _extract_input_row_layout(hidden_states)
    BLOCK_N = triton.next_power_of_2(hidden_dim)
    out_row_stride, out_col_stride = output.stride(0), output.stride(1)
    grid = (rows,)
    rms_norm_kernel[grid](
        in_view,
        weight,
        output,
        in_s0,
        in_s1,
        in_s2,
        in_col_stride,
        weight.stride(0),
        out_row_stride,
        out_col_stride,
        IN_D1=in_d1,
        IN_D2=in_d2,
        eps=eps,
        N_COLS=hidden_dim,
        BLOCK_N=BLOCK_N,
        ROUND_NORM_BEFORE_WEIGHT=round_norm_before_weight,
        num_warps=4,
        num_stages=3,
    )
    return output.reshape(origin_shape)


@triton.jit
def qk_rms_norm_kernel(
    input,
    q_weight,
    k_weight,
    q_output,
    k_output,
    input_stride_token,
    input_stride_qkv,
    input_stride_head,
    input_stride_dim,
    q_weight_stride,
    k_weight_stride,
    output_stride_token,
    output_stride_head,
    output_stride_dim,
    eps: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    offsets = tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offsets < HEAD_DIM

    input_offset = token * input_stride_token + head * input_stride_head + offsets * input_stride_dim
    q = tl.load(input + input_offset, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(input + input_offset + input_stride_qkv, mask=mask, other=0.0).to(tl.float32)
    q_rstd = tl.rsqrt(tl.sum(q * q, axis=0) / HEAD_DIM + eps)
    k_rstd = tl.rsqrt(tl.sum(k * k, axis=0) / HEAD_DIM + eps)

    # GLM rounds the normalized value to the input dtype before applying the weight.
    q = (q * q_rstd).to(input.dtype.element_ty)
    k = (k * k_rstd).to(input.dtype.element_ty)
    q = q * tl.load(q_weight + offsets * q_weight_stride, mask=mask, other=0.0)
    k = k * tl.load(k_weight + offsets * k_weight_stride, mask=mask, other=0.0)

    output_offset = token * output_stride_token + head * output_stride_head + offsets * output_stride_dim
    tl.store(q_output + output_offset, q, mask=mask)
    tl.store(k_output + output_offset, k, mask=mask)


def qk_rms_norm(input: Tensor, q_weight: Tensor, k_weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Normalize Q and K from a packed ``[tokens, 3, heads, head_dim]`` QKV tensor.

    This avoids materializing the strided Q/K views before their per-head RMSNorm.
    """

    assert input.ndim == 4 and input.shape[1] == 3
    tokens, _, heads, head_dim = input.shape
    assert q_weight.shape == k_weight.shape == (head_dim,)
    q_output = torch.empty((tokens, heads, head_dim), dtype=input.dtype, device=input.device)
    k_output = torch.empty((tokens, heads, head_dim), dtype=input.dtype, device=input.device)
    if tokens == 0 or heads == 0 or head_dim == 0:
        return q_output, k_output
    input_stride_token, input_stride_qkv, input_stride_head, input_stride_dim = input.stride()
    output_stride_token, output_stride_head, output_stride_dim = q_output.stride()
    qk_rms_norm_kernel[(tokens, heads)](
        input,
        q_weight,
        k_weight,
        q_output,
        k_output,
        input_stride_token,
        input_stride_qkv,
        input_stride_head,
        input_stride_dim,
        q_weight.stride(0),
        k_weight.stride(0),
        output_stride_token,
        output_stride_head,
        output_stride_dim,
        eps=eps,
        HEAD_DIM=head_dim,
        BLOCK_N=triton.next_power_of_2(head_dim),
        num_warps=4,
        num_stages=3,
    )
    return q_output, k_output


def test():
    def _rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float):
        var = (x.float() ** 2).mean(dim=-1, keepdim=True)
        y = x.float() / torch.sqrt(var + eps)
        return (y * weight).to(x.dtype)

    torch.manual_seed(0)
    device, dtype = "cuda", torch.float16
    bs, seq_len, hidden = 3, 1025, 3200
    eps = 1e-5
    weight = torch.randn(hidden, device=device, dtype=dtype)

    # 2-D contiguous
    x2 = torch.randn(seq_len, hidden, device=device, dtype=dtype).contiguous()
    assert torch.allclose(rms_norm(x2, weight, eps), _rms_norm_ref(x2, weight, eps), atol=1e-3, rtol=1e-3)

    # 3-D contiguous
    x3 = torch.randn(bs, seq_len, hidden, device=device, dtype=dtype).contiguous()
    assert torch.allclose(rms_norm(x3, weight, eps), _rms_norm_ref(x3, weight, eps), atol=1e-3, rtol=1e-3)

    print("all tests pass")
