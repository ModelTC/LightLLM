import torch
import triton
import triton.language as tl
from torch import Tensor
from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager


@triton.jit
def rms_norm_kernel(
    input,
    weight,
    output,
    in_row_stride: tl.constexpr,
    in_col_stride: tl.constexpr,
    out_row_stride: tl.constexpr,
    out_col_stride: tl.constexpr,
    eps: tl.constexpr,
    rows,
    BLOCK_M: tl.constexpr,
    N_COLS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROUND_NORM_BEFORE_WEIGHT: tl.constexpr,
):
    """Rms norm kernel."""
    prog_id = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets = tl.arange(0, BLOCK_N)
    mask = (prog_id[:, None] < rows) & (offsets[None, :] < N_COLS)

    w = tl.load(weight + offsets, mask=offsets < N_COLS, other=0.0)

    x_ptr = input + prog_id[:, None] * in_row_stride
    x = tl.load(x_ptr + offsets[None, :] * in_col_stride, mask=mask, other=0.0)
    xf = x.to(tl.float32)

    var = tl.sum(xf * xf, 1) * float(1.0 / N_COLS)
    out = xf / tl.sqrt(var[:, None] + eps)
    if ROUND_NORM_BEFORE_WEIGHT:
        out = out.to(x.dtype)
    out = (w[None, :] * out).to(x.dtype)

    out_ptr = output + prog_id[:, None] * out_row_stride
    tl.store(out_ptr + offsets[None, :] * out_col_stride, out, mask=mask)


def rms_norm(
    hidden_states: Tensor,
    weight: Tensor,
    eps: float = 1e-5,
    use_custom_tensor_mananger: bool = False,
    round_norm_before_weight: bool = False,
):
    """Rms norm."""

    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"

    origin_shape = hidden_states.shape
    hidden_dim = weight.shape[0]
    assert hidden_dim == origin_shape[-1], f"hidden_dim {hidden_dim} != {origin_shape[-1]}"

    rows = hidden_states.numel() // hidden_dim
    if hidden_states.dim() == 3:  # (bs, seq_len, hidden_dim)
        hidden_states = hidden_states.view(rows, hidden_dim)

    in_row_stride, in_col_stride = hidden_states.stride(0), hidden_states.stride(1)

    BLOCK_N = triton.next_power_of_2(hidden_dim)
    if use_custom_tensor_mananger:
        shape = hidden_states.shape
        dtype = hidden_states.dtype
        device = hidden_states.device
        output = g_cache_manager.alloc_tensor(shape, dtype, device=device)
    else:
        output = torch.empty_like(hidden_states)

    out_row_stride, out_col_stride = output.stride(0), output.stride(1)
    # Reuse the scale across short rows while limiting the tile to 2048 elements.
    pack = rows >= 2048 and 32 <= hidden_dim <= 512 and hidden_states.dtype in (torch.float16, torch.bfloat16)
    block_m = min(16, 2048 // BLOCK_N) if pack else 1
    grid = (triton.cdiv(rows, block_m),)
    rms_norm_kernel[grid](
        hidden_states,
        weight,
        output,
        in_row_stride,
        in_col_stride,
        out_row_stride,
        out_col_stride,
        eps=eps,
        rows=rows,
        BLOCK_M=block_m,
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
    output_stride_token,
    output_stride_head,
    output_stride_dim,
    eps: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    offsets = tl.arange(0, BLOCK_N)
    mask = (head[:, None] < HEADS) & (offsets[None, :] < HEAD_DIM)

    input_offset = (
        token.to(tl.int64) * input_stride_token
        + head[:, None] * input_stride_head
        + offsets[None, :] * input_stride_dim
    )
    q = tl.load(input + input_offset, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(input + input_offset + input_stride_qkv, mask=mask, other=0.0).to(tl.float32)
    q_rstd = tl.rsqrt(tl.sum(q * q, axis=1) / HEAD_DIM + eps)
    k_rstd = tl.rsqrt(tl.sum(k * k, axis=1) / HEAD_DIM + eps)

    # GLM rounds the normalized value to the input dtype before applying the weight.
    q = (q * q_rstd[:, None]).to(input.dtype.element_ty)
    k = (k * k_rstd[:, None]).to(input.dtype.element_ty)
    q = q * tl.load(q_weight + offsets, mask=offsets < HEAD_DIM, other=0.0)[None, :]
    k = k * tl.load(k_weight + offsets, mask=offsets < HEAD_DIM, other=0.0)[None, :]

    output_offset = (
        token.to(tl.int64) * output_stride_token
        + head[:, None] * output_stride_head
        + offsets[None, :] * output_stride_dim
    )
    tl.store(q_output + output_offset, q, mask=mask)
    tl.store(k_output + output_offset, k, mask=mask)


def qk_rms_norm(input: Tensor, q_weight: Tensor, k_weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Normalize Q and K from a packed ``[tokens, 3, heads, head_dim]`` QKV tensor.

    This avoids materializing the strided Q/K views before their per-head RMSNorm.
    """

    assert input.ndim == 4 and input.shape[1] == 3 and input.is_contiguous()
    tokens, _, heads, head_dim = input.shape
    assert q_weight.shape == k_weight.shape == (head_dim,)
    q_output = torch.empty((tokens, heads, head_dim), dtype=input.dtype, device=input.device)
    k_output = torch.empty_like(q_output)
    input_stride_token, input_stride_qkv, input_stride_head, input_stride_dim = input.stride()
    output_stride_token, output_stride_head, output_stride_dim = q_output.stride()
    # Keep Q and K in their original packed layout and share weights across heads.
    pack = (
        tokens * heads >= 2048
        and heads >= 8
        and 32 <= head_dim <= 128
        and input.dtype in (torch.float16, torch.bfloat16)
    )
    block_h = 8 if pack else 1
    qk_rms_norm_kernel[(tokens, triton.cdiv(heads, block_h))](
        input,
        q_weight,
        k_weight,
        q_output,
        k_output,
        input_stride_token,
        input_stride_qkv,
        input_stride_head,
        input_stride_dim,
        output_stride_token,
        output_stride_head,
        output_stride_dim,
        eps=eps,
        HEADS=heads,
        BLOCK_H=block_h,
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
