import torch
import triton
import triton.language as tl


@triton.jit
def _conv_pack_gdn_decode_kernel(
    mixed_qkv,
    a_raw,
    b_raw,
    conv_state,
    conv_weight,
    conv_bias,
    conv_state_indices,
    q_out,
    k_out,
    v_out,
    a_out,
    b_out,
    stride_m_b: tl.constexpr,
    stride_m_d: tl.constexpr,
    stride_a_b: tl.constexpr,
    stride_a_d: tl.constexpr,
    stride_b_b: tl.constexpr,
    stride_b_d: tl.constexpr,
    stride_s_b: tl.constexpr,
    stride_s_d: tl.constexpr,
    stride_s_w: tl.constexpr,
    stride_w_d: tl.constexpr,
    stride_w_w: tl.constexpr,
    stride_bias: tl.constexpr,
    stride_idx: tl.constexpr,
    num_state_slots,
    q_dim: tl.constexpr,
    k_dim: tl.constexpr,
    v_dim: tl.constexpr,
    gate_dim: tl.constexpr,
    conv_dim: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < conv_dim
    state_idx = tl.load(conv_state_indices + row * stride_idx).to(tl.int64)
    valid_slot = (state_idx >= 0) & (state_idx < num_state_slots)
    safe_state_idx = tl.where(valid_slot, state_idx, 0)
    state_mask = mask & valid_slot

    x = tl.load(mixed_qkv + row * stride_m_b + offs * stride_m_d, mask=mask, other=0.0).to(tl.float32)
    # KERNEL_SIZE is a constexpr, so Triton fully unrolls these loops for each conv size.
    y = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in tl.static_range(0, KERNEL_SIZE - 1):
        s = tl.load(
            conv_state + safe_state_idx * stride_s_b + offs * stride_s_d + i * stride_s_w,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)
        w = tl.load(conv_weight + offs * stride_w_d + i * stride_w_w, mask=mask, other=0.0).to(tl.float32)
        y += s * w

    w = tl.load(conv_weight + offs * stride_w_d + (KERNEL_SIZE - 1) * stride_w_w, mask=mask, other=0.0).to(tl.float32)
    y += x * w
    if HAS_BIAS:
        bias = tl.load(conv_bias + offs * stride_bias, mask=mask, other=0.0).to(tl.float32)
        y += bias
    if APPLY_SILU:
        y = y * tl.sigmoid(y)

    for i in tl.static_range(0, KERNEL_SIZE - 2):
        next_s = tl.load(
            conv_state + safe_state_idx * stride_s_b + offs * stride_s_d + (i + 1) * stride_s_w,
            mask=state_mask,
            other=0.0,
        )
        tl.store(conv_state + safe_state_idx * stride_s_b + offs * stride_s_d + i * stride_s_w, next_s, mask=state_mask)
    tl.store(
        conv_state + safe_state_idx * stride_s_b + offs * stride_s_d + (KERNEL_SIZE - 2) * stride_s_w,
        x,
        mask=state_mask,
    )

    q_mask = offs < q_dim
    k_mask = (offs >= q_dim) & (offs < q_dim + k_dim)
    v_mask = (offs >= q_dim + k_dim) & (offs < conv_dim)
    tl.store(q_out + row * q_dim + offs, y, mask=q_mask)
    tl.store(k_out + row * k_dim + (offs - q_dim), y, mask=k_mask)
    tl.store(v_out + row * v_dim + (offs - q_dim - k_dim), y, mask=v_mask)

    gate_mask = offs < gate_dim
    a_vals = tl.load(a_raw + row * stride_a_b + offs * stride_a_d, mask=gate_mask, other=0.0)
    b_vals = tl.load(b_raw + row * stride_b_b + offs * stride_b_d, mask=gate_mask, other=0.0)
    tl.store(a_out + row * gate_dim + offs, a_vals, mask=gate_mask)
    tl.store(b_out + row * gate_dim + offs, b_vals, mask=gate_mask)


@torch.no_grad()
def conv_pack_gdn_decode_inputs(
    mixed_qkv: torch.Tensor,
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    conv_state_indices: torch.Tensor,
    activation: str,
    conv_size: int,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
):
    assert (
        num_k_heads > 0 and head_k_dim > 0
    ), f"num_k_heads and head_k_dim must be positive, got {num_k_heads}, {head_k_dim}"
    assert (
        num_v_heads > 0 and head_v_dim > 0
    ), f"num_v_heads and head_v_dim must be positive, got {num_v_heads}, {head_v_dim}"
    assert mixed_qkv.ndim == 2, f"mixed_qkv must be 2D, got {mixed_qkv.ndim}D"
    assert a_raw.ndim == 2 and b_raw.ndim == 2, "a_raw and b_raw must be 2D"
    assert conv_state.ndim == 3 and conv_weight.ndim == 2
    batch = mixed_qkv.shape[0]
    q_dim = num_k_heads * head_k_dim
    k_dim = q_dim
    v_dim = num_v_heads * head_v_dim
    gate_dim = num_v_heads
    conv_dim = q_dim + k_dim + v_dim

    assert conv_size >= 2, f"conv kernel size must be at least 2, got {conv_size}"
    assert mixed_qkv.shape[1] == conv_dim, f"mixed_qkv shape mismatch: {mixed_qkv.shape[1]} != {conv_dim}"
    assert a_raw.shape == (batch, gate_dim), f"a_raw shape mismatch: {tuple(a_raw.shape)} != {(batch, gate_dim)}"
    assert b_raw.shape == (batch, gate_dim), f"b_raw shape mismatch: {tuple(b_raw.shape)} != {(batch, gate_dim)}"
    assert (
        conv_state_indices.ndim == 1 and conv_state_indices.shape[0] >= batch
    ), f"conv_state_indices shape {tuple(conv_state_indices.shape)} insufficient for batch {batch}"
    assert conv_weight.shape[0] == conv_dim, f"conv_weight shape mismatch: {conv_weight.shape[0]} != {conv_dim}"
    assert conv_weight.shape[1] == conv_size, f"conv_weight kernel mismatch: {conv_weight.shape[1]} != {conv_size}"
    assert conv_state.shape[1] == conv_dim, f"conv_state shape mismatch: {conv_state.shape[1]} != {conv_dim}"
    assert (
        conv_state.shape[2] >= conv_size - 1
    ), f"conv_state width must be at least conv_size - 1, got {conv_state.shape[2]} and {conv_size}"
    if conv_bias is not None:
        assert (
            conv_bias.ndim == 1 and conv_bias.shape[0] == conv_dim
        ), f"conv_bias shape mismatch: {tuple(conv_bias.shape)} != {(conv_dim,)}"

    q = torch.empty((batch, 1, num_k_heads, head_k_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    k = torch.empty_like(q)
    v = torch.empty((batch, 1, num_v_heads, head_v_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    a = torch.empty((batch, gate_dim), dtype=a_raw.dtype, device=a_raw.device)
    b = torch.empty((batch, gate_dim), dtype=b_raw.dtype, device=b_raw.device)
    if batch == 0:
        return q, k, v, a, b

    block_size = 256
    grid = (batch, triton.cdiv(conv_dim, block_size))
    _conv_pack_gdn_decode_kernel[grid](
        mixed_qkv,
        a_raw,
        b_raw,
        conv_state,
        conv_weight,
        conv_bias,
        conv_state_indices,
        q,
        k,
        v,
        a,
        b,
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        a_raw.stride(0),
        a_raw.stride(1),
        b_raw.stride(0),
        b_raw.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        conv_weight.stride(0),
        conv_weight.stride(1),
        conv_bias.stride(0) if conv_bias is not None else 0,
        conv_state_indices.stride(0),
        conv_state.shape[0],
        q_dim,
        k_dim,
        v_dim,
        gate_dim,
        conv_dim,
        conv_size,
        HAS_BIAS=conv_bias is not None,
        APPLY_SILU=activation in ["silu", "swish"],
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return q, k, v, a, b
