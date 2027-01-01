import torch

import triton
import triton.language as tl


@triton.jit
def _per_head_max_reduce_kernel(
    Q,
    Scales,
    StartLoc,
    stride_q_t,
    stride_q_h,
    stride_scales_b,
    FP8_MAX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b_id = tl.program_id(0)
    h_id = tl.program_id(1)

    max_val = 0.0

    start_loc = tl.load(StartLoc + b_id)
    end_loc = tl.load(StartLoc + b_id + 1)
    for t_offset in range(start_loc, end_loc, BLOCK_T):
        t_idx = t_offset + tl.arange(0, BLOCK_T)
        q_range = tl.arange(0, BLOCK_D)
        q_ptrs = Q + t_idx[:, None] * stride_q_t + h_id * stride_q_h + q_range[None, :]
        mask = (t_idx[:, None] < end_loc) & (q_range[None, :] < stride_q_h)
        q_vals = tl.load(q_ptrs, mask=mask, other=0.0)
        max_val = tl.maximum(tl.max(q_vals.abs()), max_val)

    scale = tl.where(max_val > 0, max_val / FP8_MAX, 1.0)
    scale_ptr = Scales + b_id * stride_scales_b + h_id
    tl.store(scale_ptr, scale)


@triton.jit
def _apply_quantization_kernel(
    Q,
    Q_out,
    BatchIds,
    Scales,
    stride_q_t,
    stride_q_h,
    stride_qout_t,
    stride_qout_h,
    stride_scales_b,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t_id = tl.program_id(0)
    h_id = tl.program_id(1)

    batch_id = tl.load(BatchIds + t_id)
    scale_ptr = Scales + batch_id * stride_scales_b + h_id
    scale = tl.load(scale_ptr)

    q_range = tl.arange(0, BLOCK_D)
    q_ptrs = Q + t_id * stride_q_t + h_id * stride_q_h + q_range
    qout_ptrs = Q_out + t_id * stride_qout_t + h_id * stride_qout_h + q_range
    mask = q_range < stride_q_h
    q_vals = tl.load(q_ptrs, mask=mask, other=0.0)
    q_scaled = q_vals / scale
    q_clamped = tl.clamp(q_scaled, min=FP8_MIN, max=FP8_MAX).to(tl.float8e4nv)
    tl.store(qout_ptrs, q_clamped, mask=q_range < stride_qout_h)


@torch.no_grad()
def q_per_head_fp8_quant(q, seq_lens, b1_start_loc, scale_out=None, token_batch_ids=None):
    T, H, D = q.shape
    B = seq_lens.shape[0]

    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_T = 256
    num_warps = 4
    num_stages = 2

    q_out = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    if scale_out is None:
        scale_out = torch.empty((B, H), dtype=torch.float32, device=q.device)
    # 短批次中每个请求最多有 T 个 token，一次读入即可同时计算缩放因子并量化。
    if (
        token_batch_ids is None
        and 0 < T <= 32
        and 64 <= D <= 1024
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.stride(1) == D
        and q.stride(2) == 1
        and scale_out.dtype == torch.float32
    ):
        _quant_short_queries_kernel[(B, H)](
            q=q,
            q_stride_t=q.stride(0),
            q_stride_h=q.stride(1),
            out=q_out,
            out_stride_t=q_out.stride(0),
            out_stride_h=q_out.stride(1),
            scales=scale_out,
            scales_stride_b=scale_out.stride(0),
            scales_stride_h=scale_out.stride(1),
            starts=b1_start_loc,
            starts_stride=b1_start_loc.stride(0),
            dim=D,
            FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
            BLOCK_T=triton.next_power_of_2(T),
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return q_out, scale_out
    if token_batch_ids is None:
        # 输出 token 数已知，避免读取 GPU 上的长度总和，允许在 CUDA Graph 中调用。
        token_batch_ids = torch.repeat_interleave(torch.arange(B, device=q.device), seq_lens, output_size=T)

    _per_head_max_reduce_kernel[(B, H)](
        q,
        scale_out,
        b1_start_loc,
        q.stride(0),
        q.stride(1),
        scale_out.stride(0),
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        BLOCK_T=BLOCK_T,
        BLOCK_D=BLOCK_D,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    _apply_quantization_kernel[(T, H)](
        q,
        q_out,
        token_batch_ids,
        scale_out,
        q.stride(0),
        q.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        scale_out.stride(0),
        FP8_MIN=torch.finfo(torch.float8_e4m3fn).min,
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        BLOCK_D=BLOCK_D,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return q_out, scale_out


@triton.jit
def _quant_short_queries_kernel(
    q,
    q_stride_t,
    q_stride_h,
    out,
    out_stride_t,
    out_stride_h,
    scales,
    scales_stride_b,
    scales_stride_h,
    starts,
    starts_stride,
    dim,
    FP8_MAX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """按请求和 KV 头归约绝对值最大值，直接用寄存器中的 Q 完成量化。"""
    batch = tl.program_id(0)
    head = tl.program_id(1)
    start = tl.load(starts + batch * starts_stride)
    end = tl.load(starts + (batch + 1) * starts_stride)
    tokens = start + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_D)
    mask = (tokens[:, None] < end) & (cols[None, :] < dim)
    src = q + head * q_stride_h + tokens[:, None] * tl.cast(q_stride_t, tl.int64) + cols[None, :]
    values = tl.load(src, mask=mask, other=0.0).to(tl.float32)
    peak = tl.max(tl.abs(values))
    scale = tl.where(peak > 0, peak / FP8_MAX, 1.0)
    tl.store(scales + batch * tl.cast(scales_stride_b, tl.int64) + head * tl.cast(scales_stride_h, tl.int64), scale)
    quant = tl.clamp(values / scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    dst = out + head * out_stride_h + tokens[:, None] * tl.cast(out_stride_t, tl.int64) + cols[None, :]
    tl.store(dst, quant, mask=mask)


def ref_q_per_head_fp8_quant(q, seq_lens):
    min_fp8 = torch.finfo(torch.float8_e4m3fn).min
    max_fp8 = torch.finfo(torch.float8_e4m3fn).max
    B = seq_lens.size(0)
    device = q.device
    token_batch_ids = torch.repeat_interleave(torch.arange(B, device=device), seq_lens)
    max_per_time_head = q.abs().amax(dim=2)
    max_per_bh = torch.zeros((B, max_per_time_head.size(1)), device=device, dtype=max_per_time_head.dtype)
    max_per_bh.scatter_reduce_(
        0,
        token_batch_ids.unsqueeze(-1).expand(-1, max_per_time_head.size(1)),
        max_per_time_head,
        reduce="amax",
        include_self=False,
    )
    scales = torch.where(max_per_bh > 0, max_per_bh / max_fp8, torch.ones_like(max_per_bh)).to(torch.float32)
    scale_expanded = scales[token_batch_ids].view(-1, scales.size(1), 1)
    q_q = (q / scale_expanded).clamp(min_fp8, max_fp8).to(torch.float8_e4m3fn)
    return q_q, scales


@triton.jit
def _apply_static_quantization_kernel(
    Q,
    Q_out,
    Scales,
    stride_q_t,
    stride_q_h,
    stride_out_t,
    stride_out_h,
    D: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t_id = tl.program_id(0)
    h_id = tl.program_id(1)
    offsets = tl.arange(0, BLOCK_D)
    scale = tl.load(Scales + h_id)
    q = tl.load(Q + t_id * stride_q_t + h_id * stride_q_h + offsets, mask=offsets < D, other=0.0)
    q = tl.clamp(q / scale, FP8_MIN, FP8_MAX).to(tl.float8e4nv)
    tl.store(Q_out + t_id * stride_out_t + h_id * stride_out_h + offsets, q, mask=offsets < D)


@torch.no_grad()
def q_per_head_static_fp8_quant(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Quantize [tokens, KV-heads, grouped-Q-dim] with fixed per-KV-head scales."""
    if q.ndim != 3 or scales.ndim != 1 or q.shape[1] != scales.numel() or q.stride(-1) != 1 or scales.stride(0) != 1:
        raise ValueError("static Q quant expects contiguous-last-dim q=[T,H,D] and one scale per H")
    q_out = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    _apply_static_quantization_kernel[(q.shape[0], q.shape[1])](
        q,
        q_out,
        scales,
        q.stride(0),
        q.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        D=q.shape[2],
        FP8_MIN=torch.finfo(torch.float8_e4m3fn).min,
        FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        num_warps=4,
        num_stages=2,
    )
    return q_out


if __name__ == "__main__":
    B, T, H, D = 200, 1000, 4, 7 * 128
    seq_lens = torch.ones((B,), dtype=torch.int32).cuda() * T // B
    start_locs = torch.zeros(B + 1, dtype=torch.int32).cuda()
    start_locs[1:] = seq_lens.cumsum(dim=0)
    q = torch.randn((T, H, D), dtype=torch.float32).cuda()

    q_out, scales = q_per_head_fp8_quant(q, seq_lens, start_locs)
    q_out1, scales1 = ref_q_per_head_fp8_quant(q, seq_lens)
    assert torch.allclose(scales, scales1, atol=1e-10, rtol=0)
    assert torch.allclose(q_out.int(), q_out1.int(), atol=1e-10, rtol=0)
