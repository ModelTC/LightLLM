import torch
import triton
import triton.language as tl
from lightllm.utils.dist_utils import get_current_device_id


@triton.jit
def weight_quant_kernel(
    x_ptr, s_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr, USE_UE8M0_SCALE: tl.constexpr, BATCHED: tl.constexpr = False
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    n_blocks = tl.cdiv(N, BLOCK_SIZE)

    if BATCHED:
        # 在每个专家内部独立分块，末尾不足一块的行不能参与下一个专家的缩放。
        rows_per_expert = tl.cdiv(M, BLOCK_SIZE)
        expert = (pid_m // rows_per_expert).to(tl.int64)
        pid_m = pid_m % rows_per_expert
        tile_base = (expert * M + pid_m * BLOCK_SIZE) * N
        x_ptr += tile_base
        y_ptr += tile_base
        s_ptr += expert * rows_per_expert * n_blocks

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if BATCHED:
        offs = tl.arange(0, BLOCK_SIZE)[:, None] * N + offs_n[None, :]
    else:
        offs = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    amax = tl.max(tl.abs(x))

    max_fp8e4m3_val = 448.0
    if USE_UE8M0_SCALE:
        scale = tl.maximum(amax, 1.0e-4) / max_fp8e4m3_val
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
        denom = scale
    else:
        scale = amax / max_fp8e4m3_val
        denom = scale + 1e-6
    y = (x / denom).to(y_ptr.dtype.element_ty)

    tl.store(y_ptr + offs, y, mask=mask)
    tl.store(s_ptr + pid_m * n_blocks + pid_n, scale)


def mm_weight_quant(
    x: torch.Tensor, block_size: int = 128, use_ue8m0_scales: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous(), "Input tensor must be contiguous"
    assert x.ndim in (2, 3), "Expected a matrix or a batch of expert matrices"
    M, N = x.shape[-2:]

    y_quant = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)

    num_blocks_m = triton.cdiv(M, block_size)
    num_blocks_n = triton.cdiv(N, block_size)
    s_scales = torch.empty((*x.shape[:-2], num_blocks_m, num_blocks_n), dtype=torch.float32, device=x.device)

    experts = x.shape[0] if x.ndim == 3 else 1
    grid = (experts * num_blocks_m, num_blocks_n)
    if x.numel():
        weight_quant_kernel[grid](
            x_ptr=x,
            s_ptr=s_scales,
            y_ptr=y_quant,
            M=M,
            N=N,
            BLOCK_SIZE=block_size,
            USE_UE8M0_SCALE=use_ue8m0_scales,
            BATCHED=x.ndim == 3,
        )
    return y_quant, s_scales


def weight_quant(
    x: torch.Tensor, block_size: int = 128, use_ue8m0_scales: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous(), "Input tensor must be contiguous"
    x = x.cuda(get_current_device_id())
    return mm_weight_quant(x=x, block_size=block_size, use_ue8m0_scales=use_ue8m0_scales)
