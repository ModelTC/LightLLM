import torch
import triton
import triton.language as tl
from lightllm.utils.dist_utils import get_current_device_id


@triton.jit
def weight_quant_kernel(x_ptr, s_ptr, y_ptr, M, N, BLOCK_N: tl.constexpr):
    m_index = tl.program_id(axis=0)

    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N

    x = tl.load(x_ptr + m_index * tl.cast(N, tl.int64) + offs_n, mask=mask, other=0.0).to(tl.float32)

    amax = tl.max(tl.abs(x))

    max_fp8e4m3_val = 448.0
    scale = amax / max_fp8e4m3_val
    y = (x / (scale + 1e-6)).to(y_ptr.dtype.element_ty)

    tl.store(y_ptr + m_index * tl.cast(N, tl.int64) + offs_n, y, mask=mask)
    tl.store(s_ptr + m_index, scale)


def mm_weight_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous(), "Input tensor must be contiguous"
    M, N = x.size()

    y_quant = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x.device)
    s_scales = torch.empty((M, 1), dtype=torch.float32, device=x.device)

    grid = (M,)
    weight_quant_kernel[grid](x, s_scales, y_quant, M, N, BLOCK_N=triton.next_power_of_2(N), num_warps=16)
    return y_quant, s_scales


def weight_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous(), "Input tensor must be contiguous"
    x = x.cuda(get_current_device_id())
    if x.dim() == 3:
        # 每行独立量化，合并专家和行维度后用一次启动写出所有权重和缩放。
        experts, rows, _ = x.shape
        y_quant, s_scales = mm_weight_quant(x=x.flatten(0, 1))
        return y_quant.view_as(x), s_scales.view(experts, rows, 1)
    return mm_weight_quant(x=x)
