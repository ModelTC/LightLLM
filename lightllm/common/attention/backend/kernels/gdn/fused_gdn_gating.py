# Adapted from https://github.com/sgl-project/sglang/python/sglang/srt/layers/attention/fla/fused_gdn_gating.py
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from lightllm.common.triton_utils.autotuner import autotune


# g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
# beta_output = b.sigmoid()
@triton.jit
def fused_gdn_gating_kernel(
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    stride_a_row,
    stride_a_col,
    stride_b_row,
    stride_b_col,
    stride_A_log,
    stride_dt_bias,
    NUM_HEADS: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_HEADS: tl.constexpr,
):
    i_b = tl.program_id(0).to(tl.int64)
    i_d = tl.program_id(1).to(tl.int64)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS).to(tl.int64)
    off = i_b * NUM_HEADS + head_off
    off_a = i_b * stride_a_row + head_off * stride_a_col
    off_b = i_b * stride_b_row + head_off * stride_b_col
    mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off * stride_A_log, mask=mask)
    blk_a = tl.load(a + off_a, mask=mask)
    blk_b = tl.load(b + off_b, mask=mask)
    blk_bias = tl.load(dt_bias + head_off * stride_dt_bias, mask=mask)
    x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
    softplus_x = tl.where(beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x)
    blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
    tl.store(g + off, blk_g.to(g.dtype.element_ty), mask=mask)
    blk_beta_output = tl.sigmoid(blk_b.to(tl.float32))
    tl.store(beta_output + off, blk_beta_output.to(b.dtype.element_ty), mask=mask)


def _get_fused_gdn_gating_configs():
    return [{"BLK_HEADS": bh, "num_warps": nw} for bh in [4, 8, 16, 32, 64] for nw in [1, 2, 4]]


def _get_fused_gdn_gating_static_key(a: torch.Tensor):
    # group by head size and input dtype
    return {"NUM_HEADS": a.shape[1] if a.ndim >= 2 else 0, "a_dtype": str(a.dtype)}


@autotune(
    kernel_name="fused_gdn_gating:v1",
    configs_gen_func=_get_fused_gdn_gating_configs,
    static_key_func=_get_fused_gdn_gating_static_key,
    run_key_func=lambda a: a.shape[0] if a.ndim >= 1 else 0,
)
def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    run_config: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if a.ndim != 2 or b.shape != a.shape:
        raise ValueError(f"Expected matching 2D shapes for a and b, got {tuple(a.shape)} and {tuple(b.shape)}")
    batch, num_heads = a.shape
    if A_log.ndim != 1 or A_log.shape[0] != num_heads:
        raise ValueError(f"Expected 1D A_log of shape ({num_heads},), got {tuple(A_log.shape)}")
    if dt_bias.ndim != 1 or dt_bias.shape[0] != num_heads:
        raise ValueError(f"Expected 1D dt_bias of shape ({num_heads},), got {tuple(dt_bias.shape)}")

    g = torch.empty(batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(batch, num_heads, dtype=torch.float32, device=a.device)
    if batch == 0 or num_heads == 0:
        return g, beta_output

    if run_config is None:
        run_config = {"BLK_HEADS": 8, "num_warps": 1}

    grid = (batch, triton.cdiv(num_heads, run_config["BLK_HEADS"]))
    fused_gdn_gating_kernel[grid](
        g,
        beta_output,
        A_log,
        a,
        b,
        dt_bias,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        A_log.stride(0),
        dt_bias.stride(0),
        num_heads,
        beta,
        threshold,
        run_config["BLK_HEADS"],
        num_warps=run_config["num_warps"],
    )
    return g, beta_output
