"""Small-M FP8 expert projections on the same expanded layout as DeepGEMM."""

from typing import Tuple

import torch
import triton
import triton.language as tl


class CompactDecodeGemm:
    # Hopper 上以转置方向计算 128 × 16 的输出块。该行数也是图选择时单个专家的负载上界。
    tile_rows = 16

    @staticmethod
    def supports(weight: torch.Tensor, scale: torch.Tensor | None) -> bool:
        if weight.ndim != 3 or weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous() or scale is None:
            return False
        experts, n, k = weight.shape
        # Bound the empty-expert grid cost and require >=16 K iterations to
        # amortize the pipeline. Smaller expert sets favor persistent DeepGEMM.
        return (
            experts >= 32
            and experts * (n // 128) <= 6144
            and min(n, k) >= 2048
            and n % 128 == 0
            and k % 128 == 0
            and scale.dtype == torch.float32
            and scale.shape == (experts, n // 128, k // 128)
            and scale.is_contiguous()
        )

    @classmethod
    def run(
        cls,
        inputs: Tuple[torch.Tensor, torch.Tensor],
        weights: Tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor,
        expert_ends: torch.Tensor,
        alignment: int,
    ) -> None:
        x, x_scale = inputs
        w, w_scale = weights
        experts, n, k = w.shape
        assert x.is_contiguous() and out.is_contiguous()
        assert x_scale.dtype == torch.float32 and x_scale.stride(dim=0) == 1
        assert expert_ends.shape == (experts,) and expert_ends.dtype == torch.int32 and expert_ends.is_contiguous()
        _decode_fp8_gemm[(n // 128, experts)](
            X=x,
            XScale=x_scale,
            W=w,
            WScale=w_scale,
            Out=out,
            ExpertEnds=expert_ends,
            stride_scale_k=x_scale.stride(dim=1),
            N=n,
            K=k,
            ALIGNMENT=alignment,
            BLOCK_M=cls.tile_rows,
            num_warps=4,
            num_stages=3,
        )


@triton.jit
def _decode_fp8_gemm(
    X: tl.tensor,
    XScale: tl.tensor,
    W: tl.tensor,
    WScale: tl.tensor,
    Out: tl.tensor,
    ExpertEnds: tl.tensor,
    stride_scale_k: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    expert = tl.program_id(axis=1)
    n = tl.program_id(axis=0)
    end = tl.load(pointer=ExpertEnds + expert)
    prev = tl.load(pointer=ExpertEnds + expert - 1, mask=expert > 0, other=0)
    start = tl.cdiv(x=prev, div=ALIGNMENT) * ALIGNMENT
    if start >= end:
        return

    # Also handle repeated assignments within a token without truncating the expert.
    cols = n * 128 + tl.arange(start=0, end=128)
    weight_base = W + expert.to(dtype=tl.int64) * (N * K)
    for first in range(start, end, BLOCK_M):
        rows = first.to(dtype=tl.int64) + tl.arange(start=0, end=BLOCK_M)
        valid = rows < end
        acc = tl.full(shape=(128, BLOCK_M), value=0.0, dtype=tl.float32)
        for group in tl.range(arg1=K // 128, num_stages=3):
            k = group * 128 + tl.arange(start=0, end=128)
            x = tl.load(pointer=X + rows[:, None] * K + k[None, :], mask=valid[:, None], other=0.0)
            weight = tl.load(pointer=weight_base + cols[:, None] * K + k[None, :])
            sx = tl.load(pointer=XScale + rows + group * stride_scale_k, mask=valid, other=0.0)
            sw = tl.load(pointer=WScale + (expert * (N // 128) + n) * (K // 128) + group)
            # Put the wide dimension first for Hopper WGMMA. Promote each
            # 128-wide dot product with the joint block scale before accumulating.
            acc += tl.dot(input=weight, other=tl.trans(input=x)) * (sx * sw)[None, :]
        tl.store(pointer=Out + rows[:, None] * N + cols[None, :], value=tl.trans(input=acc), mask=valid[:, None])
