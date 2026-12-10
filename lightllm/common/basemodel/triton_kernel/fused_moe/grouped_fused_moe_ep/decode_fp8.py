"""Small-batch FP8 expert GEMMs for the expanded DeepEP decode layout."""

import torch
import triton
import triton.language as tl

from lightllm.utils.device_utils import is_hopper


DECODE_BLOCK_M = 32


def use_compact_decode(hidden_states, w1, w1_scale, w2, w2_scale, max_routes: int) -> bool:
    # All ranks must choose the same dispatch layout, including idle ranks.
    # Bound the fixed launch grid by dispatch capacity, not the local batch.
    experts = w1.shape[0]
    return (
        32 <= experts <= 128
        and max_routes <= 4096
        and w1.shape[1:] == (4096, 4096)
        and w2.shape == (experts, 4096, 2048)
        and hidden_states.dtype == torch.bfloat16
        and w1.dtype == w2.dtype == torch.float8_e4m3fn
        and w1_scale.dtype == w2_scale.dtype == torch.float32
        and w1_scale.shape == (experts, 32, 32)
        and w2_scale.shape == (experts, 32, 16)
        and w1_scale.is_contiguous()
        and w2_scale.is_contiguous()
        and is_hopper()
    )


@triton.jit
def _decode_fp8_gemm(
    X,
    XScale,
    W,
    WScale,
    Out,
    ExpertEnds,
    stride_scale_k: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # Each aligned tile belongs to exactly one expert. The final end is the
    # actual number of rows including intermediate padding, available on GPU.
    pid = tl.program_id(0)
    first = pid // (N // 128) * BLOCK_M
    if first >= tl.load(ExpertEnds + EXPERTS - 1):
        return
    n = pid % (N // 128)
    experts = tl.arange(0, BLOCK_E)
    ends = tl.load(ExpertEnds + experts, mask=experts < EXPERTS, other=0x7FFFFFFF)
    # Upper bound skips empty experts, including consecutive equal endpoints.
    expert = tl.sum((ends <= first).to(tl.int32), axis=0)
    end = tl.load(ExpertEnds + expert)
    rows = first + tl.arange(0, BLOCK_M)
    cols = n * 128 + tl.arange(0, 128)
    valid = rows < end
    acc = tl.full((128, BLOCK_M), 0.0, tl.float32)
    for group in tl.range(K // 128, num_stages=3):
        k = group * 128 + tl.arange(0, 128)
        x = tl.load(X + rows[:, None] * K + k[None, :], mask=valid[:, None], other=0.0)
        weight = tl.load(W + expert * N * K + cols[:, None] * K + k[None, :])
        sx = tl.load(XScale + rows + group * stride_scale_k, mask=valid, other=0.0)
        sw = tl.load(WScale + (expert * (N // 128) + n) * (K // 128) + group)
        # Put the wide dimension first for Hopper WGMMA. Promote each
        # 128-wide dot product with the joint block scale before accumulating.
        acc += tl.dot(weight, tl.trans(x)) * (sx * sw)[None, :]
    tl.store(Out + rows[:, None] * N + cols[None, :], tl.trans(acc), mask=valid[:, None])


def compact_decode_gemm(inputs, weights, out, expert_ends):
    x, x_scale = inputs
    w, w_scale = weights
    experts, n, k = w.shape
    assert expert_ends.shape == (experts,) and expert_ends.dtype == torch.int32 and expert_ends.is_contiguous()
    assert x.is_contiguous() and w.is_contiguous() and out.is_contiguous()
    assert x_scale.dtype == torch.float32 and x_scale.stride(0) == 1
    assert x.shape[0] % DECODE_BLOCK_M == 0
    grid = (x.shape[0] // DECODE_BLOCK_M * (n // 128),)
    _decode_fp8_gemm[grid](
        x,
        x_scale,
        w,
        w_scale,
        out,
        expert_ends,
        x_scale.stride(1),
        experts,
        triton.next_power_of_2(experts),
        n,
        k,
        DECODE_BLOCK_M,
        num_warps=4,
        num_stages=3,
    )
