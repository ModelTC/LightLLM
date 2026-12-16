"""Small-batch FP8 expert GEMMs for the expanded DeepEP decode layout.

DeepGEMM remains the default. For workloads with broadly distributed
routes, set LIGHTLLM_ENABLE_COMPACT_EP_DECODE=1 on every EP rank before
initialization. Concentrated routing can be slower with narrower M tiles.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from lightllm.utils.envs_utils import enable_env_vars


DECODE_BLOCK_M = 32
FP8_BLOCK = 128


class CompactDecodeLayout(NamedTuple):
    expert_alignment: int
    do_zero_padding: bool


_COMPACT_LAYOUT = CompactDecodeLayout(expert_alignment=DECODE_BLOCK_M, do_zero_padding=False)


def _supports_compact_decode(device: torch.device) -> bool:
    return device.type == "cuda" and torch.version.hip is None and torch.cuda.get_device_capability(device)[0] == 9


def select_compact_decode_layout(
    hidden_states, w1, w1_scale, w2, w2_scale, max_routes: int, *, serial: bool
) -> CompactDecodeLayout | None:
    """Choose the layout before dispatch, identically even on idle EP ranks.

    At most max_routes rows can arrive on *one* rank. Rounding each expert
    up to one M tile adds at most experts * (M - 1) rows to the graph grid.
    Use the compact layout when this bound fits within one 128-row tile
    per expert, including an equal bound after launch alignment. Actual
    compute depends on how the routed tokens are distributed.
    """
    if not serial or not enable_env_vars("LIGHTLLM_ENABLE_COMPACT_EP_DECODE"):
        return None
    if w1.ndim != 3 or w2.ndim != 3 or w1_scale is None or w2_scale is None:
        return None
    experts, gate_up, hidden = w1.shape
    intermediate = gate_up // 2
    if (
        0 < max_routes <= experts * (FP8_BLOCK - DECODE_BLOCK_M)
        and gate_up == 2 * intermediate
        and hidden % FP8_BLOCK == intermediate % FP8_BLOCK == 0
        and hidden_states.shape[1] == hidden
        and w2.shape == (experts, hidden, intermediate)
        and w1.is_contiguous()
        and w2.is_contiguous()
        and hidden_states.dtype == torch.bfloat16
        and w1.dtype == w2.dtype == torch.float8_e4m3fn
        and w1_scale.dtype == w2_scale.dtype == torch.float32
        and w1_scale.shape == (experts, gate_up // FP8_BLOCK, hidden // FP8_BLOCK)
        and w2_scale.shape == (experts, hidden // FP8_BLOCK, intermediate // FP8_BLOCK)
        and w1_scale.is_contiguous()
        and w2_scale.is_contiguous()
        and _supports_compact_decode(hidden_states.device)
    ):
        return _COMPACT_LAYOUT
    return None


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
    # Schedule adjacent row tiles at the same column back-to-back. When an
    # expert spans both tiles they immediately reuse the same weight block.
    n_tiles: tl.constexpr = N // 128
    first = (pid // (2 * n_tiles) * 2 + pid % 2) * BLOCK_M
    if first >= tl.load(ExpertEnds + EXPERTS - 1):
        return
    n = pid // 2 % n_tiles
    experts = tl.arange(0, BLOCK_E)
    ends = tl.load(ExpertEnds + experts, mask=experts < EXPERTS, other=0x7FFFFFFF)
    # Upper bound skips empty experts, including consecutive equal endpoints.
    expert = tl.sum((ends <= first).to(tl.int32), axis=0)
    end = tl.load(ExpertEnds + expert)
    rows = first.to(tl.int64) + tl.arange(0, BLOCK_M)
    cols = n * 128 + tl.arange(0, 128)
    valid = rows < end
    acc = tl.full((128, BLOCK_M), 0.0, tl.float32)
    # A rank's expert bank can span more than 2 GiB.
    weight_base = W + expert.to(tl.int64) * (N * K)
    for group in tl.range(K // 128, num_stages=3):
        k = group * 128 + tl.arange(0, 128)
        x = tl.load(X + rows[:, None] * K + k[None, :], mask=valid[:, None], other=0.0)
        weight = tl.load(weight_base + cols[:, None] * K + k[None, :])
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
    # The final partner exits on the GPU before accessing X or Out.
    grid = (triton.cdiv(x.shape[0], 2 * DECODE_BLOCK_M) * 2 * (n // 128),)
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
