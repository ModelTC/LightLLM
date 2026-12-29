# SPDX-License-Identifier: Apache-2.0

"""mHC pre-mixing fused with the following RMSNorm."""

from __future__ import annotations

import contextlib
import os
from typing import Tuple

import torch
import triton
import triton.language as tl

from lightllm.common.triton_utils.autotuner import AutotuneKernelType, Autotuner, autotune
from lightllm.utils.envs_utils import enable_env_vars

from .configs import (
    arm_mhc_async_proj,
    decode_post_pre_configs,
    decode_post_pre_key,
    get_mhc_proj_stream,
    is_mhc_async_armed,
    pre_norm_configs,
    pre_norm_key,
    projection_configs,
    projection_key,
    set_mhc_pending_event,
    sync_mhc_async_proj,
)
from .post import _hc_post_norm_kernel, _hc_post_values, hc_post

LIGHTLLM_DISABLE_DEEPGEMM_MHC = os.getenv("LIGHTLLM_DISABLE_DEEPGEMM_MHC", "False").upper() in ["ON", "TRUE", "1"]


@triton.jit
def _hc_mix_weights(
    gemm_partial,  # 输入 [P, T, M]，fp32；投影的 split-K 部分和。
    sqrsum_partial,  # 输入 [P, T]，fp32；残差平方和的 split-K 部分和。
    scale,  # 输入 [3]，fp32；pre、post、residual 三组缩放系数。
    base,  # 输入 [M]，fp32；M = 2 * S + S * S。
    token,
    gemm_stride_s,
    gemm_stride_m: tl.constexpr,
    sqrsum_stride_s,
    sqrsum_stride_m: tl.constexpr,
    FLATTENED_HIDDEN: tl.constexpr,
    RMS_EPS: tl.constexpr,
    STREAMS: tl.constexpr,
    HC_EPS: tl.constexpr,
    POST_MULTIPLIER: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
    N_SPLITS,
    BLOCK_SPLITS: tl.constexpr,
    UNROLL_SINKHORN: tl.constexpr,
):
    """Reduce split-K partitions in parallel and compute the three mixing weights."""
    splits = tl.arange(0, BLOCK_SPLITS)
    stream_offsets = tl.arange(0, STREAMS)
    matrix_offsets = tl.arange(0, STREAMS * STREAMS)
    partial_base = gemm_partial + splits[:, None] * gemm_stride_s + token * gemm_stride_m
    pre_raw = tl.sum(tl.load(partial_base + stream_offsets[None, :], splits[:, None] < N_SPLITS, 0.0), axis=0)
    post_raw = tl.sum(
        tl.load(partial_base + STREAMS + stream_offsets[None, :], splits[:, None] < N_SPLITS, 0.0), axis=0
    )
    matrix_raw = tl.sum(
        tl.load(partial_base + 2 * STREAMS + matrix_offsets[None, :], splits[:, None] < N_SPLITS, 0.0), axis=0
    )
    sqrsum = tl.sum(
        tl.load(sqrsum_partial + splits * sqrsum_stride_s + token * sqrsum_stride_m, splits < N_SPLITS, 0.0),
        axis=0,
    )
    inv_rms = tl.rsqrt(sqrsum / FLATTENED_HIDDEN + RMS_EPS)
    pre_raw *= inv_rms
    post_raw *= inv_rms
    matrix_raw *= inv_rms

    pre_values = tl.sigmoid(pre_raw * tl.load(scale) + tl.load(base + stream_offsets)) + HC_EPS
    post_values = POST_MULTIPLIER * tl.sigmoid(post_raw * tl.load(scale + 1) + tl.load(base + STREAMS + stream_offsets))

    residual_logits = matrix_raw * tl.load(scale + 2) + tl.load(base + 2 * STREAMS + matrix_offsets)
    residual_logits = tl.reshape(residual_logits, (STREAMS, STREAMS))
    residual_logits = residual_logits - tl.max(residual_logits, axis=1)[:, None]
    matrix = tl.exp(residual_logits)
    # Keep the original division form instead of explicitly approximating reciprocals.
    matrix = matrix / tl.sum(matrix, axis=1)[:, None]
    matrix += HC_EPS
    matrix = matrix / (tl.sum(matrix, axis=0)[None, :] + HC_EPS)
    for _ in tl.range(1, SINKHORN_ITERS, loop_unroll_factor=max(1, SINKHORN_ITERS - 1) if UNROLL_SINKHORN else 1):
        matrix = matrix / (tl.sum(matrix, axis=1)[:, None] + HC_EPS)
        matrix = matrix / (tl.sum(matrix, axis=0)[None, :] + HC_EPS)

    return pre_values, post_values, matrix


@triton.jit(do_not_specialize=["N_SPLITS", "gemm_stride_s", "sqrsum_stride_s"])
def _hc_pre_norm_kernel(
    x,  # 输入 [T, S * H]，bf16；逻辑形状 [T, S, H]。
    gemm_partial,
    sqrsum_partial,
    scale,
    base,
    post,
    residual_mix,
    norm_weight,  # 输入 [H]，子层 RMSNorm 权重，通常为 bf16。
    output,  # 输出 [T, H]，bf16；加权合并后再做 RMSNorm。
    hidden: tl.constexpr,
    x_stride_m: tl.constexpr,
    gemm_stride_s,
    gemm_stride_m: tl.constexpr,
    sqrsum_stride_s,
    sqrsum_stride_m: tl.constexpr,
    out_stride_m: tl.constexpr,
    STREAMS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    POST_MULTIPLIER: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
    N_SPLITS,
    BLOCK_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNROLL_SINKHORN: tl.constexpr = True,
    previous_pre=None,
    next_pre=None,
    SHIFT_PRE: tl.constexpr = False,
):
    """Fuse split reduction, Sinkhorn, stream mixing and sublayer RMSNorm."""
    token = tl.program_id(0)
    pre_values, post_values, matrix = _hc_mix_weights(
        gemm_partial,
        sqrsum_partial,
        scale,
        base,
        token,
        gemm_stride_s,
        gemm_stride_m,
        sqrsum_stride_s,
        sqrsum_stride_m,
        STREAMS * hidden,
        RMS_EPS,
        STREAMS,
        HC_EPS,
        POST_MULTIPLIER,
        SINKHORN_ITERS,
        N_SPLITS,
        BLOCK_SPLITS,
        UNROLL_SINKHORN,
    )
    tl.store(post + token * STREAMS + tl.arange(0, STREAMS), post_values)
    if SHIFT_PRE:
        offsets = token * STREAMS + tl.arange(0, STREAMS)
        tl.store(next_pre + offsets, pre_values)
        pre_values = tl.load(previous_pre + offsets)
    tl.store(
        residual_mix + token * STREAMS * STREAMS + tl.arange(0, STREAMS * STREAMS),
        tl.reshape(matrix, (STREAMS * STREAMS,)),
    )
    hidden_offsets = tl.arange(0, BLOCK_H)
    hidden_mask = hidden_offsets < hidden
    accumulator = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for stream in tl.static_range(STREAMS):
        residual = tl.load(
            x + token * x_stride_m + stream * hidden + hidden_offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        pre_value = tl.sum(tl.where(tl.arange(0, STREAMS) == stream, pre_values, 0.0), axis=0)
        accumulator += residual * pre_value

    # Preserve the checkpoint's bf16 rounding between stream mixing and RMSNorm.
    rounded = accumulator.to(tl.bfloat16).to(tl.float32)
    variance = tl.sum(rounded * rounded, axis=0) / hidden
    inv_rms = tl.rsqrt(variance + NORM_EPS)
    weight = tl.load(norm_weight + hidden_offsets, mask=hidden_mask, other=0.0)
    tl.store(
        output + token * out_stride_m + hidden_offsets,
        rounded * inv_rms * weight,
        mask=hidden_mask,
    )


def _compute_prenorm_splits(tokens: int, flattened_hidden: int, device: torch.device) -> int:
    """由 T = tokens、K = flattened_hidden 和设备 SM 数确定 split-K 分片数 P。

    tokens 和 flattened_hidden 为整数，device 指定 CUDA 设备；返回整数 P。
    P 决定 gemm_partial [P, T, M] 和 sqrsum_partial [P, T] 的首维，
    其中 M = 2 * S + S * S，S 为 stream 数。
    """
    grid_size = triton.cdiv(tokens, 64)
    k_blocks = triton.cdiv(flattened_hidden, 64)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(sms // max(grid_size, 1), k_blocks // 4))


@triton.jit
def _hc_post_prenorm_kernel(
    layer_output,
    residual,
    residual_mix,
    post_mix,
    fn,
    updated_residual,
    gemm_partial,
    sqrsum_partial,
    TOKENS: tl.constexpr,
    HIDDEN: tl.constexpr,
    SPLIT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fuse post-mixing and the next projection for small decode batches."""
    token = tl.program_id(0)
    mix_tile = tl.program_id(1)
    split = tl.program_id(2)
    columns = split * SPLIT_H + tl.arange(0, BLOCK_H)
    mask = (columns < HIDDEN) & (tl.arange(0, BLOCK_H) < SPLIT_H)
    values = tl.load(layer_output + token * HIDDEN + columns, mask, 0.0).to(tl.float32)
    residual_ptr = residual + token * 4 * HIDDEN + columns
    r0 = tl.load(residual_ptr, mask, 0.0).to(tl.float32)
    r1 = tl.load(residual_ptr + HIDDEN, mask, 0.0).to(tl.float32)
    r2 = tl.load(residual_ptr + 2 * HIDDEN, mask, 0.0).to(tl.float32)
    r3 = tl.load(residual_ptr + 3 * HIDDEN, mask, 0.0).to(tl.float32)
    r0, r1, r2, r3 = _hc_post_values(values, r0, r1, r2, r3, residual_mix + token * 16, post_mix + token * 4)
    # The following pre must see the same bf16 residual as a standalone post.
    r0 = r0.to(tl.bfloat16).to(tl.float32)
    r1 = r1.to(tl.bfloat16).to(tl.float32)
    r2 = r2.to(tl.bfloat16).to(tl.float32)
    r3 = r3.to(tl.bfloat16).to(tl.float32)
    if mix_tile == 0:
        updated_ptr = updated_residual + token * 4 * HIDDEN + columns
        tl.store(updated_ptr, r0, mask)
        tl.store(updated_ptr + HIDDEN, r1, mask)
        tl.store(updated_ptr + 2 * HIDDEN, r2, mask)
        tl.store(updated_ptr + 3 * HIDDEN, r3, mask)
        sqrsum = tl.sum(tl.where(mask, r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, 0.0), 0)
        tl.store(sqrsum_partial + split * TOKENS + token, sqrsum)
    mixes = mix_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    weights_ptr = fn + mixes[:, None] * 4 * HIDDEN + columns[None, :]
    weights_mask = (mixes[:, None] < 24) & mask[None, :]
    products = tl.load(weights_ptr, weights_mask, 0.0) * r0[None, :]
    products += tl.load(weights_ptr + HIDDEN, weights_mask, 0.0) * r1[None, :]
    products += tl.load(weights_ptr + 2 * HIDDEN, weights_mask, 0.0) * r2[None, :]
    products += tl.load(weights_ptr + 3 * HIDDEN, weights_mask, 0.0) * r3[None, :]
    projections = tl.sum(products, 1)
    tl.store(gemm_partial + split * TOKENS * 24 + token * 24 + mixes, projections, mixes < 24)


@autotune(
    kernel_name="mhc_pre_norm:v1",
    configs_gen_func=pre_norm_configs,
    static_key_func=pre_norm_key,
    run_key_func=lambda x: x.shape[0],
    benchmark_repeats=32,
    benchmark_retries=5,
)
def _finish_pre_norm(
    x,
    gemm_partial,
    sqrsum_partial,
    scale,
    base,
    norm_weight,
    streams,
    rms_eps,
    norm_eps,
    hc_eps,
    sinkhorn_iters,
    post_multiplier,
    run_config=None,
    previous_pre=None,
    next_pre=None,
):
    tokens, flattened_hidden = x.shape
    hidden = flattened_hidden // streams
    n_splits = gemm_partial.shape[0]
    post = torch.empty((tokens, streams), dtype=torch.float32, device=x.device)
    residual_mix = torch.empty((tokens, streams, streams), dtype=torch.float32, device=x.device)
    layer_input = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    _hc_pre_norm_kernel[(tokens,)](
        x,
        gemm_partial,
        sqrsum_partial,
        scale,
        base,
        post,
        residual_mix,
        norm_weight,
        layer_input,
        hidden=hidden,
        x_stride_m=x.stride(0),
        gemm_stride_s=gemm_partial.stride(0),
        gemm_stride_m=gemm_partial.stride(1),
        sqrsum_stride_s=sqrsum_partial.stride(0),
        sqrsum_stride_m=sqrsum_partial.stride(1),
        out_stride_m=layer_input.stride(0),
        RMS_EPS=rms_eps,
        STREAMS=streams,
        HC_EPS=hc_eps,
        POST_MULTIPLIER=post_multiplier,
        SINKHORN_ITERS=sinkhorn_iters,
        N_SPLITS=n_splits,
        NORM_EPS=norm_eps,
        BLOCK_SPLITS=triton.next_power_of_2(n_splits),
        BLOCK_H=triton.next_power_of_2(hidden),
        UNROLL_SINKHORN=run_config.get("unroll_sinkhorn", True) if run_config else True,
        num_warps=run_config["num_warps"] if run_config else 4,
        previous_pre=previous_pre,
        next_pre=next_pre,
        SHIFT_PRE=previous_pre is not None,
    )
    return layer_input, residual_mix, post


@autotune(
    kernel_name="mhc_prenorm_projection:v1",
    configs_gen_func=projection_configs,
    static_key_func=projection_key,
    run_key_func=lambda x: x.shape[0],
    benchmark_repeats=32,
    benchmark_retries=5,
)
def _hc_prenorm_projection(x, fn, run_config=None):
    from deep_gemm import tf32_hc_prenorm_gemm

    tokens, flattened_hidden = x.shape
    n_splits = run_config.get("n_splits", 0) if run_config else 0
    if not n_splits:
        n_splits = _compute_prenorm_splits(tokens, flattened_hidden, x.device)
    n_splits = max(1, min(n_splits, triton.cdiv(flattened_hidden, 64) // 4))
    gemm_partial = torch.empty((n_splits, tokens, fn.shape[0]), dtype=torch.float32, device=x.device)
    sqrsum_partial = torch.empty((n_splits, tokens), dtype=torch.float32, device=x.device)
    tf32_hc_prenorm_gemm(x, fn, gemm_partial, sqrsum_partial, n_splits)
    return gemm_partial, sqrsum_partial


def _hc_post_prenorm_projection(layer_output, residual, residual_mix, post_mix, fn, run_config=None):
    tokens, hidden = layer_output.shape
    if run_config is None:
        run_config = {"n_splits": 8, "BLOCK_M": 1 if tokens < 8 else 2 if tokens < 16 else 4, "num_warps": 4}
    n_splits = run_config["n_splits"]
    block_m = run_config["BLOCK_M"]
    split_h = triton.cdiv(hidden, n_splits)
    updated = torch.empty_like(residual)
    gemm_partial = torch.empty((n_splits, tokens, 24), dtype=torch.float32, device=residual.device)
    sqrsum_partial = torch.empty((n_splits, tokens), dtype=torch.float32, device=residual.device)
    _hc_post_prenorm_kernel[(tokens, triton.cdiv(24, block_m), n_splits)](
        layer_output,
        residual,
        residual_mix,
        post_mix,
        fn,
        updated,
        gemm_partial,
        sqrsum_partial,
        TOKENS=tokens,
        HIDDEN=hidden,
        SPLIT_H=split_h,
        BLOCK_H=triton.next_power_of_2(split_h),
        BLOCK_M=block_m,
        num_warps=run_config["num_warps"],
    )
    return updated, gemm_partial, sqrsum_partial


@autotune(
    kernel_name="mhc_post_pre_norm_decode:v1",
    configs_gen_func=decode_post_pre_configs,
    static_key_func=decode_post_pre_key,
    run_key_func=lambda layer_output: layer_output.shape[0],
    benchmark_repeats=32,
    benchmark_retries=5,
)
def _hc_post_pre_norm_decode(
    layer_output,
    residual,
    residual_mix,
    post_mix,
    fn,
    scale,
    base,
    norm_weight,
    streams,
    rms_eps,
    norm_eps,
    hc_eps,
    sinkhorn_iters,
    post_multiplier,
    run_config=None,
    previous_pre=None,
):
    sync_mhc_async_proj(layer_output.device)
    updated, gp, sp = _hc_post_prenorm_projection(
        layer_output, residual, residual_mix, post_mix, fn, run_config=run_config
    )
    norm_config = {"num_warps": run_config["norm_num_warps"] if run_config else 4, "unroll_sinkhorn": True}
    next_pre = torch.empty_like(previous_pre) if previous_pre is not None else None
    x, mix, post = _finish_pre_norm(
        updated,
        gp,
        sp,
        scale,
        base,
        norm_weight,
        streams,
        rms_eps,
        norm_eps,
        hc_eps,
        sinkhorn_iters,
        post_multiplier,
        run_config=norm_config,
        previous_pre=previous_pre,
        next_pre=next_pre,
    )
    if next_pre is not None:
        return x, updated, mix, post, next_pre
    return x, updated, mix, post


def _project_pre_norm_inputs(x: torch.Tensor, fn: torch.Tensor, streams: int) -> tuple[torch.Tensor, torch.Tensor]:
    assert streams == 4, "the fused mHC kernel is specialized for four streams"
    if not LIGHTLLM_DISABLE_DEEPGEMM_MHC:
        return _hc_prenorm_projection(x, fn)

    # PyTorch produces one complete partition: [1, T, M] and [1, T].
    x_fp32 = x.float()
    gemm_partial = (x_fp32 @ fn.T).unsqueeze(0)
    sqrsum_partial = x_fp32.square().sum(dim=-1).unsqueeze(0)
    return gemm_partial, sqrsum_partial


def hc_pre_norm(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    streams: int,
    rms_eps: float,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    post_multiplier: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将 mHC pre-mixing 与紧随其后的子层 RMSNorm 融合。

    T = tokens，S = streams，H = 单条 stream 的 hidden size，M = 2 * S + S * S。

    Args:
        x: [T, S * H]，连续的 bf16 残差激活；逻辑形状 [T, S, H]。
        fn: [M, S * H]，连续的 fp32 投影权重。
        scale: [3]，fp32；分别缩放 pre、post、residual logits。
        base: [M]，fp32；按 [S, S, S * S] 分组的偏置。
        norm_weight: [H]，连续的子层 RMSNorm 权重，通常为 bf16。
        streams: 残差 stream 数 S；当前要求 S = 4。
        rms_eps: 在 S * H 维计算投影前 RMS 倒数时使用的 epsilon。
        norm_eps: 合并 stream 后，在 H 维做子层 RMSNorm 时使用的 epsilon。
        hc_eps: pre sigmoid 后的偏移量及 Sinkhorn 的稳定项。
        sinkhorn_iters: Sinkhorn 迭代次数。
        post_multiplier: post sigmoid 的乘数，默认 2.0。

    Returns:
        (layer_input, residual_mix, post_mix)：分别为 bf16 [T, H]、fp32 [T, S, S]、fp32 [T, S]。
        layer_input 已完成子层 RMSNorm；residual_mix[t, i, j] 对应输入 i 到输出 j。
        x 保持不变，留给对应 hc_post 使用。

    默认用 DeepGEMM 融合投影与平方和计算，Triton 完成 Sinkhorn、stream 合并和 RMSNorm。
    合并结果先舍入到 bf16，再做 RMSNorm。
    LIGHTLLM_DISABLE_DEEPGEMM_MHC=1 禁用 DeepGEMM，改用 PyTorch 计算投影与平方和。
    """

    sync_mhc_async_proj(x.device)
    gemm_partial, sqrsum_partial = _project_pre_norm_inputs(x, fn, streams)
    return _finish_pre_norm(
        x,
        gemm_partial,
        sqrsum_partial,
        scale,
        base,
        norm_weight,
        streams,
        rms_eps,
        norm_eps,
        hc_eps,
        sinkhorn_iters,
        post_multiplier,
    )


def shifted_hc_pre_norm(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    streams: int,
    rms_eps: float,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    *,
    previous_pre: torch.Tensor,
    post_multiplier: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """用上一子层的 pre 系数混合 streams，并为下一子层计算新的 pre 系数。

    previous_pre 是连续的 fp32 [T, S] 张量。其他输入与 hc_pre_norm 相同。
    返回 (layer_input, residual_mix, post_mix, next_pre)，其中 next_pre 为 fp32 [T, S]。
    """
    sync_mhc_async_proj(x.device)
    if (
        enable_env_vars("LIGHTLLM_MHC_ASYNC_PROJ")
        and not LIGHTLLM_DISABLE_DEEPGEMM_MHC
        and x.is_cuda
        and x.dtype == torch.bfloat16
    ):
        get_mhc_proj_stream(x.device)
        arm_mhc_async_proj(x.device)
    # TODO: Fuse projection, square-sum accumulation and stream mixing to share one read of x.
    gemm_partial, sqrsum_partial = _project_pre_norm_inputs(x, fn, streams)
    next_pre = torch.empty_like(previous_pre)
    layer_input, residual_mix, post_mix = _finish_pre_norm(
        x,
        gemm_partial,
        sqrsum_partial,
        scale,
        base,
        norm_weight,
        streams,
        rms_eps,
        norm_eps,
        hc_eps,
        sinkhorn_iters,
        post_multiplier,
        previous_pre=previous_pre,
        next_pre=next_pre,
    )
    return layer_input, residual_mix, post_mix, next_pre


def hc_post_pre_norm(
    layer_output: torch.Tensor,
    residual: torch.Tensor,
    residual_mix: torch.Tensor,
    post_mix: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    streams: int,
    rms_eps: float,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    post_multiplier: float = 2.0,
    previous_pre: torch.Tensor = None,
) -> tuple[torch.Tensor, ...]:
    """Complete a deferred post and run the next pre + RMSNorm.

    Uses the same flat residuals and mix layout as hc_post / hc_pre_norm.
    Returns (layer_input [T, H], residual [T, S * H], residual_mix [T, S, S], post_mix [T, S]).
    Small decode batches fuse post with the projection; larger batches reuse
    hc_post and DeepGEMM. Both paths preserve bf16 rounding of the updated residual.
    With previous_pre, use V4.1's shifted mixing and append the next pre coefficients.
    """
    sync_mhc_async_proj(layer_output.device)
    tokens, hidden = layer_output.shape
    assert streams == 4
    if (
        previous_pre is not None
        and enable_env_vars("LIGHTLLM_MHC_ASYNC_PROJ")
        and not LIGHTLLM_DISABLE_DEEPGEMM_MHC
        and not Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL)
        and layer_output.is_cuda
        and layer_output.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and 32 <= tokens <= 256
        and hidden >= 4096
    ):
        return _hc_shifted_post_pre_norm_async(
            layer_output=layer_output,
            residual=residual,
            residual_mix=residual_mix,
            post_mix=post_mix,
            fn=fn,
            scale=scale,
            base=base,
            norm_weight=norm_weight,
            rms_eps=rms_eps,
            norm_eps=norm_eps,
            hc_eps=hc_eps,
            sinkhorn_iters=sinkhorn_iters,
            post_multiplier=post_multiplier,
            previous_pre=previous_pre,
            use_async_stream=is_mhc_async_armed(layer_output.device),
        )
    # Shifted mixing saves a launch at small batches; from 16 rows the
    # separate DeepGEMM projection is faster on Hopper.
    fused_token_limit = 8 if previous_pre is not None else 16
    if tokens <= fused_token_limit and not LIGHTLLM_DISABLE_DEEPGEMM_MHC:
        return _hc_post_pre_norm_decode(
            layer_output,
            residual,
            residual_mix,
            post_mix,
            fn,
            scale,
            base,
            norm_weight,
            streams,
            rms_eps,
            norm_eps,
            hc_eps,
            sinkhorn_iters,
            post_multiplier,
            previous_pre=previous_pre,
        )
    else:
        updated = hc_post(layer_output, residual, residual_mix, post_mix, streams)
        if previous_pre is not None:
            result = shifted_hc_pre_norm(
                updated,
                fn,
                scale,
                base,
                norm_weight,
                streams,
                rms_eps,
                norm_eps,
                hc_eps,
                sinkhorn_iters,
                previous_pre=previous_pre,
                post_multiplier=post_multiplier,
            )
            return result[0], updated, *result[1:]
        layer_input, next_residual_mix, next_post_mix = hc_pre_norm(
            updated,
            fn,
            scale,
            base,
            norm_weight,
            streams,
            rms_eps,
            norm_eps,
            hc_eps,
            sinkhorn_iters,
            post_multiplier,
        )
    return layer_input, updated, next_residual_mix, next_post_mix


def _hc_shifted_post_pre_norm_async(
    layer_output: torch.Tensor,
    residual: torch.Tensor,
    residual_mix: torch.Tensor,
    post_mix: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    post_multiplier: float,
    previous_pre: torch.Tensor,
    use_async_stream: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """执行 shifted mHC：主流立刻融合产出下一子层输入；Decode CUDA Graph 捕获期副流异步计算下个边界系数。"""
    tokens, hidden = layer_output.shape
    updated = torch.empty_like(residual)
    output = torch.empty_like(layer_output)
    post_num_warps = 8 if tokens > 128 else 16
    _hc_post_norm_kernel[(tokens,)](
        x_ptr=layer_output,
        r_ptr=residual,
        mix_ptr=residual_mix,
        post_ptr=post_mix,
        pre_ptr=previous_pre,
        norm_ptr=norm_weight,
        updated_ptr=updated,
        out_ptr=output,
        HIDDEN=hidden,
        EPS=norm_eps,
        BLOCK_H=triton.next_power_of_2(hidden),
        num_warps=post_num_warps,
    )

    main_stream = torch.cuda.current_stream(layer_output.device) if use_async_stream else None
    proj_stream = None
    if use_async_stream:
        ev_post = torch.cuda.Event()
        ev_post.record(main_stream)
        proj_stream = get_mhc_proj_stream(layer_output.device)
        updated.record_stream(proj_stream)
        stream_ctx = torch.cuda.stream(proj_stream)
    else:
        # Eager 期在主流同步运行同一对核，确保 CUDA Graph 捕获前完成全部 Triton JIT 预热。
        stream_ctx = contextlib.nullcontext()

    with stream_ctx:
        if proj_stream is not None:
            proj_stream.wait_event(ev_post)
        gp, sp = _hc_prenorm_projection(updated, fn)
        next_pre = torch.empty_like(previous_pre)
        post = torch.empty_like(post_mix)
        mix = torch.empty_like(residual_mix)
        _hc_shifted_weights_kernel[(tokens,)](
            gp_ptr=gp,
            sp_ptr=sp,
            scale_ptr=scale,
            base_ptr=base,
            post_ptr=post,
            mix_ptr=mix,
            pre_ptr=next_pre,
            tokens=tokens,
            n_splits=gp.shape[0],
            HIDDEN=hidden,
            BLOCK_SPLITS=triton.next_power_of_2(gp.shape[0]),
            RMS_EPS=rms_eps,
            HC_EPS=hc_eps,
            POST_MULTIPLIER=post_multiplier,
            SINKHORN_ITERS=sinkhorn_iters,
            num_warps=1,
        )
        if proj_stream is not None and main_stream is not None:
            next_pre.record_stream(main_stream)
            post.record_stream(main_stream)
            mix.record_stream(main_stream)
            ev_done = torch.cuda.Event()
            ev_done.record(proj_stream)
            set_mhc_pending_event(layer_output.device, ev_done)
    return output, updated, mix, post, next_pre


@triton.jit(do_not_specialize=["tokens", "n_splits"])
def _hc_shifted_weights_kernel(
    gp_ptr: tl.tensor,
    sp_ptr: tl.tensor,
    scale_ptr: tl.tensor,
    base_ptr: tl.tensor,
    post_ptr: tl.tensor,
    mix_ptr: tl.tensor,
    pre_ptr: tl.tensor,
    tokens: int,
    n_splits: int,
    HIDDEN: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    POST_MULTIPLIER: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
):
    """归约 split-K 投影部分和并计算下一边界所需的 pre/post/residual 系数。"""
    row = tl.program_id(0).to(tl.int64)
    tokens_i64 = tl.cast(tokens, tl.int64)
    pre, post, matrix = _hc_mix_weights(
        gemm_partial=gp_ptr,
        sqrsum_partial=sp_ptr,
        scale=scale_ptr,
        base=base_ptr,
        token=row,
        gemm_stride_s=tokens_i64 * 24,
        gemm_stride_m=24,
        sqrsum_stride_s=tokens_i64,
        sqrsum_stride_m=1,
        FLATTENED_HIDDEN=4 * HIDDEN,
        RMS_EPS=RMS_EPS,
        STREAMS=4,
        HC_EPS=HC_EPS,
        POST_MULTIPLIER=POST_MULTIPLIER,
        SINKHORN_ITERS=SINKHORN_ITERS,
        N_SPLITS=n_splits,
        BLOCK_SPLITS=BLOCK_SPLITS,
        UNROLL_SINKHORN=True,
    )
    tl.store(pre_ptr + row * 4 + tl.arange(0, 4), pre)
    tl.store(post_ptr + row * 4 + tl.arange(0, 4), post)
    tl.store(mix_ptr + row * 16 + tl.arange(0, 16), tl.reshape(matrix, (16,)))
