# SPDX-License-Identifier: Apache-2.0

"""mHC post-mixing of sublayer outputs into residual streams."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from lightllm.common.triton_utils.autotuner import autotune
from .configs import post_configs, post_key, sync_mhc_async_proj


@triton.jit
def _hc_post_values(layer_value, residual_0, residual_1, residual_2, residual_3, mix_base, post_base):
    """Shared four-stream arithmetic for standalone post and fused post/projection."""
    accumulator_0 = layer_value * tl.load(post_base)
    accumulator_1 = layer_value * tl.load(post_base + 1)
    accumulator_2 = layer_value * tl.load(post_base + 2)
    accumulator_3 = layer_value * tl.load(post_base + 3)

    accumulator_0 += residual_0 * tl.load(mix_base)
    accumulator_0 += residual_1 * tl.load(mix_base + 4)
    accumulator_0 += residual_2 * tl.load(mix_base + 8)
    accumulator_0 += residual_3 * tl.load(mix_base + 12)
    accumulator_1 += residual_0 * tl.load(mix_base + 1)
    accumulator_1 += residual_1 * tl.load(mix_base + 5)
    accumulator_1 += residual_2 * tl.load(mix_base + 9)
    accumulator_1 += residual_3 * tl.load(mix_base + 13)
    accumulator_2 += residual_0 * tl.load(mix_base + 2)
    accumulator_2 += residual_1 * tl.load(mix_base + 6)
    accumulator_2 += residual_2 * tl.load(mix_base + 10)
    accumulator_2 += residual_3 * tl.load(mix_base + 14)
    accumulator_3 += residual_0 * tl.load(mix_base + 3)
    accumulator_3 += residual_1 * tl.load(mix_base + 7)
    accumulator_3 += residual_2 * tl.load(mix_base + 11)
    accumulator_3 += residual_3 * tl.load(mix_base + 15)
    return accumulator_0, accumulator_1, accumulator_2, accumulator_3


@triton.jit
def _hc_post_kernel(
    layer_output,  # 输入 [T, H]，激活 dtype。
    residual,  # [T, S * H] 原始残差。
    residual_mix,  # [T, 4, 4] fp32 稠密混合矩阵，或者 None。
    post_mix,  # [T, S] 门控系数。
    output,  # [T, S * H] 新残差。
    hidden: tl.constexpr,
    layer_stride_m: tl.constexpr,
    residual_stride_m: tl.constexpr,
    mix_stride_m: tl.constexpr,
    post_stride_m: tl.constexpr,
    out_stride_m: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    hidden_block = tl.program_id(1)
    hidden_offsets = hidden_block * BLOCK_H + tl.arange(0, BLOCK_H)
    hidden_mask = hidden_offsets < hidden

    layer_value = tl.load(
        layer_output + token * layer_stride_m + hidden_offsets,
        mask=hidden_mask,
        other=0.0,
    ).to(tl.float32)
    residual_base = residual + token * residual_stride_m + hidden_offsets
    post_base = post_mix + token * post_stride_m
    output_base = output + token * out_stride_m + hidden_offsets
    if residual_mix is None:
        stream = tl.program_id(2)
        value = tl.load(residual_base + stream * hidden, mask=hidden_mask, other=0).to(tl.float32)
        # Round the gated update before adding it to the stream.
        update = (layer_value * tl.load(post_base + stream)).to(residual.dtype.element_ty).to(tl.float32)
        tl.store(output_base + stream * hidden, value + update, mask=hidden_mask)
    else:
        # Load all four residual streams once for the dense mix.
        residual_0 = tl.load(residual_base, mask=hidden_mask, other=0.0).to(tl.float32)
        residual_1 = tl.load(residual_base + hidden, mask=hidden_mask, other=0.0).to(tl.float32)
        residual_2 = tl.load(residual_base + 2 * hidden, mask=hidden_mask, other=0.0).to(tl.float32)
        residual_3 = tl.load(residual_base + 3 * hidden, mask=hidden_mask, other=0.0).to(tl.float32)
        mix_base = residual_mix + token * mix_stride_m
        accumulator_0, accumulator_1, accumulator_2, accumulator_3 = _hc_post_values(
            layer_value, residual_0, residual_1, residual_2, residual_3, mix_base, post_base
        )
        tl.store(output_base, accumulator_0, mask=hidden_mask)
        tl.store(output_base + hidden, accumulator_1, mask=hidden_mask)
        tl.store(output_base + 2 * hidden, accumulator_2, mask=hidden_mask)
        tl.store(output_base + 3 * hidden, accumulator_3, mask=hidden_mask)


@autotune(
    kernel_name="mhc_post:v1",
    configs_gen_func=post_configs,
    static_key_func=post_key,
    run_key_func=lambda layer_output: layer_output.shape[0],
    benchmark_repeats=32,
    benchmark_retries=5,
)
def hc_post(
    layer_output: torch.Tensor,
    residual: torch.Tensor,
    residual_mix: torch.Tensor | None,
    post_mix: torch.Tensor,
    streams: int,
    run_config: dict = None,
) -> torch.Tensor:
    """用一次 Triton launch 将子层输出混回残差 streams。

    T = tokens，S = streams，H = 单条 stream 的 hidden size。

    Args:
        layer_output: [T, H]，连续的 attention / FFN 子层输出。
        residual: [T, S * H]，连续的、该子层 pre-mixing 前保存的原始残差。
        residual_mix: [T, S, S]，fp32；来自 hc_pre_norm。None 表示各残差 stream 独立相加。
        post_mix: [T, S]，每条 stream 的子层输出门控。
        streams: 残差 stream 数 S；稠密混合要求 S = 4。

    Returns:
        新残差 [T, S * H]，dtype 与 layer_output 相同；输入张量保持不变。
        逻辑输出 [T, S, H] 以 fp32 计算：
        out[t, j, h] = post_mix[t, j] * layer_output[t, h]
                       + sum_i residual_mix[t, i, j] * residual.view(T, S, H)[t, i, h]。
        矩阵第一个 stream 维 i 是输入，第二个 stream 维 j 是输出。
    """

    sync_mhc_async_proj(layer_output.device)
    tokens, hidden = layer_output.shape
    identity_residual = residual_mix is None
    assert identity_residual or streams == 4, "dense mHC post-mixing requires four streams"
    output = torch.empty(
        (tokens, streams * hidden),
        dtype=layer_output.dtype,
        device=layer_output.device,
    )
    if not tokens:
        return output
    if run_config is None:
        block_h = 256 if identity_residual else (512 if tokens <= 32 else 1024)
        run_config = {"BLOCK_H": block_h, "num_warps": 4}
    block_h = min(triton.next_power_of_2(hidden), run_config["BLOCK_H"])
    grid = (tokens, triton.cdiv(hidden, block_h), streams if identity_residual else 1)
    _hc_post_kernel[grid](
        layer_output,
        residual,
        residual_mix,
        post_mix,
        output,
        hidden=hidden,
        layer_stride_m=layer_output.stride(0),
        residual_stride_m=residual.stride(0),
        mix_stride_m=0 if identity_residual else residual_mix.stride(0),
        post_stride_m=post_mix.stride(0),
        out_stride_m=output.stride(0),
        BLOCK_H=block_h,
        num_warps=run_config["num_warps"],
        enable_fp_fusion=not identity_residual,
    )
    return output


@triton.jit
def _hc_post_norm_kernel(
    x_ptr: tl.tensor,
    r_ptr: tl.tensor,
    mix_ptr: tl.tensor,
    post_ptr: tl.tensor,
    pre_ptr: tl.tensor,
    norm_ptr: tl.tensor,
    updated_ptr: tl.tensor,
    out_ptr: tl.tensor,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """单遍融合 shifted mHC post 残差更新、previous_pre 合并及子层 RMSNorm。"""
    row = tl.program_id(0).to(tl.int64)
    # 保持列索引向量为 int32，仅把标量行步长转为 int64 防止大批量偏移溢出（D-08）。
    h = tl.arange(0, BLOCK_H)
    valid = h < HIDDEN
    stride_h_i64 = tl.cast(HIDDEN, tl.int64)
    stride_4h_i64 = tl.cast(4 * HIDDEN, tl.int64)
    x = tl.load(x_ptr + row * stride_h_i64 + h, mask=valid, other=0.0).to(tl.float32)
    r_base = r_ptr + row * stride_4h_i64 + h
    r0 = tl.load(r_base, mask=valid, other=0.0).to(tl.float32)
    r1 = tl.load(r_base + stride_h_i64, mask=valid, other=0.0).to(tl.float32)
    r2 = tl.load(r_base + 2 * stride_h_i64, mask=valid, other=0.0).to(tl.float32)
    r3 = tl.load(r_base + 3 * stride_h_i64, mask=valid, other=0.0).to(tl.float32)
    r0, r1, r2, r3 = _hc_post_values(
        layer_value=x,
        residual_0=r0,
        residual_1=r1,
        residual_2=r2,
        residual_3=r3,
        mix_base=mix_ptr + row * 16,
        post_base=post_ptr + row * 4,
    )
    r0 = r0.to(tl.bfloat16).to(tl.float32)
    r1 = r1.to(tl.bfloat16).to(tl.float32)
    r2 = r2.to(tl.bfloat16).to(tl.float32)
    r3 = r3.to(tl.bfloat16).to(tl.float32)
    u_base = updated_ptr + row * stride_4h_i64 + h
    tl.store(u_base, r0, mask=valid)
    tl.store(u_base + stride_h_i64, r1, mask=valid)
    tl.store(u_base + 2 * stride_h_i64, r2, mask=valid)
    tl.store(u_base + 3 * stride_h_i64, r3, mask=valid)
    pre_base = pre_ptr + row * 4
    value = (
        r0 * tl.load(pre_base) + r1 * tl.load(pre_base + 1) + r2 * tl.load(pre_base + 2) + r3 * tl.load(pre_base + 3)
    )
    value = value.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(value * value, axis=0) / HIDDEN + EPS)
    norm = tl.load(norm_ptr + h, mask=valid, other=0.0)
    tl.store(out_ptr + row * stride_h_i64 + h, value * inv * norm, mask=valid)
