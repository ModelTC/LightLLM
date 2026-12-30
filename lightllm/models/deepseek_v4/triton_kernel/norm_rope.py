# Copyright 2023-2024 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Triton implementation of the DSV4 math adapted from SGLang commit
# 8cea0473ea5299bc04885f8f6ba71269415a39b5.

from typing import Literal

import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.kv_copy.packed_nvfp4 import (
    quantize_packed_nvfp4,
    write_packed_nvfp4,
)
from lightllm.models.deepseek3_2.triton_kernel.hadamard_transform import _butterfly_stage
from lightllm.utils.custom_kernel_utis import get_pdl_launch_kwargs


@triton.jit
def _q_norm_rope_kernel(
    q_input,
    q_output,
    cos_table,
    sin_table,
    position_ids,
    q_input_stride,
    q_output_stride,
    num_rows,
    NUM_HEADS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    dim = tl.arange(0, 512)
    batch = (row // NUM_HEADS).to(tl.int64)
    head = row % NUM_HEADS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    pos = tl.load(position_ids + batch, mask=row < num_rows, other=0)
    x = tl.load(
        q_input + batch[:, None] * q_input_stride + head[:, None] * 512 + dim[None, :],
        mask=row[:, None] < num_rows,
        other=0,
    ).to(tl.float32)
    norm = tl.rsqrt(tl.sum(x * x, axis=1) / 512 + EPS)
    # Main Q rounds RMSNorm to BF16 before applying RoPE.
    x = (x * norm[:, None]).to(tl.bfloat16).to(tl.float32)
    out_base = q_output + batch[:, None] * q_output_stride + head[:, None] * 512
    tl.store(out_base + dim[None, :], x, mask=(row[:, None] < num_rows) & (dim[None, :] < 448))
    pair = tl.arange(0, 32)
    rope_dim = tl.arange(0, 64)
    rope_base = q_input + batch[:, None] * q_input_stride + head[:, None] * 512 + 448
    rope = tl.load(rope_base + rope_dim[None, :], mask=row[:, None] < num_rows, other=0).to(tl.float32)
    rope = (rope * norm[:, None]).to(tl.bfloat16).to(tl.float32)
    real, imag = tl.split(tl.reshape(rope, (BLOCK_R, 32, 2)))
    offsets = pos[:, None] * 32 + pair[None, :]
    mask = row[:, None] < num_rows
    cos = tl.load(cos_table + offsets, mask=mask, other=1)
    sin = tl.load(sin_table + offsets, mask=mask, other=0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    rope = tl.reshape(tl.join(real * cos - imag * sin, real * sin + imag * cos), (BLOCK_R, 64))
    tl.store(out_base + 448 + rope_dim[None, :], rope, mask=mask)


@triton.jit
def _kv_norm_rope_to_swa_kernel(
    kv,
    kv_norm_weight,
    cos_table,
    sin_table,
    position_ids,
    swa_write_slots,
    swa_runtime_write_slots,
    swa_kv_buffer,
    req_to_swa,
    kv_stride,
    EPS: tl.constexpr,
    SWA_PAGE_TOKEN_NUM: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    WRITE_SWA_RUNTIME: tl.constexpr,
    BF16_ROUNDING: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    dim = tl.arange(0, 512)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(kv + row * kv_stride + dim).to(tl.float32)
    w = tl.load(kv_norm_weight + dim).to(tl.float32)
    norm = (
        1 / tl.sqrt(tl.sum(x * x, axis=0) / 512 + EPS) if BF16_ROUNDING else tl.rsqrt(tl.sum(x * x, axis=0) / 512 + EPS)
    )
    x = x * norm * w
    if BF16_ROUNDING:
        x = x.to(tl.bfloat16).to(tl.float32)
    groups = tl.arange(0, 8)
    cols = tl.arange(0, 64)
    grouped = tl.reshape(x, (8, 64))
    scale = tl.maximum(tl.max(tl.abs(grouped), axis=1), 1e-4) / 448
    bits = scale.to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    inv_scale = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    quantized = tl.clamp(grouped * inv_scale[:, None], -448, 448)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    real, imag = tl.split(tl.reshape(x, (8, 32, 2)))
    pair = tl.arange(0, 32)
    pos = tl.load(position_ids + row)
    offsets = pos * 32 + pair
    cos = tl.load(cos_table + offsets)
    sin = tl.load(sin_table + offsets)
    rope = tl.reshape(
        tl.join(real * cos[None, :] - imag * sin[None, :], real * sin[None, :] + imag * cos[None, :]), (8, 64)
    )
    if BF16_ROUNDING:
        rope = rope.to(tl.bfloat16).to(tl.float32)
    for destination in tl.static_range(2 if WRITE_SWA_RUNTIME else 1):
        slot = tl.load(swa_write_slots + row) if destination == 0 else tl.load(swa_runtime_write_slots + row)
        slot = slot.to(tl.int64)
        valid_slot = True if destination == 0 else slot >= 0
        page, offset = slot // SWA_PAGE_TOKEN_NUM, slot % SWA_PAGE_TOKEN_NUM
        value_base = page * PAGE_BYTES + offset * 576
        buffer = swa_kv_buffer if destination == 0 else req_to_swa
        tl.store(
            buffer.to(tl.pointer_type(tl.float8e4nv)) + value_base + groups[:, None] * 64 + cols[None, :],
            quantized,
            mask=(groups[:, None] < 7) & valid_slot,
        )
        tl.store(
            buffer + page * PAGE_BYTES + SWA_PAGE_TOKEN_NUM * 576 + offset * 8 + groups,
            exponent,
            mask=(groups < 7) & valid_slot,
        )
        rope_ptr = tl.broadcast_to(
            buffer.to(tl.pointer_type(tl.bfloat16)) + (value_base + 448) // 2 + cols[None, :], (8, 64)
        )
        tl.store(rope_ptr, rope, mask=(groups[:, None] == 7) & valid_slot)


@triton.jit
def _indexer_rope_hadamard_quant_kernel(
    q_input,
    weight,
    cos_table,
    sin_table,
    position_ids,
    q_fp8,
    weights_out,
    NUM_HEADS: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    dim = tl.arange(0, 128)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    head_weight = tl.load(weight + row).to(tl.float32)
    x = tl.load(q_input + row[:, None] * 128 + dim[None, :]).to(tl.float32)
    real, imag = tl.split(tl.reshape(x, (BLOCK_R, 64, 2)))
    pair = tl.arange(0, 64)
    token_index = tl.program_id(0) // (NUM_HEADS // BLOCK_R)
    pos = tl.load(position_ids + token_index)
    offsets = pos * 32 + (pair - 32)
    cos = tl.load(cos_table + offsets, mask=pair >= 32, other=1)[None, :]
    sin = tl.load(sin_table + offsets, mask=pair >= 32, other=0)[None, :]
    x = tl.reshape(tl.join(real * cos - imag * sin, real * sin + imag * cos), (BLOCK_R, 128))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    for stage in tl.static_range(7):
        x = _butterfly_stage(x, 64 >> stage, 1 << stage, BLOCK_R, 128)
    x = x * 0.08838834764831845
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4) / 448
    tl.store(q_fp8 + row[:, None] * 128 + dim[None, :], tl.clamp(x / scale[:, None], -448, 448))
    tl.store(weights_out + row, head_weight * WEIGHT_SCALE * scale)


@torch.no_grad()
def fused_q_norm_rope(q_input, q_output, eps, cos_table, sin_table, position_ids):
    """RMSNorm/RoPE for BF16 Q [T, heads, 512], allowing padded head strides.

    Both RoPE tables are contiguous FP32 tensors of shape [max_position, 32].
    RMSNorm rounds to BF16 before interleaved RoPE on the last 64 dimensions.
    """
    rows = q_input.shape[0] * q_input.shape[1]
    if rows:
        block_r, warps = (1, 1) if rows <= 256 else (4, 2)
        _q_norm_rope_kernel[(triton.cdiv(rows, block_r),)](
            q_input,
            q_output,
            cos_table,
            sin_table,
            position_ids,
            q_input.stride(0),
            q_output.stride(0),
            rows,
            NUM_HEADS=q_input.shape[1],
            EPS=float(eps),
            BLOCK_R=block_r,
            num_warps=warps,
            num_stages=1,
            **get_pdl_launch_kwargs(q_input.device),
        )


@torch.no_grad()
def fused_kv_norm_rope_to_swa(
    kv,
    kv_norm_weight,
    eps,
    cos_table,
    sin_table,
    position_ids,
    swa_write_slots,
    swa_kv_buffer,
    swa_page_token_num,
    swa_runtime_write_slots=None,
    req_to_swa=None,
    bf16_rounding=False,
    kv_quant_mode: Literal["fp8", "nvfp4"] = "fp8",
):
    """Normalize BF16 KV, apply RoPE, and write packed SWA pages.

    Each page stores data and scales separately. A slot uses 576 + 8 bytes for FP8
    or 352 + 32 bytes for NVFP4, including BF16 RoPE.
    Optional runtime slots retain the prefill tail in req_to_swa. A slot of -1 skips the write.
    """
    if kv.shape[0]:
        if bf16_rounding:
            from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_num_warps

            num_warps = rmsnorm_num_warps
        else:
            num_warps = 1 if kv.shape[0] >= 512 else 8
        flat = swa_kv_buffer.view(-1)
        if kv_quant_mode == "nvfp4":
            _kv_norm_rope_to_swa_nvfp4_kernel[(kv.shape[0],)](
                kv=kv,
                kv_stride_t=kv.stride(0),
                kv_norm_weight=kv_norm_weight,
                cos_table=cos_table,
                sin_table=sin_table,
                position_ids=position_ids,
                swa_write_slots=swa_write_slots,
                swa_runtime_write_slots=swa_runtime_write_slots,
                swa_kv_buffer=flat,
                req_to_swa=req_to_swa,
                swa_page_bytes=swa_kv_buffer.shape[-1],
                EPS=float(eps),
                SWA_PAGE_TOKEN_NUM=swa_page_token_num,
                WRITE_SWA_RUNTIME=swa_runtime_write_slots is not None,
                BF16_ROUNDING=bf16_rounding,
                num_warps=num_warps,
                num_stages=1,
                **get_pdl_launch_kwargs(kv.device),
            )
            return
        if kv_quant_mode != "fp8":
            raise ValueError(f"unsupported SWA KV quant mode: {kv_quant_mode}")
        _kv_norm_rope_to_swa_kernel[(kv.shape[0],)](
            kv=kv,
            kv_norm_weight=kv_norm_weight,
            cos_table=cos_table,
            sin_table=sin_table,
            position_ids=position_ids,
            swa_write_slots=swa_write_slots,
            swa_runtime_write_slots=swa_runtime_write_slots,
            swa_kv_buffer=flat,
            req_to_swa=req_to_swa,
            kv_stride=kv.stride(0),
            EPS=float(eps),
            SWA_PAGE_TOKEN_NUM=swa_page_token_num,
            PAGE_BYTES=swa_kv_buffer.shape[-1],
            WRITE_SWA_RUNTIME=swa_runtime_write_slots is not None,
            BF16_ROUNDING=bf16_rounding,
            num_warps=num_warps,
            num_stages=1,
            **get_pdl_launch_kwargs(kv.device),
        )


@torch.no_grad()
def fused_q_indexer_rope_hadamard_quant(
    q_input,
    weight,
    weight_scale,
    cos_table,
    sin_table,
    position_ids,
    q_fp8=None,
    weights_out=None,
):
    """RoPE/Hadamard-128 and FP8 quantization for contiguous BF16 indexer Q.

    q_input: [T, heads, 128], weight: [T, heads]. Return FP8 Q and FP32
    weights [T, heads, 1] folded with weight_scale and the quantization scale.
    """
    if q_fp8 is None:
        q_fp8 = torch.empty_like(q_input, dtype=torch.float8_e4m3fn)
    if weights_out is None:
        weights_out = torch.empty((*q_input.shape[:-1], 1), dtype=torch.float32, device=q_input.device)
    rows = q_input.shape[0] * q_input.shape[1]
    if rows:
        max_block_r = 8 if rows <= 32768 else 16
        block_r = min(max_block_r, triton.next_power_of_2(max(1, rows // 1024)))
        # Keep all heads in a block on the same token.
        if q_input.shape[1] % block_r:
            block_r = 1
        _indexer_rope_hadamard_quant_kernel[(rows // block_r,)](
            q_input,
            weight,
            cos_table,
            sin_table,
            position_ids,
            q_fp8,
            weights_out,
            NUM_HEADS=q_input.shape[1],
            WEIGHT_SCALE=float(weight_scale),
            BLOCK_R=block_r,
            num_warps=1,
            num_stages=1,
            **get_pdl_launch_kwargs(q_input.device),
        )
    return q_fp8, weights_out


@triton.jit(do_not_specialize=["kv_stride_t"])
def _kv_norm_rope_to_swa_nvfp4_kernel(
    kv: tl.tensor,
    kv_stride_t: int,
    kv_norm_weight: tl.tensor,
    cos_table: tl.tensor,
    sin_table: tl.tensor,
    position_ids: tl.tensor,
    swa_write_slots: tl.tensor,
    swa_runtime_write_slots: tl.tensor,
    swa_kv_buffer: tl.tensor,
    req_to_swa: tl.tensor,
    swa_page_bytes: tl.constexpr,
    EPS: tl.constexpr,
    SWA_PAGE_TOKEN_NUM: tl.constexpr,
    WRITE_SWA_RUNTIME: tl.constexpr,
    BF16_ROUNDING: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    dim = tl.arange(0, 512)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(kv + row.to(tl.int64) * kv_stride_t + dim).to(tl.float32)
    w = tl.load(kv_norm_weight + dim).to(tl.float32)
    norm = (
        1 / tl.sqrt(tl.sum(x * x, axis=0) / 512 + EPS) if BF16_ROUNDING else tl.rsqrt(tl.sum(x * x, axis=0) / 512 + EPS)
    )
    x = x * norm * w
    if BF16_ROUNDING:
        x = x.to(tl.bfloat16).to(tl.float32)
    packed, scale_u8 = quantize_packed_nvfp4(value=x, BLOCK=512)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    real, imag = tl.split(tl.reshape(x, (8, 32, 2)))
    pair = tl.arange(0, 32)
    pos = tl.load(position_ids + row)
    offsets = pos * 32 + pair
    cos = tl.load(cos_table + offsets)
    sin = tl.load(sin_table + offsets)
    rope = tl.reshape(
        tl.join(real * cos[None, :] - imag * sin[None, :], real * sin[None, :] + imag * cos[None, :]), (512,)
    )
    if BF16_ROUNDING:
        rope = rope.to(tl.bfloat16).to(tl.float32)
    for destination in tl.static_range(2 if WRITE_SWA_RUNTIME else 1):
        slot = tl.load(swa_write_slots + row) if destination == 0 else tl.load(swa_runtime_write_slots + row)
        valid_slot = True if destination == 0 else slot >= 0
        write_packed_nvfp4(
            packed=packed,
            scale_u8=scale_u8,
            rotated=rope,
            out=swa_kv_buffer if destination == 0 else req_to_swa,
            page_bytes=swa_page_bytes,
            slot=slot,
            valid=valid_slot,
            DIM=512,
            ROPE=64,
            PAGE_TOKENS=SWA_PAGE_TOKEN_NUM,
            BLOCK=512,
        )
