# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the LightLLM project
# SPDX-FileCopyrightText: Copyright (c) 2024, The vLLM team.
# SPDX-FileCopyrightText: Copyright (c) 1993-2023 NVIDIA CORPORATION & AFFILIATES.
# Triton implementation matching the router semantics adapted from vLLM commit
# 36d2a5086bae12d0c0b311607373e4fc2d1036aa.

import torch
import triton
import triton.language as tl

from lightllm.utils.custom_kernel_utis import get_pdl_launch_kwargs


@triton.jit
def _sqrt_softplus(x):
    score = tl.sqrt(tl.maximum(x, 0) + tl.log(1 + tl.exp(-tl.abs(x))))
    return tl.where(score == score, score, 0)


@triton.jit
def _hash_route(logits, input_ids, tid2eid, rows, valid, slots, NUM_EXPERTS: tl.constexpr, K: tl.constexpr):
    tokens = tl.load(input_ids + rows, mask=valid, other=0)
    mask = valid[:, None] & (slots[None, :] < K)
    ids = tl.load(tid2eid + tokens[:, None] * K + slots[None, :], mask=mask, other=0)
    logit_values = tl.load(logits + rows[:, None] * NUM_EXPERTS + ids, mask=mask, other=0)
    return ids, tl.where(slots[None, :] < K, _sqrt_softplus(logit_values), 0)


@triton.jit
def _topk_softplus_sqrt_kernel(
    logits,
    topk_weights,
    topk_indices,
    correction_bias,
    input_ids,
    tid2eid,
    bias_vl,
    num_tokens,
    NUM_EXPERTS: tl.constexpr,
    K: tl.constexpr,
    ROUTED_SCALING_FACTOR: tl.constexpr,
    IMAGE_TOKEN_START: tl.constexpr,
    HAS_HASH_ROUTING: tl.constexpr,
    HAS_VISION_BIAS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    valid = rows < num_tokens
    slots = tl.arange(0, 8)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if HAS_HASH_ROUTING and not HAS_VISION_BIAS:
        ids, selected = _hash_route(logits, input_ids, tid2eid, rows, valid, slots, NUM_EXPERTS, K)
    else:
        image = tl.full((BLOCK_R,), False, tl.int1)
        if HAS_VISION_BIAS:
            tokens = tl.load(input_ids + rows, mask=valid, other=0)
            image = tokens >= IMAGE_TOKEN_START
        dense = valid
        if HAS_HASH_ROUTING:
            dense = valid & image
        experts = tl.arange(0, BLOCK_E)
        logit_values = tl.load(
            logits + rows[:, None] * NUM_EXPERTS + experts[None, :],
            mask=dense[:, None] & (experts[None, :] < NUM_EXPERTS),
            other=0,
        )
        scores = _sqrt_softplus(logit_values)
        bias = tl.load(correction_bias + experts, mask=experts < NUM_EXPERTS, other=0)
        selection = scores + bias[None, :]
        if HAS_VISION_BIAS:
            image_bias = tl.load(bias_vl + experts, mask=experts < NUM_EXPERTS, other=0)
            selection = tl.where(image[:, None], scores + image_bias[None, :], selection)
        remaining = tl.where(dense[:, None] & (experts[None, :] < NUM_EXPERTS), selection, -float("inf"))
        selected = tl.full((BLOCK_R, 8), 0, tl.float32)
        ids = tl.full((BLOCK_R, 8), 0, tl.int64)
        for slot in tl.static_range(K):
            _, expert = tl.max(remaining, axis=1, return_indices=True)
            value = tl.sum(tl.where(experts[None, :] == expert[:, None], scores, 0), axis=1)
            selected = tl.where(slots[None, :] == slot, value[:, None], selected)
            ids = tl.where(slots[None, :] == slot, expert[:, None].to(tl.int64), ids)
            remaining = tl.where(experts[None, :] == expert[:, None], -float("inf"), remaining)
        if HAS_HASH_ROUTING:
            hash_ids, hash_weights = _hash_route(
                logits, input_ids, tid2eid, rows, valid & ~image, slots, NUM_EXPERTS, K
            )
            ids = tl.where(image[:, None], ids, hash_ids)
            selected = tl.where(image[:, None], selected, hash_weights)
    total = tl.sum(selected, axis=1)
    selected = selected * ROUTED_SCALING_FACTOR / tl.where(total[:, None] > 0, total[:, None], 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    mask = valid[:, None] & (slots[None, :] < K)
    tl.store(topk_weights + rows[:, None] * K + slots[None, :], selected, mask=mask)
    tl.store(topk_indices + rows[:, None] * K + slots[None, :], ids, mask=mask)


@torch.no_grad()
def topk_softplus_sqrt(
    topk_weights,
    topk_indices,
    logits,
    routed_scaling_factor,
    correction_bias=None,
    input_ids=None,
    tid2eid=None,
    bias_vl=None,
    image_token_start=0,
):
    """Route FP32 logits [T, experts] to K experts, writing weights and int64 IDs.

    Hash layers use tid2eid [vocab, K]. Vision tokens select by bias_vl; other
    dense rows use correction_bias. Selected scores normalize to routed_scaling_factor.
    """
    # The V4.1 draft routes to three experts, while the main model routes to six.
    rows, experts = logits.shape
    output_rows, k = topk_weights.shape
    if output_rows != rows or topk_indices.shape != (rows, k) or not 0 < k <= min(8, experts):
        raise ValueError("Expected matching [tokens, K] router outputs with 1 <= K <= min(8, experts)")
    if not topk_weights.is_contiguous() or not topk_indices.is_contiguous():
        raise ValueError("Router outputs must be contiguous")
    if tid2eid is not None and (tid2eid.ndim != 2 or tid2eid.shape[1] != k or not tid2eid.is_contiguous()):
        raise ValueError(f"Expected a contiguous hash routing table with {k} columns")
    if rows == 0:
        return
    hash_only = tid2eid is not None and bias_vl is None
    block_r, warps = (16, 8) if hash_only and rows >= 256 else (1, 1)
    _topk_softplus_sqrt_kernel[(triton.cdiv(rows, block_r),)](
        logits,
        topk_weights,
        topk_indices,
        correction_bias if correction_bias is not None else logits,
        input_ids,
        tid2eid,
        bias_vl,
        rows,
        NUM_EXPERTS=experts,
        K=k,
        ROUTED_SCALING_FACTOR=float(routed_scaling_factor),
        IMAGE_TOKEN_START=image_token_start,
        HAS_HASH_ROUTING=tid2eid is not None,
        HAS_VISION_BIAS=bias_vl is not None,
        BLOCK_E=triton.next_power_of_2(experts),
        BLOCK_R=block_r,
        num_warps=warps,
        num_stages=1,
        **get_pdl_launch_kwargs(logits.device),
    )
