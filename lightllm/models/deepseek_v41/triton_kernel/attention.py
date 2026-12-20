"""V4.1 KV pair compression, packed KV cache writes, and sparse indexer selection."""

import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_num_warps
from lightllm.utils.envs_utils import get_env_start_args


@triton.jit
def _compress_and_normalize_kv_pairs_kernel(
    kv,
    pooling_logits,
    request_ids,
    position_ids,
    pending_pair_state,
    compressed_kv,
    norm_weight,
    eps,
    KV_DIM: tl.constexpr,
    PENDING_STATE_ROW_STRIDE: tl.constexpr,
    KV_ROW_STRIDE: tl.constexpr,
    POOLING_LOGITS_ROW_STRIDE: tl.constexpr,
    SKIP_OPEN_PAIRS: tl.constexpr,
):
    token_row = tl.program_id(0)
    feature_indices = tl.arange(0, KV_DIM)
    position_id = tl.load(position_ids + token_row)
    completes_pair = position_id % 2 == 1
    if SKIP_OPEN_PAIRS:
        if not completes_pair:
            # The dense latent still feeds the indexer projection. Match the
            # signed zero produced by the normal RMSNorm weight multiply.
            rms_weight = tl.load(norm_weight + feature_indices).to(tl.float32)
            tl.store(compressed_kv + token_row * KV_DIM + feature_indices, 0.0 * rms_weight)
            return
    request_id = tl.load(request_ids + token_row)
    previous_request_id = tl.load(request_ids + token_row - 1, completes_pair & (token_row > 0), -1)
    previous_in_batch = completes_pair & (token_row > 0) & (previous_request_id == request_id)
    previous_kv = tl.load(kv + (token_row - 1) * KV_ROW_STRIDE + feature_indices, previous_in_batch, 0.0)
    previous_pooling_logit = tl.load(
        pooling_logits + (token_row - 1) * POOLING_LOGITS_ROW_STRIDE + feature_indices, previous_in_batch, 0.0
    )
    request_pending_state = pending_pair_state + request_id * PENDING_STATE_ROW_STRIDE
    previous_in_state = completes_pair & ~previous_in_batch
    previous_kv += tl.load(request_pending_state + feature_indices, previous_in_state, 0.0)
    previous_pooling_logit += tl.load(request_pending_state + KV_DIM + feature_indices, previous_in_state, 0.0)
    current_kv = tl.load(kv + token_row * KV_ROW_STRIDE + feature_indices, completes_pair, 0.0)
    current_pooling_logit = tl.load(
        pooling_logits + token_row * POOLING_LOGITS_ROW_STRIDE + feature_indices, completes_pair, 0.0
    )
    current_weight = tl.sigmoid(current_pooling_logit - previous_pooling_logit)
    pooled_kv = previous_kv + (current_kv - previous_kv) * current_weight
    # Match the BF16 intermediate and separately rounded FP32 squares of RMSNorm.
    pooled_kv = pooled_kv.to(tl.bfloat16).to(tl.float32)
    mean_square = tl.sum(libdevice.mul_rn(pooled_kv, pooled_kv), axis=0) / KV_DIM
    inverse_rms = 1 / tl.sqrt(mean_square + eps)
    rms_weight = tl.load(norm_weight + feature_indices).to(tl.float32)
    tl.store(compressed_kv + token_row * KV_DIM + feature_indices, (pooled_kv * inverse_rms) * rms_weight)


@triton.jit
def _save_pending_kv_pair_kernel(
    kv,
    pooling_logits,
    request_ids,
    position_ids,
    pending_pair_state,
    num_tokens,
    KV_DIM: tl.constexpr,
    HOLD_REQUEST_ID: tl.constexpr,
    PENDING_STATE_ROW_STRIDE: tl.constexpr,
    KV_ROW_STRIDE: tl.constexpr,
    POOLING_LOGITS_ROW_STRIDE: tl.constexpr,
):
    token_row = tl.program_id(0)
    request_id = tl.load(request_ids + token_row)
    position_id = tl.load(position_ids + token_row)
    # Only a request ending mid-pair needs to retain its final token for the next forward.
    next_request_id = tl.load(request_ids + token_row + 1, token_row + 1 < num_tokens, -1)
    save_pending_token = (request_id != HOLD_REQUEST_ID) & (next_request_id != request_id) & (position_id % 2 == 0)
    if not save_pending_token:
        return
    feature_indices = tl.arange(0, KV_DIM)
    request_pending_state = pending_pair_state + request_id * PENDING_STATE_ROW_STRIDE
    tl.store(
        request_pending_state + feature_indices,
        tl.load(kv + token_row * KV_ROW_STRIDE + feature_indices),
    )
    tl.store(
        request_pending_state + KV_DIM + feature_indices,
        tl.load(pooling_logits + token_row * POOLING_LOGITS_ROW_STRIDE + feature_indices),
    )


def compress_and_normalize_kv_pairs(
    kv, pooling_logits, request_ids, position_ids, pending_pair_state, hold_request_id, norm_weight, eps
):
    """Pool completed KV pairs, apply RMSNorm, and save the pending token for each unfinished pair."""
    compressed_kv = torch.empty_like(kv, dtype=torch.bfloat16)
    _compress_and_normalize_kv_pairs_kernel[(kv.shape[0],)](
        kv,
        pooling_logits,
        request_ids,
        position_ids,
        pending_pair_state,
        compressed_kv,
        norm_weight,
        eps,
        kv.shape[1],
        pending_pair_state.stride(0),
        kv.stride(0),
        pooling_logits.stride(0),
        SKIP_OPEN_PAIRS=kv.shape[0] >= 1024,
        num_warps=rmsnorm_num_warps,
    )
    # Save pending tokens after pooling, which can still read the preceding forward's state.
    _save_pending_kv_pair_kernel[(kv.shape[0],)](
        kv,
        pooling_logits,
        request_ids,
        position_ids,
        pending_pair_state,
        kv.shape[0],
        kv.shape[1],
        hold_request_id,
        pending_pair_state.stride(0),
        kv.stride(0),
        pooling_logits.stride(0),
    )
    return compressed_kv


@triton.jit
def _rotate_and_cache_compressed_kv_kernel(
    kv,
    rope_cos_sin,
    full_kv_slots,
    position_ids,
    compressed_kv_cache,
    COMPRESSION_RATIO: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    CACHE_PAGE_STRIDE_BYTES: tl.constexpr,
):
    KV_DIM: tl.constexpr = 512
    NOPE_DIM: tl.constexpr = 448
    ROPE_DIM: tl.constexpr = 64
    FP8_GROUP_SIZE: tl.constexpr = 64
    FP8_MAX: tl.constexpr = 448
    KV_SLOT_BYTES: tl.constexpr = 576
    SCALE_SLOT_BYTES: tl.constexpr = 8

    token_row = tl.program_id(0)
    position_id = tl.load(position_ids + token_row)
    if (position_id + 1) % COMPRESSION_RATIO != 0:
        return
    compressed_slot = tl.load(full_kv_slots + token_row).to(tl.int64) // COMPRESSION_RATIO
    page_id, page_slot = compressed_slot // COMPRESSED_PAGE_SIZE, compressed_slot % COMPRESSED_PAGE_SIZE
    feature_indices = tl.arange(0, KV_DIM)
    complex_pair_indices = tl.arange(0, KV_DIM // 2)
    kv_real = tl.load(kv + token_row * KV_DIM + complex_pair_indices * 2).to(tl.float32)
    kv_imag = tl.load(kv + token_row * KV_DIM + complex_pair_indices * 2 + 1).to(tl.float32)
    rope_frequency = (
        rope_cos_sin + (position_id - COMPRESSION_RATIO + 1) * ROPE_DIM + (complex_pair_indices - NOPE_DIM // 2) * 2
    )
    cos = tl.load(rope_frequency, complex_pair_indices >= NOPE_DIM // 2, 1.0)
    sin = tl.load(rope_frequency + 1, complex_pair_indices >= NOPE_DIM // 2, 0.0)
    rotated_kv = tl.reshape(tl.join(kv_real * cos - kv_imag * sin, kv_real * sin + kv_imag * cos), (KV_DIM,))
    rotated_kv = rotated_kv.to(tl.bfloat16).to(tl.float32)
    grouped_kv = tl.reshape(rotated_kv, (KV_DIM // FP8_GROUP_SIZE, FP8_GROUP_SIZE))
    fp8_scales = tl.maximum(tl.max(tl.abs(grouped_kv), 1), 1e-4) / FP8_MAX
    scale_bits = fp8_scales.to(tl.uint32, bitcast=True)
    scale_exponents = ((scale_bits >> 23) & 255) + ((scale_bits & 0x7FFFFF) != 0).to(tl.uint32)
    inverse_scales = ((254 - scale_exponents) << 23).to(tl.float32, bitcast=True)
    quantized_kv = tl.reshape(grouped_kv * inverse_scales[:, None], (KV_DIM,))
    rope_feature_indices = tl.arange(0, ROPE_DIM)
    rope_tail = tl.gather(rotated_kv, NOPE_DIM + rope_feature_indices, axis=0)
    scale_group_indices = tl.arange(0, KV_DIM // FP8_GROUP_SIZE)
    cache_page = compressed_kv_cache + page_id * CACHE_PAGE_STRIDE_BYTES
    # Within each page, packed KV rows come first and the per-slot scale exponents follow.
    tl.store(
        (cache_page + page_slot * KV_SLOT_BYTES).to(tl.pointer_type(tl.float8e4nv)) + feature_indices,
        quantized_kv,
        feature_indices < NOPE_DIM,
    )
    tl.store(
        (cache_page + page_slot * KV_SLOT_BYTES + NOPE_DIM).to(tl.pointer_type(tl.bfloat16)) + rope_feature_indices,
        rope_tail,
    )
    tl.store(
        cache_page + COMPRESSED_PAGE_SIZE * KV_SLOT_BYTES + page_slot * SCALE_SLOT_BYTES + scale_group_indices,
        scale_exponents,
        scale_group_indices < NOPE_DIM // FP8_GROUP_SIZE,
    )




@triton.jit
def _f32_to_e2m1_code(x):
    """Exact bit-for-bit match to PTX `cvt.rn.satfinite.e2m1x2.f32` (ties-to-even, +-6 sat, keeps sign bit)."""
    sign = ((x.to(tl.uint32, bitcast=True) >> 31) << 3).to(tl.uint8)
    a = tl.abs(x)
    code = (
        (a > 0.25).to(tl.uint8)
        + (a >= 0.75).to(tl.uint8)
        + (a > 1.25).to(tl.uint8)
        + (a >= 1.75).to(tl.uint8)
        + (a > 2.5).to(tl.uint8)
        + (a >= 3.5).to(tl.uint8)
        + (a > 5.0).to(tl.uint8)
    )
    return sign | code


@triton.jit
def _rotate_and_cache_compressed_kv_v41_fp4_kernel(
    kv,
    rope_cos_sin,
    full_kv_slots,
    position_ids,
    compressed_kv_cache,
    COMPRESSION_RATIO: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    CACHE_PAGE_STRIDE_BYTES: tl.constexpr,
    IS_INTERLEAVED: tl.constexpr,
):
    """V4.1 SM100/SM103 288B FP4 compressed KV store: 256B packed E2M1 + 32B E4M3 group16 scales."""
    KV_DIM: tl.constexpr = 512
    NOPE_DIM: tl.constexpr = 448
    ROPE_DIM: tl.constexpr = 64

    token_row = tl.program_id(0)
    position_id = tl.load(position_ids + token_row)
    if (position_id + 1) % COMPRESSION_RATIO != 0:
        return
    compressed_slot = tl.load(full_kv_slots + token_row).to(tl.int64) // COMPRESSION_RATIO
    page_id, page_slot = compressed_slot // COMPRESSED_PAGE_SIZE, compressed_slot % COMPRESSED_PAGE_SIZE
    complex_pair_indices = tl.arange(0, KV_DIM // 2)
    kv_real = tl.load(kv + token_row * KV_DIM + complex_pair_indices * 2).to(tl.float32)
    kv_imag = tl.load(kv + token_row * KV_DIM + complex_pair_indices * 2 + 1).to(tl.float32)
    rope_frequency = (
        rope_cos_sin + (position_id - COMPRESSION_RATIO + 1) * ROPE_DIM + (complex_pair_indices - NOPE_DIM // 2) * 2
    )
    cos = tl.load(rope_frequency, complex_pair_indices >= NOPE_DIM // 2, 1.0)
    sin = tl.load(rope_frequency + 1, complex_pair_indices >= NOPE_DIM // 2, 0.0)
    rotated_kv = tl.reshape(tl.join(kv_real * cos - kv_imag * sin, kv_real * sin + kv_imag * cos), (KV_DIM,))
    rotated_kv = rotated_kv.to(tl.bfloat16).to(tl.float32)

    grouped = tl.reshape(rotated_kv, (32, 16))
    amax = tl.max(tl.abs(grouped), axis=1)
    scale_f8 = tl.minimum(tl.maximum(tl.div_rn(amax, 6.0), 2.0**-9), 448.0).to(tl.float8e4nv)
    scale_f32 = scale_f8.to(tl.float32)
    norm = tl.div_rn(grouped, scale_f32[:, None])
    even, odd = tl.split(tl.reshape(norm, (32, 8, 2)))
    packed = _f32_to_e2m1_code(even) | (_f32_to_e2m1_code(odd) << 4)

    g_idx = tl.arange(0, 32)
    b_idx = tl.arange(0, 8)
    cache_page = compressed_kv_cache + page_id * CACHE_PAGE_STRIDE_BYTES
    if IS_INTERLEAVED:
        base = cache_page + page_slot * 288
        tl.store(base + g_idx[:, None] * 8 + b_idx[None, :], packed)
        tl.store((base + 256).to(tl.pointer_type(tl.float8e4nv)) + g_idx, scale_f8)
    else:
        tl.store(cache_page + page_slot * 256 + g_idx[:, None] * 8 + b_idx[None, :], packed)
        tl.store(
            (cache_page + COMPRESSED_PAGE_SIZE * 256 + page_slot * 32).to(tl.pointer_type(tl.float8e4nv)) + g_idx,
            scale_f8,
        )


@triton.jit
def _rotate_and_cache_compressed_kv_v41_fp8_kernel(
    kv,
    rope_cos_sin,
    full_kv_slots,
    position_ids,
    compressed_kv_cache,
    COMPRESSION_RATIO: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    CACHE_PAGE_STRIDE_BYTES: tl.constexpr,
    IS_INTERLEAVED: tl.constexpr,
):
    """V4.1 SM100/SM103 528B FP8 compressed KV store: 512B E4M3 + 16B UE8M0 group32 scales."""
    KV_DIM: tl.constexpr = 512
    NOPE_DIM: tl.constexpr = 448
    ROPE_DIM: tl.constexpr = 64

    token_row = tl.program_id(0)
    position_id = tl.load(position_ids + token_row)
    if (position_id + 1) % COMPRESSION_RATIO != 0:
        return
    compressed_slot = tl.load(full_kv_slots + token_row).to(tl.int64) // COMPRESSION_RATIO
    page_id, page_slot = compressed_slot // COMPRESSED_PAGE_SIZE, compressed_slot % COMPRESSED_PAGE_SIZE
    complex_pair_indices = tl.arange(0, KV_DIM // 2)
    kv_real = tl.load(kv + token_row * KV_DIM + complex_pair_indices * 2).to(tl.float32)
    kv_imag = tl.load(kv + token_row * KV_DIM + complex_pair_indices * 2 + 1).to(tl.float32)
    rope_frequency = (
        rope_cos_sin + (position_id - COMPRESSION_RATIO + 1) * ROPE_DIM + (complex_pair_indices - NOPE_DIM // 2) * 2
    )
    cos = tl.load(rope_frequency, complex_pair_indices >= NOPE_DIM // 2, 1.0)
    sin = tl.load(rope_frequency + 1, complex_pair_indices >= NOPE_DIM // 2, 0.0)
    rotated_kv = tl.reshape(tl.join(kv_real * cos - kv_imag * sin, kv_real * sin + kv_imag * cos), (KV_DIM,))
    rotated_kv = rotated_kv.to(tl.bfloat16).to(tl.float32)

    groups = tl.arange(0, 16)
    cols = tl.arange(0, 32)
    grouped = tl.reshape(rotated_kv, (16, 32))
    scale = tl.maximum(tl.max(tl.abs(grouped), axis=1) / 448.0, 1e-4)
    bits = scale.to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    inv_scale = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    quantized = tl.clamp(grouped * inv_scale[:, None], -448.0, 448.0)

    cache_page = compressed_kv_cache + page_id * CACHE_PAGE_STRIDE_BYTES
    if IS_INTERLEAVED:
        base = cache_page + page_slot * 528
        tl.store(base.to(tl.pointer_type(tl.float8e4nv)) + groups[:, None] * 32 + cols[None, :], quantized)
        tl.store(base + 512 + groups, exponent.to(tl.uint8))
    else:
        tl.store(
            (cache_page + page_slot * 512).to(tl.pointer_type(tl.float8e4nv)) + groups[:, None] * 32 + cols[None, :],
            quantized,
        )
        tl.store(cache_page + COMPRESSED_PAGE_SIZE * 512 + page_slot * 16 + groups, exponent.to(tl.uint8))


def rotate_and_cache_compressed_kv(
    kv,
    freqs_cis,
    full_kv_slots,
    position_ids,
    compressed_kv_cache,
    compression_ratio,
    compressed_page_size,
    kv_layout="v4",
):
    """Apply RoPE and write packed KV to FlashMLA cache (V4 584B FP8, V4.1 528B FP8, or V4.1 288B FP4)."""
    if kv.shape[0] == 0:
        return
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    if kv_layout in ("v41_fp4", "v41_fp4_new"):
        _rotate_and_cache_compressed_kv_v41_fp4_kernel[(kv.shape[0],)](
            kv,
            freqs_real,
            full_kv_slots,
            position_ids,
            compressed_kv_cache,
            compression_ratio,
            compressed_page_size,
            compressed_kv_cache.stride(0),
            IS_INTERLEAVED=(kv_layout == "v41_fp4_new"),
            enable_fp_fusion=False,
        )
    elif kv_layout in ("v41", "v41_new"):
        _rotate_and_cache_compressed_kv_v41_fp8_kernel[(kv.shape[0],)](
            kv,
            freqs_real,
            full_kv_slots,
            position_ids,
            compressed_kv_cache,
            compression_ratio,
            compressed_page_size,
            compressed_kv_cache.stride(0),
            IS_INTERLEAVED=(kv_layout == "v41_new"),
            enable_fp_fusion=False,
        )
    else:
        _rotate_and_cache_compressed_kv_kernel[(kv.shape[0],)](
            kv,
            freqs_real,
            full_kv_slots,
            position_ids,
            compressed_kv_cache,
            compression_ratio,
            compressed_page_size,
            compressed_kv_cache.stride(0),
            enable_fp_fusion=False,
        )


@triton.jit
def _prepare_indexer_logits_kernel(
    logits,
    valid_lengths,
    candidate_block_mask,
    candidate_block_scores,
    logits_row_stride,
    logits_width,
    BLOCKS_PER_PROGRAM: tl.constexpr,
):
    query_row = tl.program_id(0)
    block_ids = tl.program_id(1) * BLOCKS_PER_PROGRAM + tl.arange(0, BLOCKS_PER_PROGRAM)
    key_indices = block_ids[:, None] * 8 + tl.arange(0, 8)[None, :]
    valid_length = tl.load(valid_lengths + query_row)
    valid_keys = key_indices < valid_length
    if candidate_block_mask is not None:
        keep_blocks = tl.load(
            candidate_block_mask + query_row * (logits_width // 8) + block_ids, block_ids < logits_width // 8, False
        )
        valid_keys &= keep_blocks[:, None]
    masked_logits = tl.load(logits + query_row * logits_row_stride + key_indices, valid_keys, -float("inf"))
    tl.store(logits + query_row * logits_row_stride + key_indices, masked_logits, key_indices < logits_width)
    if candidate_block_scores is not None:
        latest_block_id = tl.maximum(valid_length - 1, 0) // 8
        block_scores = tl.max(masked_logits, 1)
        block_scores = tl.where(tl.max(libdevice.isnan(masked_logits).to(tl.int32), 1) != 0, float("nan"), block_scores)
        # Keep the latest block among the candidates offered to later layers.
        block_scores = tl.where(block_ids == latest_block_id, float("inf"), block_scores)
        tl.store(
            candidate_block_scores + query_row * (logits_width // 8) + block_ids,
            block_scores,
            block_ids < logits_width // 8,
        )


@triton.jit
def _map_indexer_topk_to_slots_kernel(
    logits,
    topk_key_indices,
    page_table,
    selected_slots,
    valid_lengths,
    selected_lengths,
    logits_row_stride,
    page_table_row_stride,
    PAGE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
):
    query_row = tl.program_id(0)
    topk_column = tl.arange(0, TOPK_BLOCK_SIZE)
    valid_length = tl.load(valid_lengths + query_row)
    key_index = topk_column
    if topk_key_indices is not None:
        if valid_length > TOPK:
            key_index = tl.load(topk_key_indices + query_row * TOPK + topk_column, topk_column < TOPK, 0).to(tl.int32)
    valid_key = (topk_column < TOPK) & (key_index < valid_length)
    key_score = tl.load(logits + query_row * logits_row_stride + key_index, valid_key, -float("inf"))
    valid_key &= tl.abs(key_score) < float("inf")
    if topk_key_indices is not None:
        if valid_length > TOPK:
            invalid_key_index = 2147483647
            key_index = tl.sort(tl.where(valid_key, key_index, invalid_key_index))
            valid_key = key_index != invalid_key_index
    packed_column = tl.cumsum(valid_key.to(tl.int32)) - 1
    selected_count = tl.sum(valid_key.to(tl.int32))
    physical_page_id = tl.load(page_table + query_row * page_table_row_stride + key_index // PAGE_SIZE, valid_key, 0)
    tl.store(
        selected_slots + query_row * TOPK + topk_column,
        -1,
        (topk_column < TOPK) & (topk_column >= selected_count),
    )
    tl.store(
        selected_slots + query_row * TOPK + packed_column,
        physical_page_id * PAGE_SIZE + key_index % PAGE_SIZE,
        valid_key,
    )
    tl.store(selected_lengths + query_row, selected_count)


def select_indexer_topk_slots(
    logits,
    valid_lengths,
    page_table,
    selected_slots,
    selected_lengths,
    page_size,
    candidate_block_mask,
    candidate_block_topk,
):
    """Keep the latest candidate block and pack finite top-k keys into cache slots in logical order."""
    num_queries, num_keys = logits.shape
    topk = selected_slots.shape[1]
    # A candidate budget covering the entire row offers every block to subsequent layers.
    if candidate_block_topk is not None and candidate_block_topk >= num_keys // 8:
        candidate_block_mask.fill_(True)
        candidate_block_mask = None
        candidate_block_topk = None
    if candidate_block_mask is not None or num_keys > topk:
        block_scores = logits.new_empty((num_queries, num_keys // 8)) if candidate_block_topk is not None else None
        _prepare_indexer_logits_kernel[(num_queries, triton.cdiv(num_keys, 1024))](
            logits,
            valid_lengths,
            candidate_block_mask if block_scores is None else None,
            block_scores,
            logits.stride(0),
            num_keys,
            128,
        )
        if block_scores is not None:
            selected_block_ids = block_scores.topk(candidate_block_topk, sorted=False).indices
            candidate_block_mask.zero_().scatter_(1, selected_block_ids, True)
    topk_key_indices = logits.topk(topk, sorted=False).indices if num_keys > topk else None
    _map_indexer_topk_to_slots_kernel[(num_queries,)](
        logits,
        topk_key_indices,
        page_table,
        selected_slots,
        valid_lengths,
        selected_lengths,
        logits.stride(0),
        page_table.stride(0),
        page_size,
        topk,
        triton.next_power_of_2(topk),
    )


@triton.jit
def _candidate_scores(
    LOGITS,
    LENGTHS,
    OUT,
    TOPK_LENGTHS,
    STRIDE,
    WIDTH,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES: tl.constexpr,
):
    row = tl.program_id(0)
    tile_grp = tl.program_id(1)
    length = tl.load(LENGTHS + row)
    block_length = tl.cdiv(length, 8)
    needs_topk = block_length > TOPK
    if tile_grp == 0:
        tl.store(TOPK_LENGTHS + row, tl.where(needs_topk, block_length, 0))
    if not needs_topk:
        return
    base_tile = tile_grp * TILES
    if base_tile * BLOCK >= block_length:
        return
    sub = tl.arange(0, 8)[None, :]
    blk_ar = tl.arange(0, BLOCK)
    for t in range(TILES):
        tile = base_tile + t
        if tile * BLOCK < block_length:
            block = tile * BLOCK + blk_ar
            col = block[:, None] * 8 + sub
            value = tl.load(LOGITS + row * STRIDE + col, col < length, -float("inf"))
            score = tl.max(value, 1)
            score = tl.where(block == block_length - 1, float("inf"), score)
            tl.store(OUT + row * WIDTH + block, score, (block < WIDTH) & (block < block_length))


@triton.jit
def _sort_candidates(INDICES, LENGTHS, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    block_length = tl.cdiv(tl.load(LENGTHS + row), 8)
    if block_length <= TOPK:
        tl.store(INDICES + row * TOPK + col, tl.where(col < block_length, col, -1), col < TOPK)
    else:
        index = tl.load(INDICES + row * TOPK + col, col < TOPK, -1)
        valid = (index >= 0) & (index < block_length)
        index = tl.sort(tl.where(valid, index, 2147483647))
        valid = (index != 2147483647) & ((col == 0) | (index != tl.gather(index, tl.maximum(col - 1, 0), axis=0)))
        rank = tl.cumsum(valid.to(tl.int32)) - 1
        count = tl.sum(valid.to(tl.int32))
        tl.store(INDICES + row * TOPK + col, -1, (col < TOPK) & (col >= count))
        tl.store(INDICES + row * TOPK + rank, index, valid)


# Prefill changes the page-table stride as the context grows.
@triton.jit(do_not_specialize=["PAGE_ROW"])
def _candidate_indexer_logits(
    Q,
    CACHE,
    WEIGHTS,
    PAGES,
    PAGE_ROWS,
    CANDIDATES,
    LENGTHS,
    LOGITS,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    CACHE_PAGE: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    PAGE_ROW,
    CANDIDATE_ROW: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
):
    row = tl.program_id(0)
    tile_group = tl.program_id(1)
    length = tl.load(LENGTHS + row)
    page_row = tl.load(PAGE_ROWS + row) if PAGE_ROWS is not None else row
    first_tile = tile_group * TILES_PER_CTA
    cand_base = CANDIDATES + row * CANDIDATE_ROW
    logit_base = LOGITS + row * CANDIDATE_ROW * 8
    # The producer sorts valid blocks and pads their tail with -1. Exit early
    # for fully-invalid tile groups before loading Q or K.
    first0 = tl.load(cand_base + first_tile * (BLOCK_N // 8), first_tile * (BLOCK_N // 8) < CANDIDATE_ROW, -1)
    if (first0 < 0) | (first0 * 8 >= length):
        for step in range(TILES_PER_CTA):
            tile = first_tile + step
            if tile * BLOCK_N < CANDIDATE_ROW * 8:
                col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
                tl.store(logit_base + col, -float("inf"), col < CANDIDATE_ROW * 8)
        return

    d = tl.arange(0, 128)
    h = tl.arange(0, BLOCK_H)
    q = tl.load(Q + row * Q_ROW + h[:, None] * Q_HEAD + d[None, :], h[:, None] < HEADS, 0.0)
    q_t = tl.trans(q)
    weights = tl.load(WEIGHTS + row * WEIGHT_ROW + h, h < HEADS, 0.0)
    page_base = PAGES + page_row * PAGE_ROW

    for step in range(TILES_PER_CTA):
        tile = first_tile + step
        if tile * BLOCK_N < CANDIDATE_ROW * 8:
            col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
            first = tl.load(cand_base + tile * (BLOCK_N // 8), tile * (BLOCK_N // 8) < CANDIDATE_ROW, -1)
            if (first >= 0) & (first * 8 < length):
                # Load 1 block id and 1 page id per 8-key block (8 divides 64,
                # so all 8 keys in a block share the exact same 64-key page).
                blk_offs = tile * (BLOCK_N // 8) + tl.arange(0, BLOCK_N // 8)
                blk_ids = tl.load(cand_base + blk_offs, blk_offs < CANDIDATE_ROW, -1)
                block = tl.reshape(tl.broadcast_to(blk_ids[:, None], (BLOCK_N // 8, 8)), (BLOCK_N,))
                sub = tl.reshape(tl.broadcast_to(tl.arange(0, 8)[None, :], (BLOCK_N // 8, 8)), (BLOCK_N,))
                position = block * 8 + sub
                valid = (block >= 0) & (position < length)
                blk_valid = (blk_ids >= 0) & (blk_ids * 8 < length)
                blk_pages = tl.load(page_base + (blk_ids >> 3), blk_valid, 0).to(tl.int64)
                page = tl.reshape(tl.broadcast_to(blk_pages[:, None], (BLOCK_N // 8, 8)), (BLOCK_N,))
                base = CACHE + page * CACHE_PAGE
                pos_mod = position & 63
                # Coalesced [BLOCK_N, 128] FP8 key load along contiguous d=0..127.
                k = tl.load(
                    (base[:, None] + pos_mod[:, None] * 128 + d[None, :]).to(tl.pointer_type(tl.float8e4nv)),
                    valid[:, None],
                    0.0,
                )
                scale = tl.load(
                    (base + 64 * 128 + pos_mod * 4).to(tl.pointer_type(tl.float32)),
                    valid,
                    0.0,
                )
                scores = tl.sum(tl.maximum(tl.dot(k, q_t), 0.0) * weights[None, :], axis=1) * scale
                tl.store(logit_base + col, tl.where(valid, scores, -float("inf")), col < CANDIDATE_ROW * 8)
            else:
                tl.store(logit_base + col, -float("inf"), col < CANDIDATE_ROW * 8)


def candidate_indexer_logits(query, cache, weights, pages, candidates, lengths, *, page_rows=None):
    """Score the producer's sorted, -1-padded eight-key blocks in FP8 slabs."""
    assert query.shape[-1] == 128
    num_rows = query.shape[0]
    if num_rows > 32:
        block_n, tiles_per_cta = 128, 8
    else:
        block_n, tiles_per_cta = 64, 8
    logits = torch.empty((num_rows, candidates.shape[1] * 8), dtype=torch.float32, device=query.device)
    grid = (num_rows, triton.cdiv(logits.shape[1], block_n * tiles_per_cta))
    _candidate_indexer_logits[grid](
        query,
        cache,
        weights,
        pages,
        page_rows,
        candidates,
        lengths,
        logits,
        query.stride(0),
        query.stride(1),
        cache.stride(0),
        weights.stride(0),
        pages.stride(0),
        candidates.stride(0),
        query.shape[1],
        max(16, triton.next_power_of_2(query.shape[1])),
        block_n,
        tiles_per_cta,
        num_warps=4,
        num_stages=3,
    )
    return logits


@triton.jit
def _paged_topk_transform(
    LOGITS,
    RAW,
    PAGES,
    PAGE_ROWS,
    OUT,
    VALID_LENGTHS,
    LENGTHS,
    LOGIT_STRIDE,
    PAGE_STRIDE,
    PAGE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    CANDIDATES,
    CANDIDATE_STRIDE: tl.constexpr,
    SPARSE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    length = tl.load(VALID_LENGTHS + row)
    width = tl.minimum(length, CANDIDATE_STRIDE * 8) if SPARSE else length
    fits = width <= TOPK
    if fits:
        index = col
    else:
        index = tl.load(RAW + row * TOPK + col, col < TOPK, -1)
    valid = (col < TOPK) & (index >= 0) & (index < width)
    score = tl.load(LOGITS + row * LOGIT_STRIDE + index, valid, -float("inf"))
    valid &= tl.abs(score) < float("inf")
    if SPARSE:
        block = tl.load(CANDIDATES + row * CANDIDATE_STRIDE + index // 8, valid, -1)
        index = block * 8 + index % 8
        valid &= (block >= 0) & (index < length)
    # Dense keys and the sorted, unique candidate blocks are already in logical
    # order when every score fits. The selected top-k can contain dummy repeats.
    if not fits:
        index = tl.sort(tl.where(valid, index, 2147483647))
        previous = tl.gather(index, tl.maximum(col - 1, 0), axis=0)
        valid = (index != 2147483647) & ((col == 0) | (index != previous))
    rank = tl.cumsum(valid.to(tl.int32)) - 1
    count = tl.sum(valid.to(tl.int32))
    page_row = tl.load(PAGE_ROWS + row) if PAGE_ROWS is not None else row
    page = tl.load(PAGES + page_row * PAGE_STRIDE + index // PAGE_SIZE, valid, 0)
    tl.store(OUT + row * TOPK + col, -1, (col < TOPK) & (col >= count))
    tl.store(OUT + row * TOPK + rank, page * PAGE_SIZE + index % PAGE_SIZE, valid)
    tl.store(LENGTHS + row, count)


def _is_prefill_topk_enabled() -> bool:
    raw = os.getenv("LIGHTLLM_INDEXER_USE_PREFILL_TOPK", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _should_use_prefill_topk(vllm_ops, num_rows: int, *, page_rows=None) -> bool:
    if not _is_prefill_topk_enabled() or not hasattr(vllm_ops, "top_k_per_row_prefill"):
        return False
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    try:
        run_mode = getattr(get_env_start_args(), "run_mode", None)
    except Exception:
        run_mode = None
    # Never route eager Decode (including MTP next_n>1 which sets page_rows or >128 rows) to prefill top-k.
    if run_mode == "decode":
        return False
    if run_mode == "prefill":
        return True
    return page_rows is not None or num_rows > 128


_FI_TOPK_ROW_STATES = {}
_FI_TOPK_ZERO_OFFSETS = {}
_FI_TOPK_OV_BUFS = {}
_FI_TOPK_MOD = None


def _run_flashinfer_decode_topk(logits, lengths, out_indices, topk: int) -> bool:
    global _FI_TOPK_MOD
    if (
        logits.dtype != torch.float32
        or logits.shape[1] < 2048
        or logits.stride(1) != 1
        or out_indices.dtype != torch.int32
        or not out_indices.is_contiguous()
    ):
        return False
    if os.getenv("LIGHTLLM_DISABLE_FI_DECODE_TOPK", "0") == "1":
        return False
    if _FI_TOPK_MOD is None:
        from flashinfer.topk import get_topk_module
        _FI_TOPK_MOD = get_topk_module()
    dev = logits.device
    num_rows, cols = logits.shape
    capturing = torch.cuda.is_current_stream_capturing()
    z = _FI_TOPK_ZERO_OFFSETS.get(dev)
    if z is None or z.shape[0] < num_rows:
        z_new = torch.zeros(max(num_rows, 4096), dtype=torch.int32, device=dev)
        if not capturing:
            _FI_TOPK_ZERO_OFFSETS[dev] = z_new
        z = z_new
    lens_i32 = lengths if (lengths.dtype == torch.int32 and lengths.is_contiguous()) else lengths.to(dtype=torch.int32).contiguous()
    # DeepGEMM fp8_paged_mqa_logits pads row stride (e.g. capacity=1048607 -> stride=1048640)
    # and returns a sliced view with is_contiguous()==False. Expose full padded width as a
    # zero-copy contiguous view whenever backing storage covers it; lens_i32 bounds every row
    # to <= logits.shape[1] so padding columns are never read.
    if not logits.is_contiguous() and logits.stride(1) == 1 and logits.stride(0) >= cols:
        needed_elems = logits.storage_offset() + num_rows * logits.stride(0)
        avail_elems = logits.untyped_storage().nbytes() // logits.element_size()
        if needed_elems <= avail_elems:
            logits = torch.as_strided(logits, (num_rows, logits.stride(0)), (logits.stride(0), 1))
    if logits.is_contiguous():
        rs = _FI_TOPK_ROW_STATES.get(dev)
        if rs is None:
            rs_new = torch.zeros(1024 * 1024, dtype=torch.uint8, device=dev)
            if not capturing:
                _FI_TOPK_ROW_STATES[dev] = rs_new
            rs = rs_new
        _FI_TOPK_MOD.radix_topk_ragged_transform(
            logits,
            out_indices,
            z[:num_rows],
            lens_i32,
            rs,
            topk,
            False,
            0,
            False,
        )
        return True
    # Non-contiguous stride (e.g. sliced [:, :capacity]): use SM103 cluster topK when overflow fits <= 256 MB.
    from flashinfer.topk import get_fast_topk_clusters, get_num_cached_for_topk
    nc = get_fast_topk_clusters(num_rows)
    ov_cols = 4 * (cols // nc) * nc
    ov_elems = num_rows * ov_cols
    if ov_cols <= 0 or ov_elems > 134217728:  # > 256 MB int32 -> fallback to vllm
        return False
    ov_flat = _FI_TOPK_OV_BUFS.get(dev)
    if ov_flat is None or ov_flat.numel() < ov_elems:
        if capturing:
            ov = torch.empty((num_rows, ov_cols), dtype=torch.int32, device=dev)
        else:
            ov_flat = torch.empty(max(ov_elems, 134217728), dtype=torch.int32, device=dev)
            _FI_TOPK_OV_BUFS[dev] = ov_flat
            ov = ov_flat[:ov_elems].view(num_rows, ov_cols)
    else:
        ov = ov_flat[:ov_elems].view(num_rows, ov_cols)
    num_cached = get_num_cached_for_topk(dev, topk)
    _FI_TOPK_MOD.fast_topk_clusters_exact_ragged_transform(
        logits,
        out_indices,
        lens_i32,
        z[:num_rows],
        None,
        ov,
        topk,
        num_cached,
        nc,
        True,
    )
    return True


def _run_vllm_top_k_per_row(vllm_ops, logits, lengths, out_indices, topk: int, *, page_rows=None) -> None:
    num_rows = logits.shape[0]
    if num_rows == 0:
        return
    if _should_use_prefill_topk(vllm_ops, num_rows, page_rows=page_rows):
        cu_seqlen_ke = (
            lengths
            if (lengths.dtype == torch.int32 and lengths.is_contiguous())
            else lengths.to(dtype=torch.int32).contiguous()
        )
        cu_seqlen_ks = torch.zeros_like(cu_seqlen_ke)
        vllm_ops.top_k_per_row_prefill(
            logits,
            cu_seqlen_ks,
            cu_seqlen_ke,
            out_indices,
            num_rows,
            logits.stride(0),
            logits.stride(1),
            topk,
        )
    else:
        if _run_flashinfer_decode_topk(logits, lengths, out_indices, topk):
            return
        vllm_ops.top_k_per_row_decode(
            logits,
            1,
            lengths,
            out_indices,
            num_rows,
            logits.stride(0),
            1,
            topk,
        )


def select_indexer_candidates(logits, lengths, indices):
    from lightllm.utils.vllm_utils import vllm_ops

    topk = indices.shape[1]
    scores = torch.empty((logits.shape[0], triton.cdiv(logits.shape[1], 8)), dtype=torch.float32, device=logits.device)
    # Rows that fit are written directly by _sort_candidates. Report zero valid
    # scores to the top-k operator for those rows.
    topk_lengths = torch.empty_like(lengths)
    cs_block = 512
    cs_tiles = 8 if scores.shape[1] >= 4096 else 1
    _candidate_scores[(logits.shape[0], triton.cdiv(scores.shape[1], cs_block * cs_tiles))](
        logits,
        lengths,
        scores,
        topk_lengths,
        logits.stride(0),
        scores.shape[1],
        topk,
        cs_block,
        cs_tiles,
        num_warps=8,
    )
    _run_vllm_top_k_per_row(vllm_ops, scores, topk_lengths, indices, topk)
    _sort_candidates[(logits.shape[0],)](
        indices,
        lengths,
        topk,
        triton.next_power_of_2(topk),
    )


def select_paged_topk(
    logits, lengths, pages, slots, selected_lengths, candidate_blocks=None, *, page_rows=None, deterministic=False
):
    from lightllm.utils.vllm_utils import vllm_ops

    topk = slots.shape[1]
    effective_lengths = lengths if candidate_blocks is None else lengths.clamp_max(logits.shape[1])
    if deterministic:
        # Keep equal-score keys in the same order across different CP tile layouts.
        from flashinfer.topk import TopKTieBreak, top_k_ragged_transform

        raw = top_k_ragged_transform(
            logits.contiguous(), torch.zeros_like(effective_lengths), effective_lengths, topk,
            deterministic=True, tie_break=TopKTieBreak.SMALL,
        )
    else:
        raw = torch.empty_like(slots)
        _run_vllm_top_k_per_row(vllm_ops, logits, effective_lengths, raw, topk, page_rows=page_rows)
    _paged_topk_transform[(logits.shape[0],)](
        logits,
        raw,
        pages,
        page_rows,
        slots,
        lengths,
        selected_lengths,
        logits.stride(0),
        pages.stride(0),
        64,
        topk,
        triton.next_power_of_2(topk),
        candidate_blocks,
        candidate_blocks.stride(0) if candidate_blocks is not None else 0,
        candidate_blocks is not None,
    )


@triton.jit
def _gather_indexer_k(
    CACHE,
    REQS,
    LENGTHS,
    STARTS,
    TABLE,
    VALUES,
    SCALES,
    CACHE_STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    ENTRIES: tl.constexpr,
    RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr,
):
    batch, block = tl.program_id(0), tl.program_id(1)
    length = tl.load(LENGTHS + batch)
    if block * PAGE < length:
        key = block * PAGE + tl.arange(0, PAGE)
        req = tl.load(REQS + batch).to(tl.int64)
        full = key * RATIO + RATIO - 1
        slot = tl.load(TABLE + req * TABLE_STRIDE + full, key < length, 0).to(tl.int64) // RATIO
        page = slot // ENTRIES
        within = slot % ENTRIES
        base = page * CACHE_STRIDE + (within // PAGE) * PAGE * (HEAD_DIM + 4)
        offset = within % PAGE
        dim = tl.arange(0, HEAD_DIM)
        value = tl.load(
            CACHE.to(tl.pointer_type(tl.float8e4nv)) + base[:, None] + offset[:, None] * HEAD_DIM + dim[None, :],
            key[:, None] < length,
            0.0,
        )
        scale = tl.load(
            CACHE.to(tl.pointer_type(tl.float32)) + (base + PAGE * HEAD_DIM) // 4 + offset,
            key < length,
            0.0,
        )
        out = tl.load(STARTS + batch) + key
        tl.store(VALUES + out[:, None] * HEAD_DIM + dim[None, :], value, key[:, None] < length)
        tl.store(SCALES + out, scale, key < length)


def gather_indexer_k(packed, ratio, reqs, lengths, starts, table, token_capacity, capacity):
    """Gather each prefill request's keys once for DeepGEMM's dense MQA scorer."""
    import torch

    values = torch.empty((token_capacity, 128), dtype=torch.float8_e4m3fn, device=packed.device)
    scales = torch.empty((token_capacity,), dtype=torch.float32, device=packed.device)
    _gather_indexer_k[(reqs.shape[0], triton.cdiv(capacity, 64))](
        packed,
        reqs,
        lengths,
        starts,
        table,
        values,
        scales,
        packed.stride(0),
        table.stride(0),
        64,
        ratio,
        128,
        64,
        num_warps=4,
    )
    return values, scales


@triton.jit
def _bound_swa_replay(
    INDICES,
    LENGTHS,
    OUT_INDICES,
    OUT_LENGTHS,
    SOURCE_ROWS,
    POS,
    TOKEN_TO_BATCH,
    STARTS,
    IMAGE_LEFT,
    IMAGE_RIGHT,
    STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_IMAGE: tl.constexpr,
    IN_PLACE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source_row = tl.load(SOURCE_ROWS + row) if SOURCE_ROWS is not None else row
    col = tl.arange(0, BLOCK)
    batch = tl.load(TOKEN_TO_BATCH + row)
    pos, start = tl.load(POS + row), tl.load(STARTS + batch)
    length = tl.load(LENGTHS + source_row)
    shift = 0
    if HAS_IMAGE:
        left, right = tl.load(IMAGE_LEFT + row), tl.load(IMAGE_RIGHT + row)
        is_image = (left > 0) | (right > 0)
        first = tl.maximum(pos - (WINDOW - 1) - tl.maximum(left - (WINDOW - 1), 0), 0)
        shift = tl.where(is_image, tl.maximum(start - first, 0), 0)
        length = tl.where(is_image, tl.maximum(length - shift, 0), tl.minimum(length, pos - start + 1))
    else:
        length = tl.minimum(length, pos - start + 1)
    value = tl.load(INDICES + source_row * STRIDE + col + shift, (col < length) & (col + shift < WIDTH), -1)
    if HAS_IMAGE and IN_PLACE:
        if shift > 0:
            # Warps must finish reading overlapping source columns before shifting the row.
            tl.debug_barrier()
    tl.store(OUT_INDICES + row * OUT_STRIDE + col, value, col < WIDTH)
    tl.store(OUT_LENGTHS + row, length)


def bound_swa_replay(state, *, rows=None, window: int | None = None):
    """Bound decoder SWA attention to rows written at/after each request's tail start."""
    indices, lengths = state.dsv4_swa_indices, state.dsv4_swa_lengths
    if window is None:
        window = state.swa_state.config.window_size
    row_count = state.position_ids.numel()
    if not indices.is_cuda:
        if rows is not None:
            indices, lengths = indices[rows], lengths[rows]
        out_indices = torch.full((row_count, indices.shape[1]), -1, dtype=indices.dtype, device=indices.device)
        out_lengths = torch.empty((row_count,), dtype=lengths.dtype, device=lengths.device)
        starts = state.b_ready_cache_len[state._dsv4_token_to_batch_idx.long()]
        has_image = state.dsv4_image_left is not None
        for r in range(row_count):
            pos = int(state.position_ids[r].item())
            start = int(starts[r].item())
            cur_len = int(lengths[r].item())
            shift = 0
            if has_image:
                left = int(state.dsv4_image_left[r].item())
                right = int(state.dsv4_image_right[r].item())
                if left > 0 or right > 0:
                    first = max(pos - (window - 1) - max(left - (window - 1), 0), 0)
                    shift = max(start - first, 0)
                    new_len = max(cur_len - shift, 0)
                else:
                    new_len = min(cur_len, max(pos - start + 1, 0))
            else:
                new_len = min(cur_len, max(pos - start + 1, 0))
            out_lengths[r] = new_len
            copy_len = min(new_len, max(indices.shape[1] - shift, 0))
            if copy_len > 0:
                out_indices[r, :copy_len] = indices[r, shift : shift + copy_len]
        state.dsv4_swa_indices = out_indices
        state.dsv4_swa_lengths = out_lengths
        return

    source_rows = None
    if rows is not None:
        if isinstance(rows, slice):
            indices, lengths = indices[rows], lengths[rows]
        else:
            source_rows = rows
        state.dsv4_swa_indices = indices.new_empty((row_count, indices.shape[1]))
        state.dsv4_swa_lengths = lengths.new_empty((row_count,))
    if row_count == 0:
        return
    width = indices.shape[1]
    _bound_swa_replay[(row_count,)](
        indices,
        lengths,
        state.dsv4_swa_indices,
        state.dsv4_swa_lengths,
        source_rows,
        state.position_ids,
        state._dsv4_token_to_batch_idx,
        state.b_ready_cache_len,
        state.dsv4_image_left,
        state.dsv4_image_right,
        indices.stride(0),
        state.dsv4_swa_indices.stride(0),
        width,
        window,
        state.dsv4_image_left is not None,
        rows is None,
        triton.next_power_of_2(width),
    )


@triton.jit(do_not_specialize=["n_reqs"])
def _build_decoder_lengths(
    QUERY_LENGTHS,
    SEQ_LENGTHS,
    HAS_OUTPUT,
    LENGTHS,
    READY_LENGTHS,
    OFFSETS,
    n_reqs,
    WINDOW: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.arange(0, BLOCK)
    valid = req < n_reqs
    length = tl.minimum(tl.load(QUERY_LENGTHS + req, valid, 0), WINDOW)
    if HAS_MASK:
        keep = tl.load(HAS_OUTPUT + req, valid, 0) != 0
        length = tl.where(keep, length, 0)
    seq_len = tl.load(SEQ_LENGTHS + req, valid, 0)
    tl.store(LENGTHS + req, length, valid)
    tl.store(READY_LENGTHS + req, seq_len - length, valid)
    tl.store(OFFSETS, 0)
    tl.store(OFFSETS + req + 1, tl.cumsum(length), valid)


def build_decoder_lengths(query_lengths, seq_lengths, window, has_output=None):
    n_reqs = query_lengths.numel()
    if not query_lengths.is_cuda:
        lengths = torch.clamp(query_lengths, max=window)
        if has_output is not None:
            lengths = torch.where(has_output.bool(), lengths, torch.zeros_like(lengths))
        ready_lengths = seq_lengths - lengths
        offsets = torch.zeros((n_reqs + 1,), dtype=query_lengths.dtype, device=query_lengths.device)
        if n_reqs > 0:
            offsets[1:] = torch.cumsum(lengths, dim=0, dtype=query_lengths.dtype)
        return lengths, ready_lengths, offsets
    lengths = torch.empty_like(query_lengths)
    ready_lengths = torch.empty_like(seq_lengths)
    offsets = query_lengths.new_empty(n_reqs + 1)
    _build_decoder_lengths[(1,)](
        query_lengths,
        seq_lengths,
        has_output,
        lengths,
        ready_lengths,
        offsets,
        n_reqs,
        window,
        has_output is not None,
        triton.next_power_of_2(max(1, n_reqs)),
    )
    return lengths, ready_lengths, offsets


@triton.jit
def _build_decoder_tail_rows(Q_OFFSETS, DECODER_OFFSETS, ROWS, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    decoder_start = tl.load(DECODER_OFFSETS + req)
    decoder_end = tl.load(DECODER_OFFSETS + req + 1)
    length = decoder_end - decoder_start
    source_end = tl.load(Q_OFFSETS + req + 1)
    src_base = source_end - length
    for base in range(0, length, BLOCK):
        offsets = base + tl.arange(0, BLOCK)
        tl.store(ROWS + decoder_start + offsets, src_base + offsets, offsets < length)


def build_decoder_tail_rows(q_offsets, decoder_offsets, token_num, window):
    if not q_offsets.is_cuda:
        rows = torch.empty((token_num,), dtype=torch.int64, device=q_offsets.device)
        for req in range(q_offsets.numel() - 1):
            d_start = int(decoder_offsets[req].item())
            d_end = int(decoder_offsets[req + 1].item())
            length = d_end - d_start
            if length > 0:
                src_end = int(q_offsets[req + 1].item())
                rows[d_start:d_end] = torch.arange(src_end - length, src_end, dtype=torch.int64, device=rows.device)
        return rows
    rows = torch.empty((token_num,), dtype=torch.int64, device=q_offsets.device)
    if token_num > 0:
        block = min(256, triton.next_power_of_2(max(1, int(window))))
        _build_decoder_tail_rows[(q_offsets.numel() - 1,)](q_offsets, decoder_offsets, rows, block)
    return rows


@triton.jit
def _gather_decoder_hidden(X, ROWS, Y, WIDTH: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    dst = tl.program_id(0)
    src = tl.load(ROWS + dst)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + src * STRIDE + cols, cols < WIDTH, 0)
    tl.store(Y + dst * WIDTH + cols, values, cols < WIDTH)


@triton.jit
def _gather_decoder_mhc(
    MIX, POST, PRE, ROWS, OUT_MIX, OUT_POST, OUT_PRE, size, STREAMS: tl.constexpr, BLOCK: tl.constexpr
):
    dst = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = dst < size
    src = tl.load(ROWS + dst, valid, 0)
    matrix_width: tl.constexpr = STREAMS * STREAMS
    matrix_cols = tl.arange(0, triton.next_power_of_2(matrix_width))
    matrix_mask = valid[:, None] & (matrix_cols[None, :] < matrix_width)
    matrix = tl.load(MIX + src[:, None] * matrix_width + matrix_cols[None, :], matrix_mask, 0)
    tl.store(OUT_MIX + dst[:, None] * matrix_width + matrix_cols[None, :], matrix, matrix_mask)
    cols = tl.arange(0, triton.next_power_of_2(STREAMS))
    mask = valid[:, None] & (cols[None, :] < STREAMS)
    post = tl.load(POST + src[:, None] * STREAMS + cols[None, :], mask, 0)
    pre = tl.load(PRE + src[:, None] * STREAMS + cols[None, :], mask, 0)
    tl.store(OUT_POST + dst[:, None] * STREAMS + cols[None, :], post, mask)
    tl.store(OUT_PRE + dst[:, None] * STREAMS + cols[None, :], pre, mask)


def gather_decoder_activations(rows, hidden, residual, res_mix, post_mix, attn_pre):
    if isinstance(rows, slice) or not hidden.is_cuda:
        return tuple(value[rows] for value in (hidden, residual, res_mix, post_mix, attn_pre))

    size = rows.numel()
    out_hidden = hidden.new_empty((size, hidden.shape[1]))
    out_residual = residual.new_empty((size, residual.shape[1]))
    block = 2048
    for src, dst in ((hidden, out_hidden), (residual, out_residual)):
        width = src.shape[1]
        _gather_decoder_hidden[(size, triton.cdiv(width, block))](src, rows, dst, width, src.stride(0), block)

    streams = post_mix.shape[1]
    out_mix = res_mix.new_empty((size, streams, streams))
    out_post = post_mix.new_empty((size, streams))
    out_pre = attn_pre.new_empty((size, streams))
    _gather_decoder_mhc[(triton.cdiv(size, 16),)](
        res_mix, post_mix, attn_pre, rows, out_mix, out_post, out_pre, size, streams, 16
    )
    return out_hidden, out_residual, out_mix, out_post, out_pre
