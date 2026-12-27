"""V4.1 pair compression, FP8 history writes and paged sparse-indexer scoring."""

import dataclasses
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_num_warps


V41_INDEXER_LIVE_LENGTH_THRESHOLD = 65536
V41_VERIFY_MAX_GROUP_SIZE = 6


def use_v41_indexer_workspace() -> bool:
    return os.getenv("LIGHTLLM_DSV41_INDEXER_WORKSPACE", "1") != "0"


def use_v41_indexer_deepgemm_nextn2() -> bool:
    return use_v41_indexer_workspace() and os.getenv("LIGHTLLM_DSV41_INDEXER_DEEPGEMM_NEXTN2", "1") != "0"


def get_v41_indexer_live_threshold() -> int:
    return int(os.getenv("LIGHTLLM_DSV41_INDEXER_LIVE_THRESHOLD", str(V41_INDEXER_LIVE_LENGTH_THRESHOLD)))


def get_v41_prefill_logits_budget_bytes() -> int:
    """Prefill dense indexer logits chunk budget (default 512 MiB keeps fp8_mqa_logits >=512 rows up to 256K)."""
    if not use_v41_indexer_workspace():
        return 256 * 1024 * 1024
    mb = max(64, int(os.getenv("LIGHTLLM_DSV41_PREFILL_LOGITS_BUDGET_MB", "512")))
    return mb * 1024 * 1024


def use_v41_indexer_prefill_opt() -> bool:
    return use_v41_indexer_workspace() and os.getenv("LIGHTLLM_DSV41_INDEXER_PREFILL_OPT", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def get_v41_prefill_2stage_min_cap() -> int:
    return int(os.getenv("LIGHTLLM_DSV41_PREFILL_2STAGE_MIN_CAP", "32768"))


def get_v41_prefill_2stage_group_size(capacity: int = 0) -> int:
    override = os.getenv("LIGHTLLM_DSV41_PREFILL_2STAGE_GRP")
    if override:
        return int(override)
    # GRP=8 keeps sub_logits (32 MiB @ T=2048) inside H100 L2 for 32K-128K; GRP=16 wins at >=131K.
    return 16 if capacity >= 131072 else 8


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
    COMMIT_STARTS,
    MEM_INDEX,
    WRITE_SLOTS,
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
    if WRITE_SLOTS is not None:
        commit_start = tl.load(COMMIT_STARTS + batch)
        slot = tl.load(MEM_INDEX + row)
        tl.store(WRITE_SLOTS + row, tl.where(pos < commit_start, -1, slot))
        start = tl.where(start < commit_start, start, 0)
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


def bound_swa_replay(state, *, write_slots=None, rows=None):
    """Bound SWA at each request's replay start and optionally mask global KV writes."""
    indices, lengths = state.dsv4_swa_indices, state.dsv4_swa_lengths
    source_rows = None
    if rows is not None:
        if isinstance(rows, slice):
            indices, lengths = indices[rows], lengths[rows]
        else:
            source_rows = rows
        row_count = state.position_ids.numel()
        state.dsv4_swa_indices = indices.new_empty((row_count, indices.shape[1]))
        state.dsv4_swa_lengths = lengths.new_empty((row_count,))
    width = indices.shape[1]
    _bound_swa_replay[(state.position_ids.numel(),)](
        indices,
        lengths,
        state.dsv4_swa_indices,
        state.dsv4_swa_lengths,
        source_rows,
        state.position_ids,
        state._dsv4_token_to_batch_idx,
        state.b_ready_cache_len,
        state.b_prefill_commit_start if write_slots is not None else None,
        state.mem_index if write_slots is not None else None,
        write_slots,
        state.dsv4_image_left,
        state.dsv4_image_right,
        indices.stride(0),
        state.dsv4_swa_indices.stride(0),
        width,
        state.req_manager.cache_config.sliding_window,
        state.dsv4_image_left is not None,
        rows is None,
        triton.next_power_of_2(width),
    )


@triton.jit(do_not_specialize=["n_reqs"])
def _build_decoder_lengths(
    QUERY_LENGTHS, SEQ_LENGTHS, LENGTHS, READY_LENGTHS, OFFSETS, n_reqs, WINDOW: tl.constexpr, BLOCK: tl.constexpr
):
    req = tl.arange(0, BLOCK)
    valid = req < n_reqs
    length = tl.minimum(tl.load(QUERY_LENGTHS + req, valid, 0), WINDOW)
    seq_len = tl.load(SEQ_LENGTHS + req, valid, 0)
    tl.store(LENGTHS + req, length, valid)
    tl.store(READY_LENGTHS + req, seq_len - length, valid)
    tl.store(OFFSETS, 0)
    tl.store(OFFSETS + req + 1, tl.cumsum(length), valid)


def build_decoder_lengths(query_lengths, seq_lengths, window):
    n_reqs = query_lengths.numel()
    lengths = torch.empty_like(query_lengths)
    ready_lengths = torch.empty_like(seq_lengths)
    offsets = query_lengths.new_empty(n_reqs + 1)
    _build_decoder_lengths[(1,)](
        query_lengths, seq_lengths, lengths, ready_lengths, offsets, n_reqs, window, triton.next_power_of_2(n_reqs)
    )
    return lengths, ready_lengths, offsets


@triton.jit
def _build_decoder_tail_rows(Q_OFFSETS, DECODER_OFFSETS, ROWS, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    decoder_start = tl.load(DECODER_OFFSETS + req)
    decoder_end = tl.load(DECODER_OFFSETS + req + 1)
    length = decoder_end - decoder_start
    source_end = tl.load(Q_OFFSETS + req + 1)
    offsets = tl.arange(0, BLOCK)
    tl.store(ROWS + decoder_start + offsets, source_end - length + offsets, offsets < length)


def build_decoder_tail_rows(q_offsets, decoder_offsets, token_num, window):
    rows = torch.empty((token_num,), dtype=torch.int64, device=q_offsets.device)
    _build_decoder_tail_rows[(q_offsets.numel() - 1,)](q_offsets, decoder_offsets, rows, triton.next_power_of_2(window))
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
    if isinstance(rows, slice):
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


@triton.jit
def _pool_and_norm_pairs(
    KV,
    SCORE,
    REQ,
    POS,
    STATE,
    OUT,
    NORM,
    EPS,
    D: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    STATE_SLOT_STRIDE: tl.constexpr,
    STATE_SLOTS: tl.constexpr,
    KV_STRIDE: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    SKIP_OPEN_GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, D)
    pos = tl.load(POS + row)
    pair_end = pos % 2 == 1
    if SKIP_OPEN_GROUPS:
        if not pair_end:
            # The dense latent still feeds the indexer projection. Match the
            # signed zero produced by the normal RMSNorm weight multiply.
            weight = tl.load(NORM + cols).to(tl.float32)
            tl.store(OUT + row * D + cols, 0.0 * weight)
            return
    req = tl.load(REQ + row)
    previous_req = tl.load(REQ + row - 1, pair_end & (row > 0), -1)
    in_batch = pair_end & (row > 0) & (previous_req == req)
    previous_kv = tl.load(KV + (row - 1) * KV_STRIDE + cols, in_batch, 0.0)
    previous_score = tl.load(SCORE + (row - 1) * SCORE_STRIDE + cols, in_batch, 0.0)
    previous_state = STATE + req * STATE_STRIDE + (pos - 1) % STATE_SLOTS * STATE_SLOT_STRIDE
    from_state = pair_end & ~in_batch
    previous_kv += tl.load(previous_state + cols, from_state, 0.0)
    previous_score += tl.load(previous_state + D + cols, from_state, 0.0)
    current_kv = tl.load(KV + row * KV_STRIDE + cols, pair_end, 0.0)
    current_score = tl.load(SCORE + row * SCORE_STRIDE + cols, pair_end, 0.0)
    gate = tl.sigmoid(current_score - previous_score)
    pooled = previous_kv + (current_kv - previous_kv) * gate
    # Match the BF16 intermediate and separately rounded FP32 squares of RMSNorm.
    pooled = pooled.to(tl.bfloat16).to(tl.float32)
    variance = tl.sum(libdevice.mul_rn(pooled, pooled), axis=0) / D
    rstd = 1 / tl.sqrt(variance + EPS)
    weight = tl.load(NORM + cols).to(tl.float32)
    tl.store(OUT + row * D + cols, (pooled * rstd) * weight)


@triton.jit(do_not_specialize=["T"])
def _commit_pair_state(
    KV,
    SCORE,
    REQ,
    POS,
    STATE,
    T,
    D: tl.constexpr,
    HOLD: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    STATE_SLOT_STRIDE: tl.constexpr,
    STATE_SLOTS: tl.constexpr,
    KV_STRIDE: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = (row < T) | (ROWS == 1)
    req = tl.load(REQ + row, valid, -1)
    pos = tl.load(POS + row, valid, 0)
    # Keep the newest even position for each ring slot. The period doubles for odd-sized rings.
    period: tl.constexpr = STATE_SLOTS if STATE_SLOTS % 2 == 0 else 2 * STATE_SLOTS
    next_req = tl.load(REQ + row + period, row + period < T, -1)
    commit = (valid & (req != HOLD) & (next_req != req) & (pos % 2 == 0))[:, None]
    cols = tl.arange(0, D)
    dest = STATE + req * STATE_STRIDE + pos % STATE_SLOTS * STATE_SLOT_STRIDE
    load_row = valid[:, None] if ROWS == 1 else commit
    kv = tl.load(KV + row[:, None] * KV_STRIDE + cols[None, :], load_row, 0.0)
    score = tl.load(SCORE + row[:, None] * SCORE_STRIDE + cols[None, :], load_row, 0.0)
    tl.store(dest[:, None] + cols[None, :], kv, commit)
    tl.store(dest[:, None] + D + cols[None, :], score, commit)


def pool_and_norm_pairs(kv, score, req, positions, state, hold_request, norm_weight, eps):
    out = torch.empty_like(kv, dtype=torch.bfloat16)
    _pool_and_norm_pairs[(kv.shape[0],)](
        kv,
        score,
        req,
        positions,
        state,
        out,
        norm_weight,
        eps,
        kv.shape[1],
        state.stride(0),
        state.stride(1),
        state.shape[1],
        kv.stride(0),
        score.stride(0),
        SKIP_OPEN_GROUPS=kv.shape[0] >= 1024,
        num_warps=rmsnorm_num_warps,
    )
    # Commit after scoring so current rows cannot overwrite another query's previous-step history.
    rows = 2 if kv.shape[0] >= 1024 else 1
    _commit_pair_state[(triton.cdiv(kv.shape[0], rows),)](
        kv,
        score,
        req,
        positions,
        state,
        kv.shape[0],
        kv.shape[1],
        hold_request,
        state.stride(0),
        state.stride(1),
        state.shape[1],
        kv.stride(0),
        score.stride(0),
        rows,
    )
    return out


@triton.jit
def _fwd_kernel_destindex_copy_kv_dsv41(
    KV,
    FREQS,
    FULL_SLOT,
    POS,
    CACHE,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(POS + row)
    if (pos + 1) % RATIO != 0:
        return
    slot = tl.load(FULL_SLOT + row).to(tl.int64)
    if slot < 0:
        return
    slot //= RATIO
    page, offset = slot // PAGE, slot % PAGE
    d = tl.arange(0, 512)
    pair = tl.arange(0, 256)
    real = tl.load(KV + row * 512 + pair * 2).to(tl.float32)
    imag = tl.load(KV + row * 512 + pair * 2 + 1).to(tl.float32)
    freq = FREQS + (pos - RATIO + 1) * 64 + (pair - 224) * 2
    cos = tl.load(freq, pair >= 224, 1.0)
    sin = tl.load(freq + 1, pair >= 224, 0.0)
    value = tl.reshape(tl.join(real * cos - imag * sin, real * sin + imag * cos), (512,))
    value = value.to(tl.bfloat16).to(tl.float32)
    grouped = tl.reshape(value, (8, 64))
    scale = tl.maximum(tl.max(tl.abs(grouped), 1), 1e-4) / 448
    bits = scale.to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    quant = tl.reshape(grouped * inverse[:, None], (512,))
    rd = tl.arange(0, 64)
    rope = tl.gather(value, 448 + rd, axis=0)
    groups = tl.arange(0, 8)
    base = CACHE + page * STRIDE
    tl.store((base + offset * 576).to(tl.pointer_type(tl.float8e4nv)) + d, quant, d < 448)
    tl.store((base + offset * 576 + 448).to(tl.pointer_type(tl.bfloat16)) + rd, rope)
    tl.store(base + PAGE * 576 + offset * 8 + groups, exponent, groups < 7)


def destindex_copy_kv_dsv41(kv, freqs, full_slots, positions, cache, ratio, page_size):
    """Fuse RoPE, FP8 quantization and history scatter into Hopper FlashMLA cache."""
    _fwd_kernel_destindex_copy_kv_dsv41[(kv.shape[0],)](
        kv,
        torch.view_as_real(freqs).flatten(-2),
        full_slots,
        positions,
        cache,
        ratio,
        page_size,
        cache.stride(0),
        enable_fp_fusion=False,
    )


@triton.jit(do_not_specialize=["STRIDE", "WIDTH"])
def _candidate_scores(LOGITS, LENGTHS, OUT, TOPK_LENGTHS, STRIDE, WIDTH, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    stride_t = tl.num_programs(1)
    row_i64 = row.to(tl.int64)
    length = tl.load(LENGTHS + row)
    block_length = tl.cdiv(length, 8)
    needs_topk = block_length > TOPK
    if tile == 0:
        tl.store(TOPK_LENGTHS + row, tl.where(needs_topk, block_length, 0))
    if not needs_topk:
        return
    while tile * BLOCK < block_length:
        block = tile * BLOCK + tl.arange(0, BLOCK)
        col = block[:, None] * 8 + tl.arange(0, 8)[None, :]
        value = tl.load(LOGITS + row_i64 * STRIDE + col, col < length, -float("inf"))
        score = tl.max(value, 1)
        score = tl.where(block == block_length - 1, float("inf"), score)
        tl.store(OUT + row_i64 * WIDTH + block, score, (block < WIDTH) & (block < block_length))
        tile += stride_t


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
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    # The producer sorts valid blocks and pads their tail with -1. Test one
    # scalar before materializing the dot's vector inputs and live ranges.
    first = tl.load(CANDIDATES + row * CANDIDATE_ROW + tile * (BLOCK_N // 8), tile * (BLOCK_N // 8) < CANDIDATE_ROW, -1)
    length = tl.load(LENGTHS + row)
    if (first >= 0) & (first * 8 < length):
        block = tl.load(CANDIDATES + row * CANDIDATE_ROW + col // 8, col < CANDIDATE_ROW * 8, -1)
        position = block * 8 + col % 8
        valid = (block >= 0) & (position < length)
        page_row = tl.load(PAGE_ROWS + row) if PAGE_ROWS is not None else row
        page = tl.load(PAGES + page_row * PAGE_ROW + position // 64, valid, 0).to(tl.int64)
        base = CACHE + page * CACHE_PAGE
        d = tl.arange(0, 128)
        h = tl.arange(0, BLOCK_H)
        q = tl.load(Q + row * Q_ROW + h[:, None] * Q_HEAD + d[None, :], h[:, None] < HEADS, 0.0)
        k = tl.load(
            (base[None, :] + (position % 64)[None, :] * 128 + d[:, None]).to(tl.pointer_type(tl.float8e4nv)),
            valid[None, :],
            0.0,
        )
        scale = tl.load(
            (base + 64 * 128 + position % 64 * 4).to(tl.pointer_type(tl.float32)),
            valid,
            0,
        )
        weights = tl.load(WEIGHTS + row * WEIGHT_ROW + h, h < HEADS, 0)
        scores = tl.sum(tl.maximum(tl.dot(q, k), 0.0) * weights[:, None], axis=0) * scale
        tl.store(
            LOGITS + row * CANDIDATE_ROW * 8 + col, tl.where(valid, scores, -float("inf")), col < CANDIDATE_ROW * 8
        )
    else:
        tl.store(LOGITS + row * CANDIDATE_ROW * 8 + col, -float("inf"), col < CANDIDATE_ROW * 8)


def candidate_indexer_logits(query, cache, weights, pages, candidates, lengths, *, page_rows=None):
    """Score the producer's sorted, -1-padded eight-key blocks in FP8 slabs."""
    assert query.shape[-1] == 128
    block_n = 256 if query.shape[0] >= 32 else 64
    logits = torch.empty((query.shape[0], candidates.shape[1] * 8), dtype=torch.float32, device=query.device)
    _candidate_indexer_logits[(query.shape[0], triton.cdiv(logits.shape[1], block_n))](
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
        num_warps=4,
    )
    return logits


@triton.jit(do_not_specialize=["LOGIT_STRIDE", "PAGE_STRIDE"])
def _indexer_topk_transform(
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
    CANDIDATE_BLOCK_SIZE: tl.constexpr = 8,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    length = tl.load(VALID_LENGTHS + row)
    width = tl.minimum(length, CANDIDATE_STRIDE * CANDIDATE_BLOCK_SIZE) if SPARSE else length
    fits = width <= TOPK
    if fits:
        index = col
    else:
        index = tl.load(RAW + row * TOPK + col, col < TOPK, -1)
    valid = (col < TOPK) & (index >= 0) & (index < width)
    score = tl.load(LOGITS + row.to(tl.int64) * LOGIT_STRIDE + index, valid, -float("inf"))
    valid &= score > -float("inf")
    if SPARSE:
        block = tl.load(CANDIDATES + row.to(tl.int64) * CANDIDATE_STRIDE + index // CANDIDATE_BLOCK_SIZE, valid, -1)
        index = block * CANDIDATE_BLOCK_SIZE + index % CANDIDATE_BLOCK_SIZE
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


def select_indexer_candidates(
    logits,
    lengths,
    indices,
    *,
    precomputed_scores: torch.Tensor | None = None,
    precomputed_topk_lengths: torch.Tensor | None = None,
):
    from lightllm.utils.vllm_utils import vllm_ops

    topk = indices.shape[1]
    if precomputed_scores is not None and precomputed_topk_lengths is not None:
        scores = precomputed_scores
        topk_lengths = precomputed_topk_lengths
    else:
        scores = torch.empty(
            (logits.shape[0], triton.cdiv(logits.shape[1], 8)), dtype=torch.float32, device=logits.device
        )
        # Rows that fit are written directly by _sort_candidates. Report zero valid
        # scores to the top-k operator for those rows.
        topk_lengths = torch.empty_like(lengths)
        grid_t = min(triton.cdiv(scores.shape[1], 128), 8)
        _candidate_scores[(logits.shape[0], grid_t)](
            logits,
            lengths,
            scores,
            topk_lengths,
            logits.stride(0),
            scores.shape[1],
            topk,
            128,
        )
    vllm_ops.top_k_per_row_decode(
        scores,
        1,
        topk_lengths,
        indices,
        scores.shape[0],
        scores.stride(0),
        1,
        topk,
    )
    _sort_candidates[(logits.shape[0],)](
        indices,
        lengths,
        topk,
        triton.next_power_of_2(topk),
        num_warps=16 if topk >= 1024 else 4,
    )


def select_indexer_topk(
    logits,
    lengths,
    pages,
    slots,
    selected_lengths,
    candidate_blocks=None,
    *,
    page_rows=None,
    raw_out=None,
    topk_lengths=None,
    candidate_block_size: int = 8,
):
    from lightllm.utils.vllm_utils import vllm_ops
    from lightllm.models.deepseek_v4.triton_kernel.cache_io import INDEXER_PAGE_SIZE

    raw = torch.empty_like(slots) if raw_out is None else raw_out
    topk = slots.shape[1]
    if topk_lengths is None:
        if candidate_blocks is None:
            topk_lengths = lengths
        else:
            topk_lengths = lengths.clamp_max(logits.shape[1])
    vllm_ops.top_k_per_row_decode(
        logits,
        1,
        topk_lengths,
        raw,
        logits.shape[0],
        logits.stride(0),
        1,
        topk,
    )
    _indexer_topk_transform[(logits.shape[0],)](
        logits,
        raw,
        pages,
        page_rows,
        slots,
        lengths,
        selected_lengths,
        logits.stride(0),
        pages.stride(0),
        INDEXER_PAGE_SIZE,
        topk,
        triton.next_power_of_2(topk),
        candidate_blocks,
        candidate_blocks.stride(0) if candidate_blocks is not None else 0,
        candidate_blocks is not None,
        candidate_block_size,
    )


# ---------------------------------------------------------------------------
# Hopper (SM90) 4-layer shared VerifyWorkspace & Candidate-Union K@Q^T WGMMA
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DeepseekV41VerifyWorkspace:
    """Shared candidate-consumer workspace reused across V4.1 layers 24/28/32/36.

    Prepared once on the first candidate-consumer layer (layer 24) and reused on
    layers 28, 32, 36 without reallocating logits/raw_topk, re-filling inactive
    -inf columns, or re-reading the page table. All shapes depend only on static
    (rows, cand_stride, topk) so capture/replay in decode CUDA Graphs reads live
    device valid_lengths, req_idx, candidates, and page tables without host sync.
    """

    logits: torch.Tensor
    raw_topk: torch.Tensor
    topk_lengths: torch.Tensor
    row_nvalid: torch.Tensor
    row_contiguous: torch.Tensor
    group_start: torch.Tensor
    group_size: torch.Tensor
    group_page_row: torch.Tensor
    group_contiguous: torch.Tensor
    union_blocks: torch.Tensor
    union_pages: torch.Tensor
    union_col_map: torch.Tensor
    union_len: torch.Tensor
    tile_offsets: torch.Tensor
    tile_group: torch.Tensor
    tile_u_off: torch.Tensor
    total_tiles: torch.Tensor
    cand_stride: int
    block_blks: int
    max_group_size: int = V41_VERIFY_MAX_GROUP_SIZE
    live_length_threshold: int = V41_INDEXER_LIVE_LENGTH_THRESHOLD
    use_union: bool = True
    num_sms: int = 132
    candidates: torch.Tensor | None = None
    logits_page_table: torch.Tensor | None = None
    page_rows: torch.Tensor | None = None
    prefill_contig_keys: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


@triton.jit
def _v41_bsearch_sorted_masked(PTR, TARGET, VALID, N_VALID, LOG2_C: tl.constexpr):
    """Vectorized binary search in sorted ascending prefix [0, N_VALID)."""
    lo = tl.zeros_like(TARGET)
    hi = tl.full(TARGET.shape, N_VALID, tl.int32)
    for _ in tl.static_range(LOG2_C):
        mid = (lo + hi) >> 1
        val = tl.load(PTR + mid, mask=VALID & (mid < N_VALID), other=2147483647)
        less = val < TARGET
        lo = tl.where(less, mid + 1, lo)
        hi = tl.where(less, hi, mid)
    found_val = tl.load(PTR + lo, mask=VALID & (lo < N_VALID), other=-1)
    return tl.where(VALID & (lo < N_VALID) & (found_val == TARGET), lo, -1)


@triton.jit
def _v41_prepare_rows_and_tail_neginf_kernel(
    CANDIDATES,
    VALID_LENGTHS,
    REQ_IDX,
    ROW_NVALID,
    ROW_CONTIGUOUS,
    TOPK_LENGTHS,
    LOGITS,
    HOLD_REQ_ID: tl.constexpr,
    HAS_REQ_IDX: tl.constexpr,
    CAND_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    LOG2_C: tl.constexpr,
):
    """Per-row live metadata + one-time -inf fill of inactive tail columns."""
    row = tl.program_id(0)
    length = tl.load(VALID_LENGTHS + row)
    is_hold = False
    if HAS_REQ_IDX:
        is_hold = tl.load(REQ_IDX + row) == HOLD_REQ_ID
    active_len = tl.where(is_hold | (length <= 0), 0, length)

    # Exact valid prefix count in sorted -1-padded candidates (with live length check).
    n_valid = 0
    if active_len > 0:
        c_ptr = CANDIDATES + row.to(tl.int64) * CAND_STRIDE
        lo = 0
        hi = CAND_STRIDE
        for _ in tl.static_range(LOG2_C):
            mid = (lo + hi) >> 1
            if mid < CAND_STRIDE:
                v = tl.load(c_ptr + mid)
                if (v >= 0) & (v * 8 < active_len):
                    lo = mid + 1
                else:
                    hi = mid
        n_valid = lo

    tl.store(ROW_NVALID + row, n_valid)

    # Strictly increasing non-negative ints have c[n-1] == n-1 iff c == [0, 1, ..., n-1].
    is_contig = 1
    if n_valid > 0:
        last_b = tl.load(CANDIDATES + row.to(tl.int64) * CAND_STRIDE + (n_valid - 1))
        is_contig = tl.where(last_b == n_valid - 1, 1, 0)
    tl.store(ROW_CONTIGUOUS + row, is_contig.to(tl.uint8))

    # Skip vllm top_k_per_row_decode when all candidate keys fit in TOPK (or HOLD/empty).
    width = tl.minimum(active_len, CAND_STRIDE * 8)
    tl.store(TOPK_LENGTHS + row, tl.where(width > TOPK, width, 0))

    # Initialize ONLY inactive tail columns [n_valid*8 .. CAND_STRIDE*8) to -inf ONCE.
    # Long requests with full 2048 candidates write 0 bytes here; HOLD rows fill the full row once.
    if n_valid < CAND_STRIDE:
        start_col = n_valid * 8
        total_cols = CAND_STRIDE * 8
        row_base = LOGITS + row.to(tl.int64) * total_cols
        for base_c in range(start_col, total_cols, 256):
            cols = base_c + tl.arange(0, 256)
            tl.store(row_base + cols, -float("inf"), cols < total_cols)


@triton.jit
def _v41_max_i32(a, b):
    return tl.maximum(a, b)


@triton.jit(do_not_specialize=["T"])
def _v41_direct_topk_lengths_kernel(
    VALID_LENGTHS,
    REQ_IDX,
    TOPK_LENGTHS,
    T,
    HOLD_REQ_ID: tl.constexpr,
    HAS_REQ_IDX: tl.constexpr,
    CAND_WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute topk_lengths once for the direct K@Q^T shared-workspace fast path (rows <= 12 or next_n=1)."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < T
    length = tl.load(VALID_LENGTHS + r, m, 0)
    is_hold = (tl.load(REQ_IDX + r, m, HOLD_REQ_ID) == HOLD_REQ_ID) if HAS_REQ_IDX else (r < 0)
    active_len = tl.where(is_hold | (length <= 0), 0, length)
    width = tl.minimum(active_len, CAND_WIDTH)
    tl.store(TOPK_LENGTHS + r, tl.where(width > TOPK, width, 0), mask=m)


@triton.jit(do_not_specialize=["T"])
def _v41_build_verify_groups_fast_kernel(
    REQ_IDX,
    VALID_LENGTHS,
    ROW_NVALID,
    ROW_CONTIGUOUS,
    GROUP_START,
    GROUP_SIZE,
    GROUP_PAGE_ROW,
    GROUP_CONTIGUOUS,
    UNION_LEN,
    T,
    HOLD_REQ_ID: tl.constexpr,
    HAS_REQ_IDX: tl.constexpr,
    MAX_G: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Vectorized O(log T) verify-group builder for T <= BLOCK_T (cuts 46us serial loop to ~2us)."""
    r = tl.arange(0, BLOCK_T)
    in_t = r < T
    n_v = tl.load(ROW_NVALID + r, in_t, 0)
    vlen = tl.load(VALID_LENGTHS + r, in_t, 0)
    req = tl.load(REQ_IDX + r, in_t, HOLD_REQ_ID) if HAS_REQ_IDX else r
    active = in_t & (n_v > 0) & (vlen > 0)
    if HAS_REQ_IDX:
        active = active & (req != HOLD_REQ_ID)

    has_prev = in_t & (r > 0)
    prev_nv = tl.load(ROW_NVALID + r - 1, has_prev, 0)
    prev_vlen = tl.load(VALID_LENGTHS + r - 1, has_prev, 0)
    prev_req = tl.load(REQ_IDX + r - 1, has_prev, HOLD_REQ_ID) if HAS_REQ_IDX else (r - 1)
    prev_active = has_prev & (prev_nv > 0) & (prev_vlen > 0)
    if HAS_REQ_IDX:
        prev_active = prev_active & (prev_req != HOLD_REQ_ID)

    same_as_prev = (active & prev_active & (req == prev_req)) if HAS_REQ_IDX else (r < 0)
    is_run_start = active & (~same_as_prev)
    run_start = tl.associative_scan(tl.where(is_run_start, r, -1), axis=0, combine_fn=_v41_max_i32)
    pos_in_run = r - run_start
    is_grp_start = active & ((pos_in_run % MAX_G) == 0)
    grp_id = tl.cumsum(is_grp_start.to(tl.int32), axis=0) - 1
    num_groups = tl.sum(is_grp_start.to(tl.int32), axis=0)

    # Zero-initialize UNION_LEN for all slots and empty tail group entries.
    tl.store(UNION_LEN + r, 0, mask=in_t)
    tail_m = in_t & (r >= num_groups)
    tl.store(GROUP_START + r, 0, mask=tail_m)
    tl.store(GROUP_SIZE + r, 0, mask=tail_m)
    tl.store(GROUP_PAGE_ROW + r, 0, mask=tail_m)
    tl.store(GROUP_CONTIGUOUS + r, 0, mask=tail_m)

    # Compute per-group size, argmax-length page row, and contiguity in parallel across all groups.
    g_cnt = tl.where(is_grp_start, 1, 0)
    best_row = r
    best_len = vlen
    all_contig = tl.load(ROW_CONTIGUOUS + r, in_t, 0).to(tl.int32)
    still_in = is_grp_start if HAS_REQ_IDX else (r < 0)
    for k in tl.static_range(1, MAX_G):
        rk = r + k
        in_k = still_in & (rk < T)
        nv_k = tl.load(ROW_NVALID + rk, in_k, 0)
        vl_k = tl.load(VALID_LENGTHS + rk, in_k, 0)
        rq_k = tl.load(REQ_IDX + rk, in_k, HOLD_REQ_ID) if HAS_REQ_IDX else rk
        ok_k = in_k & (nv_k > 0) & (vl_k > 0) & (rq_k == req)
        g_cnt = g_cnt + ok_k.to(tl.int32)
        better = ok_k & (vl_k > best_len)
        best_len = tl.where(better, vl_k, best_len)
        best_row = tl.where(better, rk, best_row)
        cg_k = tl.load(ROW_CONTIGUOUS + rk, ok_k, 1).to(tl.int32)
        all_contig = tl.where(ok_k, all_contig & cg_k, all_contig)
        still_in = ok_k

    tl.store(GROUP_START + grp_id, r, mask=is_grp_start)
    tl.store(GROUP_SIZE + grp_id, g_cnt, mask=is_grp_start)
    tl.store(GROUP_PAGE_ROW + grp_id, best_row, mask=is_grp_start)
    tl.store(GROUP_CONTIGUOUS + grp_id, all_contig.to(tl.uint8), mask=is_grp_start)


@triton.jit(do_not_specialize=["T"])
def _v41_build_verify_groups_kernel(
    REQ_IDX,
    VALID_LENGTHS,
    ROW_NVALID,
    ROW_CONTIGUOUS,
    GROUP_START,
    GROUP_SIZE,
    GROUP_PAGE_ROW,
    GROUP_CONTIGUOUS,
    UNION_LEN,
    T,
    HOLD_REQ_ID: tl.constexpr,
    HAS_REQ_IDX: tl.constexpr,
    MAX_G: tl.constexpr,
    LIVE_LEN_THRESHOLD: tl.constexpr,
):
    """Group consecutive same-request verify rows up to MAX_G on device (zero host sync)."""
    g = 0
    r = 0
    while r < T:
        n_v = tl.load(ROW_NVALID + r)
        vlen = tl.load(VALID_LENGTHS + r)
        req = tl.load(REQ_IDX + r) if HAS_REQ_IDX else r
        if (n_v <= 0) | (vlen <= 0) | (HAS_REQ_IDX & (req == HOLD_REQ_ID)):
            r += 1
        else:
            start = r
            cnt = 1
            best_row = r
            best_len = vlen
            all_contig = tl.load(ROW_CONTIGUOUS + r).to(tl.int32)
            _ = LIVE_LEN_THRESHOLD
            r += 1
            keep = 1 if HAS_REQ_IDX else 0
            while (r < T) and (cnt < MAX_G) and (keep == 1):
                nreq = tl.load(REQ_IDX + r)
                nn_v = tl.load(ROW_NVALID + r)
                nvlen = tl.load(VALID_LENGTHS + r)
                if (nreq == req) and (nn_v > 0) and (nvlen > 0):
                    if nvlen > best_len:
                        best_len = nvlen
                        best_row = r
                    all_contig = all_contig & tl.load(ROW_CONTIGUOUS + r).to(tl.int32)
                    cnt += 1
                    r += 1
                else:
                    keep = 0
            tl.store(GROUP_START + g, start)
            tl.store(GROUP_SIZE + g, cnt)
            tl.store(GROUP_PAGE_ROW + g, best_row)
            tl.store(GROUP_CONTIGUOUS + g, all_contig.to(tl.uint8))
            tl.store(UNION_LEN + g, 0)
            g += 1
    while g < T:
        tl.store(GROUP_START + g, 0)
        tl.store(GROUP_SIZE + g, 0)
        tl.store(GROUP_PAGE_ROW + g, 0)
        tl.store(GROUP_CONTIGUOUS + g, 0)
        tl.store(UNION_LEN + g, 0)
        g += 1


@triton.jit(do_not_specialize=["PAGE_STRIDE", "TOTAL_U_SLOTS"])
def _v41_compact_union_pass1_kernel(
    CANDIDATES,
    PAGES,
    PAGE_ROWS,
    GROUP_START,
    GROUP_SIZE,
    GROUP_PAGE_ROW,
    GROUP_CONTIGUOUS,
    ROW_NVALID,
    UNION_BLOCKS,
    UNION_PAGES,
    UNION_COL_MAP,
    UNION_LEN,
    PAGE_STRIDE,
    TOTAL_U_SLOTS,
    CAND_STRIDE: tl.constexpr,
    MAX_G: tl.constexpr,
    LOG2_C: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Pass 1: seed each group's union from row 0 (or O(1) contiguous fast path) and resolve pages ONCE."""
    chunk = tl.program_id(0)
    g = tl.program_id(1)
    g_size = tl.load(GROUP_SIZE + g)
    if g_size <= 0:
        return
    g_start = tl.load(GROUP_START + g)
    u_base = g_start.to(tl.int64) * CAND_STRIDE
    total_u_i64 = tl.full((), 0, tl.int64) + TOTAL_U_SLOTS
    src_row = tl.load(GROUP_PAGE_ROW + g)
    page_row = tl.load(PAGE_ROWS + src_row) if PAGE_ROWS is not None else src_row
    page_ptr = PAGES + page_row.to(tl.int64) * PAGE_STRIDE

    is_contig = tl.load(GROUP_CONTIGUOUS + g)
    offs = chunk * CHUNK + tl.arange(0, CHUNK)

    if is_contig != 0:
        # O(1) fast path for live short requests (<= 16,384 keys): candidates[r, c] == c.
        max_n = tl.load(ROW_NVALID + g_start)
        for k in tl.static_range(1, MAX_G):
            if k < g_size:
                nk = tl.load(ROW_NVALID + g_start + k)
                max_n = tl.maximum(max_n, nk)
        if chunk == 0:
            tl.store(UNION_LEN + g, max_n)
        if chunk * CHUNK >= max_n:
            return
        valid = offs < max_n
        u_idx = u_base + offs
        pg = tl.load(page_ptr + (offs >> 3), mask=valid, other=0)
        tl.store(UNION_BLOCKS + u_idx, offs, mask=valid)
        tl.store(UNION_PAGES + u_idx, pg, mask=valid)
        for k in tl.static_range(0, MAX_G):
            if k < g_size:
                nk = tl.load(ROW_NVALID + g_start + k)
                col_k = tl.where(offs < nk, offs, -1).to(tl.int16)
                tl.store(UNION_COL_MAP + k * total_u_i64 + u_idx, col_k, mask=valid)
        return

    # Sparse candidate path: seed union [0..n0-1] directly from row 0 (preserves sorted locality).
    n0 = tl.load(ROW_NVALID + g_start)
    if chunk == 0:
        tl.store(UNION_LEN + g, n0)
    if chunk * CHUNK >= n0:
        return
    valid0 = offs < n0
    b0 = tl.load(CANDIDATES + g_start * CAND_STRIDE + offs, mask=valid0, other=-1)
    u_idx = u_base + offs
    p0 = tl.load(page_ptr + (b0 >> 3), mask=valid0, other=0)
    tl.store(UNION_BLOCKS + u_idx, b0, mask=valid0)
    tl.store(UNION_PAGES + u_idx, p0, mask=valid0)
    tl.store(UNION_COL_MAP + 0 * total_u_i64 + u_idx, offs.to(tl.int16), mask=valid0)
    for k in tl.static_range(1, MAX_G):
        if k < g_size:
            nk = tl.load(ROW_NVALID + g_start + k)
            col_k = _v41_bsearch_sorted_masked(CANDIDATES + (g_start + k) * CAND_STRIDE, b0, valid0, nk, LOG2_C)
            tl.store(UNION_COL_MAP + k * total_u_i64 + u_idx, col_k.to(tl.int16), mask=valid0)


@triton.jit(do_not_specialize=["PAGE_STRIDE", "TOTAL_U_SLOTS"])
def _v41_compact_union_pass2_3d_kernel(
    CANDIDATES,
    PAGES,
    PAGE_ROWS,
    GROUP_START,
    GROUP_SIZE,
    GROUP_PAGE_ROW,
    GROUP_CONTIGUOUS,
    ROW_NVALID,
    UNION_BLOCKS,
    UNION_PAGES,
    UNION_COL_MAP,
    UNION_LEN,
    PAGE_STRIDE,
    TOTAL_U_SLOTS,
    CAND_STRIDE: tl.constexpr,
    MAX_G: tl.constexpr,
    LOG2_C: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Pass 2 (3D parallel over j=1..MAX_G-1): append blocks unique to row j into [g_start*C, (g_start+g_size)*C)."""
    chunk = tl.program_id(0)
    g = tl.program_id(1)
    j = tl.program_id(2) + 1
    g_size = tl.load(GROUP_SIZE + g)
    if j >= g_size:
        return
    if tl.load(GROUP_CONTIGUOUS + g) != 0:
        return
    g_start = tl.load(GROUP_START + g)
    nj = tl.load(ROW_NVALID + g_start + j)
    if chunk * CHUNK >= nj:
        return

    offs = chunk * CHUNK + tl.arange(0, CHUNK)
    is_new = offs < nj
    bj = tl.load(CANDIDATES + (g_start + j) * CAND_STRIDE + offs, mask=is_new, other=-1)

    # Check row 0 first (filters ~85-95% of blocks in one search).
    n0 = tl.load(ROW_NVALID + g_start)
    f0 = _v41_bsearch_sorted_masked(CANDIDATES + g_start * CAND_STRIDE, bj, is_new, n0, LOG2_C)
    is_new = is_new & (f0 < 0)
    if tl.sum(is_new.to(tl.int32)) == 0:
        return

    for k_prev in range(1, j):
        if tl.sum(is_new.to(tl.int32)) > 0:
            nk = tl.load(ROW_NVALID + g_start + k_prev)
            fk = _v41_bsearch_sorted_masked(CANDIDATES + (g_start + k_prev) * CAND_STRIDE, bj, is_new, nk, LOG2_C)
            is_new = is_new & (fk < 0)

    n_new = tl.sum(is_new.to(tl.int32))
    if n_new > 0:
        base_u = tl.atomic_add(UNION_LEN + g, n_new)
        local_rank = tl.cumsum(is_new.to(tl.int32)) - 1
        u_idx = g_start.to(tl.int64) * CAND_STRIDE + base_u.to(tl.int64) + local_rank.to(tl.int64)
        total_u_i64 = tl.full((), 0, tl.int64) + TOTAL_U_SLOTS
        src_row = tl.load(GROUP_PAGE_ROW + g)
        page_row = tl.load(PAGE_ROWS + src_row) if PAGE_ROWS is not None else src_row
        pj = tl.load(PAGES + page_row.to(tl.int64) * PAGE_STRIDE + (bj >> 3), mask=is_new, other=0)
        tl.store(UNION_BLOCKS + u_idx, bj, mask=is_new)
        tl.store(UNION_PAGES + u_idx, pj, mask=is_new)
        for kk in tl.static_range(0, MAX_G):
            if kk < j:
                tl.store(UNION_COL_MAP + kk * total_u_i64 + u_idx, tl.full((CHUNK,), -1, tl.int16), mask=is_new)
            elif kk == j:
                tl.store(UNION_COL_MAP + kk * total_u_i64 + u_idx, offs.to(tl.int16), mask=is_new)
            elif kk < g_size:
                nk = tl.load(ROW_NVALID + g_start + kk)
                ck = _v41_bsearch_sorted_masked(
                    CANDIDATES + (g_start + kk).to(tl.int64) * CAND_STRIDE, bj, is_new, nk, LOG2_C
                )
                tl.store(UNION_COL_MAP + kk * total_u_i64 + u_idx, ck.to(tl.int16), mask=is_new)


@triton.jit(do_not_specialize=["T"])
def _v41_scan_tile_offsets_kernel(
    GROUP_SIZE,
    UNION_LEN,
    TILE_OFFSETS,
    TOTAL_TILES,
    T,
    BLOCK_T: tl.constexpr,
    BLOCK_BLKS: tl.constexpr,
):
    """Chunked prefix-sum of active union tiles across groups in one vectorized CTA."""
    running = 0
    for base in range(0, T, BLOCK_T):
        offs = base + tl.arange(0, BLOCK_T)
        valid = offs < T
        g_size = tl.load(GROUP_SIZE + offs, mask=valid, other=0)
        u_len = tl.load(UNION_LEN + offs, mask=valid, other=0)
        n_tiles = tl.where(g_size > 0, tl.cdiv(u_len, BLOCK_BLKS), 0)
        excl = running + tl.cumsum(n_tiles, axis=0) - n_tiles
        running += tl.sum(n_tiles, axis=0)
        tl.store(TILE_OFFSETS + offs, excl, mask=valid)
    tl.store(TOTAL_TILES, running)


@triton.jit
def _v41_fill_union_tiles_kernel(
    GROUP_SIZE,
    UNION_LEN,
    TILE_OFFSETS,
    TILE_GROUP,
    TILE_U_OFF,
    BLOCK_BLKS: tl.constexpr,
):
    """Populate flat compacted 1D tile table (tile_group, tile_u_off) in parallel per group."""
    g = tl.program_id(0)
    if tl.load(GROUP_SIZE + g) <= 0:
        return
    u_len = tl.load(UNION_LEN + g)
    n_tiles = tl.cdiv(u_len, BLOCK_BLKS)
    base_t = tl.load(TILE_OFFSETS + g)
    for start in range(0, n_tiles, 256):
        t = start + tl.arange(0, 256)
        m = t < n_tiles
        tl.store(TILE_GROUP + base_t + t, g, mask=m)
        tl.store(TILE_U_OFF + base_t + t, t * BLOCK_BLKS, mask=m)


@triton.jit(do_not_specialize=["TOTAL_U_SLOTS"])
def _v41_union_kqt_wgmma_logits_kernel(
    Q,
    CACHE,
    WEIGHTS,
    GROUP_START,
    GROUP_SIZE,
    UNION_BLOCKS,
    UNION_PAGES,
    UNION_COL_MAP,
    UNION_LEN,
    TILE_GROUP,
    TILE_U_OFF,
    TOTAL_TILES,
    LENGTHS,
    LOGITS,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    CACHE_PAGE: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    TOTAL_U_SLOTS,
    CAND_STRIDE: tl.constexpr,
    CAND_WIDTH: tl.constexpr,
    MAX_G: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_BLKS: tl.constexpr,
):
    """Persistent Hopper SM90 K@Q^T WGMMA candidate-union scorer (4 resident CTAs/SM).

    Loops persistently over compacted union tiles [0, TOTAL_TILES) to eliminate empty-CTA
    launch overhead under static CUDA Graph grids. Loads K [BLOCK_N, 128] and FP32 scale
    ONCE per union tile, skips empty token pairs on Pass-2 unique tiles, scores active
    verify token pairs via Hopper K @ Q_pair^T WGMMA with zero-SMEM in-register head
    reduction, and writes ONLY mapped active columns into VerifyWorkspace.logits.
    """
    total = tl.load(TOTAL_TILES)
    grid_n = tl.num_programs(0)
    pid = tl.program_id(0)

    BLOCK_N: tl.constexpr = BLOCK_BLKS * 8
    d = tl.arange(0, 128)
    in_blk = tl.arange(0, BLOCK_N) % 8
    mh = tl.arange(0, 2 * BLOCK_H)
    pair_slot = mh // BLOCK_H
    h_idx = mh % BLOCK_H
    h_valid = h_idx < HEADS

    while pid < total:
        g = tl.load(TILE_GROUP + pid)
        blk_start = tl.load(TILE_U_OFF + pid)
        g_start = tl.load(GROUP_START + g)
        g_size = tl.load(GROUP_SIZE + g)
        u_len = tl.load(UNION_LEN + g)
        u_base = g_start.to(tl.int64) * CAND_STRIDE
        total_u_i64 = tl.full((), 0, tl.int64) + TOTAL_U_SLOTS

        blk_offs = blk_start + tl.arange(0, BLOCK_BLKS)
        in_u = blk_offs < u_len
        u_idx = u_base + blk_offs.to(tl.int64)
        blks = tl.load(UNION_BLOCKS + u_idx, in_u, -1)
        pgs = tl.load(UNION_PAGES + u_idx, in_u, 0).to(tl.int64)
        blocks_n = tl.reshape(tl.broadcast_to(blks[:, None], (BLOCK_BLKS, 8)), (BLOCK_N,))
        pages_n = tl.reshape(tl.broadcast_to(pgs[:, None], (BLOCK_BLKS, 8)), (BLOCK_N,))
        valid_key = blocks_n >= 0
        pos_n = blocks_n * 8 + in_blk
        within_page = pos_n % 64
        base = CACHE + pages_n * CACHE_PAGE

        # Load K [BLOCK_N, 128] (contiguous along d -> LDG.E.128) and FP32 scale ONCE.
        k = tl.load(
            (base[:, None] + within_page[:, None] * 128 + d[None, :]).to(tl.pointer_type(tl.float8e4nv)),
            valid_key[:, None],
            0.0,
        )
        scale = tl.load(
            (base + 64 * 128 + within_page * 4).to(tl.pointer_type(tl.float32)),
            valid_key,
            0.0,
        )

        for p_idx in tl.static_range(MAX_G // 2):
            j0 = p_idx * 2
            if j0 < g_size:
                has_second = (j0 + 1) < g_size
                c0 = tl.load(UNION_COL_MAP + j0 * total_u_i64 + u_idx, in_u, -1).to(tl.int32)
                c1 = tl.load(UNION_COL_MAP + (j0 + 1) * total_u_i64 + u_idx, in_u & has_second, -1).to(tl.int32)
                if (tl.max(c0, axis=0) >= 0) | (tl.max(c1, axis=0) >= 0):
                    r0 = g_start + j0
                    r1 = tl.where(has_second, r0 + 1, r0)
                    row_sel = tl.where(pair_slot == 0, r0, r1)
                    q_pair = tl.load(
                        Q + row_sel[:, None] * Q_ROW + h_idx[:, None] * Q_HEAD + d[None, :],
                        h_valid[:, None],
                        0.0,
                    )
                    w_pair = tl.load(WEIGHTS + row_sel * WEIGHT_ROW + h_idx, h_valid, 0.0)
                    dots = tl.maximum(tl.dot(k, tl.trans(q_pair)), 0.0) * w_pair[None, :]
                    sc_pair = tl.sum(tl.reshape(dots, (BLOCK_N, 2, BLOCK_H)), axis=2) * scale[:, None]
                    sc0, sc1 = tl.split(sc_pair)

                    c0_n = tl.reshape(tl.broadcast_to(c0[:, None], (BLOCK_BLKS, 8)), (BLOCK_N,))
                    len0 = tl.load(LENGTHS + r0)
                    out_col0 = c0_n * 8 + in_blk
                    tl.store(
                        LOGITS + r0.to(tl.int64) * CAND_WIDTH + out_col0,
                        tl.where(pos_n < len0, sc0, -float("inf")),
                        mask=(c0_n >= 0) & (out_col0 < CAND_WIDTH),
                    )

                    if has_second:
                        c1_n = tl.reshape(tl.broadcast_to(c1[:, None], (BLOCK_BLKS, 8)), (BLOCK_N,))
                        len1 = tl.load(LENGTHS + r1)
                        out_col1 = c1_n * 8 + in_blk
                        tl.store(
                            LOGITS + r1.to(tl.int64) * CAND_WIDTH + out_col1,
                            tl.where(pos_n < len1, sc1, -float("inf")),
                            mask=(c1_n >= 0) & (out_col1 < CAND_WIDTH),
                        )
        pid += grid_n


@triton.jit(do_not_specialize=["PAGE_ROW"])
def _candidate_indexer_logits_kqt_kernel(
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
):
    """Single-layer Hopper SM90 K@Q^T WGMMA candidate scorer (0-bit reference for VerifyWorkspace)."""
    row, tile = tl.program_id(0), tl.program_id(1)
    BLOCK_BLKS: tl.constexpr = BLOCK_N // 8
    col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    first = tl.load(CANDIDATES + row * CANDIDATE_ROW + tile * BLOCK_BLKS, tile * BLOCK_BLKS < CANDIDATE_ROW, -1)
    length = tl.load(LENGTHS + row)
    if (first >= 0) & (first * 8 < length):
        blk_offs = tile * BLOCK_BLKS + tl.arange(0, BLOCK_BLKS)
        blk = tl.load(CANDIDATES + row * CANDIDATE_ROW + blk_offs, blk_offs < CANDIDATE_ROW, -1)
        blk_valid = (blk >= 0) & (blk * 8 < length)
        page_row = tl.load(PAGE_ROWS + row) if PAGE_ROWS is not None else row
        pg = tl.load(PAGES + page_row * PAGE_ROW + (blk >> 3), blk_valid, 0).to(tl.int64)
        block = tl.reshape(tl.broadcast_to(blk[:, None], (BLOCK_BLKS, 8)), (BLOCK_N,))
        page = tl.reshape(tl.broadcast_to(pg[:, None], (BLOCK_BLKS, 8)), (BLOCK_N,))
        position = block * 8 + tl.arange(0, BLOCK_N) % 8
        valid = (block >= 0) & (position < length)
        base = CACHE + page * CACHE_PAGE
        d = tl.arange(0, 128)
        h = tl.arange(0, BLOCK_H)
        k = tl.load(
            (base[:, None] + (position % 64)[:, None] * 128 + d[None, :]).to(tl.pointer_type(tl.float8e4nv)),
            valid[:, None],
            0.0,
        )
        scale = tl.load(
            (base + 64 * 128 + (position % 64) * 4).to(tl.pointer_type(tl.float32)),
            valid,
            0.0,
        )
        q_t = tl.trans(tl.load(Q + row * Q_ROW + h[:, None] * Q_HEAD + d[None, :], h[:, None] < HEADS, 0.0))
        weights = tl.load(WEIGHTS + row * WEIGHT_ROW + h, h < HEADS, 0.0)
        scores = tl.sum(tl.maximum(tl.dot(k, q_t), 0.0) * weights[None, :], axis=1) * scale
        tl.store(
            LOGITS + row * CANDIDATE_ROW * 8 + col, tl.where(valid, scores, -float("inf")), col < CANDIDATE_ROW * 8
        )
    else:
        tl.store(LOGITS + row * CANDIDATE_ROW * 8 + col, -float("inf"), col < CANDIDATE_ROW * 8)


def candidate_indexer_logits_kqt(query, cache, weights, pages, candidates, lengths, *, page_rows=None, out=None):
    """Single-layer Hopper K@Q^T WGMMA candidate scorer (0-bit exact with VerifyWorkspace)."""
    assert query.shape[-1] == 128
    rows = query.shape[0]
    cand_width = candidates.shape[1] * 8
    logits = torch.empty((rows, cand_width), dtype=torch.float32, device=query.device) if out is None else out
    if rows == 0 or cand_width == 0:
        return logits
    block_n = 128 if rows >= 32 else 64
    _candidate_indexer_logits_kqt_kernel[(rows, triton.cdiv(cand_width, block_n))](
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
        num_warps=4,
        num_stages=1,
    )
    return logits


_SM_COUNT_CACHE: dict[int, int] = {}


def _get_device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def create_and_prepare_verify_workspace(
    candidates: torch.Tensor,
    valid_lengths: torch.Tensor,
    logits_page_table: torch.Tensor,
    topk: int,
    *,
    req_idx: torch.Tensor | None = None,
    hold_req_id: int = -1,
    page_rows: torch.Tensor | None = None,
    raw_topk: torch.Tensor | None = None,
    live_length_threshold: int | None = None,
    force_union: bool | None = None,
    is_prefill: bool = False,
    prefill_contig_keys: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> DeepseekV41VerifyWorkspace:
    """Allocate and prepare the 4-layer shared VerifyWorkspace once (at layer 24).

    For tiny batches (rows <= 12) or plain next_n=1 (req_idx is None), automatically uses
    the zero-prep direct Hopper K@Q^T WGMMA shared workspace (0-bit identical, avoids
    union-compaction launch overhead). Otherwise compacts the union of candidate blocks
    per same-request verify group, resolves physical K-cache slab pages once, initializes
    inactive -inf tails once, and builds the compacted 1D tile schedule for persistent
    Hopper 4-CTA/SM execution.
    """
    rows, cand_stride = candidates.shape
    device = candidates.device
    max_g = V41_VERIFY_MAX_GROUP_SIZE
    block_blks = 16
    cand_width = cand_stride * 8
    threshold = get_v41_indexer_live_threshold() if live_length_threshold is None else int(live_length_threshold)
    num_sms = _get_device_sm_count(device)
    # Prefill tokens have lower block overlap than DSpark verify; use zero-prep Q-hoisted
    # contiguous-K Hopper WGMMA (reusing L20 gathered keys) instead of union compaction.
    use_union = (
        ((not is_prefill) and (req_idx is not None) and (rows > 12)) if force_union is None else bool(force_union)
    )

    # On prefill (use_union=False), every consumer layer writes all columns directly; do NOT
    # pin a 256 MiB logits tensor across intervening MoE/MLA layers or LM-head. Decode keeps
    # one static shared workspace.logits buffer across L24/28/32/36 for CUDA Graph & -inf tails.
    logits = (
        torch.empty((0, 0), dtype=torch.float32, device=device)
        if (is_prefill and not use_union)
        else torch.empty((rows, cand_width), dtype=torch.float32, device=device)
    )
    if raw_topk is None or raw_topk.shape != (rows, topk):
        raw_topk = torch.empty((rows, topk), dtype=torch.int32, device=device)
    topk_lengths = torch.empty((rows,), dtype=torch.int32, device=device)

    if not use_union:
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
        empty_u8 = torch.empty((0,), dtype=torch.uint8, device=device)
        empty_i16 = torch.empty((0,), dtype=torch.int16, device=device)
        if rows > 0 and cand_stride > 0:
            block = 64
            _v41_direct_topk_lengths_kernel[(triton.cdiv(rows, block),)](
                valid_lengths,
                req_idx if req_idx is not None else valid_lengths,
                topk_lengths,
                rows,
                HOLD_REQ_ID=int(hold_req_id),
                HAS_REQ_IDX=req_idx is not None,
                CAND_WIDTH=cand_width,
                TOPK=topk,
                BLOCK=block,
                num_warps=2,
            )
        return DeepseekV41VerifyWorkspace(
            logits=logits,
            raw_topk=raw_topk,
            topk_lengths=topk_lengths,
            row_nvalid=empty_i32,
            row_contiguous=empty_u8,
            group_start=empty_i32,
            group_size=empty_i32,
            group_page_row=empty_i32,
            group_contiguous=empty_u8,
            union_blocks=empty_i32,
            union_pages=empty_i32,
            union_col_map=empty_i16,
            union_len=empty_i32,
            tile_offsets=empty_i32,
            tile_group=empty_i32,
            tile_u_off=empty_i32,
            total_tiles=empty_i32,
            cand_stride=cand_stride,
            block_blks=block_blks,
            max_group_size=max_g,
            live_length_threshold=threshold,
            use_union=False,
            num_sms=num_sms,
            candidates=candidates,
            logits_page_table=logits_page_table,
            page_rows=page_rows,
            prefill_contig_keys=prefill_contig_keys,
        )

    total_u_slots = max(1, rows * cand_stride)
    max_tiles = max(1, rows * triton.cdiv(cand_stride, block_blks) + rows)
    row_nvalid = torch.empty((rows,), dtype=torch.int32, device=device)
    row_contiguous = torch.empty((rows,), dtype=torch.uint8, device=device)
    group_start = torch.empty((rows,), dtype=torch.int32, device=device)
    group_size = torch.empty((rows,), dtype=torch.int32, device=device)
    group_page_row = torch.empty((rows,), dtype=torch.int32, device=device)
    group_contiguous = torch.empty((rows,), dtype=torch.uint8, device=device)
    union_blocks = torch.empty((total_u_slots,), dtype=torch.int32, device=device)
    union_pages = torch.empty((total_u_slots,), dtype=torch.int32, device=device)
    union_col_map = torch.empty((max_g, total_u_slots), dtype=torch.int16, device=device)
    union_len = torch.empty((rows,), dtype=torch.int32, device=device)
    tile_offsets = torch.empty((rows,), dtype=torch.int32, device=device)
    tile_group = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    tile_u_off = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    total_tiles = torch.empty((1,), dtype=torch.int32, device=device)

    ws = DeepseekV41VerifyWorkspace(
        logits=logits,
        raw_topk=raw_topk,
        topk_lengths=topk_lengths,
        row_nvalid=row_nvalid,
        row_contiguous=row_contiguous,
        group_start=group_start,
        group_size=group_size,
        group_page_row=group_page_row,
        group_contiguous=group_contiguous,
        union_blocks=union_blocks,
        union_pages=union_pages,
        union_col_map=union_col_map,
        union_len=union_len,
        tile_offsets=tile_offsets,
        tile_group=tile_group,
        tile_u_off=tile_u_off,
        total_tiles=total_tiles,
        cand_stride=cand_stride,
        block_blks=block_blks,
        max_group_size=max_g,
        live_length_threshold=threshold,
        use_union=True,
        num_sms=num_sms,
        candidates=candidates,
        logits_page_table=logits_page_table,
        page_rows=page_rows,
    )
    if rows == 0 or cand_stride == 0:
        total_tiles.zero_()
        return ws

    log2_c = max(1, int(cand_stride).bit_length())
    chunk = min(256, triton.next_power_of_2(max(16, cand_stride)))

    _v41_prepare_rows_and_tail_neginf_kernel[(rows,)](
        candidates,
        valid_lengths,
        req_idx if req_idx is not None else valid_lengths,
        row_nvalid,
        row_contiguous,
        topk_lengths,
        logits,
        HOLD_REQ_ID=int(hold_req_id),
        HAS_REQ_IDX=req_idx is not None,
        CAND_STRIDE=cand_stride,
        TOPK=topk,
        LOG2_C=log2_c,
        num_warps=4,
    )
    if rows <= 1024:
        _v41_build_verify_groups_fast_kernel[(1,)](
            req_idx if req_idx is not None else valid_lengths,
            valid_lengths,
            row_nvalid,
            row_contiguous,
            group_start,
            group_size,
            group_page_row,
            group_contiguous,
            union_len,
            rows,
            HOLD_REQ_ID=int(hold_req_id),
            HAS_REQ_IDX=req_idx is not None,
            MAX_G=max_g,
            BLOCK_T=1024,
            num_warps=4,
        )
    else:
        _v41_build_verify_groups_kernel[(1,)](
            req_idx if req_idx is not None else valid_lengths,
            valid_lengths,
            row_nvalid,
            row_contiguous,
            group_start,
            group_size,
            group_page_row,
            group_contiguous,
            union_len,
            T=rows,
            HOLD_REQ_ID=int(hold_req_id),
            HAS_REQ_IDX=req_idx is not None,
            MAX_G=max_g,
            LIVE_LEN_THRESHOLD=threshold,
            num_warps=1,
        )
    n_chunks = triton.cdiv(cand_stride, chunk)
    _v41_compact_union_pass1_kernel[(n_chunks, rows)](
        candidates,
        logits_page_table,
        page_rows,
        group_start,
        group_size,
        group_page_row,
        group_contiguous,
        row_nvalid,
        union_blocks,
        union_pages,
        union_col_map,
        union_len,
        logits_page_table.stride(0),
        TOTAL_U_SLOTS=total_u_slots,
        CAND_STRIDE=cand_stride,
        MAX_G=max_g,
        LOG2_C=log2_c,
        CHUNK=chunk,
        num_warps=4,
    )
    if req_idx is not None and max_g > 1:
        _v41_compact_union_pass2_3d_kernel[(n_chunks, rows, max_g - 1)](
            candidates,
            logits_page_table,
            page_rows,
            group_start,
            group_size,
            group_page_row,
            group_contiguous,
            row_nvalid,
            union_blocks,
            union_pages,
            union_col_map,
            union_len,
            logits_page_table.stride(0),
            TOTAL_U_SLOTS=total_u_slots,
            CAND_STRIDE=cand_stride,
            MAX_G=max_g,
            LOG2_C=log2_c,
            CHUNK=chunk,
            num_warps=4,
        )
    _v41_scan_tile_offsets_kernel[(1,)](
        group_size,
        union_len,
        tile_offsets,
        total_tiles,
        rows,
        BLOCK_T=1024,
        BLOCK_BLKS=block_blks,
        num_warps=4,
    )
    _v41_fill_union_tiles_kernel[(rows,)](
        group_size,
        union_len,
        tile_offsets,
        tile_group,
        tile_u_off,
        BLOCK_BLKS=block_blks,
        num_warps=4,
    )
    return ws


def candidate_indexer_logits_workspace(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    workspace: DeepseekV41VerifyWorkspace,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Score compacted union candidate blocks into workspace.logits (active columns only)."""
    assert query.shape[-1] == 128
    rows = query.shape[0]
    if rows == 0 or workspace.cand_stride == 0:
        if workspace.logits.numel() == 0:
            return torch.empty((rows, workspace.cand_stride * 8), dtype=torch.float32, device=query.device)
        return workspace.logits
    if not workspace.use_union:
        out_logits = workspace.logits if workspace.logits.numel() > 0 else None
        if workspace.prefill_contig_keys is not None:
            keys_fp8, key_scales, key_starts = workspace.prefill_contig_keys
            return prefill_candidate_indexer_logits_contig(
                query,
                keys_fp8,
                key_scales,
                weights,
                key_starts,
                workspace.candidates,
                lengths,
                out=out_logits,
            )
        return candidate_indexer_logits_kqt(
            query,
            cache,
            weights,
            workspace.logits_page_table,
            workspace.candidates,
            lengths,
            page_rows=workspace.page_rows,
            out=out_logits,
        )
    # Persistent 4-CTA/SM grid matches Hopper SM90 exact residency at maxnreg=128, num_warps=4
    # (16384 regs/CTA * 4 = 65536 regs/SM), eliminating empty-CTA launch waste under CUDA Graph.
    grid_n = min(workspace.tile_group.shape[0], workspace.num_sms * 4)
    block_h = max(16, triton.next_power_of_2(query.shape[1]))
    _v41_union_kqt_wgmma_logits_kernel[(grid_n,)](
        query,
        cache,
        weights,
        workspace.group_start,
        workspace.group_size,
        workspace.union_blocks,
        workspace.union_pages,
        workspace.union_col_map,
        workspace.union_len,
        workspace.tile_group,
        workspace.tile_u_off,
        workspace.total_tiles,
        lengths,
        workspace.logits,
        Q_ROW=query.stride(0),
        Q_HEAD=query.stride(1),
        CACHE_PAGE=cache.stride(0),
        WEIGHT_ROW=weights.stride(0),
        TOTAL_U_SLOTS=workspace.union_blocks.shape[0],
        CAND_STRIDE=workspace.cand_stride,
        CAND_WIDTH=workspace.cand_stride * 8,
        MAX_G=workspace.max_group_size,
        HEADS=query.shape[1],
        BLOCK_H=block_h,
        BLOCK_BLKS=workspace.block_blks,
        num_warps=4,
        num_stages=1,
        maxnreg=128,
    )
    return workspace.logits


# ---------------------------------------------------------------------------
# Hopper (SM90) Dense DeepGEMM next_n=2 Verify Pairing (Layers 2, 8, 14, 20)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["NUM_PAIRS"])
def _v41_build_dense_pair2_plan_kernel(
    REQ_IDX,
    VALID_LENGTHS,
    PAIR_CTX,
    IS_SPLIT,
    NUM_PAIRS,
    HOLD_REQ_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Pair adjacent same-request tokens (2p, 2p+1) for SM90 DeepGEMM next_n=2.

    Every pair writes >= 1 into PAIR_CTX (required by DeepGEMM SM90 TMA Q prefetch).
    When req[2p] == req[2p+1] and len[2p+1] >= len[2p] > 0, both tokens share pages[2p+1]
    and are scored with 0-bit diff in Pass 1 (next_n=2). On rare dynamic-verify odd
    boundaries (req[2p] != req[2p+1]), Pass 1 scores 2p+1 using pages[2p+1] and marks
    2p in IS_SPLIT for the zero-extra-memory split-row kernel.
    """
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid_p = p < NUM_PAIRS
    r0 = tl.load(REQ_IDX + 2 * p, mask=valid_p, other=HOLD_REQ_ID)
    r1 = tl.load(REQ_IDX + 2 * p + 1, mask=valid_p, other=HOLD_REQ_ID)
    l0 = tl.load(VALID_LENGTHS + 2 * p, mask=valid_p, other=0)
    l1 = tl.load(VALID_LENGTHS + 2 * p + 1, mask=valid_p, other=0)

    is_pair = (r0 != HOLD_REQ_ID) & (r0 == r1) & (l0 > 0) & (l1 >= l0)
    c0 = tl.where(is_pair, l0, tl.maximum(l1, 1))
    c1 = tl.where(is_pair, l1, tl.maximum(l1, 1))
    tl.store(PAIR_CTX + 2 * p, c0, mask=valid_p)
    tl.store(PAIR_CTX + 2 * p + 1, c1, mask=valid_p)
    split0 = (~is_pair) & (r0 != HOLD_REQ_ID) & (l0 > 0)
    tl.store(IS_SPLIT + p, split0.to(tl.uint8), mask=valid_p)


@triton.jit(do_not_specialize=["PAGE_ROW", "LOGIT_STRIDE", "CAPACITY"])
def _v41_dense_split_row_kqt_kernel(
    Q,
    CACHE,
    WEIGHTS,
    PAGES,
    VALID_LENGTHS,
    IS_SPLIT,
    LOGITS,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    CACHE_PAGE: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    PAGE_ROW,
    LOGIT_STRIDE,
    CAPACITY,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Score only the rare odd-boundary row 2p when IS_SPLIT[p] != 0 (exits in 1 load otherwise)."""
    p = tl.program_id(0)
    if tl.load(IS_SPLIT + p) == 0:
        return
    row = 2 * p
    length = tl.minimum(tl.load(VALID_LENGTHS + row), CAPACITY)
    tile = tl.program_id(1)
    stride_t = tl.num_programs(1)
    if tile * BLOCK_N >= length:
        return

    d = tl.arange(0, 128)
    h = tl.arange(0, BLOCK_H)
    q_t = tl.trans(tl.load(Q + row * Q_ROW + h[:, None] * Q_HEAD + d[None, :], h[:, None] < HEADS, 0.0))
    weights = tl.load(WEIGHTS + row * WEIGHT_ROW + h, h < HEADS, 0.0)
    while tile * BLOCK_N < length:
        col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        valid = col < length
        page = tl.load(PAGES + row * PAGE_ROW + (col // 64), valid, 0).to(tl.int64)
        base = CACHE + page * CACHE_PAGE
        k = tl.load(
            (base[:, None] + (col % 64)[:, None] * 128 + d[None, :]).to(tl.pointer_type(tl.float8e4nv)),
            valid[:, None],
            0.0,
        )
        scale = tl.load(
            (base + 64 * 128 + (col % 64) * 4).to(tl.pointer_type(tl.float32)),
            valid,
            0.0,
        )
        scores = tl.sum(tl.maximum(tl.dot(k, q_t), 0.0) * weights[None, :], axis=1) * scale
        tl.store(LOGITS + row * LOGIT_STRIDE + col, scores, mask=valid)
        tile += stride_t


def build_dense_pair2_plan(req_idx: torch.Tensor, valid_lengths: torch.Tensor, hold_req_id: int):
    """Build (pair_ctx [T//2, 2], is_split [T//2]) on GPU for SM90 DeepGEMM next_n=2."""
    rows = valid_lengths.shape[0]
    assert rows >= 2 and rows % 2 == 0
    num_pairs = rows // 2
    pair_ctx = torch.empty((num_pairs, 2), dtype=torch.int32, device=valid_lengths.device)
    is_split = torch.empty((num_pairs,), dtype=torch.uint8, device=valid_lengths.device)
    block = 64
    _v41_build_dense_pair2_plan_kernel[(triton.cdiv(num_pairs, block),)](
        req_idx,
        valid_lengths,
        pair_ctx,
        is_split,
        num_pairs,
        HOLD_REQ_ID=int(hold_req_id),
        BLOCK=block,
        num_warps=2,
    )
    return pair_ctx, is_split


def dense_pair2_paged_mqa_logits(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    logits_page_table: torch.Tensor,
    valid_lengths: torch.Tensor,
    pair_ctx: torch.Tensor,
    is_split: torch.Tensor,
    pair_scheduler: torch.Tensor,
    capacity: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SM90 DeepGEMM next_n=2 paged MQA logits + zero-VRAM split-row patch."""
    import deep_gemm

    rows = query.shape[0]
    num_pairs = rows // 2
    pair_pages = logits_page_table[1::2]
    kwargs = {"out": out} if out is not None else {}
    logits = deep_gemm.fp8_paged_mqa_logits(
        query.view(num_pairs, 2, query.shape[1], query.shape[2]),
        cache,
        weights,
        pair_ctx,
        pair_pages,
        pair_scheduler,
        capacity,
        False,
        **kwargs,
    )
    block_n = 128
    _v41_dense_split_row_kqt_kernel[(num_pairs, min(triton.cdiv(capacity, block_n), 16))](
        query,
        cache,
        weights,
        logits_page_table,
        valid_lengths,
        is_split,
        logits,
        Q_ROW=query.stride(0),
        Q_HEAD=query.stride(1),
        CACHE_PAGE=cache.stride(0),
        WEIGHT_ROW=weights.stride(0),
        PAGE_ROW=logits_page_table.stride(0),
        LOGIT_STRIDE=logits.stride(0),
        CAPACITY=capacity,
        HEADS=query.shape[1],
        BLOCK_H=max(16, triton.next_power_of_2(query.shape[1])),
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=1,
    )
    return logits


# ---------------------------------------------------------------------------
# Hopper (SM90) 4K Chunked Prefill Indexer Optimizations
#   1. Q-hoisted Contiguous-K K@Q^T WGMMA (L24/28/32/36 reusing L20 gathered keys)
#   2. Exact Layer-20 Top-512 via already-selected candidate blocks (<=16K keys)
#   3. Exact 2-Stage Block-Max (GRP=16) Dense Top-512 (L2/8/14 at >=128K, avoids >131K cliff)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["NUM_ROWS"])
def _v41_prefill_contig_cand_kqt_kernel(
    Q,
    KEYS_FP8,
    KEY_SCALES,
    WEIGHTS,
    KEY_STARTS,
    CANDIDATES,
    LENGTHS,
    LOGITS,
    NUM_ROWS,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    CAND_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
):
    """Q-hoisted Contiguous-K Hopper K@Q^T WGMMA scorer for prefill L24/28/32/36 (0-bit exact).

    Reads contiguous L2-resident gathered keys_fp8/key_scales cached from Layer 20 (zero page
    table loads, zero hybrid-MLA stride thrashing), hoists Q_t/weights once across TILES_PER_CTA
    tiles, and pins K in L2 (evict_last) while streaming logits writes (evict_first).
    """
    row = tl.program_id(0)
    if row >= NUM_ROWS:
        return
    tile_group = tl.program_id(1)
    BLOCK_BLKS: tl.constexpr = BLOCK_N // 8
    CAND_WIDTH: tl.constexpr = CAND_STRIDE * 8
    total_tiles: tl.constexpr = (CAND_WIDTH + BLOCK_N - 1) // BLOCK_N
    t_start = tile_group * TILES_PER_CTA
    t_end = tl.minimum(t_start + TILES_PER_CTA, total_tiles)

    length = tl.load(LENGTHS + row)
    k_start = tl.load(KEY_STARTS + row).to(tl.int64)
    row_i64 = row.to(tl.int64)

    first_blk = tl.load(
        CANDIDATES + row_i64 * CAND_STRIDE + t_start * BLOCK_BLKS,
        t_start * BLOCK_BLKS < CAND_STRIDE,
        -1,
    )
    if (first_blk < 0) | (first_blk * 8 >= length):
        for t in range(t_start, t_end):
            col = t * BLOCK_N + tl.arange(0, BLOCK_N)
            tl.store(
                LOGITS + row_i64 * CAND_WIDTH + col, -float("inf"), col < CAND_WIDTH, eviction_policy="evict_first"
            )
        return

    d = tl.arange(0, 128)
    h = tl.arange(0, BLOCK_H)
    q_t = tl.trans(tl.load(Q + row_i64 * Q_ROW + h[:, None] * Q_HEAD + d[None, :], h[:, None] < HEADS, 0.0))
    w = tl.load(WEIGHTS + row_i64 * WEIGHT_ROW + h, h < HEADS, 0.0)
    in_blk = tl.arange(0, BLOCK_N) % 8

    for t in range(t_start, t_end):
        col = t * BLOCK_N + tl.arange(0, BLOCK_N)
        blk_offs = t * BLOCK_BLKS + tl.arange(0, BLOCK_BLKS)
        first_t = tl.load(CANDIDATES + row_i64 * CAND_STRIDE + t * BLOCK_BLKS, t * BLOCK_BLKS < CAND_STRIDE, -1)
        if (first_t >= 0) & (first_t * 8 < length):
            blk = tl.load(CANDIDATES + row_i64 * CAND_STRIDE + blk_offs, blk_offs < CAND_STRIDE, -1)
            block = tl.reshape(tl.broadcast_to(blk[:, None], (BLOCK_BLKS, 8)), (BLOCK_N,))
            pos = block * 8 + in_blk
            valid = (block >= 0) & (pos < length)
            k_idx = k_start + tl.where(valid, pos.to(tl.int64), 0)
            k = tl.load(
                KEYS_FP8 + k_idx[:, None] * 128 + d[None, :],
                valid[:, None],
                0.0,
                eviction_policy="evict_last",
            )
            sc = tl.load(KEY_SCALES + k_idx, valid, 0.0, eviction_policy="evict_last")
            scores = tl.sum(tl.maximum(tl.dot(k, q_t), 0.0) * w[None, :], axis=1) * sc
            tl.store(
                LOGITS + row_i64 * CAND_WIDTH + col,
                tl.where(valid, scores, -float("inf")),
                col < CAND_WIDTH,
                eviction_policy="evict_first",
            )
        else:
            tl.store(
                LOGITS + row_i64 * CAND_WIDTH + col, -float("inf"), col < CAND_WIDTH, eviction_policy="evict_first"
            )


def prefill_candidate_indexer_logits_contig(
    query: torch.Tensor,
    keys_fp8: torch.Tensor,
    key_scales: torch.Tensor,
    weights: torch.Tensor,
    key_starts: torch.Tensor,
    candidates: torch.Tensor,
    lengths: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score candidate blocks directly from contiguous gathered keys (0-bit exact with paged K@Q^T)."""
    assert query.shape[-1] == 128 and keys_fp8.stride(1) == 1 and keys_fp8.stride(0) == 128
    rows = query.shape[0]
    cand_stride = candidates.stride(0)
    cand_width = candidates.shape[1] * 8
    logits = torch.empty((rows, cand_width), dtype=torch.float32, device=query.device) if out is None else out
    if rows == 0 or cand_width == 0:
        return logits
    block_n = 64
    tiles_per_cta = 16
    total_tiles = triton.cdiv(cand_width, block_n)
    grid = (rows, triton.cdiv(total_tiles, tiles_per_cta))
    _v41_prefill_contig_cand_kqt_kernel[grid](
        query,
        keys_fp8,
        key_scales,
        weights,
        key_starts,
        candidates,
        lengths,
        logits,
        rows,
        Q_ROW=query.stride(0),
        Q_HEAD=query.stride(1),
        WEIGHT_ROW=weights.stride(0),
        CAND_STRIDE=cand_stride,
        HEADS=query.shape[1],
        BLOCK_H=max(16, triton.next_power_of_2(query.shape[1])),
        BLOCK_N=block_n,
        TILES_PER_CTA=tiles_per_cta,
        num_warps=4,
        num_stages=2,
    )
    return logits


@triton.jit(do_not_specialize=["NUM_ROWS", "LOGIT_STRIDE"])
def _v41_gather_cand_logits_kernel(
    DENSE_LOGITS,
    CANDIDATES,
    LENGTHS,
    OUT_LOGITS,
    NUM_ROWS,
    LOGIT_STRIDE,
    CAND_STRIDE: tl.constexpr,
    BLOCK_BLKS: tl.constexpr,
):
    """Gather candidate-block logits [rows, CAND_STRIDE*8] from dense logits [rows, cap]."""
    row = tl.program_id(0)
    if row >= NUM_ROWS:
        return
    tile = tl.program_id(1)
    BLOCK_N: tl.constexpr = BLOCK_BLKS * 8
    row_i64 = row.to(tl.int64)
    length = tl.load(LENGTHS + row)
    blk_offs = tile * BLOCK_BLKS + tl.arange(0, BLOCK_BLKS)
    blk = tl.load(CANDIDATES + row_i64 * CAND_STRIDE + blk_offs, blk_offs < CAND_STRIDE, -1)
    block = tl.reshape(tl.broadcast_to(blk[:, None], (BLOCK_BLKS, 8)), (BLOCK_N,))
    pos = block * 8 + tl.arange(0, BLOCK_N) % 8
    valid = (block >= 0) & (pos < length)
    val = tl.load(DENSE_LOGITS + row_i64 * LOGIT_STRIDE + pos, valid, -float("inf"))
    out_col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(OUT_LOGITS + row_i64 * (CAND_STRIDE * 8) + out_col, val, out_col < CAND_STRIDE * 8)


def select_indexer_topk_via_candidates(
    dense_logits: torch.Tensor,
    lengths: torch.Tensor,
    candidate_blocks: torch.Tensor,
    pages: torch.Tensor,
    slots: torch.Tensor,
    selected_lengths: torch.Tensor,
    *,
    page_rows: torch.Tensor | None = None,
    raw_out: torch.Tensor | None = None,
    cand_logits_buf: torch.Tensor | None = None,
):
    """Exact Layer-20 top-K selection reusing already-selected top-2048 candidate blocks.

    Mathematically guaranteed exact when candidate_blocks.shape[1] > topk (2048 > 512):
    every global top-K key must reside in one of the top-K max-pooled blocks (even with ties
    and the forced +inf tail block). Shrinks vllm top_k width from 128K-1M down to 16,384.
    """
    rows = dense_logits.shape[0]
    cand_stride = candidate_blocks.shape[1]
    cand_width = cand_stride * 8
    topk = slots.shape[1]
    if cand_logits_buf is None or cand_logits_buf.shape[0] < rows or cand_logits_buf.shape[1] != cand_width:
        cand_logits = torch.empty((rows, cand_width), dtype=torch.float32, device=dense_logits.device)
    else:
        cand_logits = cand_logits_buf[:rows]
    if rows > 0:
        block_blks = 32
        _v41_gather_cand_logits_kernel[(rows, triton.cdiv(cand_stride, block_blks))](
            dense_logits,
            candidate_blocks,
            lengths,
            cand_logits,
            rows,
            dense_logits.stride(0),
            CAND_STRIDE=cand_stride,
            BLOCK_BLKS=block_blks,
            num_warps=4,
        )
    clens = lengths.clamp_max(cand_width)
    topk_lens = torch.where(clens > topk, clens, 0)
    select_indexer_topk(
        cand_logits,
        lengths,
        pages,
        slots,
        selected_lengths,
        candidate_blocks=candidate_blocks,
        page_rows=page_rows,
        raw_out=raw_out,
        topk_lengths=topk_lens,
        candidate_block_size=8,
    )
    return cand_logits


@triton.jit(do_not_specialize=["NUM_ROWS", "STRIDE", "WIDTH"])
def _v41_dense_blockmax_kernel(
    LOGITS,
    LENGTHS,
    OUT,
    BLK_LENS,
    NUM_ROWS,
    STRIDE,
    WIDTH,
    TOPK: tl.constexpr,
    GRP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Stage 1 of exact 2-stage dense top-K: persistent coalesced max-pool over GRP-key blocks."""
    row = tl.program_id(0)
    if row >= NUM_ROWS:
        return
    tile = tl.program_id(1)
    stride_t = tl.num_programs(1)
    row_i64 = row.to(tl.int64)
    length = tl.load(LENGTHS + row)
    blk_len = tl.cdiv(length, GRP)
    needs = blk_len > TOPK
    if tile == 0:
        tl.store(BLK_LENS + row, tl.where(needs, blk_len, 0))
    if not needs:
        return
    while tile * BLOCK < blk_len:
        blk = tile * BLOCK + tl.arange(0, BLOCK)
        col = blk[:, None] * GRP + tl.arange(0, GRP)[None, :]
        val = tl.load(LOGITS + row_i64 * STRIDE + col, col < length, -float("inf"))
        tl.store(OUT + row_i64 * WIDTH + blk, tl.max(val, 1), (blk < WIDTH) & (blk < blk_len))
        tile += stride_t


@triton.jit(do_not_specialize=["NUM_ROWS"])
def _v41_sort_dedup_top_blocks_kernel(
    TOP_BLKS,
    LENGTHS,
    SUB_TOPK_LENS,
    NUM_ROWS,
    TOPK: tl.constexpr,
    GRP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sort & deduplicate Stage-1 winning block indices (and directly populate short <= TOPK*GRP rows)."""
    row = tl.program_id(0)
    if row >= NUM_ROWS:
        return
    col = tl.arange(0, BLOCK)
    length = tl.load(LENGTHS + row)
    blk_len = tl.cdiv(length, GRP)
    row_i64 = row.to(tl.int64)
    if blk_len <= TOPK:
        tl.store(TOP_BLKS + row_i64 * TOPK + col, tl.where(col < blk_len, col, -1), col < TOPK)
        tl.store(SUB_TOPK_LENS + row, tl.where(length > TOPK, length, 0))
    else:
        idx = tl.load(TOP_BLKS + row_i64 * TOPK + col, col < TOPK, -1)
        valid = (idx >= 0) & (idx < blk_len)
        idx = tl.sort(tl.where(valid, idx, 2147483647))
        prev = tl.gather(idx, tl.maximum(col - 1, 0), axis=0)
        valid = (idx != 2147483647) & ((col == 0) | (idx != prev))
        rank = tl.cumsum(valid.to(tl.int32)) - 1
        count = tl.sum(valid.to(tl.int32))
        tl.store(TOP_BLKS + row_i64 * TOPK + col, -1, (col < TOPK) & (col >= count))
        tl.store(TOP_BLKS + row_i64 * TOPK + rank, idx, valid)
        tl.store(SUB_TOPK_LENS + row, TOPK * GRP)


@triton.jit(do_not_specialize=["NUM_ROWS", "STRIDE"])
def _v41_gather_top_blocks_kernel(
    LOGITS,
    TOP_BLKS,
    LENGTHS,
    OUT,
    NUM_ROWS,
    STRIDE,
    TOPK: tl.constexpr,
    GRP: tl.constexpr,
    BLOCK_BLKS: tl.constexpr,
):
    """Gather <= TOPK*GRP keys from sorted Stage-1 winning blocks."""
    row = tl.program_id(0)
    if row >= NUM_ROWS:
        return
    tile = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    length = tl.load(LENGTHS + row)
    blk_offs = tile * BLOCK_BLKS + tl.arange(0, BLOCK_BLKS)
    blk = tl.load(TOP_BLKS + row_i64 * TOPK + blk_offs, blk_offs < TOPK, -1)
    pos = blk[:, None] * GRP + tl.arange(0, GRP)[None, :]
    valid = (blk[:, None] >= 0) & (pos < length)
    val = tl.load(LOGITS + row_i64 * STRIDE + pos, valid, -float("inf"))
    out_col = blk_offs[:, None] * GRP + tl.arange(0, GRP)[None, :]
    tl.store(OUT + row_i64 * (TOPK * GRP) + out_col, val, blk_offs[:, None] < TOPK)


def select_indexer_topk_dense_2stage(
    dense_logits: torch.Tensor,
    lengths: torch.Tensor,
    pages: torch.Tensor,
    slots: torch.Tensor,
    selected_lengths: torch.Tensor,
    *,
    page_rows: torch.Tensor | None = None,
    raw_out: torch.Tensor | None = None,
    group_size: int = 16,
    precomputed_block_max: torch.Tensor | None = None,
    precomputed_block_lens: torch.Tensor | None = None,
):
    """Exact 2-stage block-max top-K for wide dense logits (>= 128K).

    Guaranteed mathematically exact even under arbitrary ties: the top-K blocks of
    block_max contain a complete global top-K multiset. Avoids vllm top_k_per_row_decode's
    >131,072 stride cliff (2.5x faster at 256K, up to 4x+ on tie-heavy ReLU logits, safe up to 1M).
    """
    from lightllm.utils.vllm_utils import vllm_ops

    rows, capacity = dense_logits.shape
    topk = slots.shape[1]
    device = dense_logits.device
    if rows == 0:
        return
    blk_width = triton.cdiv(capacity, group_size)
    top_blks = torch.empty((rows, topk), dtype=torch.int32, device=device)
    sub_topk_lens = torch.empty((rows,), dtype=torch.int32, device=device)
    sub_logits = torch.empty((rows, topk * group_size), dtype=torch.float32, device=device)

    if precomputed_block_max is not None and precomputed_block_lens is not None:
        bmax = precomputed_block_max
        blk_lens = precomputed_block_lens
    else:
        bmax = torch.empty((rows, blk_width), dtype=torch.float32, device=device)
        blk_lens = torch.empty((rows,), dtype=torch.int32, device=device)
        grid_t = min(triton.cdiv(blk_width, 64), 8)
        _v41_dense_blockmax_kernel[(rows, grid_t)](
            dense_logits,
            lengths,
            bmax,
            blk_lens,
            rows,
            dense_logits.stride(0),
            blk_width,
            TOPK=topk,
            GRP=group_size,
            BLOCK=64,
            num_warps=4,
        )
    vllm_ops.top_k_per_row_decode(
        bmax,
        1,
        blk_lens,
        top_blks,
        rows,
        bmax.stride(0),
        1,
        topk,
    )
    _v41_sort_dedup_top_blocks_kernel[(rows,)](
        top_blks,
        lengths,
        sub_topk_lens,
        rows,
        TOPK=topk,
        GRP=group_size,
        BLOCK=triton.next_power_of_2(topk),
        num_warps=4,
    )
    block_blks = 16
    _v41_gather_top_blocks_kernel[(rows, triton.cdiv(topk, block_blks))](
        dense_logits,
        top_blks,
        lengths,
        sub_logits,
        rows,
        dense_logits.stride(0),
        TOPK=topk,
        GRP=group_size,
        BLOCK_BLKS=block_blks,
        num_warps=4,
    )
    select_indexer_topk(
        sub_logits,
        lengths,
        pages,
        slots,
        selected_lengths,
        candidate_blocks=top_blks,
        page_rows=page_rows,
        raw_out=raw_out,
        topk_lengths=sub_topk_lens,
        candidate_block_size=group_size,
    )


# ---------------------------------------------------------------------------
# Hopper (SM90) Dynamic-Grouped Dense K@Q^T WGMMA + Fused Block-Max (Decode L2/8/14/20)
#   Eliminates odd-m_g split-row 2nd pass, loads K-cache 1x per request across m_g=1..6,
#   uses persistent 4-CTA/SM grid over live tiles only (0 empty CTAs in 1M CUDA Graph),
#   and fuses GRP=16 (L2/8/14) & GRP=8+inf_tail (L20) block-max directly in registers.
# ---------------------------------------------------------------------------


def use_v41_indexer_dense_grouped() -> bool:
    if not use_v41_indexer_workspace():
        return False
    return os.getenv("LIGHTLLM_DSV41_INDEXER_DENSE_GROUPED", "1").upper() not in ("0", "FALSE", "OFF")


@dataclasses.dataclass
class DeepseekV41DenseGroupPlan:
    group_start: torch.Tensor
    group_size: torch.Tensor
    group_rep_row: torch.Tensor
    group_max_len: torch.Tensor
    group_tile_offsets: torch.Tensor
    num_groups: torch.Tensor
    total_tiles: torch.Tensor
    bmax8_topk_lens: torch.Tensor
    bmax16_topk_lens: torch.Tensor
    num_sms: int
    max_group_size: int = V41_VERIFY_MAX_GROUP_SIZE


@triton.jit
def _v41_seg_run_combine(a_val, a_flag, b_val, b_flag):
    return tl.where(b_flag != 0, b_val, a_val + b_val), a_flag | b_flag


@triton.jit(do_not_specialize=["T", "CAPACITY"])
def _v41_build_dense_groups_and_tiles_kernel(
    REQ_IDX,
    VALID_LENGTHS,
    GROUP_START,
    GROUP_SIZE,
    GROUP_REP_ROW,
    GROUP_MAX_LEN,
    GROUP_TILE_OFFSETS,
    NUM_GROUPS,
    TOTAL_TILES,
    BMAX8_LENS,
    BMAX16_LENS,
    T,
    CAPACITY,
    HOLD_REQ_ID: tl.constexpr,
    MAX_G: tl.constexpr,
    TOPK_CANDS: tl.constexpr,
    TOPK_DENSE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Single-CTA O(log T) dynamic verify group + live tile schedule + block-max topk_lengths builder."""
    offs = tl.arange(0, BLOCK_T)
    valid = offs < T
    req = tl.load(REQ_IDX + offs, valid, HOLD_REQ_ID)
    l_raw = tl.load(VALID_LENGTHS + offs, valid, 0)
    l_clamped = tl.where(valid & (req != HOLD_REQ_ID) & (l_raw > 0), tl.minimum(l_raw, CAPACITY), 0)

    bl8 = tl.cdiv(l_clamped, 8)
    tl.store(BMAX8_LENS + offs, tl.where(bl8 > TOPK_CANDS, bl8, 0), valid)
    bl16 = tl.cdiv(l_clamped, 16)
    tl.store(BMAX16_LENS + offs, tl.where(bl16 > TOPK_DENSE, bl16, 0), valid)

    active = l_clamped > 0
    prev_valid = (offs > 0) & valid
    prev_req = tl.load(REQ_IDX + offs - 1, prev_valid, HOLD_REQ_ID)
    prev_l_raw = tl.load(VALID_LENGTHS + offs - 1, prev_valid, 0)
    prev_l = tl.where(prev_valid & (prev_req != HOLD_REQ_ID) & (prev_l_raw > 0), tl.minimum(prev_l_raw, CAPACITY), 0)
    # Require non-decreasing length within a group so the last token always owns the superset page table.
    same_prev = active & (prev_l > 0) & (req == prev_req) & (l_clamped >= prev_l)
    seg_start = (~same_prev).to(tl.int32)
    ones = tl.where(active, 1, 0)
    run_pos, _ = tl.associative_scan((ones, seg_start), axis=0, combine_fn=_v41_seg_run_combine)

    is_g_start = active & ((~same_prev) | (((run_pos - 1) % MAX_G) == 0))
    g_idx = tl.cumsum(is_g_start.to(tl.int32), axis=0) - 1
    ng = tl.sum(is_g_start.to(tl.int32), axis=0)
    tl.store(NUM_GROUPS, ng)
    tl.store(GROUP_START + g_idx, offs, is_g_start)

    next_valid = (offs + 1) < T
    next_req = tl.load(REQ_IDX + offs + 1, next_valid, HOLD_REQ_ID)
    next_l_raw = tl.load(VALID_LENGTHS + offs + 1, next_valid, 0)
    next_l = tl.where(next_valid & (next_req != HOLD_REQ_ID) & (next_l_raw > 0), tl.minimum(next_l_raw, CAPACITY), 0)
    same_next = active & (next_l > 0) & (next_req == req) & (next_l >= l_clamped)
    is_g_end = active & ((~same_next) | ((run_pos % MAX_G) == 0))
    g_sz = ((run_pos - 1) % MAX_G) + 1

    tl.store(GROUP_SIZE + g_idx, g_sz, is_g_end)
    tl.store(GROUP_REP_ROW + g_idx, offs, is_g_end)
    tl.store(GROUP_MAX_LEN + g_idx, l_clamped, is_g_end)

    tiles_at_end = tl.where(is_g_end, tl.cdiv(l_clamped, 128), 0)
    pref_tiles = tl.cumsum(tiles_at_end, axis=0)
    tl.store(GROUP_TILE_OFFSETS + g_idx, pref_tiles - tiles_at_end, is_g_end)
    tot = tl.sum(tiles_at_end, axis=0)
    tl.store(GROUP_TILE_OFFSETS + ng, tot)
    tl.store(TOTAL_TILES, tot)


@triton.jit(do_not_specialize=["PAGE_ROW", "LOGIT_STRIDE", "SCORE_STRIDE", "CAPACITY", "SCORE_WIDTH"])
def _v41_dense_grouped_kqt_wgmma_kernel(
    Q,
    CACHE,
    WEIGHTS,
    PAGES,
    PAGE_ROWS,
    VALID_LENGTHS,
    GROUP_START,
    GROUP_SIZE,
    GROUP_REP_ROW,
    GROUP_MAX_LEN,
    GROUP_TILE_OFFSETS,
    NUM_GROUPS,
    TOTAL_TILES,
    LOGITS,
    BLOCK_SCORES,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    CACHE_PAGE: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    PAGE_ROW,
    LOGIT_STRIDE,
    SCORE_STRIDE,
    CAPACITY,
    SCORE_WIDTH,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MAX_G: tl.constexpr,
    BMAX_MODE: tl.constexpr,  # 0=logits only, 1=L20 GRP8+inf_tail, 2=L2/8/14 GRP16
    HAS_PAGE_ROWS: tl.constexpr,
):
    """Persistent 4-CTA/SM Hopper FP8 K@Q^T WGMMA over dynamic verify groups (m_g=1..6) + fused block-max."""
    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    total_t = tl.load(TOTAL_TILES)
    if pid >= total_t:
        return
    ng = tl.load(NUM_GROUPS)
    d = tl.arange(0, 128)
    n64 = tl.arange(0, 64)
    h2 = tl.arange(0, 2 * BLOCK_H)
    h_mod = h2 % BLOCK_H
    is_second = h2 >= BLOCK_H

    g = 0
    tile_idx = pid
    while tile_idx < total_t:
        if tile_idx >= tl.load(GROUP_TILE_OFFSETS + g + 1):
            lo = g + 1
            hi = ng
            for _ in tl.static_range(10):
                mid = (lo + hi) >> 1
                off_m = tl.load(GROUP_TILE_OFFSETS + mid, mid < ng, total_t)
                lo = tl.where(off_m <= tile_idx, mid, lo)
                hi = tl.where(off_m <= tile_idx, hi, mid)
            g = lo
        g_off = tl.load(GROUP_TILE_OFFSETS + g)
        k_tile = tile_idx - g_off

        start = tl.load(GROUP_START + g)
        m_g = tl.load(GROUP_SIZE + g)
        rep_row = tl.load(GROUP_REP_ROW + g)
        max_len = tl.load(GROUP_MAX_LEN + g)
        p_row = tl.load(PAGE_ROWS + rep_row) if HAS_PAGE_ROWS else rep_row
        p_row_i64 = p_row.to(tl.int64)

        p0_idx = 2 * k_tile
        p1_idx = p0_idx + 1
        has_p1 = p1_idx * 64 < max_len
        page0 = tl.load(PAGES + p_row_i64 * PAGE_ROW + p0_idx).to(tl.int64)
        page1 = tl.load(PAGES + p_row_i64 * PAGE_ROW + p1_idx, has_p1, 0).to(tl.int64)

        base0 = CACHE + page0 * CACHE_PAGE
        base1 = CACHE + page1 * CACHE_PAGE
        col0 = p0_idx * 64 + n64
        col1 = p1_idx * 64 + n64
        v0 = col0 < max_len
        v1 = col1 < max_len

        k0 = tl.load((base0 + n64[:, None] * 128 + d[None, :]).to(tl.pointer_type(tl.float8e4nv)), v0[:, None], 0.0)
        k1 = tl.load((base1 + n64[:, None] * 128 + d[None, :]).to(tl.pointer_type(tl.float8e4nv)), v1[:, None], 0.0)
        sc0 = tl.load((base0 + 64 * 128 + n64 * 4).to(tl.pointer_type(tl.float32)), v0, 0.0)
        sc1 = tl.load((base1 + 64 * 128 + n64 * 4).to(tl.pointer_type(tl.float32)), v1, 0.0)

        for pair_idx in tl.static_range(MAX_G // 2):
            m0 = 2 * pair_idx
            if m0 < m_g:
                r0 = start + m0
                has_r1 = (m0 + 1) < m_g
                r1 = tl.where(has_r1, r0 + 1, r0)
                r0_i64 = r0.to(tl.int64)
                r1_i64 = r1.to(tl.int64)

                q_row_ptr = tl.where(is_second, r1_i64 * Q_ROW, r0_i64 * Q_ROW)
                q_valid = (h_mod < HEADS) & ((~is_second) | has_r1)
                q_t = tl.load(
                    Q + q_row_ptr[None, :] + h_mod[None, :] * Q_HEAD + d[:, None],
                    q_valid[None, :],
                    0.0,
                )
                w_row_ptr = tl.where(is_second, r1_i64 * WEIGHT_ROW, r0_i64 * WEIGHT_ROW)
                w_pair = tl.load(WEIGHTS + w_row_ptr + h_mod, q_valid, 0.0)

                len0 = tl.minimum(tl.load(VALID_LENGTHS + r0), CAPACITY)
                len1 = tl.minimum(tl.load(VALID_LENGTHS + r1), CAPACITY)
                bl0 = tl.cdiv(len0, 8) if BMAX_MODE == 1 else tl.cdiv(len0, 16)
                bl1 = tl.cdiv(len1, 8) if BMAX_MODE == 1 else tl.cdiv(len1, 16)

                dots0 = tl.maximum(tl.dot(k0, q_t), 0.0) * w_pair[None, :]
                sums0 = tl.sum(tl.reshape(dots0, (64, 2, BLOCK_H)), axis=2) * sc0[:, None]
                s0_p0, s1_p0 = tl.split(sums0)

                m0_p0 = col0 < len0
                tl.store(LOGITS + r0_i64 * LOGIT_STRIDE + col0, s0_p0, m0_p0, eviction_policy="evict_first")
                if BMAX_MODE == 1:
                    blk0 = p0_idx * 8 + tl.arange(0, 8)
                    bm0 = tl.max(tl.reshape(tl.where(m0_p0, s0_p0, -float("inf")), (8, 8)), axis=1)
                    bm0 = tl.where(blk0 == bl0 - 1, float("inf"), bm0)
                    tl.store(BLOCK_SCORES + r0_i64 * SCORE_STRIDE + blk0, bm0, (blk0 < bl0) & (blk0 < SCORE_WIDTH))
                elif BMAX_MODE == 2:
                    blk0 = p0_idx * 4 + tl.arange(0, 4)
                    bm0 = tl.max(tl.reshape(tl.where(m0_p0, s0_p0, -float("inf")), (4, 16)), axis=1)
                    tl.store(BLOCK_SCORES + r0_i64 * SCORE_STRIDE + blk0, bm0, (blk0 < bl0) & (blk0 < SCORE_WIDTH))

                if has_r1:
                    m1_p0 = col0 < len1
                    tl.store(LOGITS + r1_i64 * LOGIT_STRIDE + col0, s1_p0, m1_p0, eviction_policy="evict_first")
                    if BMAX_MODE == 1:
                        blk0 = p0_idx * 8 + tl.arange(0, 8)
                        bm1 = tl.max(tl.reshape(tl.where(m1_p0, s1_p0, -float("inf")), (8, 8)), axis=1)
                        bm1 = tl.where(blk0 == bl1 - 1, float("inf"), bm1)
                        tl.store(BLOCK_SCORES + r1_i64 * SCORE_STRIDE + blk0, bm1, (blk0 < bl1) & (blk0 < SCORE_WIDTH))
                    elif BMAX_MODE == 2:
                        blk0 = p0_idx * 4 + tl.arange(0, 4)
                        bm1 = tl.max(tl.reshape(tl.where(m1_p0, s1_p0, -float("inf")), (4, 16)), axis=1)
                        tl.store(BLOCK_SCORES + r1_i64 * SCORE_STRIDE + blk0, bm1, (blk0 < bl1) & (blk0 < SCORE_WIDTH))

                if has_p1:
                    dots1 = tl.maximum(tl.dot(k1, q_t), 0.0) * w_pair[None, :]
                    sums1 = tl.sum(tl.reshape(dots1, (64, 2, BLOCK_H)), axis=2) * sc1[:, None]
                    s0_p1, s1_p1 = tl.split(sums1)

                    m0_p1 = col1 < len0
                    tl.store(LOGITS + r0_i64 * LOGIT_STRIDE + col1, s0_p1, m0_p1, eviction_policy="evict_first")
                    if BMAX_MODE == 1:
                        blk1 = p1_idx * 8 + tl.arange(0, 8)
                        bm0_1 = tl.max(tl.reshape(tl.where(m0_p1, s0_p1, -float("inf")), (8, 8)), axis=1)
                        bm0_1 = tl.where(blk1 == bl0 - 1, float("inf"), bm0_1)
                        tl.store(
                            BLOCK_SCORES + r0_i64 * SCORE_STRIDE + blk1, bm0_1, (blk1 < bl0) & (blk1 < SCORE_WIDTH)
                        )
                    elif BMAX_MODE == 2:
                        blk1 = p1_idx * 4 + tl.arange(0, 4)
                        bm0_1 = tl.max(tl.reshape(tl.where(m0_p1, s0_p1, -float("inf")), (4, 16)), axis=1)
                        tl.store(
                            BLOCK_SCORES + r0_i64 * SCORE_STRIDE + blk1, bm0_1, (blk1 < bl0) & (blk1 < SCORE_WIDTH)
                        )

                    if has_r1:
                        m1_p1 = col1 < len1
                        tl.store(LOGITS + r1_i64 * LOGIT_STRIDE + col1, s1_p1, m1_p1, eviction_policy="evict_first")
                        if BMAX_MODE == 1:
                            blk1 = p1_idx * 8 + tl.arange(0, 8)
                            bm1_1 = tl.max(tl.reshape(tl.where(m1_p1, s1_p1, -float("inf")), (8, 8)), axis=1)
                            bm1_1 = tl.where(blk1 == bl1 - 1, float("inf"), bm1_1)
                            tl.store(
                                BLOCK_SCORES + r1_i64 * SCORE_STRIDE + blk1, bm1_1, (blk1 < bl1) & (blk1 < SCORE_WIDTH)
                            )
                        elif BMAX_MODE == 2:
                            blk1 = p1_idx * 4 + tl.arange(0, 4)
                            bm1_1 = tl.max(tl.reshape(tl.where(m1_p1, s1_p1, -float("inf")), (4, 16)), axis=1)
                            tl.store(
                                BLOCK_SCORES + r1_i64 * SCORE_STRIDE + blk1, bm1_1, (blk1 < bl1) & (blk1 < SCORE_WIDTH)
                            )

        tile_idx += num_ctas


def build_dense_grouped_plan(
    req_idx: torch.Tensor,
    valid_lengths: torch.Tensor,
    capacity: int,
    hold_req_id: int,
    *,
    topk_cands: int = 2048,
    topk_dense: int = 512,
) -> DeepseekV41DenseGroupPlan:
    """Build GPU-resident dynamic verify groups and live-tile prefix schedule for Decode L2/8/14/20."""
    rows = valid_lengths.shape[0]
    assert 1 <= rows <= 1024
    device = valid_lengths.device
    plan = DeepseekV41DenseGroupPlan(
        group_start=torch.empty((rows,), dtype=torch.int32, device=device),
        group_size=torch.empty((rows,), dtype=torch.int32, device=device),
        group_rep_row=torch.empty((rows,), dtype=torch.int32, device=device),
        group_max_len=torch.empty((rows,), dtype=torch.int32, device=device),
        group_tile_offsets=torch.empty((rows + 1,), dtype=torch.int32, device=device),
        num_groups=torch.empty((1,), dtype=torch.int32, device=device),
        total_tiles=torch.empty((1,), dtype=torch.int32, device=device),
        bmax8_topk_lens=torch.empty((rows,), dtype=torch.int32, device=device),
        bmax16_topk_lens=torch.empty((rows,), dtype=torch.int32, device=device),
        num_sms=_get_device_sm_count(device),
    )
    _v41_build_dense_groups_and_tiles_kernel[(1,)](
        req_idx,
        valid_lengths,
        plan.group_start,
        plan.group_size,
        plan.group_rep_row,
        plan.group_max_len,
        plan.group_tile_offsets,
        plan.num_groups,
        plan.total_tiles,
        plan.bmax8_topk_lens,
        plan.bmax16_topk_lens,
        rows,
        capacity,
        HOLD_REQ_ID=int(hold_req_id),
        MAX_G=plan.max_group_size,
        TOPK_CANDS=int(topk_cands),
        TOPK_DENSE=int(topk_dense),
        BLOCK_T=1024,
        num_warps=4,
    )
    return plan


def dense_grouped_paged_mqa_logits(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    logits_page_table: torch.Tensor,
    valid_lengths: torch.Tensor,
    plan: DeepseekV41DenseGroupPlan,
    capacity: int,
    *,
    page_rows: torch.Tensor | None = None,
    bmax_mode: int = 0,
    out: torch.Tensor | None = None,
    block_scores_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Score dynamic verify groups (m_g=1..6) in 1x K-cache pass with optional fused block-max epilogue.

    bmax_mode: 0 = logits only, 1 = L20 GRP=8 (+inf tail), 2 = L2/8/14 GRP=16.
    Returns (logits, block_scores_or_None, block_topk_lens_or_None).
    """
    assert query.shape[-1] == 128
    rows = query.shape[0]
    device = query.device
    logits = torch.empty((rows, capacity), dtype=torch.float32, device=device) if out is None else out
    if bmax_mode == 1:
        score_w = triton.cdiv(capacity, 8)
        bscores = (
            torch.empty((rows, score_w), dtype=torch.float32, device=device)
            if block_scores_out is None
            else block_scores_out
        )
        blens = plan.bmax8_topk_lens
    elif bmax_mode == 2:
        score_w = triton.cdiv(capacity, 16)
        bscores = (
            torch.empty((rows, score_w), dtype=torch.float32, device=device)
            if block_scores_out is None
            else block_scores_out
        )
        blens = plan.bmax16_topk_lens
    else:
        score_w = 1
        bscores = logits
        blens = None

    if rows == 0 or capacity == 0:
        return logits, (None if bmax_mode == 0 else bscores), blens

    _v41_dense_grouped_kqt_wgmma_kernel[(plan.num_sms * 4,)](
        query,
        cache,
        weights,
        logits_page_table,
        page_rows if page_rows is not None else logits_page_table,
        valid_lengths,
        plan.group_start,
        plan.group_size,
        plan.group_rep_row,
        plan.group_max_len,
        plan.group_tile_offsets,
        plan.num_groups,
        plan.total_tiles,
        logits,
        bscores,
        Q_ROW=query.stride(0),
        Q_HEAD=query.stride(1),
        CACHE_PAGE=cache.stride(0),
        WEIGHT_ROW=weights.stride(0),
        PAGE_ROW=logits_page_table.stride(0),
        LOGIT_STRIDE=logits.stride(0),
        SCORE_STRIDE=bscores.stride(0),
        CAPACITY=capacity,
        SCORE_WIDTH=score_w,
        HEADS=query.shape[1],
        BLOCK_H=max(16, triton.next_power_of_2(query.shape[1])),
        MAX_G=plan.max_group_size,
        BMAX_MODE=bmax_mode,
        HAS_PAGE_ROWS=page_rows is not None,
        num_warps=4,
        num_stages=1,
        maxnreg=128,
    )
    return logits, (None if bmax_mode == 0 else bscores), blens
