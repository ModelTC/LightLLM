"""Bounded NVFP4 staging followed by the native BF16 sparse MLA kernels."""

import torch
import triton
import triton.language as tl

from lightllm.common.attention.backend.kernels.sparse_mla.fp8_group64_prefill import _merge_att_output_kernel
from .prefill_nsa_params import _get_query_block

# One warp unpacks two 256-byte rows, i.e. one 16-byte vector per lane.
GATHER_ROWS = 2


@triton.jit
def _prefill_slots(Table, Requests, Bounds, QBounds, Slots, STRIDES: tl.constexpr, batch_size, BLOCK: tl.constexpr):
    batch, start, end, block = _get_query_block(Bounds, batch_size, BLOCK)
    row = start + block * BLOCK + tl.arange(0, BLOCK)
    req = tl.load(Requests + batch).to(tl.int64)
    slot = tl.load(Table + req * STRIDES[0] + (row - start) * STRIDES[1], row < end, 0)
    if QBounds is not None:
        # Negative entries address the current BF16 chunk, others the FP4 cache.
        q_start = tl.load(QBounds + batch)
        q_end = tl.load(QBounds + batch + 1)
        q_row = q_end + row - end
        slot = tl.where(q_row >= q_start, ~q_row, slot)
    tl.store(Slots + row, slot, row < end)


def prefill_slots(req_to_token_indexs, b_req_idx, b1_cu_kv_seq_len, total_tokens, q_bounds=None):
    """Map request-packed KV to physical slots, optionally encoding current BF16 rows as ~row."""
    slots = torch.empty(total_tokens, dtype=torch.int32, device=b_req_idx.device)
    _prefill_slots[(total_tokens // 256 + b_req_idx.numel(),)](
        req_to_token_indexs,
        b_req_idx,
        b1_cu_kv_seq_len,
        q_bounds,
        slots,
        req_to_token_indexs.stride(),
        b_req_idx.numel(),
        256,
    )
    return slots


@triton.jit(do_not_specialize=["chunk_end"])
def _compact_topk_indices_kernel(
    TopkIndices,
    KVStarts,
    ChunkIndices,
    ChunkLengths,
    chunk_start,
    chunk_end,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPACT: tl.constexpr = True,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    index = tl.load(TopkIndices + row * TOPK + lane, lane < TOPK, -1)
    ragged_index = index + tl.load(KVStarts + row)
    valid = (lane < TOPK) & (index >= 0) & (ragged_index >= chunk_start) & (ragged_index < chunk_end)
    if COMPACT:
        compact_index = tl.cumsum(valid.to(tl.int32)) - 1
        tl.store(ChunkIndices + row * TOPK + compact_index, ragged_index - chunk_start, valid)
        tl.store(ChunkLengths + row, tl.sum(valid.to(tl.int32)))
    else:
        # FlashMLA requires -1 padding and the original sparse order.
        tl.store(ChunkIndices + row * TOPK + lane, tl.where(valid, ragged_index - chunk_start, -1), lane < TOPK)


def current_chunk_indices(relative, starts, tokens):
    indices = torch.empty_like(relative)
    _compact_topk_indices_kernel[(relative.shape[0],)](
        relative,
        starts,
        indices,
        None,
        0,
        tokens,
        TOPK=relative.shape[1],
        BLOCK=triton.next_power_of_2(relative.shape[1]),
        COMPACT=False,
    )
    return indices


@triton.jit
def _decode_e2m1_pair(packed):
    # Each nibble indexes the same eight BF16 magnitudes:
    # 0000, 3f00, 3f80, 3fc0, 4000, 4040, 4080, 40c0.
    # PRMT selects the low and high bytes separately. Interleave them in
    # little-endian order, then restore both signs (including negative zero).
    magnitude = tl.inline_asm_elementwise(
        """{
            .reg .b32 lo, hi;
            prmt.b32 lo, 0xc0800000, 0xc0804000, $1;
            prmt.b32 hi, 0x3f3f3f00, 0x40404040, $1;
            prmt.b32 $0, lo, hi, 0x5140;
        }""",
        constraints="=r,r",
        args=[packed & 0x77],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return magnitude | ((packed & 0x08) << 12) | ((packed & 0x80) << 24)


@triton.jit
def _load_latent_pairs(Packed, Current, slot, current, valid, pair, KS: tl.constexpr, CS: tl.constexpr):
    # One byte contains two E2M1 codes with a shared scale. BF16x2 keeps
    # them paired from the cache read to the aligned staging write.
    cached = valid & (current < 0)
    base = Packed + slot[:, None] * KS
    packed = tl.load(base + pair[None, :], cached[:, None], 0).to(tl.uint32)
    scale = tl.load(base + 256 + pair[None, :] // 8, cached[:, None], 0).to(tl.float8e4nv, bitcast=True)
    scale_bits = scale.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    # E2M1 x E4M3 has at most six significant bits and fits BF16 exactly.
    # Decode/store two elements per lane without expanding them to FP32.
    value = tl.inline_asm_elementwise(
        "mul.rn.bf16x2 $0, $1, $2;",
        constraints="=r,r,r",
        args=[_decode_e2m1_pair(packed), scale_bits | (scale_bits << 16)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    if Current is not None:
        raw_base = Current + current[:, None] * CS[0] + 2 * pair[None, :] * CS[2]
        raw_mask = valid[:, None] & (current >= 0)[:, None]
        raw_low = tl.load(raw_base, raw_mask, 0).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        raw_high = tl.load(raw_base + CS[2], raw_mask, 0).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        value = tl.where((current >= 0)[:, None], raw_low | (raw_high << 16), value)
    return value


@triton.jit(do_not_specialize=["TOKENS"])
def _gather(
    Packed,
    Slots,
    RowTable,
    Current,
    Out,
    TOKENS,
    KS: tl.constexpr,
    SS: tl.constexpr,
    CS: tl.constexpr,
    HAS_CURRENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    pair = tl.arange(0, 256)
    slot = tl.load(Slots + row * SS, row < TOKENS, 0).to(tl.int64)
    if HAS_CURRENT and RowTable is None:
        current = ~slot
    else:
        current = tl.load(RowTable + slot, row < TOKENS, -1).to(tl.int64) if HAS_CURRENT else -1
    value = _load_latent_pairs(Packed, Current, slot, current, row < TOKENS, pair, KS, CS)
    words = Out.to(tl.pointer_type(tl.uint32))
    tl.store(words + row[:, None] * 256 + pair[None, :], value, (row < TOKENS)[:, None])


def gather_prefill_kv(packed, slots, current, workspace):
    tokens = slots.numel()
    staged = workspace[:tokens]
    _gather[(triton.cdiv(tokens, GATHER_ROWS),)](
        packed,
        slots,
        None,
        current,
        staged,
        tokens,
        packed.stride(0),
        slots.stride(0),
        current.stride(),
        True,
        GATHER_ROWS,
        num_warps=1,
    )
    return staged
