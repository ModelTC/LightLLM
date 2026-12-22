"""Bounded NVFP4 staging followed by the native BF16 sparse MLA kernels."""

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from lightllm.common.attention.backend.kernels.sparse_mla.fp8_group64_prefill import _merge_att_output_kernel
from .prefill_nsa_params import _get_query_block


def prefill_slots(
    req_to_token_indexs: torch.Tensor,
    b_req_idx: torch.Tensor,
    b1_cu_kv_seq_len: torch.Tensor,
    total_tokens: int,
    q_bounds: torch.Tensor,
):
    """Map request-packed KV to physical slots, encoding current BF16 rows as ~row."""
    slots = torch.empty(total_tokens, dtype=torch.int32, device=b_req_idx.device)
    _prefill_slots[(total_tokens // 256 + b_req_idx.numel(),)](
        Table=req_to_token_indexs,
        Requests=b_req_idx,
        Bounds=b1_cu_kv_seq_len,
        QBounds=q_bounds,
        Slots=slots,
        STRIDES=req_to_token_indexs.stride(),
        batch_size=b_req_idx.numel(),
        BLOCK=256,
    )
    return slots


def current_chunk_indices(relative: torch.Tensor, starts: torch.Tensor, tokens: int, alloc_func: Callable):
    indices = alloc_func(relative.shape, dtype=relative.dtype, device=relative.device)
    compact_topk_indices(
        topk_indices=relative, starts=starts, indices=indices, lengths=None, begin=0, end=tokens, compact=False
    )
    return indices


def gather_prefill_kv(packed: torch.Tensor, slots: torch.Tensor, current: torch.Tensor, workspace: torch.Tensor):
    # 一个 warp 解码两行，每个 lane 处理一个 16 字节向量。
    block = 2
    tokens = slots.numel()
    staged = workspace if workspace.shape[0] == tokens else workspace[:tokens]
    _gather[(triton.cdiv(tokens, block),)](
        Packed=packed,
        Slots=slots,
        Current=current,
        Out=staged,
        TOKENS=tokens,
        KS=packed.stride(0),
        SS=slots.stride(0),
        CS=current.stride(),
        BLOCK=block,
        num_warps=1,
    )
    return staged


def compact_topk_indices(
    topk_indices: torch.Tensor,
    starts: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor | None,
    begin: int,
    end: int,
    compact: bool = True,
):
    _compact_topk_indices_kernel[(topk_indices.shape[0],)](
        TopkIndices=topk_indices,
        KVStarts=starts,
        ChunkIndices=indices,
        ChunkLengths=lengths,
        chunk_start=begin,
        chunk_end=end,
        TOPK=topk_indices.shape[1],
        BLOCK=triton.next_power_of_2(topk_indices.shape[1]),
        COMPACT=compact,
    )


def merge_att_output(output: torch.Tensor, lse: torch.Tensor, chunk_out: torch.Tensor, chunk_lse: torch.Tensor):
    rows, heads, _ = output.shape
    _merge_att_output_kernel[(rows, triton.cdiv(heads, 4))](
        output,
        lse,
        chunk_out,
        chunk_lse,
        chunk_lse.stride(1),
        chunk_lse.stride(0),
        q_head_num=heads,
        q_token_num=rows,
        BLOCK_HEADS=4,
    )


@triton.jit
def _prefill_slots(
    Table: tl.tensor,
    Requests: tl.tensor,
    Bounds: tl.tensor,
    QBounds: tl.tensor,
    Slots: tl.tensor,
    STRIDES: tl.constexpr,
    batch_size: tl.tensor,
    BLOCK: tl.constexpr,
):
    batch, start, end, block = _get_query_block(Bounds, batch_size, BLOCK)
    row = start + block * BLOCK + tl.arange(0, BLOCK)
    req = tl.load(Requests + batch).to(tl.int64)
    slot = tl.load(Table + req * STRIDES[0] + (row - start) * STRIDES[1], row < end, 0)
    # Negative entries address the current BF16 chunk, others the FP4 cache.
    q_start = tl.load(QBounds + batch)
    q_end = tl.load(QBounds + batch + 1)
    q_row = q_end + row - end
    slot = tl.where(q_row >= q_start, ~q_row, slot)
    tl.store(Slots + row, slot, row < end)


@triton.jit(do_not_specialize=["chunk_end"])
def _compact_topk_indices_kernel(
    TopkIndices: tl.tensor,
    KVStarts: tl.tensor,
    ChunkIndices: tl.tensor,
    ChunkLengths: tl.tensor,
    chunk_start: tl.tensor,
    chunk_end: tl.tensor,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPACT: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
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


@triton.jit
def _decode_e2m1_pair(packed: tl.tensor):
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
def _load_latent_pairs(
    Packed: tl.tensor,
    Current: tl.tensor,
    slot: tl.tensor,
    current: tl.tensor,
    valid: tl.tensor,
    pair: tl.tensor,
    KS: tl.constexpr,
    CS: tl.constexpr,
):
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
        args=[_decode_e2m1_pair(packed=packed), scale_bits | (scale_bits << 16)],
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
    Packed: tl.tensor,
    Slots: tl.tensor,
    Current: tl.tensor,
    Out: tl.tensor,
    TOKENS: tl.tensor,
    KS: tl.constexpr,
    SS: tl.constexpr,
    CS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    pair = tl.arange(0, 256)
    slot = tl.load(Slots + row * SS, row < TOKENS, 0).to(tl.int64)
    current = ~slot
    value = _load_latent_pairs(
        Packed=Packed, Current=Current, slot=slot, current=current, valid=row < TOKENS, pair=pair, KS=KS, CS=CS
    )
    words = Out.to(tl.pointer_type(tl.uint32))
    tl.store(words + row[:, None] * 256 + pair[None, :], value, (row < TOKENS)[:, None])
