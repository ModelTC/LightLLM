"""Stage only selected latents, with workspace independent of context length."""

import triton
import triton.language as tl

from .nvfp4_prefill import _load_latent_pairs


@triton.jit
def _gather_selected(
    Packed,
    Indices,
    Lengths,
    Current,
    RowTable,
    Output,
    KS: tl.constexpr,
    CS: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_CURRENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    query = tl.program_id(0)
    row = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pair = tl.arange(0, 256)
    length = tl.load(Lengths + query)
    valid = row < length
    slot = tl.load(Indices + query * WIDTH + row, valid, 0).to(tl.int64)
    current = tl.load(RowTable + slot, valid, -1).to(tl.int64) if HAS_CURRENT else -1
    value = _load_latent_pairs(Packed, Current, slot, current, valid, pair, KS, CS)
    words = Output.to(tl.pointer_type(tl.uint32))
    tl.store(words + (query.to(tl.int64) * WIDTH + row[:, None]) * 256 + pair[None, :], value, valid[:, None])
