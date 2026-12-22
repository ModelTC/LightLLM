"""Stage only selected latents, with workspace independent of context length."""

import torch
import triton
import triton.language as tl

from .nvfp4_prefill import _load_latent_pairs
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lightllm.common.attention.backend.backends.sparse_mla.nope.utils import PrefillQueryRows


def gather_selected(
    packed_kv: torch.Tensor,
    selected: torch.Tensor,
    selected_lengths: torch.Tensor,
    current_kv: torch.Tensor | None,
    query_rows: "PrefillQueryRows | None",
    table: torch.Tensor | None,
    begin: int,
    staged: torch.Tensor,
):
    block = 2
    count, width = selected_lengths.numel(), selected.shape[1]
    _gather_selected[(count, triton.cdiv(width, block))](
        Packed=packed_kv,
        Indices=selected,
        Lengths=selected_lengths,
        Current=current_kv,
        Requests=query_rows.q_req_idx if query_rows is not None else None,
        Visible=query_rows.q_kv_seq_len if query_rows is not None else None,
        Starts=query_rows.q_kv_start_loc if query_rows is not None else None,
        Table=table,
        begin=begin,
        TS=table.stride() if table is not None else (),
        Output=staged,
        KS=packed_kv.stride(0),
        CS=current_kv.stride() if current_kv is not None else (0, 0, 0),
        WIDTH=width,
        HAS_CURRENT=current_kv is not None,
        BLOCK=block,
        num_warps=1,
    )


@triton.jit(do_not_specialize=["begin"])
def _gather_selected(
    Packed: tl.tensor,
    Indices: tl.tensor,
    Lengths: tl.tensor,
    Current: tl.tensor,
    Requests: tl.tensor,
    Visible: tl.tensor,
    Starts: tl.tensor,
    Table: tl.tensor,
    begin: tl.tensor,
    TS: tl.constexpr,
    Output: tl.tensor,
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
    if tl.program_id(1) * BLOCK >= length:
        return
    valid = row < length
    slot = tl.load(Indices + query * WIDTH + row, valid, 0).to(tl.int64)
    if HAS_CURRENT:
        # Logical positions are relative to this request. A current-chunk row
        # has the same ragged start as the query, even in mixed prefix batches.
        q = query + begin
        candidate = q + slot + 1 - tl.load(Visible + q)
        same = (candidate >= 0) & (candidate <= q)
        start = tl.load(Starts + q)
        in_chunk = same & (tl.load(Starts + candidate, same & valid, -1) == start)
        current = tl.where(in_chunk, candidate, -1)
        request = tl.load(Requests + q).to(tl.int64)
        slot = tl.load(Table + request * TS[0] + slot * TS[1], valid & ~in_chunk, 0).to(tl.int64)
    else:
        current = -1
    value = _load_latent_pairs(
        Packed=Packed, Current=Current, slot=slot, current=current, valid=valid, pair=pair, KS=KS, CS=CS
    )
    words = Output.to(tl.pointer_type(tl.uint32))
    tl.store(words + (query.to(tl.int64) * WIDTH + row[:, None]) * 256 + pair[None, :], value, valid[:, None])
