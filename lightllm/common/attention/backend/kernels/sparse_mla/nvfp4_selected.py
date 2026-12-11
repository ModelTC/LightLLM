"""Stage only selected latents, with workspace independent of context length."""

import torch
import triton
import triton.language as tl

from .fp8_group64_prefill import _compact_topk_indices_kernel
from .nvfp4_prefill import GATHER_ROWS, _load_latent_pairs


# Bound per-call BF16 scratch independently of the request count or context length.
STAGING_BYTES = 128 * 1024 * 1024


def query_tile_size(rows, width):
    return min(rows, max(1, STAGING_BYTES // (width * 512 * torch.bfloat16.itemsize)))


def prepare_selected_metadata(lengths, heads, width, cu_q):
    """Plan once per step, preserving the validated FA3 query grouping.

    Treat each native scheduler tensor as opaque: its layout differs between
    sgl-kernel versions. A flat tensor lets attention-state graph copy update
    all plans without retaining a nested collection of GPU tensors.
    """
    from sgl_kernel.flash_attn import get_scheduler_metadata

    rows = lengths.numel()
    if rows == 0:
        return lengths.new_empty((0,)), ()
    capacity = query_tile_size(rows, width)
    plans, offsets, offset = [], [], 0
    for begin in range(0, rows, capacity):
        count = min(capacity, rows - begin)
        plan = get_scheduler_metadata(
            count,
            1,
            width,
            heads,
            1,
            64,
            lengths[begin : begin + count],
            qkv_dtype=torch.bfloat16,
            headdim_v=512,
            cu_seqlens_q=cu_q[: count + 1],
            page_size=1,
        )
        plans.append(plan)
        offsets.append((offset, plan.numel()))
        offset += plan.numel()
    return (torch.cat(plans) if len(plans) > 1 else plans[0]), tuple(offsets)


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


def nvfp4_selected_attention(
    q,
    packed_kv,
    physical_indices,
    softmax_scale,
    current_kv=None,
    row_table=None,
    cache_lengths=None,
    page_table=None,
    cu_q=None,
    scheduler_metadata=None,
    scheduler_offsets=(),
    staging_buffer=None,
    out=None,
):
    """Decode each selected KV once, then use FA3 for the original query heads.

    Tile capacity follows a byte budget. A caller-provided workspace
    may reduce it further when there is no precomputed scheduler plan.
    """
    if physical_indices.ndim == 3:
        physical_indices = physical_indices[:, 0]
    rows, heads, dim = q.shape
    assert dim == 512 and q.dtype == torch.bfloat16
    output = torch.empty_like(q, memory_format=torch.contiguous_format) if out is None else out
    if rows == 0:
        return output
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    assert physical_indices.is_contiguous() and physical_indices.shape[0] == rows
    width = physical_indices.shape[1]
    capacity = query_tile_size(rows, width)
    if staging_buffer is None:
        staged = torch.empty((capacity * width, 1, dim), dtype=q.dtype, device=q.device)
    else:
        assert staging_buffer.shape[1:] == (1, dim) and staging_buffer.dtype == q.dtype
        capacity = min(capacity, staging_buffer.shape[0] // width)
        assert capacity > 0
        if scheduler_metadata is not None:
            assert capacity == query_tile_size(rows, width), "Staging must preserve the preplanned scheduler tile size"
        staged = staging_buffer[: capacity * width]
    if cache_lengths is None:
        compact = torch.empty((capacity, width), dtype=physical_indices.dtype, device=q.device)
        lengths = torch.empty((capacity,), dtype=torch.int32, device=q.device)
        starts = torch.zeros((capacity,), dtype=torch.int32, device=q.device)
        page_table = torch.arange(capacity * width, dtype=torch.int32, device=q.device).view(capacity, width)
        cu_q = torch.arange(capacity + 1, dtype=torch.int32, device=q.device)
    else:
        # GLM expand_topk guarantees a valid prefix followed by -1 padding.
        # Reuse its causal lengths rather than compacting that prefix again.
        assert cache_lengths.shape == (rows,) and cache_lengths.is_contiguous()
        assert page_table.shape[0] >= capacity and page_table.shape[1] == width
        assert cu_q.numel() >= capacity + 1
    for tile, begin in enumerate(range(0, rows, capacity)):
        count = min(capacity, rows - begin)
        if cache_lengths is None:
            _compact_topk_indices_kernel[(count,)](
                physical_indices[begin : begin + count],
                starts,
                compact,
                lengths,
                0,
                packed_kv.shape[0],
                physical_indices.stride(0),
                physical_indices.stride(1),
                TOPK=width,
                BLOCK=triton.next_power_of_2(width),
            )
            selected, selected_lengths = compact, lengths[:count]
        else:
            selected = physical_indices[begin : begin + count]
            selected_lengths = cache_lengths[begin : begin + count]
        _gather_selected[(count, triton.cdiv(width, GATHER_ROWS))](
            packed_kv,
            selected,
            selected_lengths,
            current_kv,
            row_table,
            staged,
            packed_kv.stride(0),
            current_kv.stride() if current_kv is not None else (0, 0, 0),
            width,
            current_kv is not None,
            GATHER_ROWS,
            num_warps=1,
        )
        flash_attn_with_kvcache(
            q=None,
            qv=q[begin : begin + count],
            k_cache=None,
            v_cache=staged.view(-1, 1, 1, dim),
            page_table=page_table[:count],
            cache_seqlens=selected_lengths,
            cu_seqlens_q=cu_q[: count + 1],
            max_seqlen_q=1,
            softmax_scale=softmax_scale,
            causal=False,
            only_qv=True,
            scheduler_metadata=(
                scheduler_metadata.narrow(0, *scheduler_offsets[tile]) if scheduler_metadata is not None else None
            ),
            out=output[begin : begin + count],
        )
    return output
