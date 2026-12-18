"""Plan sparse NVFP4 attention and call the native Hopper libraries."""

import torch
import triton

from lightllm.common.attention.backend.kernels.sparse_mla.fp8_group64_prefill import _merge_att_output_kernel
from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import (
    GATHER_ROWS,
    _compact_topk_indices_kernel,
    _gather,
)
from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_selected import _gather_selected

MAX_STAGED_TOKENS = 2 * 1024 * 1024


def prefill_uses_selected(rows, tokens, width):
    return tokens > min(MAX_STAGED_TOKENS, rows * width)


def nvfp4_cached_prefill(
    q, packed_kv, ragged, starts, topk_indices, physical_indices, scale, current_kv, row_table, workspace=None, out=None
):
    """Select the bounded cached-prefill implementation from its work size."""
    if q.dtype == torch.bfloat16 and q.shape[0] and q.shape[-1] == 512:
        # Bound history decoding by both workspace and the selected work.
        if ragged is None or prefill_uses_selected(q.shape[0], ragged.numel(), topk_indices.shape[1]):
            return nvfp4_selected_attention(
                q,
                packed_kv,
                physical_indices,
                scale,
                current_kv,
                row_table,
                staging_buffer=workspace["gathered_kv"] if workspace is not None else None,
                out=out,
            )
        result = nvfp4_sparse_prefill(
            q, packed_kv, ragged, starts, topk_indices, scale, current_kv, row_table, workspace=workspace
        )
        return result if out is None else out.copy_(result)
    from lightllm.common.attention.backend.kernels.mla.nvfp4 import nvfp4_mla_attention

    return nvfp4_mla_attention(
        q, packed_kv, physical_indices, scale, current_kv=current_kv, row_table=row_table, out=out
    )


def nvfp4_sparse_prefill(
    q,
    packed_kv,
    ragged,
    starts,
    topk_indices,
    softmax_scale,
    current_kv,
    row_table,
    workspace_bytes=MAX_STAGED_TOKENS * 1024,
    workspace=None,
):
    """Stage each visible latent once per chunk, preserving current BF16 values.

    Workspace is bounded independently of the persistent KV capacity. Large
    ragged batches use an FP32 online merge over workspace-sized KV chunks.
    """
    from sgl_kernel.flash_mla import flash_mla_sparse_fwd
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    rows, heads, dim = q.shape
    assert dim == 512 and q.dtype == torch.bfloat16
    if not rows or not ragged.numel():
        return torch.zeros_like(q)
    assert topk_indices.shape[0] == rows and topk_indices.is_contiguous()
    capacity = max(4, workspace_bytes // (dim * q.element_size()) // 4 * 4)
    if workspace is not None:
        capacity = min(capacity, workspace["gathered_kv"].shape[0])
    chunk_size = min(capacity, ragged.numel())
    if workspace is None:
        staged = torch.empty((chunk_size, 1, dim), dtype=q.dtype, device=q.device)
        indices = torch.empty_like(topk_indices)
        lengths = torch.empty((rows,), dtype=torch.int32, device=q.device)
        cu_q = torch.arange(rows + 1, dtype=torch.int32, device=q.device)
    else:
        staged = workspace["gathered_kv"][:chunk_size]
        indices = workspace["chunk_topk_indices"]
        lengths = workspace["chunk_cache_seqlens"]
        cu_q = workspace["cu_seqlens_q"]
    padded_q = q
    if ragged.numel() <= chunk_size:
        padded_heads = triton.cdiv(heads, 64) * 64
        if heads != padded_heads:
            padded_q = q.new_zeros((rows, padded_heads, dim))
            padded_q[:, :heads] = q
    output = lse = None
    for begin in range(0, ragged.numel(), chunk_size):
        count = min(chunk_size, ragged.numel() - begin)
        _gather[(triton.cdiv(count, GATHER_ROWS),)](
            packed_kv,
            ragged[begin : begin + count],
            row_table,
            current_kv,
            staged,
            count,
            packed_kv.stride(0),
            ragged.stride(0),
            current_kv.stride(),
            True,
            GATHER_ROWS,
            num_warps=1,
        )
        single_chunk = ragged.numel() <= chunk_size
        _compact_topk_indices_kernel[(rows,)](
            topk_indices,
            starts,
            indices,
            lengths,
            begin,
            begin + count,
            TOPK=topk_indices.shape[1],
            BLOCK=triton.next_power_of_2(topk_indices.shape[1]),
            COMPACT=not single_chunk,
        )
        if single_chunk:
            return flash_mla_sparse_fwd(
                q=padded_q,
                kv=staged,
                indices=indices.unsqueeze(1),
                sm_scale=softmax_scale,
                d_v=512,
            )[0][:, :heads]
        chunk_out, chunk_lse, *_ = flash_attn_with_kvcache(
            q=None,
            qv=q,
            k_cache=None,
            v_cache=staged[:count].view(-1, 1, 1, dim),
            page_table=indices,
            cache_seqlens=lengths,
            cu_seqlens_q=cu_q,
            max_seqlen_q=1,
            softmax_scale=softmax_scale,
            causal=False,
            only_qv=True,
            num_splits=1,
            return_softmax_lse=True,
        )
        if begin == 0:
            output, lse = chunk_out.float(), chunk_lse
        else:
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
    return output.to(q.dtype)


def _query_tile_size(rows):
    return min(rows, 32)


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
    capacity = _query_tile_size(rows)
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

    Each tile stages up to 32 queries, or 68 MiB at a selection width of 2176.
    Tile capacity stays fixed as decode batches grow.
    """
    if physical_indices.ndim == 3:
        physical_indices = physical_indices[:, 0]
    rows, heads, dim = q.shape
    if dim != 512 or q.dtype != torch.bfloat16:
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import nvfp4_mla_attention

        return nvfp4_mla_attention(
            q, packed_kv, physical_indices, softmax_scale, current_kv=current_kv, row_table=row_table, out=out
        )
    if rows == 0:
        return torch.empty_like(q) if out is None else out
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    assert physical_indices.is_contiguous()
    width = physical_indices.shape[1]
    capacity = _query_tile_size(rows)
    if staging_buffer is None:
        staged = torch.empty((capacity * width, 1, dim), dtype=q.dtype, device=q.device)
    else:
        assert staging_buffer.shape[1:] == (1, dim) and staging_buffer.dtype == q.dtype
        capacity = min(capacity, staging_buffer.shape[0] // width)
        assert capacity > 0
        if scheduler_metadata is not None:
            assert capacity == _query_tile_size(rows), "Staging must preserve the preplanned scheduler tile size"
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
    output = torch.empty_like(q) if out is None else out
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
