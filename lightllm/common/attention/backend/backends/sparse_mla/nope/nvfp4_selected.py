"""Plan and run FA3 over the selected NVFP4 latents."""


import torch

from .utils import PrefillQueryRows
from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_selected import gather_selected


def query_tile_size(rows: int):
    return min(rows, 32)


def prepare_selected_metadata(lengths: torch.Tensor | None, heads: int, width: int, cu_q: torch.Tensor):
    """Plan once per step, preserving the validated FA3 query grouping.

    Treat each native scheduler tensor as opaque: its layout differs between
    sgl-kernel versions. A flat tensor lets attention-state graph copy update
    all plans without retaining a nested collection of GPU tensors.
    """
    from sgl_kernel.flash_attn import get_scheduler_metadata

    rows = lengths.numel()
    if rows == 0:
        return lengths.new_empty((0,)), ()
    capacity = query_tile_size(rows=rows)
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
    q: torch.Tensor,
    packed_kv: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    *,
    cache_lengths: torch.Tensor,
    page_table: torch.Tensor,
    cu_q: torch.Tensor,
    staging_buffer: torch.Tensor,
    current_kv: torch.Tensor | None = None,
    query_rows: "PrefillQueryRows | None" = None,
    table: torch.Tensor | None = None,
    scheduler_metadata: torch.Tensor,
    scheduler_offsets: tuple[tuple[int, int], ...],
    out: torch.Tensor,
):
    """Decode each selected KV once, then use FA3 for the original query heads.

    Each tile stages up to 32 queries, or 68 MiB at a selection width of 2176.
    Tile capacity stays fixed as decode batches grow.
    """
    if indices.ndim == 3:
        indices = indices[:, 0]
    rows, heads, dim = q.shape
    assert dim == 512 and q.dtype == torch.bfloat16
    if rows == 0:
        return out
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    assert indices.is_contiguous()
    width = indices.shape[1]
    capacity = query_tile_size(rows=rows)
    assert staging_buffer.shape[1:] == (1, dim) and staging_buffer.dtype == q.dtype
    assert staging_buffer.shape[0] >= capacity * width
    staged = staging_buffer[: capacity * width]
    # K-pool expansion guarantees a valid prefix and trailing -1 padding.
    assert cache_lengths.shape == (rows,) and cache_lengths.is_contiguous()
    assert page_table.shape[0] >= capacity and page_table.shape[1] == width
    assert cu_q.numel() >= capacity + 1
    for tile, begin in enumerate(range(0, rows, capacity)):
        count = min(capacity, rows - begin)
        selected = indices[begin : begin + count]
        selected_lengths = cache_lengths[begin : begin + count]
        gather_selected(
            packed_kv=packed_kv,
            selected=selected,
            selected_lengths=selected_lengths,
            current_kv=current_kv,
            query_rows=query_rows,
            table=table,
            begin=begin,
            staged=staged,
        )
        # only_qv ignores Q/K. Pass existing views so FA3 does not allocate placeholders.
        query = q[begin : begin + count]
        values = staged.view(-1, 1, 1, dim)
        flash_attn_with_kvcache(
            q=query[..., :64],
            qv=query,
            k_cache=values[..., :64],
            v_cache=values,
            page_table=page_table[:count],
            cache_seqlens=selected_lengths,
            cu_seqlens_q=cu_q[: count + 1],
            max_seqlen_q=1,
            softmax_scale=softmax_scale,
            causal=False,
            only_qv=True,
            scheduler_metadata=(scheduler_metadata.narrow(0, *scheduler_offsets[tile])),
            out=out[begin : begin + count],
        )
    return out
