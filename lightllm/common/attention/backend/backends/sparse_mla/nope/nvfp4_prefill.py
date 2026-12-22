"""Prefill over ragged GLM cache hits with bounded BF16 staging."""

from collections.abc import Callable

import torch
import triton

from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import (
    compact_topk_indices,
    gather_prefill_kv,
    merge_att_output,
)
from lightllm.common.attention.backend.kernels.sparse_mla.pad_query_heads import pad_query_heads_fused

from .flashmla_prefill import NopeFlashMLASparsePrefillBackend


def nvfp4_sparse_prefill(
    q: torch.Tensor,
    packed_kv: torch.Tensor,
    ragged: torch.Tensor,
    starts: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    current_kv: torch.Tensor,
    workspace: dict[str, torch.Tensor],
    out: torch.Tensor,
    alloc_func: Callable = torch.empty,
):
    """Stage each visible latent once per chunk, preserving current BF16 values.

    Workspace is bounded independently of the persistent KV capacity. Large
    ragged batches use an FP32 online merge over workspace-sized KV chunks.
    """
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    rows, _, dim = q.shape
    assert dim == 512 and q.dtype == torch.bfloat16
    if not rows or not ragged.numel():
        return out.zero_()
    assert topk_indices.shape[0] == rows and topk_indices.is_contiguous()
    chunk_size = min(workspace["gathered_kv"].shape[0], ragged.numel())
    staged = workspace["gathered_kv"][:chunk_size]
    indices = workspace["chunk_topk_indices"]
    lengths = workspace.get("chunk_cache_seqlens")
    output = lse = None
    for begin in range(0, ragged.numel(), chunk_size):
        count = min(chunk_size, ragged.numel() - begin)
        single_chunk = ragged.numel() <= chunk_size
        slots = ragged if single_chunk else ragged[begin : begin + count]
        gather_prefill_kv(packed=packed_kv, slots=slots, current=current_kv, workspace=staged)
        compact_topk_indices(
            topk_indices=topk_indices,
            starts=starts,
            indices=indices,
            lengths=lengths,
            begin=begin,
            end=begin + count,
            compact=not single_chunk,
        )
        if single_chunk:
            return flashmla_prefill(
                q=q, staged=staged, indices=indices, softmax_scale=softmax_scale, out=out, alloc_func=alloc_func
            )
        # only_qv ignores Q/K. Pass existing views so FA3 does not allocate placeholders.
        query = q
        values = staged[:count].view(-1, 1, 1, dim)
        chunk_out, chunk_lse, *_ = flash_attn_with_kvcache(
            q=query[..., :64],
            qv=query,
            k_cache=values[..., :64],
            v_cache=values,
            page_table=indices,
            cache_seqlens=lengths,
            cu_seqlens_q=workspace["cu_seqlens_q"],
            max_seqlen_q=1,
            softmax_scale=softmax_scale,
            causal=False,
            only_qv=True,
            num_splits=1,
            return_softmax_lse=True,
            # Each chunk is merged into FP32 before FA3 writes the next BF16 result.
            out=out if out.is_contiguous() else None,
        )
        if begin == 0:
            output = alloc_func(chunk_out.shape, dtype=torch.float32, device=q.device)
            output.copy_(chunk_out)
            lse = chunk_lse
        else:
            merge_att_output(output=output, lse=lse, chunk_out=chunk_out, chunk_lse=chunk_lse)
        del chunk_out, chunk_lse
    return out.copy_(output)


def flashmla_prefill(
    q: torch.Tensor,
    staged: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor,
    alloc_func: Callable,
):
    """Write the caller’s output directly when supported and bound temporary storage otherwise."""
    from sgl_kernel.flash_mla import flash_mla_sparse_fwd

    rows, heads, dim = q.shape
    padded_heads = triton.cdiv(heads, 64) * 64
    if heads == padded_heads and out.is_contiguous():
        kernel = NopeFlashMLASparsePrefillBackend._bf16_prefill_out_kernel()
        if kernel is not None:
            kernel(q=q, kv=staged, indices=indices.unsqueeze(1), sm_scale=softmax_scale, d_v=dim, out=out)
            return out

    tile = (256 * 1024 * 1024) // (padded_heads * dim * q.element_size())
    for start in range(0, rows, tile):
        part = slice(start, start + tile)
        query = q[part]
        if heads != padded_heads:
            query = pad_query_heads_fused(q=query, padded_num_heads=padded_heads, alloc_func=alloc_func)[:, 0]
        result = flash_mla_sparse_fwd(
            q=query, kv=staged, indices=indices[part].unsqueeze(1), sm_scale=softmax_scale, d_v=dim
        )[0]
        out[part].copy_(result[:, :heads])
        del query, result
    return out
