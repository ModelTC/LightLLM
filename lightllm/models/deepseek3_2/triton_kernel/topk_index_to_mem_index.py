import torch

import triton
import triton.language as tl


@triton.jit
def _trans_topk_index_to_mem_index(
    topk_index,
    topk_index_stride_b,
    topk_index_stride_k,
    ragged_mem_index,
    ragged_mem_index_stride,
    ragged_mem_size,
    topk_mem_index,
    topk_mem_index_stride_b,
    topk_mem_index_stride_k,
    BLOCK_DMODEL: tl.constexpr,
):
    cur_index = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_DMODEL).to(tl.int64)
    topk_index_ptrs = topk_index + cur_index * topk_index_stride_b + offs_d * topk_index_stride_k
    topk_indices = tl.load(topk_index_ptrs)

    valid = (topk_indices >= 0) & (topk_indices < ragged_mem_size)
    dest_mem_index = ragged_mem_index + topk_indices.to(tl.int64) * ragged_mem_index_stride
    mem_index = tl.load(dest_mem_index, mask=valid, other=-1)
    tl.store(topk_mem_index + cur_index * topk_mem_index_stride_b + offs_d * topk_mem_index_stride_k, mem_index)


@torch.no_grad()
def trans_topk_index_to_mem_index(topk_index: torch.Tensor, ragged_mem_index: torch.Tensor):
    assert (
        topk_index.ndim == 2 and topk_index.shape[1] == 2048
    ), f"Expected 2D topk_index with shape[1]=2048, got {tuple(topk_index.shape)}"
    assert ragged_mem_index.ndim == 1, f"Expected 1D ragged_mem_index, got {tuple(ragged_mem_index.shape)}"

    topk_mem_index = torch.empty(topk_index.shape, dtype=topk_index.dtype, device=topk_index.device)
    if topk_index.shape[0] == 0:
        return topk_mem_index

    grid = (topk_index.shape[0],)

    _trans_topk_index_to_mem_index[grid](
        topk_index=topk_index,
        topk_index_stride_b=topk_index.stride(0),
        topk_index_stride_k=topk_index.stride(1),
        ragged_mem_index=ragged_mem_index,
        ragged_mem_index_stride=ragged_mem_index.stride(0),
        ragged_mem_size=ragged_mem_index.shape[0],
        topk_mem_index=topk_mem_index,
        topk_mem_index_stride_b=topk_mem_index.stride(0),
        topk_mem_index_stride_k=topk_mem_index.stride(1),
        BLOCK_DMODEL=2048,
        num_warps=8,
    )
    return topk_mem_index
