import torch
import triton
import triton.language as tl


@triton.jit
def _mask_topk(
    topk_weights_ptr,
    topk_ids_ptr,
    token_mask_ptr,
    masked_weights_ptr,
    masked_ids_ptr,
    NUM_TOKENS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_ROUTES + tl.arange(0, BLOCK_ROUTES)
    valid = index < NUM_TOKENS * TOP_K
    active = tl.load(token_mask_ptr + index // TOP_K, valid, other=False)
    weights = tl.load(topk_weights_ptr + index, valid, other=0)
    ids = tl.load(topk_ids_ptr + index, valid, other=-1).to(masked_ids_ptr.dtype.element_ty)
    tl.store(masked_weights_ptr + index, tl.where(active, weights, 0), valid)
    tl.store(masked_ids_ptr + index, tl.where(active, ids, -1), valid)


def mask_topk(weights, ids, mask, index_dtype=None):
    index_dtype = ids.dtype if index_dtype is None else index_dtype
    output_weights = torch.empty_like(weights, memory_format=torch.contiguous_format)
    output_ids = torch.empty_like(ids, dtype=index_dtype, memory_format=torch.contiguous_format)
    _mask_topk[(triton.cdiv(ids.numel(), 128),)](
        weights.contiguous(),
        ids.contiguous(),
        mask.contiguous(),
        output_weights,
        output_ids,
        ids.shape[0],
        ids.shape[1],
        128,
        num_warps=4,
    )
    return output_weights, output_ids
