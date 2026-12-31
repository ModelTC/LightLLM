import torch

import triton
import triton.language as tl


@triton.jit
def _fwd_kernel_copy_kv_index_to_req(
    req_to_token_indexs,
    b_req_idx,
    b_seq_len,
    memindex,
    stride_req_to_token_b,
    stride_req_to_token_s,
    stride_b_req_idx,
    stride_b_seq_len,
    stride_memindex,
    max_reqs,
    max_seq_len,
):
    cur_index = tl.program_id(0)
    cur_req_idx = tl.load(b_req_idx + cur_index * stride_b_req_idx)
    cur_token_index = tl.load(memindex + cur_index * stride_memindex)
    cur_seq_len = tl.load(b_seq_len + cur_index * stride_b_seq_len)
    col = cur_seq_len - 1
    valid = (cur_req_idx >= 0) & (cur_req_idx < max_reqs) & (col >= 0) & (col < max_seq_len)
    dest_offset = req_to_token_indexs + cur_req_idx * stride_req_to_token_b + col * stride_req_to_token_s
    tl.store(dest_offset, cur_token_index, mask=valid)
    return


@torch.no_grad()
def copy_kv_index_to_req(req_to_token_indexs, b_req_idx, b_seq_len, memindex):
    assert req_to_token_indexs.ndim == 2
    assert b_req_idx.ndim == 1 and b_seq_len.ndim == 1 and memindex.ndim == 1
    seq_len = b_seq_len.shape[0]
    assert seq_len == memindex.shape[0] and b_req_idx.shape[0] == seq_len
    if seq_len == 0:
        return
    grid = (seq_len,)
    num_warps = 1

    _fwd_kernel_copy_kv_index_to_req[grid](
        req_to_token_indexs,
        b_req_idx,
        b_seq_len,
        memindex,
        req_to_token_indexs.stride(0),
        req_to_token_indexs.stride(1),
        b_req_idx.stride(0),
        b_seq_len.stride(0),
        memindex.stride(0),
        req_to_token_indexs.shape[0],
        req_to_token_indexs.shape[1],
        num_warps=num_warps,
        num_stages=1,
    )
    return


@triton.jit
def _fwd_kernel_select_kv_index_from_req(
    req_to_token_indexs,
    b_req_idx,
    b_seq_len,
    out_memindex,
    stride_req_to_token_b,
    stride_req_to_token_s,
    stride_b_req_idx,
    stride_b_seq_len,
    max_reqs,
    max_seq_len,
):
    cur_index = tl.program_id(0)
    cur_req_idx = tl.load(b_req_idx + cur_index * stride_b_req_idx)
    cur_seq_len = tl.load(b_seq_len + cur_index * stride_b_seq_len)
    col = cur_seq_len - 1
    valid = (cur_req_idx >= 0) & (cur_req_idx < max_reqs) & (col >= 0) & (col < max_seq_len)
    src_offset = req_to_token_indexs + cur_req_idx * stride_req_to_token_b + col * stride_req_to_token_s
    tl.store(out_memindex + cur_index, tl.load(src_offset, mask=valid, other=0))


@torch.no_grad()
def select_kv_index_from_req(req_to_token_indexs, b_req_idx, b_seq_len):
    """Select the one logical KV slot consumed by each decode row."""
    assert req_to_token_indexs.ndim == 2 and b_req_idx.ndim == 1 and b_seq_len.ndim == 1
    batch_size = b_req_idx.shape[0]
    assert b_seq_len.shape[0] == batch_size
    out_memindex = torch.empty((batch_size,), dtype=b_req_idx.dtype, device=b_req_idx.device)
    if batch_size == 0:
        return out_memindex
    _fwd_kernel_select_kv_index_from_req[(batch_size,)](
        req_to_token_indexs,
        b_req_idx,
        b_seq_len,
        out_memindex,
        req_to_token_indexs.stride(0),
        req_to_token_indexs.stride(1),
        b_req_idx.stride(0),
        b_seq_len.stride(0),
        req_to_token_indexs.shape[0],
        req_to_token_indexs.shape[1],
        num_warps=1,
        num_stages=1,
    )
    return out_memindex


@triton.jit
def _fwd_kernel_copy_kv_index_to_req_prefill(
    req_to_token_indexs,
    b_req_idx,
    b_seq_len,
    b_ready_cache_len,
    b_start_loc,
    memindex,
    stride_req_to_token_b,
    stride_req_to_token_s,
    stride_b_req_idx,
    stride_b_seq_len,
    stride_b_ready_cache_len,
    stride_b_start_loc,
    stride_memindex,
    max_reqs,
    max_seq_len,
    memindex_len,
    BLOCK: tl.constexpr,
):

    block_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    cur_req_idx = tl.load(b_req_idx + batch_index * stride_b_req_idx)
    cur_seq_len = tl.load(b_seq_len + batch_index * stride_b_seq_len)
    cur_ready_cache_len = tl.load(b_ready_cache_len + batch_index * stride_b_ready_cache_len)
    cur_start_loc = tl.load(b_start_loc + batch_index * stride_b_start_loc)
    copy_len = cur_seq_len - cur_ready_cache_len

    block_range = block_index * BLOCK + tl.arange(0, BLOCK)
    src_idx = cur_start_loc + block_range
    dst_col = cur_ready_cache_len + block_range
    block_mask = (
        (block_range < copy_len)
        & (src_idx >= 0)
        & (src_idx < memindex_len)
        & (cur_req_idx >= 0)
        & (cur_req_idx < max_reqs)
        & (dst_col >= 0)
        & (dst_col < max_seq_len)
    )
    cur_token_index = tl.load(memindex + src_idx * stride_memindex, mask=block_mask, other=0)
    dest_offset = req_to_token_indexs + cur_req_idx * stride_req_to_token_b + dst_col * stride_req_to_token_s
    tl.store(dest_offset, cur_token_index, mask=block_mask)

    return


def get_triton_config(max_q_seq_len: int) -> tuple[int, int]:
    if max_q_seq_len <= 512:
        return 256, 2
    elif max_q_seq_len <= 4096:
        return 512, 4
    else:
        return 1024, 8


@torch.no_grad()
def copy_kv_index_to_req_prefill(
    req_to_token_indexs: torch.Tensor,
    b_req_idx: torch.Tensor,
    b_seq_len: torch.Tensor,
    b_ready_cache_len: torch.Tensor,
    b_start_loc: torch.Tensor,
    memindex: torch.Tensor,
    max_q_seq_len: int,
):
    assert req_to_token_indexs.ndim == 2
    assert (
        b_req_idx.ndim == 1
        and b_seq_len.ndim == 1
        and b_ready_cache_len.ndim == 1
        and b_start_loc.ndim == 1
        and memindex.ndim == 1
    )
    batch_size = b_req_idx.shape[0]
    assert (
        b_seq_len.shape[0] == batch_size
        and b_ready_cache_len.shape[0] == batch_size
        and b_start_loc.shape[0] == batch_size
    )
    if batch_size == 0 or max_q_seq_len <= 0:
        return
    BLOCK, num_warps = get_triton_config(max_q_seq_len)
    grid = (triton.cdiv(max_q_seq_len, BLOCK), batch_size)
    num_warps = 1

    _fwd_kernel_copy_kv_index_to_req_prefill[grid](
        req_to_token_indexs,
        b_req_idx,
        b_seq_len,
        b_ready_cache_len,
        b_start_loc,
        memindex,
        req_to_token_indexs.stride(0),
        req_to_token_indexs.stride(1),
        b_req_idx.stride(0),
        b_seq_len.stride(0),
        b_ready_cache_len.stride(0),
        b_start_loc.stride(0),
        memindex.stride(0),
        req_to_token_indexs.shape[0],
        req_to_token_indexs.shape[1],
        memindex.shape[0],
        BLOCK=BLOCK,
        num_warps=num_warps,
        num_stages=1,
    )


@triton.jit
def _fwd_kernel_select_kv_index_from_req_prefill(
    req_to_token_indexs,
    b_req_idx,
    b_seq_len,
    b_ready_cache_len,
    b_start_loc,
    out_memindex,
    stride_req_to_token_b,
    stride_req_to_token_s,
    BLOCK: tl.constexpr,
):
    block_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    cur_req_idx = tl.load(b_req_idx + batch_index)
    cur_seq_len = tl.load(b_seq_len + batch_index)
    cur_ready_cache_len = tl.load(b_ready_cache_len + batch_index)
    cur_start_loc = tl.load(b_start_loc + batch_index)
    copy_len = cur_seq_len - cur_ready_cache_len

    block_range = block_index * BLOCK + tl.arange(0, BLOCK)
    block_mask = block_range < copy_len
    src_offset = (
        req_to_token_indexs
        + cur_req_idx * stride_req_to_token_b
        + (cur_ready_cache_len + block_range) * stride_req_to_token_s
    )
    memindex = tl.load(src_offset, mask=block_mask)
    tl.store(out_memindex + cur_start_loc + block_range, memindex, mask=block_mask)


@torch.no_grad()
def select_kv_index_from_req_prefill(
    req_to_token_indexs,
    b_req_idx,
    b_seq_len,
    b_ready_cache_len,
    b_start_loc,
    max_q_seq_len,
    token_num,
):
    """Select the logical KV slots consumed by the current prefill step."""
    out_memindex = torch.empty((token_num,), dtype=torch.int32, device=req_to_token_indexs.device)
    block, num_warps = get_triton_config(max_q_seq_len)
    grid = (triton.cdiv(max_q_seq_len, block), b_req_idx.shape[0])
    _fwd_kernel_select_kv_index_from_req_prefill[grid](
        req_to_token_indexs,
        b_req_idx,
        b_seq_len,
        b_ready_cache_len,
        b_start_loc,
        out_memindex,
        req_to_token_indexs.stride(0),
        req_to_token_indexs.stride(1),
        BLOCK=block,
        num_warps=num_warps,
        num_stages=1,
    )
    return out_memindex
