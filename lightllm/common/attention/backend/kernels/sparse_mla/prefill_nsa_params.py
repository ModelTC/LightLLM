import torch
import triton
import triton.language as tl


@triton.jit
def _get_query_block(b1_cu_q_seq_len, stride_cu_q, batch_size, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    # Request b owns [cu[b] // BLOCK + b, cu[b + 1] // BLOCK + b + 1).
    # The extra block covers unaligned boundaries without padding to max_q_seq_len.
    if batch_size == 1:
        batch = tl.full((), 0, tl.int32)
    else:
        batch = tl.full((), 0, tl.int32)
        # Keep the search tile independent of the scheduler's request count.
        lanes = tl.arange(0, 128)
        for first in range(0, batch_size, 128):
            batches = first + lanes
            q_ends = tl.load(
                b1_cu_q_seq_len + (batches + 1).to(tl.int64) * stride_cu_q,
                batches < batch_size,
                0,
            )
            block_ends = q_ends // BLOCK + batches + 1
            batch += tl.sum(((block >= block_ends) & (batches < batch_size)).to(tl.int32), 0)
    batch_i64 = batch.to(tl.int64)
    q_start = tl.load(b1_cu_q_seq_len + batch_i64 * stride_cu_q)
    q_end = tl.load(b1_cu_q_seq_len + (batch_i64 + 1) * stride_cu_q)
    local_block = block - (q_start // BLOCK + batch)
    return batch_i64, q_start, q_end, local_block


@triton.jit
def _prefill_nsa_params(
    position_ids,
    b_req_idx,
    b1_cu_q_seq_len,
    b1_cu_kv_seq_len,
    q_kv_seq_len,
    q_req_idx,
    q_kv_start_loc,
    stride_pos,
    stride_req,
    stride_cu_q,
    stride_cu_kv,
    num_tokens,
    batch_size,
    BLOCK: tl.constexpr,
):
    batch, q_start, q_end, block = _get_query_block(b1_cu_q_seq_len, stride_cu_q, batch_size, BLOCK)
    rows = (q_start + block * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    valid = (rows >= q_start) & (rows < q_end) & (rows >= 0) & (rows < num_tokens)
    pos = tl.load(position_ids + rows * stride_pos, valid, 0)
    tl.store(q_kv_seq_len + rows, pos + 1, valid)
    tl.store(q_req_idx + rows, tl.load(b_req_idx + batch * stride_req), valid)
    tl.store(q_kv_start_loc + rows, tl.load(b1_cu_kv_seq_len + batch * stride_cu_kv), valid)


def prefill_nsa_params(position_ids, b_req_idx, b1_cu_q_seq_len, b1_cu_kv_seq_len):
    """Expand existing request metadata to query rows without visiting historical KV."""
    assert position_ids.ndim == 1, f"position_ids must be 1D, got shape {tuple(position_ids.shape)}"
    assert b_req_idx.ndim == 1, f"b_req_idx must be 1D, got shape {tuple(b_req_idx.shape)}"
    assert b1_cu_q_seq_len.ndim == 1, f"b1_cu_q_seq_len must be 1D, got shape {tuple(b1_cu_q_seq_len.shape)}"
    assert b1_cu_kv_seq_len.ndim == 1, f"b1_cu_kv_seq_len must be 1D, got shape {tuple(b1_cu_kv_seq_len.shape)}"

    batch_size = b_req_idx.numel()
    num_tokens = position_ids.numel()
    assert (
        b1_cu_q_seq_len.numel() == batch_size + 1
    ), f"b1_cu_q_seq_len length {b1_cu_q_seq_len.numel()} must equal batch_size + 1 ({batch_size + 1})"
    assert (
        b1_cu_kv_seq_len.numel() >= batch_size
    ), f"b1_cu_kv_seq_len length {b1_cu_kv_seq_len.numel()} must be >= batch_size ({batch_size})"

    q_kv_seq_len, q_req_idx, q_kv_start_loc = [
        torch.empty_like(position_ids, memory_format=torch.contiguous_format) for _ in range(3)
    ]
    if batch_size == 0 or num_tokens == 0:
        return q_kv_seq_len, q_req_idx, q_kv_start_loc

    _prefill_nsa_params[(num_tokens // 256 + batch_size,)](
        position_ids,
        b_req_idx,
        b1_cu_q_seq_len,
        b1_cu_kv_seq_len,
        q_kv_seq_len,
        q_req_idx,
        q_kv_start_loc,
        position_ids.stride(0),
        b_req_idx.stride(0),
        b1_cu_q_seq_len.stride(0),
        b1_cu_kv_seq_len.stride(0),
        num_tokens,
        batch_size,
        BLOCK=256,
    )
    return q_kv_seq_len, q_req_idx, q_kv_start_loc
