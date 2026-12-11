import torch
import triton
import triton.language as tl


@triton.jit
def _get_query_block(b1_cu_q_seq_len, batch_size, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    # Request b owns [cu[b] // BLOCK + b, cu[b + 1] // BLOCK + b + 1).
    # The extra block covers unaligned boundaries without padding to max_q_seq_len.
    if batch_size == 1:
        batch = 0
    else:
        batch = tl.full((), 0, tl.int32)
        # Keep the search tile independent of the scheduler's request count.
        lanes = tl.arange(0, 128)
        for first in range(0, batch_size, 128):
            batches = first + lanes
            q_ends = tl.load(b1_cu_q_seq_len + batches + 1, batches < batch_size, 0)
            block_ends = q_ends // BLOCK + batches + 1
            batch += tl.sum(((block >= block_ends) & (batches < batch_size)).to(tl.int32), 0)
    q_start = tl.load(b1_cu_q_seq_len + batch)
    q_end = tl.load(b1_cu_q_seq_len + batch + 1)
    local_block = block - (q_start // BLOCK + batch)
    return batch, q_start, q_end, local_block


@triton.jit
def _prefill_nsa_params(
    position_ids,
    b_req_idx,
    b1_cu_q_seq_len,
    b1_cu_kv_seq_len,
    q_kv_seq_len,
    q_req_idx,
    q_kv_start_loc,
    batch_size,
    BLOCK: tl.constexpr,
):
    batch, q_start, q_end, block = _get_query_block(b1_cu_q_seq_len, batch_size, BLOCK)
    rows = q_start + block * BLOCK + tl.arange(0, BLOCK)
    valid = rows < q_end
    tl.store(q_kv_seq_len + rows, tl.load(position_ids + rows, valid, 0) + 1, valid)
    tl.store(q_req_idx + rows, tl.load(b_req_idx + batch), valid)
    tl.store(q_kv_start_loc + rows, tl.load(b1_cu_kv_seq_len + batch), valid)


def prefill_nsa_params(position_ids, b_req_idx, b1_cu_q_seq_len, b1_cu_kv_seq_len):
    """Expand existing request metadata to query rows without visiting historical KV."""
    q_kv_seq_len, q_req_idx, q_kv_start_loc = [torch.empty_like(position_ids) for _ in range(3)]
    _prefill_nsa_params[(position_ids.numel() // 256 + b_req_idx.numel(),)](
        position_ids,
        b_req_idx,
        b1_cu_q_seq_len,
        b1_cu_kv_seq_len,
        q_kv_seq_len,
        q_req_idx,
        q_kv_start_loc,
        b_req_idx.numel(),
        BLOCK=256,
    )
    return q_kv_seq_len, q_req_idx, q_kv_start_loc
