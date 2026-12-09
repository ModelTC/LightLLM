import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.gen_nsa_ks_ke import gen_same_req_mark


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit
def _minimum(a, b):
    return tl.minimum(a, b)


@triton.jit
def _build_decode_metadata(
    b_req_idx_ptr,
    b_seq_len_ptr,
    b1_cu_q_seq_len_ptr,
    active_req_idx_ptr,
    active_kv_seq_len_ptr,
    q_req_idx_ptr,
    q_kv_seq_len_ptr,
    token_mask_ptr,
    BATCH_SIZE: tl.constexpr,
    HOLD_REQUEST_ID: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    row = tl.arange(0, BLOCK_TOKENS)
    valid = row < BATCH_SIZE
    request = tl.load(b_req_idx_ptr + row, valid, -1)
    previous = tl.load(b_req_idx_ptr + row - 1, (row > 0) & valid, -1)
    following = tl.load(b_req_idx_ptr + row + 1, row + 1 < BATCH_SIZE, -1)
    first = (row == 0) | (request != previous) | (request == HOLD_REQUEST_ID)
    last = (row == BATCH_SIZE - 1) | (request != following) | (request == HOLD_REQUEST_ID)
    start = tl.associative_scan(tl.where(first, row, 0), 0, _maximum)
    end = tl.associative_scan(tl.where(last, row, BATCH_SIZE), 0, _minimum, reverse=True)
    length = tl.load(b_seq_len_ptr + row, valid, 0)
    last_length = tl.load(b_seq_len_ptr + end, valid & (end < BATCH_SIZE), 0)
    active = last & (request != HOLD_REQUEST_ID)
    tl.store(b1_cu_q_seq_len_ptr + row, start, valid)
    tl.store(b1_cu_q_seq_len_ptr + BATCH_SIZE, BATCH_SIZE)
    tl.store(active_req_idx_ptr + row, tl.where(active, request, -1), valid)
    tl.store(active_kv_seq_len_ptr + row, tl.where(active, length, 0), valid)
    tl.store(q_req_idx_ptr + row, request, valid)
    tl.store(q_kv_seq_len_ptr + row, tl.where(request != HOLD_REQUEST_ID, last_length - end + row, 0), valid)
    tl.store(token_mask_ptr + row, request != HOLD_REQUEST_ID, valid)


@triton.jit
def _build_prefill_metadata(
    b_req_idx_ptr,
    b_seq_len_ptr,
    b1_cu_q_seq_len_ptr,
    active_req_idx_ptr,
    active_kv_seq_len_ptr,
    q_req_idx_ptr,
    q_kv_seq_len_ptr,
    token_mask_ptr,
    HOLD_REQUEST_ID: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(b_req_idx_ptr + row)
    start = tl.load(b1_cu_q_seq_len_ptr + row)
    end = tl.load(b1_cu_q_seq_len_ptr + row + 1)
    count = end - start
    length = tl.load(b_seq_len_ptr + row)
    active = (request != HOLD_REQUEST_ID) & (count > 0)
    tl.store(active_req_idx_ptr + row, tl.where(active, request, -1))
    tl.store(active_kv_seq_len_ptr + row, tl.where(active, length, 0))
    for first in range(0, tl.cdiv(count, BLOCK_TOKENS)):
        offset = first * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        mask = offset < count
        tl.store(q_req_idx_ptr + start + offset, request, mask)
        tl.store(q_kv_seq_len_ptr + start + offset, tl.where(active, length - count + offset + 1, 0), mask)
        tl.store(token_mask_ptr + start + offset, active, mask)


def build_qwen4_decode_metadata(requests, lengths, hold_request):
    batch = requests.numel()
    b1_cu_q_seq_len = requests.new_empty((batch + 1,), dtype=torch.int32)
    active, key_lengths, query_rows, visible = (torch.empty_like(requests) for _ in range(4))
    token_mask = requests.new_empty((batch,), dtype=torch.bool)
    _build_decode_metadata[(1,)](
        b_req_idx_ptr=requests,
        b_seq_len_ptr=lengths,
        b1_cu_q_seq_len_ptr=b1_cu_q_seq_len,
        active_req_idx_ptr=active,
        active_kv_seq_len_ptr=key_lengths,
        q_req_idx_ptr=query_rows,
        q_kv_seq_len_ptr=visible,
        token_mask_ptr=token_mask,
        BATCH_SIZE=batch,
        HOLD_REQUEST_ID=hold_request,
        BLOCK_TOKENS=triton.next_power_of_2(batch),
    )
    return b1_cu_q_seq_len, active, key_lengths, query_rows, visible, token_mask


def build_qwen4_prefill_metadata(requests, lengths, query_lengths, token_count, hold_request, segment_capacity):
    batch = requests.numel()
    capacity = batch if segment_capacity is None else segment_capacity
    b1_cu_q_seq_len = torch.full((capacity + 1,), token_count, dtype=torch.int32, device=requests.device)
    b1_cu_q_seq_len[:1].zero_()
    active = torch.full((capacity,), -1, dtype=torch.int32, device=requests.device)
    key_lengths = torch.zeros_like(active)
    query_rows = torch.empty(token_count, dtype=torch.int32, device=requests.device)
    visible = torch.empty_like(query_rows)
    token_mask = torch.empty(token_count, dtype=torch.bool, device=requests.device)
    marks = gen_same_req_mark(requests, hold_req_idx=hold_request)
    counts = torch.where(marks > 0, query_lengths + marks - 1, 0)
    torch.cumsum(counts, dim=0, dtype=torch.int32, out=b1_cu_q_seq_len[1 : batch + 1])
    _build_prefill_metadata[(batch,)](
        b_req_idx_ptr=requests,
        b_seq_len_ptr=lengths,
        b1_cu_q_seq_len_ptr=b1_cu_q_seq_len,
        active_req_idx_ptr=active,
        active_kv_seq_len_ptr=key_lengths,
        q_req_idx_ptr=query_rows,
        q_kv_seq_len_ptr=visible,
        token_mask_ptr=token_mask,
        HOLD_REQUEST_ID=hold_request,
        BLOCK_TOKENS=256,
    )
    return b1_cu_q_seq_len, active, key_lengths, query_rows, visible, token_mask


@triton.jit
def _combine_mrope(
    cos_ptr,
    sin_ptr,
    pos_ptr,
    output_cos_ptr,
    output_sin_ptr,
    num_tokens,
    HALF_ROTARY_DIM: tl.constexpr,
    COS_ROW_STRIDE,
    COS_DIM_STRIDE: tl.constexpr,
    SIN_ROW_STRIDE,
    SIN_DIM_STRIDE: tl.constexpr,
    POS_AXIS_STRIDE,
    POS_TOKEN_STRIDE: tl.constexpr,
    HEIGHT_SECTION: tl.constexpr,
    WIDTH_SECTION: tl.constexpr,
    HAS_MROPE_AXES: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    row, col = index // (2 * HALF_ROTARY_DIM), index % HALF_ROTARY_DIM
    valid = row < num_tokens
    axis = tl.full((BLOCK_ELEMENTS,), 0, tl.int32)
    if HAS_MROPE_AXES:
        height = (col % 3 == 1) & (col < 3 * HEIGHT_SECTION)
        width = (col % 3 == 2) & (col < 3 * WIDTH_SECTION)
        axis = tl.where(height, 1, tl.where(width, 2, 0))
    pos = tl.load(pos_ptr + axis * POS_AXIS_STRIDE + row * POS_TOKEN_STRIDE, valid, 0).to(tl.int64)
    cosine = tl.load(cos_ptr + pos * COS_ROW_STRIDE + col * COS_DIM_STRIDE, valid, 0)
    sine = tl.load(sin_ptr + pos * SIN_ROW_STRIDE + col * SIN_DIM_STRIDE, valid, 0)
    tl.store(output_cos_ptr + index, cosine, valid)
    tl.store(output_sin_ptr + index, sine, valid)


def combine_mrope(cos_table: torch.Tensor, sin_table: torch.Tensor, positions: torch.Tensor, sections):
    num_tokens = positions.shape[-1]
    half_rotary_dim = cos_table.shape[1]
    out_cos = cos_table.new_empty((num_tokens, 2 * half_rotary_dim))
    out_sin = torch.empty_like(out_cos)
    if num_tokens == 0:
        return out_cos, out_sin
    has_axes = positions.ndim == 2
    _combine_mrope[(triton.cdiv(num_tokens * 2 * half_rotary_dim, 256),)](
        cos_table,
        sin_table,
        positions,
        out_cos,
        out_sin,
        num_tokens,
        half_rotary_dim,
        cos_table.stride(0),
        cos_table.stride(1),
        sin_table.stride(0),
        sin_table.stride(1),
        positions.stride(0) if has_axes else 0,
        positions.stride(-1),
        sections[1] if has_axes else 0,
        sections[2] if has_axes else 0,
        has_axes,
        256,
    )
    return out_cos, out_sin
