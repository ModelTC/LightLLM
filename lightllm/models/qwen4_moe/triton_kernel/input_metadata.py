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
    active, key_lengths, visible = (torch.empty_like(requests) for _ in range(3))
    token_mask = requests.new_empty((batch,), dtype=torch.bool)
    _build_decode_metadata[(1,)](
        b_req_idx_ptr=requests,
        b_seq_len_ptr=lengths,
        b1_cu_q_seq_len_ptr=b1_cu_q_seq_len,
        active_req_idx_ptr=active,
        active_kv_seq_len_ptr=key_lengths,
        q_kv_seq_len_ptr=visible,
        token_mask_ptr=token_mask,
        BATCH_SIZE=batch,
        HOLD_REQUEST_ID=hold_request,
        BLOCK_TOKENS=triton.next_power_of_2(batch),
    )
    return b1_cu_q_seq_len, active, key_lengths, requests, visible, token_mask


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
def _gather_qsa_cos_sin_kernel(
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_cos_ptr,
    out_sin_ptr,
    num_tokens,
    stride_cos_row,
    stride_sin_row,
    stride_pos_axis,
    stride_cos_dim: tl.constexpr,
    stride_sin_dim: tl.constexpr,
    stride_pos_t: tl.constexpr,
    HALF_DIM: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    IS_INTERLEAVED: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    row = index // HALF_DIM
    col = index % HALF_DIM
    valid = row < num_tokens
    if IS_INTERLEAVED:
        height = (col % 3 == 1) & (col < 3 * SECTION_H)
        width = (col % 3 == 2) & (col < 3 * SECTION_W)
    else:
        height = (SECTION_T <= col) & (col < SECTION_T + SECTION_H)
        width = SECTION_T + SECTION_H <= col
    axis = tl.where(height, 1, tl.where(width, 2, 0))
    pos = tl.load(pos_ptr + axis * stride_pos_axis + row * stride_pos_t, mask=valid, other=0).to(tl.int64)
    c = tl.load(cos_ptr + pos * stride_cos_row + col * stride_cos_dim, mask=valid, other=0)
    s = tl.load(sin_ptr + pos * stride_sin_row + col * stride_sin_dim, mask=valid, other=0)
    tl.store(out_cos_ptr + index, c, mask=valid)
    tl.store(out_sin_ptr + index, s, mask=valid)


@torch.no_grad()
def gather_qsa_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    mrope_section: tuple[int, int, int],
    is_interleaved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather QSA angles from [3, T] positions during image prefill."""
    num_tokens = positions.shape[1]
    half_dim = cos.shape[1]
    out_cos = cos.new_empty((num_tokens, half_dim))
    out_sin = torch.empty_like(out_cos)
    if num_tokens == 0:
        return out_cos, out_sin
    _gather_qsa_cos_sin_kernel[(triton.cdiv(num_tokens * half_dim, 256),)](
        cos,
        sin,
        positions,
        out_cos,
        out_sin,
        num_tokens,
        cos.stride(0),
        sin.stride(0),
        positions.stride(0),
        stride_cos_dim=cos.stride(1),
        stride_sin_dim=sin.stride(1),
        stride_pos_t=positions.stride(1),
        HALF_DIM=half_dim,
        SECTION_T=mrope_section[0],
        SECTION_H=mrope_section[1],
        SECTION_W=mrope_section[2],
        IS_INTERLEAVED=is_interleaved,
        BLOCK_ELEMENTS=256,
    )
    return out_cos, out_sin
