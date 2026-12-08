import triton
import triton.language as tl


def gather_ple_history(
    active_req_indices,
    b1_cu_q_seq_len,
    active_kv_seq_lengths,
    conv_input_history,
    history_len,
    mtp_state_index,
    reset_empty_prefix,
):
    num_segments = active_req_indices.numel()
    conv_channels = conv_input_history.shape[-1]
    segment_conv_input_history = conv_input_history.new_empty((num_segments, history_len, conv_channels))
    conv_history_elements = history_len * conv_channels
    if num_segments and conv_history_elements:
        block_elements = 512
        _gather_ple_history_kernel[(num_segments, triton.cdiv(conv_history_elements, block_elements))](
            active_req_indices,
            b1_cu_q_seq_len,
            active_kv_seq_lengths,
            conv_input_history,
            mtp_state_index,
            segment_conv_input_history,
            conv_history_elements,
            conv_input_history.stride(0),
            conv_channels,
            reset_empty_prefix,
            block_elements,
        )
    return segment_conv_input_history


def update_ple_history(segment_history, inputs, b1_cu_q_seq_len, active_requests, request_history, speculative):
    _, history_len, conv_channels = segment_history.shape
    request_stride = request_history.stride(0)
    write_elements = request_stride if speculative else history_len * conv_channels
    if active_requests.numel() and write_elements:
        grid = (active_requests.numel(), triton.cdiv(write_elements, 256))
        _update_ple_history_kernel[grid](
            segment_history,
            inputs,
            b1_cu_q_seq_len,
            active_requests,
            request_history,
            history_len,
            conv_channels,
            request_stride,
            speculative,
            256,
        )


def commit_ple_history(mtp_state_index, req_indices, accepted_steps):
    num_requests = req_indices.numel()
    _commit_ple_history_kernel[(triton.cdiv(num_requests, 128),)](
        mtp_state_index, req_indices, accepted_steps, num_requests, mtp_state_index.numel() - 1, 128
    )


@triton.jit
def _gather_ple_history_kernel(
    active_req_idx_ptr,
    b1_cu_q_seq_len_ptr,
    active_kv_seq_len_ptr,
    request_conv_input_history_ptr,
    mtp_state_index_ptr,
    segment_conv_input_history_ptr,
    CONV_HISTORY_ELEMENTS: tl.constexpr,
    REQUEST_HISTORY_STRIDE: tl.constexpr,
    CONV_CHANNELS: tl.constexpr,
    RESET_EMPTY_PREFIX: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    segment, conv_block = tl.program_id(0), tl.program_id(1)
    request = tl.load(active_req_idx_ptr + segment).to(tl.int64)
    active = request >= 0
    if RESET_EMPTY_PREFIX:
        q_seq_len = tl.load(b1_cu_q_seq_len_ptr + segment + 1) - tl.load(b1_cu_q_seq_len_ptr + segment)
        active = active & (q_seq_len != tl.load(active_kv_seq_len_ptr + segment))
    history_start = request * REQUEST_HISTORY_STRIDE
    if mtp_state_index_ptr is not None:
        history_start += tl.load(mtp_state_index_ptr + request, active, other=0) * CONV_CHANNELS
    col = conv_block * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    values = tl.load(
        request_conv_input_history_ptr + history_start + col,
        active & (col < CONV_HISTORY_ELEMENTS),
        0,
    )
    tl.store(
        segment_conv_input_history_ptr + segment.to(tl.int64) * CONV_HISTORY_ELEMENTS + col,
        values,
        col < CONV_HISTORY_ELEMENTS,
    )


@triton.jit
def _update_ple_history_kernel(
    segment_history_ptr,
    input_ptr,
    b1_cu_q_seq_len_ptr,
    active_req_idx_ptr,
    request_history_ptr,
    HISTORY_LEN: tl.constexpr,
    CONV_CHANNELS: tl.constexpr,
    REQUEST_HISTORY_STRIDE: tl.constexpr,
    SPECULATIVE: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    segment = tl.program_id(0).to(tl.int64)
    request = tl.load(active_req_idx_ptr + segment).to(tl.int64)
    if request >= 0:
        start = tl.load(b1_cu_q_seq_len_ptr + segment).to(tl.int64)
        end = tl.load(b1_cu_q_seq_len_ptr + segment + 1).to(tl.int64)
        history_elements: tl.constexpr = HISTORY_LEN * CONV_CHANNELS
        if SPECULATIVE:
            # MTP always keeps the current token, so the oldest history row can be dropped now.
            first_row = 1
            write_elements = (HISTORY_LEN + end - start - 1) * CONV_CHANNELS
        else:
            first_row = end - start
            write_elements = history_elements
        offset = tl.program_id(1) * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
        source = first_row * CONV_CHANNELS + offset
        valid = offset < write_elements
        from_prefix = source < history_elements
        old = tl.load(segment_history_ptr + segment * history_elements + source, valid & from_prefix, other=0)
        new = tl.load(input_ptr + (start - HISTORY_LEN) * CONV_CHANNELS + source, valid & ~from_prefix, other=0).to(
            request_history_ptr.dtype.element_ty
        )
        tl.store(
            request_history_ptr + request * REQUEST_HISTORY_STRIDE + offset, tl.where(from_prefix, old, new), valid
        )


@triton.jit
def _commit_ple_history_kernel(
    mtp_state_index_ptr,
    req_indices_ptr,
    accepted_steps_ptr,
    num_requests,
    HOLD_REQUEST_ID: tl.constexpr,
    BLOCK_REQUESTS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_REQUESTS + tl.arange(0, BLOCK_REQUESTS)
    valid = row < num_requests
    request = tl.load(req_indices_ptr + row, valid, HOLD_REQUEST_ID)
    accepted = tl.load(accepted_steps_ptr + row, valid, 1)
    tl.store(mtp_state_index_ptr + request, accepted - 1, valid & (request != HOLD_REQUEST_ID))
