import torch
import triton
import triton.language as tl


def ple_gate(key, query, value, branches, mask=None):
    num_tokens, hidden_size = value.shape
    output = torch.empty_like(query)
    if num_tokens:
        _ple_gate_kernel[(num_tokens, branches)](
            key,
            query,
            value,
            mask,
            output,
            hidden_size,
            branches,
            mask is not None,
            triton.next_power_of_2(hidden_size),
            enable_fp_fusion=False,
        )
    return output


def add_ple_convolution_(conv_inputs, weight, b1_cu_q_seq_len, conv_input_history, dilation, gated):
    num_tokens, conv_channels = conv_inputs.shape
    if num_tokens:
        block_features = 256
        num_segments = conv_input_history.shape[0]
        _ple_conv_kernel[(num_tokens, triton.cdiv(conv_channels, block_features))](
            conv_inputs,
            gated,
            weight,
            b1_cu_q_seq_len,
            conv_input_history,
            gated,
            conv_channels,
            weight.shape[1],
            dilation,
            num_segments,
            num_segments.bit_length(),
            block_features,
            enable_fp_fusion=False,
        )


@triton.jit
def _ple_gate_kernel(
    key_ptr,
    query_ptr,
    value_ptr,
    token_mask_ptr,
    gated_ptr,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    HAS_TOKEN_MASK: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)
    col = tl.arange(0, BLOCK_HIDDEN)
    offset = token * NUM_STREAMS * HIDDEN_SIZE + branch * HIDDEN_SIZE + col
    key = tl.load(key_ptr + offset, col < HIDDEN_SIZE, other=0).to(tl.float32)
    query = tl.load(query_ptr + offset, col < HIDDEN_SIZE, other=0).to(tl.float32)

    product = (key * query).to(key_ptr.dtype.element_ty).to(tl.float32)
    dot = tl.sum(product, 0).to(key_ptr.dtype.element_ty).to(tl.float32)
    dot = (dot / tl.sqrt(HIDDEN_SIZE * 1.0)).to(key_ptr.dtype.element_ty).to(tl.float32)
    magnitude = tl.maximum(tl.abs(dot), 1e-6).to(key_ptr.dtype.element_ty).to(tl.float32)
    root = tl.sqrt(magnitude).to(key_ptr.dtype.element_ty).to(tl.float32)
    signed = tl.where(dot > 0, root, tl.where(dot < 0, -root, 0.0))
    gate = tl.sigmoid(signed).to(key_ptr.dtype.element_ty).to(tl.float32)
    value = tl.load(value_ptr + token * HIDDEN_SIZE + col, col < HIDDEN_SIZE, other=0).to(tl.float32)
    result = value * gate
    if HAS_TOKEN_MASK:
        keep = tl.load(token_mask_ptr + token)
        result = tl.where(keep, result, 0.0)
    tl.store(gated_ptr + offset, result, col < HIDDEN_SIZE)


@triton.jit
def _request_for_token(token_row, b1_cu_q_seq_len_ptr, NUM_SEGMENTS: tl.constexpr, SEARCH_STEPS: tl.constexpr):
    lo = tl.full((), 0, tl.int32)
    hi = tl.full((), NUM_SEGMENTS, tl.int32)
    for _ in tl.static_range(SEARCH_STEPS):
        mid = (lo + hi) // 2
        start = tl.load(b1_cu_q_seq_len_ptr + mid, mid < NUM_SEGMENTS, other=2147483647)
        right = start <= token_row
        active = lo < hi
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    request = tl.maximum(lo - 1, 0)
    return request, tl.load(b1_cu_q_seq_len_ptr + request)


@triton.jit
def _ple_conv_kernel(
    conv_inputs_ptr,
    gated_ptr,
    conv_weight_ptr,
    b1_cu_q_seq_len_ptr,
    conv_input_history_ptr,
    output_ptr,
    FEATURE_WIDTH: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_FEATURES + tl.arange(0, BLOCK_FEATURES)
    request, start = _request_for_token(token, b1_cu_q_seq_len_ptr, NUM_SEGMENTS, SEARCH_STEPS)
    history_len: tl.constexpr = (KERNEL_SIZE - 1) * DILATION
    position = token - start
    acc = tl.full((BLOCK_FEATURES,), 0, tl.float32)
    for tap in tl.static_range(KERNEL_SIZE):
        source = position - history_len + tap * DILATION
        current = tl.load(
            conv_inputs_ptr + (start + source) * FEATURE_WIDTH + col, (col < FEATURE_WIDTH) & (source >= 0), other=0
        )
        previous = tl.load(
            conv_input_history_ptr + (request.to(tl.int64) * history_len + history_len + source) * FEATURE_WIDTH + col,
            (col < FEATURE_WIDTH) & (source < 0),
            other=0,
        )
        value = tl.where(source >= 0, current, previous).to(tl.float32)
        weight = tl.load(conv_weight_ptr + col * KERNEL_SIZE + tap, col < FEATURE_WIDTH, other=0).to(tl.float32)
        acc = acc + value * weight

    conv = acc.to(conv_inputs_ptr.dtype.element_ty).to(tl.float32)
    activated = (conv * tl.sigmoid(conv)).to(conv_inputs_ptr.dtype.element_ty).to(tl.float32)
    gated = tl.load(gated_ptr + token * FEATURE_WIDTH + col, col < FEATURE_WIDTH, other=0).to(tl.float32)
    tl.store(output_ptr + token * FEATURE_WIDTH + col, gated + activated, col < FEATURE_WIDTH)
