"""Qwen4 PLE 门控、直接读取持久化历史窗口的因果空洞卷积，以及历史窗口原地滑动更新算子。"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def ple_gate(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    branches: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens, hidden_size = value.shape
    output = torch.empty_like(query)
    if num_tokens:
        _ple_gate_kernel[(num_tokens, branches)](
            key_ptr=key,
            query_ptr=query,
            value_ptr=value,
            token_mask_ptr=mask,
            gated_ptr=output,
            HIDDEN_SIZE=hidden_size,
            NUM_STREAMS=branches,
            HAS_TOKEN_MASK=mask is not None,
            BLOCK_HIDDEN=triton.next_power_of_2(hidden_size),
            enable_fp_fusion=False,
        )
    return output


def add_ple_convolution_(
    *,
    conv_inputs: torch.Tensor,
    weight: torch.Tensor,
    b1_cu_q_seq_len: torch.Tensor,
    active_req_idx: torch.Tensor,
    active_kv_seq_len: torch.Tensor,
    request_conv_history: torch.Tensor,
    mtp_state_index: torch.Tensor | None,
    reset_empty_prefix: bool,
    dilation: int,
    gated: torch.Tensor,
) -> None:
    """直接读取 PLEState 持久化槽位的前置历史执行空洞因果卷积，并将结果加到 gated 上。"""
    num_tokens, conv_channels = conv_inputs.shape
    assert (
        request_conv_history.stride(1) == conv_channels and request_conv_history.stride(2) == 1
    ), "request_conv_history must have contiguous [history, channels] layout"
    if num_tokens:
        block_features = 256
        num_segments = active_req_idx.numel()
        _ple_conv_kernel[(num_tokens, triton.cdiv(conv_channels, block_features))](
            conv_inputs_ptr=conv_inputs,
            gated_ptr=gated,
            conv_weight_ptr=weight,
            b1_cu_q_seq_len_ptr=b1_cu_q_seq_len,
            active_req_idx_ptr=active_req_idx,
            active_kv_seq_len_ptr=active_kv_seq_len,
            request_conv_history_ptr=request_conv_history,
            mtp_state_index_ptr=mtp_state_index,
            output_ptr=gated,
            REQUEST_HISTORY_STRIDE=request_conv_history.stride(0),
            FEATURE_WIDTH=conv_channels,
            KERNEL_SIZE=weight.shape[1],
            DILATION=dilation,
            NUM_SEGMENTS=num_segments,
            SEARCH_STEPS=num_segments.bit_length(),
            RESET_EMPTY_PREFIX=reset_empty_prefix,
            BLOCK_FEATURES=block_features,
            enable_fp_fusion=False,
        )


def update_ple_history(
    *,
    inputs: torch.Tensor,
    b1_cu_q_seq_len: torch.Tensor,
    active_requests: torch.Tensor,
    active_kv_seq_lengths: torch.Tensor,
    request_history: torch.Tensor,
    history_len: int,
    mtp_state_index: torch.Tensor | None,
    reset_empty_prefix: bool,
    speculative: bool,
) -> None:
    """按列分块直接在持久化请求槽位上左移并写入本步新的 PLE 卷积输入历史。"""
    conv_channels = inputs.shape[-1]
    assert (
        request_history.stride(1) == conv_channels and request_history.stride(2) == 1
    ), "request_history must have contiguous [history, channels] layout"
    if active_requests.numel() and conv_channels:
        block_cols = 256
        grid = (active_requests.numel(), triton.cdiv(conv_channels, block_cols))
        _update_ple_history_kernel[grid](
            input_ptr=inputs,
            b1_cu_q_seq_len_ptr=b1_cu_q_seq_len,
            active_req_idx_ptr=active_requests,
            active_kv_seq_len_ptr=active_kv_seq_lengths,
            request_history_ptr=request_history,
            mtp_state_index_ptr=mtp_state_index,
            HISTORY_LEN=history_len,
            CONV_CHANNELS=conv_channels,
            REQUEST_HISTORY_STRIDE=request_history.stride(0),
            RESET_EMPTY_PREFIX=reset_empty_prefix,
            SPECULATIVE=speculative,
            BLOCK_COLS=block_cols,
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
    active_req_idx_ptr,
    active_kv_seq_len_ptr,
    request_conv_history_ptr,
    mtp_state_index_ptr,
    output_ptr,
    REQUEST_HISTORY_STRIDE: tl.constexpr,
    FEATURE_WIDTH: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    RESET_EMPTY_PREFIX: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_FEATURES + tl.arange(0, BLOCK_FEATURES)
    segment, start = _request_for_token(token, b1_cu_q_seq_len_ptr, NUM_SEGMENTS, SEARCH_STEPS)
    req_slot = tl.load(active_req_idx_ptr + segment).to(tl.int64)
    has_history = req_slot >= 0
    if RESET_EMPTY_PREFIX:
        end = tl.load(b1_cu_q_seq_len_ptr + segment + 1)
        kv_len = tl.load(active_kv_seq_len_ptr + segment)
        has_history = has_history & ((end - start) != kv_len)
    history_start = req_slot * REQUEST_HISTORY_STRIDE
    if mtp_state_index_ptr is not None:
        history_start += tl.load(mtp_state_index_ptr + req_slot, has_history, other=0).to(tl.int64) * FEATURE_WIDTH
    history_len: tl.constexpr = (KERNEL_SIZE - 1) * DILATION
    position = token - start
    acc = tl.full((BLOCK_FEATURES,), 0, tl.float32)
    for tap in tl.static_range(KERNEL_SIZE):
        source = position - history_len + tap * DILATION
        current = tl.load(
            conv_inputs_ptr + (start + source) * FEATURE_WIDTH + col, (col < FEATURE_WIDTH) & (source >= 0), other=0
        )
        previous = tl.load(
            request_conv_history_ptr + history_start + (history_len + source) * FEATURE_WIDTH + col,
            (col < FEATURE_WIDTH) & (source < 0) & has_history,
            other=0,
        )
        value = tl.where(source >= 0, current, previous).to(tl.float32)
        weight = tl.load(conv_weight_ptr + col * KERNEL_SIZE + tap, col < FEATURE_WIDTH, other=0).to(tl.float32)
        acc = acc + value * weight

    conv = acc.to(conv_inputs_ptr.dtype.element_ty).to(tl.float32)
    activated = (conv * tl.sigmoid(conv)).to(conv_inputs_ptr.dtype.element_ty).to(tl.float32)
    gated = tl.load(gated_ptr + token * FEATURE_WIDTH + col, col < FEATURE_WIDTH, other=0).to(tl.float32)
    tl.store(output_ptr + token * FEATURE_WIDTH + col, gated + activated, col < FEATURE_WIDTH)


@triton.jit
def _update_ple_history_kernel(
    input_ptr,
    b1_cu_q_seq_len_ptr,
    active_req_idx_ptr,
    active_kv_seq_len_ptr,
    request_history_ptr,
    mtp_state_index_ptr,
    HISTORY_LEN: tl.constexpr,
    CONV_CHANNELS: tl.constexpr,
    REQUEST_HISTORY_STRIDE: tl.constexpr,
    RESET_EMPTY_PREFIX: tl.constexpr,
    SPECULATIVE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    segment = tl.program_id(0).to(tl.int64)
    request = tl.load(active_req_idx_ptr + segment).to(tl.int64)
    if request >= 0:
        start = tl.load(b1_cu_q_seq_len_ptr + segment).to(tl.int64)
        end = tl.load(b1_cu_q_seq_len_ptr + segment + 1).to(tl.int64)
        count = end - start
        if count > 0:
            col = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
            col_mask = col < CONV_CHANNELS
            has_prefix = tl.full((), 1, dtype=tl.int1)
            if RESET_EMPTY_PREFIX:
                kv_len = tl.load(active_kv_seq_len_ptr + segment).to(tl.int64)
                has_prefix = count != kv_len
            mtp_offset = tl.zeros((), dtype=tl.int64)
            if mtp_state_index_ptr is not None:
                mtp_offset = tl.load(mtp_state_index_ptr + request, has_prefix, other=0).to(tl.int64)
            if SPECULATIVE:
                # MTP 必定保留当前步基准 token，可直接丢弃最旧 1 行历史并写入全部验证输入；
                # 单 CTA 内按 dst_row 递增覆写，且 mtp_offset + first_row >= 1 保证源行恒大于目标行。
                first_row = tl.full((), 1, dtype=tl.int64)
                write_rows = HISTORY_LEN + count - 1
            else:
                first_row = count
                write_rows = tl.full((), HISTORY_LEN, dtype=tl.int64)
            request_base = request * REQUEST_HISTORY_STRIDE
            for dst_row in range(write_rows):
                source_row = first_row + dst_row
                from_prefix = source_row < HISTORY_LEN
                old = tl.load(
                    request_history_ptr + request_base + (mtp_offset + source_row) * CONV_CHANNELS + col,
                    col_mask & from_prefix & has_prefix,
                    other=0,
                )
                new = tl.load(
                    input_ptr + (start + source_row - HISTORY_LEN) * CONV_CHANNELS + col,
                    col_mask & (~from_prefix),
                    other=0,
                ).to(request_history_ptr.dtype.element_ty)
                tl.store(
                    request_history_ptr + request_base + dst_row * CONV_CHANNELS + col,
                    tl.where(from_prefix, old, new),
                    col_mask,
                )
