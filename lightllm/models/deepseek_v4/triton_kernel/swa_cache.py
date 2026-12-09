"""SWA 物理索引与 prefill workspace 的布局准备和前缀搬运。"""

import torch
import triton
import triton.language as tl


@triton.jit
def get_swa_token_index(
    req_idx,
    position,
    prefill_token_ranges,
    swa_prefill_workspace_offsets,
    SWA_CAPACITY_TOKENS: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    SWA_PAGE_TOKEN_NUM: tl.constexpr,
    HOLD_REQUEST_ID: tl.constexpr,
    HOLD_SWA_SLOT: tl.constexpr,
    IS_PREFILL: tl.constexpr,
):
    slot = req_idx * SWA_CAPACITY_TOKENS + position % SWA_CAPACITY_TOKENS
    if IS_PREFILL:
        ready = tl.load(prefill_token_ranges + req_idx * 2)
        first = tl.maximum(0, ready - SLIDING_WINDOW + 1) // SWA_PAGE_TOKEN_NUM * SWA_PAGE_TOKEN_NUM
        workspace = tl.load(swa_prefill_workspace_offsets + req_idx)
        slot = workspace + position - first
    return tl.where(req_idx == HOLD_REQUEST_ID, HOLD_SWA_SLOT + position % SWA_PAGE_TOKEN_NUM, slot)


def get_swa_token_indices(swa_state, req_idx, position_ids, *, prefill_state=None):
    config = swa_state.config
    swa_token_indices = req_idx * swa_state.swa_capacity_tokens + position_ids % swa_state.swa_capacity_tokens
    hold_slot = swa_state.HOLD_SWA_SLOT
    if prefill_state is not None:
        ready = prefill_state.prefill_token_ranges[req_idx, 0]
        first = (ready - config.window_size + 1).clamp_min(0) // config.page_token_size * config.page_token_size
        workspace = prefill_state.swa_prefill_workspace_offsets[req_idx]
        swa_token_indices = workspace + position_ids - first
        hold_slot = prefill_state.HOLD_SWA_SLOT
    return torch.where(
        torch.as_tensor(req_idx, device=position_ids.device) == swa_state.HOLD_REQUEST_ID,
        hold_slot + position_ids % config.page_token_size,
        swa_token_indices,
    )


@triton.jit(do_not_specialize=["batch_size"])
def _prepare_swa_prefill_workspace_kernel(
    prefill_token_ranges,
    swa_prefill_workspace_offsets,
    b_req_idx,
    b_ready_cache_len,
    b_seq_len,
    batch_size,
    SLIDING_WINDOW: tl.constexpr,
    SWA_PAGE_TOKEN_NUM: tl.constexpr,
    HOLD_REQUEST_ID: tl.constexpr,
    swa_workspace_base,
    BLOCK: tl.constexpr,
):
    batch = tl.arange(0, BLOCK)
    valid = batch < batch_size
    req_idx = tl.load(b_req_idx + batch, valid, HOLD_REQUEST_ID)
    ready = tl.load(b_ready_cache_len + batch, valid, 0)
    end = tl.load(b_seq_len + batch, valid, 0)
    first = tl.maximum(0, ready - SLIDING_WINDOW + 1) // SWA_PAGE_TOKEN_NUM * SWA_PAGE_TOKEN_NUM
    length = tl.cdiv(end - first, SWA_PAGE_TOKEN_NUM) * SWA_PAGE_TOKEN_NUM
    tokens = tl.where((req_idx != HOLD_REQUEST_ID) & valid, length, 0)
    # 请求数和 workspace 起点随每个 prefill microbatch 变化，保持为运行时参数，
    # 避免按 batch 大小或 microbatch 索引重复编译同一份布局 kernel。
    workspace = swa_workspace_base + tl.cumsum(tokens) - tokens
    tl.store(prefill_token_ranges + req_idx * 2, ready, valid)
    tl.store(prefill_token_ranges + req_idx * 2 + 1, end, valid)
    tl.store(swa_prefill_workspace_offsets + req_idx, workspace, valid)


@triton.jit
def _copy_swa_prefix_to_workspace_kernel(
    runtime_swa_buffer,
    workspace_swa_buffer,
    swa_prefill_workspace_offsets,
    b_req_idx,
    b_ready_cache_len,
    SWA_CAPACITY_TOKENS: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    SWA_PAGE_TOKEN_NUM: tl.constexpr,
    HOLD_REQUEST_ID: tl.constexpr,
    RUNTIME_LAYER_STRIDE: tl.constexpr,
    WORKSPACE_LAYER_STRIDE: tl.constexpr,
    PACKED_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch, block, layer = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    req_idx = tl.load(b_req_idx + batch)
    target_slot = tl.load(swa_prefill_workspace_offsets + req_idx)
    if req_idx == HOLD_REQUEST_ID:
        return
    ready = tl.load(b_ready_cache_len + batch)
    first = tl.maximum(0, ready - SLIDING_WINDOW + 1) // SWA_PAGE_TOKEN_NUM * SWA_PAGE_TOKEN_NUM
    position = first + block * SWA_PAGE_TOKEN_NUM
    if position >= ready:
        return
    # 40-layer SWA runtime/workspace buffers exceed 2 GiB (INT32_MAX bytes), so layer
    # and page byte offsets must be computed in int64 to avoid signed 32-bit wraparound.
    layer_i64 = layer.to(tl.int64)
    block_i64 = block.to(tl.int64)
    packed_bytes_i64 = tl.cast(PACKED_BYTES, tl.int64)
    source_slot = req_idx.to(tl.int64) * SWA_CAPACITY_TOKENS + (position % SWA_CAPACITY_TOKENS).to(tl.int64)
    source = (
        runtime_swa_buffer
        + layer_i64 * tl.cast(RUNTIME_LAYER_STRIDE, tl.int64)
        + (source_slot // SWA_PAGE_TOKEN_NUM) * packed_bytes_i64
    )
    target = (
        workspace_swa_buffer
        + layer_i64 * tl.cast(WORKSPACE_LAYER_STRIDE, tl.int64)
        + (target_slot.to(tl.int64) // SWA_PAGE_TOKEN_NUM + block_i64) * packed_bytes_i64
    )
    lanes = tl.arange(0, BLOCK)
    for chunk in range(0, PACKED_BYTES, BLOCK):
        offset = chunk + lanes
        tl.store(target + offset, tl.load(source + offset, offset < PACKED_BYTES, 0), offset < PACKED_BYTES)


@triton.jit
def _copy_swa_prefix_single_layer_to_workspace_kernel(
    runtime_swa_buffer,
    workspace_swa_buffer,
    swa_prefill_workspace_offsets,
    b_req_idx,
    b_ready_cache_len,
    storage_layer,
    SWA_CAPACITY_TOKENS: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    SWA_PAGE_TOKEN_NUM: tl.constexpr,
    HOLD_REQUEST_ID: tl.constexpr,
    RUNTIME_LAYER_STRIDE: tl.constexpr,
    PACKED_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch, block = tl.program_id(0), tl.program_id(1)
    req_idx = tl.load(b_req_idx + batch)
    target_slot = tl.load(swa_prefill_workspace_offsets + req_idx)
    if req_idx == HOLD_REQUEST_ID:
        return
    ready = tl.load(b_ready_cache_len + batch)
    first = tl.maximum(0, ready - SLIDING_WINDOW + 1) // SWA_PAGE_TOKEN_NUM * SWA_PAGE_TOKEN_NUM
    position = first + block * SWA_PAGE_TOKEN_NUM
    if position >= ready:
        return
    layer_i64 = tl.cast(storage_layer, tl.int64)
    block_i64 = block.to(tl.int64)
    packed_bytes_i64 = tl.cast(PACKED_BYTES, tl.int64)
    source_slot = req_idx.to(tl.int64) * SWA_CAPACITY_TOKENS + (position % SWA_CAPACITY_TOKENS).to(tl.int64)
    source = (
        runtime_swa_buffer
        + layer_i64 * tl.cast(RUNTIME_LAYER_STRIDE, tl.int64)
        + (source_slot // SWA_PAGE_TOKEN_NUM) * packed_bytes_i64
    )
    target = (
        workspace_swa_buffer
        + (target_slot.to(tl.int64) // SWA_PAGE_TOKEN_NUM + block_i64) * packed_bytes_i64
    )
    lanes = tl.arange(0, BLOCK)
    for chunk in range(0, PACKED_BYTES, BLOCK):
        offset = chunk + lanes
        tl.store(target + offset, tl.load(source + offset, offset < PACKED_BYTES, 0), offset < PACKED_BYTES)


def prepare_swa_prefill_workspace_offsets(
    swa_state, prefill_state, b_req_idx, b_ready_cache_len, b_seq_len, workspace_base
):
    if not b_req_idx.numel():
        return
    config = swa_state.config
    _prepare_swa_prefill_workspace_kernel[(1,)](
        prefill_state.prefill_token_ranges,
        prefill_state.swa_prefill_workspace_offsets,
        b_req_idx,
        b_ready_cache_len,
        b_seq_len,
        batch_size=b_req_idx.numel(),
        SLIDING_WINDOW=config.window_size,
        SWA_PAGE_TOKEN_NUM=config.page_token_size,
        HOLD_REQUEST_ID=swa_state.HOLD_REQUEST_ID,
        swa_workspace_base=workspace_base,
        BLOCK=triton.next_power_of_2(b_req_idx.numel()),
        num_warps=4,
    )


def copy_swa_prefix_layer_to_workspace(swa_state, prefill_state, storage_layer: int, b_req_idx, b_ready_cache_len):
    """Copy a single layer's SWA prefix from persistent ring into 1-layer scratch workspace[0]."""
    if not b_req_idx.numel():
        return
    config = swa_state.config
    workspace_swa_buffer = prefill_state.swa_buffer
    _copy_swa_prefix_single_layer_to_workspace_kernel[
        (
            b_req_idx.numel(),
            triton.cdiv(config.window_size - 1, config.page_token_size) + 1,
        )
    ](
        runtime_swa_buffer=swa_state.swa_buffer,
        workspace_swa_buffer=workspace_swa_buffer[0],
        swa_prefill_workspace_offsets=prefill_state.swa_prefill_workspace_offsets,
        b_req_idx=b_req_idx,
        b_ready_cache_len=b_ready_cache_len,
        storage_layer=int(storage_layer),
        SWA_CAPACITY_TOKENS=swa_state.swa_capacity_tokens,
        SLIDING_WINDOW=config.window_size,
        SWA_PAGE_TOKEN_NUM=config.page_token_size,
        HOLD_REQUEST_ID=swa_state.HOLD_REQUEST_ID,
        RUNTIME_LAYER_STRIDE=swa_state.swa_buffer.stride(0),
        PACKED_BYTES=config.get_packed_kv_bytes(config.page_token_size),
        BLOCK=4096,
        num_warps=4,
    )


def prepare_swa_prefill_workspace(swa_state, prefill_state, b_req_idx, b_ready_cache_len, b_seq_len, workspace_base):
    if not b_req_idx.numel():
        return
    config = swa_state.config
    prepare_swa_prefill_workspace_offsets(
        swa_state, prefill_state, b_req_idx, b_ready_cache_len, b_seq_len, workspace_base
    )
    workspace_swa_buffer = prefill_state.swa_buffer
    _copy_swa_prefix_to_workspace_kernel[
        (
            b_req_idx.numel(),
            triton.cdiv(config.window_size - 1, config.page_token_size) + 1,
            workspace_swa_buffer.shape[0],
        )
    ](
        runtime_swa_buffer=swa_state.swa_buffer,
        workspace_swa_buffer=workspace_swa_buffer,
        swa_prefill_workspace_offsets=prefill_state.swa_prefill_workspace_offsets,
        b_req_idx=b_req_idx,
        b_ready_cache_len=b_ready_cache_len,
        SWA_CAPACITY_TOKENS=swa_state.swa_capacity_tokens,
        SLIDING_WINDOW=config.window_size,
        SWA_PAGE_TOKEN_NUM=config.page_token_size,
        HOLD_REQUEST_ID=swa_state.HOLD_REQUEST_ID,
        RUNTIME_LAYER_STRIDE=swa_state.swa_buffer.stride(0),
        WORKSPACE_LAYER_STRIDE=workspace_swa_buffer.stride(0),
        PACKED_BYTES=config.get_packed_kv_bytes(config.page_token_size),
        BLOCK=4096,
        num_warps=4,
    )
