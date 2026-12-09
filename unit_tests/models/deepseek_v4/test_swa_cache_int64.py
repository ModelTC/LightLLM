"""Regression tests for 64-bit byte-offset addressing in SWA prefill workspace copy."""

import inspect

import pytest
import torch
import triton

from lightllm.common.attention_state.bounded_att import create_sliding_window_state
from lightllm.models.deepseek_v4.config import create_swa_config
from lightllm.models.deepseek_v4.triton_kernel.swa_cache import (
    _copy_swa_prefix_to_workspace_kernel,
    prepare_swa_prefill_workspace,
)


def _step927_model_config() -> dict:
    return {
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
        "sliding_window": 128,
        "num_hidden_layers": 40,
        "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
        "kv_source_layer_ids": [2, 8, 14, 20],
    }


def test_step927_swa_layer_offsets_exceed_int32_and_kernel_uses_int64():
    """Verify Step927 40-layer SWA buffers exceed 2 GiB and the copy kernel uses int64."""
    swa_cfg = create_swa_config(_step927_model_config(), tuple(range(40)), tp_rank=0, tp_world_size=1)
    swa_state = create_sliding_window_state(config=swa_cfg, request_capacity=513, mtp_step=5, device="meta")
    int32_max = (1 << 31) - 1

    runtime_last_layer_offset = 39 * swa_state.swa_buffer.stride(0)
    assert runtime_last_layer_offset > int32_max

    page_token_num = swa_cfg.page_token_size
    max_req_num = 513
    max_forward_tokens = max(8192, max_req_num) + 2
    capacity = (
        triton.cdiv(max_forward_tokens + max_req_num * (swa_cfg.window_size + 2 * page_token_num), page_token_num)
        * page_token_num
    )
    token_num = capacity + page_token_num
    slot_bytes = swa_cfg.get_packed_kv_bytes(page_token_num) // page_token_num
    workspace_last_layer_offset = 39 * token_num * slot_bytes
    assert workspace_last_layer_offset > int32_max

    src = inspect.getsource(_copy_swa_prefix_to_workspace_kernel.fn)
    assert "tl.cast(RUNTIME_LAYER_STRIDE, tl.int64)" in src
    assert "tl.cast(WORKSPACE_LAYER_STRIDE, tl.int64)" in src
    assert "tl.cast(PACKED_BYTES, tl.int64)" in src
    assert "layer.to(tl.int64)" in src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_copy_swa_prefix_to_workspace_over_2gib_cuda():
    """Launch the real Triton kernel over a >2 GiB multi-layer buffer without int32 wraparound."""
    swa_cfg = create_swa_config(_step927_model_config(), tuple(range(40)), tp_rank=0, tp_world_size=1)
    # 40 layers * 64 reqs * 256 tokens * 585 B would be < 2 GiB; use 400 reqs (~2.4 GiB) to exceed INT32_MAX.
    swa_state = create_sliding_window_state(config=swa_cfg, request_capacity=400, mtp_step=5, device="cuda")
    assert 39 * swa_state.swa_buffer.stride(0) > (1 << 31) - 1

    page_token_num = swa_cfg.page_token_size
    slot_bytes = swa_cfg.get_packed_kv_bytes(page_token_num) // page_token_num
    # Allocate a >2 GiB workspace as well (~2.5 GiB).
    ws_tokens = 110_080
    ws_buffer = torch.zeros((40, ws_tokens, slot_bytes), dtype=torch.uint8, device="cuda")
    assert 39 * ws_buffer.stride(0) > (1 << 31) - 1

    req_idx = 398
    ready = 128
    # Stamp distinct non-zero bytes per layer in runtime SWA pages 0 and 1 for req_idx.
    for layer in (0, 17, 18, 27, 28, 35, 36, 39):
        swa_state.swa_buffer[layer, req_idx, :ready].fill_((layer + 1) & 0xFF)

    class _DummyPrefillState:
        pass

    prefill_state = _DummyPrefillState()
    prefill_state.swa_buffer = ws_buffer
    prefill_state.prefill_token_ranges = torch.zeros((swa_state.request_capacity, 2), dtype=torch.int32, device="cuda")
    prefill_state.swa_prefill_workspace_offsets = torch.full(
        (swa_state.request_capacity,), -1, dtype=torch.int32, device="cuda"
    )

    b_req_idx = torch.tensor([req_idx], dtype=torch.int32, device="cuda")
    b_ready = torch.tensor([ready], dtype=torch.int32, device="cuda")
    b_seq = torch.tensor([ready + 64], dtype=torch.int32, device="cuda")

    prepare_swa_prefill_workspace(
        swa_state=swa_state,
        prefill_state=prefill_state,
        b_req_idx=b_req_idx,
        b_ready_cache_len=b_ready,
        b_seq_len=b_seq,
        workspace_base=0,
    )
    torch.cuda.synchronize()

    for layer in (0, 17, 18, 27, 28, 35, 36, 39):
        expected = (layer + 1) & 0xFF
        actual = ws_buffer[layer, :ready]
        assert torch.all(actual == expected), f"layer {layer} mismatch: expected {expected}"
