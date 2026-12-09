"""V4.1 Engram gating kernel, following DeepSeek's MIT-licensed implementation."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


def add_gated_engram_value(
    residual_streams, projected_key_value, query_norm_weights, key_norm_weights, rms_norm_eps, text_token_mask=None
):
    num_tokens, num_streams, hidden_size = residual_streams.shape
    output = torch.empty(residual_streams.shape, dtype=residual_streams.dtype, device=residual_streams.device)
    _add_gated_engram_value_kernel[(num_tokens, num_streams)](
        residual_streams,
        projected_key_value,
        query_norm_weights,
        key_norm_weights,
        text_token_mask,
        output,
        residual_streams.stride(0),
        projected_key_value.stride(0),
        output.stride(0),
        num_streams,
        hidden_size,
        rms_norm_eps,
        text_token_mask is not None,
        triton.next_power_of_2(hidden_size),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _add_gated_engram_value_kernel(
    residual_streams,
    projected_key_value,
    query_norm_weights,
    key_norm_weights,
    text_token_mask,
    output_streams,
    RESIDUAL_TOKEN_STRIDE: tl.constexpr,
    KEY_VALUE_TOKEN_STRIDE: tl.constexpr,
    OUTPUT_TOKEN_STRIDE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    RMS_NORM_EPS: tl.constexpr,
    HAS_TEXT_TOKEN_MASK: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    token_row = tl.program_id(0).to(tl.int64)
    stream_id = tl.program_id(1)
    hidden_column = tl.arange(0, BLOCK_HIDDEN)
    valid_column = hidden_column < HIDDEN_SIZE
    stream_column = stream_id * HIDDEN_SIZE + hidden_column
    residual = tl.load(residual_streams + token_row * RESIDUAL_TOKEN_STRIDE + stream_column, valid_column, 0).to(
        tl.float32
    )
    memory_key = tl.load(projected_key_value + token_row * KEY_VALUE_TOKEN_STRIDE + stream_column, valid_column, 0).to(
        tl.float32
    )
    query_norm_weight = tl.load(query_norm_weights + stream_column, valid_column, 0).to(tl.float32)
    key_norm_weight = tl.load(key_norm_weights + stream_column, valid_column, 0).to(tl.float32)
    weighted_dot = tl.sum(residual * memory_key * query_norm_weight * key_norm_weight, 0)
    query_inv_rms = tl.rsqrt(tl.sum(residual * residual, 0) / HIDDEN_SIZE + RMS_NORM_EPS)
    key_inv_rms = tl.rsqrt(tl.sum(memory_key * memory_key, 0) / HIDDEN_SIZE + RMS_NORM_EPS)
    weighted_dot *= query_inv_rms * key_inv_rms * HIDDEN_SIZE ** -0.5
    gate_weight = tl.sigmoid(libdevice.copysign(tl.sqrt(tl.maximum(tl.abs(weighted_dot), 1e-6)), weighted_dot))
    if HAS_TEXT_TOKEN_MASK:
        gate_weight = tl.where(tl.load(text_token_mask + token_row), gate_weight, 0.0)
    # The value is shared by all streams and follows their keys in the projection.
    shared_memory_value = tl.load(
        projected_key_value + token_row * KEY_VALUE_TOKEN_STRIDE + NUM_STREAMS * HIDDEN_SIZE + hidden_column,
        valid_column,
        0,
    ).to(tl.float32)
    tl.store(
        output_streams + token_row * OUTPUT_TOKEN_STRIDE + stream_column,
        residual + gate_weight * shared_memory_value,
        valid_column,
    )
