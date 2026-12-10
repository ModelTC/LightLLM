"""分组 int8/int4 GQA 的检查和 cache 读取。"""

from __future__ import annotations

import torch

from lightllm.common.attention_backend.backends.gqa.gqa_intxkv import IntXKVAttConfig, IntXKVAttInputs


def check_intxkv_gqa_config(att_config: IntXKVAttConfig, head_dims: tuple[int, ...]) -> None:
    """只接受因果、默认 scale、没有窗口、sink、ALiBi 和 image span。head_dims 由调用的阶段给出。"""
    if att_config.kv_quant not in ("int8_group", "int4_group"):
        raise NotImplementedError(
            f"Triton quantized GQA supports kv_quant ('int8_group', 'int4_group'), got {att_config.kv_quant!r}"
        )
    if att_config.head_dim not in head_dims:
        raise NotImplementedError(
            f"Triton quantized GQA supports head dimensions {head_dims}, got {att_config.head_dim}"
        )
    plain_causal = (
        att_config.causal
        and att_config.sliding_window == (-1, -1)
        and att_config.has_default_scale
        and not att_config.has_sinks
        and not att_config.has_alibi
        and not att_config.bidirectional_image_spans
    )
    if not plain_causal:
        raise NotImplementedError(
            "Triton quantized GQA supports only causal attention with softmax_scale 1/sqrt(head_dim), "
            "without sliding window or sinks"
        )


def quantized_gqa_cache(att_config: IntXKVAttConfig, att_inputs: IntXKVAttInputs):
    """核对量化输入，返回 (k, k_scale, v, v_scale)。"""
    q, k, scales = att_inputs.q, att_inputs.k_cache, att_inputs.kv_scales
    assert q.shape[1:] == (att_config.num_heads, att_config.head_dim) and q.dtype == att_config.dtype
    packed_dim = att_config.head_dim // 2 if att_config.kv_quant == "int4_group" else att_config.head_dim
    assert k.shape[1:] == (
        att_config.num_kv_heads,
        packed_dim,
    ), "KV cache does not match the att_config"
    assert scales is not None, "a quantized KV cache needs kv_scales"
    groups = att_config.head_dim // att_config.kv_quant_group_size
    assert scales.k_scale.shape[1:] == (
        att_config.num_kv_heads,
        groups,
    ), "scales do not match the att_config"
    return k, scales.k_scale, att_inputs.v_cache, scales.v_scale
