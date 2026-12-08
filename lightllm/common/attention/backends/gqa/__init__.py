"""GQA。未量化、分组整数和 FP8 各放在自己的子目录里。"""

import math
from typing import Any, Optional

import torch

from .. import require_positive


def apply_gqa_layout(config: Any) -> None:
    """检查头数和滑窗，并把 sliding_window、softmax_scale 收成最终值。"""
    require_positive(config, "num_heads", "num_kv_heads", "head_dim")
    if config.num_heads % config.num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({config.num_heads}) must be a positive multiple of num_kv_heads ({config.num_kv_heads})"
        )
    left, right = (int(item) for item in config.sliding_window)
    if (left, right) != (-1, -1) and (left < 0 or right < 0):
        raise ValueError(f"sliding_window must be (-1, -1) or have both sides >= 0, got {(left, right)}")
    if config.causal and right > 0:
        raise ValueError(f"a causal sliding_window cannot look right, got {(left, right)}")
    config.sliding_window = (left, right)
    if config.softmax_scale is None:
        config.softmax_scale = 1.0 / math.sqrt(config.head_dim)


_GQA_KV_QUANT = {
    "None": None,
    "int8kv": "int8_group",
    "int4kv": "int4_group",
    "fp8kv_sph": "fp8_per_head",
    "fp8kv_spt": "fp8_per_tensor",
}


def gqa_kv_quant_fields(llm_kv_type: str, kv_scales: Any, head_dim: int) -> dict[str, Any]:
    """把启动配置里的 cache 格式和这一层的 scale 译成量化字段。"""
    if llm_kv_type not in _GQA_KV_QUANT:
        raise ValueError(f"--llm_kv_type {llm_kv_type!r} has no GQA KV cache layout; choose from {list(_GQA_KV_QUANT)}")
    kv_quant = _GQA_KV_QUANT[llm_kv_type]
    if (kv_quant is None) != (kv_scales is None):
        raise ValueError(f"--llm_kv_type {llm_kv_type!r} does not match the cache's scales")
    grouped = kv_quant in ("int8_group", "int4_group")
    return dict(
        kv_quant=kv_quant,
        kv_quant_group_size=head_dim // kv_scales.k_scale.shape[-1] if grouped else None,
        has_q_scale=kv_quant == "fp8_per_head" and kv_scales.q_scale is not None,
    )


def gqa_att_config(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    llm_kv_type: str,
    kv_scales: Any = None,
    sliding_window: tuple[int, int] = (-1, -1),
    softmax_scale: Optional[float] = None,
    causal: bool = True,
    has_sinks: bool = False,
    has_alibi: bool = False,
    bidirectional_image_spans: bool = False,
):
    """按 cache 格式构造未量化、分组整数或 FP8 的配置。"""
    from lightllm.common.attention.backends.gqa.gqa_fp8kv import FP8KVAttConfig
    from lightllm.common.attention.backends.gqa.gqa_intxkv import IntXKVAttConfig
    from lightllm.common.attention.backends.gqa.gqa_noquant import GQAAttConfig

    quant = gqa_kv_quant_fields(llm_kv_type=llm_kv_type, kv_scales=kv_scales, head_dim=head_dim)
    kv_quant = quant["kv_quant"]
    if kv_quant is None:
        return GQAAttConfig(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            causal=causal,
            has_sinks=has_sinks,
            has_alibi=has_alibi,
            bidirectional_image_spans=bidirectional_image_spans,
        )
    if kv_quant in ("int8_group", "int4_group"):
        return IntXKVAttConfig(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            kv_quant=kv_quant,
            kv_quant_group_size=quant["kv_quant_group_size"],
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            causal=causal,
            has_sinks=has_sinks,
            has_alibi=has_alibi,
            bidirectional_image_spans=bidirectional_image_spans,
        )
    return FP8KVAttConfig(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        kv_quant=kv_quant,
        has_q_scale=quant["has_q_scale"],
        sliding_window=sliding_window,
        softmax_scale=softmax_scale,
        causal=causal,
        has_sinks=has_sinks,
        has_alibi=has_alibi,
        bidirectional_image_spans=bidirectional_image_spans,
    )


def gqa_att_inputs(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: Any = None,
    sink_logits: Optional[torch.Tensor] = None,
    alibi_slopes: Optional[torch.Tensor] = None,
):
    """按 scale 的类型组装未量化、分组整数或 FP8 的一次调用输入。"""
    from lightllm.common.attention.backends.gqa.gqa_fp8kv import FP8KVAttInputs, FP8KVScales
    from lightllm.common.attention.backends.gqa.gqa_intxkv import IntXKVAttInputs, IntXKVScales
    from lightllm.common.attention.backends.gqa.gqa_noquant import GQAAttInputs

    if kv_scales is None:
        return GQAAttInputs(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            sink_logits=sink_logits,
            alibi_slopes=alibi_slopes,
        )
    if isinstance(kv_scales, IntXKVScales):
        return IntXKVAttInputs(q=q, k_cache=k_cache, v_cache=v_cache, kv_scales=kv_scales)
    if isinstance(kv_scales, FP8KVScales):
        return FP8KVAttInputs(q=q, k_cache=k_cache, v_cache=v_cache, kv_scales=kv_scales)
    raise TypeError(f"kv_scales must be an int or FP8 scale bundle, got {type(kv_scales).__name__}")
