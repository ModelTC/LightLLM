"""GQA。未量化、分组整数和 FP8 各放在自己的子目录里。"""

import json
from functools import lru_cache
from typing import Any, Optional

import torch


_GQA_KV_QUANT = {
    "None": None,
    "int8kv": "int8_group",
    "int4kv": "int4_group",
    "fp8kv_sph": "fp8_per_head",
    "fp8kv_spt": "fp8_per_tensor",
    "nvfp4kv": "nvfp4_block16",
}


def gqa_has_q_scale(llm_kv_type: str, calibration_config_path: str | None) -> bool:
    """per-head FP8 在标定文件包含 q_calibration 时使用静态 query scale。"""
    if llm_kv_type != "fp8kv_sph" or not calibration_config_path:
        return False
    return _calibration_file_has_q_scale(calibration_config_path)


def gqa_kv_quant_fields(
    llm_kv_type: str,
    kv_quant_group_size: int | None = None,
    has_q_scale: bool = False,
) -> dict[str, Any]:
    """把启动配置里的 cache 格式译成量化字段。

    group size 来自 --llm_kv_quant_group_size，只用于 int4/int8。
    has_q_scale 只用于 fp8 per-head。scale 张量在每步的 att_inputs 里传入。
    """
    if llm_kv_type not in _GQA_KV_QUANT:
        raise ValueError(f"--llm_kv_type {llm_kv_type!r} has no GQA KV cache layout; choose from {list(_GQA_KV_QUANT)}")
    kv_quant = _GQA_KV_QUANT[llm_kv_type]
    grouped = kv_quant in ("int8_group", "int4_group")
    if grouped and (kv_quant_group_size is None or kv_quant_group_size <= 0):
        raise ValueError("kv_quant_group_size must be positive for int4kv and int8kv")
    if has_q_scale and kv_quant != "fp8_per_head":
        raise ValueError("has_q_scale applies only to kv_quant='fp8_per_head'")
    return dict(
        kv_quant=kv_quant,
        kv_quant_group_size=kv_quant_group_size if grouped else None,
        has_q_scale=has_q_scale,
    )


def gqa_att_config(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    llm_kv_type: str,
    kv_quant_group_size: int | None = None,
    has_q_scale: bool = False,
    sliding_window: tuple[int, int] = (-1, -1),
    softmax_scale: Optional[float] = None,
    causal: bool = True,
    has_sinks: bool = False,
    has_alibi: bool = False,
    bidirectional_image_spans: bool = False,
):
    """按启动时的 cache 格式构造未量化、分组整数、FP8 或 NVFP4 的配置。"""
    from lightllm.common.attention.backend.backends.gqa.gqa_fp8kv import FP8KVAttConfig
    from lightllm.common.attention.backend.backends.gqa.gqa_intxkv import IntXKVAttConfig
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttConfig
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4 import NVFP4AttConfig

    quant = gqa_kv_quant_fields(
        llm_kv_type=llm_kv_type,
        kv_quant_group_size=kv_quant_group_size,
        has_q_scale=has_q_scale,
    )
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
    if kv_quant == "nvfp4_block16":
        return NVFP4AttConfig(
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
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: Any = None,
    sink_logits: Optional[torch.Tensor] = None,
    alibi_slopes: Optional[torch.Tensor] = None,
):
    """按 scale 的类型组装未量化、分组整数、FP8 或 NVFP4 的一次调用输入。"""
    from lightllm.common.attention.backend.backends.gqa.gqa_fp8kv import FP8KVAttInputs, FP8KVScales
    from lightllm.common.attention.backend.backends.gqa.gqa_intxkv import IntXKVAttInputs, IntXKVScales
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttInputs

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


@lru_cache(maxsize=4)
def _calibration_file_has_q_scale(path: str) -> bool:
    with open(path) as file:
        calibration = json.load(file)
    return calibration.get("q_calibration") is not None
