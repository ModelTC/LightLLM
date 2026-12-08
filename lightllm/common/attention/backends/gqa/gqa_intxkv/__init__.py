"""分组 int8 和 int4 的 GQA。Prefill 和 decode 都是 Triton。"""

import math
from dataclasses import dataclass
from typing import Optional

import torch

from lightllm.common.attention.backends.gqa import apply_gqa_layout


@dataclass(frozen=True)
class IntXKVScales:
    """一层分组整数 KV 的动态 scale。

    k_scale、v_scale 形状是 [cache_slots, num_kv_heads, head_dim // kv_quant_group_size]，
    按下标方式和 cache 一样。int8 和 int4 都用这份。
    """

    k_scale: torch.Tensor
    v_scale: torch.Tensor


@dataclass(frozen=True)
class IntXKVAttInputs:
    """一次分组整数 GQA 调用借用的张量。q 与未量化 GQA 相同，cache 是分组整数。"""

    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    kv_scales: IntXKVScales


@dataclass(unsafe_hash=True)
class IntXKVAttConfig:
    """分组整数 KV cache 的 GQA。kv_quant 是 int8_group 或 int4_group。

    int4 把两个值打进一个 int8 字节，cache 最后一维是 head_dim // 2。
    kv_quant_group_size 是每个 KV 头里多少个通道共用一个动态 scale，必须整除 head_dim。
    头数、滑窗和 scale 的约定与 GQAAttConfig 相同。
    """

    num_heads: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    kv_quant: str
    kv_quant_group_size: Optional[int] = None
    sliding_window: tuple[int, int] = (-1, -1)
    softmax_scale: Optional[float] = None
    causal: bool = True
    has_sinks: bool = False
    has_alibi: bool = False
    bidirectional_image_spans: bool = False

    def __post_init__(self) -> None:
        apply_gqa_layout(self)
        if self.kv_quant not in ("int8_group", "int4_group"):
            raise ValueError(f"kv_quant must be one of ('int8_group', 'int4_group'), got {self.kv_quant!r}")
        if self.kv_quant_group_size is None:
            raise ValueError("kv_quant_group_size must be given exactly for the int8/int4 group kinds")
        if self.kv_quant_group_size <= 0 or self.head_dim % self.kv_quant_group_size:
            raise ValueError(f"kv_quant_group_size must divide head_dim, got {self.kv_quant_group_size}")

    @property
    def has_default_scale(self) -> bool:
        return math.isclose(self.softmax_scale, 1.0 / math.sqrt(self.head_dim), rel_tol=1e-6)
