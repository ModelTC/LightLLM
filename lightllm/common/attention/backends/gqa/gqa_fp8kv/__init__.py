"""FP8 KV 的 GQA。按头是 FA3，整份 cache 一份 scale 是 FlashInfer。"""

import math
from dataclasses import dataclass
from typing import Optional, Union

import torch

from lightllm.common.attention.backends.gqa import apply_gqa_layout


@dataclass(frozen=True)
class FP8KVScales:
    """一层 FP8 KV 的静态 scale。

    fp8_per_tensor：k_scale、v_scale 是 host 上的 float。
    fp8_per_head：k_scale、v_scale 是 float32、形状 [num_kv_heads]。
    配置带 has_q_scale 时，q_scale 是同样形状的静态 query scale，否则为空。
    """

    k_scale: Union[float, torch.Tensor]
    v_scale: Union[float, torch.Tensor]
    q_scale: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class FP8KVAttInputs:
    """一次 FP8 GQA 调用借用的张量。q 与未量化 GQA 相同，cache 是 FP8 E4M3 或其 uint8 字节。"""

    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    kv_scales: FP8KVScales


@dataclass(unsafe_hash=True)
class FP8KVAttConfig:
    """FP8 E4M3 KV cache 的 GQA。kv_quant 是 fp8_per_head 或 fp8_per_tensor。

    fp8_per_head 每个 KV 头一份静态 scale，走 FA3。has_q_scale 为真时 q 用同样形状的静态 scale，
    否则按请求动态量化。fp8_per_tensor 整份 cache 一份 host float scale，走 FlashInfer。
    头数、滑窗和 scale 的约定与 GQAAttConfig 相同。
    """

    num_heads: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    kv_quant: str
    has_q_scale: bool = False
    sliding_window: tuple[int, int] = (-1, -1)
    softmax_scale: Optional[float] = None
    causal: bool = True
    has_sinks: bool = False
    has_alibi: bool = False
    bidirectional_image_spans: bool = False

    def __post_init__(self) -> None:
        apply_gqa_layout(self)
        if self.kv_quant not in ("fp8_per_tensor", "fp8_per_head"):
            raise ValueError(f"kv_quant must be one of ('fp8_per_tensor', 'fp8_per_head'), got {self.kv_quant!r}")
        if self.has_q_scale and self.kv_quant != "fp8_per_head":
            raise ValueError("has_q_scale applies only to kv_quant='fp8_per_head'")

    @property
    def has_default_scale(self) -> bool:
        return math.isclose(self.softmax_scale, 1.0 / math.sqrt(self.head_dim), rel_tol=1e-6)
