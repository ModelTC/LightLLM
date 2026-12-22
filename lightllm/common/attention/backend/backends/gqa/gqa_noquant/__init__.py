"""未量化 GQA。KV cache 按模型 dtype 存。"""

import math
from dataclasses import dataclass
from typing import Optional

import torch

from ..utils import apply_gqa_layout


@dataclass(unsafe_hash=True)
class GQAAttConfig:
    """分组 query attention 的静态配置，含 MHA 和 MQA。头数按本 rank 计。

    num_heads 必须是 num_kv_heads 的正整数倍。softmax_scale 默认是 1/sqrt(head_dim)。

    causal 为真时，每条 query 只能看到自己位置及之前的 key。为假时，一个请求的 query 能看到自己的全部 key，
    block draft 模型（dspark、dflash、dflash2）在块内就是这样。sliding_window 为 (-1, -1) 时看全部可见 key。
    (left, right) 且两边都 >= 0 时，只看 [query_pos - left, query_pos + right]。因果时用 (left, 0)，只有非因果才能向右看。
    两个元素的序列都会收成 tuple，所以从 JSON 读来的 list 和上面的 tuple 相等。

    has_sinks 为真时，每个 query 头有一个可学习的 sink logit，加进每次 softmax。每一层通过 GQAAttInputs.sink_logits 传入。

    KV cache 按模型 dtype 存。分组 int8/int4 走 gqa_intxkv，FP8 走 gqa_fp8kv。

    has_alibi 为真时加上 ALiBi 位置偏置，每个 query 头一个斜率，按层放在 GQAAttInputs.alibi_slopes。

    bidirectional_image_spans 为真时，只在 prefill：image span 里的 query 还能看到同一段的其余 token。
    Gemma4 和 Neo 给每个 query token 提供 b_image_token_end；滑窗还要把窗外的 span key 留住时再提供
    b_image_token_start。文本 query 仍是因果的。

    各 backend 自己说明支持的 dtype、头维度、scale 和滑窗。
    """

    num_heads: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    sliding_window: tuple[int, int] = (-1, -1)
    softmax_scale: Optional[float] = None
    causal: bool = True
    has_sinks: bool = False
    has_alibi: bool = False
    bidirectional_image_spans: bool = False

    def __post_init__(self) -> None:
        apply_gqa_layout(self)

    @property
    def has_default_scale(self) -> bool:
        return math.isclose(self.softmax_scale, 1.0 / math.sqrt(self.head_dim), rel_tol=1e-6)

    @classmethod
    def prefill_auto_priority(cls, att_config: "GQAAttConfig") -> tuple[str, ...]:
        """prefill 的 auto 顺序。没有滑窗的 image span 先试 fa3，再 triton，最后 flashinfer。"""
        if att_config.bidirectional_image_spans and att_config.sliding_window == (-1, -1):
            return ("fa3", "triton", "flashinfer")
        return ("fa3", "flashinfer", "triton")


@dataclass(frozen=True)
class GQAAttInputs:
    """一次分组 query attention 调用借用的张量。

    prefill 的 q 形状是 [total_query_tokens, num_heads, head_dim]，按 batch 顺序打包。
    decode 的 q 形状是 [decode_rows, num_heads, head_dim]，每个 batch 行一行，
    行数见 AttentionBuildInfo.max_decode_rows_per_request。

    k_cache、v_cache 是已经写好的物理 cache，布局由 attention 配置决定。
    普通缓存按模型 dtype 存储，形状为 [cache_slots, num_kv_heads, head_dim]。
    NVFP4 每头使用 head_dim × 9/16 个 uint8，先存 E2M1 数据，再存每 16 个值对应的 E4M3 scale。
    各实现的 attention 状态按下标访问第一维。cache 归调用方所有，包括当前 query 的 KV；
    backend 不写 q，也不写 K、V。分组整数和 FP8 的 cache 与 scale 不在这份输入里。

    配置带 has_sinks 时，sink_logits 是这一路 attention 的 [num_heads] sink logit，dtype 与 q 相同，否则为空。
    配置带 has_alibi 时，alibi_slopes 是 float32、形状 [num_heads] 的 ALiBi 斜率，否则为空。
    """

    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    sink_logits: Optional[torch.Tensor] = None
    alibi_slopes: Optional[torch.Tensor] = None
