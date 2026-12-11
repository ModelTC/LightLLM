"""带旋转通道的稀疏 MLA。DeepSeek V3.2 用这一包。"""

from dataclasses import dataclass
from typing import Optional

import torch

from ... import require_positive


@dataclass(frozen=True)
class RopeSparseMLAAttConfig:
    """带旋转通道的稀疏 MLA。头数按本 rank 计。

    cache 是 bf16，或 DeepSeek 的 fp8_ds_mla：每 128 个 latent 通道一个 fp32 scale，旋转部分是 bf16。
    indexer 按 token 选出 top-k。kernel 按 causal 决定每条 query 能否看到自己位置之后的 key。
    """

    num_heads: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    softmax_scale: float
    dtype: torch.dtype
    kv_cache_format: str = "bf16"
    topk: Optional[int] = None
    causal: bool = True

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "kv_lora_rank", "qk_rope_head_dim")
        if self.topk is not None:
            require_positive(self, "topk")
        if self.kv_cache_format not in ("bf16", "fp8_ds_mla"):
            raise ValueError(f"kv_cache_format must be one of ('bf16', 'fp8_ds_mla'), got {self.kv_cache_format!r}")


@dataclass(frozen=True)
class RopeSparseMLAPrefillAttInputs:
    """一次带旋转通道的稀疏 MLA prefill。"""

    # query，形状 [query_tokens, num_heads, kv_lora_rank + qk_rope_head_dim]。
    q: torch.Tensor
    # 借来的 latent cache。
    kv_cache: torch.Tensor
    # 物理 cache 槽，形状 [query_tokens, topk]。不用的位置是 -1。
    topk_cache_indices: torch.Tensor
    # fp8_ds_mla 用。指向拼接后的请求 key，包含已缓存前缀。
    topk_ragged_indices: Optional[torch.Tensor] = None
    # fp8_ds_mla 用。这一步新写入的全精度 KV。
    current_kv: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class RopeSparseMLADecodeAttInputs:
    """一次带旋转通道的稀疏 MLA decode。"""

    # latent query，形状 [rows, num_heads, kv_lora_rank]。
    q_nope: torch.Tensor
    # 旋转 query，形状 [rows, num_heads, qk_rope_head_dim]。
    q_rope: torch.Tensor
    # 借来的 latent cache。
    kv_cache: torch.Tensor
    # 选中的 cache 槽，形状 [rows, topk]。不用的位置是 -1。
    topk_cache_indices: torch.Tensor
