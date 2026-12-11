"""不带旋转通道的稀疏 MLA。GLM-5 用这一包。"""

from dataclasses import dataclass
from typing import Optional

import torch

from ... import require_positive


@dataclass(frozen=True)
class NopeSparseMLAAttConfig:
    """不带旋转通道的稀疏 MLA。头数按本 rank 计。

    cache 是 bf16，或 GLM-5 的 fp8_group64_e8m0：每 64 个通道一个 E8M0 scale，后面跟着 indexer 字段。
    nvfp4 每 16 个通道共享一个 E4M3 scale，indexer 布局不变。
    indexer 按 kpool 把 key 打成池再选，并且已经去掉不可见的 key。
    """

    num_heads: int
    kv_lora_rank: int
    softmax_scale: float
    dtype: torch.dtype
    kv_cache_format: str = "bf16"
    topk: Optional[int] = None
    kpool: int = 1

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "kv_lora_rank", "kpool")
        if self.topk is not None:
            require_positive(self, "topk")
        if self.kv_cache_format == "nvfp4" and (self.kpool != 4 or self.topk is None or self.topk % 4):
            raise ValueError("NVFP4 NoPE requires kpool=4 and a topk divisible by 4")
        if self.kv_cache_format not in ("bf16", "fp8_group64_e8m0", "nvfp4"):
            raise ValueError(
                f"kv_cache_format must be one of ('bf16', 'fp8_group64_e8m0', 'nvfp4'), got {self.kv_cache_format!r}"
            )


@dataclass(frozen=True)
class NopeSparseMLAPrefillAttInputs:
    """一次不带旋转通道的稀疏 MLA prefill。"""

    # latent query，形状 [query_tokens, num_heads, kv_lora_rank]。
    q: torch.Tensor
    # 借来的 latent cache。
    kv_cache: torch.Tensor
    # 物理 cache 槽，形状 [query_tokens, topk]。不用的位置是 -1。
    topk_cache_indices: torch.Tensor
    # 量化 cache 使用。相对每个请求的 token 位置。
    topk_token_positions: Optional[torch.Tensor] = None
    # 量化 cache 使用。这一步新写入的全精度 KV。
    current_kv: Optional[torch.Tensor] = None
    # FA3 量化 cache prefill 预留的工作区。
    fp8_workspace: Optional[dict[str, torch.Tensor]] = None


@dataclass(frozen=True)
class NopeSparseMLADecodeAttInputs:
    """一次不带旋转通道的稀疏 MLA decode。"""

    # latent query，形状 [rows, num_heads, kv_lora_rank]。
    q_nope: torch.Tensor
    # 借来的 latent cache。
    kv_cache: torch.Tensor
    # 选中的 cache 槽，形状 [rows, topk]。不用的位置是 -1。
    topk_cache_indices: torch.Tensor
    # GLM expand_topk fills the entire causal prefix, then pads to a 128-entry boundary.
    # Other producers can have holes and require compaction before FA3.
    compact_prefix: bool = False


@dataclass(frozen=True)
class NopeProjectedPrefillAttInputs:
    """A fully visible causal window with per-head K and V projections already applied."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
