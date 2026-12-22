"""不带旋转通道的稀疏 MLA。GLM-5 用这一包。"""

from dataclasses import dataclass
from typing import Optional

import torch

from ... import require_positive


@dataclass(frozen=True)
class NopeSparseMLAAttConfig:
    """不带旋转通道的稀疏 MLA。头数按本 rank 计。

    cache 是 bf16，或 GLM-5 的 fp8_group64_e8m0：每 64 个通道一个 E8M0 scale，后面跟着 indexer 字段。
    NVFP4 将 latent 按 block16 存放，indexer 每四个 token 共享一个独立存储的条目。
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
        if self.kv_cache_format not in ("bf16", "fp8_group64_e8m0", "nvfp4_block16"):
            raise ValueError(
                "kv_cache_format must be bf16, fp8_group64_e8m0, or nvfp4_block16, " f"got {self.kv_cache_format!r}"
            )


@dataclass(frozen=True)
class NopeSparseMLAPrefillAttInputs:
    """一次不带旋转通道的稀疏 MLA prefill。"""

    # latent query，形状 [query_tokens, num_heads, kv_lora_rank]。
    q: torch.Tensor
    # 借来的 latent cache。
    kv_cache: torch.Tensor
    # 原精度后端读取物理 cache 槽，形状 [query_tokens, topk]。量化后端只生成相对位置。
    topk_cache_indices: Optional[torch.Tensor]
    # FP8 和 NVFP4 共用。相对每个请求的 token 位置。
    topk_token_positions: Optional[torch.Tensor] = None
    # FP8 和 NVFP4 共用。这一步新写入的全精度 KV。
    current_kv: Optional[torch.Tensor] = None
    # FA3 FP8 prefill 预留的工作区。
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
