"""未量化 QSA。KV cache 按模型 dtype 存。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ... import require_positive


@dataclass(frozen=True)
class QSAAttConfig:
    """未量化 QSA 的静态配置。头数按本 rank 计。prefill 和 decode 共用这一份。"""

    # 本 rank 的 query 头数。key、value 头数与 query 相同。
    num_heads: int
    # query、key、value 的通道数。
    head_dim: int
    # 这一路 attention 的计算 dtype。
    dtype: torch.dtype
    # indexer 对历史 key 做池化分组的步长（每 compress_ratio 个连续 token 池化为 1 组）。
    compress_ratio: int
    # 单个 query 从完整池化组中经 top-k 选页后还原出的 KV token 预算上限（不含末尾未凑满一组的 tail，实际最大可见长度为 token_budget + compress_ratio - 1）。
    token_budget: int

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "head_dim", "compress_ratio", "token_budget")
        if self.token_budget % self.compress_ratio != 0:
            raise ValueError(
                f"QSA token_budget ({self.token_budget}) must be divisible by compress_ratio ({self.compress_ratio})"
            )
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"QSA dtype must be float16 or bfloat16, got {self.dtype}")


@dataclass
class QSAAttInputs:
    """一次未量化 QSA 计算借用的逐层张量。页表由调用方选好，cache 长度由 att_metadata 提供。"""

    # 本层的 query 张量，形状 [num_tokens, num_heads, head_dim]，dtype 与配置一致。
    q: torch.Tensor
    # 本层已写入的物理 K cache 存储视图，dtype 与 q 相同（通常 [num_slots, kv_heads, head_dim]）。
    k_cache: torch.Tensor
    # 本层已写入的物理 V cache 存储视图，dtype 与 q 相同（通常 [num_slots, kv_heads, head_dim]）。
    v_cache: torch.Tensor
    # indexer 为每个 query 选出的 KV cache 槽位页表，形状 [num_tokens, max_selected]，无效位置为 -1。
    page_table: torch.Tensor
