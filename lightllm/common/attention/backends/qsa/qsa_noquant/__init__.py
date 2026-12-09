"""未量化 QSA。KV cache 按模型 dtype 存。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ... import require_positive


@dataclass(frozen=True)
class QSAAttConfig:
    """未量化 QSA 的静态配置。头数按本 rank 计。prefill 和 decode 看到同一份形状，所以共用这一份。

    indexer 准备好的页表和 cache 长度由 QSAAttInputs 传入。FP8 KV 走 qsa_fp8kv。
    """

    # 本 rank 的 query 头数。key、value 头数与 query 相同。
    num_heads: int
    # query、key、value 的通道数。
    head_dim: int
    # 这一路 attention 的计算 dtype。
    dtype: torch.dtype

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "head_dim")
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"QSA dtype must be float16 or bfloat16, got {self.dtype}")


@dataclass
class QSAAttInputs:
    """一次未量化 QSA 计算借用的张量。页表由层上的 indexer 选好。cache 归调用方所有，backend 不写 KV。

    q 的形状是 [tokens, num_heads, head_dim]。k_cache、v_cache 是这一层已经写好的物理 cache，dtype 与 q 相同。
    page_table 是 indexer 选出的 cache 槽，形状 [tokens, selected]。不用的位置是 -1。
    b_att_seq_len 是每个 query 的 cache 长度，形状 [tokens]。
    """

    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    page_table: torch.Tensor
    b_att_seq_len: torch.Tensor
