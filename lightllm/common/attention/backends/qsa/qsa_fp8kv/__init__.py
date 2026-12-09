"""FP8 KV 的 QSA。cache 按 E4M3 存，query 按 token 量化。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ... import require_positive


@dataclass(frozen=True)
class FP8QSAAttConfig:
    """FP8 QSA 的静态配置。头数按本 rank 计。prefill 和 decode 看到同一份形状，所以共用这一份。

    KV cache 是 float8_e4m3fn 的字节。query 在计算前按 token 做分组 FP8。
    indexer 准备好的页表、cache 长度和 KV descale 由 FP8QSAAttInputs 传入。
    """

    # 本 rank 的 query 头数。key、value 头数与 query 相同。
    num_heads: int
    # query、key、value 的通道数。
    head_dim: int
    # query 和输出的 dtype。KV cache 本身是 FP8。
    dtype: torch.dtype

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "head_dim")
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"QSA dtype must be float16 or bfloat16, got {self.dtype}")


@dataclass
class FP8QSAAttInputs:
    """一次 FP8 QSA 计算借用的张量。页表由层上的 indexer 选好。cache 归调用方所有，backend 不写 KV。

    q 的形状是 [tokens, num_heads, head_dim]。k_cache、v_cache 是 FP8 E4M3 的字节视图。
    page_table 是 indexer 选出的 cache 槽，形状 [tokens, selected]。不用的位置是 -1。
    b_att_seq_len 是每个 query 的 cache 长度，形状 [tokens]。
    kv_descales 是这一层的 K、V descale，形状 [2, heads]。
    """

    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    page_table: torch.Tensor
    b_att_seq_len: torch.Tensor
    kv_descales: torch.Tensor
