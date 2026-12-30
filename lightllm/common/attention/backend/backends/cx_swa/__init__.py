"""CxSWA。DeepSeek V4 系列使用。

Cx 里的 x 是 compress_ratio：每 x 个原始 token 压成压缩 cache 的一行。
x 为 0 时只有滑窗。V4 用 C4、C128，V4.1 用 C1、C2。
近处读滑窗里的原文 KV，远处读选出的压缩行。
"""

from dataclasses import dataclass, field
from typing import Optional

import torch

from .. import require_positive


@dataclass(frozen=True)
class CxSWAAttConfig:
    """CxSWA 的静态配置。x 是本层的 compress_ratio。"""

    # 本 rank 的计算头数。FlashMLA 补齐到 64 的倍数，NVFP4 使用实际头数。
    num_heads: int
    # value 和输出的通道数。
    v_head_dim: int
    # softmax 的缩放系数。
    softmax_scale: float
    # 这一路 attention 的计算 dtype。
    dtype: torch.dtype
    # 名字里的 x：多少个原始 token 压成压缩 cache 的一行。0 表示没有压缩 cache。
    compress_ratio: int = 0
    # 为真时每个头有一个可学习的 sink logit。
    has_sinks: bool = False
    # None 表示读取全部压缩历史，正整数表示每行最多选择的压缩 KV 数。与压缩倍率独立。
    index_topk: Optional[int] = field(default=None, kw_only=True)

    @property
    def has_compressed_cache(self) -> bool:
        return self.compress_ratio > 0

    @property
    def use_topk(self) -> bool:
        return self.index_topk is not None

    @property
    def use_shared_compressed_indices(self) -> bool:
        return self.has_compressed_cache and not self.use_topk

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "v_head_dim")
        if self.compress_ratio < 0:
            raise ValueError(f"compress_ratio must be >= 0, got {self.compress_ratio}")
        if self.use_topk:
            require_positive(self, "index_topk")
            if not self.has_compressed_cache:
                raise ValueError("index_topk requires a compressed cache")


@dataclass(frozen=True)
class NVFP4CxSWAAttConfig(CxSWAAttConfig):
    """NVFP4 CxSWA 的静态配置，固定 512 维共享 KV（448 维 block16 NVFP4 + 64 维 BF16 RoPE）。"""

    # 末尾保留 BF16 精度的 RoPE 通道数；当前融合写入与稀疏反量化内核固定要求 (512, 64)。
    rope_dim: int = 64
    # 单条 NVFP4 共享 KV 的编码字节数（224B NVFP4 数据 + 128B BF16 RoPE + 32B scale = 384B）。
    entry_bytes: int = 384
    # 反量化选中 KV 使用的有界临时区大小（字节），调用方可按显存与上下文预算覆盖。
    staged_bytes: int = 64 * 1024 * 1024

    def __post_init__(self) -> None:
        super().__post_init__()
        if (self.v_head_dim, self.rope_dim) != (512, 64):
            raise ValueError("V4 NVFP4 requires 512 KV channels including 64 RoPE channels")
        nope_dim = self.v_head_dim - self.rope_dim
        expected_entry_bytes = nope_dim // 2 + self.rope_dim * 2 + (nope_dim // 16 + 7) // 8 * 8
        if self.entry_bytes != expected_entry_bytes:
            raise ValueError(f"NVFP4 CxSWA entry_bytes must be {expected_entry_bytes}, got {self.entry_bytes}")
        if self.staged_bytes < self.v_head_dim * torch.bfloat16.itemsize:
            raise ValueError(f"NVFP4 CxSWA staged_bytes is too small: {self.staged_bytes}")
        if self.compress_ratio not in (0, 4, 128):
            raise ValueError("V4 NVFP4 supports only SWA, C4 and C128")
        if self.dtype != torch.bfloat16:
            raise ValueError("NVFP4 CxSWA requires BF16 computation")


@dataclass(frozen=True)
class CxSWAAttInputs:
    """一次 CxSWA 的张量。"""

    # query，形状 [rows, num_heads, head_dim]。
    q: torch.Tensor
    # 滑窗 cache 的分页视图，编码由具体后端配置决定。
    swa_cache: torch.Tensor
    # 每行在滑窗 cache 里选中的下标。
    swa_indices: torch.Tensor
    # 每行滑窗下标里有效的个数。
    swa_lengths: torch.Tensor
    # 压缩 cache 的分页视图。没有压缩时为空。
    compressed_cache: Optional[torch.Tensor] = None
    # 每行在压缩 cache 里选中的下标。
    compressed_indices: Optional[torch.Tensor] = None
    # 每行压缩下标里有效的个数。
    compressed_lengths: Optional[torch.Tensor] = None
    # 有 sink 时每个头一个 logit，形状 [num_heads]。
    sink_logits: Optional[torch.Tensor] = None
