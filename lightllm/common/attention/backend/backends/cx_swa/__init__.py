"""CxSWA。DeepSeek V4 系列使用。

Cx 里的 x 是 compress_ratio：每 x 个原始 token 压成压缩 cache 的一行。
x 为 0 时只有滑窗。V4 用 C4、C128，V4.1 用 C1、C2。
近处读滑窗里的原文 KV，远处读选出的压缩行。
"""

from dataclasses import dataclass
from typing import Optional

import torch

from lightllm.common.attention.state.packed_kv_layout import PackedKVLayout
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

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "v_head_dim")
        if self.compress_ratio < 0:
            raise ValueError(f"compress_ratio must be >= 0, got {self.compress_ratio}")


@dataclass(frozen=True)
class NVFP4CxSWAAttConfig(CxSWAAttConfig):
    """NVFP4 CxSWA 的静态配置，约束非 RoPE 为 block16 NVFP4 且 RoPE 保留 BF16。"""

    # 滑窗与压缩页共用的 KV 字节布局，由 NVFP4 prefill/decode 后端消费以确定通道数、RoPE 宽度和页字节布局。
    # 因父类字段带有默认值，这里声明为可选并在 __post_init__ 中强制校验非空且为 nvfp4_block16。
    layout: Optional[PackedKVLayout] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.layout is None or self.layout.format != "nvfp4_block16":
            raise ValueError("NVFP4 CxSWA requires an NVFP4 page layout")
        self.layout.check_nvfp4_dimensions(kv_dim=self.layout.kv_dim, rope_dim=self.layout.rope_dim)
        if self.compress_ratio not in (0, 4, 128):
            raise ValueError("V4 NVFP4 supports only SWA, C4 and C128")
        if self.dtype != torch.bfloat16 or self.layout.kv_dim != self.v_head_dim:
            raise ValueError("NVFP4 CxSWA requires BF16 computation with matching KV and value dimensions")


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
