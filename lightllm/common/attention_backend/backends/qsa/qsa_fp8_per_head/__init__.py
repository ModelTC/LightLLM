"""静态 per-head FP8 KV 的 QSA。KV 按头静态量化为 E4M3，query 按标定静态量化或按 token 动态量化。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ... import require_positive


@dataclass(frozen=True)
class FP8PerHeadQSAAttConfig:
    """静态 per-head FP8 QSA 的静态配置。头数按本 rank 计。prefill 和 decode 共用这一份。"""

    # 本 rank 的 query 头数。key、value 头数与 query 相同（按本 rank 计，GQA 分组内共享 KV 头）。
    num_heads: int
    # query、key、value 的通道数。
    head_dim: int
    # query 和输出的 dtype。KV cache 本身是 FP8 E4M3。
    dtype: torch.dtype
    # indexer 对历史 key 做池化分组的步长（每 compress_ratio 个连续 token 池化为 1 组）。
    compress_ratio: int
    # 单个 query 从完整池化组中经 top-k 选页后还原出的 KV token 预算上限（不含末尾未凑满一组的 tail，实际最大可见长度为 token_budget + compress_ratio - 1）。
    token_budget: int
    # 是否使用标定文件中的静态 per-head query scale；为 True 时由 att_inputs.q_scale 提供，为 False 时按 token 动态量化 query。
    has_q_scale: bool = False

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "head_dim", "compress_ratio", "token_budget")
        if self.token_budget % self.compress_ratio != 0:
            raise ValueError(
                f"QSA token_budget ({self.token_budget}) must be divisible by compress_ratio ({self.compress_ratio})"
            )
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"QSA dtype must be float16 or bfloat16, got {self.dtype}")


@dataclass
class FP8PerHeadQSAAttInputs:
    """一次静态 per-head FP8 QSA 计算借用的逐层张量。页表由调用方选好，cache 长度由 att_metadata 提供。"""

    # 本层的原始 query 张量，形状 [num_tokens, num_heads, head_dim]。
    q: torch.Tensor
    # 本层已写入的 FP8 E4M3 K cache 字节视图（底层为 uint8 存储，计算前按 float8_e4m3fn 查看）。
    k_cache: torch.Tensor
    # 本层已写入的 FP8 E4M3 V cache 字节视图（底层为 uint8 存储，计算前按 float8_e4m3fn 查看）。
    v_cache: torch.Tensor
    # indexer 为每个 query 选出的 KV cache 槽位页表，形状 [num_tokens, max_selected]，无效位置为 -1。
    page_table: torch.Tensor
    # 本层静态标定的 per-head K、V 反量化 scale（[2, kv_heads]，第 0 行为 K descale，第 1 行为 V descale）。
    kv_descales: torch.Tensor
    # 可选的静态 per-head query 量化 scale，形状 [kv_heads]；仅配置 has_q_scale=True 时非空，否则为 None（按 token 动态量化）。
    q_scale: Optional[torch.Tensor] = None
