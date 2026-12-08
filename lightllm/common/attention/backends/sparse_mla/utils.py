"""Sparse MLA backends 共用的辅助函数。"""

from __future__ import annotations

from functools import lru_cache
from inspect import signature

import torch


@lru_cache(maxsize=2)
def supports_flashmla_out(kernel) -> bool:
    """这个 FlashMLA kernel 是否把结果写进调用方的 out。旧版本会自己返回一块输出。"""
    return "out" in signature(kernel).parameters


def as_flashmla_indices(indices: torch.Tensor) -> torch.Tensor:
    """FlashMLA 读的 top-k 下标形状是 [rows, 1, topk]。"""
    return indices.unsqueeze(1) if indices.ndim == 2 else indices
