"""摩尔线程 MUSA 平台静态 Attention Backend 登记表。

设计初衷：MUSA 通过 ``torchada`` 完全兼容 CUDA 生态，按 S-10 规范默认复用 CUDA 登记表；
后续若需为 MUSA 收窄候选或调整自动选择优先级，可直接在本文件内基于 ``CUDA_REGISTRY`` 做小幅覆写，
避免污染 ``cuda.py``。
"""

from __future__ import annotations

from .cuda import REGISTRY as REGISTRY

__all__ = ["REGISTRY"]
