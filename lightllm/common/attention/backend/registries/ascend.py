"""昇腾 Ascend NPU 平台静态 Attention Backend 登记表占位。

设计初衷：按 S-10 规范与 CUDA 登记表彻底解耦（不导入任何 CUDA Attention Backend），
后续接入 Ascend 专属 prefill/decode Attention 实现时直接在本文件静态登记。
"""

from __future__ import annotations

from . import Family

REGISTRY: dict[type, Family] = {}

__all__ = ["REGISTRY"]
