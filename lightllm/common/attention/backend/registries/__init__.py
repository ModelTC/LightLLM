"""按硬件平台拆分的静态 Attention Backend 登记表入口。

设计初衷：
- 每个硬件平台在同目录下维护独立的静态配置表文件（如 ``cuda.py``、``musa.py``、``ascend.py``），
  遵循 S-10 硬件后端解耦规范：异构硬件各自独立声明，禁止导入或篡改 CUDA 配置表；
- 通过 ``get_platform_registry(platform_name)`` 使用显式 ``if / elif`` 按需懒导入对应平台文件，
  确保运行非 CUDA 平台时不会提前导入大量 CUDA Attention Backend 模块。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Union


def get_platform_registry(platform_name: str = "cuda") -> dict[type, Family]:
    """按硬件平台名显式按需导入对应的静态 Attention Backend 登记表（新增平台时在此添加分支）。"""
    if platform_name == "cuda":
        from .cuda import REGISTRY

        return REGISTRY
    if platform_name == "musa":
        from .musa import REGISTRY

        return REGISTRY
    if platform_name == "ascend":
        from .ascend import REGISTRY

        return REGISTRY
    raise ValueError(
        f"Unsupported hardware platform {platform_name!r} in BackendSelector; supported: ('cuda', 'musa', 'ascend')."
    )


@dataclass(frozen=True)
class Family:
    """一种 AttConfig 登记的实现。"""

    # --att_backend 里的家族名，例如 gqa.prefill=fa3 中的 gqa。
    # 同一算法的多份配置共用这个名字。未量化、intx、FP8 都叫 gqa；MLA 的 prefill 和 decode 都叫 mla。
    name: str
    # 阶段 → 实现名 → 实现类。一个名字下的类按顺序试。算子在这些类的函数里导入。
    backend_paths: dict[str, dict[str, tuple[type, ...]]]
    # Prefill 阶段自动选择优先级，靠前的优先；未实现时为空元组；依赖配置动态排序时写为函数。
    prefill_auto_priority: AutoPriority
    # Decode 阶段自动选择优先级，靠前的优先；未实现时为空元组；依赖配置动态排序时写为函数。
    decode_auto_priority: AutoPriority
    # mtp_step > 0 时替换 decode 顺序。None 表示仍用 decode_auto_priority。
    mtp_decode_auto_priority: Optional[AutoPriority] = None


# 一项 auto 顺序：固定元组，或按这份 config 算出元组的函数。
AutoPriority = Union[tuple[str, ...], Callable[[Any], tuple[str, ...]]]


__all__ = [
    "AutoPriority",
    "Family",
    "get_platform_registry",
]
