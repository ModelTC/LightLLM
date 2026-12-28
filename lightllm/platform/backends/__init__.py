"""内置硬件平台注册入口。

设计初衷：核心仓库仅内置与 ``torch.cuda`` 接口兼容的 ``cuda`` / ``musa`` 后端；其他异构硬件
（如 Ascend、ROCm 等）通过 ``lightllm.platform_plugins`` 独立外部插件包接入，避免核心仓库堆积
未验证的硬件分支。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lightllm.platform.registry import PlatformRegistry


def register_builtin_platforms(registry: PlatformRegistry) -> None:
    """向指定 ``PlatformRegistry`` 注册内置平台规格（采用字符串路径延迟加载，无导入副作用）。"""
    registry.register(
        name="cuda",
        backend="lightllm.platform.backends.cuda_like:CudaBackend",
    )
    registry.register(
        name="musa",
        backend="lightllm.platform.backends.cuda_like:MusaBackend",
    )
