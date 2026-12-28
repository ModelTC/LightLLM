"""硬件平台注册表。

设计初衷：以 ``"module.path:ClassName"`` 字符串而非类对象本身登记硬件后端，实现按需延迟导入——
在纯 CUDA 机器上即使注册了其他平台，也绝不会提前触发 ``torch_npu`` 等异构依赖的 import。
所有注册状态内聚在 ``PlatformRegistry`` 实例中，通过 ``get_platform_registry()`` 提供进程级默认实例。
"""

from __future__ import annotations

from functools import lru_cache
import importlib
from typing import Optional

from lightllm.platform.backend import HardwareBackend


class PlatformRegistry:
    """内聚管理已注册的硬件平台映射（``platform_name -> "module.path:ClassName"``）与按需类加载。"""

    def __init__(self) -> None:
        self._backends: dict[str, str] = {}

    def register(self, name: str, backend: str) -> None:
        """登记一个硬件平台及其延迟加载后端路径，禁止重复注册同名平台或非法路径格式。"""
        if name in self._backends:
            raise ValueError(f"Platform {name!r} is already registered.")
        module_name, sep, class_name = backend.rpartition(":")
        if not sep or not module_name or not class_name:
            raise ValueError(f"Platform {name!r} backend {backend!r} must have format 'module.path:ClassName'.")
        self._backends[name] = backend

    def has(self, name: str) -> bool:
        """判断指定平台名是否已在本注册表中登记。"""
        return name in self._backends

    def load_backend_cls(self, name: str) -> type[HardwareBackend]:
        """按平台名动态导入对应的 ``HardwareBackend`` 子类，并校验继承关系与 ``platform_name`` 一致性。"""
        backend_path: Optional[str] = self._backends.get(name)
        if backend_path is None:
            raise RuntimeError(f"Platform {name!r} is not registered, registered: {sorted(self._backends.keys())}.")

        module_name, class_name = backend_path.rsplit(":", 1)
        module = importlib.import_module(module_name)
        backend_cls = getattr(module, class_name)
        if not isinstance(backend_cls, type) or not issubclass(backend_cls, HardwareBackend):
            raise TypeError(f"Platform {name!r} backend {backend_path!r} must be a HardwareBackend subclass.")

        platform_name = getattr(backend_cls, "platform_name", None)
        if platform_name != name:
            raise ValueError(
                f"Registered platform {name!r} does not match "
                f"{backend_cls.__name__}.platform_name {platform_name!r}."
            )
        return backend_cls

    def list_names(self) -> tuple[str, ...]:
        """返回当前已注册的全部平台名（按字典序排序的不可变元组）。"""
        return tuple(sorted(self._backends.keys()))


# --- 进程级默认注册表与便捷入口 ---
@lru_cache(maxsize=1)
def get_platform_registry() -> PlatformRegistry:
    """获取进程级默认 ``PlatformRegistry`` 单例，并在首次访问时自动灌入内置平台（cuda / musa）。"""
    from lightllm.platform.backends import register_builtin_platforms

    registry = PlatformRegistry()
    register_builtin_platforms(registry=registry)
    return registry


def register_platform(name: str, backend: str) -> None:
    """向进程级默认平台注册表登记硬件平台，供外部平台插件命令式调用。"""
    get_platform_registry().register(name=name, backend=backend)
