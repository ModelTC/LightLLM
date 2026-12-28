"""硬件平台规格注册表。

设计初衷：以 ``"module.path:ClassName"`` 字符串而非类对象本身登记硬件后端，实现真正的按需延迟导入——
在纯 CUDA 机器上即使注册了其他平台，也绝不会提前触发 ``torch_npu`` 等异构依赖的 import。
所有注册状态内聚在 ``PlatformRegistry`` 实例中，通过 ``get_platform_registry()`` 提供进程级默认实例。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib
from typing import Optional

from lightllm.platform.backend import HardwareBackend


class PlatformRegistry:
    """内聚管理已注册的硬件平台规格表。

    设计初衷：避免使用散落的模块级全局字典；支持在单测或定制启动流程中直接实例化隔离的注册表。
    """

    def __init__(self) -> None:
        self._platforms: dict[str, PlatformSpec] = {}

    def register(self, name: str, backend: str) -> None:
        """登记一个硬件平台及其延迟加载后端路径，禁止重复注册同名平台或非法路径格式。"""
        if name in self._platforms:
            raise ValueError(f"Platform {name!r} is already registered.")
        module_name, sep, class_name = backend.rpartition(":")
        if not sep or not module_name or not class_name:
            raise ValueError(f"Platform {name!r} backend {backend!r} must have format 'module.path:ClassName'.")

        self._platforms[name] = PlatformSpec(name=name, backend=backend)

    def has(self, name: str) -> bool:
        """判断指定平台名是否已在本注册表中登记。"""
        return name in self._platforms

    def get(self, name: str) -> PlatformSpec:
        """按平台名获取对应的 ``PlatformSpec``；未注册时直接抛出包含已注册列表的 ``RuntimeError``。"""
        spec: Optional[PlatformSpec] = self._platforms.get(name)
        if spec is None:
            raise RuntimeError(f"Platform {name!r} is not registered, registered: {sorted(self._platforms.keys())}.")
        return spec

    def list_names(self) -> tuple[str, ...]:
        """返回当前已注册的全部平台名（按字典序排序的不可变元组）。"""
        return tuple(sorted(self._platforms.keys()))


@dataclass(frozen=True)
class PlatformSpec:
    """单个硬件平台的延迟加载规格描述。"""

    # 硬件平台注册名（例如 "cuda"、"musa"、"ascend"），与启动参数 hardware_platform 匹配
    name: str
    # 后端类延迟加载路径，格式为 "module.path:ClassName"，由 load_backend_cls 动态导入并校验
    backend: str

    def load_backend_cls(self) -> type[HardwareBackend]:
        """按 ``module.path:ClassName`` 动态导入后端类，并校验其继承关系与 ``platform_name`` 一致性。"""
        module_name, class_name = self.backend.rsplit(":", 1)
        module = importlib.import_module(module_name)
        backend_cls = getattr(module, class_name)
        if not isinstance(backend_cls, type) or not issubclass(backend_cls, HardwareBackend):
            raise TypeError(f"Platform {self.name!r} backend {self.backend!r} must be a HardwareBackend subclass.")

        platform_name = getattr(backend_cls, "platform_name", None)
        if platform_name != self.name:
            raise ValueError(
                f"Registered platform {self.name!r} does not match "
                f"{backend_cls.__name__}.platform_name {platform_name!r}."
            )

        return backend_cls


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


def has_platform(name: str) -> bool:
    """查询进程级默认平台注册表中是否已存在指定平台。"""
    return get_platform_registry().has(name=name)


def get_platform_spec(name: str) -> PlatformSpec:
    """从进程级默认平台注册表中获取指定平台的 ``PlatformSpec``。"""
    return get_platform_registry().get(name=name)


def list_platforms() -> tuple[str, ...]:
    """列出进程级默认平台注册表中当前已登记的全部平台名。"""
    return get_platform_registry().list_names()
