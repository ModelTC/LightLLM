"""LightLLM 多硬件平台与扩展插件对外统一入口。

设计初衷：
- 单个进程仅运行一种硬件平台，所有硬件后端（``backends/``）与扩展优化插件（``plugins/``）均在仓内
  提供显式代理类，通过 ``if / elif`` 按需导入（第三方底层算子库在代理类内部懒导入），做到 100% 静态
  可读可跳转，彻底省去注册表与 ``entry_points`` 隐式发现开销；
- 通过 ``get_hardware_backend()`` 统一编排启动期初始化并缓存进程级唯一后端实例。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from lightllm.platform.backend import (
    DeviceCapabilities,
    DeviceEvent,
    DeviceGraph,
    DeviceLike,
    DeviceProperties,
    DeviceStream,
    HardwareBackend,
    HardwareBackendGraph,
    HardwareBackendRuntime,
)
from lightllm.platform.ops import OpDispatcher, platform_op
from lightllm.platform.plugins import ExtraPlugin
from lightllm.utils.envs_utils import get_env_start_args


@lru_cache(maxsize=1)
def get_hardware_backend() -> HardwareBackend:
    """获取当前进程唯一激活的 ``HardwareBackend`` 实例（启动期初始化一次并缓存）。

    设计初衷：
    - 使用 ``@lru_cache(maxsize=1)`` 保证进程内单例且避免维护模块级可变全局状态，
      同时在初始化异常（例如硬件不可用）时不缓存失败结果；
    - 初始化按三步执行：按 ``--hardware_platform`` 解析仓内后端代理类 -> 构造后端并先校验
      设备可用性（不可用时快速失败，不加载额外扩展插件） -> 按 CLI 顺序加载 ``--extra_plugins`` 代理类。
    """
    start_args = get_env_start_args()
    platform_name: str = start_args.hardware_platform

    # 1. 按 --hardware_platform 显式按需导入对应硬件后端类
    backend_cls: type[HardwareBackend] = _resolve_backend_cls(platform_name=platform_name)

    # 2. 构造后端并校验设备可用性（硬件不可用时快速失败，不加载额外扩展插件）
    backend: HardwareBackend = backend_cls()
    if not backend.runtime.is_available():
        raise RuntimeError(f"Hardware backend {backend_cls.__name__} is not available.")

    # 3. 按 CLI --extra_plugins 顺序加载仓内扩展插件代理类
    _load_extra_plugins(raw_names=start_args.extra_plugins)
    return backend


def _resolve_backend_cls(*, platform_name: str) -> type[HardwareBackend]:
    """按平台名显式按需导入对应的 ``HardwareBackend`` 子类（新增硬件后端时在此添加分支）。"""
    if platform_name == "cuda":
        from lightllm.platform.backends.cuda_like import CudaBackend

        return CudaBackend
    if platform_name == "musa":
        from lightllm.platform.backends.cuda_like import MusaBackend

        return MusaBackend
    if platform_name == "ascend":
        from lightllm.platform.backends.ascend import AscendBackend

        return AscendBackend
    raise ValueError(f"Unsupported hardware platform {platform_name!r}; supported: ('cuda', 'musa', 'ascend').")


def _load_extra_plugins(*, raw_names: Optional[str]) -> None:
    """按 CLI ``--extra_plugins`` 指定顺序保序去重并加载仓内扩展插件代理类。

    先完成全部插件名解析校验再依次执行 ``register()``，避免前序插件产生半初始化副作用。
    """
    if not raw_names:
        return
    plugin_names: tuple[str, ...] = tuple(dict.fromkeys(item.strip() for item in raw_names.split(",") if item.strip()))
    plugins: list[ExtraPlugin] = [_resolve_extra_plugin(name=name) for name in plugin_names]
    for plugin in plugins:
        plugin.register()


def _resolve_extra_plugin(*, name: str) -> ExtraPlugin:
    """按插件名解析仓内 ``ExtraPlugin`` 代理实例（新增扩展插件时在此添加显式按需导入分支）。"""
    raise ValueError(f"Unknown extra plugin {name!r}; no extra plugin proxy classes are registered yet.")


__all__ = [
    "DeviceCapabilities",
    "DeviceEvent",
    "DeviceGraph",
    "DeviceLike",
    "DeviceProperties",
    "DeviceStream",
    "ExtraPlugin",
    "HardwareBackend",
    "HardwareBackendGraph",
    "HardwareBackendRuntime",
    "OpDispatcher",
    "get_hardware_backend",
    "platform_op",
]
