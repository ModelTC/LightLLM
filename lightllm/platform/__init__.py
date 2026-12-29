"""LightLLM 多硬件平台与扩展插件对外统一入口。

设计初衷：
- 单个进程仅运行一种硬件平台，所有硬件后端（``backends/<hw>/``）与加速插件（``backends/extra_plugins/``）
  均在仓内通过显式 ``if / elif`` 按需导入（第三方底层算子库在对应模块内部懒导入），做到 100% 静态可读可跳转，
  彻底省去注册表与 ``entry_points`` 隐式发现开销；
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
from lightllm.utils.envs_utils import get_env_start_args


@lru_cache(maxsize=1)
def get_hardware_backend() -> HardwareBackend:
    """获取当前进程唯一激活的 ``HardwareBackend`` 实例（启动期初始化一次并缓存）。

    设计初衷：
    - 使用 ``@lru_cache(maxsize=1)`` 保证进程内单例且避免维护模块级可变全局状态，
      同时在初始化异常（例如硬件不可用）时不缓存失败结果；
    - 初始化按三步执行：按 ``--hardware_platform`` 按需导入后端类 -> 构造后端并先校验
      设备可用性（不可用时快速失败，不加载额外扩展插件） -> 按 CLI 顺序导入 ``--extra_plugins`` 模块。
    """
    start_args = get_env_start_args()
    platform_name: str = start_args.hardware_platform

    # 1. 按 --hardware_platform 显式按需导入对应硬件后端类
    backend_cls: type[HardwareBackend] = _resolve_backend_cls(platform_name=platform_name)

    # 2. 构造后端并校验设备可用性（硬件不可用时快速失败，不加载额外扩展插件）
    backend: HardwareBackend = backend_cls()
    if not backend.runtime.is_available():
        raise RuntimeError(f"Hardware backend {backend_cls.__name__} is not available.")

    # 3. 按 CLI --extra_plugins 顺序显式导入仓内扩展插件模块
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
    """按 CLI ``--extra_plugins`` 指定顺序显式按需导入仓内加速插件模块（新增插件时在此添加 ``if / elif`` 分支）。"""
    if not raw_names:
        return
    plugin_names: tuple[str, ...] = tuple(dict.fromkeys(item.strip() for item in raw_names.split(",") if item.strip()))
    for name in plugin_names:
        # 新增加速插件时在此添加显式按需导入分支，例如：
        # if name == "fast_ops":
        #     import lightllm.platform.backends.extra_plugins.fast_ops  # noqa: F401
        #     continue
        raise ValueError(f"Unknown extra plugin {name!r}; no extra plugins are configured yet.")


__all__ = [
    "DeviceCapabilities",
    "DeviceEvent",
    "DeviceGraph",
    "DeviceLike",
    "DeviceProperties",
    "DeviceStream",
    "HardwareBackend",
    "HardwareBackendGraph",
    "HardwareBackendRuntime",
    "OpDispatcher",
    "get_hardware_backend",
    "platform_op",
]
