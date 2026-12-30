"""LightLLM 多硬件平台对外统一入口。

设计初衷：
- 单个进程仅运行一种硬件平台，所有硬件后端（``backends/<hw>/``）均在仓内通过显式 ``if / elif``
  按需导入（第三方底层算子库在对应模块内部懒导入），做到 100% 静态可读可跳转，彻底省去注册表与
  ``entry_points`` 隐式发现开销；
- 通过 ``get_hardware_backend()`` 统一编排启动期初始化并缓存进程级唯一后端实例。
"""

from __future__ import annotations

from functools import lru_cache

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
    - 初始化按两步执行：按 ``--hardware_platform`` 按需导入后端类 -> 构造后端并校验设备可用性。
    """
    start_args = get_env_start_args()
    platform_name: str = start_args.hardware_platform

    # 1. 按 --hardware_platform 显式按需导入对应硬件后端类
    backend_cls: type[HardwareBackend] = _resolve_backend_cls(platform_name=platform_name)

    # 2. 构造后端并校验设备可用性（硬件不可用时快速失败）
    backend: HardwareBackend = backend_cls()
    if not backend.runtime.is_available():
        raise RuntimeError(f"Hardware backend {backend_cls.__name__} is not available.")

    return backend


def _resolve_backend_cls(*, platform_name: str) -> type[HardwareBackend]:
    """按平台名显式按需导入对应的 ``HardwareBackend`` 子类（新增硬件后端时在此添加分支）。"""
    if platform_name == "cuda":
        from lightllm.platform.backends.cuda import CudaBackend

        return CudaBackend
    if platform_name == "musa":
        from lightllm.platform.backends.musa import MusaBackend

        return MusaBackend
    if platform_name == "ascend":
        from lightllm.platform.backends.ascend import AscendBackend

        return AscendBackend
    raise ValueError(f"Unsupported hardware platform {platform_name!r}; supported: ('cuda', 'musa', 'ascend').")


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
