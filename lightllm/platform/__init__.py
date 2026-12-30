"""LightLLM 多硬件平台对外统一入口。

设计初衷：
- 单个进程仅运行一种硬件平台，所有硬件后端（``backends/<hw>/``）均在仓内通过显式 ``if / elif``
  按需导入（第三方底层算子库在对应模块内部懒导入），做到 100% 静态可读可跳转，彻底省去注册表与
  ``entry_points`` 隐式发现开销；
- 通过独立环境变量 ``LIGHTLLM_HARDWARE_PLATFORM``（可由 ``--hardware_platform`` 自动同步）确定
  目标平台，由 ``get_hardware_backend()`` 统一编排初始化并缓存进程级唯一后端实例。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch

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
from lightllm.utils.envs_utils import get_env_hardware_platform


def get_hardware_backend_cls() -> type[HardwareBackend]:
    """按 ``LIGHTLLM_HARDWARE_PLATFORM`` 解析对应的 ``HardwareBackend`` 子类，不触发设备可用性探测。

    设计初衷：供 ``get_hardware_backend()`` 以及 ``fork`` 多进程启动前需要查询 ``visible_devices_env``
    或 ``device_count()`` 的工具（如离线算子调优）使用，避免在 ``fork`` 前初始化 CUDA/设备驱动上下文。
    """
    platform_name: str = get_env_hardware_platform()
    return _resolve_backend_cls(platform_name=platform_name)


@lru_cache(maxsize=1)
def get_hardware_backend() -> HardwareBackend:
    """获取当前进程唯一激活的 ``HardwareBackend`` 实例（启动期初始化一次并缓存）。

    设计初衷：
    - 使用 ``@lru_cache(maxsize=1)`` 保证进程内单例且避免维护模块级可变全局状态，
      同时在初始化异常（例如硬件不可用）时不缓存失败结果；
    - 初始化按两步执行：按 ``LIGHTLLM_HARDWARE_PLATFORM`` 按需导入后端类 -> 构造后端并校验设备可用性。
    """
    # 1. 按 LIGHTLLM_HARDWARE_PLATFORM 显式按需导入对应硬件后端类
    backend_cls: type[HardwareBackend] = get_hardware_backend_cls()

    # 2. 构造后端并校验设备可用性（硬件不可用时快速失败）
    backend: HardwareBackend = backend_cls()
    if not backend.runtime.is_available():
        raise RuntimeError(f"Hardware backend {backend_cls.__name__} is not available.")

    return backend


# --- 高频快捷入口：提供快速简洁的 backend / runtime 常用操作封装 ---
def get_runtime() -> HardwareBackendRuntime:
    """获取当前进程激活硬件的 ``HardwareBackendRuntime``（``get_hardware_backend().runtime`` 快捷入口）。"""
    return get_hardware_backend().runtime


def get_device(device: Optional[DeviceLike] = None) -> torch.device:
    """将 ``None`` / 卡号 / 设备字符串 / ``torch.device`` 统一解析为目标 ``torch.device``。

    - ``None``：返回当前激活硬件平台的活动设备；
    - ``int``：按当前激活硬件平台构造对应卡号的 ``torch.device``；
    - ``torch.device`` / ``str``：直接返回对应 ``torch.device``（不触发硬件后端探测，兼容 ``"cpu"`` / ``"meta"``）。
    """
    if device is None or isinstance(device, int):
        return get_hardware_backend().runtime.target_device(device_id=device)
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def is_on_device(tensor: torch.Tensor) -> bool:
    """判断张量是否位于当前激活硬件平台上（替代全仓高频 ``tensor.is_cuda``）。"""
    return get_hardware_backend().runtime.is_on_device(tensor=tensor)


def to_device(
    tensor: torch.Tensor,
    device_id: Optional[int] = None,
    non_blocking: bool = False,
) -> torch.Tensor:
    """将张量搬运至当前激活硬件平台的指定设备（替代全仓高频 ``tensor.cuda(...)``）。

    Args:
        tensor: 待搬运张量。
        device_id: 目标卡号；为 ``None`` 时搬运至当前活动设备。
        non_blocking: 若源张量位于锁页主机内存，是否启用异步拷贝。

    Returns:
        位于目标设备上的张量。
    """
    return get_hardware_backend().runtime.to_device(
        tensor=tensor,
        device_id=device_id,
        non_blocking=non_blocking,
    )


# --- 内部按需加载辅助 ---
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
    "get_device",
    "get_hardware_backend",
    "get_hardware_backend_cls",
    "get_runtime",
    "is_on_device",
    "platform_op",
    "to_device",
]
