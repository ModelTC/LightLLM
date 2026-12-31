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


@lru_cache(maxsize=1)
def get_hardware_backend() -> HardwareBackend:
    """获取当前进程唯一激活的 ``HardwareBackend`` 单例实例（按需构造并缓存，不触发设备可用性探测）。

    设计初衷：
    - 使用 ``@lru_cache(maxsize=1)`` 保证进程内单例且避免维护模块级可变全局状态；
    - 仅按 ``LIGHTLLM_HARDWARE_PLATFORM`` 显式按需导入并构造后端实例，不在获取单例时提前调用
      ``is_available()``，既兼容纯 CPU / 无卡环境下调用 ``get_runtime().is_available()``，也保证
      ``fork`` 多进程启动前读取 ``visible_devices_env`` / ``device_count()`` 不污染设备驱动上下文。
    """
    platform_name: str = get_env_hardware_platform()
    backend_cls: type[HardwareBackend] = _resolve_backend_cls(platform_name=platform_name)
    return backend_cls()


# --- 高频快捷入口：提供快速简洁的 backend / runtime 常用操作封装 ---
def get_runtime() -> HardwareBackendRuntime:
    """获取当前进程激活硬件的 ``HardwareBackendRuntime``（``get_hardware_backend().runtime`` 快捷入口）。"""
    return get_hardware_backend().runtime


def get_device(device: Optional[DeviceLike] = None) -> torch.device:
    """将 ``None`` / 卡号 / 设备字符串 / ``torch.device`` 统一解析为目标 ``torch.device``。

    - ``None``：返回当前激活硬件平台的活动设备；
    - ``int``：按当前激活硬件平台构造对应卡号的 ``torch.device``；
    - ``torch.device`` 对象和 CPU、meta 设备字符串直接解析，无需初始化硬件后端；
    - 其他设备字符串由当前后端解析，以便按需注册设备类型。
    """
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str) and device.partition(":")[0] in ("cpu", "meta"):
        return torch.device(device)
    return get_hardware_backend().runtime.target_device(device=device)


def is_on_device(tensor: torch.Tensor) -> bool:
    """判断张量是否位于当前激活硬件平台上（替代全仓高频 ``tensor.is_cuda``）。"""
    return get_hardware_backend().runtime.is_on_device(tensor=tensor)


def assert_on_device(tensor: torch.Tensor, name: str) -> None:
    """校验张量的设备类型，允许同一平台的不同卡号。失败时指出参数名和实际设备。"""
    runtime: HardwareBackendRuntime = get_hardware_backend().runtime
    assert runtime.is_on_device(tensor=tensor), f"{name} must be on {runtime.device_type}, got {tensor.device}"


def to_device(
    tensor: torch.Tensor,
    device: Optional[DeviceLike] = None,
    non_blocking: bool = False,
) -> torch.Tensor:
    """将张量搬运至指定设备，目标设备的解析规则与 ``get_device`` 一致。

    Args:
        tensor: 待搬运张量。
        device: 卡号、设备字符串或 ``torch.device``，默认为当前活动设备。
        non_blocking: 若源张量位于锁页主机内存，是否启用异步拷贝。

    Returns:
        位于目标设备上的张量。
    """
    return get_hardware_backend().runtime.to_device(
        tensor=tensor,
        device=device,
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
    "assert_on_device",
    "get_device",
    "get_hardware_backend",
    "get_runtime",
    "is_on_device",
    "platform_op",
    "to_device",
]
