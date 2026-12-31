"""昇腾 Ascend NPU 运行时适配器占位实现（基于 ``torch_npu``）。"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any, ContextManager, Optional

import torch

from lightllm.platform.backend import (
    DeviceEvent,
    DeviceLike,
    DeviceProperties,
    DeviceStream,
    HardwareBackendRuntime,
)


class AscendRuntime(HardwareBackendRuntime):
    """基于 ``torch.npu`` 的硬件运行时适配骨架，通信后端默认使用 ``hccl``。"""

    # --- 平台标识与分布式通信 ---
    @property
    def device_type(self) -> str:
        return "npu"

    @property
    def dist_backend(self) -> str:
        return "hccl"

    @property
    def visible_devices_env(self) -> str:
        return "ASCEND_RT_VISIBLE_DEVICES"

    # --- 设备探测与上下文管理 ---
    def is_available(self) -> bool:
        try:
            npu = self._npu()
        except (ImportError, AttributeError):
            return False
        return bool(npu.is_available())

    def device_count(self) -> int:
        return self._npu().device_count()

    def current_device(self) -> int:
        return self._npu().current_device()

    def set_device(self, device: DeviceLike) -> None:
        self._npu().set_device(self._parse(device))

    def device_context(self, device: DeviceLike) -> ContextManager[None]:
        return self._npu().device(self._parse(device))

    def target_device(self, device: Optional[DeviceLike] = None) -> torch.device:
        # 按卡号或 NPU 字符串构造设备前先注册 torch_npu。默认卡由 current_device() 按需加载。
        if (isinstance(device, int) and not isinstance(device, bool)) or (
            isinstance(device, str) and device.partition(":")[0] == self.device_type
        ):
            self._npu()
        return super().target_device(device=device)

    def get_device_name(self, device: Optional[DeviceLike] = None) -> str:
        return self._npu().get_device_name(self._parse(device))

    def get_device_properties(self, device: DeviceLike) -> DeviceProperties:
        return self._npu().get_device_properties(self._parse(device))

    # --- 显存与锁页主机内存 ---
    def mem_get_info(self, device: DeviceLike) -> tuple[int, int]:
        return self._npu().mem_get_info(self._parse(device))

    def memory_allocated(self, device: Optional[DeviceLike] = None) -> int:
        return int(self._npu().memory_allocated(self._parse(device)))

    def memory_reserved(self, device: Optional[DeviceLike] = None) -> int:
        return int(self._npu().memory_reserved(self._parse(device)))

    def max_memory_reserved(self, device: Optional[DeviceLike] = None) -> int:
        return int(self._npu().max_memory_reserved(self._parse(device)))

    def reset_peak_memory_stats(self, device: Optional[DeviceLike] = None) -> None:
        self._npu().reset_peak_memory_stats(self._parse(device))

    def empty_cache(self) -> None:
        self._npu().empty_cache()

    # --- 流、事件与同步 ---
    def create_stream(self, **kwargs: Any) -> DeviceStream:
        return self._npu().Stream(**kwargs)

    def stream(self, stream: Optional[DeviceStream]) -> ContextManager[None]:
        return self._npu().stream(stream)

    def current_stream(self, device: Optional[DeviceLike] = None) -> DeviceStream:
        return self._npu().current_stream(self._parse(device))

    def create_event(self, **kwargs: Any) -> DeviceEvent:
        return self._npu().Event(**kwargs)

    def synchronize(self, device: Optional[DeviceLike] = None) -> None:
        self._npu().synchronize(self._parse(device))

    # --- 随机数状态 ---
    def manual_seed_all(self, seed: int) -> None:
        self._npu().manual_seed_all(seed)

    # --- 内部辅助方法 ---
    @staticmethod
    def _npu() -> ModuleType:
        """按需懒加载 ``torch_npu`` 并返回 ``torch.npu`` 模块。

        设计初衷：仅在真正访问 NPU 设备/显存/流/图接口时触发一次导入，避免仅构造运行时或读取
        ``device_type`` / ``dist_backend`` / ``visible_devices_env`` 等纯元数据时提前加载
        ``torch_npu`` 与 CANN 动态库，也避免早于 ``ASCEND_RT_VISIBLE_DEVICES`` 设置时机导入。
        """
        if not hasattr(torch, "npu"):
            importlib.import_module("torch_npu")
        return torch.npu
