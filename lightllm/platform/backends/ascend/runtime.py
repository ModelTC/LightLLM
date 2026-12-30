"""昇腾 Ascend NPU 运行时适配器占位实现（基于 ``torch_npu``）。"""

from __future__ import annotations

import importlib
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
            importlib.import_module("torch_npu")
        except ImportError:
            return False
        return hasattr(torch, "npu") and bool(torch.npu.is_available())

    def device_count(self) -> int:
        return torch.npu.device_count()

    def current_device(self) -> int:
        return torch.npu.current_device()

    def set_device(self, device: DeviceLike) -> None:
        torch.npu.set_device(self._parse(device))

    def device_context(self, device: DeviceLike) -> ContextManager[None]:
        return torch.npu.device(self._parse(device))

    def get_device_name(self, device_id: Optional[int] = None) -> str:
        if device_id is None:
            device_id = self.current_device()
        return torch.npu.get_device_name(device_id)

    def get_device_properties(self, device: DeviceLike) -> DeviceProperties:
        return torch.npu.get_device_properties(self._parse(device))

    # --- 显存与锁页主机内存 ---
    def mem_get_info(self, device: DeviceLike) -> tuple[int, int]:
        return torch.npu.mem_get_info(self._parse(device))

    def memory_allocated(self, device: Optional[DeviceLike] = None) -> int:
        if device is None:
            return int(torch.npu.memory_allocated())
        return int(torch.npu.memory_allocated(self._parse(device)))

    def memory_reserved(self, device: Optional[DeviceLike] = None) -> int:
        if device is None:
            return int(torch.npu.memory_reserved())
        return int(torch.npu.memory_reserved(self._parse(device)))

    def max_memory_reserved(self, device: Optional[DeviceLike] = None) -> int:
        if device is None:
            return int(torch.npu.max_memory_reserved())
        return int(torch.npu.max_memory_reserved(self._parse(device)))

    def reset_peak_memory_stats(self, device: Optional[DeviceLike] = None) -> None:
        if device is None:
            torch.npu.reset_peak_memory_stats()
            return
        torch.npu.reset_peak_memory_stats(self._parse(device))

    def empty_cache(self) -> None:
        torch.npu.empty_cache()

    # --- 流、事件与同步 ---
    def create_stream(self, **kwargs: Any) -> DeviceStream:
        return torch.npu.Stream(**kwargs)

    def stream(self, stream: Optional[DeviceStream]) -> ContextManager[None]:
        return torch.npu.stream(stream)

    def current_stream(self, device_id: Optional[int] = None) -> DeviceStream:
        if device_id is None:
            return torch.npu.current_stream()
        return torch.npu.current_stream(device_id)

    def create_event(self, **kwargs: Any) -> DeviceEvent:
        return torch.npu.Event(**kwargs)

    def synchronize(self, device: Optional[DeviceLike] = None) -> None:
        if device is None:
            torch.npu.synchronize()
            return
        torch.npu.synchronize(self._parse(device))

    # --- 随机数状态 ---
    def manual_seed_all(self, seed: int) -> None:
        torch.npu.manual_seed_all(seed)
