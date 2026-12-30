"""NVIDIA CUDA 设备运行时适配器实现（基于 ``torch.cuda``）。"""

from __future__ import annotations

import ctypes
import ctypes.util
from typing import Any, ContextManager, Optional

import torch

from lightllm.platform.backend import DeviceLike, DeviceProperties, DeviceStream, HardwareBackendRuntime


class CudaRuntime(HardwareBackendRuntime):
    """基于 ``torch.cuda`` 的硬件运行时适配实现，通信后端默认使用 ``nccl``。"""

    # --- 平台标识与分布式通信 ---
    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def dist_backend(self) -> str:
        return "nccl"

    @property
    def visible_devices_env(self) -> str:
        return "CUDA_VISIBLE_DEVICES"

    # --- 设备探测与上下文管理 ---
    def is_available(self) -> bool:
        return bool(torch.cuda.is_available())

    def device_count(self) -> int:
        return torch.cuda.device_count()

    def current_device(self) -> int:
        return torch.cuda.current_device()

    def set_device(self, device: DeviceLike) -> None:
        torch.cuda.set_device(self._parse(device))

    def device_context(self, device: DeviceLike) -> ContextManager[None]:
        return torch.cuda.device(self._parse(device))

    def get_device_name(self, device_id: Optional[int] = None) -> str:
        if device_id is None:
            device_id = self.current_device()
        return torch.cuda.get_device_name(device_id)

    def get_device_properties(self, device: DeviceLike) -> DeviceProperties:
        return torch.cuda.get_device_properties(self._parse(device))

    # --- 显存与锁页主机内存 ---
    def mem_get_info(self, device: DeviceLike) -> tuple[int, int]:
        return torch.cuda.mem_get_info(self._parse(device))

    def memory_allocated(self, device: Optional[DeviceLike] = None) -> int:
        if device is None:
            return int(torch.cuda.memory_allocated())
        return int(torch.cuda.memory_allocated(self._parse(device)))

    def memory_reserved(self, device: Optional[DeviceLike] = None) -> int:
        if device is None:
            return int(torch.cuda.memory_reserved())
        return int(torch.cuda.memory_reserved(self._parse(device)))

    def max_memory_reserved(self, device: Optional[DeviceLike] = None) -> int:
        if device is None:
            return int(torch.cuda.max_memory_reserved())
        return int(torch.cuda.max_memory_reserved(self._parse(device)))

    def reset_peak_memory_stats(self, device: Optional[DeviceLike] = None) -> None:
        if device is None:
            torch.cuda.reset_peak_memory_stats()
            return
        torch.cuda.reset_peak_memory_stats(self._parse(device))

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()

    def register_host_memory(self, address: int, size_bytes: int) -> None:
        assert address > 0, f"address must be positive, got {address}"
        assert size_bytes > 0, f"size_bytes must be positive, got {size_bytes}"
        # cudaHostRegister 标志位：1 (PORTABLE) | 2 (MAPPED)，允许进程内多上下文与设备直接映射访问
        err: int = torch.cuda.cudart().cudaHostRegister(address, size_bytes, 1 | 2)
        torch.cuda.check_error(err)

    def unregister_host_memory(self, address: int) -> None:
        assert address > 0, f"address must be positive, got {address}"
        err: int = torch.cuda.cudart().cudaHostUnregister(address)
        torch.cuda.check_error(err)

    def get_host_device_pointer(self, address: int) -> int:
        assert address > 0, f"address must be positive, got {address}"
        lib: ctypes.CDLL = self._load_cudart_lib()
        get_device_ptr = lib.cudaHostGetDevicePointer
        get_device_ptr.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        get_device_ptr.restype = ctypes.c_int

        device_ptr = ctypes.c_void_p()
        err: int = get_device_ptr(ctypes.byref(device_ptr), ctypes.c_void_p(address), 0)
        torch.cuda.check_error(err)
        assert device_ptr.value is not None, f"cudaHostGetDevicePointer returned null for host address {address:#x}"
        return int(device_ptr.value)

    # --- 流、事件与同步 ---
    def create_stream(self, **kwargs: Any) -> torch.cuda.Stream:
        return torch.cuda.Stream(**kwargs)

    def stream(self, stream: Optional[DeviceStream]) -> ContextManager[None]:
        return torch.cuda.stream(stream)

    def current_stream(self, device_id: Optional[int] = None) -> torch.cuda.Stream:
        if device_id is None:
            return torch.cuda.current_stream()
        return torch.cuda.current_stream(device_id)

    def create_event(self, **kwargs: Any) -> torch.cuda.Event:
        return torch.cuda.Event(**kwargs)

    def synchronize(self, device: Optional[DeviceLike] = None) -> None:
        if device is None:
            torch.cuda.synchronize()
            return
        torch.cuda.synchronize(self._parse(device))

    # --- 随机数状态 ---
    def manual_seed_all(self, seed: int) -> None:
        torch.cuda.manual_seed_all(seed)

    # --- 内部辅助方法 ---
    def _load_cudart_lib(self) -> ctypes.CDLL:
        """优先从当前进程已加载符号解析 ``cudaHostGetDevicePointer``，否则回退加载 ``libcudart``。"""
        process_lib = ctypes.CDLL(None)
        if hasattr(process_lib, "cudaHostGetDevicePointer"):
            return process_lib

        cudart_name: Optional[str] = ctypes.util.find_library("cudart")
        for lib_name in (cudart_name, "libcudart.so"):
            if not lib_name:
                continue
            try:
                lib = ctypes.CDLL(lib_name)
            except OSError:
                continue
            if hasattr(lib, "cudaHostGetDevicePointer"):
                return lib
        raise RuntimeError("Failed to locate libcudart providing cudaHostGetDevicePointer.")
