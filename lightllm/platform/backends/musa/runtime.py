"""摩尔线程 MUSA 设备运行时，通过 torchada 复用 CUDA 的流、事件和通信接口。"""

from __future__ import annotations

import ctypes
import ctypes.util

import torch

from lightllm.platform.backends.cuda.runtime import CudaRuntime


class MusaRuntime(CudaRuntime):
    """设备归属和可用性以 PyTorch 注册的 MUSA 后端为准。"""

    # --- 平台标识与分布式通信 ---
    @property
    def device_type(self) -> str:
        # torchada 将 CUDA 设备构造请求映射为 musa，张量的 device.type 也为 musa。
        return "musa"

    @property
    def visible_devices_env(self) -> str:
        return "MUSA_VISIBLE_DEVICES"

    # --- 设备探测与上下文管理 ---
    def is_available(self) -> bool:
        # torchada 默认保留 torch.cuda.is_available() 的原始结果。
        return hasattr(torch, "musa") and bool(torch.musa.is_available())

    # --- 锁页主机内存与 IPC 回收 ---
    def ipc_collect(self) -> None:
        if hasattr(torch, "musa") and hasattr(torch.musa, "ipc_collect"):
            torch.musa.ipc_collect()
            return
        torch.cuda.ipc_collect()

    def register_host_memory(self, address: int, size_bytes: int) -> None:
        assert address > 0, f"address must be positive, got {address}"
        assert size_bytes > 0, f"size_bytes must be positive, got {size_bytes}"
        musart = torch.musa.musart()
        # PORTABLE | MAPPED，允许多个设备上下文访问映射的共享内存。
        err = musart.musaHostRegister(address, size_bytes, 1 | 2)
        if err != musart.musaError.success:
            raise RuntimeError(f"musaHostRegister failed: {err}")

    def unregister_host_memory(self, address: int) -> None:
        assert address > 0, f"address must be positive, got {address}"
        musart = torch.musa.musart()
        err = musart.musaHostUnregister(address)
        if err != musart.musaError.success:
            raise RuntimeError(f"musaHostUnregister failed: {err}")

    def get_host_device_pointer(self, address: int) -> int:
        """torch.musa.musart() 未暴露地址查询接口，直接调用 MUSA 运行库。"""
        assert address > 0, f"address must be positive, got {address}"
        lib: ctypes.CDLL = self._load_musart_lib()
        get_device_ptr = lib.musaHostGetDevicePointer
        get_device_ptr.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        get_device_ptr.restype = ctypes.c_int

        device_ptr = ctypes.c_void_p()
        err: int = get_device_ptr(ctypes.byref(device_ptr), ctypes.c_void_p(address), 0)
        if err != 0 or not device_ptr.value:
            raise RuntimeError(f"musaHostGetDevicePointer failed for host address {address:#x}, error {err}")
        return int(device_ptr.value)

    # --- 内部辅助方法 ---
    @staticmethod
    def _load_musart_lib() -> ctypes.CDLL:
        """优先复用进程已加载符号，其次按常见 SONAME 回退加载 ``libmusart``。"""
        process_lib = ctypes.CDLL(None)
        if hasattr(process_lib, "musaHostGetDevicePointer"):
            return process_lib

        # 仅安装运行库的环境可能没有 libmusart.so 开发包软链接。
        candidates = (
            ctypes.util.find_library("musart"),
            "libmusart.so",
            "libmusart.so.4",
            "libmusart.so.3",
            "libmusart.so.2",
            "libmusart.so.1",
        )
        for lib_name in candidates:
            if not lib_name:
                continue
            try:
                lib = ctypes.CDLL(lib_name)
            except OSError:
                continue
            if hasattr(lib, "musaHostGetDevicePointer"):
                return lib
        raise RuntimeError("Failed to locate libmusart providing musaHostGetDevicePointer.")
