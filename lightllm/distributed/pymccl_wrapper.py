"""摩尔线程 MCCL 纯 Python ctypes 封装，镜像提供与 ``pynccl_wrapper`` 等同的接口。"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import platform
from typing import Any, Optional

from lightllm.distributed.pynccl_wrapper import (
    Function,
    NCCLLibrary,
    buffer_type,
    cudaStream_t,
    ncclComm_t,
    ncclDataTypeEnum,
    ncclDataType_t,
    ncclRedOpTypeEnum,
    ncclRedOp_t,
    ncclResult_t,
    ncclUniqueId,
)
from lightllm.utils.envs_utils import get_env_nccl_so_path

logger = logging.getLogger(__name__)


def find_mccl_library(so_file: Optional[str] = None) -> str:
    """按优先级解析 MCCL 动态库路径：显式参数 -> ``LIGHTLLM_NCCL_SO_PATH`` -> 系统自动发现。"""
    if so_file:
        logger.info("Using explicitly specified MCCL library %s", so_file)
        return so_file

    env_so_file: Optional[str] = get_env_nccl_so_path()
    if env_so_file is not None:
        logger.info("Found mccl from environment variable LIGHTLLM_NCCL_SO_PATH=%s", env_so_file)
        return env_so_file

    resolved: str = ctypes.util.find_library("mccl") or "libmccl.so"
    logger.info("Found mccl from library %s", resolved)
    return resolved


class MCCLLibrary(NCCLLibrary):
    """基于 ``libmccl.so`` 的集合通信封装，暴露与 ``NCCLLibrary`` 完全一致的调用接口。"""

    # 与 NCCLLibrary 保持同构的进程级库句柄/符号缓存，避免重复加载动态库并隔离 NCCL 缓存。
    path_to_library_cache: dict[str, Any] = {}
    path_to_dict_mapping: dict[str, dict[str, Any]] = {}

    def __init__(self, so_file: Optional[str] = None) -> None:
        resolved_so_file: str = so_file or find_mccl_library()
        allow_version_fallback: bool = (
            not so_file and get_env_nccl_so_path() is None and resolved_so_file == "libmccl.so"
        )
        candidates: tuple[str, ...] = ("libmccl.so", "libmccl.so.2") if allow_version_fallback else (resolved_so_file,)

        if resolved_so_file in MCCLLibrary.path_to_dict_mapping:
            self.lib = MCCLLibrary.path_to_library_cache[resolved_so_file]
            self._funcs = MCCLLibrary.path_to_dict_mapping[resolved_so_file]
            return

        lib: Optional[ctypes.CDLL] = None
        loaded_so_file: str = resolved_so_file
        last_error: Optional[Exception] = None
        for candidate in candidates:
            try:
                lib = ctypes.CDLL(candidate)
                loaded_so_file = candidate
                break
            except Exception as exc:
                last_error = exc

        if lib is None:
            logger.error(
                "Failed to load MCCL library from %s. "
                "It is expected if you are not running on MUSA GPUs. "
                "Otherwise, the mccl library might not exist, be corrupted "
                "or it does not support the current platform %s. "
                "If you already have the library, please set the "
                "environment variable LIGHTLLM_NCCL_SO_PATH "
                "to point to the correct mccl library path.",
                resolved_so_file,
                platform.platform(),
            )
            assert last_error is not None
            raise last_error

        funcs: dict[str, Any] = self._load_exported_functions(lib)
        MCCLLibrary.path_to_library_cache[resolved_so_file] = lib
        MCCLLibrary.path_to_dict_mapping[resolved_so_file] = funcs
        if loaded_so_file != resolved_so_file:
            MCCLLibrary.path_to_library_cache[loaded_so_file] = lib
            MCCLLibrary.path_to_dict_mapping[loaded_so_file] = funcs
        self.lib = lib
        self._funcs = funcs

    def NCCL_CHECK(self, result: ncclResult_t) -> None:
        if result != 0:
            error_str: str = self.ncclGetErrorString(result)
            raise RuntimeError(f"MCCL error: {error_str}")

    @classmethod
    def _load_exported_functions(cls, lib: Any) -> dict[str, Any]:
        if hasattr(lib, "mcclGetUniqueId") or hasattr(lib, "mcclGetErrorString"):
            symbol_prefix = "mccl"
        elif hasattr(lib, "ncclGetUniqueId") or hasattr(lib, "ncclGetErrorString"):
            symbol_prefix = "nccl"
        else:
            symbol_prefix = "mccl"

        funcs: dict[str, Any] = {}
        for func in cls.exported_functions:
            symbol_name: str = f"{symbol_prefix}{func.name[4:]}"
            fn = getattr(lib, symbol_name)
            fn.restype = func.restype
            fn.argtypes = func.argtypes
            funcs[func.name] = fn
        return funcs


__all__ = [
    "Function",
    "MCCLLibrary",
    "find_mccl_library",
    "ncclDataTypeEnum",
    "ncclDataType_t",
    "ncclRedOpTypeEnum",
    "ncclRedOp_t",
    "ncclResult_t",
    "ncclUniqueId",
    "ncclComm_t",
    "cudaStream_t",
    "buffer_type",
]
