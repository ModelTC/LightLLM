from typing import List, Optional, Sequence

import torch

from .base import BaseDiskCacheBackend, BaseDiskCacheTask, DiskTaskState
from .direct_io import DirectIoDiskCacheBackend
from .lightmem_backend import LightMemDiskCacheBackend

SUPPORTED_DISK_CACHE_BACKENDS = ("direct_io", "lightmem", "mflashkv")


def parse_disk_cache_dirs(
    disk_cache_dir: Optional[str] = None,
    disk_cache_dirs: Optional[str] = None,
) -> List[str]:
    """Parse comma-separated disk cache directory configuration into a list of paths."""
    raw = disk_cache_dirs if disk_cache_dirs else disk_cache_dir
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part and part.strip()]


def resolve_default_num_workers(backend: str, num_dirs: int) -> int:
    """Choose a sensible default worker thread count when not explicitly configured."""
    if backend == "direct_io":
        return min(32, max(8, num_dirs * 4))
    if backend == "lightmem":
        return 8
    if backend == "mflashkv":
        return 8
    return 8


def create_disk_cache_backend(
    backend: str,
    kvcache_tensor: torch.Tensor,
    storage_size: int,
    cache_dirs: Sequence[str],
    num_workers: Optional[int] = None,
    **kwargs,
) -> BaseDiskCacheBackend:
    """Factory instantiating a configured ``BaseDiskCacheBackend`` implementation."""
    backend_name = (backend or "direct_io").strip().lower()
    dirs = [d.strip() for d in cache_dirs if d and d.strip()]
    workers = (
        int(num_workers)
        if (num_workers is not None and num_workers > 0)
        else resolve_default_num_workers(backend_name, max(1, len(dirs)))
    )

    if backend_name == "direct_io":
        return DirectIoDiskCacheBackend(
            kvcache_tensor=kvcache_tensor,
            storage_size=storage_size,
            cache_dirs=dirs,
            num_workers=workers,
            **kwargs,
        )

    if backend_name == "lightmem":
        return LightMemDiskCacheBackend(
            kvcache_tensor=kvcache_tensor,
            storage_size=storage_size,
            cache_dirs=dirs,
            num_workers=workers,
            **kwargs,
        )

    if backend_name == "mflashkv":
        try:
            from .mflashkv_backend import MFlashKVDiskBackend
        except ImportError as e:
            raise ImportError(
                "MFlashKV disk cache backend ('mflashkv') is not available; "
                "ensure lightllm.server.multi_level_kv_cache.disk_backends.mflashkv_backend is installed."
            ) from e
        return MFlashKVDiskBackend(
            kvcache_tensor=kvcache_tensor,
            storage_size=storage_size,
            cache_dirs=dirs,
            num_workers=workers,
            **kwargs,
        )

    raise ValueError(f"Unknown disk cache backend {backend!r}; expected one of {SUPPORTED_DISK_CACHE_BACKENDS}")


__all__ = [
    "BaseDiskCacheBackend",
    "BaseDiskCacheTask",
    "DirectIoDiskCacheBackend",
    "DiskTaskState",
    "LightMemDiskCacheBackend",
    "SUPPORTED_DISK_CACHE_BACKENDS",
    "create_disk_cache_backend",
    "parse_disk_cache_dirs",
    "resolve_default_num_workers",
]
