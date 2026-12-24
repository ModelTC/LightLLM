"""POSIX SHM arena creation, capacity check, and 4 KiB page MD5-verified I/O helpers."""

import errno
import hashlib
import os
from typing import Any, Tuple

from lightllm.utils.shm_utils import ServiceSharedMemory, create_or_link_shm


def check_shm_capacity(shm: Any, reserve_bytes: int = 0) -> None:
    """Ensure /dev/shm can back ``shm.size`` plus ``reserve_bytes`` without triggering SIGBUS."""
    try:
        stats = os.fstatvfs(shm._fd)
        available = stats.f_bavail * stats.f_frsize
        required = shm.size + max(0, int(reserve_bytes))
        if available < required:
            raise OSError(
                errno.ENOSPC,
                f"Shared memory {shm.name} needs {shm.size} bytes (+{max(0, int(reserve_bytes))} reserve) "
                f"in /dev/shm, {available} available",
            )
    except BaseException:
        try:
            shm.close()
        finally:
            shm.unlink()
        raise


def create_pool_shm(pool_name: str, pool_bytes: int, reserve_bytes: int = 0) -> ServiceSharedMemory:
    """Create and upfront-allocate a single POSIX SHM arena backed in tmpfs."""
    shm = create_or_link_shm(
        name=pool_name,
        expected_size=pool_bytes,
        force_mode="create",
        init_fn=lambda block: check_shm_capacity(shm=block, reserve_bytes=reserve_bytes),
    )
    try:
        os.posix_fallocate(shm._fd, 0, pool_bytes)
    except BaseException:
        try:
            shm.close()
        finally:
            shm.unlink()
        raise
    return shm


def read_pages_with_md5(
    *,
    shm_buf: memoryview,
    page_indexes: Tuple[int, ...],
    total_bytes: int,
    page_digests: Tuple[bytes, ...],
    page_size: int,
) -> bytes:
    """Read ``total_bytes`` from 4 KiB pages and verify every page's MD5 digest."""
    expected_pages = (total_bytes + page_size - 1) // page_size if total_bytes > 0 else 0
    if len(page_indexes) != expected_pages or len(page_digests) != expected_pages:
        raise ValueError(
            f"Grammar cache entry metadata mismatch: total_bytes={total_bytes}, "
            f"pages={len(page_indexes)}, digests={len(page_digests)}, expected={expected_pages}"
        )
    out = bytearray(total_bytes)
    copied = 0
    for page_idx, expected_digest in zip(page_indexes, page_digests):
        chunk_len = min(page_size, total_bytes - copied)
        offset = page_idx * page_size
        chunk = bytes(shm_buf[offset : offset + chunk_len])
        if hashlib.md5(chunk).digest() != expected_digest:
            raise ValueError(f"Grammar cache page MD5 mismatch at page_idx={page_idx}")
        out[copied : copied + chunk_len] = chunk
        copied += chunk_len
    return bytes(out)


def write_pages_with_md5(
    *,
    shm_buf: memoryview,
    page_indexes: Tuple[int, ...],
    payload: bytes,
    page_size: int,
) -> Tuple[bytes, ...]:
    """Write ``payload`` across 4 KiB pages and return per-page MD5 digests of valid bytes."""
    total_bytes = len(payload)
    expected_pages = (total_bytes + page_size - 1) // page_size if total_bytes > 0 else 0
    if len(page_indexes) != expected_pages:
        raise ValueError(
            f"Grammar cache page count mismatch: total_bytes={total_bytes}, "
            f"pages={len(page_indexes)}, expected={expected_pages}"
        )
    digests = []
    written = 0
    for page_idx in page_indexes:
        chunk_len = min(page_size, total_bytes - written)
        chunk = payload[written : written + chunk_len]
        offset = page_idx * page_size
        shm_buf[offset : offset + chunk_len] = chunk
        digests.append(hashlib.md5(chunk).digest())
        written += chunk_len
    return tuple(digests)
