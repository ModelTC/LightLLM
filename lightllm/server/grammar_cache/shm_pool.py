"""SHM arena wrapper exposing whole-entry ``write`` and ``read`` over 4 KiB page runs."""

import errno
import os
from typing import Any, Optional

from lightllm.utils.shm_utils import ServiceSharedMemory, create_or_link_shm

from .page_manager import PageRuns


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


class GrammarShmPool:
    """Wraps a single POSIX SHM arena and provides whole-entry ``write`` and ``read`` over ``PageRuns``."""

    def __init__(self, shm: ServiceSharedMemory, page_size: int = 4096):
        assert page_size >= 4096, f"page_size must be >= 4096, got {page_size}"
        self._shm: Optional[ServiceSharedMemory] = shm
        self.name = shm.name
        self.size = shm.size
        self.page_size = int(page_size)

    @classmethod
    def create(
        cls,
        pool_name: str,
        pool_bytes: int,
        page_size: int = 4096,
        reserve_bytes: int = 0,
    ) -> "GrammarShmPool":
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
        return cls(shm=shm, page_size=page_size)

    @classmethod
    def link(cls, pool_name: str, page_size: int = 4096) -> "GrammarShmPool":
        """Attach to an existing POSIX SHM arena created by the metadata server."""
        shm = create_or_link_shm(name=pool_name, expected_size=-1, force_mode="link")
        return cls(shm=shm, page_size=page_size)

    @property
    def buf(self) -> Optional[memoryview]:
        return self._shm.buf if self._shm is not None else None

    def write(self, page_runs: PageRuns, payload: bytes) -> None:
        """Write ``payload`` across ``page_runs`` in the backing SHM arena."""
        shm_buf = self._require_buf()
        total_bytes = len(payload)
        expected_pages = (total_bytes + self.page_size - 1) // self.page_size if total_bytes > 0 else 0
        actual_pages = sum(count for _, count in page_runs)
        if actual_pages != expected_pages:
            raise ValueError(
                f"Grammar cache page count mismatch: total_bytes={total_bytes}, "
                f"pages={actual_pages}, expected={expected_pages}"
            )
        written = 0
        for start_page, count in page_runs:
            chunk_len = min(count * self.page_size, total_bytes - written)
            offset = start_page * self.page_size
            shm_buf[offset : offset + chunk_len] = payload[written : written + chunk_len]
            written += chunk_len

    def read(self, page_runs: PageRuns, total_bytes: int) -> bytes:
        """Read ``total_bytes`` from ``page_runs`` without intermediate per-page bytes copies."""
        shm_buf = self._require_buf()
        if total_bytes <= 0:
            raise ValueError(f"Grammar cache entry total_bytes must be positive, got {total_bytes}")
        expected_pages = (total_bytes + self.page_size - 1) // self.page_size
        actual_pages = sum(count for _, count in page_runs)
        if actual_pages != expected_pages:
            raise ValueError(
                f"Grammar cache entry metadata mismatch: total_bytes={total_bytes}, "
                f"pages={actual_pages}, expected={expected_pages}"
            )
        if len(page_runs) == 1:
            start_page, _ = page_runs[0]
            offset = start_page * self.page_size
            return bytes(shm_buf[offset : offset + total_bytes])
        out = bytearray(total_bytes)
        copied = 0
        for start_page, count in page_runs:
            chunk_len = min(count * self.page_size, total_bytes - copied)
            offset = start_page * self.page_size
            out[copied : copied + chunk_len] = shm_buf[offset : offset + chunk_len]
            copied += chunk_len
        return bytes(out)

    def close(self, unlink: bool = False) -> None:
        shm = self._shm
        if shm is None:
            return
        self._shm = None
        if unlink:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            finally:
                shm.close()
        else:
            shm.close()

    def _require_buf(self) -> memoryview:
        if self._shm is None:
            raise RuntimeError("Grammar SHM pool is closed")
        return self._shm.buf
