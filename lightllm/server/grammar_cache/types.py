"""POSIX SHM read/write and capacity helpers for shared grammar artifacts."""

import errno
import os
from typing import Any

from lightllm.utils.shm_utils import create_or_link_shm


def shm_name_for_artifact(entry_id: int) -> str:
    """Logical POSIX SHM name (before service prefix) for one immutable cache entry."""
    return f"gcache_{int(entry_id)}"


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


def read_artifact_bytes(entry_id: int, payload_len: int) -> bytes:
    """Read one cached grammar artifact from POSIX SHM."""
    shm_name = shm_name_for_artifact(entry_id)
    shm = create_or_link_shm(shm_name, -1, force_mode="link")
    try:
        if shm.size < payload_len:
            raise ValueError(f"Grammar artifact {shm_name} truncated: expected {payload_len} bytes, got {shm.size}")
        return bytes(shm.buf[:payload_len])
    finally:
        shm.close()


def write_artifact_bytes(entry_id: int, payload: bytes) -> None:
    """Attach to a metadata-server-created POSIX SHM segment and write ``payload``."""
    shm_name = shm_name_for_artifact(entry_id)
    shm = create_or_link_shm(shm_name, -1, force_mode="link")
    try:
        if shm.size < len(payload):
            raise ValueError(f"Grammar artifact {shm_name} too small: expected {len(payload)} bytes, got {shm.size}")
        shm.buf[: len(payload)] = payload
    finally:
        shm.close()
