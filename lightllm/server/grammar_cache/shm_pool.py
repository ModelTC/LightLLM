"""SHM 共享内存池封装：提供按 4 KiB 页索引的整条 ``write`` 与 ``read`` 接口。"""

import os
from typing import Tuple

from lightllm.utils.shm_utils import ServiceSharedMemory, create_or_link_shm


class GrammarShmPool:
    """包裹单块常驻 POSIX SHM 池，提供按 4 KiB 页索引的整条 ``write`` 与 ``read`` 接口。

    底层共享内存由 launcher 拉起的 ``service_shm_cleanup`` 进程在服务退出后按服务前缀统一回收，
    因此本类不提供 ``close`` / ``unlink`` 生命周期接口。
    """

    def __init__(self, shm: ServiceSharedMemory, page_size: int = 4096):
        assert page_size >= 4096, f"page_size must be >= 4096, got {page_size}"
        self._shm = shm
        self.name = shm.name
        self.size = shm.size
        self.page_size = int(page_size)

    @classmethod
    def create(
        cls,
        pool_name: str,
        pool_bytes: int,
        page_size: int = 4096,
    ) -> "GrammarShmPool":
        """创建并在 tmpfs 中提前实体化分配单块 POSIX SHM 池。"""
        shm = create_or_link_shm(
            name=pool_name,
            expected_size=pool_bytes,
            force_mode="create",
        )
        try:
            # 启动时提前在 tmpfs 中实体化全部底层页，避免运行期缺页触发 SIGBUS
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
        """挂载由元数据服务创建的既有 POSIX SHM 池。"""
        shm = create_or_link_shm(name=pool_name, expected_size=-1, force_mode="link")
        return cls(shm=shm, page_size=page_size)

    def write(self, page_indexes: Tuple[int, ...], payload: bytes) -> None:
        """将 ``payload`` 按 ``page_indexes`` 写入底层 SHM 池。"""
        shm_buf = self._shm.buf
        total_bytes = len(payload)
        expected_pages = (total_bytes + self.page_size - 1) // self.page_size if total_bytes > 0 else 0
        if len(page_indexes) != expected_pages:
            raise ValueError(
                f"Grammar cache page count mismatch: total_bytes={total_bytes}, "
                f"pages={len(page_indexes)}, expected={expected_pages}"
            )
        written = 0
        for page_idx in page_indexes:
            chunk_len = min(self.page_size, total_bytes - written)
            offset = page_idx * self.page_size
            shm_buf[offset : offset + chunk_len] = payload[written : written + chunk_len]
            written += chunk_len

    def read(self, page_indexes: Tuple[int, ...], total_bytes: int) -> bytes:
        """从 ``page_indexes`` 读取 ``total_bytes`` 字节，避免中间逐页创建临时 ``bytes`` 拷贝。"""
        shm_buf = self._shm.buf
        if total_bytes <= 0:
            raise ValueError(f"Grammar cache entry total_bytes must be positive, got {total_bytes}")
        expected_pages = (total_bytes + self.page_size - 1) // self.page_size
        if len(page_indexes) != expected_pages:
            raise ValueError(
                f"Grammar cache entry metadata mismatch: total_bytes={total_bytes}, "
                f"pages={len(page_indexes)}, expected={expected_pages}"
            )
        if len(page_indexes) == 1:
            offset = page_indexes[0] * self.page_size
            return bytes(shm_buf[offset : offset + total_bytes])
        out = bytearray(total_bytes)
        copied = 0
        for page_idx in page_indexes:
            chunk_len = min(self.page_size, total_bytes - copied)
            offset = page_idx * self.page_size
            out[copied : copied + chunk_len] = shm_buf[offset : offset + chunk_len]
            copied += chunk_len
        return bytes(out)
