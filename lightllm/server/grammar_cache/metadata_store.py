"""Thread-safe metadata LRU coordinating ``ShmPageManager`` and ``GrammarShmPool``."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Dict, Optional, Tuple

from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.shm_utils import get_service_shm_name

from .page_manager import ShmPageManager
from .shm_pool import GrammarShmPool

MetaKey = Tuple[str, str, str]  # (serialization_version, kind, value)


class GrammarMetadataStore:
    """In-memory LRU metadata store over a 4 KiB-paged SHM pool and page allocator."""

    def __init__(
        self,
        *,
        max_items: int = 512,
        max_cache_bytes: int = 256 * 1024 * 1024,
        max_entry_bytes: int = 32 * 1024 * 1024,
        max_total_shm_bytes: int = 512 * 1024 * 1024,
        shm_reserve_bytes: int = 256 * 1024 * 1024,
        page_size: int = 4096,
        pool_shm_name: str = "grammar_cache_pool",
    ):
        assert page_size >= 4096, f"page_size must be >= 4096, got {page_size}"
        assert max_items >= 1, f"max_items must be >= 1, got {max_items}"
        assert max_cache_bytes >= 0, f"max_cache_bytes must be non-negative, got {max_cache_bytes}"
        assert max_entry_bytes >= 0, f"max_entry_bytes must be non-negative, got {max_entry_bytes}"
        assert max_total_shm_bytes >= 0, f"max_total_shm_bytes must be non-negative, got {max_total_shm_bytes}"
        assert shm_reserve_bytes >= 0, f"shm_reserve_bytes must be non-negative, got {shm_reserve_bytes}"
        self.page_size = int(page_size)
        self._max_items = int(max_items)
        self._max_cache_bytes = int(max_cache_bytes)

        self._lock = threading.RLock()
        self._resident: OrderedDict[MetaKey, _Entry] = OrderedDict()
        self._resident_bytes = 0
        self._hits = 0
        self._misses = 0
        self._shm_rejects = 0

        self._pool_bytes = 0
        self.pool_shm_name = ""
        self._pool: Optional[GrammarShmPool] = None
        num_pages = 0

        if self._max_cache_bytes > 0:
            num_pages = int(max_total_shm_bytes) // self.page_size
            self._pool_bytes = num_pages * self.page_size
            if self._pool_bytes > 0:
                self.pool_shm_name = get_service_shm_name(pool_shm_name)
                self._pool = GrammarShmPool.create(
                    pool_name=self.pool_shm_name,
                    pool_bytes=self._pool_bytes,
                    page_size=self.page_size,
                    reserve_bytes=int(shm_reserve_bytes),
                )

        self._page_manager = ShmPageManager(num_pages)
        self._max_entry_bytes = (
            min(int(max_entry_bytes), self._max_cache_bytes, self._pool_bytes)
            if self._max_cache_bytes > 0 and self._pool_bytes > 0
            else 0
        )

    @property
    def pool(self) -> Optional[GrammarShmPool]:
        return self._pool

    def pool_info(self) -> Tuple[str, int]:
        """Return ``(pool_shm_name, page_size)`` so clients attach once at startup."""
        return (self.pool_shm_name, self.page_size)

    def query(self, key: MetaKey) -> Tuple[bool, Tuple[int, ...], int, int]:
        """Look up ``key`` in the LRU and return ``(exists, page_indexes, total_bytes, generation)``."""
        with self._lock:
            entry = self._resident.get(key)
            if entry is None:
                self._misses += 1
                return (False, (), 0, 0)
            self._resident.move_to_end(key)
            self._hits += 1
            return (True, entry.page_indexes, entry.total_bytes, entry.generation)

    def verify_generation(self, key: MetaKey, generation: int) -> bool:
        """Confirm ``key`` is still resident with the exact monotonic ``generation`` after a local SHM read."""
        expected_generation = int(generation)
        with self._lock:
            entry = self._resident.get(key)
            return entry is not None and entry.generation == expected_generation

    def alloc_pages(self, page_count: int) -> Tuple[Tuple[int, ...], int]:
        """Reserve ``page_count`` 4 KiB pages and return ``(page_indexes, generation)``; ``((), 0)`` skips caching."""
        page_count = int(page_count)
        if page_count <= 0:
            raise ValueError(f"page_count must be positive, got {page_count}")
        max_entry_pages = (self._max_entry_bytes + self.page_size - 1) // self.page_size
        if self._max_cache_bytes <= 0 or self._pool_bytes <= 0 or page_count > max_entry_pages:
            return ((), 0)

        with self._lock:
            while self._resident and self._page_manager.free_count < page_count:
                _, evicted = self._resident.popitem(last=False)
                self._resident_bytes -= evicted.total_bytes
                self._page_manager.release(evicted.page_indexes)
            page_indexes, generation = self._page_manager.alloc(page_count)
            if not page_indexes:
                self._shm_rejects += 1
                raise ServerBusyError(
                    f"Grammar SHM pool full: need {page_count} pages, "
                    f"{self._page_manager.free_count}/{self._page_manager.num_pages} free",
                    status_code=503,
                )
            return (page_indexes, generation)

    def publish(
        self,
        *,
        key: MetaKey,
        page_indexes: Tuple[int, ...],
        total_bytes: int,
        generation: int,
    ) -> bool:
        """将已写入的 ``page_indexes`` 及 ``alloc_pages`` 返回的 ``generation`` 发布进常驻 LRU。"""
        pages = tuple(int(p) for p in page_indexes)
        total_bytes = int(total_bytes)
        gen = int(generation)
        with self._lock:
            expected_pages = (total_bytes + self.page_size - 1) // self.page_size if total_bytes > 0 else 0
            if (
                self._max_cache_bytes <= 0
                or total_bytes <= 0
                or total_bytes > self._max_entry_bytes
                or len(pages) != expected_pages
            ):
                self._page_manager.release(pages)
                return False

            old = self._resident.pop(key, None)
            if old is not None:
                self._resident_bytes -= old.total_bytes
                self._page_manager.release(old.page_indexes)
            while self._resident and (
                len(self._resident) + 1 > self._max_items or self._resident_bytes + total_bytes > self._max_cache_bytes
            ):
                _, evicted = self._resident.popitem(last=False)
                self._resident_bytes -= evicted.total_bytes
                self._page_manager.release(evicted.page_indexes)

            self._resident[key] = _Entry(
                key=key,
                page_indexes=pages,
                total_bytes=total_bytes,
                generation=gen,
            )
            self._resident.move_to_end(key)
            self._resident_bytes += total_bytes
            return True

    def release_pages(self, page_indexes: Tuple[int, ...]) -> None:
        """Return unpublished pages back to the free list (write failure or client disconnect)."""
        with self._lock:
            self._page_manager.release(page_indexes)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "resident_items": len(self._resident),
                "resident_bytes": self._resident_bytes,
                "shm_rejects": self._shm_rejects,
                "free_pages": self._page_manager.free_count,
                "total_pages": self._page_manager.num_pages,
                "page_size": self.page_size,
            }

    def shutdown(self) -> None:
        with self._lock:
            self._resident.clear()
            self._page_manager.clear()
            self._resident_bytes = 0
            pool = self._pool
            self._pool = None
            self.pool_shm_name = ""
            self._pool_bytes = 0
        if pool is not None:
            pool.close(unlink=True)


@dataclass
class _Entry:
    # 缓存逻辑键 (serialization_version, kind, value)，用于在 resident LRU 中索引
    key: MetaKey
    # 该条目在 4 KiB 预分配 SHM 池中占用的页号元组，按数据顺序排列
    page_indexes: Tuple[int, ...]
    # 序列化 JSON UTF-8 实际总字节数（单位：字节），用于字节上限记账与尾页裁剪
    total_bytes: int
    # alloc_pages 分配的单调递增版本号（永不复用），用于读后复核防止并发驱逐覆写撕裂
    generation: int
