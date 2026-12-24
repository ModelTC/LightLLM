"""Thread-safe metadata LRU managing a single pre-allocated 4 KiB-paged POSIX SHM arena."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.shm_utils import ServiceSharedMemory, get_service_shm_name

from .shm_io import create_pool_shm

MetaKey = Tuple[str, str, str]  # (serialization_version, kind, value)


class GrammarMetadataStore:
    """In-memory LRU metadata store over one pre-allocated 4 KiB-paged SHM arena."""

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
        self.page_size = max(4096, int(page_size))
        self._max_items = max(1, int(max_items))
        self._max_cache_bytes = max(0, int(max_cache_bytes))
        self._max_total_shm_bytes = max(0, int(max_total_shm_bytes))
        self._shm_reserve_bytes = max(0, int(shm_reserve_bytes))

        self._lock = threading.RLock()
        self._resident: OrderedDict[MetaKey, _Entry] = OrderedDict()
        self._resident_bytes = 0
        self._hits = 0
        self._misses = 0
        self._shm_rejects = 0

        self._num_pages = 0
        self._pool_bytes = 0
        self.pool_shm_name = ""
        self._pool_shm: Optional[ServiceSharedMemory] = None
        self._free_pages: List[int] = []
        self._uncommitted: Set[int] = set()

        if self._max_cache_bytes > 0:
            self._num_pages = self._max_total_shm_bytes // self.page_size
            self._pool_bytes = self._num_pages * self.page_size
            if self._pool_bytes > 0:
                self.pool_shm_name = get_service_shm_name(pool_shm_name)
                self._pool_shm = create_pool_shm(
                    pool_name=self.pool_shm_name,
                    pool_bytes=self._pool_bytes,
                    reserve_bytes=self._shm_reserve_bytes,
                )
                # Store free page IDs descending so pop() allocates ascending pages in O(1).
                self._free_pages = list(range(self._num_pages - 1, -1, -1))

        self._max_entry_bytes = (
            min(max(0, int(max_entry_bytes)), self._max_cache_bytes, self._pool_bytes)
            if self._max_cache_bytes > 0 and self._pool_bytes > 0
            else 0
        )

    @property
    def pool_buf(self) -> Optional[memoryview]:
        return self._pool_shm.buf if self._pool_shm is not None else None

    def pool_info(self) -> Tuple[str, int]:
        """Return ``(pool_shm_name, page_size)`` so clients attach once at startup."""
        return (self.pool_shm_name, self.page_size)

    def query(self, key: MetaKey) -> Tuple[bool, Tuple[int, ...], int, Tuple[bytes, ...]]:
        """Look up ``key`` in the LRU and return ``(exists, page_indexes, total_bytes, page_digests)``."""
        with self._lock:
            entry = self._resident.get(key)
            if entry is None:
                self._misses += 1
                return (False, (), 0, ())
            self._resident.move_to_end(key)
            self._hits += 1
            return (True, entry.page_indexes, entry.total_bytes, entry.page_digests)

    def alloc_pages(self, page_count: int) -> Tuple[int, ...]:
        """Reserve ``page_count`` 4 KiB pages for a local write; returns ``()`` if caching is skipped."""
        page_count = int(page_count)
        if page_count <= 0:
            raise ValueError(f"page_count must be positive, got {page_count}")
        max_entry_pages = (self._max_entry_bytes + self.page_size - 1) // self.page_size
        if self._max_cache_bytes <= 0 or self._pool_bytes <= 0 or page_count > max_entry_pages:
            return ()

        with self._lock:
            while self._resident and len(self._free_pages) < page_count:
                _, evicted = self._resident.popitem(last=False)
                self._resident_bytes -= evicted.total_bytes
                self._return_pages_locked(evicted.page_indexes)
            if len(self._free_pages) < page_count:
                self._shm_rejects += 1
                raise ServerBusyError(
                    f"Grammar SHM pool full: need {page_count} pages, {len(self._free_pages)}/{self._num_pages} free",
                    status_code=503,
                )
            pages = tuple(self._free_pages.pop() for _ in range(page_count))
            self._uncommitted.update(pages)
            return pages

    def publish(
        self,
        *,
        key: MetaKey,
        page_indexes: Tuple[int, ...],
        total_bytes: int,
        page_digests: Tuple[bytes, ...],
    ) -> bool:
        """Publish already-written ``page_indexes`` and their per-page MD5 digests into the resident LRU."""
        pages = tuple(int(p) for p in page_indexes)
        total_bytes = int(total_bytes)
        digests = tuple(bytes(d) for d in page_digests)
        with self._lock:
            self._uncommitted.difference_update(pages)
            if (
                self._max_cache_bytes <= 0
                or total_bytes <= 0
                or total_bytes > self._max_entry_bytes
                or len(pages) != len(digests)
            ):
                self._return_pages_locked(pages)
                return False

            old = self._resident.pop(key, None)
            if old is not None:
                self._resident_bytes -= old.total_bytes
                self._return_pages_locked(old.page_indexes)
            while self._resident and (
                len(self._resident) + 1 > self._max_items or self._resident_bytes + total_bytes > self._max_cache_bytes
            ):
                _, evicted = self._resident.popitem(last=False)
                self._resident_bytes -= evicted.total_bytes
                self._return_pages_locked(evicted.page_indexes)

            self._resident[key] = _Entry(
                key=key,
                page_indexes=pages,
                total_bytes=total_bytes,
                page_digests=digests,
            )
            self._resident.move_to_end(key)
            self._resident_bytes += total_bytes
            return True

    def release_pages(self, page_indexes: Tuple[int, ...]) -> None:
        """Return unpublished pages back to the free list (error path or client disconnect)."""
        with self._lock:
            reclaimable = [int(p) for p in page_indexes if int(p) in self._uncommitted]
            self._uncommitted.difference_update(reclaimable)
            self._return_pages_locked(reclaimable)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "resident_items": len(self._resident),
                "resident_bytes": self._resident_bytes,
                "uncommitted_pages": len(self._uncommitted),
                "shm_rejects": self._shm_rejects,
                "free_pages": len(self._free_pages),
                "total_pages": self._num_pages,
                "page_size": self.page_size,
            }

    def shutdown(self) -> None:
        with self._lock:
            self._resident.clear()
            self._free_pages.clear()
            self._uncommitted.clear()
            self._resident_bytes = 0
            pool_shm = self._pool_shm
            self._pool_shm = None
            self.pool_shm_name = ""
            self._pool_bytes = 0
            self._num_pages = 0
        if pool_shm is not None:
            try:
                pool_shm.unlink()
            except FileNotFoundError:
                pass
            finally:
                pool_shm.close()

    def _return_pages_locked(self, page_indexes: Any) -> None:
        pages = list(page_indexes)
        for page in reversed(pages):
            self._free_pages.append(int(page))


def create_grammar_metadata_store() -> GrammarMetadataStore:
    """Construct the node-wide ``GrammarMetadataStore`` from environment limits."""
    from lightllm.utils.envs_utils import (
        get_grammar_cache_max_bytes,
        get_grammar_cache_max_entry_bytes,
        get_grammar_cache_max_items,
        get_grammar_cache_max_total_shm_bytes,
        get_grammar_shm_reserve_bytes,
    )

    return GrammarMetadataStore(
        max_items=get_grammar_cache_max_items(),
        max_cache_bytes=get_grammar_cache_max_bytes(),
        max_entry_bytes=get_grammar_cache_max_entry_bytes(),
        max_total_shm_bytes=get_grammar_cache_max_total_shm_bytes(),
        shm_reserve_bytes=get_grammar_shm_reserve_bytes(),
    )


@dataclass
class _Entry:
    # 缓存逻辑键 (serialization_version, kind, value)，用于在 resident LRU 中索引
    key: MetaKey
    # 该条目在 4 KiB 预分配 SHM 池中占用的页面索引元组，按数据顺序排列
    page_indexes: Tuple[int, ...]
    # 序列化 JSON UTF-8 实际总字节数（单位：字节），用于字节上限记账与尾页裁剪
    total_bytes: int
    # 与 page_indexes 一一对应的每页有效数据 MD5 摘要元组（16B bytes），用于读取软校验
    page_digests: Tuple[bytes, ...]
