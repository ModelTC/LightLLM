from abc import ABC, abstractmethod
from enum import Enum
import time
from typing import List, Optional, Sequence

import torch


class DiskTaskState(Enum):
    """Execution state of an individual block/page within a disk cache task."""

    INITIAL = 0
    WORKING = 1
    FINISHED = 2
    ABORTED = 3


class BaseDiskCacheTask(ABC):
    """Handle for an asynchronous disk cache read or write operation."""

    @abstractmethod
    def ready(self) -> bool:
        """Return True once all blocks in this task have completed or aborted."""

    @abstractmethod
    def data_safe(self) -> bool:
        """Return True once caller KV cache pages are safe to release/reuse.

        For write tasks, this becomes True as soon as all source bytes have been
        safely copied out or written to disk. For read tasks, this is equivalent
        to ``ready()``.
        """

    @abstractmethod
    def state(self) -> List[DiskTaskState]:
        """Return per-block execution states for all submitted blocks."""

    @property
    @abstractmethod
    def page_already_list(self) -> List[int]:
        """CPU page indices already present on disk when a write task was created."""

    def wait(self, timeout: Optional[float] = None, for_data_safe: bool = False) -> bool:
        """Block until the task reaches ``data_safe()`` or ``ready()``.

        Subclasses backed by condition variables or events should override this
        method to avoid polling. Returns True if the condition was met before
        ``timeout`` elapsed, False otherwise.
        """
        check = self.data_safe if for_data_safe else self.ready
        if check():
            return True
        deadline = None if timeout is None else time.monotonic() + timeout
        while not check():
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.001)
        return True


class BaseDiskCacheBackend(ABC):
    """Pluggable storage backend interface for ``DiskCacheWorker``.

    All concrete backends registered with ``create_disk_cache_backend`` should
    accept the uniform constructor signature::

        Backend(
            kvcache_tensor: torch.Tensor,   # 2D contiguous CPU uint8 [num_pages, page_bytes]
            storage_size: int,              # total capacity in bytes
            cache_dirs: Sequence[str],      # one or more storage directories / endpoints
            num_workers: int = 8,
            **kwargs,
        )
    """

    @property
    @abstractmethod
    def pages_per_block(self) -> int:
        """Number of KV cache pages grouped into a single addressable storage block."""

    @property
    def _n(self) -> int:
        """Backward-compatible alias for ``pages_per_block`` (used by MultiLevelKVCacheManager)."""
        return self.pages_per_block

    @property
    def supports_gpu_direct(self) -> bool:
        """Whether this backend provides direct GPU HBM <-> storage transfers."""
        return False

    @abstractmethod
    def query(self, hash_128s: Sequence[int]) -> List[bool]:
        """Check block-level presence for cumulative 128-bit page hashes.

        Returns one boolean per block (``ceil(len(hash_128s) / pages_per_block)``).
        """

    @abstractmethod
    def create(
        self,
        hash_128s: Sequence[int],
        kv_page_indexer: torch.Tensor,
        mode: str,
        start_pos: int = 0,
    ) -> BaseDiskCacheTask:
        """Create and submit an asynchronous read (``'r'``) or write (``'w'``) task.

        Args:
            hash_128s: Sequence of cumulative 128-bit integer page hashes.
            kv_page_indexer: 1D CPU integer tensor mapping each entry to a page
                row index in ``kvcache_tensor``.
            mode: ``'r'`` to read from storage into ``kvcache_tensor`` or ``'w'``
                to write from ``kvcache_tensor`` into storage.
            start_pos: Starting page offset (aligned down to ``pages_per_block``).
        """

    def read_pages(
        self,
        hash_128s: Sequence[int],
        kv_page_indexer: torch.Tensor,
        start_pos: int = 0,
        timeout: Optional[float] = None,
    ) -> bool:
        """Synchronous convenience wrapper around ``create(..., mode='r')``."""
        task = self.create(hash_128s=hash_128s, kv_page_indexer=kv_page_indexer, mode="r", start_pos=start_pos)
        if not task.wait(timeout=timeout, for_data_safe=False):
            self.abort(task)
            return False
        return all(s == DiskTaskState.FINISHED for s in task.state())

    def write_pages(
        self,
        hash_128s: Sequence[int],
        kv_page_indexer: torch.Tensor,
        start_pos: int = 0,
        timeout: Optional[float] = None,
        wait_for_data_safe: bool = True,
    ) -> BaseDiskCacheTask:
        """Synchronous convenience wrapper around ``create(..., mode='w')``."""
        task = self.create(hash_128s=hash_128s, kv_page_indexer=kv_page_indexer, mode="w", start_pos=start_pos)
        if not task.wait(timeout=timeout, for_data_safe=wait_for_data_safe):
            self.abort(task)
        return task

    @abstractmethod
    def abort(self, task: BaseDiskCacheTask) -> None:
        """Cancel an in-flight task and stop worker access to its KV cache pages."""

    @abstractmethod
    def active_threads(self, mode: str) -> int:
        """Return the number of currently active tasks/workers for ``mode`` ('r' or 'w')."""

    @abstractmethod
    def close(self) -> None:
        """Shut down workers, flush/close descriptors, and release resources (idempotent)."""

    def load_pages_to_gpu(
        self,
        hash_128s: Sequence[int],
        gpu_tensor: torch.Tensor,
        page_indexes: Sequence[int],
        stream: Optional[object] = None,
    ) -> bool:
        """Optional fast path loading cached pages directly into a GPU tensor."""
        raise NotImplementedError(f"{type(self).__name__} does not support GPU-direct loads")

    def persist_pages_from_gpu(
        self,
        hash_128s: Sequence[int],
        gpu_tensor: torch.Tensor,
        page_indexes: Sequence[int],
        stream: Optional[object] = None,
    ) -> bool:
        """Optional fast path persisting pages directly from a GPU tensor."""
        raise NotImplementedError(f"{type(self).__name__} does not support GPU-direct writes")

    def __enter__(self) -> "BaseDiskCacheBackend":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
