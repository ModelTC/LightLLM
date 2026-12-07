from collections import OrderedDict, deque
import ctypes
from dataclasses import dataclass
import errno
import mmap
import os
import threading
from typing import List, Optional, Sequence, Tuple

import torch

from lightllm.utils.log_utils import init_logger
from .base import BaseDiskCacheBackend, BaseDiskCacheTask, DiskTaskState

logger = init_logger(__name__)

DIRECT_IO_ALIGN = 4096


def _load_libc_io():
    libc = ctypes.CDLL(None, use_errno=True)
    pread_fn = getattr(libc, "pread64", None) or libc.pread
    pwrite_fn = getattr(libc, "pwrite64", None) or libc.pwrite
    pread_fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    pread_fn.restype = ctypes.c_ssize_t
    pwrite_fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    pwrite_fn.restype = ctypes.c_ssize_t
    return pread_fn, pwrite_fn


_LIBC_PREAD, _LIBC_PWRITE = _load_libc_io()


def _align_up(size: int, alignment: int = DIRECT_IO_ALIGN) -> int:
    return ((size + alignment - 1) // alignment) * alignment


def _pread_all(fd: int, buf_addr: int, nbytes: int, offset: int) -> None:
    done = 0
    while done < nbytes:
        ret = _LIBC_PREAD(fd, buf_addr + done, nbytes - done, offset + done)
        if ret < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if ret == 0:
            raise EOFError(f"Unexpected EOF during pread at offset={offset + done}, remaining={nbytes - done}")
        done += ret


def _pwrite_all(fd: int, buf_addr: int, nbytes: int, offset: int) -> None:
    done = 0
    while done < nbytes:
        ret = _LIBC_PWRITE(fd, buf_addr + done, nbytes - done, offset + done)
        if ret < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if ret == 0:
            raise OSError(errno.EIO, "Short zero-byte pwrite")
        done += ret


def _alloc_aligned_buffer(size: int) -> Tuple[mmap.mmap, int]:
    aligned = max(DIRECT_IO_ALIGN, _align_up(size, DIRECT_IO_ALIGN))
    buf = mmap.mmap(-1, aligned)
    view = ctypes.c_char.from_buffer(buf)
    addr = ctypes.addressof(view)
    del view
    return buf, addr


@dataclass
class _ShardFile:
    shard_id: int
    directory: str
    path: str
    fd: int
    num_slots: int
    direct_io: bool


@dataclass
class _SlotEntry:
    shard_id: int
    slot_idx: int
    pin_count: int = 0


@dataclass
class _WorkItem:
    task: "DirectIoDiskCacheTask"
    block_idx: int
    block_hash: int
    page_indexes: List[int]
    mode: str  # "r" or "w"


class DirectIoDiskCacheTask(BaseDiskCacheTask):
    """Condition-variable / Event-backed asynchronous task for DirectIoDiskCacheBackend."""

    def __init__(
        self,
        mode: str,
        num_blocks: int,
        page_already_list: Optional[List[int]] = None,
    ):
        self.mode = mode
        self._page_already_list: List[int] = list(page_already_list) if page_already_list else []
        self._states: List[DiskTaskState] = [DiskTaskState.INITIAL] * num_blocks
        self._cond = threading.Condition()
        self._ready_event = threading.Event()
        self._data_safe_event = threading.Event()
        self._remaining = num_blocks
        self._in_flight_io = 0
        self._aborted = False
        self._completed_notified = False
        if num_blocks == 0:
            self._completed_notified = True
            self._data_safe_event.set()
            self._ready_event.set()

    def ready(self) -> bool:
        return self._ready_event.is_set()

    def data_safe(self) -> bool:
        return self._data_safe_event.is_set()

    def state(self) -> List[DiskTaskState]:
        with self._cond:
            return list(self._states)

    @property
    def page_already_list(self) -> List[int]:
        return self._page_already_list

    def wait(self, timeout: Optional[float] = None, for_data_safe: bool = False) -> bool:
        event = self._data_safe_event if for_data_safe else self._ready_event
        return event.wait(timeout=timeout)


class DirectIoDiskCacheBackend(BaseDiskCacheBackend):
    """Zero-idle-CPU, multi-SSD striped, O_DIRECT NVMe disk cache backend.

    Features:
      - Zero idle CPU: worker threads sleep on ``threading.Condition`` when idle,
        and callers block on ``threading.Event`` rather than spin-polling.
      - Multi-directory / multi-SSD striping: shards are spread round-robin across
        all configured directories and newly written blocks stripe across shards.
      - O_DIRECT zero-copy ``pread64``/``pwrite64`` via ``libc`` (releases Python
        GIL for true multi-queue NVMe parallelism), with automatic aligned bounce
        buffers when tensor rows or page sizes are not 4 KiB aligned and automatic
        buffered I/O fallback if the underlying filesystem rejects ``O_DIRECT``.
      - 128-bit cumulative hash index with O(1) LRU eviction and pin refcounting
        to prevent concurrent reads from ever being overwritten by eviction.
      - Read-priority scheduling with write concurrency throttling whenever reads
        are active or queued.
    """

    def __init__(
        self,
        kvcache_tensor: torch.Tensor,
        storage_size: int,
        cache_dirs: Sequence[str],
        num_workers: int = 8,
        num_shards: Optional[int] = None,
        pages_per_block: int = 1,
        use_direct_io: bool = True,
        max_concurrent_writes: Optional[int] = None,
        **kwargs,
    ):
        if kvcache_tensor.dim() != 2:
            raise ValueError(
                f"kvcache_tensor must be 2D [num_pages, page_bytes], got shape {tuple(kvcache_tensor.shape)}"
            )
        if kvcache_tensor.is_cuda:
            raise ValueError("kvcache_tensor must be a CPU tensor")
        if kvcache_tensor.dtype != torch.uint8:
            raise ValueError(f"kvcache_tensor must have dtype torch.uint8, got {kvcache_tensor.dtype}")
        if not kvcache_tensor.is_contiguous():
            raise ValueError("kvcache_tensor must be contiguous")
        if storage_size <= 0:
            raise ValueError(f"storage_size must be positive, got {storage_size}")
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        if pages_per_block < 1:
            raise ValueError(f"pages_per_block must be >= 1, got {pages_per_block}")

        normalized_dirs = [d.strip() for d in cache_dirs if d and d.strip()]
        if not normalized_dirs:
            raise ValueError("cache_dirs must contain at least one non-empty directory path")

        self._kvcache_tensor = kvcache_tensor
        self._tensor_base_ptr = int(kvcache_tensor.data_ptr())
        self._num_pages = int(kvcache_tensor.shape[0])
        self._page_bytes = int(kvcache_tensor.shape[1])
        if self._page_bytes <= 0:
            raise ValueError(f"page size in bytes must be positive, got {self._page_bytes}")

        self._pages_per_block = int(pages_per_block)
        self._block_bytes = self._page_bytes * self._pages_per_block
        self._slot_bytes = _align_up(self._block_bytes, DIRECT_IO_ALIGN)
        self._storage_size = int(storage_size)
        self._cache_dirs = normalized_dirs
        self._num_workers = int(num_workers)
        self._max_concurrent_writes = (
            max(1, int(max_concurrent_writes)) if max_concurrent_writes is not None else max(1, self._num_workers // 3)
        )

        total_slots = self._storage_size // self._slot_bytes
        if total_slots < 1:
            raise ValueError(
                f"storage_size ({self._storage_size} bytes) is smaller than one aligned slot ({self._slot_bytes} bytes)"
            )

        num_dirs = len(self._cache_dirs)
        if num_shards is None or num_shards <= 0:
            # At least 8 shards (or 4 per SSD, capped at 64) for parallel XFS/ext4 inode I/O
            default_shards = max(8, num_dirs * 4)
            actual_shards = min(64, default_shards, total_slots)
        else:
            actual_shards = max(1, min(int(num_shards), total_slots))

        # Distribute total_slots across shards as evenly as possible
        base_slots, extra_slots = divmod(total_slots, actual_shards)
        self._shards: List[_ShardFile] = []
        self._free_slots: List[deque] = []
        self._use_direct_io_requested = bool(use_direct_io)
        self._direct_io_active = False

        try:
            self._init_shards(actual_shards, base_slots, extra_slots)
        except Exception:
            for shard in self._shards:
                try:
                    os.close(shard.fd)
                except OSError:
                    pass
            self._shards.clear()
            raise

        self._num_shards = len(self._shards)
        self._total_slots = total_slots
        self._direct_io_active = all(s.direct_io for s in self._shards)

        # Metadata lock: protects _index, _free_slots, _next_shard (never held during disk I/O)
        self._meta_lock = threading.Lock()
        self._index: OrderedDict[int, _SlotEntry] = OrderedDict()
        self._next_shard = 0

        # Queue condition: protects _read_queue, _write_queue, active counters, _closed
        self._queue_cond = threading.Condition()
        self._read_queue: deque[_WorkItem] = deque()
        self._write_queue: deque[_WorkItem] = deque()
        self._active_read_workers = 0
        self._active_write_workers = 0
        self._active_read_tasks = 0
        self._active_write_tasks = 0
        self._closed = False

        # Start sleeping worker threads
        self._workers: List[threading.Thread] = []
        for idx in range(self._num_workers):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"direct-io-kv-worker-{idx}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

        logger.info(
            "DirectIoDiskCacheBackend initialized: dirs=%s shards=%d slots=%d slot_bytes=%d "
            "workers=%d max_concurrent_writes=%d direct_io=%s pages_per_block=%d",
            self._cache_dirs,
            self._num_shards,
            self._total_slots,
            self._slot_bytes,
            self._num_workers,
            self._max_concurrent_writes,
            self._direct_io_active,
            self._pages_per_block,
        )

    def _open_shard_fd(self, path: str, want_direct: bool) -> Tuple[int, bool]:
        flags = os.O_RDWR | os.O_CREAT
        o_direct_flag = getattr(os, "O_DIRECT", 0)
        if want_direct and o_direct_flag:
            try:
                fd = os.open(path, flags | o_direct_flag, 0o644)
                # Probe a 4 KiB aligned write at offset 0 to catch filesystems (e.g. tmpfs/overlayfs)
                # that accept O_DIRECT on open() but reject it with EINVAL on actual I/O.
                probe_buf, probe_addr = _alloc_aligned_buffer(DIRECT_IO_ALIGN)
                try:
                    _pwrite_all(fd, probe_addr, DIRECT_IO_ALIGN, 0)
                    return fd, True
                except OSError as e:
                    os.close(fd)
                    if e.errno in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP):
                        logger.warning(
                            "O_DIRECT probe failed on %s (%s); falling back to buffered I/O",
                            path,
                            e,
                        )
                    else:
                        raise
                finally:
                    probe_buf.close()
            except OSError as e:
                if e.errno in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP):
                    logger.warning(
                        "O_DIRECT open failed on %s (%s); falling back to buffered I/O",
                        path,
                        e,
                    )
                else:
                    raise
        fd = os.open(path, flags, 0o644)
        return fd, False

    def _init_shards(self, actual_shards: int, base_slots: int, extra_slots: int) -> None:
        num_dirs = len(self._cache_dirs)
        for d in self._cache_dirs:
            os.makedirs(d, exist_ok=True)

        want_direct = self._use_direct_io_requested
        for shard_id in range(actual_shards):
            directory = self._cache_dirs[shard_id % num_dirs]
            path = os.path.join(directory, f"cache_file_{shard_id}")
            slots = base_slots + (1 if shard_id < extra_slots else 0)
            fd, direct_ok = self._open_shard_fd(path, want_direct)
            try:
                os.ftruncate(fd, slots * self._slot_bytes)
            except Exception:
                os.close(fd)
                raise
            self._shards.append(
                _ShardFile(
                    shard_id=shard_id,
                    directory=directory,
                    path=path,
                    fd=fd,
                    num_slots=slots,
                    direct_io=direct_ok,
                )
            )
            self._free_slots.append(deque(range(slots)))

    @property
    def pages_per_block(self) -> int:
        return self._pages_per_block

    @property
    def direct_io_enabled(self) -> bool:
        return self._direct_io_active

    @property
    def num_shards(self) -> int:
        return self._num_shards

    @property
    def cache_dirs(self) -> List[str]:
        return list(self._cache_dirs)

    @property
    def total_slots(self) -> int:
        return self._total_slots

    def _compute_block_hashes(self, hash_128s: Sequence[int]) -> List[int]:
        if not hash_128s:
            return []
        n = self._pages_per_block
        if n == 1:
            return [int(h) for h in hash_128s]
        total = len(hash_128s)
        num_full = total // n
        result = [int(hash_128s[(i + 1) * n - 1]) for i in range(num_full)]
        if total % n:
            result.append(int(hash_128s[-1]))
        return result

    def query(self, hash_128s: Sequence[int]) -> List[bool]:
        block_hashes = self._compute_block_hashes(hash_128s)
        if not block_hashes:
            return []
        with self._meta_lock:
            return [h in self._index for h in block_hashes]

    def create(
        self,
        hash_128s: Sequence[int],
        kv_page_indexer: torch.Tensor,
        mode: str,
        start_pos: int = 0,
    ) -> DirectIoDiskCacheTask:
        if mode not in ("r", "w"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'r' or 'w'")
        if self._closed:
            raise RuntimeError("DirectIoDiskCacheBackend is closed")

        total_pages = len(hash_128s)
        if kv_page_indexer.dim() != 1 or len(kv_page_indexer) != total_pages:
            raise ValueError(
                f"kv_page_indexer must be 1D with length {total_pages}, got shape {tuple(kv_page_indexer.shape)}"
            )
        if total_pages == 0 or start_pos < 0 or start_pos >= total_pages:
            return DirectIoDiskCacheTask(mode=mode, num_blocks=0)

        n = self._pages_per_block
        start_block_idx = start_pos // n
        all_block_hashes = self._compute_block_hashes(hash_128s)
        sub_hashes = all_block_hashes[start_block_idx:]
        page_indexes_all = kv_page_indexer.detach().cpu().tolist()
        sub_pages = page_indexes_all[start_block_idx * n :]

        for p in sub_pages:
            if p < 0 or p >= self._num_pages:
                raise IndexError(f"Page index {p} out of bounds for kvcache_tensor with {self._num_pages} pages")

        num_blocks = len(sub_hashes)
        page_already_list: List[int] = []
        work_items: List[_WorkItem] = []

        if mode == "w":
            # Check which blocks are already persisted so caller can deref them immediately
            already_present: List[bool]
            with self._meta_lock:
                already_present = []
                for h in sub_hashes:
                    if h in self._index:
                        self._index.move_to_end(h)
                        already_present.append(True)
                    else:
                        already_present.append(False)

            task = DirectIoDiskCacheTask(mode="w", num_blocks=num_blocks)
            completed_immediately = 0
            for block_idx, (h, present) in enumerate(zip(sub_hashes, already_present)):
                blk_pages = sub_pages[block_idx * n : (block_idx + 1) * n]
                if present:
                    task._states[block_idx] = DiskTaskState.FINISHED
                    page_already_list.extend(blk_pages)
                    completed_immediately += 1
                else:
                    work_items.append(
                        _WorkItem(
                            task=task,
                            block_idx=block_idx,
                            block_hash=h,
                            page_indexes=blk_pages,
                            mode="w",
                        )
                    )
            task._page_already_list = page_already_list
            task._remaining = num_blocks - completed_immediately
            if task._remaining == 0:
                task._completed_notified = True
                task._data_safe_event.set()
                task._ready_event.set()
                return task
        else:
            task = DirectIoDiskCacheTask(mode="r", num_blocks=num_blocks)
            for block_idx, h in enumerate(sub_hashes):
                blk_pages = sub_pages[block_idx * n : (block_idx + 1) * n]
                work_items.append(
                    _WorkItem(
                        task=task,
                        block_idx=block_idx,
                        block_hash=h,
                        page_indexes=blk_pages,
                        mode="r",
                    )
                )

        with self._queue_cond:
            if self._closed:
                # Backend closed concurrently; abort cleanly
                with task._cond:
                    for item in work_items:
                        task._states[item.block_idx] = DiskTaskState.ABORTED
                    task._remaining = 0
                    task._completed_notified = True
                    task._data_safe_event.set()
                    task._ready_event.set()
                raise RuntimeError("DirectIoDiskCacheBackend is closed")

            if mode == "r":
                self._active_read_tasks += 1
                self._read_queue.extend(work_items)
            else:
                self._active_write_tasks += 1
                self._write_queue.extend(work_items)
            self._queue_cond.notify_all()

        return task

    def _finish_task_if_done(self, task: DirectIoDiskCacheTask) -> bool:
        """Called with task._cond held. Returns True if caller must decrement active task counter."""
        if task._remaining == 0 and not task._completed_notified:
            task._completed_notified = True
            task._data_safe_event.set()
            task._ready_event.set()
            return True
        return False

    def _decrement_active_task(self, mode: str) -> None:
        with self._queue_cond:
            if mode == "r":
                self._active_read_tasks = max(0, self._active_read_tasks - 1)
            else:
                self._active_write_tasks = max(0, self._active_write_tasks - 1)
            self._queue_cond.notify_all()

    def abort(self, task: BaseDiskCacheTask) -> None:
        if not isinstance(task, DirectIoDiskCacheTask):
            return

        with task._cond:
            task._aborted = True

        # Remove any queued-but-not-yet-started items for this task
        removed_items: List[_WorkItem] = []
        with self._queue_cond:
            q = self._read_queue if task.mode == "r" else self._write_queue
            if q:
                kept: deque[_WorkItem] = deque()
                while q:
                    item = q.popleft()
                    if item.task is task:
                        removed_items.append(item)
                    else:
                        kept.append(item)
                if task.mode == "r":
                    self._read_queue = kept
                else:
                    self._write_queue = kept

        need_dec = False
        with task._cond:
            for item in removed_items:
                if task._states[item.block_idx] == DiskTaskState.INITIAL:
                    task._states[item.block_idx] = DiskTaskState.ABORTED
                    task._remaining -= 1
            # Wait for any in-flight syscalls on this task to finish so workers
            # never touch kvcache_tensor after abort() returns.
            while task._in_flight_io > 0:
                task._cond.wait()
            need_dec = self._finish_task_if_done(task)

        if need_dec:
            self._decrement_active_task(task.mode)

    def active_threads(self, mode: str) -> int:
        if mode not in ("r", "w"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'r' or 'w'")
        with self._queue_cond:
            return self._active_read_tasks if mode == "r" else self._active_write_tasks

    def _allocate_write_slot_locked(self) -> Optional[Tuple[int, int]]:
        """Allocate a free slot using round-robin striping across shards, or evict LRU unpinned slot.
        Must be called with self._meta_lock held.
        """
        start = self._next_shard
        for offset in range(self._num_shards):
            shard_id = (start + offset) % self._num_shards
            free_q = self._free_slots[shard_id]
            if free_q:
                self._next_shard = (shard_id + 1) % self._num_shards
                return shard_id, free_q.popleft()

        # No free slots: evict oldest unpinned entry from LRU head
        victim_key = None
        for key, entry in self._index.items():
            if entry.pin_count == 0:
                victim_key = key
                break
        if victim_key is None:
            return None
        victim = self._index.pop(victim_key)
        return victim.shard_id, victim.slot_idx

    def _can_zero_copy(self, page_indexes: List[int], shard: _ShardFile) -> Optional[int]:
        """Return base memory pointer if the block's pages can be transferred directly without a bounce buffer."""
        if len(page_indexes) != self._pages_per_block:
            return None
        first_page = page_indexes[0]
        for i, p in enumerate(page_indexes):
            if p != first_page + i:
                return None
        ptr = self._tensor_base_ptr + first_page * self._page_bytes
        if shard.direct_io:
            if (ptr % DIRECT_IO_ALIGN) != 0 or (self._block_bytes % DIRECT_IO_ALIGN) != 0:
                return None
        return ptr

    def _do_read_block(
        self,
        shard: _ShardFile,
        slot_idx: int,
        page_indexes: List[int],
        get_bounce,
    ) -> None:
        offset = slot_idx * self._slot_bytes
        direct_ptr = self._can_zero_copy(page_indexes, shard)
        if direct_ptr is not None:
            _pread_all(shard.fd, direct_ptr, self._block_bytes, offset)
            return

        _, bounce_addr = get_bounce()
        read_len = self._slot_bytes if shard.direct_io else len(page_indexes) * self._page_bytes
        _pread_all(shard.fd, bounce_addr, read_len, offset)
        for i, page_idx in enumerate(page_indexes):
            dst_ptr = self._tensor_base_ptr + page_idx * self._page_bytes
            src_ptr = bounce_addr + i * self._page_bytes
            ctypes.memmove(dst_ptr, src_ptr, self._page_bytes)

    def _do_write_block(
        self,
        shard: _ShardFile,
        slot_idx: int,
        page_indexes: List[int],
        get_bounce,
    ) -> None:
        offset = slot_idx * self._slot_bytes
        direct_ptr = self._can_zero_copy(page_indexes, shard)
        if direct_ptr is not None:
            _pwrite_all(shard.fd, direct_ptr, self._block_bytes, offset)
            return

        _, bounce_addr = get_bounce()
        total_copy = len(page_indexes) * self._page_bytes
        for i, page_idx in enumerate(page_indexes):
            src_ptr = self._tensor_base_ptr + page_idx * self._page_bytes
            dst_ptr = bounce_addr + i * self._page_bytes
            ctypes.memmove(dst_ptr, src_ptr, self._page_bytes)
        if shard.direct_io:
            if total_copy < self._slot_bytes:
                ctypes.memset(bounce_addr + total_copy, 0, self._slot_bytes - total_copy)
            write_len = self._slot_bytes
        else:
            write_len = total_copy
        _pwrite_all(shard.fd, bounce_addr, write_len, offset)

    def _execute_item(self, item: _WorkItem, get_bounce) -> None:
        task = item.task
        aborted_early = False
        need_dec = False
        with task._cond:
            if task._aborted:
                task._states[item.block_idx] = DiskTaskState.ABORTED
                task._remaining -= 1
                need_dec = self._finish_task_if_done(task)
                aborted_early = True
            else:
                task._states[item.block_idx] = DiskTaskState.WORKING
                task._in_flight_io += 1
        if aborted_early:
            if need_dec:
                self._decrement_active_task(task.mode)
            return

        final_state = DiskTaskState.ABORTED
        if item.mode == "r":
            entry: Optional[_SlotEntry] = None
            with self._meta_lock:
                entry = self._index.get(item.block_hash)
                if entry is not None:
                    entry.pin_count += 1
                    self._index.move_to_end(item.block_hash)
                    shard = self._shards[entry.shard_id]
                    slot_idx = entry.slot_idx
            if entry is not None:
                try:
                    self._do_read_block(shard, slot_idx, item.page_indexes, get_bounce)
                    final_state = DiskTaskState.FINISHED
                except Exception as e:
                    logger.error(f"DirectIoDiskCacheBackend read error on shard {shard.shard_id}: {e}")
                    final_state = DiskTaskState.ABORTED
                finally:
                    with self._meta_lock:
                        entry.pin_count -= 1
        else:
            # Write mode: write-to-unindexed-slot, atomic commit on completion
            alloc: Optional[Tuple[int, int]] = None
            already_ready = False
            with self._meta_lock:
                if item.block_hash in self._index:
                    self._index.move_to_end(item.block_hash)
                    already_ready = True
                else:
                    alloc = self._allocate_write_slot_locked()

            if already_ready:
                final_state = DiskTaskState.FINISHED
            elif alloc is not None:
                shard_id, slot_idx = alloc
                shard = self._shards[shard_id]
                write_ok = False
                try:
                    self._do_write_block(shard, slot_idx, item.page_indexes, get_bounce)
                    write_ok = True
                except Exception as e:
                    logger.error(f"DirectIoDiskCacheBackend write error on shard {shard.shard_id}: {e}")
                    write_ok = False

                with self._meta_lock:
                    if write_ok and not task._aborted and not self._closed:
                        if item.block_hash in self._index:
                            self._index.move_to_end(item.block_hash)
                            self._free_slots[shard_id].append(slot_idx)
                        else:
                            self._index[item.block_hash] = _SlotEntry(
                                shard_id=shard_id,
                                slot_idx=slot_idx,
                                pin_count=0,
                            )
                        final_state = DiskTaskState.FINISHED
                    else:
                        self._free_slots[shard_id].append(slot_idx)
                        final_state = DiskTaskState.ABORTED

        need_dec = False
        with task._cond:
            if task._aborted:
                task._states[item.block_idx] = DiskTaskState.ABORTED
            else:
                task._states[item.block_idx] = final_state
            task._in_flight_io -= 1
            if task._in_flight_io == 0:
                task._cond.notify_all()
            task._remaining -= 1
            need_dec = self._finish_task_if_done(task)

        if need_dec:
            self._decrement_active_task(task.mode)

    def _worker_loop(self) -> None:
        bounce_pair: Optional[Tuple[mmap.mmap, int]] = None

        def get_bounce() -> Tuple[mmap.mmap, int]:
            nonlocal bounce_pair
            if bounce_pair is None:
                bounce_pair = _alloc_aligned_buffer(self._slot_bytes)
            return bounce_pair

        try:
            while True:
                item: Optional[_WorkItem] = None
                with self._queue_cond:
                    while True:
                        if self._closed:
                            return
                        # Read priority: always serve queued reads first
                        if self._read_queue:
                            item = self._read_queue.popleft()
                            self._active_read_workers += 1
                            break
                        # Serve writes if available, throttling when reads are active
                        if self._write_queue:
                            reads_busy = self._active_read_workers > 0 or self._active_read_tasks > 0
                            if not reads_busy or self._active_write_workers < self._max_concurrent_writes:
                                item = self._write_queue.popleft()
                                self._active_write_workers += 1
                                break
                        # Sleep cleanly on condition variable -> 0.00 idle CPU
                        self._queue_cond.wait()

                try:
                    self._execute_item(item, get_bounce)
                finally:
                    with self._queue_cond:
                        if item.mode == "r":
                            self._active_read_workers -= 1
                        else:
                            self._active_write_workers -= 1
                        # Wake another worker in case a write was waiting for read/write slot
                        self._queue_cond.notify_all()
        finally:
            if bounce_pair is not None:
                bounce_pair[0].close()

    def close(self) -> None:
        pending_items: List[_WorkItem] = []
        with self._queue_cond:
            if self._closed:
                return
            self._closed = True
            pending_items.extend(self._read_queue)
            pending_items.extend(self._write_queue)
            self._read_queue.clear()
            self._write_queue.clear()
            self._queue_cond.notify_all()

        # Abort any queued items so callers waiting on tasks unblock immediately
        for item in pending_items:
            task = item.task
            with task._cond:
                task._aborted = True
                if task._states[item.block_idx] == DiskTaskState.INITIAL:
                    task._states[item.block_idx] = DiskTaskState.ABORTED
                    task._remaining -= 1
                self._finish_task_if_done(task)

        for t in self._workers:
            t.join(timeout=30.0)
        self._workers.clear()

        for shard in self._shards:
            try:
                os.close(shard.fd)
            except OSError:
                pass
        self._shards.clear()

        with self._meta_lock:
            self._index.clear()
            self._free_slots.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
