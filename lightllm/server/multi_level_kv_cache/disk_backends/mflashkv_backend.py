"""MFlashKV IoLink GPU-Direct RDMA-NVMe disk cache backend for LightLLM.

Implements ``BaseDiskCacheBackend`` for LightLLM's multi-level KV cache with:
- Standard CPU-tensor ``DiskCacheWorker`` compatibility (``query``, ``create``,
  ``read_pages``, ``write_pages``, ``abort``, ``active_threads``, ``close``)
  using zero-polling ``threading.Event`` task completion and sleeping workers.
- Zero-copy GPU-Direct RDMA-NVMe fast path (``load_pages_to_gpu`` and
  ``persist_pages_from_gpu``) bypassing CPU bounce buffers and Host DRAM
  double-copies for 3P1D / Prefill bulk prefix cache reload and offload.
- Exact 4 KiB NVMe block alignment & round-robin multi-SSD striping across N
  MFlashKV IoLinks (e.g. DeepSeek-V4.1-Flash 14,745,600 B = 3,600 x 4 KiB blocks
  fanned out evenly across 8-32 remote SSDs).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from typing import List, Optional, Sequence, Tuple, Union

import torch

from lightllm.utils.log_utils import init_logger
from lightllm.server.multi_level_kv_cache.mflashkv_iolink import (
    BLOCK_BYTES,
    AllocatorStats,
    BaseIoLinkTransport,
    ContextConfig,
    ExtentTransfer,
    FileLoopbackIoLinkTransport,
    LinkConfig,
    LinkStats,
    Operation,
    PageExtent,
    ReadPolicy,
    StripedLBAAllocator,
    TransportMode,
    align_up_4k,
    blocks_for_bytes,
    create_transport,
)

logger = init_logger(__name__)

try:
    from lightllm.server.multi_level_kv_cache.disk_backends.base import (
        BaseDiskCacheBackend,
        BaseDiskCacheTask,
        DiskTaskState,
    )
except ImportError:
    # Standalone fallback matching disk_backends/base.py contract when imported
    # before branch integration.
    class DiskTaskState(IntEnum):  # type: ignore[no-redef]
        INITIAL = 0
        WORKING = 1
        FINISHED = 2
        ABORTED = 3

    class BaseDiskCacheTask(ABC):  # type: ignore[no-redef]
        @abstractmethod
        def ready(self) -> bool:
            ...

        @abstractmethod
        def data_safe(self) -> bool:
            ...

        @abstractmethod
        def state(self) -> List[DiskTaskState]:
            ...

        @property
        @abstractmethod
        def page_already_list(self) -> List[int]:
            ...

        def wait(self, timeout: Optional[float] = None, for_data_safe: bool = False) -> bool:
            return self.data_safe() if for_data_safe else self.ready()

    class BaseDiskCacheBackend(ABC):  # type: ignore[no-redef]
        @property
        @abstractmethod
        def pages_per_block(self) -> int:
            ...

        @property
        def _n(self) -> int:
            return self.pages_per_block

        @property
        def supports_gpu_direct(self) -> bool:
            return False

        @abstractmethod
        def query(self, hash_128s: Sequence[int]) -> List[bool]:
            ...

        @abstractmethod
        def create(
            self,
            hash_128s: Sequence[int],
            kv_page_indexer: torch.Tensor,
            mode: str,
            start_pos: int = 0,
        ) -> BaseDiskCacheTask:
            ...

        def read_pages(
            self,
            hash_128s: Sequence[int],
            kv_page_indexer: torch.Tensor,
            start_pos: int = 0,
            timeout: Optional[float] = None,
        ) -> bool:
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
            task = self.create(hash_128s=hash_128s, kv_page_indexer=kv_page_indexer, mode="w", start_pos=start_pos)
            if wait_for_data_safe and not task.wait(timeout=timeout, for_data_safe=True):
                self.abort(task)
            return task

        @abstractmethod
        def abort(self, task: BaseDiskCacheTask) -> None:
            ...

        @abstractmethod
        def active_threads(self, mode: str) -> int:
            ...

        @abstractmethod
        def close(self) -> None:
            ...

        def load_pages_to_gpu(
            self,
            hash_128s: Sequence[int],
            gpu_tensor: torch.Tensor,
            page_indexes: Sequence[int],
            stream: Optional[object] = None,
        ) -> bool:
            raise NotImplementedError

        def persist_pages_from_gpu(
            self,
            hash_128s: Sequence[int],
            gpu_tensor: torch.Tensor,
            page_indexes: Sequence[int],
            stream: Optional[object] = None,
        ) -> bool:
            raise NotImplementedError


def _alloc_aligned_gpu_buffer(
    num_pages: int, aligned_page_bytes: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate a 4 KiB-aligned 2D uint8 CUDA tensor [num_pages, aligned_page_bytes]."""
    total_bytes = num_pages * aligned_page_bytes
    raw = torch.empty(total_bytes + BLOCK_BYTES, dtype=torch.uint8, device=device)
    rem = int(raw.data_ptr()) % BLOCK_BYTES
    offset = 0 if rem == 0 else (BLOCK_BYTES - rem)
    view = raw[offset : offset + total_bytes].view(num_pages, aligned_page_bytes)
    assert int(view.data_ptr()) % BLOCK_BYTES == 0
    return raw, view


def _normalize_page_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim < 2:
        raise ValueError(f"Expected >=2D page tensor [num_pages, ...], got shape {tuple(tensor.shape)}")
    return tensor.flatten(1).view(torch.uint8)


class MFlashKVDiskCacheTask(BaseDiskCacheTask):
    """Zero-polling asynchronous task handle backed by ``threading.Event``."""

    def __init__(
        self,
        mode: str,
        num_items: int,
        page_already_list: Optional[List[int]] = None,
        initial_states: Optional[List[DiskTaskState]] = None,
    ) -> None:
        self.mode = mode
        self._lock = threading.Lock()
        self._states: List[DiskTaskState] = (
            list(initial_states) if initial_states is not None else [DiskTaskState.INITIAL] * num_items
        )
        self._page_already_list: List[int] = list(page_already_list or [])
        self._ready_event = threading.Event()
        self._data_safe_event = threading.Event()
        self._abort_event = threading.Event()
        self.error: Optional[Exception] = None

    def ready(self) -> bool:
        return self._ready_event.is_set()

    def data_safe(self) -> bool:
        return self._data_safe_event.is_set()

    def state(self) -> List[DiskTaskState]:
        with self._lock:
            return list(self._states)

    @property
    def page_already_list(self) -> List[int]:
        return self._page_already_list

    def wait(self, timeout: Optional[float] = None, for_data_safe: bool = False) -> bool:
        evt = self._data_safe_event if for_data_safe else self._ready_event
        return evt.wait(timeout=timeout)

    def is_aborted(self) -> bool:
        return self._abort_event.is_set()

    def _request_abort(self) -> None:
        self._abort_event.set()

    def _set_states(self, indices: Sequence[int], state: DiskTaskState) -> None:
        with self._lock:
            for idx in indices:
                self._states[idx] = state

    def _mark_all_aborted(self) -> None:
        with self._lock:
            for i, st in enumerate(self._states):
                if st != DiskTaskState.FINISHED:
                    self._states[i] = DiskTaskState.ABORTED
        self._data_safe_event.set()
        self._ready_event.set()

    def _mark_complete(self) -> None:
        self._data_safe_event.set()
        self._ready_event.set()


class MFlashKVDiskBackend(BaseDiskCacheBackend):
    """MFlashKV IoLink GPU-Direct RDMA-NVMe backend for LightLLM's multi-level KV cache."""

    _META_FILENAME = "mflashkv_allocator_meta.json"

    def __init__(
        self,
        kvcache_tensor: torch.Tensor,
        storage_size: int,
        cache_dirs: Sequence[str],
        num_workers: int = 8,
        *,
        transport_mode: Union[str, TransportMode] = TransportMode.AUTO,
        num_links: Optional[int] = None,
        gpu: int = 0,
        hca: Optional[str] = None,
        gid_index: int = -1,
        queue_depth: int = 256,
        stripe_blocks: Optional[int] = None,
        read_policy: ReadPolicy = ReadPolicy.FUSED,
        use_cuda_graph: bool = True,
        endpoint_paths: Optional[Sequence[str]] = None,
        peer_out_dir: Optional[str] = None,
        persist_metadata: bool = True,
        max_requests_per_link: int = 16384,
        max_extents: int = 4096,
        **kwargs,
    ) -> None:
        if storage_size <= 0:
            raise ValueError(f"storage_size must be positive, got {storage_size}")
        if num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {num_workers}")

        self._kvcache_tensor = _normalize_page_tensor(kvcache_tensor)
        self.page_bytes: int = int(self._kvcache_tensor.shape[1])
        self.aligned_page_bytes: int = align_up_4k(self.page_bytes)
        self.blocks_per_page: int = blocks_for_bytes(self.page_bytes)
        self.storage_size: int = int(storage_size)
        self.gpu: int = int(gpu)
        self.read_policy: ReadPolicy = read_policy
        self.use_cuda_graph: bool = bool(use_cuda_graph)
        self.persist_metadata: bool = bool(persist_metadata)
        self._cache_dirs: List[str] = [str(d) for d in (cache_dirs or []) if str(d)]
        self._closed = False
        self._close_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._active_readers = 0
        self._active_writers = 0
        self._gpu_staging_lock = threading.Lock()
        self._gpu_staging_raw: Optional[torch.Tensor] = None
        self._gpu_staging_view: Optional[torch.Tensor] = None
        self._gpu_staging_reg: Optional[object] = None
        self._gpu_staging_pages: int = 0
        self._pending_split_extents: Optional[List[Optional[PageExtent]]] = None
        self._pending_split_staging: Optional[Tuple[torch.Tensor, torch.Tensor, List[int]]] = None

        resolved_mode = self._resolve_transport_mode(
            transport_mode=transport_mode,
            endpoint_paths=endpoint_paths,
            cache_dirs=self._cache_dirs,
        )

        # Determine number of striped IoLinks.
        if endpoint_paths:
            resolved_links = len(endpoint_paths)
        elif num_links is not None:
            resolved_links = int(num_links)
        elif self._cache_dirs:
            resolved_links = len(self._cache_dirs)
        else:
            resolved_links = 8
        if resolved_links <= 0:
            raise ValueError(f"num_links must be positive, got {resolved_links}")
        self.num_links: int = resolved_links

        # Compute per-link block capacity so storage_size accommodates the expected pages.
        if stripe_blocks is None:
            slot_stride = math.ceil(self.blocks_per_page / self.num_links)
        else:
            num_chunks = math.ceil(self.blocks_per_page / stripe_blocks)
            slot_stride = math.ceil(num_chunks / self.num_links) * stripe_blocks

        total_pages_requested = max(1, self.storage_size // self.aligned_page_bytes)
        blocks_per_link = max(slot_stride, total_pages_requested * slot_stride)

        self.allocator = StripedLBAAllocator(
            page_bytes=self.page_bytes,
            num_links=self.num_links,
            link_block_counts=[blocks_per_link] * self.num_links,
            stripe_blocks=stripe_blocks,
            max_pages=total_pages_requested,
        )

        # Build per-link configs.
        link_configs: List[LinkConfig] = []
        backing_dirs = self._cache_dirs
        if resolved_mode == TransportMode.FILE_LOOPBACK and not backing_dirs:
            tmp_dir = os.path.join(tempfile.gettempdir(), f"lightllm_mflashkv_loopback_{os.getpid()}")
            os.makedirs(tmp_dir, exist_ok=True)
            backing_dirs = [tmp_dir]
            self._cache_dirs = backing_dirs

        for idx in range(self.num_links):
            ep_path = endpoint_paths[idx] if endpoint_paths else None
            peer_path = os.path.join(peer_out_dir, f"peer_link_{idx}.bin") if peer_out_dir else None
            backing_file = None
            if resolved_mode == TransportMode.FILE_LOOPBACK:
                link_dir = backing_dirs[idx % len(backing_dirs)]
                os.makedirs(link_dir, exist_ok=True)
                backing_file = os.path.join(link_dir, f"mflashkv_ssd_link_{idx}.blk")
            link_configs.append(
                LinkConfig(
                    ssd_id=idx,
                    block_count=blocks_per_link,
                    first_block=0,
                    queue_depth=queue_depth,
                    endpoint_path=ep_path,
                    peer_out_path=peer_path,
                    backing_file=backing_file,
                )
            )

        ctx_cfg = ContextConfig(gpu=self.gpu, hca=hca, gid_index=gid_index)
        self.transport: BaseIoLinkTransport = create_transport(
            mode=resolved_mode,
            context_cfg=ctx_cfg,
            link_configs=link_configs,
            num_workers=num_workers,
            max_requests_per_link=max(max_requests_per_link, slot_stride * 4),
            max_extents=max(max_extents, self.num_links * 32),
        )

        # Restore persisted allocator metadata if file_loopback backing files already exist.
        self._meta_path: Optional[str] = None
        if resolved_mode == TransportMode.FILE_LOOPBACK and self._cache_dirs and self.persist_metadata:
            self._meta_path = os.path.join(self._cache_dirs[0], self._META_FILENAME)
            self._try_load_metadata()

        # Sleeping thread pool for async BaseDiskCacheBackend.create() operations (0 idle CPU).
        self._executor = ThreadPoolExecutor(
            max_workers=num_workers,
            thread_name_prefix="mflashkv-worker",
        )

        logger.info(
            "MFlashKVDiskBackend initialized: mode=%s links=%d page_bytes=%d aligned_bytes=%d "
            "blocks_per_page=%d capacity_pages=%d",
            self.transport.mode.value,
            self.num_links,
            self.page_bytes,
            self.aligned_page_bytes,
            self.blocks_per_page,
            self.allocator.capacity_pages,
        )

    @staticmethod
    def _resolve_transport_mode(
        transport_mode: Union[str, TransportMode],
        endpoint_paths: Optional[Sequence[str]],
        cache_dirs: Sequence[str],
    ) -> TransportMode:
        mode = TransportMode(transport_mode) if isinstance(transport_mode, str) else transport_mode
        if mode != TransportMode.AUTO:
            return mode
        if endpoint_paths:
            return TransportMode.DOCA_RDMA
        if cache_dirs:
            return TransportMode.FILE_LOOPBACK
        if torch.cuda.is_available():
            return TransportMode.CUDA_LOOPBACK
        return TransportMode.FILE_LOOPBACK

    def _try_load_metadata(self) -> None:
        if not self._meta_path or not os.path.exists(self._meta_path):
            return
        try:
            with open(self._meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            restored = self.allocator.restore_metadata(meta)
            if restored > 0:
                logger.info("MFlashKVDiskBackend restored %d cached pages from %s", restored, self._meta_path)
        except Exception as exc:
            logger.warning("Failed to restore MFlashKV allocator metadata from %s: %s", self._meta_path, exc)

    def _save_metadata(self) -> None:
        if not self._meta_path or not self.persist_metadata:
            return
        try:
            meta = self.allocator.snapshot_metadata()
            tmp_path = f"{self._meta_path}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(meta, f)
            os.replace(tmp_path, self._meta_path)
        except Exception as exc:
            logger.warning("Failed to persist MFlashKV allocator metadata to %s: %s", self._meta_path, exc)

    # ---- BaseDiskCacheBackend properties & metadata ----

    @property
    def pages_per_block(self) -> int:
        return 1

    @property
    def supports_gpu_direct(self) -> bool:
        return True

    def query(self, hash_128s: Sequence[int]) -> List[bool]:
        if not hash_128s:
            return []
        return self.allocator.query(hash_128s)

    def active_threads(self, mode: str) -> int:
        with self._active_lock:
            if mode == "r":
                return self._active_readers
            if mode == "w":
                return self._active_writers
            raise ValueError(f"Unsupported mode={mode!r}, expected 'r' or 'w'")

    def abort(self, task: BaseDiskCacheTask) -> None:
        if isinstance(task, MFlashKVDiskCacheTask):
            task._request_abort()

    # ---- Internal extent-building helpers ----

    def _get_aligned_gpu_staging_locked(self, num_pages: int, device: torch.device) -> Tuple[torch.Tensor, object]:
        """Must be called while holding ``self._gpu_staging_lock``."""
        if (
            self._gpu_staging_view is None
            or self._gpu_staging_pages < num_pages
            or self._gpu_staging_view.device != device
        ):
            if self._gpu_staging_reg is not None:
                self.transport.unregister_buffer(self._gpu_staging_reg)
                self._gpu_staging_reg = None
            raw, view = _alloc_aligned_gpu_buffer(num_pages, self.aligned_page_bytes, device)
            self._gpu_staging_raw = raw
            self._gpu_staging_view = view
            self._gpu_staging_pages = num_pages
            self._gpu_staging_reg = self.transport.register_gpu_tensor(view)
        return self._gpu_staging_view[:num_pages], self._gpu_staging_reg

    @staticmethod
    def _build_extent_transfers(
        extents: Sequence[PageExtent],
        base_ptr: int,
        page_stride_bytes: int,
        page_indexes: Sequence[int],
        lkey: int,
    ) -> List[ExtentTransfer]:
        transfers: List[ExtentTransfer] = []
        for ext, page_idx in zip(extents, page_indexes):
            page_base = base_ptr + int(page_idx) * page_stride_bytes
            for sl in ext.slices:
                cur_lba = sl.start_lba
                for page_blk_off, run_blks in sl.page_runs:
                    transfers.append(
                        ExtentTransfer(
                            link_idx=sl.link_id,
                            start_lba=cur_lba,
                            block_count=run_blks,
                            gpu_addr=page_base + page_blk_off * BLOCK_BYTES,
                            lkey=lkey,
                        )
                    )
                    cur_lba += run_blks
        return transfers

    def _build_host_extents_for_file_loopback(
        self,
        extents: Sequence[PageExtent],
        page_buffers: Sequence[torch.Tensor],
    ) -> List[Tuple[int, int, int, torch.Tensor]]:
        host_extents: List[Tuple[int, int, int, torch.Tensor]] = []
        for ext, page_buf in zip(extents, page_buffers):
            for sl in ext.slices:
                cur_lba = sl.start_lba
                for page_blk_off, run_blks in sl.page_runs:
                    byte_start = page_blk_off * BLOCK_BYTES
                    byte_end = byte_start + run_blks * BLOCK_BYTES
                    host_extents.append((sl.link_id, cur_lba, run_blks, page_buf[byte_start:byte_end]))
                    cur_lba += run_blks
        return host_extents

    # ---- Standard CPU-tensor BaseDiskCacheBackend create/read/write ----

    def create(
        self,
        hash_128s: Sequence[int],
        kv_page_indexer: torch.Tensor,
        mode: str,
        start_pos: int = 0,
    ) -> BaseDiskCacheTask:
        if mode not in ("r", "w"):
            raise ValueError(f"Unsupported mode={mode!r}, expected 'r' or 'w'")
        if self._closed:
            raise RuntimeError("MFlashKVDiskBackend is closed")

        indexes_list = [int(x) for x in kv_page_indexer.detach().cpu().tolist()]
        if start_pos < 0 or start_pos > len(hash_128s):
            raise ValueError(f"Invalid start_pos={start_pos} for len(hash_128s)={len(hash_128s)}")

        sub_hashes = [int(h) for h in hash_128s[start_pos:]]
        if len(indexes_list) == len(hash_128s):
            sub_indexes = indexes_list[start_pos:]
        elif len(indexes_list) == len(sub_hashes):
            sub_indexes = indexes_list
        else:
            raise ValueError(
                f"Invalid slice/lengths: len(hash_128s)={len(hash_128s)}, "
                f"len(kv_page_indexer)={len(indexes_list)}, start_pos={start_pos}"
            )
        n = len(sub_hashes)

        if n == 0:
            task = MFlashKVDiskCacheTask(mode=mode, num_items=0)
            task._mark_complete()
            return task

        if mode == "w":
            return self._create_write_task(sub_hashes, sub_indexes)
        return self._create_read_task(sub_hashes, sub_indexes)

    def _create_write_task(self, hashes: List[int], page_indexes: List[int]) -> MFlashKVDiskCacheTask:
        already_pages: List[int] = []
        initial_states: List[DiskTaskState] = []
        to_write: List[Tuple[int, int, PageExtent]] = []  # (task_pos, cpu_page_idx, extent)

        for pos, (h, page_idx) in enumerate(zip(hashes, page_indexes)):
            ext, already = self.allocator.allocate_write(h)
            if already:
                already_pages.append(page_idx)
                initial_states.append(DiskTaskState.FINISHED)
            elif ext is None:
                initial_states.append(DiskTaskState.ABORTED)
            else:
                initial_states.append(DiskTaskState.WORKING)
                to_write.append((pos, page_idx, ext))

        task = MFlashKVDiskCacheTask(
            mode="w",
            num_items=len(hashes),
            page_already_list=already_pages,
            initial_states=initial_states,
        )
        if not to_write:
            task._mark_complete()
            return task

        def _worker() -> None:
            with self._active_lock:
                self._active_writers += 1
            try:
                if task.is_aborted():
                    for pos, _, ext in to_write:
                        self.allocator.abort_write(ext.hash_key)
                        task._set_states([pos], DiskTaskState.ABORTED)
                    task._mark_all_aborted()
                    return

                extents = [ext for _, _, ext in to_write]
                cpu_idxs = [pidx for _, pidx, _ in to_write]
                ok = self._execute_cpu_transfer(extents, cpu_idxs, Operation.WRITE)

                if ok and not task.is_aborted():
                    for pos, _, ext in to_write:
                        self.allocator.commit_write(ext.hash_key)
                        task._set_states([pos], DiskTaskState.FINISHED)
                    task._mark_complete()
                else:
                    for pos, _, ext in to_write:
                        self.allocator.abort_write(ext.hash_key)
                        task._set_states([pos], DiskTaskState.ABORTED)
                    task._mark_all_aborted()
            except Exception as exc:
                task.error = exc
                for pos, _, ext in to_write:
                    self.allocator.abort_write(ext.hash_key)
                    task._set_states([pos], DiskTaskState.ABORTED)
                task._mark_all_aborted()
            finally:
                with self._active_lock:
                    self._active_writers -= 1

        self._executor.submit(_worker)
        return task

    def _create_read_task(self, hashes: List[int], page_indexes: List[int]) -> MFlashKVDiskCacheTask:
        extents_opt, _ = self.allocator.acquire_read_batch(hashes)
        initial_states: List[DiskTaskState] = []
        to_read: List[Tuple[int, int, PageExtent]] = []

        for pos, (ext, page_idx) in enumerate(zip(extents_opt, page_indexes)):
            if ext is None:
                initial_states.append(DiskTaskState.ABORTED)
            else:
                initial_states.append(DiskTaskState.WORKING)
                to_read.append((pos, page_idx, ext))

        task = MFlashKVDiskCacheTask(
            mode="r",
            num_items=len(hashes),
            initial_states=initial_states,
        )
        if not to_read:
            task._mark_complete()
            return task

        def _worker() -> None:
            with self._active_lock:
                self._active_readers += 1
            try:
                if task.is_aborted():
                    task._mark_all_aborted()
                    return

                extents = [ext for _, _, ext in to_read]
                cpu_idxs = [pidx for _, pidx, _ in to_read]
                ok = self._execute_cpu_transfer(extents, cpu_idxs, Operation.READ)

                if ok and not task.is_aborted():
                    task._set_states([pos for pos, _, _ in to_read], DiskTaskState.FINISHED)
                    task._mark_complete()
                else:
                    task._mark_all_aborted()
            except Exception as exc:
                task.error = exc
                task._mark_all_aborted()
            finally:
                self.allocator.release_batch(extents_opt)
                with self._active_lock:
                    self._active_readers -= 1

        self._executor.submit(_worker)
        return task

    def _execute_cpu_transfer(
        self,
        extents: Sequence[PageExtent],
        cpu_page_indexes: Sequence[int],
        op: Operation,
    ) -> bool:
        """Transfer pages between CPU ``_kvcache_tensor`` and the MFlashKV IoLink pool."""
        if not extents:
            return True

        # Direct host path when running FileLoopbackIoLinkTransport (avoids unnecessary GPU copy).
        if isinstance(self.transport, FileLoopbackIoLinkTransport):
            needs_pad = self.page_bytes != self.aligned_page_bytes
            page_bufs: List[torch.Tensor] = []
            if not needs_pad:
                for idx in cpu_page_indexes:
                    page_bufs.append(self._kvcache_tensor[idx])
            else:
                for idx in cpu_page_indexes:
                    buf = torch.zeros(self.aligned_page_bytes, dtype=torch.uint8)
                    if op == Operation.WRITE:
                        buf[: self.page_bytes].copy_(self._kvcache_tensor[idx])
                    page_bufs.append(buf)

            host_extents = self._build_host_extents_for_file_loopback(extents, page_bufs)
            ok, _, _ = self.transport.execute_host_extents(host_extents, op)
            if ok and op == Operation.READ and needs_pad:
                for idx, buf in zip(cpu_page_indexes, page_bufs):
                    self._kvcache_tensor[idx].copy_(buf[: self.page_bytes])
            return ok

        # Native CUDA/DOCA transport: stage CPU pages through 4 KiB-aligned GPU staging buffer.
        device = torch.device("cuda", self.gpu)
        with self._gpu_staging_lock:
            staging, reg = self._get_aligned_gpu_staging_locked(len(extents), device)
            staging_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(staging_stream):
                if op == Operation.WRITE:
                    for i, cpu_idx in enumerate(cpu_page_indexes):
                        staging[i, : self.page_bytes].copy_(self._kvcache_tensor[cpu_idx], non_blocking=False)
                    if self.page_bytes < self.aligned_page_bytes:
                        staging[:, self.page_bytes :].zero_()

                transfers = self._build_extent_transfers(
                    extents=extents,
                    base_ptr=int(staging.data_ptr()),
                    page_stride_bytes=self.aligned_page_bytes,
                    page_indexes=list(range(len(extents))),
                    lkey=reg.lkey,
                )
                ok, _, _ = self.transport.execute_extents(
                    transfers,
                    op,
                    stream=staging_stream,
                    read_policy=self.read_policy,
                    use_cuda_graph=self.use_cuda_graph,
                    sync=True,
                )
                if ok and op == Operation.READ:
                    for i, cpu_idx in enumerate(cpu_page_indexes):
                        self._kvcache_tensor[cpu_idx].copy_(staging[i, : self.page_bytes], non_blocking=False)
            return ok

    # ---- Zero-Copy GPU-Direct Fast Path (bypassing CPU bounce buffers!) ----

    def _can_zero_copy_gpu(self, flat_gpu: torch.Tensor) -> bool:
        return (
            flat_gpu.is_cuda
            and flat_gpu.is_contiguous()
            and self.page_bytes == self.aligned_page_bytes
            and (int(flat_gpu.data_ptr()) % BLOCK_BYTES == 0)
        )

    def load_pages_to_gpu(
        self,
        hash_128s: Sequence[int],
        gpu_tensor: torch.Tensor,
        page_indexes: Sequence[int],
        stream: Optional[object] = None,
        *,
        read_policy: Optional[ReadPolicy] = None,
        use_cuda_graph: Optional[bool] = None,
    ) -> bool:
        """GPU-Direct RDMA-NVMe bulk prefix cache reload straight into GPU HBM.

        When ``gpu_tensor`` is contiguous, 4 KiB aligned, and ``page_bytes % 4096 == 0``
        (e.g., DeepSeek-V4.1-Flash 14,745,600 B = 3,600 x 4 KiB blocks), data lands directly
        in ``gpu_tensor[page_indexes]`` with ZERO CPU bounce and ZERO GPU staging copy.
        """
        if self._closed:
            raise RuntimeError("MFlashKVDiskBackend is closed")
        if len(hash_128s) != len(page_indexes):
            raise ValueError(f"len(hash_128s) ({len(hash_128s)}) != len(page_indexes) ({len(page_indexes)})")
        if not hash_128s:
            return True
        if not gpu_tensor.is_cuda:
            raise ValueError("load_pages_to_gpu requires a CUDA gpu_tensor")

        flat_gpu = _normalize_page_tensor(gpu_tensor)
        if int(flat_gpu.shape[1]) != self.page_bytes:
            raise ValueError(
                f"gpu_tensor page_bytes ({int(flat_gpu.shape[1])}) != backend page_bytes ({self.page_bytes})"
            )

        extents_opt, all_hit = self.allocator.acquire_read_batch(hash_128s)
        if not all_hit:
            self.allocator.release_batch(extents_opt)
            return False

        extents: List[PageExtent] = [e for e in extents_opt if e is not None]
        cuda_stream = stream if isinstance(stream, torch.cuda.Stream) else None
        policy = read_policy if read_policy is not None else self.read_policy
        use_graph = self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph

        with self._active_lock:
            self._active_readers += 1
        try:
            if self._can_zero_copy_gpu(flat_gpu):
                reg = self.transport.register_gpu_tensor(flat_gpu)
                transfers = self._build_extent_transfers(
                    extents=extents,
                    base_ptr=int(flat_gpu.data_ptr()),
                    page_stride_bytes=self.page_bytes,
                    page_indexes=page_indexes,
                    lkey=reg.lkey,
                )
                ok, _, _ = self.transport.execute_extents(
                    transfers,
                    Operation.READ,
                    stream=cuda_stream,
                    read_policy=policy,
                    use_cuda_graph=use_graph,
                    sync=True,
                )
                return ok

            # Non-4K-multiple page_bytes or unaligned GPU tensor: pad on GPU (zero CPU bounce).
            with self._gpu_staging_lock:
                staging, reg = self._get_aligned_gpu_staging_locked(len(extents), flat_gpu.device)
                exec_stream = (
                    cuda_stream
                    if (cuda_stream is not None and int(cuda_stream.cuda_stream) != 0)
                    else torch.cuda.Stream(device=flat_gpu.device)
                )
                exec_stream.wait_stream(torch.cuda.current_stream(flat_gpu.device))
                transfers = self._build_extent_transfers(
                    extents=extents,
                    base_ptr=int(staging.data_ptr()),
                    page_stride_bytes=self.aligned_page_bytes,
                    page_indexes=list(range(len(extents))),
                    lkey=reg.lkey,
                )
                ok, _, _ = self.transport.execute_extents(
                    transfers,
                    Operation.READ,
                    stream=exec_stream,
                    read_policy=policy,
                    use_cuda_graph=use_graph,
                    sync=True,
                )
                if ok:
                    with torch.cuda.stream(exec_stream):
                        for i, dst_idx in enumerate(page_indexes):
                            flat_gpu[int(dst_idx)].copy_(staging[i, : self.page_bytes], non_blocking=True)
                    exec_stream.synchronize()
                return ok
        finally:
            self.allocator.release_batch(extents_opt)
            with self._active_lock:
                self._active_readers -= 1

    def persist_pages_from_gpu(
        self,
        hash_128s: Sequence[int],
        gpu_tensor: torch.Tensor,
        page_indexes: Sequence[int],
        stream: Optional[object] = None,
        *,
        use_cuda_graph: Optional[bool] = None,
    ) -> bool:
        """GPU-Direct RDMA-NVMe bulk KV page offload straight from GPU HBM."""
        if self._closed:
            raise RuntimeError("MFlashKVDiskBackend is closed")
        if len(hash_128s) != len(page_indexes):
            raise ValueError(f"len(hash_128s) ({len(hash_128s)}) != len(page_indexes) ({len(page_indexes)})")
        if not hash_128s:
            return True
        if not gpu_tensor.is_cuda:
            raise ValueError("persist_pages_from_gpu requires a CUDA gpu_tensor")

        flat_gpu = _normalize_page_tensor(gpu_tensor)
        if int(flat_gpu.shape[1]) != self.page_bytes:
            raise ValueError(
                f"gpu_tensor page_bytes ({int(flat_gpu.shape[1])}) != backend page_bytes ({self.page_bytes})"
            )

        to_write_extents: List[PageExtent] = []
        to_write_indexes: List[int] = []
        for h, pidx in zip(hash_128s, page_indexes):
            ext, already = self.allocator.allocate_write(int(h))
            if already:
                continue
            if ext is None:
                for prev in to_write_extents:
                    self.allocator.abort_write(prev.hash_key)
                return False
            to_write_extents.append(ext)
            to_write_indexes.append(int(pidx))

        if not to_write_extents:
            return True

        cuda_stream = stream if isinstance(stream, torch.cuda.Stream) else None
        use_graph = self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph

        with self._active_lock:
            self._active_writers += 1
        try:
            if self._can_zero_copy_gpu(flat_gpu):
                reg = self.transport.register_gpu_tensor(flat_gpu)
                transfers = self._build_extent_transfers(
                    extents=to_write_extents,
                    base_ptr=int(flat_gpu.data_ptr()),
                    page_stride_bytes=self.page_bytes,
                    page_indexes=to_write_indexes,
                    lkey=reg.lkey,
                )
                ok, _, _ = self.transport.execute_extents(
                    transfers,
                    Operation.WRITE,
                    stream=cuda_stream,
                    use_cuda_graph=use_graph,
                    sync=True,
                )
            else:
                with self._gpu_staging_lock:
                    staging, reg = self._get_aligned_gpu_staging_locked(len(to_write_extents), flat_gpu.device)
                    exec_stream = (
                        cuda_stream
                        if (cuda_stream is not None and int(cuda_stream.cuda_stream) != 0)
                        else torch.cuda.Stream(device=flat_gpu.device)
                    )
                    exec_stream.wait_stream(torch.cuda.current_stream(flat_gpu.device))
                    with torch.cuda.stream(exec_stream):
                        for i, src_idx in enumerate(to_write_indexes):
                            staging[i, : self.page_bytes].copy_(flat_gpu[src_idx], non_blocking=True)
                        if self.page_bytes < self.aligned_page_bytes:
                            staging[:, self.page_bytes :].zero_()
                    transfers = self._build_extent_transfers(
                        extents=to_write_extents,
                        base_ptr=int(staging.data_ptr()),
                        page_stride_bytes=self.aligned_page_bytes,
                        page_indexes=list(range(len(to_write_extents))),
                        lkey=reg.lkey,
                    )
                    ok, _, _ = self.transport.execute_extents(
                        transfers,
                        Operation.WRITE,
                        stream=exec_stream,
                        use_cuda_graph=use_graph,
                        sync=True,
                    )
            if ok:
                for ext in to_write_extents:
                    self.allocator.commit_write(ext.hash_key)
                return True
            for ext in to_write_extents:
                self.allocator.abort_write(ext.hash_key)
            return False
        except Exception:
            for ext in to_write_extents:
                self.allocator.abort_write(ext.hash_key)
            raise
        finally:
            with self._active_lock:
                self._active_writers -= 1

    # ---- Split submit / finish GPU-Direct API (overlap compute on CUDA stream) ----

    def submit_load_pages_to_gpu(
        self,
        hash_128s: Sequence[int],
        gpu_tensor: torch.Tensor,
        page_indexes: Sequence[int],
        stream: Optional[torch.cuda.Stream] = None,
    ) -> bool:
        """Issue non-blocking MFlashKV submit_batches on ``stream``; pair with ``finish_load_pages_to_gpu``."""
        if self._pending_split_extents is not None:
            raise RuntimeError("A split submit_load_pages_to_gpu operation is already in flight")
        flat_gpu = _normalize_page_tensor(gpu_tensor)
        if not self._can_zero_copy_gpu(flat_gpu):
            raise ValueError(
                "Split submit/finish requires contiguous 4 KiB-aligned GPU tensor with 4 KiB-aligned page_bytes"
            )

        extents_opt, all_hit = self.allocator.acquire_read_batch(hash_128s)
        if not all_hit:
            self.allocator.release_batch(extents_opt)
            return False

        extents = [e for e in extents_opt if e is not None]
        reg = self.transport.register_gpu_tensor(flat_gpu)
        transfers = self._build_extent_transfers(
            extents=extents,
            base_ptr=int(flat_gpu.data_ptr()),
            page_stride_bytes=self.page_bytes,
            page_indexes=page_indexes,
            lkey=reg.lkey,
        )
        try:
            self.transport.submit_extents(transfers, Operation.READ, stream=stream)
        except Exception:
            self.allocator.release_batch(extents_opt)
            raise
        self._pending_split_extents = extents_opt
        return True

    def finish_load_pages_to_gpu(
        self,
        stream: Optional[torch.cuda.Stream] = None,
        read_policy: Optional[ReadPolicy] = None,
    ) -> bool:
        """Complete a prior ``submit_load_pages_to_gpu`` on ``stream`` and release read pins."""
        extents_opt = self._pending_split_extents
        self._pending_split_extents = None
        if extents_opt is None:
            return True
        policy = read_policy if read_policy is not None else self.read_policy
        try:
            ok, _, _ = self.transport.finish_extents(read_policy=policy, stream=stream, sync=True)
            return ok
        finally:
            self.allocator.release_batch(extents_opt)

    # ---- Diagnostics & Lifecycle ----

    def get_allocator_stats(self) -> AllocatorStats:
        return self.allocator.stats()

    def get_link_stats(self) -> List[LinkStats]:
        return [self.transport.get_link_stats(i) for i in range(self.num_links)]

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._executor.shutdown(wait=True)
            self._save_metadata()
            if self._pending_split_extents is not None:
                self.allocator.release_batch(self._pending_split_extents)
                self._pending_split_extents = None
            self.transport.close()
            self._gpu_staging_raw = None
            self._gpu_staging_view = None
            self._gpu_staging_pages = 0
