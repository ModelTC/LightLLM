"""Zero-IPC, length-gated (>=32K) in-process Host-DRAM L2 prefix cache for HybridAtt models.

Design invariants (verified against HybridAttPagedRadixCache + DeepSeek V4.1):
1. Big-pages only (``big_page_tokens = hash_page_size * big_page_num``, e.g. 8192) and
   ``dp_world_size == 1`` (fail-closed / disabled for TP > 1, capture-enabled, or cpu_cache modes).
2. Bulk host slab lives in unpinned anonymous memory (optional ``MADV_HUGEPAGE``) — zero bulk
   ``cudaHostRegister`` — paired with a tiny pre-pinned DMA staging ring (default 2 slots x 1 page).
3. Explicit per-state page layout built directly from active ``FullAttentionState`` and
   ``BoundedAttentionState`` instances for ``big_page_tokens`` (independent of global
   ``cpu_cache_token_page_size``).
4. Zero-UAF proactive async spill: holds ``radix_cache.add_node_ref_counter(node)`` across both
   GPU KV D2H and CPU bounded-state snapshot copy into staging, releasing the HBM ref before the
   background worker thread copies staging -> unpinned slab. Drops spills on ring saturation or low
   evictable HBM headroom so the allocator never stalls.
5. Detached restore -> scheduler-owned radix commit -> existing ``try_rematch_unstarted_req``:
   asynchronous restore never mutates a live ``InferReq``; it allocates detached GPU KV + big-page
   checkpoint slots, pipelines pages through the 2-slot staging ring, commits complete big pages
   atomically into ``HybridAttPagedRadixCache`` (deduplicating any concurrent leader insert and
   bumping ``radix_cache_insert_epoch``), and lets the existing hybrid rematch bind the request.
"""

from __future__ import annotations

import collections
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from dataclasses import dataclass, replace
from math import prod
import os
import threading
import time
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import torch

from lightllm.common.attention_state.types import StateTransferLayout
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_MADV_HUGEPAGE = 14


def _copy_cpu_tensor(dst: torch.Tensor, src: torch.Tensor) -> None:
    if dst.device.type != "cpu" or src.device.type != "cpu" or dst.shape != src.shape or dst.dtype != src.dtype:
        raise ValueError("L2 copy requires matching CPU tensor shapes and dtypes")
    if dst.is_contiguous() and src.is_contiguous():
        ctypes.memmove(dst.data_ptr(), src.data_ptr(), src.nbytes)
    else:
        dst.copy_(src)


def _try_advise_hugepage(tensor: torch.Tensor) -> bool:
    """Best-effort madvise(MADV_HUGEPAGE) on large anonymous CPU slabs."""
    nbytes = tensor.numel() * tensor.element_size()
    if tensor.device.type != "cpu" or nbytes < 2 * 1024 * 1024:
        return False
    try:
        libc = ctypes.CDLL(None)
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        madvise.restype = ctypes.c_int
        addr = tensor.data_ptr()
        page_align = 4096
        aligned_addr = (addr + page_align - 1) & ~(page_align - 1)
        aligned_len = nbytes - (aligned_addr - addr)
        if aligned_len <= 0:
            return False
        return madvise(ctypes.c_void_p(aligned_addr), ctypes.c_size_t(aligned_len), _MADV_HUGEPAGE) == 0
    except Exception:
        return False


@dataclass(frozen=True)
class HostPrefixL2Config:
    enabled: bool = False
    min_tokens: int = 32768
    min_restore_tokens: int = 8192
    budget_bytes: int = 64 * 1024 * 1024 * 1024  # 64 GiB per DP rank (512 GiB on DP8)
    max_pages_override: int = 0  # If > 0, overrides budget_bytes // page_bytes (useful in tests)
    ring_slots: int = 2
    max_pages_per_restore: int = 64
    max_restore_wait_s: float = 2.0
    max_spill_pin_tokens: int = 262_144
    spill_headroom_tokens: int = 65_536
    restore_headroom_tokens: int = 16_384
    advise_hugepage: bool = False
    spill_start_free_frac: float = 0.25
    max_spills_per_step: int = 1
    max_restores_per_step: int = 1
    max_spill_scan_per_step: int = 32

    def __post_init__(self) -> None:
        if not 0.0 <= self.spill_start_free_frac <= 1.0:
            raise ValueError("spill_start_free_frac must be in [0, 1]")
        if min(self.max_spills_per_step, self.max_restores_per_step, self.max_spill_scan_per_step) < 1:
            raise ValueError("L2 per-step limits must be positive")

    @classmethod
    def from_env(cls) -> "HostPrefixL2Config":
        enabled = os.getenv("LIGHTLLM_ENABLE_HOST_PREFIX_L2", "0").strip() == "1"
        if not enabled:
            return cls(enabled=False)
        min_tokens = max(0, int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MIN_TOKENS", "32768") or "32768"))
        min_restore_tokens = max(
            1, int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MIN_RESTORE_TOKENS", "8192") or "8192")
        )
        budget_gb = float(os.getenv("LIGHTLLM_HOST_PREFIX_L2_BUDGET_GB", "64") or "64")
        if budget_gb <= 0.0:
            raise ValueError(f"LIGHTLLM_HOST_PREFIX_L2_BUDGET_GB must be > 0, got {budget_gb}")
        max_pages_override = max(0, int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MAX_PAGES", "0") or "0"))
        ring_slots = max(2, int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_RING_SLOTS", "2") or "2"))
        max_pages_per_restore = max(
            1, int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MAX_RESTORE_PAGES", "64") or "64")
        )
        max_restore_wait_s = max(
            0.05, float(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MAX_WAIT_S", "2.0") or "2.0")
        )
        max_spill_pin_tokens = max(
            8192, int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MAX_SPILL_PIN_TOKENS", "262144") or "262144")
        )
        spill_headroom_tokens = max(
            0, int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_SPILL_HEADROOM_TOKENS", "65536") or "65536")
        )
        restore_headroom_tokens = max(
            0, int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_RESTORE_HEADROOM_TOKENS", "16384") or "16384")
        )
        advise_hugepage = os.getenv("LIGHTLLM_HOST_PREFIX_L2_HUGEPAGE", "0").strip() == "1"
        spill_start_free_frac = float(
            os.getenv("LIGHTLLM_HOST_PREFIX_L2_SPILL_START_FREE_FRAC", "0.25") or "0.25"
        )
        max_spills_per_step = int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MAX_SPILLS_PER_STEP", "1") or "1")
        max_restores_per_step = int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MAX_RESTORES_PER_STEP", "1") or "1")
        max_spill_scan_per_step = int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MAX_SPILL_SCAN_PER_STEP", "32") or "32")
        return cls(
            enabled=enabled,
            min_tokens=min_tokens,
            min_restore_tokens=min_restore_tokens,
            budget_bytes=int(budget_gb * 1024 * 1024 * 1024),
            max_pages_override=max_pages_override,
            ring_slots=ring_slots,
            max_pages_per_restore=max_pages_per_restore,
            max_restore_wait_s=max_restore_wait_s,
            max_spill_pin_tokens=max_spill_pin_tokens,
            spill_headroom_tokens=spill_headroom_tokens,
            restore_headroom_tokens=restore_headroom_tokens,
            advise_hugepage=advise_hugepage,
            spill_start_free_frac=spill_start_free_frac,
            max_spills_per_step=max_spills_per_step,
            max_restores_per_step=max_restores_per_step,
            max_spill_scan_per_step=max_spill_scan_per_step,
        )


@dataclass(frozen=True)
class BoundedRegionSpec:
    state_name: str
    state: object
    byte_start: int
    byte_end: int
    shape: Tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class HostPrefixL2Layout:
    """Explicit byte layout for one big-page L2 slot across all active model states."""

    page_tokens: int
    page_bytes: int
    full_layouts: Tuple[Tuple[object, StateTransferLayout], ...]
    bounded_specs: Tuple[BoundedRegionSpec, ...]

    @classmethod
    def build(cls, att_state_manager, page_tokens: int) -> "HostPrefixL2Layout":
        if page_tokens <= 0:
            raise ValueError(f"page_tokens must be > 0, got {page_tokens}")

        full_layouts: List[Tuple[object, StateTransferLayout]] = []
        bounded_specs: List[BoundedRegionSpec] = []
        offset = 0

        for state in att_state_manager.get_full_attention_states():
            if hasattr(state, "_get_transfer_regions"):
                regions = tuple(state._get_transfer_regions(page_tokens=page_tokens))
            else:
                raise ValueError(
                    f"HostPrefixL2 requires explicit page_tokens region support on full state {type(state).__name__}"
                )
            if not regions:
                continue
            for region in regions:
                if not region.write_enabled:
                    raise ValueError(
                        f"HostPrefixL2 requires write_enabled=True on state {getattr(state, 'state_name', type(state).__name__)} (TP>1 unsupported)"
                    )
            shifted = tuple(
                replace(region, byte_start=offset + region.byte_start, byte_end=offset + region.byte_end)
                for region in regions
            )
            state_end = (max(r.byte_end for r in shifted) + 7) // 8 * 8
            full_layouts.append(
                (
                    state,
                    StateTransferLayout(
                        state_name=getattr(state, "state_name", type(state).__name__),
                        tokens_per_page=page_tokens,
                        byte_start=offset,
                        byte_end=state_end,
                        regions=shifted,
                    ),
                )
            )
            offset = state_end

        for state in att_state_manager.get_bounded_attention_states():
            regions = tuple(state.get_cpu_transfer_regions())
            if not regions:
                # Explicitly recognize valid zero-byte bounded states (e.g. WindowCompressorState w=stride=2).
                continue
            if len(regions) != 1:
                raise ValueError(
                    f"HostPrefixL2 unsupported multi-region bounded state {getattr(state, 'state_name', type(state).__name__)}"
                )
            region = regions[0]
            if not region.write_enabled:
                raise ValueError(
                    f"HostPrefixL2 requires write_enabled=True on bounded state {getattr(state, 'state_name', type(state).__name__)}"
                )
            pool = getattr(state, "big_pages_pool", None)
            if pool is None or getattr(pool, "buffer", None) is None:
                raise ValueError(
                    f"HostPrefixL2 requires CPU big_pages_pool on bounded state {getattr(state, 'state_name', type(state).__name__)}"
                )
            buf = pool.buffer
            if buf.device.type != "cpu":
                raise ValueError(
                    f"HostPrefixL2 requires CPU big_pages_pool buffer, got device={buf.device}"
                )
            expected_bytes = prod(region.shape) * torch.empty((), dtype=region.dtype).element_size()
            actual_bytes = prod(buf.shape[1:]) * buf.element_size()
            if actual_bytes != expected_bytes or tuple(buf.shape[1:]) != tuple(region.shape):
                raise ValueError(
                    f"HostPrefixL2 bounded pool shape mismatch for {getattr(state, 'state_name', type(state).__name__)}: "
                    f"pool={tuple(buf.shape[1:])} ({actual_bytes}B) vs region={tuple(region.shape)} ({expected_bytes}B)"
                )
            byte_start = offset
            byte_end = byte_start + expected_bytes
            bounded_specs.append(
                BoundedRegionSpec(
                    state_name=getattr(state, "state_name", type(state).__name__),
                    state=state,
                    byte_start=byte_start,
                    byte_end=byte_end,
                    shape=tuple(region.shape),
                    dtype=region.dtype,
                )
            )
            offset = (byte_end + 7) // 8 * 8

        page_bytes = (offset + 15) // 16 * 16
        if page_bytes <= 0:
            raise ValueError("HostPrefixL2 computed empty page layout")
        return cls(
            page_tokens=page_tokens,
            page_bytes=page_bytes,
            full_layouts=tuple(full_layouts),
            bounded_specs=tuple(bounded_specs),
        )


@dataclass
class _SlabSlotMeta:
    slot_id: int
    key: Optional[Tuple[int, int]] = None  # (page_hash, prefix_end_tokens)
    generation: int = 0
    ready: bool = False
    pin_count: int = 0


class HostPrefixL2Store:
    """In-process unpinned host slab + bounded pinned DMA staging ring with pin-safe LRU eviction."""

    def __init__(self, layout: HostPrefixL2Layout, config: HostPrefixL2Config, *, use_cuda_pin: bool) -> None:
        self.layout = layout
        self.config = config
        self.page_bytes = layout.page_bytes
        if config.max_pages_override > 0:
            num_pages = config.max_pages_override
        else:
            num_pages = config.budget_bytes // self.page_bytes
            if num_pages <= 0:
                raise ValueError(
                    f"HostPrefixL2 single page ({self.page_bytes}B) exceeds budget_bytes ({config.budget_bytes}B)"
                )
        self.num_pages = num_pages
        self.ring_slots = config.ring_slots
        self.generation: int = 1

        # Unpinned bulk slab: avoids bulk cudaHostRegister; relies on Linux demand paging.
        self.slab = torch.empty((self.num_pages, self.page_bytes), dtype=torch.uint8, pin_memory=False)
        if config.advise_hugepage:
            _try_advise_hugepage(self.slab)

        # Tiny pre-pinned staging ring reused across spills and restores.
        self.ring_buffer = torch.empty(
            (self.ring_slots, self.page_bytes), dtype=torch.uint8, pin_memory=bool(use_cuda_pin)
        )
        self._free_ring_slots: collections.deque[int] = collections.deque(range(self.ring_slots))
        self._ring_in_use: Set[int] = set()

        self._slots: List[_SlabSlotMeta] = [_SlabSlotMeta(slot_id=i) for i in range(self.num_pages)]
        self._free_slab_slots: collections.deque[int] = collections.deque(range(self.num_pages))
        # LRU index mapping (page_hash, prefix_end_tokens) -> slot_id (only ready or writing entries).
        self._index: "collections.OrderedDict[Tuple[int, int], int]" = collections.OrderedDict()
        self._lock = threading.Lock()
        self._ready_count = 0

    def has_ready_entries(self) -> bool:
        return self._ready_count > 0

    def acquire_ring_slot(self) -> Optional[int]:
        with self._lock:
            if not self._free_ring_slots:
                return None
            slot = self._free_ring_slots.popleft()
            assert slot not in self._ring_in_use, f"ring slot {slot} already in use"
            self._ring_in_use.add(slot)
            return slot

    def release_ring_slot(self, ring_slot: int) -> None:
        with self._lock:
            assert ring_slot in self._ring_in_use, f"double/invalid release of ring slot {ring_slot}"
            self._ring_in_use.remove(ring_slot)
            self._free_ring_slots.append(ring_slot)

    @property
    def free_ring_slot_count(self) -> int:
        with self._lock:
            return len(self._free_ring_slots)

    def contains_key(self, key: Tuple[int, int]) -> bool:
        with self._lock:
            slot_id = self._index.get(key)
            if slot_id is None:
                return False
            meta = self._slots[slot_id]
            return meta.generation == self.generation

    def reserve_write_slot(self, key: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """Reserve & pin a slab slot for writing ``key``. Returns ``(slot_id, generation)`` or None."""
        with self._lock:
            if key in self._index:
                return None
            slot_id = self._alloc_or_evict_slab_slot_locked()
            if slot_id is None:
                return None
            meta = self._slots[slot_id]
            meta.key = key
            meta.generation = self.generation
            meta.ready = False
            meta.pin_count += 1
            self._index[key] = slot_id
            return slot_id, meta.generation

    def finish_write_slot(self, slot_id: int, generation: int, success: bool) -> None:
        with self._lock:
            meta = self._slots[slot_id]
            meta.pin_count = max(0, meta.pin_count - 1)
            if success and meta.generation == generation and generation == self.generation:
                if not meta.ready:
                    self._ready_count += 1
                meta.ready = True
                if meta.key is not None and self._index.get(meta.key) == slot_id:
                    self._index.move_to_end(meta.key)
            else:
                # Failed or flushed while writing: unlink and return to free list when unpinned.
                if meta.key is not None and self._index.get(meta.key) == slot_id:
                    del self._index[meta.key]
                if meta.ready:
                    self._ready_count = max(0, self._ready_count - 1)
                meta.key = None
                meta.ready = False
                if meta.pin_count == 0:
                    self._free_slab_slots.append(slot_id)

    def lookup_and_pin_prefix(self, keys: List[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], int, int]]:
        """Lookup a contiguous prefix of ready keys and pin their slab slots.

        Stops at the first missing or non-ready key. Returns ``[(key, slot_id, generation), ...]``.
        """
        pinned: List[Tuple[Tuple[int, int], int, int]] = []
        with self._lock:
            gen = self.generation
            for key in keys:
                slot_id = self._index.get(key)
                if slot_id is None:
                    break
                meta = self._slots[slot_id]
                if not meta.ready or meta.generation != gen:
                    break
                meta.pin_count += 1
                self._index.move_to_end(key)
                pinned.append((key, slot_id, gen))
        return pinned

    def unpin_read_slot(self, slot_id: int) -> None:
        with self._lock:
            meta = self._slots[slot_id]
            meta.pin_count = max(0, meta.pin_count - 1)
            if meta.pin_count == 0 and meta.key is None:
                self._free_slab_slots.append(slot_id)

    def invalidate_all(self) -> int:
        """Bump generation and drop all indexed entries; pinned slots recycle once unpinned."""
        with self._lock:
            self.generation += 1
            for key, slot_id in list(self._index.items()):
                meta = self._slots[slot_id]
                meta.key = None
                meta.ready = False
                if meta.pin_count == 0:
                    self._free_slab_slots.append(slot_id)
            self._index.clear()
            self._ready_count = 0
            return self.generation

    def _alloc_or_evict_slab_slot_locked(self) -> Optional[int]:
        if self._free_slab_slots:
            return self._free_slab_slots.popleft()
        # Scan LRU from oldest for the first unpinned victim.
        for key, slot_id in self._index.items():
            meta = self._slots[slot_id]
            if meta.pin_count == 0:
                del self._index[key]
                meta.key = None
                if meta.ready:
                    self._ready_count = max(0, self._ready_count - 1)
                meta.ready = False
                return slot_id
        return None


@dataclass
class _InflightSpill:
    node: object
    key: Tuple[int, int]
    slab_slot: int
    ring_slot: int
    generation: int
    d2h_event: Optional[torch.cuda.Event]
    newly_pinned_tokens: int = 0
    cpu_future: Optional[Future] = None
    hbm_ref_released: bool = False
    failed: bool = False
    cuda_submitted: bool = False


@dataclass
class _RestorePageState:
    key: Tuple[int, int]
    prefix_end: int
    slab_slot: int
    kv_mems_cpu: Optional[torch.Tensor]
    big_page_slot: int
    ring_slot: Optional[int] = None
    cpu_future: Optional[Future] = None
    h2d_event: Optional[torch.cuda.Event] = None
    stage: str = "queued"  # queued -> cpu_copy -> h2d_copy -> done | aborted
    cuda_submitted: bool = False


@dataclass
class _InflightRestore:
    waiter_req_ids: Set[int]
    waiter_started_at: Dict[int, float]
    waiter_target_end: Dict[int, int]
    restoring_keys: FrozenSet[Tuple[int, int]]
    generation: int
    start_len: int
    target_end: int
    ancestor_node: Optional[object]
    token_ids: torch.Tensor  # [start_len:target_end] int64 CPU (owned immutable copy)
    pages: List[_RestorePageState]
    aborted: bool = False


class HostPrefixL2Manager:
    """In-process Host-DRAM L2 manager wired into ModeBackend's serialized scheduler phase."""

    def __init__(self, backend, config: Optional[HostPrefixL2Config] = None) -> None:
        self.backend = backend
        self.config = config or HostPrefixL2Config.from_env()
        self.radix_cache = backend.radix_cache
        self.att_state_manager = backend.model.att_state_manager
        self.hash_page_size = int(backend.args.linear_att_hash_page_size)
        self.big_page_num = int(backend.args.linear_att_page_block_num)
        self.big_page_tokens = self.hash_page_size * self.big_page_num
        if self.big_page_tokens <= 0:
            raise ValueError(f"HostPrefixL2 requires big_page_tokens > 0, got {self.big_page_tokens}")
        big_alloc = getattr(self.att_state_manager, "bounded_att_big_page_allocator", None)
        big_cap = (
            getattr(big_alloc, "capacity", getattr(big_alloc, "size", 0))
            if big_alloc is not None
            else 0
        )
        if big_alloc is None or int(big_cap) <= 0:
            raise ValueError("HostPrefixL2 requires bounded_att_big_page_allocator with positive capacity")
        max_req_total_len = int(getattr(backend.args, "max_req_total_len", 0) or 0)
        if max_req_total_len > 0 and self.big_page_tokens > max_req_total_len:
            raise ValueError(
                f"HostPrefixL2 big_page_tokens ({self.big_page_tokens}) exceeds max_req_total_len ({max_req_total_len}); "
                "big pages appear disabled (sentinel linear_att_page_block_num)"
            )
        total_token_num = int(getattr(self.radix_cache, "total_token_num", 0) or 0)
        if total_token_num <= 0:
            raise ValueError("HostPrefixL2 requires positive radix capacity")
        self._kv_capacity = total_token_num
        self._big_capacity = int(big_cap)
        if total_token_num > 0 and self.big_page_tokens > total_token_num:
            raise ValueError(
                f"HostPrefixL2 big_page_tokens ({self.big_page_tokens}) exceeds radix total_token_num ({total_token_num})"
            )
        page_size = int(getattr(backend.args, "page_size", 1) or 1)
        if page_size <= 0 or self.big_page_tokens % page_size != 0:
            raise ValueError(
                f"HostPrefixL2 requires big_page_tokens ({self.big_page_tokens}) to be a multiple of page_size ({page_size})"
            )
        self.use_cuda = torch.cuda.is_available() and any(
            getattr(s, "device", torch.device("cpu")).type == "cuda"
            for s in self.att_state_manager.get_full_attention_states()
        )
        self.layout = HostPrefixL2Layout.build(self.att_state_manager, page_tokens=self.big_page_tokens)
        self.store = HostPrefixL2Store(self.layout, self.config, use_cuda_pin=self.use_cuda)
        if self.use_cuda:
            index_shape = (self.store.ring_slots, self.big_page_tokens)
            self._ring_idx_cpu = torch.empty(index_shape, device="cpu", dtype=torch.int64, pin_memory=True)
            self._ring_idx_gpu = torch.empty(index_shape, device="cuda", dtype=torch.int64)

        self._d2h_stream = torch.cuda.Stream() if self.use_cuda else None
        self._h2d_stream = torch.cuda.Stream() if self.use_cuda else None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="host_prefix_l2")
        # Share radix_cache._l2_flush_lock so public flush_cache() (deque clear + callback +
        # radix eviction) is strictly serialized with scheduler L2 polls and spills.
        self._op_lock = getattr(self.radix_cache, "_l2_flush_lock", None) or threading.RLock()

        self._inflight_spills: List[_InflightSpill] = []
        self._inflight_restores: List[_InflightRestore] = []
        self._waiting_req_ids: Dict[int, _InflightRestore] = {}
        self._restore_scan_offset = 0
        self._timed_out_req_targets: Dict[int, int] = {}
        self._closed: bool = False

        # Metrics counters (read-only telemetry).
        self.spills_completed: int = 0
        self.spills_dropped: int = 0
        self.restores_completed: int = 0
        self.restored_tokens_total: int = 0

        # Hook flush_cache on radix_cache so cache flushes invalidate host L2 immediately.
        self.radix_cache.register_flush_callback(self.on_flush_cache)

        logger.info(
            "HostPrefixL2Manager initialized: pages=%d page_bytes=%d (%.2f MiB/page, %.2f GiB slab) "
            "ring_slots=%d min_tokens=%d spill_start_free_frac=%.2f max_spills_per_step=%d "
            "max_restores_per_step=%d advise_hugepage=%s",
            self.store.num_pages,
            self.layout.page_bytes,
            self.layout.page_bytes / (1024 * 1024),
            (self.store.num_pages * self.layout.page_bytes) / (1024**3),
            self.store.ring_slots,
            self.config.min_tokens,
            self.config.spill_start_free_frac,
            self.config.max_spills_per_step,
            self.config.max_restores_per_step,
            self.config.advise_hugepage,
        )

    @classmethod
    def maybe_create(cls, backend, config: Optional[HostPrefixL2Config] = None) -> Optional["HostPrefixL2Manager"]:
        cfg = config or HostPrefixL2Config.from_env()
        if not cfg.enabled:
            return None
        args = backend.args
        if getattr(args, "run_mode", "") not in ("prefill", "normal"):
            logger.info("HostPrefixL2 disabled: unsupported run_mode=%r", getattr(args, "run_mode", None))
            return None
        if getattr(backend, "dp_world_size", 1) != 1:
            allow_cp = os.getenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "0").strip() == "1"
            logger.warning(
                "HostPrefixL2 disabled: requires dp_world_size == 1 (got %s%s; "
                "multi-rank TP/CP needs cross-rank restore agreement and non-rank-0 write support)",
                getattr(backend, "dp_world_size", None),
                ", LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP=1 ignored fail-closed" if allow_cp else "",
            )
            return None
        if not getattr(backend, "is_hybrid_att_model", False) or backend.radix_cache is None:
            logger.info("HostPrefixL2 disabled: requires HybridAttPagedRadixCache")
            return None
        if getattr(args, "enable_cpu_cache", False):
            logger.warning("HostPrefixL2 disabled: incompatible with --enable_cpu_cache")
            return None
        if getattr(args, "enable_prompt_logprobs", False) or getattr(args, "enable_return_routed_experts", False):
            logger.warning(
                "HostPrefixL2 disabled: capture-enabled deployment (prompt_logprobs/routed_experts) unsupported in v1"
            )
            return None
        att_mgr = getattr(getattr(backend, "model", None), "att_state_manager", None)
        big_alloc = getattr(att_mgr, "bounded_att_big_page_allocator", None) if att_mgr is not None else None
        big_cap = getattr(big_alloc, "capacity", getattr(big_alloc, "size", 0)) if big_alloc is not None else 0
        if big_alloc is None or int(big_cap) <= 0:
            logger.info("HostPrefixL2 disabled: bounded_att_big_page_allocator unavailable or zero capacity")
            return None
        big_page_tokens = int(getattr(args, "linear_att_hash_page_size", 0) or 0) * int(
            getattr(args, "linear_att_page_block_num", 0) or 0
        )
        max_req_total_len = int(getattr(args, "max_req_total_len", 0) or 0)
        total_token_num = int(getattr(backend.radix_cache, "total_token_num", 0) or 0)
        if (
            big_page_tokens <= 0
            or (max_req_total_len > 0 and big_page_tokens > max_req_total_len)
            or (total_token_num > 0 and big_page_tokens > total_token_num)
        ):
            logger.warning(
                "HostPrefixL2 disabled: big_page_tokens=%d incompatible with max_req_total_len=%d / total_token_num=%d "
                "(set --linear_att_page_block_num e.g. 16 to enable big pages)",
                big_page_tokens,
                max_req_total_len,
                total_token_num,
            )
            return None
        try:
            return cls(backend, config=cfg)
        except Exception as exc:
            logger.warning("HostPrefixL2 disabled due to incompatible state layout: %s", exc)
            return None

    def close(self) -> None:
        with self._op_lock:
            if self._closed:
                return
            self._closed = True
            self.radix_cache.unregister_flush_callback(self.on_flush_cache)
            while self.radix_cache._l2_spill_candidates:
                queued = self.radix_cache._l2_spill_candidates.popleft()
                queued._l2_pending = False
            self.on_flush_cache()
        self._executor.shutdown(wait=True)

    def on_flush_cache(self) -> None:
        """Invalidate L2 index and drain/release all in-flight transfers safely."""
        with self._op_lock:
            self.store.invalidate_all()
            # Drain in-flight spills so no pinned radix refs remain before radix flush_cache runs.
            # Pop each spill as it completes draining so a mid-flush exception on a later spill can
            # never cause an earlier spill's slab/ring slots to be released twice on retry.
            while self._inflight_spills:
                sp = self._inflight_spills[0]
                if sp.d2h_event is not None:
                    sp.d2h_event.synchronize()
                    sp.d2h_event = None
                    sp.cuda_submitted = False
                elif sp.cuda_submitted and self.use_cuda and self._d2h_stream is not None:
                    self._d2h_stream.synchronize()
                    sp.cuda_submitted = False
                if not sp.hbm_ref_released:
                    self.radix_cache.dec_node_ref_counter(sp.node)
                    sp.hbm_ref_released = True
                if sp.cpu_future is not None:
                    try:
                        sp.cpu_future.result()
                    except Exception:
                        pass
                    sp.cpu_future = None
                if sp.slab_slot >= 0:
                    self.store.finish_write_slot(sp.slab_slot, sp.generation, success=False)
                    sp.slab_slot = -1
                if sp.ring_slot >= 0:
                    self.store.release_ring_slot(sp.ring_slot)
                    sp.ring_slot = -1
                self._inflight_spills.pop(0)

            # Drain and free all detached restore resources.
            while self._inflight_restores:
                tx = self._inflight_restores[0]
                tx.aborted = True
                self._drain_and_abort_restore(tx)
                self._inflight_restores.pop(0)
            self._waiting_req_ids.clear()
            self._timed_out_req_targets.clear()

    def has_waiting_reqs(self) -> bool:
        with self._op_lock:
            if self._closed:
                return False
            return bool(self._waiting_req_ids)

    def is_req_waiting_restore(self, req_id: int, now: float) -> bool:
        with self._op_lock:
            if self._closed:
                return False
            tx = self._waiting_req_ids.get(req_id)
            if tx is None:
                return False
            started_at = tx.waiter_started_at.get(req_id, now)
            if (now - started_at) >= self.config.max_restore_wait_s:
                # Persist timeout per request & target so contention cannot restart/re-join indefinitely.
                target_end = tx.waiter_target_end.get(req_id, tx.target_end)
                prev = self._timed_out_req_targets.get(req_id, 0)
                self._timed_out_req_targets[req_id] = max(prev, target_end)
                self._waiting_req_ids.pop(req_id, None)
                tx.waiter_req_ids.discard(req_id)
                tx.waiter_started_at.pop(req_id, None)
                tx.waiter_target_end.pop(req_id, None)
                return False
            return True

    def poll_transfers(self, g_infer_context) -> int:
        """Advance all in-flight restores and spills on the serialized scheduler thread.

        MUST be called before any empty-queue early return in ``_get_classed_reqs`` so
        background transfers always drain and release pinned HBM refs / staging slots.
        Returns total tokens committed into ``radix_cache`` on this poll.
        """
        with self._op_lock:
            if self._closed:
                return 0
            self._prune_timed_out_reqs(g_infer_context)
            committed_tokens = 0
            # 1. Advance foreground restores first (priority over speculative spills).
            committed_tokens += self._poll_restores(g_infer_context)
            # 2. Advance in-flight spills.
            self._poll_spills()
            # 3. Launch new speculative spills only if no foreground restore needs staging slots.
            if not self._inflight_restores:
                self._maybe_launch_spills(g_infer_context)
            return committed_tokens

    def _prune_timed_out_reqs(self, g_infer_context) -> None:
        if not self._timed_out_req_targets:
            return
        req_map = g_infer_context.requests_mapping
        for rid in list(self._timed_out_req_targets.keys()):
            req_obj = req_map.get(rid)
            if (
                req_obj is None
                or req_obj.filter_mark
                or req_obj.infer_aborted
                or req_obj.finish_status.is_finished()
            ):
                self._timed_out_req_targets.pop(rid, None)

    def maybe_start_restores(self, ready_reqs: list, g_infer_context, leased_req_indices=frozenset()) -> int:
        """Length-gated (>=32K) O(pages) L2 probe & detached restore kickoff for eligible unstarted reqs."""
        if (not self.store.has_ready_entries() and not self._inflight_restores) or not ready_reqs:
            return 0
        with self._op_lock:
            if self._closed:
                return 0
            min_tokens = self.config.min_tokens
            started = 0
            probes = 0
            max_probes = 32
            count = len(ready_reqs)
            max_total_scan = min(count, 512)
            offset = self._restore_scan_offset % count
            last_idx = offset
            for step in range(max_total_scan):
                idx = (offset + step) % count
                last_idx = (idx + 1) % count
                req = ready_reqs[idx]
                # Fast length gate BEFORE any hash materialization, locks, or tree walks.
                if req.shm_req.input_len < min_tokens:
                    continue
                if req.req_id in self._waiting_req_ids:
                    continue
                if not self._is_restore_eligible(req, leased_req_indices):
                    continue
                allow_launch = (
                    started < self.config.max_restores_per_step and len(self._inflight_restores) < self.store.ring_slots
                )
                if not allow_launch and not self._inflight_restores:
                    break
                probes += 1
                if self._try_start_restore_for_req(req, g_infer_context, allow_launch):
                    started += 1
                if probes >= max_probes:
                    break
            self._restore_scan_offset = last_idx
            # Kick pipeline stages immediately so CPU copy starts without waiting another step.
            if started > 0:
                self._advance_restore_pipelines()
            return started

    @staticmethod
    def _is_multimodal_req(req) -> bool:
        if getattr(req, "mm_input_spans", None):
            return True
        mm = getattr(req, "multimodal_params", None)
        if isinstance(mm, dict):
            return bool(mm.get("images") or mm.get("audios"))
        if mm is not None:
            return bool(getattr(mm, "images", None) or getattr(mm, "audios", None))
        return False

    def _is_restore_eligible(self, req, leased_req_indices) -> bool:
        if (
            getattr(req, "_prefill_started", False)
            or req.filter_mark
            or req.infer_aborted
            or req.finish_status.is_finished()
            or req.wait_pause
            or req.paused
            or req.is_slave_req()
            or req.req_idx in leased_req_indices
            or req.sampling_param.disable_prompt_cache
            or getattr(req, "skip_radix_cache", False)
            or not req.cpu_cache_load_task_status.is_not_started()
            or not req.cpu_cache_offload_task_status.is_not_started()
            or self._is_multimodal_req(req)
        ):
            return False
        # Must-Fix #1: accept ONLY cold request or clean big-page HBM hit (skip small-tail hits intact!).
        if req.shared_kv_node is None:
            if req.cur_kv_len != 0 or req.hold_kv_len != 0:
                return False
        else:
            if (
                not req.shared_kv_node.is_big_page_node()
                or req.shared_kv_node.node_prefix_total_len != req.cur_kv_len
                or req.cur_kv_len != req.hold_kv_len
            ):
                return False
        if req.tail_small_page_buffer_id is not None or req.hybrid_len_to_big_page_id:
            return False
        return True

    def _try_start_restore_for_req(self, req, g_infer_context, allow_launch: bool = True) -> bool:
        start_len = req.cur_kv_len
        hybrid_cache_len = req.hybrid_cache_len or 0
        max_len = min(req.shm_req.input_len - 1, hybrid_cache_len) // self.big_page_tokens * self.big_page_tokens
        if max_len <= start_len:
            return False

        all_hashes = req.shm_req.hybrid_token_hash_list.get_all()
        max_pages_by_hash = (len(all_hashes) // self.big_page_num) * self.big_page_tokens
        max_len = min(max_len, max_pages_by_hash)
        if max_len <= start_len:
            return False

        # Do not restart or re-join an L2 restore for a request whose wait deadline already expired
        # for this prefix range.
        timed_out_target = self._timed_out_req_targets.get(req.req_id, 0)
        if timed_out_target >= max_len:
            return False

        # Probe contiguous L2 keys starting from start_len + big_page_tokens.
        probe_keys: List[Tuple[int, int]] = []
        for page_end in range(start_len + self.big_page_tokens, max_len + 1, self.big_page_tokens):
            blk_idx = page_end // self.hash_page_size - 1
            probe_keys.append((int(all_hashes[blk_idx]), page_end))
            if len(probe_keys) >= self.config.max_pages_per_restore:
                break

        if not probe_keys:
            return False

        # O(1) guard: if the first missing big page is already resident in HBM radix cache, skip L2.
        base_node = req.shared_kv_node if req.shared_kv_node is not None else self.radix_cache.root_node
        if probe_keys[0][0] in base_node.children:
            return False

        # Coalesce concurrent requests onto an in-flight restore ONLY for their actual contiguous
        # shared missing prefix (avoiding stalling a divergent prompt behind an oversized leader tx).
        first_key = probe_keys[0]
        now = time.monotonic()
        for existing_tx in self._inflight_restores:
            if (
                not existing_tx.aborted
                and existing_tx.generation == self.store.generation
                and first_key in existing_tx.restoring_keys
            ):
                offset = next(
                    (i for i, p in enumerate(existing_tx.pages) if p.key == first_key),
                    None,
                )
                if offset is None:
                    continue
                shared_pages = 0
                while (
                    shared_pages < len(probe_keys)
                    and (offset + shared_pages) < len(existing_tx.pages)
                    and probe_keys[shared_pages] == existing_tx.pages[offset + shared_pages].key
                ):
                    shared_pages += 1
                shared_tokens = shared_pages * self.big_page_tokens
                if shared_tokens < self.config.min_restore_tokens:
                    continue
                # Avoid stalling a follower that diverges early behind a much longer leader restore.
                if shared_pages < len(probe_keys) and (shared_pages * 2) < len(existing_tx.pages):
                    continue
                waiter_target = start_len + shared_tokens
                if timed_out_target >= waiter_target:
                    return False
                existing_tx.waiter_req_ids.add(req.req_id)
                existing_tx.waiter_started_at[req.req_id] = now
                existing_tx.waiter_target_end[req.req_id] = waiter_target
                self._waiting_req_ids[req.req_id] = existing_tx
                return False

        if not allow_launch:
            return False
        big_alloc = self.att_state_manager.bounded_att_big_page_allocator
        if big_alloc is None:
            return False

        pinned = self.store.lookup_and_pin_prefix(probe_keys)
        if not pinned:
            return False

        kv_alloc = None
        big_slots = None
        ancestor_node = None
        ancestor_pinned = False
        try:
            # Budget KV and big-page eviction together: on a warm full HBM cache, both
            # can_use_mem_size and big_alloc.free_count can be 0 until unreferenced radix
            # pages are evicted!
            can_alloc = max(0, int(g_infer_context.get_can_alloc_token_num()) - self.config.restore_headroom_tokens)
            max_by_kv = can_alloc // self.big_page_tokens
            take_pages = min(len(pinned), max_by_kv)

            if take_pages * self.big_page_tokens < self.config.min_restore_tokens or take_pages <= 0:
                return False

            # Check whether this exact target range already timed out for this request.
            prospective_target = start_len + take_pages * self.big_page_tokens
            if timed_out_target >= prospective_target:
                return False

            # Evict unreferenced radix pages for KV first (frees big-page slots too on warm HBM),
            # then evict additional big-page leaves if KV was already free while big slots were full.
            self.radix_cache.free_radix_cache_to_get_enough_token(take_pages * self.big_page_tokens)
            if big_alloc.free_count < take_pages:
                self.radix_cache.free_radix_cache_for_big_pages(take_pages)

            avail_kv_pages = int(self.att_state_manager.full_att_allocator.can_use_mem_size) // self.big_page_tokens
            take_pages = min(take_pages, avail_kv_pages, int(big_alloc.free_count))
            if take_pages * self.big_page_tokens < self.config.min_restore_tokens or take_pages <= 0:
                return False

            # Unpin excess pinned pages we won't restore.
            for _, slot_id, _ in pinned[take_pages:]:
                self.store.unpin_read_slot(slot_id)
            pinned = pinned[:take_pages]

            target_end = start_len + take_pages * self.big_page_tokens
            if timed_out_target >= target_end:
                return False

            need_kv_tokens = take_pages * self.big_page_tokens
            kv_alloc = self.att_state_manager.full_att_allocator.alloc(need_kv_tokens)
            if kv_alloc is None:
                return False
            big_slots = big_alloc.alloc(take_pages)
            if big_slots is None:
                return False

            # Pin canonical ancestor in HBM while detached extension is restoring so it cannot be evicted.
            ancestor_node = req.shared_kv_node
            if ancestor_node is not None:
                self.radix_cache.add_node_ref_counter(ancestor_node)
                ancestor_pinned = True

            # Own immutable copy of token_ids so request abort/slot reuse cannot corrupt tx.
            token_ids = torch.tensor(req.shm_req.shm_prompt_ids.arr[start_len:target_end], dtype=torch.int64, device="cpu")

            pages: List[_RestorePageState] = []
            for idx, ((key, slot_id, _gen), big_slot) in enumerate(zip(pinned, big_slots)):
                p_start = idx * self.big_page_tokens
                p_end = p_start + self.big_page_tokens
                pages.append(
                    _RestorePageState(
                        key=key,
                        prefix_end=key[1],
                        slab_slot=slot_id,
                        kv_mems_cpu=kv_alloc[p_start:p_end].clone(),
                        big_page_slot=int(big_slot),
                    )
                )

            tx = _InflightRestore(
                waiter_req_ids={req.req_id},
                waiter_started_at={req.req_id: now},
                waiter_target_end={req.req_id: target_end},
                restoring_keys=frozenset(p.key for p in pages),
                generation=pinned[0][2],
                start_len=start_len,
                target_end=target_end,
                ancestor_node=ancestor_node,
                token_ids=token_ids,
                pages=pages,
            )
            self._inflight_restores.append(tx)
            self._waiting_req_ids[req.req_id] = tx
            # Ownership transferred cleanly to tx.
            pinned = []
            kv_alloc = None
            big_slots = None
            ancestor_pinned = False
            return True
        except Exception as exc:
            logger.warning("HostPrefixL2 restore setup failed for req_id=%s: %s", req.req_id, exc)
            self._timed_out_req_targets[req.req_id] = max(self._timed_out_req_targets.get(req.req_id, 0), max_len)
            return False
        finally:
            # Unwind any resources still owned locally on early return or exception.
            if ancestor_pinned and ancestor_node is not None:
                self.radix_cache.dec_node_ref_counter(ancestor_node)
            if big_slots is not None:
                big_alloc.free(big_slots)
            if kv_alloc is not None:
                self.att_state_manager.full_att_allocator.free(kv_alloc)
            for _, slot_id, _ in pinned:
                self.store.unpin_read_slot(slot_id)

    def _copy_slab_to_ring(self, slab_slot: int, ring_slot: int) -> None:
        # Worker thread touches ONLY our exclusively owned staging ring slot (never big_pages_pool,
        # which may still be read/written asynchronously by prior CUDA kernels until fenced!).
        _copy_cpu_tensor(self.store.ring_buffer[ring_slot], self.store.slab[slab_slot])

    def _copy_ring_bounded_to_pool(self, ring_slot: int, big_page_slot: int) -> None:
        # Called strictly on the scheduler thread AFTER _h2d_stream has fenced cur_stream & overlap_stream
        # (and completed H2D on CUDA), guaranteeing no prior GPU kernel still accesses big_page_slot.
        src = self.store.ring_buffer[ring_slot]
        for spec in self.layout.bounded_specs:
            view = src[spec.byte_start : spec.byte_end].view(spec.dtype).view(spec.shape)
            _copy_cpu_tensor(spec.state.big_pages_pool.buffer[big_page_slot], view)

    def _suppress_waiters_after_failure(self, tx: _InflightRestore) -> None:
        """Suppress failed restore targets for all waiters so repeated errors never starve prefill."""
        for rid in tx.waiter_req_ids:
            target_end = tx.waiter_target_end.get(rid, tx.target_end)
            prev = self._timed_out_req_targets.get(rid, 0)
            self._timed_out_req_targets[rid] = max(prev, target_end)

    def _advance_restore_pipelines(self) -> None:
        for tx in self._inflight_restores:
            if tx.aborted or tx.generation != self.store.generation:
                continue
            for page in tx.pages:
                if page.stage == "queued":
                    ring_slot = self.store.acquire_ring_slot()
                    if ring_slot is None:
                        return  # Ring busy; try again on next poll.
                    try:
                        fut = self._executor.submit(self._copy_slab_to_ring, page.slab_slot, ring_slot)
                    except Exception as exc:
                        self.store.release_ring_slot(ring_slot)
                        logger.warning("HostPrefixL2 restore CPU submit failed: %s", exc)
                        self._suppress_waiters_after_failure(tx)
                        tx.aborted = True
                        break
                    page.ring_slot = ring_slot
                    page.cpu_future = fut
                    page.stage = "cpu_copy"

    def _has_active_waiter(self, tx: _InflightRestore, g_infer_context) -> bool:
        req_map = g_infer_context.requests_mapping
        for rid in list(tx.waiter_req_ids):
            req_obj = req_map.get(rid)
            target_end = tx.waiter_target_end.get(rid, tx.target_end)
            if (
                req_obj is None
                or req_obj.filter_mark
                or req_obj.infer_aborted
                or req_obj.finish_status.is_finished()
                or getattr(req_obj, "_prefill_started", False)
                or req_obj.cur_kv_len >= target_end
            ):
                tx.waiter_req_ids.discard(rid)
                tx.waiter_started_at.pop(rid, None)
                tx.waiter_target_end.pop(rid, None)
                self._waiting_req_ids.pop(rid, None)
        return bool(tx.waiter_req_ids)

    def _poll_aborted_restore_async(self, tx: _InflightRestore) -> bool:
        """Advance an aborted restore non-blockingly; returns True once all pages are drained & freed."""
        for rid in list(tx.waiter_req_ids):
            self._waiting_req_ids.pop(rid, None)
        tx.waiter_req_ids.clear()
        tx.waiter_started_at.clear()
        tx.waiter_target_end.clear()

        still_busy = False
        for page in tx.pages:
            if page.stage in ("done", "aborted"):
                continue
            if page.stage == "queued":
                if page.slab_slot >= 0:
                    self.store.unpin_read_slot(page.slab_slot)
                    page.slab_slot = -1
                page.stage = "aborted"
            elif page.stage == "cpu_copy":
                if page.cpu_future is not None and not page.cpu_future.done():
                    still_busy = True
                    continue
                if page.cpu_future is not None:
                    try:
                        page.cpu_future.result()
                    except Exception:
                        pass
                    page.cpu_future = None
                if page.ring_slot is not None:
                    self.store.release_ring_slot(page.ring_slot)
                    page.ring_slot = None
                if page.slab_slot >= 0:
                    self.store.unpin_read_slot(page.slab_slot)
                    page.slab_slot = -1
                page.stage = "aborted"
            elif page.stage == "h2d_copy":
                if page.h2d_event is not None:
                    if not page.h2d_event.query():
                        still_busy = True
                        continue
                    page.h2d_event = None
                    page.cuda_submitted = False
                elif page.cuda_submitted and self.use_cuda and self._h2d_stream is not None:
                    if not self._h2d_stream.query():
                        still_busy = True
                        continue
                    page.cuda_submitted = False
                if page.ring_slot is not None:
                    self.store.release_ring_slot(page.ring_slot)
                    page.ring_slot = None
                page.stage = "aborted"

        if still_busy:
            return False

        self._free_detached_restore_resources(tx)
        if tx.ancestor_node is not None:
            self.radix_cache.dec_node_ref_counter(tx.ancestor_node)
            tx.ancestor_node = None
        return True

    def _poll_restores(self, g_infer_context) -> int:
        if not self._inflight_restores:
            return 0
        committed_tokens = 0
        overlap_stream = g_infer_context.get_overlap_stream() if self.use_cuda else None
        remaining: List[_InflightRestore] = []

        for tx in self._inflight_restores:
            if not tx.aborted and (
                tx.generation != self.store.generation or not self._has_active_waiter(tx, g_infer_context)
            ):
                tx.aborted = True

            if tx.aborted:
                if not self._poll_aborted_restore_async(tx):
                    remaining.append(tx)
                continue

            failed = False
            for page in tx.pages:
                if page.stage == "done":
                    continue
                if page.stage == "cpu_copy":
                    if page.cpu_future is not None and page.cpu_future.done():
                        try:
                            page.cpu_future.result()
                        except Exception as exc:
                            logger.warning("HostPrefixL2 restore CPU copy failed: %s", exc)
                            failed = True
                            break
                        page.cpu_future = None
                        # Unpin slab slot as soon as slab -> ring copy finished.
                        self.store.unpin_read_slot(page.slab_slot)
                        page.slab_slot = -1
                        if not self._submit_restore_page_h2d(page, overlap_stream):
                            failed = True
                            break
                elif page.stage == "h2d_copy":
                    if page.h2d_event is None or page.h2d_event.query():
                        if page.h2d_event is None and page.cuda_submitted and self.use_cuda and self._h2d_stream is not None:
                            if not self._h2d_stream.query():
                                continue
                        page.cuda_submitted = False
                        try:
                            if page.ring_slot is not None:
                                self._copy_ring_bounded_to_pool(page.ring_slot, page.big_page_slot)
                        except Exception as exc:
                            logger.warning("HostPrefixL2 restore bounded copy failed: %s", exc)
                            failed = True
                            if page.ring_slot is not None:
                                self.store.release_ring_slot(page.ring_slot)
                                page.ring_slot = None
                            page.h2d_event = None
                            page.stage = "aborted"
                            break
                        if page.ring_slot is not None:
                            self.store.release_ring_slot(page.ring_slot)
                            page.ring_slot = None
                        page.h2d_event = None
                        page.stage = "done"

            if failed:
                self._suppress_waiters_after_failure(tx)
                tx.aborted = True
                if not self._poll_aborted_restore_async(tx):
                    remaining.append(tx)
                continue

            if all(p.stage == "done" for p in tx.pages):
                committed_tokens += self._commit_restore_tx(tx, g_infer_context)
                for rid in list(tx.waiter_req_ids):
                    self._waiting_req_ids.pop(rid, None)
                tx.waiter_req_ids.clear()
                tx.waiter_started_at.clear()
                tx.waiter_target_end.clear()
            else:
                remaining.append(tx)

        self._inflight_restores = remaining
        if self._inflight_restores:
            self._advance_restore_pipelines()
        return committed_tokens

    def _stage_indices(self, slot: int, indices: torch.Tensor) -> torch.Tensor:
        if indices.device.type != "cpu" or indices.shape != (self.big_page_tokens,):
            raise ValueError("L2 transfer requires one full CPU index page")
        pinned = self._ring_idx_cpu[slot]
        if indices.dtype == pinned.dtype:
            _copy_cpu_tensor(pinned, indices)
        else:
            pinned.copy_(indices)
        device_indices = self._ring_idx_gpu[slot]
        device_indices.copy_(pinned, non_blocking=True)
        return device_indices

    def _submit_restore_page_h2d(self, page: _RestorePageState, overlap_stream) -> bool:
        if self.use_cuda and self._h2d_stream is not None:
            cur_stream = torch.cuda.current_stream()
            try:
                with torch.cuda.stream(self._h2d_stream):
                    self._h2d_stream.wait_stream(cur_stream)
                    if overlap_stream is not None and overlap_stream != cur_stream:
                        self._h2d_stream.wait_stream(overlap_stream)
                    page.cuda_submitted = True
                    tok_idx = self._stage_indices(page.ring_slot, page.kv_mems_cpu)
                    for state, layout in self.layout.full_layouts:
                        state.read_from_cpu(
                            cpu_page_buffers=self.store.ring_buffer,
                            cpu_page_indices=[page.ring_slot],
                            token_indices=tok_idx,
                            layout=layout,
                        )
                    ev = torch.cuda.Event()
                    ev.record(self._h2d_stream)
                    page.h2d_event = ev
                page.stage = "h2d_copy"
                return True
            except Exception as exc:
                logger.warning("HostPrefixL2 restore H2D submit failed: %s", exc)
                if page.cuda_submitted:
                    # Keep ownership until the event or transfer stream reports completion.
                    try:
                        ev = torch.cuda.Event()
                        ev.record(self._h2d_stream)
                        page.h2d_event = ev
                        page.stage = "h2d_copy"
                    except Exception:
                        page.h2d_event = None
                        page.stage = "h2d_copy"
                else:
                    if page.ring_slot is not None:
                        self.store.release_ring_slot(page.ring_slot)
                        page.ring_slot = None
                    page.stage = "aborted"
                return False
        else:
            try:
                for state, layout in self.layout.full_layouts:
                    state.read_from_cpu(
                        cpu_page_buffers=self.store.ring_buffer,
                        cpu_page_indices=[page.ring_slot],
                        token_indices=page.kv_mems_cpu,
                        layout=layout,
                    )
                if page.ring_slot is not None:
                    self._copy_ring_bounded_to_pool(page.ring_slot, page.big_page_slot)
            except Exception as exc:
                logger.warning("HostPrefixL2 CPU restore copy failed: %s", exc)
                if page.ring_slot is not None:
                    self.store.release_ring_slot(page.ring_slot)
                    page.ring_slot = None
                page.stage = "aborted"
                return False
            if page.ring_slot is not None:
                self.store.release_ring_slot(page.ring_slot)
                page.ring_slot = None
            page.h2d_event = None
            page.stage = "done"
            return True

    def _commit_restore_tx(self, tx: _InflightRestore, g_infer_context) -> int:
        """Atomically commit detached restored big pages one page at a time into HybridAttPagedRadixCache."""
        added_tokens = 0
        try:
            if tx.generation != self.store.generation:
                self._free_detached_restore_resources(tx)
                return 0
            cur_node = tx.ancestor_node if tx.ancestor_node is not None else self.radix_cache.root_node
            if cur_node.node_prefix_total_len != tx.start_len:
                self._free_detached_restore_resources(tx)
                return 0

            # Fence BOTH current_stream and overlap_stream on h2d_stream before radix publishes GPU mems.
            if self.use_cuda and self._h2d_stream is not None:
                cur_stream = torch.cuda.current_stream()
                cur_stream.wait_stream(self._h2d_stream)
                overlap_stream = g_infer_context.get_overlap_stream()
                if overlap_stream is not None and overlap_stream != cur_stream:
                    overlap_stream.wait_stream(self._h2d_stream)

            for idx, page in enumerate(tx.pages):
                p_start = idx * self.big_page_tokens
                p_end = p_start + self.big_page_tokens
                page_key = tx.token_ids[p_start:p_end]
                page_mems = page.kv_mems_cpu
                page_slot = page.big_page_slot
                is_dup, child_node = self.radix_cache.insert_single_big_page_child(
                    parent_node=cur_node,
                    token_id_key=page_key,
                    token_mem_index_value=page_mems,
                    page_hash=page.key[0],
                    big_page_buffer_idx=page_slot,
                )
                # Explicit per-page ownership transfer: detach immediately once settled in tree or dup-freed.
                page.kv_mems_cpu = None
                page.big_page_slot = -1
                if is_dup:
                    self.att_state_manager.full_att_allocator.free(page_mems)
                    self.att_state_manager.bounded_att_big_page_allocator.free([page_slot])
                else:
                    added_tokens += self.big_page_tokens
                cur_node = child_node

            g_infer_context.radix_cache_insert_epoch = getattr(g_infer_context, "radix_cache_insert_epoch", 0) + 1
            self.restores_completed += 1
            self.restored_tokens_total += added_tokens
            return added_tokens
        except Exception as exc:
            logger.warning("HostPrefixL2 restore commit failed mid-prefix: %s", exc)
            self._suppress_waiters_after_failure(tx)
            # Free ONLY remaining uncommitted detached pages; any earlier pages are already valid in tree.
            self._free_detached_restore_resources(tx)
            if added_tokens > 0:
                g_infer_context.radix_cache_insert_epoch = getattr(g_infer_context, "radix_cache_insert_epoch", 0) + 1
                self.restored_tokens_total += added_tokens
            return added_tokens
        finally:
            if tx.ancestor_node is not None:
                self.radix_cache.dec_node_ref_counter(tx.ancestor_node)
                tx.ancestor_node = None

    def _free_detached_restore_resources(self, tx: _InflightRestore) -> None:
        # Free per-page without allocating torch.cat, clearing ownership fields only after each free succeeds.
        for p in tx.pages:
            if p.kv_mems_cpu is not None:
                if p.kv_mems_cpu.numel() > 0:
                    self.att_state_manager.full_att_allocator.free(p.kv_mems_cpu)
                p.kv_mems_cpu = None
            if p.big_page_slot >= 0:
                self.att_state_manager.bounded_att_big_page_allocator.free([p.big_page_slot])
                p.big_page_slot = -1

    def _drain_and_abort_restore(self, tx: _InflightRestore) -> None:
        for rid in list(tx.waiter_req_ids):
            self._waiting_req_ids.pop(rid, None)
        tx.waiter_req_ids.clear()
        tx.waiter_started_at.clear()
        tx.waiter_target_end.clear()
        for page in tx.pages:
            if page.cpu_future is not None:
                try:
                    page.cpu_future.result()
                except Exception:
                    pass
                page.cpu_future = None
            if page.h2d_event is not None:
                page.h2d_event.synchronize()
                page.h2d_event = None
                page.cuda_submitted = False
            elif page.cuda_submitted and self.use_cuda and self._h2d_stream is not None:
                self._h2d_stream.synchronize()
                page.cuda_submitted = False
            if page.ring_slot is not None:
                self.store.release_ring_slot(page.ring_slot)
                page.ring_slot = None
            if page.slab_slot >= 0:
                self.store.unpin_read_slot(page.slab_slot)
                page.slab_slot = -1
            page.stage = "aborted"
        self._free_detached_restore_resources(tx)
        if tx.ancestor_node is not None:
            self.radix_cache.dec_node_ref_counter(tx.ancestor_node)
            tx.ancestor_node = None

    # ------------------------------------------------------------------
    # Proactive Zero-UAF Async Spill
    # ------------------------------------------------------------------

    def _copy_ring_to_slab(self, ring_slot: int, slab_slot: int) -> None:
        _copy_cpu_tensor(self.store.slab[slab_slot], self.store.ring_buffer[ring_slot])

    def _poll_spills(self) -> None:
        if not self._inflight_spills:
            return
        remaining: List[_InflightSpill] = []
        for sp in self._inflight_spills:
            if not sp.hbm_ref_released:
                if sp.d2h_event is not None:
                    if not sp.d2h_event.query():
                        remaining.append(sp)
                        continue
                    sp.d2h_event = None
                    sp.cuda_submitted = False
                elif sp.cuda_submitted and self.use_cuda and self._d2h_stream is not None:
                    if not self._d2h_stream.query():
                        remaining.append(sp)
                        continue
                    sp.cuda_submitted = False
                if sp.failed:
                    self.radix_cache.dec_node_ref_counter(sp.node)
                    sp.hbm_ref_released = True
                    self.store.finish_write_slot(sp.slab_slot, sp.generation, success=False)
                    self.store.release_ring_slot(sp.ring_slot)
                    self.spills_dropped += 1
                    continue
                # GPU KV D2H and prior overlap_stream bounded-state save are now complete!
                # Copy bounded checkpoint bytes on CPU WHILE STILL HOLDING the radix ref.
                bounded_ok = False
                try:
                    for spec in self.layout.bounded_specs:
                        src = spec.state.big_pages_pool.buffer[sp.node.big_page_buffer_idx]
                        dst = (
                            self.store.ring_buffer[sp.ring_slot, spec.byte_start : spec.byte_end]
                            .view(spec.dtype)
                            .view(spec.shape)
                        )
                        _copy_cpu_tensor(dst, src)
                    bounded_ok = True
                except Exception as exc:
                    logger.warning("HostPrefixL2 spill bounded copy failed: %s", exc)
                    sp.failed = True
                finally:
                    self.radix_cache.dec_node_ref_counter(sp.node)
                    sp.hbm_ref_released = True

                if not bounded_ok or sp.generation != self.store.generation:
                    self.store.finish_write_slot(sp.slab_slot, sp.generation, success=False)
                    self.store.release_ring_slot(sp.ring_slot)
                    self.spills_dropped += 1
                    continue
                try:
                    sp.cpu_future = self._executor.submit(self._copy_ring_to_slab, sp.ring_slot, sp.slab_slot)
                except Exception as exc:
                    logger.warning("HostPrefixL2 spill CPU submit failed: %s", exc)
                    sp.failed = True
                    self.store.finish_write_slot(sp.slab_slot, sp.generation, success=False)
                    self.store.release_ring_slot(sp.ring_slot)
                    self.spills_dropped += 1
                    continue
                remaining.append(sp)
            else:
                if sp.cpu_future is not None and not sp.cpu_future.done():
                    remaining.append(sp)
                    continue
                # A spill becomes readable ONLY after its ring->slab copy future succeeds!
                ok = False
                if not sp.failed and sp.cpu_future is not None:
                    try:
                        sp.cpu_future.result()
                        ok = True
                    except Exception as exc:
                        logger.warning("HostPrefixL2 spill CPU copy failed: %s", exc)
                        ok = False
                    sp.cpu_future = None
                self.store.finish_write_slot(sp.slab_slot, sp.generation, success=ok)
                self.store.release_ring_slot(sp.ring_slot)
                if ok and sp.generation == self.store.generation:
                    self.spills_completed += 1
                else:
                    self.spills_dropped += 1
        self._inflight_spills = remaining

    def _compute_spill_pinned_union_tokens(self, candidate_node) -> Tuple[int, int]:
        """Return ``(newly_pinned_by_candidate, total_spill_exclusive_union_tokens)``.

        Counts the exact union of ancestor nodes across all active spills (whose HBM ref is
        still held) plus ``candidate_node`` that are pinned *exclusively* by L2 spills (i.e.
        ``cur.ref_counter == active_spill_ref_count``), preventing shared-ancestor undercounting
        when an earlier parent spill finishes before a deeper child spill.
        """
        root = self.radix_cache.root_node
        spill_refs: Dict[int, int] = {}
        nodes_by_id: Dict[int, object] = {}

        for sp in self._inflight_spills:
            if sp.hbm_ref_released:
                continue
            cur = sp.node
            while cur is not None and cur is not root:
                nid = id(cur)
                spill_refs[nid] = spill_refs.get(nid, 0) + 1
                nodes_by_id[nid] = cur
                cur = cur.parent

        newly_pinned = 0
        cur = candidate_node
        while cur is not None and cur is not root:
            nid = id(cur)
            if cur.ref_counter == 0:
                newly_pinned += cur.node_value_len
            nodes_by_id[nid] = cur
            cur = cur.parent

        union_tokens = 0
        for nid, node_obj in nodes_by_id.items():
            # A node is pinned exclusively by L2 spills iff its current ref_counter equals the
            # number of active spills currently holding a ref on it (0 for candidate-only unref nodes).
            if node_obj.ref_counter == spill_refs.get(nid, 0):
                union_tokens += node_obj.node_value_len
        return newly_pinned, union_tokens

    def _maybe_launch_spills(self, g_infer_context) -> None:
        queue = getattr(self.radix_cache, "_l2_spill_candidates", None)
        if not queue:
            return
        free_frac = min(
            self.att_state_manager.full_att_allocator.can_use_mem_size / self._kv_capacity,
            self.att_state_manager.bounded_att_big_page_allocator.free_count / self._big_capacity,
        )
        if free_frac > self.config.spill_start_free_frac:
            return
        overlap_stream = g_infer_context.get_overlap_stream() if self.use_cuda else None
        # Bounded launches per step to avoid monopolizing staging slots.
        launches = 0
        for _ in range(self.config.max_spill_scan_per_step):
            if not queue or launches >= self.config.max_spills_per_step or not self.store.free_ring_slot_count:
                break
            node = queue.popleft()
            if node is not None:
                node._l2_pending = False
            if (
                node is None
                or node is self.radix_cache.root_node
                or node.parent is None
                or not node.is_big_page_node()
                or node.big_page_buffer_idx is None
            ):
                continue
            key = (int(node.page_hash), int(node.node_prefix_total_len))
            if self.store.contains_key(key):
                continue

            # Must-Fix #4 + #9: enforce exact union spill-pin cap across shared & disjoint paths + headroom.
            newly_pinned, union_spill_pinned = self._compute_spill_pinned_union_tokens(node)
            can_alloc = int(g_infer_context.get_can_alloc_token_num())
            if (
                union_spill_pinned > self.config.max_spill_pin_tokens
                or (can_alloc - newly_pinned) < self.config.spill_headroom_tokens
            ):
                self.spills_dropped += 1
                continue

            ring_slot = self.store.acquire_ring_slot()
            if ring_slot is None:
                self.spills_dropped += 1
                break
            reserved = self.store.reserve_write_slot(key)
            if reserved is None:
                self.store.release_ring_slot(ring_slot)
                self.spills_dropped += 1
                continue
            slab_slot, gen = reserved

            # Pin HBM node & register spill ownership BEFORE any fallible transfer submission!
            self.radix_cache.add_node_ref_counter(node)
            sp = _InflightSpill(
                node=node,
                key=key,
                slab_slot=slab_slot,
                ring_slot=ring_slot,
                generation=gen,
                d2h_event=None,
                newly_pinned_tokens=newly_pinned,
            )
            self._inflight_spills.append(sp)
            launches += 1

            try:
                if self.use_cuda and self._d2h_stream is not None:
                    cur_stream = torch.cuda.current_stream()
                    with torch.cuda.stream(self._d2h_stream):
                        self._d2h_stream.wait_stream(cur_stream)
                        if overlap_stream is not None and overlap_stream != cur_stream:
                            self._d2h_stream.wait_stream(overlap_stream)
                        sp.cuda_submitted = True
                        tok_idx = self._stage_indices(ring_slot, node.token_mem_index_value)
                        for state, layout in self.layout.full_layouts:
                            state.write_to_cpu(
                                token_indices=tok_idx,
                                cpu_page_buffers=self.store.ring_buffer,
                                cpu_page_indices=[ring_slot],
                                layout=layout,
                            )
                        d2h_event = torch.cuda.Event()
                        d2h_event.record(self._d2h_stream)
                        sp.d2h_event = d2h_event
                else:
                    for state, layout in self.layout.full_layouts:
                        state.write_to_cpu(
                            token_indices=node.token_mem_index_value,
                            cpu_page_buffers=self.store.ring_buffer,
                            cpu_page_indices=[ring_slot],
                            layout=layout,
                        )
            except Exception as exc:
                logger.warning("HostPrefixL2 spill D2H submit failed: %s", exc)
                sp.failed = True
                fenced_async = False
                if sp.cuda_submitted and self._d2h_stream is not None:
                    # Keep ownership until the event or transfer stream reports completion.
                    try:
                        d2h_event = torch.cuda.Event()
                        d2h_event.record(self._d2h_stream)
                        sp.d2h_event = d2h_event
                        fenced_async = True
                    except Exception:
                        sp.d2h_event = None
                        fenced_async = True
                if not fenced_async:
                    self._inflight_spills.pop()
                    self.radix_cache.dec_node_ref_counter(node)
                    sp.hbm_ref_released = True
                    self.store.finish_write_slot(slab_slot, gen, success=False)
                    self.store.release_ring_slot(ring_slot)
                    self.spills_dropped += 1
