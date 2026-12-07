"""Hash-128 to striped 4 KiB LBA extent allocator for MFlashKV IoLink SSD pools.

Maps fixed-size LightLLM KV cache pages (e.g. DeepSeek-V4.1-Flash 8,192-token pages =
14,745,600 bytes = 3,600 x 4 KiB NVMe blocks) across N remote NVMe SSD IoLinks with:
- Exact 4 KiB block alignment (zero-padding tail if page_bytes is not a 4 KiB multiple)
- Zero external fragmentation via fixed-stride slab slots per IoLink
- Balanced multi-SSD striping (single contiguous extent per link by default, or
  configurable stripe_blocks chunking) with slot-rotated remainder balancing
- Thread-safe O(1) Hash-128 lookup, LRU eviction, refcounting, and two-phase
  in-flight write commit/abort semantics
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

BLOCK_BYTES: int = 4096


def align_up_4k(num_bytes: int) -> int:
    """Round byte length up to the nearest 4 KiB NVMe block boundary."""
    if num_bytes <= 0:
        raise ValueError(f"num_bytes must be positive, got {num_bytes}")
    return ((num_bytes + BLOCK_BYTES - 1) // BLOCK_BYTES) * BLOCK_BYTES


def blocks_for_bytes(num_bytes: int) -> int:
    """Return exact number of 4 KiB blocks required to store num_bytes."""
    return align_up_4k(num_bytes) // BLOCK_BYTES


class ExtentState(IntEnum):
    WRITING = 0
    READY = 1


@dataclass(frozen=True)
class LinkSlice:
    """Contiguous LBA range on a single IoLink belonging to one KV page.

    Within the target IoLink, blocks [start_lba, start_lba + block_count) are
    contiguous (sequential NVMe access). ``page_runs`` lists one or more
    ``(page_block_offset, run_blocks)`` tuples mapping those contiguous link LBAs
    back to 4 KiB block offsets within the LightLLM KV page buffer.
    """

    link_id: int
    start_lba: int
    block_count: int
    page_runs: Tuple[Tuple[int, int], ...]

    @property
    def is_single_contiguous_run(self) -> bool:
        return len(self.page_runs) == 1


@dataclass
class PageExtent:
    """Metadata for a single cached KV page striped across MFlashKV IoLinks."""

    hash_key: int
    slot_id: int
    page_bytes: int
    aligned_bytes: int
    blocks_per_page: int
    slices: Tuple[LinkSlice, ...]
    state: ExtentState = ExtentState.WRITING
    ref_count: int = 0
    access_count: int = 0

    def total_blocks(self) -> int:
        return sum(s.block_count for s in self.slices)


@dataclass
class AllocatorStats:
    capacity_pages: int
    used_pages: int
    ready_pages: int
    writing_pages: int
    pinned_pages: int
    free_slots: int
    num_links: int
    blocks_per_page: int
    slot_stride_blocks: int
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    writes_committed: int = 0
    writes_aborted: int = 0
    per_link_allocated_blocks: List[int] = field(default_factory=list)


class StripedLBAAllocator:
    """Thread-safe Hash-128 -> striped LBA slab allocator across N MFlashKV IoLinks."""

    def __init__(
        self,
        page_bytes: int,
        num_links: int,
        link_block_counts: Sequence[int],
        *,
        stripe_blocks: Optional[int] = None,
        max_pages: Optional[int] = None,
        link_base_lbas: Optional[Sequence[int]] = None,
    ) -> None:
        if page_bytes <= 0:
            raise ValueError(f"page_bytes must be positive, got {page_bytes}")
        if num_links <= 0:
            raise ValueError(f"num_links must be positive, got {num_links}")
        if len(link_block_counts) != num_links:
            raise ValueError(f"link_block_counts length ({len(link_block_counts)}) must match num_links ({num_links})")
        if stripe_blocks is not None and stripe_blocks <= 0:
            raise ValueError(f"stripe_blocks must be positive or None, got {stripe_blocks}")

        self.page_bytes: int = int(page_bytes)
        self.aligned_bytes: int = align_up_4k(self.page_bytes)
        self.padding_bytes: int = self.aligned_bytes - self.page_bytes
        self.blocks_per_page: int = self.aligned_bytes // BLOCK_BYTES
        self.num_links: int = int(num_links)
        self.stripe_blocks: Optional[int] = int(stripe_blocks) if stripe_blocks is not None else None
        self.link_block_counts: Tuple[int, ...] = tuple(int(c) for c in link_block_counts)
        if any(c <= 0 for c in self.link_block_counts):
            raise ValueError(f"All link_block_counts must be positive, got {self.link_block_counts}")

        if link_base_lbas is None:
            self.link_base_lbas: Tuple[int, ...] = tuple(0 for _ in range(num_links))
        else:
            if len(link_base_lbas) != num_links:
                raise ValueError("link_base_lbas length must match num_links")
            self.link_base_lbas = tuple(int(b) for b in link_base_lbas)

        # Maximum blocks any single link can receive for one page.
        self.slot_stride_blocks: int = self._compute_slot_stride()
        max_by_storage = min(c // self.slot_stride_blocks for c in self.link_block_counts)
        if max_by_storage <= 0:
            raise ValueError(
                f"Insufficient link capacity: min link_block_counts={min(self.link_block_counts)}, "
                f"need at least slot_stride_blocks={self.slot_stride_blocks} for 1 page "
                f"({self.blocks_per_page} blocks across {self.num_links} links)"
            )
        if max_pages is not None:
            if max_pages <= 0:
                raise ValueError(f"max_pages must be positive, got {max_pages}")
            self.capacity_pages: int = min(max_by_storage, int(max_pages))
        else:
            self.capacity_pages = max_by_storage

        self._lock = threading.RLock()
        # OrderedDict preserves LRU order: oldest at front (popitem(last=False)), MRU at back.
        self._entries: "OrderedDict[int, PageExtent]" = OrderedDict()
        # Free slot IDs stored as a stack (lowest slot IDs allocated first).
        self._free_slots: List[int] = list(range(self.capacity_pages - 1, -1, -1))
        # Precomputed per-link block totals currently allocated.
        self._per_link_blocks: List[int] = [0] * self.num_links

        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._writes_committed: int = 0
        self._writes_aborted: int = 0

    def _compute_slot_stride(self) -> int:
        """Upper bound on 4 KiB blocks placed on any single link for a single page."""
        if self.stripe_blocks is None:
            return math.ceil(self.blocks_per_page / self.num_links)
        # Round-robin chunks of stripe_blocks across num_links.
        num_chunks = math.ceil(self.blocks_per_page / self.stripe_blocks)
        max_chunks_per_link = math.ceil(num_chunks / self.num_links)
        return max_chunks_per_link * self.stripe_blocks

    def _build_slices_for_slot(self, slot_id: int) -> Tuple[LinkSlice, ...]:
        """Compute deterministic, 4 KiB aligned striped LinkSlices for a slab slot.

        Slot rotation (``start_link = slot_id % num_links``) ensures that when
        ``blocks_per_page % num_links != 0``, remainder blocks distribute evenly
        across all links as pages are allocated.
        """
        start_link = slot_id % self.num_links
        runs_per_link: List[List[Tuple[int, int]]] = [[] for _ in range(self.num_links)]

        if self.stripe_blocks is None:
            # Balanced single contiguous run per link.
            base_blocks, rem = divmod(self.blocks_per_page, self.num_links)
            page_blk = 0
            for i in range(self.num_links):
                link_id = (start_link + i) % self.num_links
                cnt = base_blocks + (1 if i < rem else 0)
                if cnt > 0:
                    runs_per_link[link_id].append((page_blk, cnt))
                    page_blk += cnt
        else:
            # Fine-grained round-robin striping in units of stripe_blocks.
            page_blk = 0
            chunk_idx = 0
            while page_blk < self.blocks_per_page:
                cnt = min(self.stripe_blocks, self.blocks_per_page - page_blk)
                link_id = (start_link + chunk_idx) % self.num_links
                runs_per_link[link_id].append((page_blk, cnt))
                page_blk += cnt
                chunk_idx += 1

        slices: List[LinkSlice] = []
        for link_id in range(self.num_links):
            runs = runs_per_link[link_id]
            if not runs:
                continue
            total_cnt = sum(r[1] for r in runs)
            assert (
                total_cnt <= self.slot_stride_blocks
            ), f"link {link_id} block_count {total_cnt} > slot_stride_blocks {self.slot_stride_blocks}"
            start_lba = self.link_base_lbas[link_id] + slot_id * self.slot_stride_blocks
            end_lba = start_lba + total_cnt
            assert end_lba <= self.link_base_lbas[link_id] + self.link_block_counts[link_id], (
                f"link {link_id} LBA range [{start_lba}, {end_lba}) exceeds link capacity "
                f"{self.link_base_lbas[link_id] + self.link_block_counts[link_id]}"
            )
            slices.append(
                LinkSlice(
                    link_id=link_id,
                    start_lba=start_lba,
                    block_count=total_cnt,
                    page_runs=tuple(runs),
                )
            )
        return tuple(slices)

    def _record_slices(self, slices: Tuple[LinkSlice, ...], sign: int) -> None:
        for s in slices:
            self._per_link_blocks[s.link_id] += sign * s.block_count

    def _evict_one_lru_locked(self) -> Optional[int]:
        """Evict the least-recently-used unpinned READY page and return its slot_id."""
        victim_key: Optional[int] = None
        for key, ext in self._entries.items():
            if ext.state == ExtentState.READY and ext.ref_count == 0:
                victim_key = key
                break
        if victim_key is None:
            return None
        victim = self._entries.pop(victim_key)
        self._record_slices(victim.slices, -1)
        self._evictions += 1
        return victim.slot_id

    def query(self, hash_keys: Sequence[int]) -> List[bool]:
        """Check whether each Hash-128 key is present and READY (non-mutating)."""
        with self._lock:
            result: List[bool] = []
            for h in hash_keys:
                ext = self._entries.get(int(h))
                result.append(ext is not None and ext.state == ExtentState.READY)
            return result

    def contains_ready(self, hash_key: int) -> bool:
        with self._lock:
            ext = self._entries.get(int(hash_key))
            return ext is not None and ext.state == ExtentState.READY

    def acquire_read(self, hash_key: int) -> Optional[PageExtent]:
        """Pin a READY page for reading (increments ref_count and marks MRU).

        Caller MUST call ``release(hash_key)`` once the read finishes or fails.
        """
        key = int(hash_key)
        with self._lock:
            ext = self._entries.get(key)
            if ext is None or ext.state != ExtentState.READY:
                self._misses += 1
                return None
            ext.ref_count += 1
            ext.access_count += 1
            self._entries.move_to_end(key, last=True)
            self._hits += 1
            return ext

    def acquire_read_batch(self, hash_keys: Sequence[int]) -> Tuple[List[Optional[PageExtent]], bool]:
        """Atomically pin a batch of READY pages for reading.

        Returns ``(extents, all_hit)``. Each non-None extent has its ref_count incremented
        and must later be released via ``release_batch``.
        """
        extents: List[Optional[PageExtent]] = []
        all_hit = True
        with self._lock:
            for h in hash_keys:
                key = int(h)
                ext = self._entries.get(key)
                if ext is None or ext.state != ExtentState.READY:
                    self._misses += 1
                    extents.append(None)
                    all_hit = False
                else:
                    ext.ref_count += 1
                    ext.access_count += 1
                    self._entries.move_to_end(key, last=True)
                    self._hits += 1
                    extents.append(ext)
        return extents, all_hit

    def allocate_write(self, hash_key: int) -> Tuple[Optional[PageExtent], bool]:
        """Allocate and pin a slab slot for writing ``hash_key``.

        Returns ``(extent, already_exists)``:
        - If ``hash_key`` is already READY or currently WRITING, returns
          ``(existing_extent, True)`` without modifying ref_count.
        - Otherwise allocates a free (or LRU-evicted) slot in WRITING state with
          ``ref_count = 1`` and returns ``(new_extent, False)``. Caller MUST call
          either ``commit_write(hash_key)`` or ``abort_write(hash_key)``.
        - If all slots are pinned/busy and none can be evicted, returns ``(None, False)``.
        """
        key = int(hash_key)
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                if existing.state == ExtentState.READY:
                    self._entries.move_to_end(key, last=True)
                return existing, True

            if self._free_slots:
                slot_id = self._free_slots.pop()
            else:
                evicted_slot = self._evict_one_lru_locked()
                if evicted_slot is None:
                    return None, False
                slot_id = evicted_slot

            slices = self._build_slices_for_slot(slot_id)
            ext = PageExtent(
                hash_key=key,
                slot_id=slot_id,
                page_bytes=self.page_bytes,
                aligned_bytes=self.aligned_bytes,
                blocks_per_page=self.blocks_per_page,
                slices=slices,
                state=ExtentState.WRITING,
                ref_count=1,
            )
            self._entries[key] = ext
            self._record_slices(slices, +1)
            return ext, False

    def commit_write(self, hash_key: int) -> bool:
        """Transition a WRITING extent to READY and release the writer pin."""
        key = int(hash_key)
        with self._lock:
            ext = self._entries.get(key)
            if ext is None or ext.state != ExtentState.WRITING:
                return False
            ext.state = ExtentState.READY
            if ext.ref_count > 0:
                ext.ref_count -= 1
            self._entries.move_to_end(key, last=True)
            self._writes_committed += 1
            return True

    def abort_write(self, hash_key: int) -> bool:
        """Discard a failed/aborted WRITING extent and return its slab slot to the free list."""
        key = int(hash_key)
        with self._lock:
            ext = self._entries.get(key)
            if ext is None or ext.state != ExtentState.WRITING:
                return False
            self._entries.pop(key)
            self._record_slices(ext.slices, -1)
            self._free_slots.append(ext.slot_id)
            self._writes_aborted += 1
            return True

    def release(self, hash_key: int) -> None:
        """Decrement ref_count for a previously acquired read extent."""
        key = int(hash_key)
        with self._lock:
            ext = self._entries.get(key)
            if ext is None:
                return
            if ext.ref_count <= 0:
                raise RuntimeError(f"Refcount underflow for hash_key={key}")
            ext.ref_count -= 1

    def release_batch(self, extents: Sequence[Optional[PageExtent]]) -> None:
        with self._lock:
            for ext in extents:
                if ext is None:
                    continue
                cur = self._entries.get(ext.hash_key)
                if cur is ext:
                    if cur.ref_count <= 0:
                        raise RuntimeError(f"Refcount underflow for hash_key={ext.hash_key}")
                    cur.ref_count -= 1

    def remove(self, hash_key: int) -> bool:
        """Explicitly remove an unpinned READY entry and recycle its slot."""
        key = int(hash_key)
        with self._lock:
            ext = self._entries.get(key)
            if ext is None or ext.ref_count > 0:
                return False
            self._entries.pop(key)
            self._record_slices(ext.slices, -1)
            self._free_slots.append(ext.slot_id)
            return True

    def snapshot_metadata(self) -> Dict[str, object]:
        """Serialize READY extent mappings so file-backed loopback/persistent pools can reload."""
        with self._lock:
            entries = []
            for key, ext in self._entries.items():
                if ext.state == ExtentState.READY:
                    entries.append({"hash_key": str(key), "slot_id": ext.slot_id})
            return {
                "page_bytes": self.page_bytes,
                "num_links": self.num_links,
                "stripe_blocks": self.stripe_blocks,
                "slot_stride_blocks": self.slot_stride_blocks,
                "capacity_pages": self.capacity_pages,
                "entries": entries,
            }

    def restore_metadata(self, meta: Dict[str, object]) -> int:
        """Restore READY extent mappings from a prior snapshot (matching geometry only)."""
        if (
            meta.get("page_bytes") != self.page_bytes
            or meta.get("num_links") != self.num_links
            or meta.get("stripe_blocks") != self.stripe_blocks
            or meta.get("slot_stride_blocks") != self.slot_stride_blocks
        ):
            return 0
        raw_entries = meta.get("entries", [])
        if not isinstance(raw_entries, list):
            return 0
        with self._lock:
            if self._entries:
                raise RuntimeError("Cannot restore_metadata into a non-empty allocator")
            used_slots = set()
            restored = 0
            for item in raw_entries:
                slot_id = int(item["slot_id"])
                hash_key = int(item["hash_key"])
                if slot_id < 0 or slot_id >= self.capacity_pages or slot_id in used_slots:
                    continue
                used_slots.add(slot_id)
                slices = self._build_slices_for_slot(slot_id)
                ext = PageExtent(
                    hash_key=hash_key,
                    slot_id=slot_id,
                    page_bytes=self.page_bytes,
                    aligned_bytes=self.aligned_bytes,
                    blocks_per_page=self.blocks_per_page,
                    slices=slices,
                    state=ExtentState.READY,
                    ref_count=0,
                )
                self._entries[hash_key] = ext
                self._record_slices(slices, +1)
                restored += 1
            self._free_slots = [s for s in range(self.capacity_pages - 1, -1, -1) if s not in used_slots]
            return restored

    def stats(self) -> AllocatorStats:
        with self._lock:
            ready = sum(1 for e in self._entries.values() if e.state == ExtentState.READY)
            writing = len(self._entries) - ready
            pinned = sum(1 for e in self._entries.values() if e.ref_count > 0)
            return AllocatorStats(
                capacity_pages=self.capacity_pages,
                used_pages=len(self._entries),
                ready_pages=ready,
                writing_pages=writing,
                pinned_pages=pinned,
                free_slots=len(self._free_slots),
                num_links=self.num_links,
                blocks_per_page=self.blocks_per_page,
                slot_stride_blocks=self.slot_stride_blocks,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                writes_committed=self._writes_committed,
                writes_aborted=self._writes_aborted,
                per_link_allocated_blocks=list(self._per_link_blocks),
            )
