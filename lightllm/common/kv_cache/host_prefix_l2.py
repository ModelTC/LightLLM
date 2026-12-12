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
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field, replace
import fcntl
import hashlib
from math import prod
import mmap
import os
import secrets
import struct
import threading
import time
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import warnings
import weakref

import numpy as np
from sortedcontainers import SortedDict
import torch

from lightllm.common.attention_state.types import StateTransferLayout
from lightllm.server.router.model_infer.infer_batch import get_req_hybrid_block_hashs
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_MADV_HUGEPAGE = 14
_U64_MASK = 0xFFFFFFFFFFFFFFFF

HOST_PREFIX_L2_NODE_SHARED_ENV = "LIGHTLLM_HOST_PREFIX_L2_NODE_SHARED"
HOST_PREFIX_L2_NODE_BUDGET_GB_ENV = "LIGHTLLM_HOST_PREFIX_L2_NODE_BUDGET_GB"
HOST_PREFIX_L2_NODE_SHARED_EAGER_SPILL_ENV = "LIGHTLLM_HOST_PREFIX_L2_NODE_SHARED_EAGER_SPILL"

# Node-shared inter-process SHM metadata layout constants.
_NODE_SHARED_MAGIC = 0x4C4C4D4C32534831  # "LLML2SH1"
_NODE_SHARED_VERSION = 2
_NODE_SHARED_MAX_RANKS = 64
_NODE_SHARED_EVICT_WINDOW = 128

_HDR_MAGIC = 0
_HDR_VERSION = 1
_HDR_NUM_PAGES = 2
_HDR_PAGE_BYTES = 3
_HDR_HT_CAP = 4
_HDR_NUM_RANKS = 5
_HDR_HOT_MAX_PAGES = 6
_HDR_LAYOUT_FP = 7
_HDR_GENERATION = 8
_HDR_READY_COUNT = 9
_HDR_WRITING_COUNT = 10
_HDR_FREE_HEAD = 11
_HDR_FREE_COUNT = 12
_HDR_COLD_HEAD = 13
_HDR_COLD_TAIL = 14
_HDR_COLD_COUNT = 15
_HDR_HOT_HEAD = 16
_HDR_HOT_TAIL = 17
_HDR_HOT_COUNT = 18
_HDR_TX_IN_PROGRESS = 19
_HDR_EVICTIONS_TOTAL = 20
_HDR_DEDUP_SKIPS_TOTAL = 21
_HDR_CROSS_RANK_HITS_TOTAL = 22
_HDR_SAME_RANK_HITS_TOTAL = 23
_HDR_SPILLS_COMPLETED_TOTAL = 24
_HDR_DEAD_RANK_RECLAIMS_TOTAL = 25
_HDR_FOREIGN_DEDUP_SKIPS_TOTAL = 26
_HDR_SAME_RANK_DEDUP_SKIPS_TOTAL = 27
_HDR_LEN = 64

# Status beacon + lock-free 256 KiB Bloom filter for router <-> infer-worker readiness & residency checks (F2).
_STATUS_BEACON_MAGIC = 0x4C4C4D4C32535431  # "LLML2ST1"
_STATUS_BEACON_HEADER_BYTES = 64
_STATUS_BLOOM_WORDS = 32768  # 32768 * 8 = 256 KiB = 2,097,152 bits (~0.0013% FP at 16,694 pages)
_STATUS_BLOOM_BITS = _STATUS_BLOOM_WORDS * 64
_STATUS_BLOOM_BIT_MASK = _STATUS_BLOOM_BITS - 1
_STATUS_BLOOM_REBUILD_EVICT_INTERVAL = 256
_STATUS_BEACON_BYTES = _STATUS_BEACON_HEADER_BYTES + _STATUS_BLOOM_WORDS * 8
_STAT_MAGIC = 0
_STAT_ACTIVE = 1
_STAT_READY_PAGES = 2
_STAT_GENERATION = 3
_STAT_CAPACITY = 4
_STAT_LEADER_PID = 5
_STAT_BIG_PAGE_TOKENS = 6
_STAT_INCARNATION = 7


def _status_bloom_bit_positions(h_lo: int, h_hi: int, pe: int) -> Tuple[int, int, int]:
    """Return 3 independent 21-bit positions in the status beacon Bloom filter for ``(h_lo, h_hi, pe)``."""
    x = (
        int(h_lo)
        ^ ((int(h_hi) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        ^ ((int(pe) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
    ) & 0xFFFFFFFFFFFFFFFF
    z1 = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z1 = ((z1 ^ (z1 >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z1 ^= z1 >> 31
    z2 = (((z1 + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) ^ (z1 >> 29))
    z2 = (z2 * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z2 ^= z2 >> 31
    return (
        int(z1 & _STATUS_BLOOM_BIT_MASK),
        int((z1 >> 21) & _STATUS_BLOOM_BIT_MASK),
        int(z2 & _STATUS_BLOOM_BIT_MASK),
    )

_SLOT_EMPTY = 0
_SLOT_WRITING = 1
_SLOT_READY = 2

_TIER_NONE = 0
_TIER_COLD = 1
_TIER_HOT = 2


def _read_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be boolean (0/1/true/false), got {raw!r}")


def is_node_shared_host_l2_enabled() -> bool:
    """Return True when both HostPrefixL2 and opt-in Node-Shared DP mode are enabled in env."""
    return (
        os.getenv("LIGHTLLM_ENABLE_HOST_PREFIX_L2", "0").strip() == "1"
        and os.getenv(HOST_PREFIX_L2_NODE_SHARED_ENV, "0").strip() == "1"
    )


def _align64(val: int) -> int:
    return (int(val) + 63) & ~63


def _key_to_u64_triple(key: Tuple[int, int]) -> Tuple[int, int, int]:
    page_hash, prefix_end = key
    h = int(page_hash)
    return h & _U64_MASK, (h >> 64) & _U64_MASK, int(prefix_end) & _U64_MASK


def _key_hash64(hash_lo: int, hash_hi: int, prefix_end: int) -> int:
    x = (
        int(hash_lo)
        ^ ((int(hash_hi) * 0x9E3779B97F4A7C15) & _U64_MASK)
        ^ ((int(prefix_end) * 0xBF58476D1CE4E5B9) & _U64_MASK)
    ) & _U64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (x ^ (x >> 31)) & _U64_MASK


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    # Treat unreaped zombie/dead processes on Linux as dead for crash reclamation.
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="ascii", errors="ignore") as f:
            stat_txt = f.read()
        rparen = stat_txt.rfind(")")
        if rparen >= 0 and rparen + 2 < len(stat_txt):
            state_ch = stat_txt[rparen + 2]
            if state_ch in ("Z", "X", "x"):
                return False
    except FileNotFoundError:
        return False
    except OSError:
        pass
    return True

# CP-safe lockstep collective frame protocol (fixed int64[64] payload).
_CP_FRAME_LEN = 64
_CP_HEADER_LEN = 8
_CP_PAYLOAD_LEN = _CP_FRAME_LEN - _CP_HEADER_LEN  # 56 int64s
_CP_PROTO_VERSION = 1
_CP_PHASE_PROGRESS = 1
_CP_PHASE_ADMIT = 2

_OP_END = 0
_OP_SPILL_RELEASE = 1
_OP_SPILL_SCAN = 2
_OP_DROP_WAITER = 3
_OP_JOIN = 4
_OP_START = 5
_OP_START_CONT = 6


def _hash_to_i64_pair(h: int) -> Tuple[int, int]:
    """Encode an arbitrary 128-bit page hash into two signed int64 bit-patterns."""
    lo = ctypes.c_int64(int(h) & 0xFFFFFFFFFFFFFFFF).value
    hi = ctypes.c_int64((int(h) >> 64) & 0xFFFFFFFFFFFFFFFF).value
    return lo, hi


def _i64_pair_to_hash(lo: int, hi: int) -> int:
    """Decode two signed int64 bit-patterns back into a 128-bit unsigned int hash."""
    return (int(lo) & 0xFFFFFFFFFFFFFFFF) | ((int(hi) & 0xFFFFFFFFFFFFFFFF) << 64)


def _get_shm_free_bytes(path: str = "/dev/shm") -> Optional[int]:
    try:
        st = os.statvfs(path)
        return int(st.f_bavail) * int(st.f_frsize)
    except OSError:
        return None


def _resolve_l2_shm_dir() -> str:
    shm_dir = os.getenv("LIGHTLLM_HOST_PREFIX_L2_SHM_DIR", "/dev/shm").strip() or "/dev/shm"
    if os.path.isdir(shm_dir) and os.access(shm_dir, os.W_OK):
        return shm_dir
    return "/tmp"


def _finalize_shared_slab(res: Dict[str, Any]) -> None:
    mm = res.get("mm")
    res["mm"] = None
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass
    fd = res.get("fd")
    res["fd"] = None
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


class _SharedShmSlab:
    """Single shared Host-DRAM slab per CP group (RW on leader, RO on followers).

    Uses an unlink-before-allocate handshake:
    1. Leader creates an exclusive zero-length file in ``shm_dir`` and broadcasts ``(st_dev, st_ino)``.
    2. Followers open ``O_RDONLY`` and verify ``(st_dev, st_ino)``.
    3. After all peers confirm open, leader unlinks the named path BEFORE sizing/mapping so even
       ``SIGKILL`` leaks 0 bytes in ``/dev/shm``.
    4. Leader sizes the unlinked fd (lazy ``ftruncate`` by default, optional ``posix_fallocate``),
       then all ranks ``mmap`` (RW on leader, RO on peers) and vote on success.
    """

    def __init__(
        self,
        *,
        fd: int,
        mm: mmap.mmap,
        tensor: torch.Tensor,
        num_pages: int,
        page_bytes: int,
        is_leader: bool,
    ) -> None:
        self._res: Dict[str, Any] = {"fd": fd, "mm": mm}
        self._finalizer = weakref.finalize(self, _finalize_shared_slab, self._res)
        self.tensor: Optional[torch.Tensor] = tensor
        self.num_pages = int(num_pages)
        self.page_bytes = int(page_bytes)
        self.is_leader = bool(is_leader)

    def close(self) -> None:
        # Release tensor buffer view before closing mmap to avoid BufferError.
        self.tensor = None
        if self._finalizer.alive:
            self._finalizer()

    @classmethod
    def create_collective(
        cls,
        *,
        cp_collective,
        cp_rank: int,
        dp_rank_in_node: int,
        dp_size_in_node: int,
        num_pages: int,
        page_bytes: int,
        config: "HostPrefixL2Config",
        service_name: str,
        nonce: int,
        shm_dir: Optional[str] = None,
    ) -> Optional["_SharedShmSlab"]:
        is_leader = int(cp_rank) == 0
        total_bytes = int(num_pages) * int(page_bytes)
        resolved_dir = shm_dir or _resolve_l2_shm_dir()
        safe_service = service_name.replace("/", "_")
        path = os.path.join(resolved_dir, f"{safe_service}_lightllm_l2_slab_dp{dp_rank_in_node}_{nonce}")

        fd: Optional[int] = None
        mm: Optional[mmap.mmap] = None
        tensor: Optional[torch.Tensor] = None
        slab: Optional["_SharedShmSlab"] = None
        create_meta = np.zeros(3, dtype=np.int64)
        created_file = False
        unlinked = False
        try:
            if is_leader:
                headroom = 0 if config.max_pages_override > 0 else 4 * 1024 * 1024 * 1024
                required_node_bytes = max(1, int(dp_size_in_node)) * total_bytes + headroom
                free_bytes = _get_shm_free_bytes(resolved_dir)
                if free_bytes is not None and free_bytes < required_node_bytes:
                    logger.warning(
                        "HostPrefixL2 CP shared slab skipped: %s free %.2f GiB < required %.2f GiB "
                        "(dp_size_in_node=%d, slab=%.2f GiB, headroom=%.2f GiB)",
                        resolved_dir,
                        free_bytes / (1024**3),
                        required_node_bytes / (1024**3),
                        dp_size_in_node,
                        total_bytes / (1024**3),
                        headroom / (1024**3),
                    )
                else:
                    try:
                        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                        created_file = True
                        st = os.fstat(fd)
                        create_meta[0] = 1
                        create_meta[1] = int(st.st_dev)
                        create_meta[2] = int(st.st_ino)
                    except OSError as exc:
                        logger.warning("HostPrefixL2 CP shared slab create failed (%s): %s", path, exc)
                        if fd is not None:
                            try:
                                os.close(fd)
                            except OSError:
                                pass
                            fd = None

            cp_collective.broadcast_int64(create_meta, src=0, out=create_meta)
            if int(create_meta[0]) != 1:
                return None

            local_open_ok = 1 if is_leader else 0
            if not is_leader:
                try:
                    fd = os.open(path, os.O_RDONLY)
                    st = os.fstat(fd)
                    if int(st.st_dev) == int(create_meta[1]) and int(st.st_ino) == int(create_meta[2]):
                        local_open_ok = 1
                    else:
                        logger.warning("HostPrefixL2 CP shared slab inode mismatch on rank %d", cp_rank)
                except OSError as exc:
                    logger.warning("HostPrefixL2 CP shared slab peer open failed (%s): %s", path, exc)

            open_ok = int(cp_collective.all_reduce_int64([local_open_ok], op="min")[0])
            # Unlink the zero-length rendezvous path immediately BEFORE sizing/allocating bytes.
            unlink_ok = True
            if is_leader:
                try:
                    os.unlink(path)
                    unlinked = True
                except FileNotFoundError:
                    unlinked = True
                except OSError as exc:
                    unlink_ok = False
                    logger.warning("HostPrefixL2 CP shared slab unlink failed (%s): %s", path, exc)

            if open_ok != 1:
                return None

            size_ok = np.zeros(1, dtype=np.int64)
            if is_leader and fd is not None and unlink_ok:
                try:
                    os.ftruncate(fd, total_bytes)
                    if os.getenv("LIGHTLLM_HOST_PREFIX_L2_PREALLOC", "0").strip() == "1" and hasattr(
                        os, "posix_fallocate"
                    ):
                        os.posix_fallocate(fd, 0, total_bytes)
                    size_ok[0] = 1
                except OSError as exc:
                    logger.warning(
                        "HostPrefixL2 CP shared slab sizing failed (%.2f GiB): %s", total_bytes / (1024**3), exc
                    )
            cp_collective.broadcast_int64(size_ok, src=0, out=size_ok)
            if int(size_ok[0]) != 1:
                return None

            local_map_ok = 0
            try:
                prot = (mmap.PROT_READ | mmap.PROT_WRITE) if is_leader else mmap.PROT_READ
                mm = mmap.mmap(fd, total_bytes, flags=mmap.MAP_SHARED, prot=prot)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    tensor = torch.frombuffer(mm, dtype=torch.uint8).view(num_pages, page_bytes)
                if is_leader and config.advise_hugepage:
                    _try_advise_hugepage(tensor)
                local_map_ok = 1
            except Exception as exc:
                logger.warning("HostPrefixL2 CP shared slab mmap failed on rank %d: %s", cp_rank, exc)

            map_ok = int(cp_collective.all_reduce_int64([local_map_ok], op="min")[0])
            if map_ok != 1 or tensor is None or mm is None or fd is None:
                return None

            slab = cls(
                fd=fd,
                mm=mm,
                tensor=tensor,
                num_pages=num_pages,
                page_bytes=page_bytes,
                is_leader=is_leader,
            )
            return slab
        finally:
            if slab is None:
                tensor = None
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
                    mm = None
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    fd = None
                if is_leader and created_file and not unlinked:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass


class _GlooNodeCollectiveAdapter:
    """Init-only adapter over ``node_gloo_group`` matching ``ShmNodeCollective`` int64 ops."""

    def __init__(self, group, *, node_rank: int, node_world_size: int) -> None:
        import torch.distributed as dist

        self._dist = dist
        self._group = group
        if hasattr(dist, "get_global_rank"):
            self._root_global_rank = int(dist.get_global_rank(group, 0))
        else:
            self._root_global_rank = int(node_rank) * int(node_world_size)

    def all_reduce_int64(self, values, op: str = "min", out: Optional[np.ndarray] = None) -> np.ndarray:
        dist = self._dist
        if op == "min":
            red_op = dist.ReduceOp.MIN
        elif op == "max":
            red_op = dist.ReduceOp.MAX
        elif op == "sum":
            red_op = dist.ReduceOp.SUM
        else:
            raise ValueError(f"Unsupported Gloo node collective op: {op!r}")
        arr = np.asarray(values, dtype=np.int64)
        tensor = torch.tensor(arr, dtype=torch.int64, device="cpu")
        dist.all_reduce(tensor, op=red_op, group=self._group)
        res = tensor.numpy()
        if out is not None:
            np.copyto(out, res)
            return out
        return res.copy()

    def broadcast_int64(self, values, src: int = 0, out: Optional[np.ndarray] = None) -> np.ndarray:
        if int(src) != 0:
            raise ValueError(f"_GlooNodeCollectiveAdapter only supports src=0, got {src}")
        dist = self._dist
        arr = np.asarray(values, dtype=np.int64)
        tensor = torch.tensor(arr, dtype=torch.int64, device="cpu")
        dist.broadcast(tensor, src=self._root_global_rank, group=self._group)
        res = tensor.numpy()
        if out is not None:
            np.copyto(out, res)
            return out
        return res.copy()


def _compute_node_shared_meta_layout(num_pages: int, num_ranks: int) -> Tuple[int, Dict[str, int], int]:
    """Return ``(ht_cap, section_offsets, total_meta_bytes)`` for node-shared SHM metadata."""
    n = int(num_pages)
    r = int(num_ranks)
    if n <= 0:
        raise ValueError(f"num_pages must be > 0, got {n}")
    if r <= 0 or r > _NODE_SHARED_MAX_RANKS:
        raise ValueError(f"num_ranks must be in [1, {_NODE_SHARED_MAX_RANKS}], got {r}")
    ht_cap = 1 << (max(16, n * 2) - 1).bit_length()
    offsets: Dict[str, int] = {}
    off = 0

    def _alloc(name: str, nbytes: int) -> None:
        nonlocal off
        offsets[name] = off
        off = _align64(off + nbytes)

    _alloc("header", _HDR_LEN * 8)
    _alloc("rank_pids", r * 8)
    _alloc("rank_active", r * 8)
    _alloc("rank_total_pins", r * 8)
    _alloc("ht_slots", ht_cap * 4)
    _alloc("slot_hash_lo", n * 8)
    _alloc("slot_hash_hi", n * 8)
    _alloc("slot_prefix_end", n * 8)
    _alloc("slot_generation", n * 8)
    _alloc("slot_version", n * 8)
    _alloc("slot_state", n * 1)
    _alloc("slot_tier", n * 1)
    _alloc("slot_in_free", n * 1)
    _alloc("slot_writer_rank", n * 2)
    _alloc("slot_owner_rank", n * 2)
    _alloc("slot_pin_count", n * 4)
    _alloc("slot_restore_hits", n * 4)
    _alloc("slot_retention", n)
    _alloc("slot_lru_prev", n * 4)
    _alloc("slot_lru_next", n * 4)
    _alloc("slot_free_next", n * 4)
    _alloc("slot_rank_pins", n * r * 2)
    return ht_cap, offsets, off


def _node_shared_status_path(service_name: Optional[str] = None, shm_dir: Optional[str] = None) -> str:
    resolved_dir = shm_dir or _resolve_l2_shm_dir()
    svc = (service_name if service_name is not None else os.getenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "")).strip()
    safe_service = (svc or "l2node").replace("/", "_")
    return os.path.join(resolved_dir, f"{safe_service}_lightllm_l2_nodestatus")


def _finalize_status_beacon(res: Dict[str, Any]) -> None:
    mm = res.get("mm")
    res["mm"] = None
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass
    fd = res.get("fd")
    res["fd"] = None
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass
    path = res.get("unlink_path")
    inode = res.get("unlink_inode")
    res["unlink_path"] = None
    res["unlink_inode"] = None
    if path and inode is not None:
        try:
            st = os.stat(path)
            if (int(st.st_dev), int(st.st_ino)) == inode:
                os.unlink(path)
        except OSError:
            pass


class NodeSharedL2StatusReader:
    """Zero-lock read-only SHM reader for router processes to check Node-Shared L2 readiness."""

    def __init__(
        self,
        service_name: Optional[str] = None,
        shm_dir: Optional[str] = None,
        *,
        retry_interval_s: float = 0.25,
        pid_check_interval_s: float = 0.5,
    ) -> None:
        self._path = _node_shared_status_path(service_name=service_name, shm_dir=shm_dir)
        self._retry_interval_s = max(0.0, float(retry_interval_s))
        self._pid_check_interval_s = max(0.0, float(pid_check_interval_s))
        self._lock = threading.Lock()
        self._fd: Optional[int] = None
        self._mm: Optional[mmap.mmap] = None
        self._arr: Optional[np.ndarray] = None
        self._bloom: Optional[np.ndarray] = None
        self._inode: Optional[Tuple[int, int]] = None
        self._last_open_attempt: float = 0.0
        self._last_pid_check: float = 0.0
        self._last_pid_alive: bool = False
        self._last_pid_val: int = 0
        self._closed: bool = False

    def _detach_locked(self) -> None:
        self._bloom = None
        self._arr = None
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        self._inode = None
        self._last_pid_val = 0
        self._last_pid_alive = False

    def _try_attach_locked(self, now: float) -> bool:
        if self._arr is not None:
            return True
        if self._retry_interval_s > 0.0 and (now - self._last_open_attempt) < self._retry_interval_s:
            return False
        self._last_open_attempt = now
        fd: Optional[int] = None
        mm: Optional[mmap.mmap] = None
        try:
            fd = os.open(self._path, os.O_RDONLY)
            st = os.fstat(fd)
            if st.st_size < _STATUS_BEACON_HEADER_BYTES:
                os.close(fd)
                return False
            map_len = _STATUS_BEACON_BYTES if st.st_size >= _STATUS_BEACON_BYTES else _STATUS_BEACON_HEADER_BYTES
            mm = mmap.mmap(fd, map_len, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
            arr = np.frombuffer(mm, dtype=np.int64, count=8, offset=0)
            bloom = (
                np.frombuffer(mm, dtype=np.uint64, count=_STATUS_BLOOM_WORDS, offset=_STATUS_BEACON_HEADER_BYTES)
                if map_len >= _STATUS_BEACON_BYTES
                else None
            )
            self._fd = fd
            self._mm = mm
            self._arr = arr
            self._bloom = bloom
            self._inode = (int(st.st_dev), int(st.st_ino))
            return True
        except OSError:
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            return False

    def get_status(self) -> Optional[Dict[str, int]]:
        """Return live shared-L2 status dict, or None (fail-closed) when inactive/uninitialized."""
        with self._lock:
            if self._closed:
                return None
            now = time.monotonic()
            if not self._try_attach_locked(now):
                return None
            arr = self._arr
            if arr is None or int(arr[_STAT_MAGIC]) != _STATUS_BEACON_MAGIC or int(arr[_STAT_ACTIVE]) != 1:
                self._detach_locked()
                return None
            leader_pid = int(arr[_STAT_LEADER_PID])
            if leader_pid <= 0:
                self._detach_locked()
                return None
            if (
                leader_pid != self._last_pid_val
                or self._pid_check_interval_s == 0.0
                or (now - self._last_pid_check) >= self._pid_check_interval_s
            ):
                # R2-06: re-stat beacon path on pid_check_interval_s so overlapping worker restarts
                # or clean unlinks immediately switch to the new incarnation (or fail closed).
                try:
                    cur_st = os.stat(self._path)
                    cur_inode: Optional[Tuple[int, int]] = (int(cur_st.st_dev), int(cur_st.st_ino))
                except OSError:
                    cur_inode = None
                if cur_inode is None:
                    self._detach_locked()
                    return None
                if self._inode is not None and cur_inode != self._inode:
                    self._detach_locked()
                    self._last_open_attempt = 0.0
                    if not self._try_attach_locked(now):
                        return None
                    arr = self._arr
                    if arr is None or int(arr[_STAT_MAGIC]) != _STATUS_BEACON_MAGIC or int(arr[_STAT_ACTIVE]) != 1:
                        self._detach_locked()
                        return None
                    leader_pid = int(arr[_STAT_LEADER_PID])
                    if leader_pid <= 0:
                        self._detach_locked()
                        return None
                self._last_pid_val = leader_pid
                self._last_pid_check = now
                self._last_pid_alive = _is_pid_alive(leader_pid)
            if not self._last_pid_alive:
                self._detach_locked()
                return None
            return {
                "active": 1,
                "ready_pages": max(0, int(arr[_STAT_READY_PAGES])),
                "generation": int(arr[_STAT_GENERATION]),
                "capacity": int(arr[_STAT_CAPACITY]),
                "big_page_tokens": int(arr[_STAT_BIG_PAGE_TOKENS]),
                "incarnation": int(arr[_STAT_INCARNATION]),
            }

    def has_ready_pages(self) -> bool:
        st = self.get_status()
        return st is not None and st["ready_pages"] > 0

    def match_verified_ready_tokens(
        self,
        block_hashs: Sequence[int],
        hash_page_size: int,
        big_page_num: int,
        max_tokens: int,
    ) -> Optional[int]:
        """Lock-free probe of contiguous big-page prefix residency in the Shared-L2 Bloom filter.

        Returns the contiguous verified-resident prefix token length (multiple of ``hash_page_size * big_page_num``),
        or ``None`` if the status beacon is unavailable or does not expose a Bloom filter.
        """
        if hash_page_size <= 0 or big_page_num <= 0 or max_tokens <= 0 or not block_hashs:
            return 0
        with self._lock:
            if self._closed:
                return None
            now = time.monotonic()
            if not self._try_attach_locked(now):
                return None
            arr = self._arr
            bloom = self._bloom
            if arr is None or int(arr[_STAT_MAGIC]) != _STATUS_BEACON_MAGIC or int(arr[_STAT_ACTIVE]) != 1:
                self._detach_locked()
                return None
            if bloom is None:
                return None
            if int(arr[_STAT_READY_PAGES]) <= 0:
                return 0
            big_page_tokens = hash_page_size * big_page_num
            max_pages = min(max_tokens // big_page_tokens, len(block_hashs) // big_page_num)
            matched_tokens = 0
            for page_idx in range(max_pages):
                prefix_end = (page_idx + 1) * big_page_tokens
                page_hash = int(block_hashs[(page_idx + 1) * big_page_num - 1])
                h_lo, h_hi, pe = _key_to_u64_triple((page_hash, prefix_end))
                b0, b1, b2 = _status_bloom_bit_positions(h_lo, h_hi, pe)
                if not (
                    (int(bloom[b0 >> 6]) & (1 << (b0 & 63)))
                    and (int(bloom[b1 >> 6]) & (1 << (b1 & 63)))
                    and (int(bloom[b2 >> 6]) & (1 << (b2 & 63)))
                ):
                    break
                matched_tokens = prefix_end
            return matched_tokens

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._detach_locked()


class _NodeSharedL2Index:
    """Cross-process SHM metadata index + prefix-safe two-tier SLRU with flock & crash safety.

    Synchronization & safety invariants:
    - All metadata mutations and multi-field reads run under ``self._thread_lock`` followed by
      ``fcntl.flock(meta_fd, LOCK_EX)`` (kernel-released automatically on process exit/SIGKILL).
    - Every active pin (both readers AND the single writer of a ``WRITING`` slot) is accounted in
      ``slot_rank_pins[slot_id, rank]`` AND ``slot_pin_count[slot_id]``, so
      ``slot_pin_count[s] == sum(slot_rank_pins[s, :])`` holds unconditionally across all states.
    - Open-addressed linear probing with Knuth backward-shift deletion eliminates tombstones.
    - ``tx_in_progress`` detects mid-critical-section SIGKILL and triggers fail-closed index
      recovery while keeping every live rank's pinned slots off the free list (zero UAF).
    - Dead-rank reclamation checks PID liveness (including Linux zombie detection) and reclaims
      stale read pins and abandoned ``WRITING`` slots automatically under capacity pressure or
      key contention.
    """

    def __init__(
        self,
        *,
        meta_fd: int,
        meta_mm: mmap.mmap,
        rank: int,
        num_ranks: int,
        num_pages: int,
        page_bytes: int,
        hot_max_pages: int,
        layout_fp: int,
        status_fd: Optional[int] = None,
        status_mm: Optional[mmap.mmap] = None,
        status_unlink_path: Optional[str] = None,
        status_unlink_inode: Optional[Tuple[int, int]] = None,
    ) -> None:
        self._res: Dict[str, Any] = {}
        self._finalizer: Optional[weakref.finalize] = None
        self._status_res: Dict[str, Any] = {}
        self._status_finalizer: Optional[weakref.finalize] = None
        self._meta_fd: Optional[int] = meta_fd
        self._meta_mm: Optional[mmap.mmap] = meta_mm
        self._status_mm: Optional[mmap.mmap] = status_mm
        self._status_arr: Optional[np.ndarray] = None
        self._status_bloom: Optional[np.ndarray] = None
        self.rank = int(rank)
        self.num_ranks = int(num_ranks)
        self.num_pages = int(num_pages)
        self.page_bytes = int(page_bytes)
        self.hot_max_pages = int(hot_max_pages)
        self.layout_fp = int(layout_fp)
        self._thread_lock = threading.Lock()
        self._closed = False
        self._clear_views()

        try:
            ht_cap, offsets, total_meta_bytes = _compute_node_shared_meta_layout(self.num_pages, self.num_ranks)
            if len(meta_mm) < total_meta_bytes:
                raise ValueError(f"Node-shared L2 meta mmap too small: {len(meta_mm)} < {total_meta_bytes}")
            self._ht_cap = ht_cap
            self._ht_mask = ht_cap - 1

            self._bind_views(meta_mm, offsets)
            if status_mm is not None and len(status_mm) >= _STATUS_BEACON_HEADER_BYTES:
                self._status_arr = np.frombuffer(status_mm, dtype=np.int64, count=8, offset=0)
                if len(status_mm) >= _STATUS_BEACON_BYTES:
                    self._status_bloom = np.frombuffer(
                        status_mm,
                        dtype=np.uint64,
                        count=_STATUS_BLOOM_WORDS,
                        offset=_STATUS_BEACON_HEADER_BYTES,
                    )

            if (
                int(self._header[_HDR_MAGIC]) != _NODE_SHARED_MAGIC
                or int(self._header[_HDR_VERSION]) != _NODE_SHARED_VERSION
                or int(self._header[_HDR_NUM_PAGES]) != self.num_pages
                or int(self._header[_HDR_PAGE_BYTES]) != self.page_bytes
                or int(self._header[_HDR_HT_CAP]) != self._ht_cap
                or int(self._header[_HDR_NUM_RANKS]) != self.num_ranks
                or int(self._header[_HDR_LAYOUT_FP]) != self.layout_fp
            ):
                raise ValueError("Node-shared L2 SHM metadata header validation failed")

            with self._locked(mutating=True):
                self._rank_pids[self.rank] = int(os.getpid())
                self._rank_active[self.rank] = 1
        except Exception:
            # Release all views and relinquish fd/mm ownership so caller cleans them up once (no double-close).
            self._clear_views()
            self._status_bloom = None
            self._status_arr = None
            self._status_mm = None
            self._meta_mm = None
            self._meta_fd = None
            self._closed = True
            raise

        # Register finalizers ONLY after validation and PID registration succeed so ownership transfers atomically.
        self._res = {"fd": meta_fd, "mm": meta_mm}
        self._finalizer = weakref.finalize(self, _finalize_shared_slab, self._res)
        if status_fd is not None or status_mm is not None:
            self._status_res = {
                "fd": status_fd,
                "mm": status_mm,
                "unlink_path": status_unlink_path,
                "unlink_inode": status_unlink_inode,
            }
            self._status_finalizer = weakref.finalize(self, _finalize_status_beacon, self._status_res)

    def _sync_status_beacon_locked(self) -> None:
        if self._status_arr is not None and self._header is not None:
            self._status_arr[_STAT_READY_PAGES] = int(self._header[_HDR_READY_COUNT])
            self._status_arr[_STAT_GENERATION] = int(self._header[_HDR_GENERATION])

    def _status_bloom_add_locked(self, h_lo: int, h_hi: int, pe: int) -> None:
        bloom = self._status_bloom
        if bloom is None:
            return
        b0, b1, b2 = _status_bloom_bit_positions(h_lo, h_hi, pe)
        bloom[b0 >> 6] = np.uint64(int(bloom[b0 >> 6]) | (1 << (b0 & 63)))
        bloom[b1 >> 6] = np.uint64(int(bloom[b1 >> 6]) | (1 << (b1 & 63)))
        bloom[b2 >> 6] = np.uint64(int(bloom[b2 >> 6]) | (1 << (b2 & 63)))

    def _status_bloom_rebuild_locked(self) -> None:
        bloom = self._status_bloom
        if bloom is None or self._header is None:
            return
        bloom.fill(0)
        gen = int(self._header[_HDR_GENERATION])
        ready_slots = np.nonzero((self._slot_state == _SLOT_READY) & (self._slot_generation == gen))[0]
        for s in ready_slots:
            idx = int(s)
            self._status_bloom_add_locked(
                int(self._slot_hash_lo[idx]),
                int(self._slot_hash_hi[idx]),
                int(self._slot_prefix_end[idx]),
            )

    def _bind_views(self, mm: mmap.mmap, offsets: Dict[str, int]) -> None:
        n = self.num_pages
        r = self.num_ranks
        self._header = np.frombuffer(mm, dtype=np.int64, count=_HDR_LEN, offset=offsets["header"])
        self._rank_pids = np.frombuffer(mm, dtype=np.int64, count=r, offset=offsets["rank_pids"])
        self._rank_active = np.frombuffer(mm, dtype=np.int64, count=r, offset=offsets["rank_active"])
        self._rank_total_pins = np.frombuffer(mm, dtype=np.int64, count=r, offset=offsets["rank_total_pins"])
        self._ht_slots = np.frombuffer(mm, dtype=np.int32, count=self._ht_cap, offset=offsets["ht_slots"])
        self._slot_hash_lo = np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_hash_lo"])
        self._slot_hash_hi = np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_hash_hi"])
        self._slot_prefix_end = np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_prefix_end"])
        self._slot_generation = np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_generation"])
        self._slot_version = np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_version"])
        self._slot_state = np.frombuffer(mm, dtype=np.uint8, count=n, offset=offsets["slot_state"])
        self._slot_tier = np.frombuffer(mm, dtype=np.uint8, count=n, offset=offsets["slot_tier"])
        self._slot_in_free = np.frombuffer(mm, dtype=np.uint8, count=n, offset=offsets["slot_in_free"])
        self._slot_writer_rank = np.frombuffer(mm, dtype=np.int16, count=n, offset=offsets["slot_writer_rank"])
        self._slot_owner_rank = np.frombuffer(mm, dtype=np.int16, count=n, offset=offsets["slot_owner_rank"])
        self._slot_pin_count = np.frombuffer(mm, dtype=np.uint32, count=n, offset=offsets["slot_pin_count"])
        self._slot_restore_hits = np.frombuffer(mm, dtype=np.uint32, count=n, offset=offsets["slot_restore_hits"])
        self._slot_retention = np.frombuffer(mm, dtype=np.int8, count=n, offset=offsets["slot_retention"])
        self._slot_lru_prev = np.frombuffer(mm, dtype=np.int32, count=n, offset=offsets["slot_lru_prev"])
        self._slot_lru_next = np.frombuffer(mm, dtype=np.int32, count=n, offset=offsets["slot_lru_next"])
        self._slot_free_next = np.frombuffer(mm, dtype=np.int32, count=n, offset=offsets["slot_free_next"])
        self._slot_rank_pins = np.frombuffer(
            mm, dtype=np.uint16, count=n * r, offset=offsets["slot_rank_pins"]
        ).reshape((n, r))

    def _clear_views(self) -> None:
        self._header = None
        self._rank_pids = None
        self._rank_active = None
        self._rank_total_pins = None
        self._ht_slots = None
        self._slot_hash_lo = None
        self._slot_hash_hi = None
        self._slot_prefix_end = None
        self._slot_generation = None
        self._slot_version = None
        self._slot_state = None
        self._slot_tier = None
        self._slot_in_free = None
        self._slot_writer_rank = None
        self._slot_owner_rank = None
        self._slot_pin_count = None
        self._slot_restore_hits = None
        self._slot_retention = None
        self._slot_lru_prev = None
        self._slot_lru_next = None
        self._slot_free_next = None
        self._slot_rank_pins = None

    @staticmethod
    def initialize_shm_buffer(
        mm: mmap.mmap,
        *,
        num_pages: int,
        page_bytes: int,
        num_ranks: int,
        hot_max_pages: int,
        layout_fp: int,
    ) -> None:
        ht_cap, offsets, _ = _compute_node_shared_meta_layout(num_pages, num_ranks)
        n = int(num_pages)
        r = int(num_ranks)
        header = np.frombuffer(mm, dtype=np.int64, count=_HDR_LEN, offset=offsets["header"])
        header.fill(0)
        header[_HDR_MAGIC] = _NODE_SHARED_MAGIC
        header[_HDR_VERSION] = _NODE_SHARED_VERSION
        header[_HDR_NUM_PAGES] = n
        header[_HDR_PAGE_BYTES] = int(page_bytes)
        header[_HDR_HT_CAP] = ht_cap
        header[_HDR_NUM_RANKS] = r
        header[_HDR_HOT_MAX_PAGES] = int(hot_max_pages)
        header[_HDR_LAYOUT_FP] = int(layout_fp)
        header[_HDR_GENERATION] = 1
        header[_HDR_FREE_HEAD] = 0 if n > 0 else -1
        header[_HDR_FREE_COUNT] = n
        header[_HDR_COLD_HEAD] = -1
        header[_HDR_COLD_TAIL] = -1
        header[_HDR_HOT_HEAD] = -1
        header[_HDR_HOT_TAIL] = -1

        np.frombuffer(mm, dtype=np.int64, count=r, offset=offsets["rank_pids"]).fill(0)
        np.frombuffer(mm, dtype=np.int64, count=r, offset=offsets["rank_active"]).fill(0)
        np.frombuffer(mm, dtype=np.int64, count=r, offset=offsets["rank_total_pins"]).fill(0)
        np.frombuffer(mm, dtype=np.int32, count=ht_cap, offset=offsets["ht_slots"]).fill(-1)
        np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_hash_lo"]).fill(0)
        np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_hash_hi"]).fill(0)
        np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_prefix_end"]).fill(0)
        np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_generation"]).fill(0)
        np.frombuffer(mm, dtype=np.uint64, count=n, offset=offsets["slot_version"]).fill(1)
        np.frombuffer(mm, dtype=np.uint8, count=n, offset=offsets["slot_state"]).fill(_SLOT_EMPTY)
        np.frombuffer(mm, dtype=np.uint8, count=n, offset=offsets["slot_tier"]).fill(_TIER_NONE)
        np.frombuffer(mm, dtype=np.uint8, count=n, offset=offsets["slot_in_free"]).fill(1)
        np.frombuffer(mm, dtype=np.int16, count=n, offset=offsets["slot_writer_rank"]).fill(-1)
        np.frombuffer(mm, dtype=np.int16, count=n, offset=offsets["slot_owner_rank"]).fill(-1)
        np.frombuffer(mm, dtype=np.uint32, count=n, offset=offsets["slot_pin_count"]).fill(0)
        np.frombuffer(mm, dtype=np.uint32, count=n, offset=offsets["slot_restore_hits"]).fill(0)
        np.frombuffer(mm, dtype=np.int8, count=n, offset=offsets["slot_retention"]).fill(0)
        np.frombuffer(mm, dtype=np.int32, count=n, offset=offsets["slot_lru_prev"]).fill(-1)
        np.frombuffer(mm, dtype=np.int32, count=n, offset=offsets["slot_lru_next"]).fill(-1)
        free_next = np.frombuffer(mm, dtype=np.int32, count=n, offset=offsets["slot_free_next"])
        if n > 1:
            free_next[:-1] = np.arange(1, n, dtype=np.int32)
        if n > 0:
            free_next[-1] = -1
        np.frombuffer(mm, dtype=np.uint16, count=n * r, offset=offsets["slot_rank_pins"]).fill(0)

    @contextmanager
    def _locked(self, *, mutating: bool = True):
        with self._thread_lock:
            if self._closed or self._meta_fd is None or self._header is None:
                raise RuntimeError("NodeSharedL2Index is closed")
            fcntl.flock(self._meta_fd, fcntl.LOCK_EX)
            try:
                if int(self._header[_HDR_TX_IN_PROGRESS]) != 0:
                    self._recover_corrupted_tx_locked()
                if not mutating:
                    yield
                    return
                self._header[_HDR_TX_IN_PROGRESS] = self.rank + 1
                completed_cleanly = False
                try:
                    yield
                    completed_cleanly = True
                except BaseException:
                    # Attempt fail-closed recovery; ONLY clear _HDR_TX_IN_PROGRESS if recovery itself completes.
                    self._recover_corrupted_tx_locked()
                    completed_cleanly = True
                    raise
                finally:
                    if completed_cleanly and self._header is not None:
                        self._header[_HDR_TX_IN_PROGRESS] = 0
            finally:
                fcntl.flock(self._meta_fd, fcntl.LOCK_UN)

    def _recover_corrupted_tx_locked(self) -> None:
        """Fail-closed consistency recovery after an interrupted critical section (e.g. SIGKILL)."""
        logger.warning(
            "HostPrefixL2 node-shared index detected interrupted tx (owner=%d); resetting index safely",
            int(self._header[_HDR_TX_IN_PROGRESS]),
        )
        # Reclaim any dead or inactive ranks' lingering pins before rebuilding pin counts and free list.
        for r in range(self.num_ranks):
            if r == self.rank:
                continue
            active = int(self._rank_active[r]) != 0
            if (active and not _is_pid_alive(int(self._rank_pids[r]))) or (
                not active and bool(np.any(self._slot_rank_pins[:, r] > 0))
            ):
                self._rank_active[r] = 0
                self._rank_pids[r] = 0
                self._rank_total_pins[r] = 0
                self._slot_rank_pins[:, r] = 0
                self._header[_HDR_DEAD_RANK_RECLAIMS_TOTAL] += 1
        # Recompute exact pin counts from live per-rank pin table.
        self._slot_pin_count[:] = self._slot_rank_pins.sum(axis=1, dtype=np.uint32)
        for r in range(self.num_ranks):
            self._rank_total_pins[r] = int(self._slot_rank_pins[:, r].sum())
        self._invalidate_all_locked(reclaim_dead=False)
        self._header[_HDR_TX_IN_PROGRESS] = 0

    def _free_push_locked(self, slot_id: int) -> None:
        if int(self._slot_in_free[slot_id]) != 0:
            return
        self._slot_in_free[slot_id] = 1
        self._slot_free_next[slot_id] = int(self._header[_HDR_FREE_HEAD])
        self._header[_HDR_FREE_HEAD] = slot_id
        self._header[_HDR_FREE_COUNT] += 1

    def _free_pop_locked(self) -> int:
        head = int(self._header[_HDR_FREE_HEAD])
        if head < 0:
            return -1
        nxt = int(self._slot_free_next[head])
        self._header[_HDR_FREE_HEAD] = nxt
        self._header[_HDR_FREE_COUNT] = max(0, int(self._header[_HDR_FREE_COUNT]) - 1)
        self._slot_free_next[head] = -1
        self._slot_in_free[head] = 0
        return head

    def _tier_header_indices(self, tier: int) -> Tuple[int, int, int]:
        if tier == _TIER_COLD:
            return _HDR_COLD_HEAD, _HDR_COLD_TAIL, _HDR_COLD_COUNT
        return _HDR_HOT_HEAD, _HDR_HOT_TAIL, _HDR_HOT_COUNT

    def _lru_unlink_locked(self, slot_id: int) -> None:
        tier = int(self._slot_tier[slot_id])
        if tier == _TIER_NONE:
            return
        head_idx, tail_idx, count_idx = self._tier_header_indices(tier)
        prev_s = int(self._slot_lru_prev[slot_id])
        next_s = int(self._slot_lru_next[slot_id])
        if prev_s >= 0:
            self._slot_lru_next[prev_s] = next_s
        else:
            self._header[head_idx] = next_s
        if next_s >= 0:
            self._slot_lru_prev[next_s] = prev_s
        else:
            self._header[tail_idx] = prev_s
        self._slot_lru_prev[slot_id] = -1
        self._slot_lru_next[slot_id] = -1
        self._slot_tier[slot_id] = _TIER_NONE
        self._header[count_idx] = max(0, int(self._header[count_idx]) - 1)

    def _lru_push_tail_locked(self, slot_id: int, tier: int) -> None:
        if int(self._slot_tier[slot_id]) != _TIER_NONE:
            self._lru_unlink_locked(slot_id)
        head_idx, tail_idx, count_idx = self._tier_header_indices(tier)
        tail_s = int(self._header[tail_idx])
        self._slot_lru_prev[slot_id] = tail_s
        self._slot_lru_next[slot_id] = -1
        if tail_s >= 0:
            self._slot_lru_next[tail_s] = slot_id
        else:
            self._header[head_idx] = slot_id
        self._header[tail_idx] = slot_id
        self._slot_tier[slot_id] = tier
        self._header[count_idx] += 1

    def _lru_move_to_tail_locked(self, slot_id: int) -> None:
        tier = int(self._slot_tier[slot_id])
        if tier == _TIER_NONE:
            return
        _, tail_idx, _ = self._tier_header_indices(tier)
        if int(self._header[tail_idx]) == slot_id:
            return
        self._lru_unlink_locked(slot_id)
        self._lru_push_tail_locked(slot_id, tier)

    def _ht_find_locked(self, hash_lo: int, hash_hi: int, prefix_end: int) -> int:
        mask = self._ht_mask
        pos = _key_hash64(hash_lo, hash_hi, prefix_end) & mask
        ht = self._ht_slots
        lo_arr = self._slot_hash_lo
        hi_arr = self._slot_hash_hi
        pe_arr = self._slot_prefix_end
        for _ in range(self._ht_cap):
            s = int(ht[pos])
            if s < 0:
                return -1
            if int(lo_arr[s]) == hash_lo and int(hi_arr[s]) == hash_hi and int(pe_arr[s]) == prefix_end:
                return s
            pos = (pos + 1) & mask
        return -1

    def _ht_insert_slot_locked(self, slot_id: int) -> None:
        mask = self._ht_mask
        pos = _key_hash64(
            int(self._slot_hash_lo[slot_id]),
            int(self._slot_hash_hi[slot_id]),
            int(self._slot_prefix_end[slot_id]),
        ) & mask
        ht = self._ht_slots
        for _ in range(self._ht_cap):
            if int(ht[pos]) < 0:
                ht[pos] = slot_id
                return
            pos = (pos + 1) & mask
        raise RuntimeError("NodeSharedL2Index hash table full")

    def _ht_delete_slot_locked(self, slot_id: int) -> bool:
        mask = self._ht_mask
        pos = _key_hash64(
            int(self._slot_hash_lo[slot_id]),
            int(self._slot_hash_hi[slot_id]),
            int(self._slot_prefix_end[slot_id]),
        ) & mask
        ht = self._ht_slots
        found = -1
        for _ in range(self._ht_cap):
            s = int(ht[pos])
            if s < 0:
                return False
            if s == slot_id:
                found = pos
                break
            pos = (pos + 1) & mask
        if found < 0:
            return False
        # Knuth backward-shift deletion (zero tombstones).
        cur = found
        nxt = (cur + 1) & mask
        lo_arr = self._slot_hash_lo
        hi_arr = self._slot_hash_hi
        pe_arr = self._slot_prefix_end
        while True:
            s = int(ht[nxt])
            if s < 0:
                ht[cur] = -1
                return True
            home = _key_hash64(int(lo_arr[s]), int(hi_arr[s]), int(pe_arr[s])) & mask
            if ((cur - home) & mask) < ((nxt - home) & mask):
                ht[cur] = s
                cur = nxt
            nxt = (nxt + 1) & mask

    def _reclaim_rank_locked(self, target_rank: int, *, count_as_dead: bool) -> int:
        """Release all read pins and abort any WRITING slots owned by ``target_rank``."""
        if not (0 <= target_rank < self.num_ranks):
            return 0
        if count_as_dead:
            self._header[_HDR_DEAD_RANK_RECLAIMS_TOTAL] += 1

        affected = np.nonzero(
            (self._slot_rank_pins[:, target_rank] > 0) | (self._slot_writer_rank == target_rank)
        )[0]
        freed_slots = 0
        for s_raw in affected.tolist():
            s = int(s_raw)
            rpins = int(self._slot_rank_pins[s, target_rank])
            if rpins > 0:
                self._slot_rank_pins[s, target_rank] = 0
                self._slot_pin_count[s] = max(0, int(self._slot_pin_count[s]) - rpins)
            if int(self._slot_state[s]) == _SLOT_WRITING and int(self._slot_writer_rank[s]) == target_rank:
                self._ht_delete_slot_locked(s)
                self._header[_HDR_WRITING_COUNT] = max(0, int(self._header[_HDR_WRITING_COUNT]) - 1)
                self._slot_writer_rank[s] = -1
                self._slot_owner_rank[s] = -1
                self._slot_state[s] = _SLOT_EMPTY
                self._slot_version[s] += 1
            if int(self._slot_state[s]) == _SLOT_EMPTY and int(self._slot_pin_count[s]) == 0:
                if int(self._slot_in_free[s]) == 0:
                    self._free_push_locked(s)
                    freed_slots += 1
        # Mark rank inactive AFTER clearing pins/writes so mid-reclaim SIGKILL leaves it detectable as active or lingering.
        self._rank_total_pins[target_rank] = 0
        self._rank_active[target_rank] = 0
        self._rank_pids[target_rank] = 0
        return freed_slots

    def _reclaim_rank_if_dead_locked(self, target_rank: int) -> bool:
        if target_rank < 0 or target_rank >= self.num_ranks or target_rank == self.rank:
            return False
        if int(self._rank_active[target_rank]) == 0:
            # Inactive rank shouldn't hold pins/writes, but reclaim defensively if any lingered.
            has_any = bool(
                np.any(self._slot_rank_pins[:, target_rank] > 0) or np.any(self._slot_writer_rank == target_rank)
            )
            if has_any:
                self._reclaim_rank_locked(target_rank, count_as_dead=True)
                return True
            return False
        pid = int(self._rank_pids[target_rank])
        if _is_pid_alive(pid):
            return False
        self._reclaim_rank_locked(target_rank, count_as_dead=True)
        return True

    def _reclaim_all_dead_ranks_locked(self) -> int:
        reclaimed = 0
        for r in range(self.num_ranks):
            if self._reclaim_rank_if_dead_locked(r):
                reclaimed += 1
        return reclaimed

    def resident_key_chunks(self):
        for start in range(0, self.num_pages, 128):
            with self._locked(mutating=False):
                keys = [
                    (int(self._slot_hash_lo[s]) | (int(self._slot_hash_hi[s]) << 64), int(self._slot_prefix_end[s]))
                    for s in range(start, min(self.num_pages, start + 128))
                    if self._slot_state[s] == _SLOT_READY and self._slot_retention[s] != 1
                ]
            yield keys

    def update_retention(self, priorities):
        """A lease influences victim selection only. It never pins memory or authorizes a hit."""
        with self._locked(mutating=True):
            for key, priority in priorities.items():
                slot = self._ht_find_locked(*_key_to_u64_triple(key))
                if slot >= 0:
                    self._slot_retention[slot] = priority

    def _evict_from_tier_locked(self, tier: int, window: int = _NODE_SHARED_EVICT_WINDOW) -> int:
        """Prefix-safe SLRU eviction: never evict pinned or WRITING slots; prefer deepest tail among oldest window."""
        head_idx, _, _ = self._tier_header_indices(tier)
        cur = int(self._header[head_idx])
        best_slot = -1
        best_prefix_end = -1
        best_retention = 2
        unpinned_seen = 0
        while cur >= 0 and unpinned_seen < window:
            nxt = int(self._slot_lru_next[cur])
            if int(self._slot_state[cur]) == _SLOT_READY and int(self._slot_pin_count[cur]) == 0:
                unpinned_seen += 1
                pe = int(self._slot_prefix_end[cur])
                retention = int(self._slot_retention[cur])
                if retention < best_retention or (retention == best_retention and pe > best_prefix_end):
                    best_retention = retention
                    best_prefix_end = pe
                    best_slot = cur
            cur = nxt
        if best_slot < 0:
            return -1
        self._lru_unlink_locked(best_slot)
        self._ht_delete_slot_locked(best_slot)
        self._header[_HDR_READY_COUNT] = max(0, int(self._header[_HDR_READY_COUNT]) - 1)
        self._header[_HDR_EVICTIONS_TOTAL] += 1
        self._slot_state[best_slot] = _SLOT_EMPTY
        self._slot_tier[best_slot] = _TIER_NONE
        self._slot_owner_rank[best_slot] = -1
        self._slot_writer_rank[best_slot] = -1
        self._slot_restore_hits[best_slot] = 0
        self._slot_version[best_slot] += 1
        if int(self._header[_HDR_EVICTIONS_TOTAL]) % _STATUS_BLOOM_REBUILD_EVICT_INTERVAL == 0:
            self._status_bloom_rebuild_locked()
        self._sync_status_beacon_locked()
        return best_slot

    def _alloc_or_evict_slot_locked(self) -> int:
        s = self._free_pop_locked()
        if s >= 0:
            return s
        s = self._evict_from_tier_locked(_TIER_COLD)
        if s >= 0:
            return s
        s = self._evict_from_tier_locked(_TIER_HOT)
        if s >= 0:
            return s
        # Capacity exhausted by active pins/writes: check if any sibling rank crashed.
        if self._reclaim_all_dead_ranks_locked() > 0:
            s = self._free_pop_locked()
            if s >= 0:
                return s
            s = self._evict_from_tier_locked(_TIER_COLD)
            if s >= 0:
                return s
            s = self._evict_from_tier_locked(_TIER_HOT)
            if s >= 0:
                return s
        return -1

    def _invalidate_all_locked(self, *, reclaim_dead: bool = True) -> int:
        if reclaim_dead:
            self._reclaim_all_dead_ranks_locked()
        gen = int(self._header[_HDR_GENERATION]) + 1
        self._header[_HDR_GENERATION] = gen
        self._ht_slots.fill(-1)
        self._header[_HDR_READY_COUNT] = 0
        self._header[_HDR_WRITING_COUNT] = 0
        self._header[_HDR_COLD_HEAD] = -1
        self._header[_HDR_COLD_TAIL] = -1
        self._header[_HDR_COLD_COUNT] = 0
        self._header[_HDR_HOT_HEAD] = -1
        self._header[_HDR_HOT_TAIL] = -1
        self._header[_HDR_HOT_COUNT] = 0
        self._header[_HDR_FREE_HEAD] = -1
        self._header[_HDR_FREE_COUNT] = 0

        self._slot_state.fill(_SLOT_EMPTY)
        self._slot_tier.fill(_TIER_NONE)
        self._slot_writer_rank.fill(-1)
        self._slot_owner_rank.fill(-1)
        self._slot_restore_hits.fill(0)
        self._slot_lru_prev.fill(-1)
        self._slot_lru_next.fill(-1)
        self._slot_free_next.fill(-1)
        self._slot_in_free.fill(0)
        self._slot_version[:] = self._slot_version + np.uint64(1)

        unpinned = np.nonzero(self._slot_pin_count == 0)[0]
        if unpinned.size > 0:
            idxs = unpinned.astype(np.int32, copy=False)
            self._slot_in_free[idxs] = 1
            if idxs.size > 1:
                self._slot_free_next[idxs[:-1]] = idxs[1:]
            self._slot_free_next[idxs[-1]] = -1
            self._header[_HDR_FREE_HEAD] = int(idxs[0])
            self._header[_HDR_FREE_COUNT] = int(idxs.size)
        if self._status_bloom is not None:
            self._status_bloom.fill(0)
        self._sync_status_beacon_locked()
        return gen

    @property
    def generation(self) -> int:
        with self._thread_lock:
            if self._closed or self._header is None:
                return 0
            return int(self._header[_HDR_GENERATION])

    def get_evictions_total(self) -> int:
        with self._thread_lock:
            if self._closed or self._header is None:
                return 0
            return int(self._header[_HDR_EVICTIONS_TOTAL])

    def has_ready_entries(self) -> bool:
        with self._thread_lock:
            if self._closed or self._header is None:
                return False
            return int(self._header[_HDR_READY_COUNT]) > 0

    @property
    def ready_page_count(self) -> int:
        with self._thread_lock:
            if self._closed or self._header is None:
                return 0
            return int(self._header[_HDR_READY_COUNT])

    def contains_key(self, key: Tuple[int, int]) -> bool:
        if self._closed or self._header is None:
            return False
        h_lo, h_hi, pe = _key_to_u64_triple(key)
        with self._locked(mutating=False):
            s = self._ht_find_locked(h_lo, h_hi, pe)
            if s < 0:
                return False
            return int(self._slot_generation[s]) == int(self._header[_HDR_GENERATION])

    def is_key_ready(self, key: Tuple[int, int]) -> bool:
        """O(1) promotion-neutral, pin-free readiness check in current generation."""
        with self._thread_lock:
            if self._closed or self._header is None or int(self._header[_HDR_READY_COUNT]) <= 0:
                return False
        h_lo, h_hi, pe = _key_to_u64_triple(key)
        with self._locked(mutating=False):
            gen = int(self._header[_HDR_GENERATION])
            s = self._ht_find_locked(h_lo, h_hi, pe)
            if s < 0:
                return False
            return int(self._slot_state[s]) == _SLOT_READY and int(self._slot_generation[s]) == gen

    def ready_prefix_end(self, keys: Sequence[Tuple[int, int]]) -> int:
        """Promotion-neutral, pin-free check returning deepest contiguous READY ``prefix_end`` (or 0)."""
        if not keys:
            return 0
        with self._thread_lock:
            if self._closed or self._header is None or int(self._header[_HDR_READY_COUNT]) <= 0:
                return 0
        end = 0
        with self._locked(mutating=False):
            gen = int(self._header[_HDR_GENERATION])
            for key in keys:
                h_lo, h_hi, pe = _key_to_u64_triple(key)
                s = self._ht_find_locked(h_lo, h_hi, pe)
                if s < 0:
                    break
                if int(self._slot_state[s]) != _SLOT_READY or int(self._slot_generation[s]) != gen:
                    break
                end = int(key[1])
        return end

    def is_key_slot_ready_lockfree(self, key: Tuple[int, int], slot_id: int, generation: int, version: int) -> bool:
        """Zero-flock O(1) seqlock-verified residency check using monotonic slot_version."""
        if self._closed or self._header is None:
            return False
        s = int(slot_id)
        if s < 0 or s >= self.num_pages:
            return False
        h_lo, h_hi, pe = _key_to_u64_triple(key)
        v1 = int(self._slot_version[s])
        if v1 != int(version):
            return False
        if (
            int(self._header[_HDR_GENERATION]) != int(generation)
            or int(self._slot_state[s]) != _SLOT_READY
            or int(self._slot_hash_lo[s]) != h_lo
            or int(self._slot_hash_hi[s]) != h_hi
            or int(self._slot_prefix_end[s]) != pe
        ):
            return False
        v2 = int(self._slot_version[s])
        return v2 == v1

    def get_slot_version_lockfree(self, slot_id: int) -> int:
        if self._closed or self._slot_version is None:
            return -1
        s = int(slot_id)
        if s < 0 or s >= self.num_pages:
            return -1
        return int(self._slot_version[s])

    def lookup_for_spill_dedup(
        self, key: Tuple[int, int], *, touch: bool = True
    ) -> Tuple[bool, bool, bool, int, int, int, int]:
        """Spill deduplication check returning ``(present, is_foreign, is_ready, gen, evict_total, slot_id, slot_ver)``.

        When ``touch=False`` (victim-cache spill checks), READY hits do NOT refresh L2 LRU so
        HBM-resident pages never push HBM-evicted pages out of L2.
        """
        if self._closed or self._header is None:
            return False, False, False, 0, 0, -1, -1
        h_lo, h_hi, pe = _key_to_u64_triple(key)
        with self._locked(mutating=True):
            s = self._ht_find_locked(h_lo, h_hi, pe)
            if s < 0:
                return False, False, False, 0, 0, -1, -1
            gen = int(self._header[_HDR_GENERATION])
            if int(self._slot_generation[s]) != gen:
                return False, False, False, 0, 0, -1, -1
            evict_total = int(self._header[_HDR_EVICTIONS_TOTAL])
            st = int(self._slot_state[s])
            if st == _SLOT_READY:
                owner = int(self._slot_owner_rank[s])
                is_foreign = owner >= 0 and owner != self.rank
                if touch:
                    self._lru_move_to_tail_locked(s)
                self._header[_HDR_DEDUP_SKIPS_TOTAL] += 1
                if is_foreign:
                    self._header[_HDR_FOREIGN_DEDUP_SKIPS_TOTAL] += 1
                else:
                    self._header[_HDR_SAME_RANK_DEDUP_SKIPS_TOTAL] += 1
                return True, is_foreign, True, gen, evict_total, s, int(self._slot_version[s])
            if st == _SLOT_WRITING:
                writer = int(self._slot_writer_rank[s])
                if self._reclaim_rank_if_dead_locked(writer):
                    return False, False, False, 0, 0, -1, -1
                is_foreign = writer >= 0 and writer != self.rank
                self._header[_HDR_DEDUP_SKIPS_TOTAL] += 1
                if is_foreign:
                    self._header[_HDR_FOREIGN_DEDUP_SKIPS_TOTAL] += 1
                else:
                    self._header[_HDR_SAME_RANK_DEDUP_SKIPS_TOTAL] += 1
                return True, is_foreign, False, gen, evict_total, s, int(self._slot_version[s])
            return False, False, False, 0, 0, -1, -1

    def contains_or_touch_key_ex(self, key: Tuple[int, int]) -> Tuple[bool, bool, bool, int, int]:
        """Spill deduplication check returning ``(present, is_foreign, is_ready, gen, evict_total)``.

        If key is READY (touches recency) or WRITING by a live rank, returns ``(True, ...)``
        with ``(gen, evict_total)`` sampled atomically under ``flock`` (R2-07) and records
        separate foreign vs same-rank dedup telemetry.
        """
        present, is_foreign, is_ready, gen, evict_total, _slot_id, _slot_ver = self.lookup_for_spill_dedup(
            key, touch=True
        )
        return present, is_foreign, is_ready, gen, evict_total

    def contains_or_touch_key(self, key: Tuple[int, int]) -> bool:
        present, _is_foreign, _is_ready, _gen, _evict = self.contains_or_touch_key_ex(key)
        return present

    def reserve_write_slot_info(
        self, key: Tuple[int, int], *, touch_existing: bool = True
    ) -> Tuple[Optional[int], int, bool, bool, bool, int]:
        """Atomically reserve & pin a slab slot for writing ``key``.

        Returns ``(slot_id, generation, is_dedup, is_foreign, is_ready, evict_total)``
        sampled under ``flock`` (R2-07).
        """
        if self._closed or self._header is None:
            return None, 0, False, False, False, 0
        h_lo, h_hi, pe = _key_to_u64_triple(key)
        with self._locked(mutating=True):
            gen = int(self._header[_HDR_GENERATION])
            existing = self._ht_find_locked(h_lo, h_hi, pe)
            if existing >= 0 and int(self._slot_generation[existing]) == gen:
                st = int(self._slot_state[existing])
                if st == _SLOT_WRITING and self._reclaim_rank_if_dead_locked(int(self._slot_writer_rank[existing])):
                    existing = -1
                else:
                    evict_total = int(self._header[_HDR_EVICTIONS_TOTAL])
                    is_ready = st == _SLOT_READY
                    if is_ready:
                        owner = int(self._slot_owner_rank[existing])
                        if touch_existing:
                            self._lru_move_to_tail_locked(existing)
                    else:
                        owner = int(self._slot_writer_rank[existing])
                    is_foreign = owner >= 0 and owner != self.rank
                    self._header[_HDR_DEDUP_SKIPS_TOTAL] += 1
                    if is_foreign:
                        self._header[_HDR_FOREIGN_DEDUP_SKIPS_TOTAL] += 1
                    else:
                        self._header[_HDR_SAME_RANK_DEDUP_SKIPS_TOTAL] += 1
                    return None, gen, True, is_foreign, is_ready, evict_total

            s = self._alloc_or_evict_slot_locked()
            if s < 0:
                return None, 0, False, False, False, 0

            self._slot_hash_lo[s] = h_lo
            self._slot_hash_hi[s] = h_hi
            self._slot_prefix_end[s] = pe
            self._slot_generation[s] = gen
            self._slot_version[s] += 1
            self._slot_state[s] = _SLOT_WRITING
            self._slot_tier[s] = _TIER_NONE
            self._slot_writer_rank[s] = self.rank
            self._slot_owner_rank[s] = self.rank
            self._slot_restore_hits[s] = 0
            self._slot_retention[s] = 0
            # R2-02: insert into HT BEFORE incrementing self.rank's pin so any exception during
            # HT insert cannot leave a leaked writer pin preserved across recovery.
            self._ht_insert_slot_locked(s)
            self._slot_rank_pins[s, self.rank] = int(self._slot_rank_pins[s, self.rank]) + 1
            self._slot_pin_count[s] = int(self._slot_pin_count[s]) + 1
            self._rank_total_pins[self.rank] += 1
            self._header[_HDR_WRITING_COUNT] += 1
            return s, gen, False, False, False, int(self._header[_HDR_EVICTIONS_TOTAL])

    def reserve_write_slot_ex(self, key: Tuple[int, int]) -> Tuple[Optional[int], int, bool]:
        """Atomically reserve & pin a slab slot for writing ``key``.

        Returns ``(slot_id, generation, is_dedup)``.
        When another rank already stored/is writing ``key``, returns ``(None, 0, True)``.
        When all slots are pinned/writing by live ranks, returns ``(None, 0, False)``.
        """
        slot_id, gen, is_dedup, _is_foreign, _is_ready, _evict = self.reserve_write_slot_info(key)
        return slot_id, (gen if slot_id is not None else 0), is_dedup

    def finish_write_slot(self, slot_id: int, generation: int, success: bool) -> Tuple[bool, int, int]:
        if self._closed or self._header is None:
            return False, 0, 0
        s = int(slot_id)
        with self._locked(mutating=True):
            if int(self._slot_rank_pins[s, self.rank]) > 0:
                self._slot_rank_pins[s, self.rank] = int(self._slot_rank_pins[s, self.rank]) - 1
                self._slot_pin_count[s] = max(0, int(self._slot_pin_count[s]) - 1)
                self._rank_total_pins[self.rank] = max(0, int(self._rank_total_pins[self.rank]) - 1)

            cur_gen = int(self._header[_HDR_GENERATION])
            is_active_writer = (
                int(self._slot_state[s]) == _SLOT_WRITING and int(self._slot_writer_rank[s]) == self.rank
            )
            committed = False
            if success and is_active_writer and int(self._slot_generation[s]) == int(generation) and int(generation) == cur_gen:
                self._header[_HDR_WRITING_COUNT] = max(0, int(self._header[_HDR_WRITING_COUNT]) - 1)
                self._slot_writer_rank[s] = -1
                self._slot_state[s] = _SLOT_READY
                self._header[_HDR_READY_COUNT] += 1
                self._lru_push_tail_locked(s, _TIER_COLD)
                self._header[_HDR_SPILLS_COMPLETED_TOTAL] += 1
                self._status_bloom_add_locked(
                    int(self._slot_hash_lo[s]),
                    int(self._slot_hash_hi[s]),
                    int(self._slot_prefix_end[s]),
                )
                self._sync_status_beacon_locked()
                committed = True
            else:
                if is_active_writer:
                    self._ht_delete_slot_locked(s)
                    self._header[_HDR_WRITING_COUNT] = max(0, int(self._header[_HDR_WRITING_COUNT]) - 1)
                    self._slot_writer_rank[s] = -1
                    self._slot_owner_rank[s] = -1
                    self._slot_state[s] = _SLOT_EMPTY
                    self._slot_version[s] += 1
                if int(self._slot_state[s]) == _SLOT_EMPTY and int(self._slot_pin_count[s]) == 0:
                    self._free_push_locked(s)
            return committed, cur_gen, int(self._header[_HDR_EVICTIONS_TOTAL])

    def lookup_and_pin_prefix_ex(
        self, keys: List[Tuple[int, int]]
    ) -> List[Tuple[Tuple[int, int], int, int, int]]:
        """Lookup and pin contiguous READY prefix returning ``[(key, slot_id, gen, owner_rank), ...]``."""
        if not keys:
            return []
        with self._thread_lock:
            if self._closed or self._header is None or int(self._header[_HDR_READY_COUNT]) <= 0:
                return []
        pinned: List[Tuple[Tuple[int, int], int, int, int]] = []
        with self._locked(mutating=True):
            gen = int(self._header[_HDR_GENERATION])
            try:
                for key in keys:
                    h_lo, h_hi, pe = _key_to_u64_triple(key)
                    s = self._ht_find_locked(h_lo, h_hi, pe)
                    if s < 0:
                        break
                    st = int(self._slot_state[s])
                    if st == _SLOT_WRITING:
                        self._reclaim_rank_if_dead_locked(int(self._slot_writer_rank[s]))
                        break
                    if st != _SLOT_READY or int(self._slot_generation[s]) != gen:
                        break
                    if int(self._slot_rank_pins[s, self.rank]) >= 65535:
                        break
                    self._slot_rank_pins[s, self.rank] = int(self._slot_rank_pins[s, self.rank]) + 1
                    self._slot_pin_count[s] = int(self._slot_pin_count[s]) + 1
                    self._rank_total_pins[self.rank] += 1
                    pinned.append((key, s, gen, int(self._slot_owner_rank[s])))
            except BaseException:
                # R2-02: roll back all pins acquired during this interrupted lookup before exiting _locked.
                for _, ps, _, _ in pinned:
                    if int(self._slot_rank_pins[ps, self.rank]) > 0:
                        self._slot_rank_pins[ps, self.rank] = int(self._slot_rank_pins[ps, self.rank]) - 1
                        self._slot_pin_count[ps] = max(0, int(self._slot_pin_count[ps]) - 1)
                        self._rank_total_pins[self.rank] = max(0, int(self._rank_total_pins[self.rank]) - 1)
                raise
        return pinned

    def lookup_and_pin_prefix(self, keys: List[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], int, int]]:
        return [(k, s, g) for k, s, g, _owner in self.lookup_and_pin_prefix_ex(keys)]

    def record_committed_restore_hits(self, cross_rank_pages: int, same_rank_pages: int) -> None:
        """Record actual committed restore pages in shared telemetry (called on radix commit, not pre-H2D)."""
        if (cross_rank_pages <= 0 and same_rank_pages <= 0) or self._closed or self._header is None:
            return
        with self._locked(mutating=True):
            if cross_rank_pages > 0:
                self._header[_HDR_CROSS_RANK_HITS_TOTAL] += int(cross_rank_pages)
            if same_rank_pages > 0:
                self._header[_HDR_SAME_RANK_HITS_TOTAL] += int(same_rank_pages)

    def promote_prefix_keys(self, keys: List[Tuple[int, int]], generation: Optional[int] = None) -> Tuple[int, int]:
        """Promote restored keys in two-tier SLRU (root-MRU order); returns ``(cross_rank_pages, same_rank_pages)``."""
        if not keys or self._closed or self._header is None:
            return 0, 0
        cross_hits = 0
        same_hits = 0
        with self._locked(mutating=True):
            gen = int(self._header[_HDR_GENERATION])
            if generation is not None and int(generation) != gen:
                return 0, 0
            valid: List[int] = []
            for key in keys:
                h_lo, h_hi, pe = _key_to_u64_triple(key)
                s = self._ht_find_locked(h_lo, h_hi, pe)
                if s < 0:
                    continue
                if int(self._slot_state[s]) != _SLOT_READY or int(self._slot_generation[s]) != gen:
                    continue
                self._slot_restore_hits[s] = int(self._slot_restore_hits[s]) + 1
                owner = int(self._slot_owner_rank[s])
                if owner >= 0 and owner != self.rank:
                    cross_hits += 1
                else:
                    same_hits += 1
                if self.hot_max_pages <= 0:
                    self._lru_move_to_tail_locked(s)
                valid.append(s)
            if self.hot_max_pages > 0 and valid:
                # Promote deepest pages first so shallow/root ancestor pages sit at MRU tail of HOT.
                for s in reversed(valid):
                    if int(self._slot_tier[s]) == _TIER_HOT:
                        self._lru_move_to_tail_locked(s)
                    else:
                        self._lru_unlink_locked(s)
                        self._lru_push_tail_locked(s, _TIER_HOT)
                while int(self._header[_HDR_HOT_COUNT]) > self.hot_max_pages:
                    old_s = int(self._header[_HDR_HOT_HEAD])
                    if old_s < 0:
                        break
                    self._lru_unlink_locked(old_s)
                    self._lru_push_tail_locked(old_s, _TIER_COLD)
        return cross_hits, same_hits

    def unpin_read_slot(self, slot_id: int) -> None:
        if self._closed or self._header is None:
            return
        s = int(slot_id)
        with self._locked(mutating=True):
            if int(self._slot_rank_pins[s, self.rank]) > 0:
                self._slot_rank_pins[s, self.rank] = int(self._slot_rank_pins[s, self.rank]) - 1
                self._slot_pin_count[s] = max(0, int(self._slot_pin_count[s]) - 1)
                self._rank_total_pins[self.rank] = max(0, int(self._rank_total_pins[self.rank]) - 1)
            if int(self._slot_state[s]) == _SLOT_EMPTY and int(self._slot_pin_count[s]) == 0:
                self._free_push_locked(s)

    def invalidate_all(self) -> int:
        if self._closed or self._header is None:
            return 0
        with self._locked(mutating=True):
            return self._invalidate_all_locked(reclaim_dead=True)

    def reclaim_dead_ranks(self) -> int:
        if self._closed or self._header is None:
            return 0
        with self._locked(mutating=True):
            return self._reclaim_all_dead_ranks_locked()

    def unregister_rank(self) -> None:
        if self._closed or self._header is None:
            return
        with self._locked(mutating=True):
            self._reclaim_rank_locked(self.rank, count_as_dead=False)

    def get_shared_stats(self) -> Dict[str, int]:
        with self._thread_lock:
            if self._closed or self._header is None:
                return {
                    "num_pages": self.num_pages,
                    "ready_count": 0,
                    "writing_count": 0,
                    "free_count": 0,
                    "evictions_total": 0,
                    "dedup_skips_total": 0,
                    "foreign_dedup_skips_total": 0,
                    "same_rank_dedup_skips_total": 0,
                    "cross_rank_restore_hits_total": 0,
                    "same_rank_restore_hits_total": 0,
                    "spills_completed_total": 0,
                    "dead_rank_reclaims_total": 0,
                }
            hdr = self._header
            return {
                "num_pages": self.num_pages,
                "ready_count": int(hdr[_HDR_READY_COUNT]),
                "writing_count": int(hdr[_HDR_WRITING_COUNT]),
                "free_count": int(hdr[_HDR_FREE_COUNT]),
                "evictions_total": int(hdr[_HDR_EVICTIONS_TOTAL]),
                "dedup_skips_total": int(hdr[_HDR_DEDUP_SKIPS_TOTAL]),
                "foreign_dedup_skips_total": int(hdr[_HDR_FOREIGN_DEDUP_SKIPS_TOTAL]),
                "same_rank_dedup_skips_total": int(hdr[_HDR_SAME_RANK_DEDUP_SKIPS_TOTAL]),
                "cross_rank_restore_hits_total": int(hdr[_HDR_CROSS_RANK_HITS_TOTAL]),
                "same_rank_restore_hits_total": int(hdr[_HDR_SAME_RANK_HITS_TOTAL]),
                "spills_completed_total": int(hdr[_HDR_SPILLS_COMPLETED_TOTAL]),
                "dead_rank_reclaims_total": int(hdr[_HDR_DEAD_RANK_RECLAIMS_TOTAL]),
            }

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.unregister_rank()
        except Exception:
            pass
        with self._thread_lock:
            if self._closed:
                return
            self._closed = True
            if self.rank == 0 and self._status_arr is not None:
                try:
                    self._status_arr[_STAT_ACTIVE] = 0
                except Exception:
                    pass
            # Drop all NumPy buffer views BEFORE closing mmap to avoid BufferError,
            # and run finalizer inside _thread_lock so no unlocked header read can race with mm.close().
            self._clear_views()
            self._status_bloom = None
            self._status_arr = None
            self._status_mm = None
            self._meta_mm = None
            self._meta_fd = None
            if self._finalizer is not None and self._finalizer.alive:
                self._finalizer()
            if self._status_finalizer is not None and self._status_finalizer.alive:
                self._status_finalizer()


class _NodeSharedShmBundle:
    """Pairs a single node-wide RW ``_SharedShmSlab`` with its ``_NodeSharedL2Index``.

    Uses the same unlink-before-allocate handshake for both files so SIGKILL at any point
    after rendezvous leaks 0 bytes in ``/dev/shm``.
    """

    def __init__(self, slab: _SharedShmSlab, index: _NodeSharedL2Index) -> None:
        self.slab: Optional[_SharedShmSlab] = slab
        self.index: Optional[_NodeSharedL2Index] = index

    def close(self) -> None:
        if self.slab is not None:
            self.slab.close()
            self.slab = None
        if self.index is not None:
            self.index.close()
            self.index = None

    @classmethod
    def create_collective(
        cls,
        *,
        node_collective,
        dp_rank_in_node: int,
        dp_size_in_node: int,
        num_pages: int,
        page_bytes: int,
        hot_max_pages: int,
        layout_fp: int,
        config: "HostPrefixL2Config",
        service_name: str,
        nonce: int,
        shm_dir: Optional[str] = None,
        big_page_tokens: int = 0,
    ) -> Optional["_NodeSharedShmBundle"]:
        is_creator = int(dp_rank_in_node) == 0
        slab_bytes = int(num_pages) * int(page_bytes)
        _ht_cap, _offsets, meta_bytes = _compute_node_shared_meta_layout(num_pages, dp_size_in_node)
        resolved_dir = shm_dir or _resolve_l2_shm_dir()
        safe_service = service_name.replace("/", "_")
        slab_path = os.path.join(resolved_dir, f"{safe_service}_lightllm_l2_nodeslab_{nonce}")
        meta_path = os.path.join(resolved_dir, f"{safe_service}_lightllm_l2_nodemeta_{nonce}")
        status_path = _node_shared_status_path(service_name=service_name, shm_dir=resolved_dir)

        slab_fd: Optional[int] = None
        meta_fd: Optional[int] = None
        status_fd: Optional[int] = None
        slab_mm: Optional[mmap.mmap] = None
        meta_mm: Optional[mmap.mmap] = None
        status_mm: Optional[mmap.mmap] = None
        slab_tensor: Optional[torch.Tensor] = None
        slab_obj: Optional[_SharedShmSlab] = None
        index_obj: Optional[_NodeSharedL2Index] = None
        bundle: Optional["_NodeSharedShmBundle"] = None
        create_meta = np.zeros(5, dtype=np.int64)
        created_slab = False
        created_meta = False
        unlinked_slab = False
        unlinked_meta = False
        status_inode: Optional[Tuple[int, int]] = None

        try:
            if is_creator:
                headroom = 0 if config.max_pages_override > 0 else 4 * 1024 * 1024 * 1024
                required_bytes = slab_bytes + meta_bytes + headroom
                free_bytes = _get_shm_free_bytes(resolved_dir)
                if free_bytes is not None and free_bytes < required_bytes:
                    logger.warning(
                        "HostPrefixL2 node-shared slab skipped: %s free %.2f GiB < required %.2f GiB "
                        "(slab=%.2f GiB, meta=%.2f MiB, headroom=%.2f GiB)",
                        resolved_dir,
                        free_bytes / (1024**3),
                        required_bytes / (1024**3),
                        slab_bytes / (1024**3),
                        meta_bytes / (1024 * 1024),
                        headroom / (1024**3),
                    )
                else:
                    try:
                        slab_fd = os.open(slab_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                        created_slab = True
                        meta_fd = os.open(meta_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                        created_meta = True
                        st_s = os.fstat(slab_fd)
                        st_m = os.fstat(meta_fd)
                        create_meta[0] = 1
                        create_meta[1] = int(st_s.st_dev)
                        create_meta[2] = int(st_s.st_ino)
                        create_meta[3] = int(st_m.st_dev)
                        create_meta[4] = int(st_m.st_ino)
                    except OSError as exc:
                        logger.warning("HostPrefixL2 node-shared create failed (%s / %s): %s", slab_path, meta_path, exc)
                        if meta_fd is not None:
                            try:
                                os.close(meta_fd)
                            except OSError:
                                pass
                            meta_fd = None
                        if slab_fd is not None:
                            try:
                                os.close(slab_fd)
                            except OSError:
                                pass
                            slab_fd = None

            node_collective.broadcast_int64(create_meta, src=0, out=create_meta)
            if int(create_meta[0]) != 1:
                return None

            local_open_ok = 1 if is_creator else 0
            if not is_creator:
                try:
                    slab_fd = os.open(slab_path, os.O_RDWR)
                    meta_fd = os.open(meta_path, os.O_RDWR)
                    st_s = os.fstat(slab_fd)
                    st_m = os.fstat(meta_fd)
                    if (
                        int(st_s.st_dev) == int(create_meta[1])
                        and int(st_s.st_ino) == int(create_meta[2])
                        and int(st_m.st_dev) == int(create_meta[3])
                        and int(st_m.st_ino) == int(create_meta[4])
                    ):
                        local_open_ok = 1
                    else:
                        logger.warning("HostPrefixL2 node-shared inode mismatch on dp_rank_in_node=%d", dp_rank_in_node)
                except OSError as exc:
                    logger.warning(
                        "HostPrefixL2 node-shared peer open failed on dp_rank_in_node=%d: %s", dp_rank_in_node, exc
                    )

            open_ok = int(node_collective.all_reduce_int64([local_open_ok], op="min")[0])
            # Unlink both zero-length rendezvous paths immediately BEFORE sizing/allocating bytes.
            unlink_ok = True
            if is_creator:
                for p, is_slab in ((slab_path, True), (meta_path, False)):
                    try:
                        os.unlink(p)
                        if is_slab:
                            unlinked_slab = True
                        else:
                            unlinked_meta = True
                    except FileNotFoundError:
                        if is_slab:
                            unlinked_slab = True
                        else:
                            unlinked_meta = True
                    except OSError as exc:
                        unlink_ok = False
                        logger.warning("HostPrefixL2 node-shared unlink failed (%s): %s", p, exc)

            if open_ok != 1:
                return None

            size_ok = np.zeros(3, dtype=np.int64)
            if is_creator and slab_fd is not None and meta_fd is not None and unlink_ok:
                try:
                    os.ftruncate(slab_fd, slab_bytes)
                    # F4: default posix_fallocate ON in node-shared mode (opt-out via PREALLOC=0)
                    # to eliminate late SIGBUS on tmpfs exhaustion and live first-touch minor page faults.
                    raw_prealloc = os.getenv("LIGHTLLM_HOST_PREFIX_L2_PREALLOC", "").strip()
                    do_prealloc = (raw_prealloc != "0") if raw_prealloc else True
                    if do_prealloc and hasattr(os, "posix_fallocate"):
                        os.posix_fallocate(slab_fd, 0, slab_bytes)
                    os.ftruncate(meta_fd, meta_bytes)
                    if do_prealloc and hasattr(os, "posix_fallocate"):
                        os.posix_fallocate(meta_fd, 0, meta_bytes)
                    meta_mm = mmap.mmap(meta_fd, meta_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
                    _NodeSharedL2Index.initialize_shm_buffer(
                        meta_mm,
                        num_pages=num_pages,
                        page_bytes=page_bytes,
                        num_ranks=dp_size_in_node,
                        hot_max_pages=hot_max_pages,
                        layout_fp=layout_fp,
                    )
                    # Initialize 64-byte read-only status beacon (active=0 until all ranks confirm map_ok).
                    try:
                        os.unlink(status_path)
                    except FileNotFoundError:
                        pass
                    except OSError:
                        pass
                    status_fd = os.open(status_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                    st_b = os.fstat(status_fd)
                    status_inode = (int(st_b.st_dev), int(st_b.st_ino))
                    os.ftruncate(status_fd, _STATUS_BEACON_BYTES)
                    status_mm = mmap.mmap(
                        status_fd, _STATUS_BEACON_BYTES, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE
                    )
                    s_arr = np.frombuffer(status_mm, dtype=np.int64, count=8, offset=0)
                    s_arr.fill(0)
                    s_arr[_STAT_MAGIC] = _STATUS_BEACON_MAGIC
                    s_arr[_STAT_ACTIVE] = 0
                    s_arr[_STAT_READY_PAGES] = 0
                    s_arr[_STAT_GENERATION] = 1
                    s_arr[_STAT_CAPACITY] = int(num_pages)
                    s_arr[_STAT_LEADER_PID] = int(os.getpid())
                    s_arr[_STAT_BIG_PAGE_TOKENS] = int(big_page_tokens)
                    s_arr[_STAT_INCARNATION] = int(nonce)
                    del s_arr
                    s_bloom = np.frombuffer(
                        status_mm,
                        dtype=np.uint64,
                        count=_STATUS_BLOOM_WORDS,
                        offset=_STATUS_BEACON_HEADER_BYTES,
                    )
                    s_bloom.fill(0)
                    del s_bloom
                    size_ok[0] = 1
                    size_ok[1] = status_inode[0]
                    size_ok[2] = status_inode[1]
                except Exception as exc:
                    logger.warning(
                        "HostPrefixL2 node-shared sizing/init failed (slab=%.2f GiB, meta=%.2f MiB): %s",
                        slab_bytes / (1024**3),
                        meta_bytes / (1024 * 1024),
                        exc,
                    )
            node_collective.broadcast_int64(size_ok, src=0, out=size_ok)
            if int(size_ok[0]) != 1:
                return None

            local_map_ok = 0
            try:
                prot_rw = mmap.PROT_READ | mmap.PROT_WRITE
                slab_mm = mmap.mmap(slab_fd, slab_bytes, flags=mmap.MAP_SHARED, prot=prot_rw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    slab_tensor = torch.frombuffer(slab_mm, dtype=torch.uint8).view(num_pages, page_bytes)
                if is_creator and config.advise_hugepage:
                    _try_advise_hugepage(slab_tensor)
                if meta_mm is None:
                    meta_mm = mmap.mmap(meta_fd, meta_bytes, flags=mmap.MAP_SHARED, prot=prot_rw)
                if not is_creator:
                    status_fd = os.open(status_path, os.O_RDWR)
                    st_b = os.fstat(status_fd)
                    if int(st_b.st_dev) != int(size_ok[1]) or int(st_b.st_ino) != int(size_ok[2]):
                        raise OSError("HostPrefixL2 node-shared status beacon inode mismatch")
                    status_mm = mmap.mmap(status_fd, _STATUS_BEACON_BYTES, flags=mmap.MAP_SHARED, prot=prot_rw)
                index_obj = _NodeSharedL2Index(
                    meta_fd=meta_fd,
                    meta_mm=meta_mm,
                    rank=dp_rank_in_node,
                    num_ranks=dp_size_in_node,
                    num_pages=num_pages,
                    page_bytes=page_bytes,
                    hot_max_pages=hot_max_pages,
                    layout_fp=layout_fp,
                    status_fd=status_fd,
                    status_mm=status_mm,
                    status_unlink_path=status_path if is_creator else None,
                    status_unlink_inode=status_inode if is_creator else None,
                )
                # Ownership of meta_fd, meta_mm, status_fd, status_mm transferred to index_obj.
                meta_fd = None
                meta_mm = None
                status_fd = None
                status_mm = None
                slab_obj = _SharedShmSlab(
                    fd=slab_fd,
                    mm=slab_mm,
                    tensor=slab_tensor,
                    num_pages=num_pages,
                    page_bytes=page_bytes,
                    is_leader=True,
                )
                # Ownership of slab_fd, slab_mm, slab_tensor transferred to slab_obj.
                slab_fd = None
                slab_mm = None
                slab_tensor = None
                local_map_ok = 1
            except Exception as exc:
                logger.warning("HostPrefixL2 node-shared mmap/index init failed on dp_rank_in_node=%d: %s", dp_rank_in_node, exc)

            map_ok = int(node_collective.all_reduce_int64([local_map_ok], op="min")[0])
            if map_ok != 1 or slab_obj is None or index_obj is None:
                return None

            if is_creator and index_obj._status_arr is not None:
                index_obj._status_arr[_STAT_ACTIVE] = 1

            bundle = cls(slab=slab_obj, index=index_obj)
            return bundle
        finally:
            if bundle is None:
                if slab_obj is not None:
                    try:
                        slab_obj.close()
                    except Exception:
                        pass
                if index_obj is not None:
                    try:
                        index_obj.close()
                    except Exception:
                        pass
                slab_tensor = None
                if slab_mm is not None:
                    try:
                        slab_mm.close()
                    except Exception:
                        pass
                if meta_mm is not None:
                    try:
                        meta_mm.close()
                    except Exception:
                        pass
                if status_mm is not None:
                    try:
                        status_mm.close()
                    except Exception:
                        pass
                if slab_fd is not None:
                    try:
                        os.close(slab_fd)
                    except OSError:
                        pass
                if meta_fd is not None:
                    try:
                        os.close(meta_fd)
                    except OSError:
                        pass
                if status_fd is not None:
                    try:
                        os.close(status_fd)
                    except OSError:
                        pass
                if is_creator:
                    if created_slab and not unlinked_slab:
                        try:
                            os.unlink(slab_path)
                        except OSError:
                            pass
                    if created_meta and not unlinked_meta:
                        try:
                            os.unlink(meta_path)
                        except OSError:
                            pass
                    if status_inode is not None:
                        try:
                            st = os.stat(status_path)
                            if (int(st.st_dev), int(st.st_ino)) == status_inode:
                                os.unlink(status_path)
                        except OSError:
                            pass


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
    budget_bytes: int = 64 * 1024 * 1024 * 1024  # 64 GiB per DP rank (or total node budget when node_shared=True)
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
    copy_workers: int = 0  # 0 => auto min(4, max(1, ring_slots))
    hot_evict_max_fraction: float = 0.25
    node_shared: bool = False
    node_budget_bytes: int = 0  # If > 0, total node-wide shared slab bytes; 0 => falls back to budget_bytes
    node_shared_eager_spill: bool = False  # Opt-in eager spill on cold HBM (default OFF)
    spill_policy: str = "victim_lru"  # "victim_lru" (exclusive victim cache), "hot_mru", or "fifo"
    victim_frontier_frac: float = 0.15  # Oldest HBM fraction eligible for proactive victim spill under victim_lru

    def __post_init__(self) -> None:
        if not 0.0 <= self.spill_start_free_frac <= 1.0:
            raise ValueError("spill_start_free_frac must be in [0, 1]")
        if min(self.max_spills_per_step, self.max_restores_per_step, self.max_spill_scan_per_step) < 1:
            raise ValueError("L2 per-step limits must be positive")
        if self.copy_workers < 0:
            raise ValueError(f"copy_workers must be >= 0, got {self.copy_workers}")
        if not 0.0 <= self.hot_evict_max_fraction <= 1.0:
            raise ValueError(f"hot_evict_max_fraction must be in [0, 1], got {self.hot_evict_max_fraction}")
        if self.node_budget_bytes < 0:
            raise ValueError(f"node_budget_bytes must be >= 0, got {self.node_budget_bytes}")
        if self.spill_policy not in ("victim_lru", "hot_mru", "fifo"):
            raise ValueError(f"spill_policy must be 'victim_lru', 'hot_mru', or 'fifo', got {self.spill_policy!r}")
        if not 0.0 < self.victim_frontier_frac <= 1.0:
            raise ValueError(f"victim_frontier_frac must be in (0, 1], got {self.victim_frontier_frac}")

    @property
    def effective_node_budget_bytes(self) -> int:
        return self.node_budget_bytes if self.node_budget_bytes > 0 else self.budget_bytes

    @property
    def effective_node_shared_eager_spill(self) -> bool:
        return bool(self.node_shared and self.node_shared_eager_spill)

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
        copy_workers = int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_COPY_WORKERS", "0") or "0")
        hot_evict_max_fraction = float(
            os.getenv("LIGHTLLM_HOST_PREFIX_L2_HOT_EVICT_MAX_FRACTION", "0.25") or "0.25"
        )
        node_shared = os.getenv(HOST_PREFIX_L2_NODE_SHARED_ENV, "0").strip() == "1"
        node_budget_bytes = 0
        node_shared_eager_spill = False
        # F10: parse/validate node-shared-only env vars ONLY when node_shared is actually enabled.
        if node_shared:
            raw_node_budget = os.getenv(HOST_PREFIX_L2_NODE_BUDGET_GB_ENV, "").strip()
            if raw_node_budget:
                node_budget_gb = float(raw_node_budget)
                if node_budget_gb <= 0.0:
                    raise ValueError(f"{HOST_PREFIX_L2_NODE_BUDGET_GB_ENV} must be > 0, got {node_budget_gb}")
                node_budget_bytes = int(node_budget_gb * 1024 * 1024 * 1024)
            raw_eager = os.getenv(HOST_PREFIX_L2_NODE_SHARED_EAGER_SPILL_ENV, "").strip()
            if raw_eager:
                node_shared_eager_spill = _read_bool_env(HOST_PREFIX_L2_NODE_SHARED_EAGER_SPILL_ENV, False)
        raw_spill_policy = (
            os.getenv("LIGHTLLM_HOST_PREFIX_L2_SPILL_POLICY", "victim_lru").strip().lower() or "victim_lru"
        )
        if raw_spill_policy not in ("victim_lru", "hot_mru", "fifo"):
            raise ValueError(
                f"LIGHTLLM_HOST_PREFIX_L2_SPILL_POLICY must be 'victim_lru', 'hot_mru', or 'fifo', got {raw_spill_policy!r}"
            )
        victim_frontier_frac = float(
            os.getenv("LIGHTLLM_HOST_PREFIX_L2_VICTIM_FRONTIER_FRAC", "0.15") or "0.15"
        )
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
            copy_workers=copy_workers,
            hot_evict_max_fraction=hot_evict_max_fraction,
            node_shared=node_shared,
            node_budget_bytes=node_budget_bytes,
            node_shared_eager_spill=node_shared_eager_spill,
            spill_policy=raw_spill_policy,
            victim_frontier_frac=victim_frontier_frac,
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
    def build(
        cls,
        att_state_manager,
        page_tokens: int,
        *,
        allow_non_leader_write: bool = False,
    ) -> "HostPrefixL2Layout":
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
                if not region.write_enabled and not allow_non_leader_write:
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
            if not region.write_enabled and not allow_non_leader_write:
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

    def fingerprint(self) -> int:
        """Return a deterministic signed int64 digest of ordered state/region geometry.

        Intentionally omits per-rank ``write_enabled`` because leader ranks are validated to
        cover every byte region with ``write_enabled=True`` while CP followers have
        ``write_enabled=False`` on replicated KV/SWA states.
        """
        h = hashlib.blake2b(digest_size=8)
        h.update(f"v1|pt={self.page_tokens}|pb={self.page_bytes}|".encode("utf-8"))
        for state, layout in self.full_layouts:
            state_type = state.get_state_type() if hasattr(state, "get_state_type") else type(state).__name__
            cfg = getattr(state, "config", None)
            layers = getattr(cfg, "logical_layer_groups", getattr(cfg, "logical_layer_ids", ()))
            h.update(
                f"F|{type(state).__name__}|{layout.state_name}|{state_type}|{layers}|"
                f"{layout.tokens_per_page}|{layout.byte_start}|{layout.byte_end}|".encode("utf-8")
            )
            for r in layout.regions:
                h.update(
                    f"R|{r.field}|{r.byte_start}|{r.byte_end}|{r.dtype}|{r.axes}|{r.shape}|{r.axis_mappings}|".encode(
                        "utf-8"
                    )
                )
        for spec in self.bounded_specs:
            state = spec.state
            state_type = state.get_state_type() if hasattr(state, "get_state_type") else type(state).__name__
            cfg = getattr(state, "config", None)
            layers = getattr(cfg, "logical_layer_ids", ())
            h.update(
                f"B|{type(state).__name__}|{spec.state_name}|{state_type}|{layers}|"
                f"{spec.byte_start}|{spec.byte_end}|{spec.shape}|{spec.dtype}|".encode("utf-8")
            )
        return struct.unpack("<q", h.digest())[0]


@dataclass
class _SlabSlotMeta:
    slot_id: int
    key: Optional[Tuple[int, int]] = None  # (page_hash, prefix_end_tokens)
    parent_key: Optional[Tuple[int, int]] = None
    parent_slot: int = -1
    child_slots: Set[int] = field(default_factory=set)
    lru_seq: int = 0
    generation: int = 0
    ready: bool = False
    pin_count: int = 0
    restore_hits: int = 0
    is_hot: bool = False


class HostPrefixL2Store:
    """In-process or node-shared unpinned host slab + bounded pinned DMA staging ring with pin-safe SLRU eviction."""

    def __init__(
        self,
        layout: HostPrefixL2Layout,
        config: HostPrefixL2Config,
        *,
        use_cuda_pin: bool,
        shared_slab: Optional[_SharedShmSlab] = None,
        is_leader: bool = True,
        node_shared_index: Optional[_NodeSharedL2Index] = None,
    ) -> None:
        self.layout = layout
        self.config = config
        self.page_bytes = layout.page_bytes
        self.is_leader = bool(is_leader)
        self._shared_index: Optional[_NodeSharedL2Index] = node_shared_index
        self.is_node_shared: bool = node_shared_index is not None
        if self.is_node_shared and shared_slab is None:
            raise ValueError("HostPrefixL2Store node_shared_index requires shared_slab")
        if shared_slab is not None:
            num_pages = shared_slab.num_pages
            assert shared_slab.page_bytes == self.page_bytes
            if node_shared_index is not None:
                assert node_shared_index.num_pages == num_pages
                assert node_shared_index.page_bytes == self.page_bytes
        elif config.max_pages_override > 0:
            num_pages = config.max_pages_override
        else:
            num_pages = config.budget_bytes // self.page_bytes
            if num_pages <= 0:
                raise ValueError(
                    f"HostPrefixL2 single page ({self.page_bytes}B) exceeds budget_bytes ({config.budget_bytes}B)"
                )
        self.num_pages = num_pages
        self.ring_slots = config.ring_slots
        self._generation: int = 1

        # Unpinned bulk slab: shared across CP or DP-node group when provided, else anonymous per-rank.
        if shared_slab is not None:
            self.slab = shared_slab.tensor
        else:
            self.slab = torch.empty((self.num_pages, self.page_bytes), dtype=torch.uint8, pin_memory=False)
            if config.advise_hugepage:
                _try_advise_hugepage(self.slab)

        # Tiny pre-pinned staging ring reused across spills and restores (per-rank local).
        self.ring_buffer = torch.empty(
            (self.ring_slots, self.page_bytes), dtype=torch.uint8, pin_memory=bool(use_cuda_pin)
        )
        self._free_ring_slots: collections.deque[int] = collections.deque(range(self.ring_slots))
        self._ring_in_use: Set[int] = set()

        owns_local_index = self.is_leader and not self.is_node_shared
        self._slots: List[_SlabSlotMeta] = (
            [_SlabSlotMeta(slot_id=i) for i in range(self.num_pages)] if owns_local_index else []
        )
        self._free_slab_slots: collections.deque[int] = (
            collections.deque(range(self.num_pages)) if owns_local_index else collections.deque()
        )
        # LRU index mapping (page_hash, prefix_end_tokens) -> slot_id (owned by leader only in private/CP mode).
        self._index: "collections.OrderedDict[Tuple[int, int], int]" = collections.OrderedDict()
        # Two-tier hit-protected LRU: newly spilled pages enter _cold_lru; pages that serve at
        # least one actual L2 restore hit promote into _hot_lru (capped at hot_evict_max_fraction
        # of num_pages) so 1-turn cold floods evict cold entries before reused prefixes.
        self._cold_lru: "collections.OrderedDict[Tuple[int, int], int]" = collections.OrderedDict()
        self._hot_lru: "collections.OrderedDict[Tuple[int, int], int]" = collections.OrderedDict()
        # Prefix-tree leaf-only eviction indexes (lru_seq -> slot_id): internal ancestor pages with
        # live children in the slab are never evicted ahead of their dependent tail pages, preventing
        # root-first decapitation and unreachable zombie tails.
        self._cold_leaf_lru: SortedDict[int, int] = SortedDict()
        self._hot_leaf_lru: SortedDict[int, int] = SortedDict()
        self._orphan_children: Dict[Tuple[int, int], Set[int]] = {}
        self._lru_seq_counter: int = 0
        hot_frac = max(0.0, min(0.75, float(config.hot_evict_max_fraction)))
        self._hot_max_pages: int = int(self.num_pages * hot_frac) if (hot_frac > 0.0 and self.num_pages >= 8) else 0
        self._lock = threading.Lock()
        self._ready_count = 0

    @property
    def generation(self) -> int:
        if self._shared_index is not None:
            return self._shared_index.generation
        return self._generation

    @generation.setter
    def generation(self, value: int) -> None:
        self._generation = int(value)

    def get_evictions_total(self) -> int:
        if self._shared_index is not None:
            return self._shared_index.get_evictions_total()
        return 0

    def has_ready_entries(self) -> bool:
        if self._shared_index is not None:
            return self._shared_index.has_ready_entries()
        return self._ready_count > 0

    @property
    def ready_page_count(self) -> int:
        if self._shared_index is not None:
            return self._shared_index.ready_page_count
        return self._ready_count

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
        if self._shared_index is not None:
            return self._shared_index.contains_key(key)
        with self._lock:
            slot_id = self._index.get(key)
            if slot_id is None:
                return False
            meta = self._slots[slot_id]
            return meta.generation == self._generation

    def is_key_ready(self, key: Tuple[int, int]) -> bool:
        """O(1) promotion-neutral check whether ``key`` is ready to restore in the current generation."""
        if self._shared_index is not None:
            return self._shared_index.is_key_ready(key)
        with self._lock:
            slot_id = self._index.get(key)
            if slot_id is None:
                return False
            meta = self._slots[slot_id]
            return meta.ready and meta.generation == self._generation

    def ready_prefix_end(self, keys: Sequence[Tuple[int, int]]) -> int:
        """Promotion-neutral, pin-free check returning the deepest contiguous ready ``prefix_end`` (or 0)."""
        if self._shared_index is not None:
            return self._shared_index.ready_prefix_end(keys)
        end = 0
        with self._lock:
            gen = self._generation
            for key in keys:
                slot_id = self._index.get(key)
                if slot_id is None:
                    break
                meta = self._slots[slot_id]
                if not meta.ready or meta.generation != gen:
                    break
                end = int(key[1])
        return end

    def touch_key(self, key: Tuple[int, int]) -> bool:
        """Return True if ``key`` is already indexed in current generation, refreshing LRU if ready."""
        if self._shared_index is not None:
            return self._shared_index.contains_or_touch_key(key)
        with self._lock:
            slot_id = self._index.get(key)
            if slot_id is None:
                return False
            meta = self._slots[slot_id]
            if meta.generation != self._generation:
                return False
            if meta.ready:
                self._index.move_to_end(key)
                if meta.is_hot:
                    if key in self._hot_lru:
                        self._hot_lru.move_to_end(key)
                elif key in self._cold_lru:
                    self._cold_lru.move_to_end(key)
                self._bump_lru_seq_locked(slot_id)
            return True

    def is_key_slot_ready_lockfree(self, key: Tuple[int, int], slot_id: int, generation: int, version: int) -> bool:
        if self._shared_index is not None:
            return self._shared_index.is_key_slot_ready_lockfree(key, slot_id, generation, version)
        return self.is_key_ready(key)

    def get_slot_version_lockfree(self, slot_id: int) -> int:
        if self._shared_index is not None:
            return self._shared_index.get_slot_version_lockfree(slot_id)
        return 0

    def lookup_for_spill_dedup(
        self, key: Tuple[int, int], *, touch: bool = True
    ) -> Tuple[bool, bool, bool, int, int, int, int]:
        """Spill deduplication check returning ``(present, is_foreign, is_ready, gen, evict_total, slot_id, slot_ver)``."""
        if self._shared_index is not None:
            return self._shared_index.lookup_for_spill_dedup(key, touch=touch)
        with self._lock:
            slot_id = self._index.get(key)
            if slot_id is None:
                return False, False, False, 0, 0, -1, -1
            meta = self._slots[slot_id]
            if meta.generation != self._generation:
                return False, False, False, 0, 0, -1, -1
            if meta.ready and touch:
                self._index.move_to_end(key)
                if meta.is_hot:
                    if key in self._hot_lru:
                        self._hot_lru.move_to_end(key)
                elif key in self._cold_lru:
                    self._cold_lru.move_to_end(key)
                self._bump_lru_seq_locked(slot_id)
            return True, False, bool(meta.ready), self._generation, 0, int(slot_id), 0

    def contains_or_touch_key_ex(self, key: Tuple[int, int]) -> Tuple[bool, bool, bool, int, int]:
        """Check if ``key`` is indexed returning ``(present, is_foreign, is_ready, gen, evict_total)``."""
        present, is_foreign, is_ready, gen, evict_total, _slot_id, _slot_ver = self.lookup_for_spill_dedup(
            key, touch=True
        )
        return present, is_foreign, is_ready, gen, evict_total

    def contains_or_touch_key(self, key: Tuple[int, int]) -> bool:
        """Check if ``key`` is already indexed; touches recency on READY hit."""
        present, _is_foreign, _is_ready, _gen, _evict = self.contains_or_touch_key_ex(key)
        return present

    def _next_lru_seq_locked(self) -> int:
        self._lru_seq_counter += 1
        return self._lru_seq_counter

    def _remove_from_leaf_lrus_locked(self, meta: _SlabSlotMeta) -> None:
        seq = meta.lru_seq
        if seq <= 0:
            return
        if self._cold_leaf_lru.get(seq) == meta.slot_id:
            del self._cold_leaf_lru[seq]
        if self._hot_leaf_lru.get(seq) == meta.slot_id:
            del self._hot_leaf_lru[seq]

    def _sync_leaf_membership_locked(self, slot_id: int) -> None:
        meta = self._slots[slot_id]
        self._remove_from_leaf_lrus_locked(meta)
        if meta.key is None or meta.child_slots:
            return
        if meta.lru_seq <= 0:
            meta.lru_seq = self._next_lru_seq_locked()
        if meta.is_hot:
            self._hot_leaf_lru[meta.lru_seq] = slot_id
        else:
            self._cold_leaf_lru[meta.lru_seq] = slot_id

    def _bump_lru_seq_locked(self, slot_id: int) -> None:
        meta = self._slots[slot_id]
        self._remove_from_leaf_lrus_locked(meta)
        meta.lru_seq = self._next_lru_seq_locked()
        self._sync_leaf_membership_locked(slot_id)

    def _link_slot_tree_locked(
        self,
        slot_id: int,
        key: Tuple[int, int],
        parent_key: Optional[Tuple[int, int]],
    ) -> None:
        meta = self._slots[slot_id]
        # Enforce strict prefix-length monotonicity (parent_end < key_end) so cycles are impossible.
        valid_parent = (
            parent_key
            if (parent_key is not None and parent_key != key and int(parent_key[1]) < int(key[1]))
            else None
        )
        meta.parent_key = valid_parent
        meta.parent_slot = -1
        meta.child_slots.clear()

        orphans = self._orphan_children.pop(key, None)
        if orphans:
            for child_sid in orphans:
                cmeta = self._slots[child_sid]
                if (
                    cmeta.key is not None
                    and self._index.get(cmeta.key) == child_sid
                    and cmeta.parent_key == key
                    and cmeta.parent_slot == -1
                ):
                    cmeta.parent_slot = slot_id
                    meta.child_slots.add(child_sid)

        if valid_parent is not None:
            parent_sid = self._index.get(valid_parent)
            if parent_sid is not None and parent_sid != slot_id and self._slots[parent_sid].key == valid_parent:
                pmeta = self._slots[parent_sid]
                meta.parent_slot = parent_sid
                pmeta.child_slots.add(slot_id)
                self._sync_leaf_membership_locked(parent_sid)
            else:
                self._orphan_children.setdefault(valid_parent, set()).add(slot_id)

        meta.lru_seq = self._next_lru_seq_locked()
        self._sync_leaf_membership_locked(slot_id)

    def _unlink_slot_tree_locked(self, slot_id: int) -> None:
        meta = self._slots[slot_id]
        self._remove_from_leaf_lrus_locked(meta)

        if meta.parent_slot >= 0:
            parent_sid = meta.parent_slot
            pmeta = self._slots[parent_sid]
            pmeta.child_slots.discard(slot_id)
            meta.parent_slot = -1
            if pmeta.key is not None and self._index.get(pmeta.key) == parent_sid:
                self._sync_leaf_membership_locked(parent_sid)
        elif meta.parent_key is not None:
            orphans = self._orphan_children.get(meta.parent_key)
            if orphans is not None:
                orphans.discard(slot_id)
                if not orphans:
                    del self._orphan_children[meta.parent_key]

        if meta.child_slots:
            for child_sid in list(meta.child_slots):
                cmeta = self._slots[child_sid]
                if cmeta.parent_slot == slot_id:
                    cmeta.parent_slot = -1
                    if (
                        cmeta.key is not None
                        and self._index.get(cmeta.key) == child_sid
                        and cmeta.parent_key is not None
                    ):
                        self._orphan_children.setdefault(cmeta.parent_key, set()).add(child_sid)
            meta.child_slots.clear()

        meta.parent_key = None
        meta.lru_seq = 0

    def reserve_write_slot_info(
        self,
        key: Tuple[int, int],
        *,
        parent_key: Optional[Tuple[int, int]] = None,
        touch_existing: bool = True,
    ) -> Tuple[Optional[int], int, bool, bool, bool, int]:
        """Reserve & pin a slab slot returning ``(slot_id, gen, is_dedup, is_foreign, is_ready, evict_total)``."""
        if self._shared_index is not None:
            return self._shared_index.reserve_write_slot_info(key, touch_existing=touch_existing)
        with self._lock:
            existing = self._index.get(key)
            if existing is not None:
                meta = self._slots[existing]
                return None, self._generation, True, False, bool(meta.ready), 0
            valid_parent = (
                parent_key
                if (parent_key is not None and parent_key != key and int(parent_key[1]) < int(key[1]))
                else None
            )
            slot_id = self._alloc_or_evict_slab_slot_locked(
                exclude_key=valid_parent,
                require_parent_resident=(valid_parent is not None),
            )
            if slot_id is None:
                return None, 0, False, False, False, 0
            meta = self._slots[slot_id]
            meta.key = key
            meta.generation = self._generation
            meta.ready = False
            meta.pin_count += 1
            meta.restore_hits = 0
            meta.is_hot = False
            self._index[key] = slot_id
            self._cold_lru[key] = slot_id
            self._link_slot_tree_locked(slot_id, key, valid_parent)
            return slot_id, meta.generation, False, False, False, 0

    def reserve_write_slot_ex(
        self,
        key: Tuple[int, int],
        *,
        parent_key: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[int], int, bool]:
        """Reserve & pin a slab slot for writing ``key``. Returns ``(slot_id, generation, is_dedup)``."""
        slot_id, gen, is_dedup, _is_foreign, _is_ready, _evict = self.reserve_write_slot_info(
            key, parent_key=parent_key
        )
        return slot_id, (gen if slot_id is not None else 0), is_dedup

    def reserve_write_slot(
        self,
        key: Tuple[int, int],
        *,
        parent_key: Optional[Tuple[int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """Reserve & pin a slab slot for writing ``key``. Returns ``(slot_id, generation)`` or None."""
        slot_id, gen, _is_dedup = self.reserve_write_slot_ex(key, parent_key=parent_key)
        if slot_id is None:
            return None
        return slot_id, gen

    def finish_write_slot(self, slot_id: int, generation: int, success: bool) -> Tuple[bool, int, int]:
        if self._shared_index is not None:
            return self._shared_index.finish_write_slot(slot_id, generation, success)
        with self._lock:
            meta = self._slots[slot_id]
            meta.pin_count = max(0, meta.pin_count - 1)
            committed = False
            if success and meta.generation == generation and generation == self._generation:
                if not meta.ready:
                    self._ready_count += 1
                meta.ready = True
                if meta.key is not None and self._index.get(meta.key) == slot_id:
                    self._index.move_to_end(meta.key)
                    if meta.is_hot:
                        self._hot_lru.move_to_end(meta.key)
                    elif meta.key in self._cold_lru:
                        self._cold_lru.move_to_end(meta.key)
                    self._bump_lru_seq_locked(slot_id)
                committed = True
            else:
                # Failed or flushed while writing: unlink and return to free list when unpinned.
                self._unlink_slot_tree_locked(slot_id)
                if meta.key is not None and self._index.get(meta.key) == slot_id:
                    del self._index[meta.key]
                    self._cold_lru.pop(meta.key, None)
                    self._hot_lru.pop(meta.key, None)
                if meta.ready:
                    self._ready_count = max(0, self._ready_count - 1)
                meta.key = None
                meta.ready = False
                meta.restore_hits = 0
                meta.is_hot = False
                if meta.pin_count == 0:
                    self._free_slab_slots.append(slot_id)
            return committed, self._generation, 0

    def lookup_and_pin_prefix_ex(
        self, keys: List[Tuple[int, int]]
    ) -> List[Tuple[Tuple[int, int], int, int, int]]:
        """Lookup and pin contiguous READY prefix returning ``[(key, slot_id, generation, owner_rank), ...]``."""
        if self._shared_index is not None:
            return self._shared_index.lookup_and_pin_prefix_ex(keys)
        return [(k, s, g, -1) for k, s, g in self.lookup_and_pin_prefix(keys)]

    def record_committed_restore_hits(self, cross_rank_pages: int, same_rank_pages: int) -> None:
        if self._shared_index is not None:
            self._shared_index.record_committed_restore_hits(cross_rank_pages, same_rank_pages)

    def lookup_and_pin_prefix(self, keys: List[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], int, int]]:
        """Lookup a contiguous prefix of ready keys and pin their slab slots (promotion-neutral).

        Stops at the first missing or non-ready key. Returns ``[(key, slot_id, generation), ...]``.
        LRU/hot-tier promotion is deferred to ``promote_prefix_keys`` once a restore is admitted so
        rejected or truncated probes under KV pressure never displace genuinely restored hot prefixes.
        """
        if self._shared_index is not None:
            return self._shared_index.lookup_and_pin_prefix(keys)
        pinned: List[Tuple[Tuple[int, int], int, int]] = []
        with self._lock:
            gen = self._generation
            for key in keys:
                slot_id = self._index.get(key)
                if slot_id is None:
                    break
                meta = self._slots[slot_id]
                if not meta.ready or meta.generation != gen:
                    break
                meta.pin_count += 1
                pinned.append((key, slot_id, gen))
        return pinned

    def promote_prefix_keys(
        self, keys: List[Tuple[int, int]], generation: Optional[int] = None
    ) -> Tuple[int, int]:
        """Promote actually admitted/restored prefix keys in LRU / two-tier SLRU (root-MRU order).

        Returns ``(cross_rank_hits, same_rank_hits)``.
        """
        if self._shared_index is not None:
            return self._shared_index.promote_prefix_keys(keys, generation=generation)
        if not keys:
            return 0, 0
        with self._lock:
            gen = self._generation
            if generation is not None and generation != gen:
                return 0, 0
            valid: List[Tuple[Tuple[int, int], int]] = []
            for key in keys:
                slot_id = self._index.get(key)
                if slot_id is None:
                    continue
                meta = self._slots[slot_id]
                if not meta.ready or meta.generation != gen:
                    continue
                meta.restore_hits += 1
                self._index.move_to_end(key)
                if self._hot_max_pages <= 0 and key in self._cold_lru:
                    self._cold_lru.move_to_end(key)
                valid.append((key, slot_id))
            if self._hot_max_pages > 0 and valid:
                # Promote deepest pages first so shallow/root ancestor pages sit at the MRU end
                # of _hot_lru and receive newer lru_seq than their dependent tail pages.
                for key, slot_id in reversed(valid):
                    meta = self._slots[slot_id]
                    if meta.is_hot:
                        self._hot_lru.move_to_end(key)
                    else:
                        self._cold_lru.pop(key, None)
                        meta.is_hot = True
                        self._hot_lru[key] = slot_id
                    self._bump_lru_seq_locked(slot_id)
                while len(self._hot_lru) > self._hot_max_pages:
                    old_key, old_slot_id = self._hot_lru.popitem(last=False)
                    old_meta = self._slots[old_slot_id]
                    old_meta.is_hot = False
                    if self._index.get(old_key) == old_slot_id:
                        self._cold_lru[old_key] = old_slot_id
                        self._sync_leaf_membership_locked(old_slot_id)
            elif valid:
                for _key, slot_id in reversed(valid):
                    self._bump_lru_seq_locked(slot_id)
            return 0, len(valid)

    def unpin_read_slot(self, slot_id: int) -> None:
        if self._shared_index is not None:
            self._shared_index.unpin_read_slot(slot_id)
            return
        with self._lock:
            meta = self._slots[slot_id]
            meta.pin_count = max(0, meta.pin_count - 1)
            if meta.pin_count == 0 and meta.key is None:
                self._free_slab_slots.append(slot_id)

    def invalidate_all(self) -> int:
        """Bump generation and drop all indexed entries; pinned slots recycle once unpinned."""
        if self._shared_index is not None:
            return self._shared_index.invalidate_all()
        with self._lock:
            self._generation += 1
            for key, slot_id in list(self._index.items()):
                meta = self._slots[slot_id]
                meta.key = None
                meta.parent_key = None
                meta.parent_slot = -1
                meta.child_slots.clear()
                meta.lru_seq = 0
                meta.ready = False
                meta.restore_hits = 0
                meta.is_hot = False
                if meta.pin_count == 0:
                    self._free_slab_slots.append(slot_id)
            self._index.clear()
            self._cold_lru.clear()
            self._hot_lru.clear()
            self._cold_leaf_lru.clear()
            self._hot_leaf_lru.clear()
            self._orphan_children.clear()
            self._ready_count = 0
            return self._generation

    def reclaim_dead_ranks(self) -> int:
        if self._shared_index is not None:
            return self._shared_index.reclaim_dead_ranks()
        return 0

    def get_shared_stats(self) -> Dict[str, int]:
        if self._shared_index is not None:
            return self._shared_index.get_shared_stats()
        return {
            "num_pages": self.num_pages,
            "ready_count": self._ready_count,
            "writing_count": 0,
            "free_count": len(self._free_slab_slots),
            "evictions_total": 0,
            "dedup_skips_total": 0,
            "foreign_dedup_skips_total": 0,
            "same_rank_dedup_skips_total": 0,
            "cross_rank_restore_hits_total": 0,
            "same_rank_restore_hits_total": 0,
            "spills_completed_total": 0,
            "dead_rank_reclaims_total": 0,
        }

    def _alloc_or_evict_slab_slot_locked(
        self,
        *,
        exclude_key: Optional[Tuple[int, int]] = None,
        require_parent_resident: bool = False,
    ) -> Optional[int]:
        if self._free_slab_slots:
            return self._free_slab_slots.popleft()
        # Never evict reachable resident pages to admit a child page whose parent is not resident
        # (e.g. descendants of a rejected spill on an over-capacity chain would otherwise evict
        # the usable prefix and leave unreachable orphans in the slab).
        if require_parent_resident and (exclude_key is None or exclude_key not in self._index):
            return None
        # Evict oldest unpinned cold LEAF first (preserving ancestors of resident tail pages and
        # hot restore-hit prefixes); fall back to oldest unpinned hot LEAF if all cold leaves are
        # pinned/excluded.
        for leaf_lru in (self._cold_leaf_lru, self._hot_leaf_lru):
            stale_seqs: List[int] = []
            chosen_slot: Optional[int] = None
            for seq, slot_id in leaf_lru.items():
                meta = self._slots[slot_id]
                if meta.key is None or self._index.get(meta.key) != slot_id or meta.child_slots:
                    stale_seqs.append(seq)
                    continue
                if meta.pin_count == 0 and (exclude_key is None or meta.key != exclude_key):
                    chosen_slot = slot_id
                    break
            for seq in stale_seqs:
                leaf_lru.pop(seq, None)
            if chosen_slot is not None:
                meta = self._slots[chosen_slot]
                key = meta.key
                self._unlink_slot_tree_locked(chosen_slot)
                if key is not None:
                    self._index.pop(key, None)
                    self._cold_lru.pop(key, None)
                    self._hot_lru.pop(key, None)
                meta.key = None
                if meta.ready:
                    self._ready_count = max(0, self._ready_count - 1)
                meta.ready = False
                meta.restore_hits = 0
                meta.is_hot = False
                return chosen_slot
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
    txid: int = 0


@dataclass
class _CpPeerSpillPin:
    txid: int
    node: object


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
    done_event: Optional[torch.cuda.Event] = None
    stage: str = "queued"  # queued -> cpu_copy -> h2d_copy -> done | aborted
    cuda_submitted: bool = False
    source_owner_rank: int = -1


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
    txid: int = 0
    local_failed: bool = False
    published_count: int = 0
    published_end: int = 0


class HostPrefixL2Manager:
    """In-process Host-DRAM L2 manager wired into ModeBackend's serialized scheduler phase.

    Supports both single-rank DP (``dp_world_size == 1``) and opt-in DeepSeek-V4.1 Prefill CP
    (``dp_world_size > 1`` with ``LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP=1``), sharing one Host-DRAM
    slab per CP group with leader-only spilling and lockstep CP-group collective agreement.
    """

    def __init__(
        self,
        backend,
        config: Optional[HostPrefixL2Config] = None,
        *,
        cp_collective=None,
        owns_cp_collective: bool = False,
        shared_slab: Optional[_SharedShmSlab] = None,
        node_shared_index: Optional[_NodeSharedL2Index] = None,
        cp_rank: int = 0,
        cp_size: int = 1,
        layout: Optional[HostPrefixL2Layout] = None,
    ) -> None:
        self.backend = backend
        self.config = config or HostPrefixL2Config.from_env()
        self.radix_cache = backend.radix_cache
        self.att_state_manager = backend.model.att_state_manager
        self._cp_size = max(1, int(cp_size))
        self._cp_rank = int(cp_rank) if self._cp_size > 1 else 0
        self._is_cp_mode = self._cp_size > 1
        self._is_cp_leader = self._cp_rank == 0
        self._cp_collective = cp_collective if self._is_cp_mode else None
        self._owns_cp_collective = bool(owns_cp_collective) if self._is_cp_mode else False
        self._node_shared_index: Optional[_NodeSharedL2Index] = (
            node_shared_index if not self._is_cp_mode else None
        )
        self._is_node_shared = self._node_shared_index is not None
        self._shared_slab: Optional[_SharedShmSlab] = (
            shared_slab if (self._is_cp_mode or self._is_node_shared) else None
        )
        if self._is_cp_mode and (self._cp_collective is None or self._shared_slab is None):
            raise ValueError("HostPrefixL2 CP mode requires both cp_collective and shared_slab")
        if self._is_node_shared and self._shared_slab is None:
            raise ValueError("HostPrefixL2 node-shared mode requires both shared_slab and node_shared_index")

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
        self.layout = (
            layout
            if layout is not None
            else HostPrefixL2Layout.build(
                self.att_state_manager,
                page_tokens=self.big_page_tokens,
                allow_non_leader_write=(self._is_cp_mode and not self._is_cp_leader),
            )
        )
        self.store = HostPrefixL2Store(
            self.layout,
            self.config,
            use_cuda_pin=self.use_cuda,
            shared_slab=self._shared_slab,
            is_leader=self._is_cp_leader,
            node_shared_index=self._node_shared_index,
        )
        if self.use_cuda:
            index_shape = (self.store.ring_slots, self.big_page_tokens)
            self._ring_idx_cpu = torch.empty(index_shape, device="cpu", dtype=torch.int64, pin_memory=True)
            self._ring_idx_gpu = torch.empty(index_shape, device="cuda", dtype=torch.int64)

        self._d2h_stream = torch.cuda.Stream() if (self.use_cuda and self._is_cp_leader) else None
        self._h2d_stream = torch.cuda.Stream() if self.use_cuda else None
        self._copy_workers = (
            int(self.config.copy_workers)
            if int(self.config.copy_workers) > 0
            else min(4, max(1, int(self.store.ring_slots)))
        )
        self._executor = ThreadPoolExecutor(max_workers=self._copy_workers, thread_name_prefix="host_prefix_l2")
        # Share radix_cache._l2_flush_lock so public flush_cache() (deque clear + callback +
        # radix eviction) is strictly serialized with scheduler L2 polls and spills.
        self._op_lock = getattr(self.radix_cache, "_l2_flush_lock", None) or threading.RLock()

        self._inflight_spills: List[_InflightSpill] = []
        self._cp_peer_spill_pins: Dict[int, _CpPeerSpillPin] = {}
        self._inflight_restores: List[_InflightRestore] = []
        self._waiting_req_ids: Dict[int, _InflightRestore] = {}
        # Single-DP verified L2 hits deferred for 1+ steps when max_restores_per_step or ring_slots
        # is temporarily saturated by active restores, preventing premature cold prefill start.
        # OrderedDict preserves fair round-robin revalidation order: req_id -> (started_at_monotonic, target_end_tokens).
        self._deferred_restore_waiters: "collections.OrderedDict[int, Tuple[float, int]]" = collections.OrderedDict()
        self._restore_scan_offset = 0
        self._timed_out_req_targets: Dict[int, int] = {}
        self._rematch_needed: bool = False
        self._closed: bool = False
        self._cp_tick: int = 0
        self._next_txid: int = 1
        self._cp_frame_buf = np.zeros(_CP_FRAME_LEN, dtype=np.int64) if self._is_cp_mode else None

        # Metrics counters (read-only telemetry).
        self._dp_rank_in_node: int = int(getattr(backend, "dp_rank_in_node", 0))
        self.spills_completed: int = 0
        self.spills_dropped: int = 0
        self.spill_dedup_skips: int = 0
        self.spill_foreign_dedup_skips: int = 0
        self.spill_same_rank_dedup_skips: int = 0
        self.restores_completed: int = 0
        self.restored_tokens_total: int = 0
        self.cross_rank_restore_hits: int = 0
        self.cross_rank_restored_tokens_total: int = 0

        # F1: lock-free per-rank already-spilled key cache (key -> (gen, slot_id, slot_version))
        # verified via seqlock slot_version reads so unrelated L2 evictions NEVER invalidate it
        # and HBM-resident pages never hammer fcntl.flock or poison L2 LRU!
        self._known_spilled_gen: int = self.store.generation
        self._known_spilled_evictions: int = self.store.get_evictions_total()
        self._known_spilled_keys: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        self._known_spilled_max_entries: int = max(4096, int(self.store.num_pages) * 2)

        self.cluster = None
        if self._is_node_shared and os.getenv("LIGHTLLM_CLUSTER_L2_NODES"):
            from lightllm.common.kv_cache.cluster_l2 import ClusterConfig, ClusterL2

            self.cluster = ClusterL2(
                self.store, ClusterConfig.from_env(), os.environ["LIGHTLLM_CLUSTER_L2_NODE"], self._dp_rank_in_node == 0
            )

        # Hook flush_cache on radix_cache so cache flushes invalidate host L2 immediately.
        self.radix_cache.register_flush_callback(self.on_flush_cache)

        slab_kind = "node-shared" if self._is_node_shared else ("cp-shared" if self._is_cp_mode else "private")
        logger.info(
            "HostPrefixL2Manager initialized: cp=%d/%d node_shared=%s dp_rank_in_node=%d pages=%d page_bytes=%d "
            "(%.2f MiB/page, %.2f GiB %s slab) ring_slots=%d copy_workers=%d min_tokens=%d "
            "spill_start_free_frac=%.2f eager_spill=%s spill_policy=%s victim_frontier_frac=%.2f "
            "max_spills_per_step=%d max_restores_per_step=%d "
            "hot_evict_max_frac=%.2f advise_hugepage=%s",
            self._cp_rank,
            self._cp_size,
            self._is_node_shared,
            int(getattr(backend, "dp_rank_in_node", 0)),
            self.store.num_pages,
            self.layout.page_bytes,
            self.layout.page_bytes / (1024 * 1024),
            (self.store.num_pages * self.layout.page_bytes) / (1024**3),
            slab_kind,
            self.store.ring_slots,
            self._copy_workers,
            self.config.min_tokens,
            self.config.spill_start_free_frac,
            self.config.effective_node_shared_eager_spill if self._is_node_shared else False,
            self.config.spill_policy,
            self.config.victim_frontier_frac,
            self.config.max_spills_per_step,
            self.config.max_restores_per_step,
            self.config.hot_evict_max_fraction,
            self.config.advise_hugepage,
        )

    def get_telemetry_snapshot(self) -> Dict[str, int]:
        """Return an O(1) pure-CPU telemetry snapshot (zero GPU syncs) for PrefillTimeLog."""
        snap = {
            "l2_spills_total": int(self.spills_completed),
            "l2_spills_dropped_total": int(self.spills_dropped),
            "l2_restores_total": int(self.restores_completed),
            "l2_restored_toks_total": int(self.restored_tokens_total),
            "l2_pages_used": int(self.store.ready_page_count),
            "l2_waiters": int(len(self._waiting_req_ids) + len(self._deferred_restore_waiters)),
            "l2_node_shared": 1 if self._is_node_shared else 0,
            "l2_dedup_skips_total": int(self.spill_dedup_skips),
            "l2_foreign_dedup_skips_total": int(self.spill_foreign_dedup_skips),
            "l2_same_rank_dedup_skips_total": int(self.spill_same_rank_dedup_skips),
            "l2_cross_rank_restore_hits_total": int(self.cross_rank_restore_hits),
            "l2_cross_rank_restored_toks_total": int(self.cross_rank_restored_tokens_total),
        }
        if self._is_node_shared:
            sh = self.store.get_shared_stats()
            snap["l2_shared_pages_used"] = int(sh["ready_count"])
            snap["l2_shared_pages_capacity"] = int(sh["num_pages"])
            snap["l2_shared_spills_total"] = int(sh["spills_completed_total"])
            snap["l2_shared_evictions_total"] = int(sh["evictions_total"])
            snap["l2_shared_dedup_skips_total"] = int(sh["dedup_skips_total"])
            snap["l2_shared_foreign_dedup_skips_total"] = int(sh["foreign_dedup_skips_total"])
            snap["l2_shared_same_rank_dedup_skips_total"] = int(sh["same_rank_dedup_skips_total"])
            snap["l2_shared_cross_rank_restore_hits_total"] = int(sh["cross_rank_restore_hits_total"])
            snap["l2_shared_dead_rank_reclaims_total"] = int(sh["dead_rank_reclaims_total"])
        else:
            snap["l2_shared_pages_used"] = 0
            snap["l2_shared_pages_capacity"] = 0
            snap["l2_shared_spills_total"] = 0
            snap["l2_shared_evictions_total"] = 0
            snap["l2_shared_dedup_skips_total"] = 0
            snap["l2_shared_foreign_dedup_skips_total"] = 0
            snap["l2_shared_same_rank_dedup_skips_total"] = 0
            snap["l2_shared_cross_rank_restore_hits_total"] = 0
            snap["l2_shared_dead_rank_reclaims_total"] = 0
        if self.cluster is not None:
            snap.update(l2_cluster_imported=self.cluster.imported, l2_cluster_exported=self.cluster.exported,
                        l2_cluster_failures=self.cluster.failures, l2_cluster_misses=self.cluster.misses)
        return snap

    @property
    def is_cp_mode(self) -> bool:
        return self._is_cp_mode

    @property
    def is_node_shared(self) -> bool:
        return self._is_node_shared

    @classmethod
    def _check_common_eligibility(cls, backend, args) -> Tuple[bool, int, str]:
        decode_export = getattr(args, "run_mode", "") == "decode" and os.getenv("LIGHTLLM_CLUSTER_L2_DECODE_DELTA") == "1"
        if getattr(args, "run_mode", "") not in ("prefill", "normal") and not decode_export:
            return False, 0, f"unsupported run_mode={getattr(args, 'run_mode', None)!r}"
        if not getattr(backend, "is_hybrid_att_model", False) or backend.radix_cache is None:
            return False, 0, "requires HybridAttPagedRadixCache"
        if getattr(args, "enable_cpu_cache", False):
            return False, 0, "incompatible with --enable_cpu_cache"
        if getattr(args, "enable_prompt_logprobs", False) or getattr(args, "enable_return_routed_experts", False):
            return False, 0, "capture-enabled deployment (prompt_logprobs/routed_experts) unsupported in v1"
        att_mgr = getattr(getattr(backend, "model", None), "att_state_manager", None)
        big_alloc = getattr(att_mgr, "bounded_att_big_page_allocator", None) if att_mgr is not None else None
        big_cap = getattr(big_alloc, "capacity", getattr(big_alloc, "size", 0)) if big_alloc is not None else 0
        if big_alloc is None or int(big_cap) <= 0:
            return False, 0, "bounded_att_big_page_allocator unavailable or zero capacity"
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
            return (
                False,
                0,
                f"big_page_tokens={big_page_tokens} incompatible with max_req_total_len={max_req_total_len} / "
                f"total_token_num={total_token_num}",
            )
        return True, big_page_tokens, ""

    @classmethod
    def _maybe_create_cp(
        cls,
        backend,
        cfg: HostPrefixL2Config,
        *,
        cp_collective=None,
        shm_dir: Optional[str] = None,
    ) -> Optional["HostPrefixL2Manager"]:
        import torch.distributed as dist

        from lightllm.distributed.shm_collectives import ShmNodeCollective, is_shm_node_collectives_enabled
        from lightllm.models.deepseek_v41.prefill_cp import is_deepseek_v41_prefill_cp_enabled

        args = backend.args
        dp_world_size = int(getattr(backend, "dp_world_size", 1))
        rank_in_dp = int(getattr(backend, "rank_in_dp", 0))
        dp_rank_in_node = int(getattr(backend, "dp_rank_in_node", 0))
        dp_size_in_node = int(getattr(backend, "dp_size_in_node", 1))
        nnodes = int(getattr(backend, "nnodes", getattr(args, "nnodes", 1)) or 1)
        allow_cp = os.getenv("LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP", "0").strip() == "1"
        if not allow_cp:
            logger.warning(
                "HostPrefixL2 disabled: requires dp_world_size == 1 (got %s; "
                "set LIGHTLLM_HOST_PREFIX_L2_ALLOW_CP=1 for DeepSeek-V4.1 Prefill CP)",
                dp_world_size,
            )
            return None

        local_ok = True
        reason = ""
        ok_common, big_page_tokens, common_reason = cls._check_common_eligibility(backend, args)
        if not ok_common:
            local_ok = False
            reason = common_reason
        elif nnodes != 1:
            local_ok = False
            reason = f"CP L2 requires nnodes == 1 (got {nnodes})"
        elif getattr(args, "enable_rl", False):
            local_ok = False
            reason = "CP L2 disabled when --enable_rl is active (async RPyC flush_cache unsupported in v1)"
        elif not is_deepseek_v41_prefill_cp_enabled(args, dp_world_size=dp_world_size):
            local_ok = False
            reason = "CP L2 requires DeepSeek-V4.1 --enable_prefill_cp in prefill mode"
        else:
            model = getattr(backend, "model", None)
            if (
                model is None
                or not getattr(model, "enable_prefill_cp", False)
                or int(getattr(model, "cp_size_", 1)) != dp_world_size
                or int(getattr(model, "cp_rank_", -1)) != rank_in_dp
            ):
                local_ok = False
                reason = (
                    f"model CP geometry mismatch (enable_prefill_cp={getattr(model, 'enable_prefill_cp', None)}, "
                    f"cp_rank={getattr(model, 'cp_rank_', None)}/{rank_in_dp}, "
                    f"cp_size={getattr(model, 'cp_size_', None)}/{dp_world_size})"
                )

        if not local_ok:
            logger.warning("HostPrefixL2 CP disabled locally on rank_in_dp=%d: %s", rank_in_dp, reason)

        owns_coll = False
        coll = cp_collective
        nonce = 0
        service_name = os.getenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "").strip() or "l2cp"

        if coll is None:
            node_gloo = getattr(backend, "node_gloo_group", None)
            if node_gloo is None or not is_shm_node_collectives_enabled():
                logger.warning(
                    "HostPrefixL2 CP disabled: requires node_gloo_group and ShmNodeCollective support"
                )
                return None
            vote = torch.tensor([1 if local_ok else 0], dtype=torch.int64, device="cpu")
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=node_gloo)
            if int(vote.item()) != 1:
                return None
            nonce_t = torch.tensor([secrets.randbits(62) + 1], dtype=torch.int64, device="cpu")
            dist.broadcast(nonce_t, src=0, group=node_gloo)
            nonce = int(nonce_t.item())
            coll_ok = 0
            try:
                coll = ShmNodeCollective(
                    name=f"l2_dp{dp_rank_in_node}",
                    rank=rank_in_dp,
                    world_size=dp_world_size,
                    max_elems=_CP_FRAME_LEN,
                    create=(rank_in_dp == 0),
                    attach_timeout_sec=120.0,
                    default_timeout_sec=300.0,
                    service_name=service_name,
                    generation=str(nonce),
                    shm_dir=shm_dir,
                )
                owns_coll = True
                coll_ok = 1
            except Exception as exc:
                logger.warning("HostPrefixL2 CP ShmNodeCollective bootstrap failed: %s", exc)
            coll_vote = torch.tensor([coll_ok], dtype=torch.int64, device="cpu")
            dist.all_reduce(coll_vote, op=dist.ReduceOp.MIN, group=node_gloo)
            if int(coll_vote.item()) != 1:
                if coll is not None and owns_coll:
                    try:
                        coll.close(unlink=(rank_in_dp == 0))
                    except Exception:
                        pass
                return None
        else:
            ok_vote = int(coll.all_reduce_int64([1 if local_ok else 0], op="min")[0])
            if ok_vote != 1:
                return None
            nonce_arr = np.array([secrets.randbits(62) + 1 if rank_in_dp == 0 else 0], dtype=np.int64)
            coll.broadcast_int64(nonce_arr, src=0, out=nonce_arr)
            nonce = int(nonce_arr[0])

        shared_slab: Optional[_SharedShmSlab] = None
        manager: Optional["HostPrefixL2Manager"] = None
        try:
            # 1. Build layout locally and verify exact ordered fingerprint match across all CP ranks.
            layout = None
            local_fp = 0
            local_layout_ok = 0
            try:
                layout = HostPrefixL2Layout.build(
                    backend.model.att_state_manager,
                    page_tokens=big_page_tokens,
                    allow_non_leader_write=(rank_in_dp > 0),
                )
                local_fp = layout.fingerprint()
                local_layout_ok = 1
            except Exception as exc:
                logger.warning("HostPrefixL2 CP layout build failed on rank_in_dp=%d: %s", rank_in_dp, exc)

            fp_min = coll.all_reduce_int64(
                [local_layout_ok, local_fp, int(big_page_tokens), int(cfg.min_restore_tokens)], op="min"
            )
            fp_max = coll.all_reduce_int64(
                [local_layout_ok, local_fp, int(big_page_tokens), int(cfg.min_restore_tokens)], op="max"
            )
            if (
                int(fp_min[0]) != 1
                or int(fp_min[1]) != int(fp_max[1])
                or int(fp_min[2]) != int(fp_max[2])
                or int(fp_min[3]) != int(fp_max[3])
                or layout is None
            ):
                logger.warning(
                    "HostPrefixL2 CP disabled: layout/config fingerprint mismatch or build failure across CP group"
                )
                return None

            # 2. Compute slab page count and run unlink-before-allocate shared /dev/shm handshake.
            if cfg.max_pages_override > 0:
                num_pages = cfg.max_pages_override
            else:
                num_pages = cfg.budget_bytes // layout.page_bytes
            num_pages_ok = int(coll.all_reduce_int64([1 if num_pages > 0 else 0], op="min")[0])
            if num_pages_ok != 1:
                logger.warning(
                    "HostPrefixL2 CP disabled: single page (%dB) exceeds budget_bytes (%dB)",
                    layout.page_bytes,
                    cfg.budget_bytes,
                )
                return None

            shared_slab = _SharedShmSlab.create_collective(
                cp_collective=coll,
                cp_rank=rank_in_dp,
                dp_rank_in_node=dp_rank_in_node,
                dp_size_in_node=dp_size_in_node,
                num_pages=num_pages,
                page_bytes=layout.page_bytes,
                config=cfg,
                service_name=service_name,
                nonce=nonce,
                shm_dir=shm_dir,
            )
            if shared_slab is None:
                return None

            # 3. Instantiate manager coherently across all CP ranks.
            local_init_ok = 0
            try:
                manager = cls(
                    backend,
                    config=cfg,
                    cp_collective=coll,
                    owns_cp_collective=owns_coll,
                    shared_slab=shared_slab,
                    cp_rank=rank_in_dp,
                    cp_size=dp_world_size,
                    layout=layout,
                )
                local_init_ok = 1
            except Exception as exc:
                logger.warning("HostPrefixL2 CP manager init failed on rank_in_dp=%d: %s", rank_in_dp, exc)

            init_ok = int(coll.all_reduce_int64([local_init_ok], op="min")[0])
            if init_ok != 1:
                if manager is not None:
                    manager.close()
                    manager = None
                    shared_slab = None
                    coll = None
                return None

            return manager
        finally:
            if manager is None:
                if shared_slab is not None:
                    try:
                        shared_slab.close()
                    except Exception:
                        pass
                if coll is not None and owns_coll:
                    try:
                        coll.close(unlink=(rank_in_dp == 0))
                    except Exception:
                        pass

    @classmethod
    def _maybe_create_node_shared(
        cls,
        backend,
        cfg: HostPrefixL2Config,
        *,
        node_collective=None,
        shm_dir: Optional[str] = None,
    ) -> Optional["HostPrefixL2Manager"]:
        args = backend.args
        dp_rank_in_node = int(getattr(backend, "dp_rank_in_node", 0))
        dp_size_in_node = int(getattr(backend, "dp_size_in_node", 1))
        node_world_size = int(getattr(backend, "node_world_size", dp_size_in_node))
        node_rank = int(getattr(backend, "node_rank", getattr(args, "node_rank", 0)) or 0)

        coll = node_collective
        if coll is None:
            node_gloo = getattr(backend, "node_gloo_group", None)
            if node_gloo is None:
                logger.warning("HostPrefixL2 node-shared disabled: node_gloo_group unavailable")
                return None
            if node_world_size != dp_size_in_node:
                logger.warning(
                    "HostPrefixL2 node-shared disabled: node_world_size (%d) != dp_size_in_node (%d)",
                    node_world_size,
                    dp_size_in_node,
                )
                return None
            coll = _GlooNodeCollectiveAdapter(node_gloo, node_rank=node_rank, node_world_size=node_world_size)

        local_ok = True
        reason = ""
        ok_common, big_page_tokens, common_reason = cls._check_common_eligibility(backend, args)
        if not ok_common:
            local_ok = False
            reason = common_reason
        elif dp_size_in_node <= 1 or dp_size_in_node > _NODE_SHARED_MAX_RANKS:
            local_ok = False
            reason = f"unsupported dp_size_in_node={dp_size_in_node} (must be in [2, {_NODE_SHARED_MAX_RANKS}])"
        elif not (0 <= dp_rank_in_node < dp_size_in_node):
            local_ok = False
            reason = f"invalid dp_rank_in_node={dp_rank_in_node} for dp_size_in_node={dp_size_in_node}"
        if not local_ok:
            logger.warning(
                "HostPrefixL2 node-shared disabled locally on dp_rank_in_node=%d: %s", dp_rank_in_node, reason
            )

        ok_vote = int(coll.all_reduce_int64([1 if local_ok else 0], op="min")[0])
        if ok_vote != 1:
            return None

        nonce_arr = np.array([secrets.randbits(62) + 1 if dp_rank_in_node == 0 else 0], dtype=np.int64)
        coll.broadcast_int64(nonce_arr, src=0, out=nonce_arr)
        nonce = int(nonce_arr[0])
        service_name = os.getenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "").strip() or "l2node"

        bundle: Optional[_NodeSharedShmBundle] = None
        manager: Optional["HostPrefixL2Manager"] = None
        try:
            # 1. Build layout locally and verify exact fingerprint & capacity agreement across all DP ranks.
            layout = None
            local_fp = 0
            local_layout_ok = 0
            num_pages = 0
            hot_max_pages = 0
            try:
                layout = HostPrefixL2Layout.build(
                    backend.model.att_state_manager,
                    page_tokens=big_page_tokens,
                    allow_non_leader_write=False,
                )
                local_fp = layout.fingerprint()
                if cfg.max_pages_override > 0:
                    num_pages = cfg.max_pages_override
                else:
                    num_pages = cfg.effective_node_budget_bytes // layout.page_bytes
                hot_frac = max(0.0, min(0.75, float(cfg.hot_evict_max_fraction)))
                hot_max_pages = int(num_pages * hot_frac) if (hot_frac > 0.0 and num_pages >= 8) else 0
                if num_pages > 0:
                    local_layout_ok = 1
                else:
                    logger.warning(
                        "HostPrefixL2 node-shared disabled: single page (%dB) exceeds node budget (%dB)",
                        layout.page_bytes,
                        cfg.effective_node_budget_bytes,
                    )
            except Exception as exc:
                logger.warning(
                    "HostPrefixL2 node-shared layout build failed on dp_rank_in_node=%d: %s", dp_rank_in_node, exc
                )

            agree_vec = [
                local_layout_ok,
                local_fp,
                int(big_page_tokens),
                int(cfg.min_restore_tokens),
                int(num_pages),
                int(hot_max_pages),
            ]
            fp_min = coll.all_reduce_int64(agree_vec, op="min")
            fp_max = coll.all_reduce_int64(agree_vec, op="max")
            if (
                int(fp_min[0]) != 1
                or any(int(fp_min[i]) != int(fp_max[i]) for i in range(1, len(agree_vec)))
                or layout is None
                or num_pages <= 0
            ):
                logger.warning(
                    "HostPrefixL2 node-shared disabled: layout/config mismatch or build failure across node DP ranks"
                )
                return None

            # 2. Unlink-before-allocate single node-wide RW /dev/shm slab + shared metadata index.
            bundle = _NodeSharedShmBundle.create_collective(
                node_collective=coll,
                dp_rank_in_node=dp_rank_in_node,
                dp_size_in_node=dp_size_in_node,
                num_pages=num_pages,
                page_bytes=layout.page_bytes,
                hot_max_pages=hot_max_pages,
                layout_fp=local_fp,
                config=cfg,
                service_name=service_name,
                nonce=nonce,
                shm_dir=shm_dir,
                big_page_tokens=big_page_tokens,
            )
            if bundle is None:
                return None

            # 3. Instantiate manager coherently across all DP ranks (fail-closed if any rank fails).
            local_init_ok = 0
            try:
                manager = cls(
                    backend,
                    config=cfg,
                    shared_slab=bundle.slab,
                    node_shared_index=bundle.index,
                    layout=layout,
                )
                local_init_ok = 1
            except Exception as exc:
                logger.warning(
                    "HostPrefixL2 node-shared manager init failed on dp_rank_in_node=%d: %s", dp_rank_in_node, exc
                )

            init_ok = int(coll.all_reduce_int64([local_init_ok], op="min")[0])
            if init_ok != 1:
                if manager is not None:
                    manager.close()
                    manager = None
                    bundle = None
                return None

            return manager
        finally:
            if manager is None and bundle is not None:
                try:
                    bundle.close()
                except Exception:
                    pass

    @classmethod
    def maybe_create(
        cls,
        backend,
        config: Optional[HostPrefixL2Config] = None,
        *,
        cp_collective=None,
        node_collective=None,
        shm_dir: Optional[str] = None,
    ) -> Optional["HostPrefixL2Manager"]:
        cfg = config or HostPrefixL2Config.from_env()
        if not cfg.enabled:
            return None
        if int(getattr(backend, "dp_world_size", 1)) != 1:
            return cls._maybe_create_cp(backend, cfg, cp_collective=cp_collective, shm_dir=shm_dir)
        dp_size_in_node = int(getattr(backend, "dp_size_in_node", 1))
        if cfg.node_shared and dp_size_in_node > 1:
            return cls._maybe_create_node_shared(
                backend, cfg, node_collective=node_collective, shm_dir=shm_dir
            )
        args = backend.args
        ok_common, _big_page_tokens, reason = cls._check_common_eligibility(backend, args)
        if not ok_common:
            logger.warning("HostPrefixL2 disabled: %s", reason)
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
                if queued is not None:
                    queued._l2_pending = False
            try:
                if self._is_node_shared:
                    # Drain only this rank's transfers & pins without invalidating live sibling ranks' READY entries.
                    self._drain_local_transfers()
                else:
                    self.on_flush_cache()
            except Exception as exc:
                logger.warning("HostPrefixL2 close flush failed: %s", exc)
        self._executor.shutdown(wait=True)
        if self.cluster is not None:
            self.cluster.close()
        # Drop slab tensor & index views before closing shared mmaps to avoid BufferError.
        if self._shared_slab is not None:
            self.store.slab = None
            self._shared_slab.close()
            self._shared_slab = None
        if self._node_shared_index is not None:
            self.store._shared_index = None
            self._node_shared_index.close()
            self._node_shared_index = None
        if self._cp_collective is not None and self._owns_cp_collective:
            try:
                self._cp_collective.close(unlink=self._is_cp_leader)
            except Exception:
                pass
            self._cp_collective = None

    def _drain_local_transfers(self) -> None:
        """Drain all in-flight local spills and restores (caller must hold ``self._op_lock``)."""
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
            if sp.slab_slot >= 0 and self._is_cp_leader:
                self.store.finish_write_slot(sp.slab_slot, sp.generation, success=False)
                sp.slab_slot = -1
            if sp.ring_slot >= 0:
                self.store.release_ring_slot(sp.ring_slot)
                sp.ring_slot = -1
            self._inflight_spills.pop(0)

        while self._cp_peer_spill_pins:
            _txid, pin = self._cp_peer_spill_pins.popitem()
            self.radix_cache.dec_node_ref_counter(pin.node)

        # Drain and free all detached restore resources.
        while self._inflight_restores:
            tx = self._inflight_restores[0]
            tx.aborted = True
            self._drain_and_abort_restore(tx)
            self._inflight_restores.pop(0)
        self._waiting_req_ids.clear()
        self._deferred_restore_waiters.clear()
        self._timed_out_req_targets.clear()

    def on_flush_cache(self) -> None:
        """Invalidate L2 index and drain/release all in-flight transfers safely."""
        with self._op_lock:
            self.store.invalidate_all()
            self._known_spilled_keys.clear()
            self._known_spilled_gen = self.store.generation
            self._known_spilled_evictions = self.store.get_evictions_total()
            self._drain_local_transfers()

    def _release_waiter_from_tx(self, tx: _InflightRestore, req_id: int) -> None:
        tx.waiter_req_ids.discard(req_id)
        tx.waiter_started_at.pop(req_id, None)
        tx.waiter_target_end.pop(req_id, None)
        if self._waiting_req_ids.get(req_id) is tx:
            self._waiting_req_ids.pop(req_id, None)

    def has_waiting_reqs(self) -> bool:
        with self._op_lock:
            if self._closed:
                return False
            return bool(self._waiting_req_ids or self._deferred_restore_waiters)

    def is_req_waiting_restore_readonly(self, req_id: int) -> bool:
        with self._op_lock:
            if self._closed:
                return False
            return req_id in self._waiting_req_ids or req_id in self._deferred_restore_waiters

    def consume_rematch_needed(self) -> bool:
        with self._op_lock:
            needed = self._rematch_needed
            self._rematch_needed = False
            return needed

    def expire_timed_out_waiters(self, req_ids: Sequence[int], now: float) -> List[int]:
        """Expire timed-out single-DP waiters before scheduling/budget snapshotting; returns expired req IDs."""
        with self._op_lock:
            if self._closed or self._is_cp_mode or not (self._waiting_req_ids or self._deferred_restore_waiters):
                return []
            expired: List[int] = []
            for req_id in req_ids:
                tx = self._waiting_req_ids.get(req_id)
                if tx is not None:
                    started_at = tx.waiter_started_at.get(req_id, now)
                    if (now - started_at) >= self.config.max_restore_wait_s:
                        target_end = tx.waiter_target_end.get(req_id, tx.target_end)
                        prev = self._timed_out_req_targets.get(req_id, 0)
                        self._timed_out_req_targets[req_id] = max(prev, target_end)
                        if tx.published_end > tx.start_len:
                            self._rematch_needed = True
                        self._release_waiter_from_tx(tx, req_id)
                        expired.append(req_id)
                    continue
                deferred = self._deferred_restore_waiters.get(req_id)
                if deferred is not None:
                    started_at, target_end = deferred
                    if (now - started_at) >= self.config.max_restore_wait_s:
                        prev = self._timed_out_req_targets.get(req_id, 0)
                        self._timed_out_req_targets[req_id] = max(prev, target_end)
                        self._deferred_restore_waiters.pop(req_id, None)
                        self._rematch_needed = True
                        expired.append(req_id)
            return expired

    def is_req_waiting_restore(self, req_id: int, now: float) -> bool:
        with self._op_lock:
            if self._closed:
                return False
            tx = self._waiting_req_ids.get(req_id)
            if tx is None:
                deferred = self._deferred_restore_waiters.get(req_id)
                if deferred is None:
                    return False
                if self._is_cp_mode:
                    return True
                started_at, target_end = deferred
                if (now - started_at) >= self.config.max_restore_wait_s:
                    prev = self._timed_out_req_targets.get(req_id, 0)
                    self._timed_out_req_targets[req_id] = max(prev, target_end)
                    self._deferred_restore_waiters.pop(req_id, None)
                    self._rematch_needed = True
                    return False
                return True
            if self._is_cp_mode:
                # In CP mode, timeouts are decided solely by leader in ADMIT so wait membership
                # is 100% identical across all CP ranks (no local wall-clock divergence).
                return True
            started_at = tx.waiter_started_at.get(req_id, now)
            if (now - started_at) >= self.config.max_restore_wait_s:
                # Persist timeout per request & target so contention cannot restart/re-join indefinitely.
                target_end = tx.waiter_target_end.get(req_id, tx.target_end)
                prev = self._timed_out_req_targets.get(req_id, 0)
                self._timed_out_req_targets[req_id] = max(prev, target_end)
                if tx.published_end > tx.start_len:
                    self._rematch_needed = True
                self._release_waiter_from_tx(tx, req_id)
                return False
            return True

    def poll_transfers(self, g_infer_context, *, launch_spills: bool = True) -> int:
        """Advance all in-flight restores and spills on the serialized scheduler thread.

        MUST be called before any empty-queue early return in ``_get_classed_reqs`` so
        background transfers always drain and release pinned HBM refs / staging slots.
        Pass ``launch_spills=False`` when ``launch_spills()`` will be called once after
        ``maybe_start_restores`` on the same step (giving foreground restores first dibs on ring slots).
        Returns total tokens committed into ``radix_cache`` on this poll.
        """
        with self._op_lock:
            if self._closed:
                return 0
            self._prune_timed_out_reqs(g_infer_context)
            if self._is_cp_mode:
                return self._poll_transfers_cp(g_infer_context)
            committed_tokens = 0
            # 1. Advance foreground restores first (priority over speculative spills).
            committed_tokens += self._poll_restores(g_infer_context)
            # 2. Advance in-flight spills.
            self._poll_spills()
            # 3. Launch new speculative spills using only ring slots not needed by queued restore pages.
            if launch_spills:
                self._maybe_launch_spills(g_infer_context)
            return committed_tokens

    def launch_spills(self, g_infer_context) -> None:
        """Launch up to ``max_spills_per_step`` speculative spills (single per-step budget after restore admission)."""
        with self._op_lock:
            if self._closed or self._is_cp_mode:
                return
            self._maybe_launch_spills(g_infer_context)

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
        if self._is_cp_mode:
            with self._op_lock:
                if self._closed:
                    return 0
                return self._maybe_start_restores_cp(ready_reqs, g_infer_context, leased_req_indices)
        if (self.cluster is None and not self.store.has_ready_entries() and not self._inflight_restores) or not ready_reqs:
            if self._deferred_restore_waiters:
                with self._op_lock:
                    if self._deferred_restore_waiters:
                        self._deferred_restore_waiters.clear()
                        self._rematch_needed = True
            return 0
        with self._op_lock:
            if self._closed:
                self._deferred_restore_waiters.clear()
                return 0
            min_tokens = self.config.min_tokens
            started = 0
            probes = 0
            max_probes = 32
            count = len(ready_reqs)
            max_total_scan = min(count, 512)

            # Fairly revalidate a bounded slice of previously verified deferred waiters within
            # the shared max_probes budget (O(budget) via requests_mapping, zero full-queue scan).
            # Unvisited waiters keep their original deadlines in _deferred_restore_waiters and
            # advance to the front on the next tick.
            revalidated_ids: Set[int] = set()
            if self._deferred_restore_waiters:
                req_map = g_infer_context.requests_mapping
                # For bounded queues (<= max_total_scan), also cross-check exact ready_reqs membership
                # so requests withheld from ready_reqs by caller/subclass filters are not launched ahead
                # of runnable prefill; for larger queues, _is_restore_eligible gates grammar/PD/CPU state.
                ready_ids: Optional[Set[int]] = {r.req_id for r in ready_reqs} if count <= max_total_scan else None
                cur_radix_epoch = getattr(g_infer_context, "radix_cache_insert_epoch", 0)
                now_reval = time.monotonic()
                deferred_probe_budget = max_probes // 2
                deferred_probes = 0
                # Bound cleanup iterations so departed/ineligible entries cannot cause O(N) stalls.
                max_deferred_pops = min(len(self._deferred_restore_waiters), max_probes * 2)
                for _ in range(max_deferred_pops):
                    if not self._deferred_restore_waiters or deferred_probes >= deferred_probe_budget:
                        break
                    req_id, (orig_started_at, orig_target) = self._deferred_restore_waiters.popitem(last=False)
                    req = req_map.get(req_id)
                    if (
                        req is None
                        or (ready_ids is not None and req_id not in ready_ids)
                        or req.shm_req.input_len < min_tokens
                        or req_id in self._waiting_req_ids
                        or not self._is_restore_eligible(req, leased_req_indices)
                    ):
                        if req is not None and getattr(req, "_radix_match_epoch", cur_radix_epoch) != cur_radix_epoch:
                            self._rematch_needed = True
                        continue
                    if (now_reval - orig_started_at) >= self.config.max_restore_wait_s:
                        prev_to = self._timed_out_req_targets.get(req_id, 0)
                        self._timed_out_req_targets[req_id] = max(prev_to, orig_target)
                        if getattr(req, "_radix_match_epoch", cur_radix_epoch) != cur_radix_epoch:
                            self._rematch_needed = True
                        continue
                    allow_launch = (
                        started < self.config.max_restores_per_step
                        and len(self._inflight_restores) < self.store.ring_slots
                    )
                    if not allow_launch and not self._inflight_restores:
                        if getattr(req, "_radix_match_epoch", cur_radix_epoch) != cur_radix_epoch:
                            self._rematch_needed = True
                        continue
                    revalidated_ids.add(req_id)
                    deferred_probes += 1
                    probes += 1
                    if self._try_start_restore_for_req(
                        req,
                        g_infer_context,
                        allow_launch,
                        prev_deferred={req_id: (orig_started_at, orig_target)},
                    ):
                        started += 1
                    elif (
                        req_id not in self._waiting_req_ids
                        and req_id not in self._deferred_restore_waiters
                        and getattr(req, "_radix_match_epoch", cur_radix_epoch) != cur_radix_epoch
                    ):
                        self._rematch_needed = True

            # Split remaining probe budget cleanly across head priority scan and rotating tail scan:
            # 1) Head pass scans forward from index 0 (in priority order) until up to half of the
            #    remaining probe budget is used on ELIGIBLE requests, skipping short/started requests.
            # 2) Rotating pass starts at _restore_scan_offset and uses the rest of max_probes so
            #    total probes (deferred revalidation + head + rotating) never exceed max_probes.
            remaining_probes = max(0, max_probes - probes)
            head_probe_limit = probes + (remaining_probes + 1) // 2
            head_scan_limit = (max_total_scan // 2) if count > max_total_scan else max_total_scan
            head_scanned: Set[int] = set()
            for idx in range(head_scan_limit):
                if probes >= head_probe_limit:
                    break
                head_scanned.add(idx)
                req = ready_reqs[idx]
                if req.shm_req.input_len < min_tokens:
                    continue
                if (
                    req.req_id in self._waiting_req_ids
                    or req.req_id in self._deferred_restore_waiters
                    or req.req_id in revalidated_ids
                ):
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

            offset = self._restore_scan_offset % count
            last_rot_idx = offset
            rot_scan_limit = max(0, max_total_scan - len(head_scanned))
            rot_scanned = 0
            for step in range(count):
                if probes >= max_probes or rot_scanned >= rot_scan_limit:
                    break
                idx = (offset + step) % count
                last_rot_idx = (idx + 1) % count
                if idx in head_scanned:
                    continue
                rot_scanned += 1
                req = ready_reqs[idx]
                # Fast length gate BEFORE any hash materialization, locks, or tree walks.
                if req.shm_req.input_len < min_tokens:
                    continue
                if (
                    req.req_id in self._waiting_req_ids
                    or req.req_id in self._deferred_restore_waiters
                    or req.req_id in revalidated_ids
                ):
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
            if (
                self._deferred_restore_waiters
                and not self._inflight_restores
                and (
                    (self.cluster is None and not self.store.has_ready_entries())
                    or self.config.max_restores_per_step <= 0
                    or self.store.ring_slots <= 0
                )
            ):
                # Only bulk-clear when no restore can possibly launch (empty L2 or zero launch capacity);
                # unvisited waiters (#17+) otherwise keep their original deadlines for the next tick.
                self._deferred_restore_waiters.clear()
                self._rematch_needed = True
            self._restore_scan_offset = last_rot_idx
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

    @staticmethod
    def get_pre_media_text_limit(req) -> Optional[int]:
        """Return the exclusive token index before the earliest validated image/audio token, or None for pure text.

        Returns ``None`` when the request carries no multimodal inputs at all.
        When multimodal inputs are present, validates every span in ``mm_input_spans`` and every
        image/audio entry in ``multimodal_params`` (required because ``mm_input_spans`` is empty
        when ``disable_chunked_mm_input`` is False). Fails closed to ``0`` if any media item lacks
        a valid integer ``start_idx`` within ``[0, input_len]``.
        """
        spans = getattr(req, "mm_input_spans", None)
        mm = getattr(req, "multimodal_params", None)
        has_spans = bool(spans)
        if isinstance(mm, dict):
            images = mm.get("images") or ()
            audios = mm.get("audios") or ()
        elif mm is not None:
            images = getattr(mm, "images", None) or ()
            audios = getattr(mm, "audios", None) or ()
        else:
            images = ()
            audios = ()
        if not has_spans and not images and not audios:
            return None

        input_len = int(getattr(getattr(req, "shm_req", None), "input_len", 0) or 0)
        if input_len <= 0:
            return 0
        earliest: Optional[int] = None

        if has_spans:
            for span in spans:
                if not isinstance(span, (tuple, list)) or len(span) < 2:
                    return 0
                start, end = span[0], span[1]
                if (
                    isinstance(start, bool)
                    or isinstance(end, bool)
                    or not isinstance(start, int)
                    or not isinstance(end, int)
                    or start < 0
                    or start >= end
                    or end > input_len
                ):
                    return 0
                earliest = start if earliest is None else min(earliest, start)

        for media_list in (images, audios):
            for item in media_list:
                if isinstance(item, dict):
                    start = item.get("start_idx")
                else:
                    start = getattr(item, "start_idx", None)
                if isinstance(start, bool) or not isinstance(start, int) or start < 0 or start >= input_len:
                    return 0
                earliest = start if earliest is None else min(earliest, start)

        return 0 if earliest is None else earliest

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
            or getattr(req, "_grammar_sync_pending", False)
            or (callable(getattr(req, "is_output_constraint_ready", None)) and not req.is_output_constraint_ready())
            or getattr(req, "pd_task_failed_num", 0) > 0
            or (
                getattr(req, "pd_task_num", 0)
                != (getattr(req, "pd_task_failed_num", 0) + getattr(req, "pd_task_success_num", 0))
            )
        ):
            return False
        pre_media_limit = self.get_pre_media_text_limit(req)
        if pre_media_limit is not None:
            aligned_limit = (pre_media_limit // self.big_page_tokens) * self.big_page_tokens
            if aligned_limit < self.config.min_tokens or aligned_limit < self.big_page_tokens:
                return False
        # Accept cold requests, clean big-page HBM hits, and (in single-DP mode) clean unstarted
        # copied-tail HBM hits where ``infer_batch._hybrid_match_radix_cache`` backed
        # ``shared_kv_node`` up to the big-page ancestor (or None) while holding ``[base_len, cur_kv_len)``
        # in private KV with ``tail_small_page_buffer_id is None``.
        if req.shared_kv_node is None:
            if self._is_cp_mode:
                if req.cur_kv_len != 0 or req.hold_kv_len != 0:
                    return False
            else:
                if req.cur_kv_len != req.hold_kv_len or req.cur_kv_len < 0 or req.cur_kv_len >= self.big_page_tokens:
                    return False
        else:
            if not req.shared_kv_node.is_big_page_node() or req.cur_kv_len != req.hold_kv_len:
                return False
            base_len = int(req.shared_kv_node.node_prefix_total_len)
            if self._is_cp_mode:
                if base_len != req.cur_kv_len:
                    return False
            else:
                if req.cur_kv_len < base_len or req.cur_kv_len >= base_len + self.big_page_tokens:
                    return False
        if req.tail_small_page_buffer_id is not None or req.hybrid_len_to_big_page_id:
            return False
        return True

    def _try_start_restore_for_req(
        self,
        req,
        g_infer_context,
        allow_launch: bool = True,
        *,
        prev_deferred: Optional[Dict[int, Tuple[float, int]]] = None,
    ) -> bool:
        req_kv_len = int(req.cur_kv_len)
        start_len = 0 if req.shared_kv_node is None else int(req.shared_kv_node.node_prefix_total_len)
        hybrid_cache_len = req.hybrid_cache_len or 0
        raw_cap = min(req.shm_req.input_len - 1, hybrid_cache_len)
        pre_media_limit = self.get_pre_media_text_limit(req)
        if pre_media_limit is not None:
            raw_cap = min(raw_cap, pre_media_limit)
        max_len = (raw_cap // self.big_page_tokens) * self.big_page_tokens
        if max_len <= start_len or (max_len - req_kv_len) < self.config.min_restore_tokens:
            return False

        all_hashes = get_req_hybrid_block_hashs(req)
        max_pages_by_hash = (len(all_hashes) // self.big_page_num) * self.big_page_tokens
        max_len = min(max_len, max_pages_by_hash)
        if max_len <= start_len or (max_len - req_kv_len) < self.config.min_restore_tokens:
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
        # If this request was previously deferred (so pre-reorder rematch skipped it), request a
        # post-probe rematch so it binds the newly published HBM prefix before prefill starts.
        was_deferred = prev_deferred is not None and req.req_id in prev_deferred
        base_node = req.shared_kv_node if req.shared_kv_node is not None else self.radix_cache.root_node
        if probe_keys[0][0] in base_node.children:
            if was_deferred:
                self._rematch_needed = True
            return False

        # Coalesce concurrent requests onto an in-flight restore ONLY for their actual contiguous
        # unpublished shared missing prefix (avoiding stalling a divergent prompt behind an oversized leader tx).
        first_key = probe_keys[0]
        now = time.monotonic()
        wait_started_at = prev_deferred[req.req_id][0] if was_deferred else now
        if (now - wait_started_at) >= self.config.max_restore_wait_s:
            suppressed_end = prev_deferred[req.req_id][1] if was_deferred else max_len
            self._timed_out_req_targets[req.req_id] = max(timed_out_target, suppressed_end)
            return False
        for existing_tx in self._inflight_restores:
            if (
                not existing_tx.aborted
                and existing_tx.generation == self.store.generation
                and first_key in existing_tx.restoring_keys
            ):
                pub_cnt = existing_tx.published_count
                offset = next(
                    (i for i in range(pub_cnt, len(existing_tx.pages)) if existing_tx.pages[i].key == first_key),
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
                if shared_pages <= 0:
                    continue
                waiter_target = int(existing_tx.pages[offset + shared_pages - 1].prefix_end)
                net_gain = waiter_target - req_kv_len
                if net_gain < self.config.min_restore_tokens:
                    continue
                remaining_tx_pages = max(1, len(existing_tx.pages) - pub_cnt)
                # Avoid stalling a follower that diverges early behind a much longer remaining leader restore.
                if shared_pages < len(probe_keys) and (shared_pages * 2) < remaining_tx_pages:
                    continue
                if timed_out_target >= waiter_target:
                    return False
                existing_tx.waiter_req_ids.add(req.req_id)
                existing_tx.waiter_started_at[req.req_id] = wait_started_at
                existing_tx.waiter_target_end[req.req_id] = waiter_target
                self._waiting_req_ids[req.req_id] = existing_tx
                return False

        if not allow_launch:
            # When active restores temporarily saturate max_restores_per_step or ring_slots,
            # defer ONLY verified L2-ready hits whose contiguous ready prefix meets
            # min_restore_tokens (recording the verified end, not full prompt max_len).
            if self._inflight_restores:
                verified_end = self.store.ready_prefix_end(probe_keys)
                if (
                    verified_end > start_len
                    and (verified_end - req_kv_len) >= self.config.min_restore_tokens
                    and timed_out_target < verified_end
                ):
                    self._deferred_restore_waiters[req.req_id] = (wait_started_at, verified_end)
            return False
        big_alloc = self.att_state_manager.bounded_att_big_page_allocator
        if big_alloc is None:
            return False

        if (
            self.cluster is not None
            and not req.shm_req.sample_params.pd_cluster_l2_miss
            and self.store.ready_prefix_end(probe_keys) < probe_keys[-1][1]
        ):
            # No live request or GPU allocation crosses into the IO pool. Keep the original
            # waiter deadline across retries and leave time for the ordinary slab -> GPU restore.
            deadline = wait_started_at + min(1.0, self.config.max_restore_wait_s / 2)
            if self.cluster.defer(req, probe_keys, now, deadline):
                self._deferred_restore_waiters[req.req_id] = (wait_started_at, probe_keys[-1][1])
                return False
        pinned = self.store.lookup_and_pin_prefix_ex(probe_keys)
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

            prospective_target = start_len + take_pages * self.big_page_tokens
            if take_pages <= 0 or (prospective_target - req_kv_len) < self.config.min_restore_tokens:
                return False

            # Check whether this exact target range already timed out for this request.
            if timed_out_target >= prospective_target:
                return False

            # Evict unreferenced radix pages for KV first (frees big-page slots too on warm HBM),
            # then evict additional big-page leaves if KV was already free while big slots were full.
            self.radix_cache.free_radix_cache_to_get_enough_token(take_pages * self.big_page_tokens)
            if big_alloc.free_count < take_pages:
                self.radix_cache.free_radix_cache_for_big_pages(take_pages)

            avail_kv_pages = int(self.att_state_manager.full_att_allocator.can_use_mem_size) // self.big_page_tokens
            take_pages = min(take_pages, avail_kv_pages, int(big_alloc.free_count))
            target_end = start_len + take_pages * self.big_page_tokens
            if take_pages <= 0 or (target_end - req_kv_len) < self.config.min_restore_tokens:
                return False

            # Unpin excess pinned pages we won't restore.
            for _, slot_id, _, _ in pinned[take_pages:]:
                self.store.unpin_read_slot(slot_id)
            pinned = pinned[:take_pages]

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
            for idx, ((key, slot_id, _gen, owner_rank), big_slot) in enumerate(zip(pinned, big_slots)):
                p_start = idx * self.big_page_tokens
                p_end = p_start + self.big_page_tokens
                pages.append(
                    _RestorePageState(
                        key=key,
                        prefix_end=key[1],
                        slab_slot=slot_id,
                        kv_mems_cpu=kv_alloc[p_start:p_end].clone(),
                        big_page_slot=int(big_slot),
                        source_owner_rank=int(owner_rank),
                    )
                )

            tx = _InflightRestore(
                waiter_req_ids={req.req_id},
                waiter_started_at={req.req_id: wait_started_at},
                waiter_target_end={req.req_id: target_end},
                restoring_keys=frozenset(p.key for p in pages),
                generation=pinned[0][2],
                start_len=start_len,
                target_end=target_end,
                ancestor_node=ancestor_node,
                token_ids=token_ids,
                pages=pages,
                published_count=0,
                published_end=start_len,
            )
            # F3: call fallible promote_prefix_keys BEFORE registering tx & transferring ownership,
            # so any exception unwinds locally in `finally` with zero double-free/UAF risk.
            self.store.promote_prefix_keys([p.key for p in pages], generation=tx.generation)
            # Non-fallible registration & ownership transfer into tx (R2-01 rollback on OOM).
            self._inflight_restores.append(tx)
            try:
                self._waiting_req_ids[req.req_id] = tx
            except BaseException:
                self._inflight_restores.pop()
                raise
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
            for _, slot_id, _, _ in pinned:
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
                self._release_waiter_from_tx(tx, rid)
        return bool(tx.waiter_req_ids)

    def _poll_aborted_restore_async(self, tx: _InflightRestore) -> bool:
        """Advance an aborted restore non-blockingly; returns True once all pages are drained & freed."""
        for rid in list(tx.waiter_req_ids):
            self._release_waiter_from_tx(tx, rid)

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
                        page.done_event = page.h2d_event
                        page.h2d_event = None
                        page.stage = "done"

            published_any = False
            released_any = False
            added = 0
            if not failed:
                added, published_any, commit_failed = self._commit_restore_prefix(tx, g_infer_context)
                committed_tokens += added
                if published_any:
                    for rid in list(tx.waiter_req_ids):
                        if tx.waiter_target_end.get(rid, tx.target_end) <= tx.published_end:
                            self._release_waiter_from_tx(tx, rid)
                            released_any = True
                if commit_failed:
                    failed = True

            if failed:
                if published_any or tx.published_end > tx.start_len:
                    g_infer_context.radix_cache_insert_epoch = (
                        getattr(g_infer_context, "radix_cache_insert_epoch", 0) + 1
                    )
                    self._rematch_needed = True
                self._suppress_waiters_after_failure(tx)
                tx.aborted = True
                if not self._poll_aborted_restore_async(tx):
                    remaining.append(tx)
                continue

            if tx.published_count == len(tx.pages):
                if tx.ancestor_node is not None:
                    self.radix_cache.dec_node_ref_counter(tx.ancestor_node)
                    tx.ancestor_node = None
                self.restores_completed += 1
                for rid in list(tx.waiter_req_ids):
                    self._release_waiter_from_tx(tx, rid)
                    released_any = True
                if added > 0 or published_any or released_any or tx.published_end > tx.start_len:
                    g_infer_context.radix_cache_insert_epoch = (
                        getattr(g_infer_context, "radix_cache_insert_epoch", 0) + 1
                    )
                    self._rematch_needed = True
            else:
                if released_any:
                    g_infer_context.radix_cache_insert_epoch = (
                        getattr(g_infer_context, "radix_cache_insert_epoch", 0) + 1
                    )
                    self._rematch_needed = True
                if not tx.waiter_req_ids:
                    if tx.published_end > tx.start_len and not released_any:
                        g_infer_context.radix_cache_insert_epoch = (
                            getattr(g_infer_context, "radix_cache_insert_epoch", 0) + 1
                        )
                        self._rematch_needed = True
                    tx.aborted = True
                    if not self._poll_aborted_restore_async(tx):
                        remaining.append(tx)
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

    def _commit_restore_prefix(self, tx: _InflightRestore, g_infer_context) -> Tuple[int, bool, bool]:
        """Progressively commit contiguous leading ``done`` pages into HybridAttPagedRadixCache.

        Preserves per-page allocation ownership and keeps ``tx.ancestor_node`` pinned to the
        latest published canonical child so remaining in-flight pages can safely drain on error
        or abort without freeing active H2D buffers or losing already-published prefix pages.
        Returns ``(added_tokens, published_any, failed)``.
        """
        if tx.generation != self.store.generation:
            return 0, False, True
        end_idx = tx.published_count
        while end_idx < len(tx.pages) and tx.pages[end_idx].stage == "done":
            end_idx += 1
        if end_idx == tx.published_count:
            return 0, False, False

        cur_node = tx.ancestor_node if tx.ancestor_node is not None else self.radix_cache.root_node
        if cur_node.node_prefix_total_len != tx.published_end:
            return 0, False, True

        # Fence BOTH current_stream and overlap_stream on only the completed pages' H2D events
        # (avoiding stalling compute behind later queued H2D pages on _h2d_stream); fall back to
        # wait_stream if any ready page lacked a recorded event.
        if self.use_cuda and self._h2d_stream is not None:
            cur_stream = torch.cuda.current_stream()
            overlap_stream = g_infer_context.get_overlap_stream()
            ready_events = [tx.pages[i].done_event for i in range(tx.published_count, end_idx)]
            if all(ev is not None for ev in ready_events):
                for ev in ready_events:
                    cur_stream.wait_event(ev)
                    if overlap_stream is not None and overlap_stream != cur_stream:
                        overlap_stream.wait_event(ev)
            else:
                cur_stream.wait_stream(self._h2d_stream)
                if overlap_stream is not None and overlap_stream != cur_stream:
                    overlap_stream.wait_stream(self._h2d_stream)

        added_tokens = 0
        published_any = False
        committed_cross_rank_pages = 0
        committed_same_rank_pages = 0
        failed = False
        try:
            for idx in range(tx.published_count, end_idx):
                page = tx.pages[idx]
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
                # Explicit per-page ownership transfer: for duplicate pages, clear each handle ONLY
                # after its corresponding free() succeeds so a mid-free exception never leaks capacity.
                if is_dup:
                    if page_mems is not None:
                        self.att_state_manager.full_att_allocator.free(page_mems)
                        page.kv_mems_cpu = None
                    if page_slot >= 0:
                        self.att_state_manager.bounded_att_big_page_allocator.free([page_slot])
                        page.big_page_slot = -1
                else:
                    page.kv_mems_cpu = None
                    page.big_page_slot = -1
                    added_tokens += self.big_page_tokens
                    if self._is_node_shared:
                        if page.source_owner_rank >= 0 and page.source_owner_rank != self._dp_rank_in_node:
                            committed_cross_rank_pages += 1
                        else:
                            committed_same_rank_pages += 1
                page.done_event = None
                # Pin the new canonical child BEFORE releasing the previous transaction anchor pin.
                self.radix_cache.add_node_ref_counter(child_node)
                if tx.ancestor_node is not None:
                    self.radix_cache.dec_node_ref_counter(tx.ancestor_node)
                tx.ancestor_node = child_node
                cur_node = child_node
                tx.published_count = idx + 1
                tx.published_end = int(child_node.node_prefix_total_len)
                published_any = True
        except Exception as exc:
            logger.warning("HostPrefixL2 restore commit failed mid-prefix: %s", exc)
            failed = True
        # R2-09: update local counters once and keep shared telemetry best-effort outside radix-commit try/except.
        if added_tokens > 0:
            self.restored_tokens_total += added_tokens
        if committed_cross_rank_pages > 0 or committed_same_rank_pages > 0:
            self.cross_rank_restore_hits += committed_cross_rank_pages
            self.cross_rank_restored_tokens_total += committed_cross_rank_pages * self.big_page_tokens
            try:
                self.store.record_committed_restore_hits(committed_cross_rank_pages, committed_same_rank_pages)
            except Exception as exc:
                logger.warning("HostPrefixL2 committed restore telemetry update failed: %s", exc)
        return added_tokens, published_any, failed

    def _commit_restore_tx(self, tx: _InflightRestore, g_infer_context) -> int:
        """Atomically commit detached restored big pages one page at a time into HybridAttPagedRadixCache."""
        added_tokens, published_any, failed = self._commit_restore_prefix(tx, g_infer_context)
        if failed:
            self._suppress_waiters_after_failure(tx)
            self._free_detached_restore_resources(tx)
        if tx.ancestor_node is not None:
            self.radix_cache.dec_node_ref_counter(tx.ancestor_node)
            tx.ancestor_node = None
        if published_any or added_tokens > 0:
            g_infer_context.radix_cache_insert_epoch = getattr(g_infer_context, "radix_cache_insert_epoch", 0) + 1
        if not failed and tx.published_count == len(tx.pages):
            self.restores_completed += 1
        return added_tokens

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
            self._release_waiter_from_tx(tx, rid)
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
                if self._is_cp_leader:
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
                committed, finish_gen, finish_evict = self.store.finish_write_slot(
                    sp.slab_slot, sp.generation, success=ok
                )
                self.store.release_ring_slot(sp.ring_slot)
                if committed:
                    self.spills_completed += 1
                    if self._is_node_shared:
                        slot_ver = self.store.get_slot_version_lockfree(sp.slab_slot)
                        self._remember_spilled_key(
                            sp.key,
                            gen=finish_gen,
                            evictions_total=finish_evict,
                            slot_id=sp.slab_slot,
                            slot_version=slot_ver,
                        )
                else:
                    self.spills_dropped += 1
        self._inflight_spills = remaining

    def _compute_spill_pinned_union_tokens(
        self, candidate_node, extra_pending_nodes: Sequence[object] = ()
    ) -> Tuple[int, int]:
        """Return ``(newly_pinned_by_candidate, total_spill_exclusive_union_tokens)``.

        Counts the exact union of ancestor nodes across all active spills (whose HBM ref is
        still held), any ``extra_pending_nodes`` already staged in the same scan batch, plus
        ``candidate_node`` that are pinned *exclusively* by L2 spills (i.e.
        ``cur.ref_counter == active_spill_ref_count``), preventing shared-ancestor undercounting
        when an earlier parent spill finishes before a deeper child spill or when
        ``max_spills_per_step > 1``.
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

        staged_ids: Set[int] = set()
        for pending_node in extra_pending_nodes:
            cur = pending_node
            while cur is not None and cur is not root:
                nid = id(cur)
                staged_ids.add(nid)
                nodes_by_id[nid] = cur
                cur = cur.parent

        newly_pinned = 0
        cur = candidate_node
        while cur is not None and cur is not root:
            nid = id(cur)
            if cur.ref_counter == 0 and nid not in staged_ids:
                newly_pinned += cur.node_value_len
            nodes_by_id[nid] = cur
            cur = cur.parent

        union_tokens = 0
        for nid, node_obj in nodes_by_id.items():
            # A node is pinned exclusively by L2 spills iff its current ref_counter equals the
            # number of active spills currently holding a ref on it (0 for staged/candidate-only unref nodes).
            if node_obj.ref_counter == spill_refs.get(nid, 0):
                union_tokens += node_obj.node_value_len
        return newly_pinned, union_tokens

    def _sync_known_spilled_cache(self) -> None:
        cur_gen = self.store.generation
        cur_evict = self.store.get_evictions_total()
        if cur_gen != self._known_spilled_gen:
            self._known_spilled_keys.clear()
            self._known_spilled_gen = cur_gen
        self._known_spilled_evictions = cur_evict

    def _is_known_spilled_lockfree(self, key: Tuple[int, int]) -> bool:
        """O(1) lock-free residency check against remembered ``(gen, slot_id, slot_version)``."""
        stamp = self._known_spilled_keys.get(key)
        if stamp is None:
            return False
        gen, slot_id, slot_ver = stamp
        if slot_id >= 0 and slot_ver >= 0 and self.store.is_key_slot_ready_lockfree(key, slot_id, gen, slot_ver):
            return True
        self._known_spilled_keys.pop(key, None)
        return False

    def _remember_spilled_key(
        self,
        key: Tuple[int, int],
        *,
        gen: Optional[int] = None,
        evictions_total: Optional[int] = None,
        slot_id: int = -1,
        slot_version: int = -1,
    ) -> None:
        if slot_id < 0 or slot_version < 0:
            return
        if gen is None:
            self._sync_known_spilled_cache()
            gen = self._known_spilled_gen
        else:
            if gen <= 0 or gen < self._known_spilled_gen:
                return
            if gen != self._known_spilled_gen:
                self._known_spilled_keys.clear()
                self._known_spilled_gen = gen
            if evictions_total is not None and evictions_total > self._known_spilled_evictions:
                self._known_spilled_evictions = evictions_total
        if len(self._known_spilled_keys) >= self._known_spilled_max_entries:
            self._known_spilled_keys.clear()
        self._known_spilled_keys[key] = (int(gen), int(slot_id), int(slot_version))

    def maybe_launch_eager_spills(self, g_infer_context) -> None:
        """Proactively launch node-shared spills (zero-op when node_shared_eager_spill is disabled)."""
        if not self._is_node_shared or not self.config.effective_node_shared_eager_spill:
            return
        with self._op_lock:
            if self._closed or self._is_cp_mode:
                return
            self._maybe_launch_spills(g_infer_context)

    @staticmethod
    def _big_page_parent_key(node, root_node) -> Optional[Tuple[int, int]]:
        parent = getattr(node, "parent", None)
        if parent is None or parent is root_node:
            return None
        if not parent.is_big_page_node() or parent.page_hash is None:
            return None
        return (int(parent.page_hash), int(parent.node_prefix_total_len))

    def _collect_pending_ancestor_chain(self, node, *, include_eligible_ancestors: bool = False) -> List[Any]:
        """Return contiguous big-page ancestors from shallowest down to ``node``.

        When ``include_eligible_ancestors`` is False (MRU queue pop), includes only live big-page
        ancestors that are currently queued (``_l2_pending=True``) so manual leaf-only enqueues
        keep exact single-node semantics while multi-page inserts always spill parent-before-child.
        When True (HBM eviction-frontier hot rescue), includes all live ``_l2_eligible`` big-page
        ancestors so the rescued hot prefix stays contiguous from root for L2 restore.
        """
        root = self.radix_cache.root_node
        chain = [node]
        cur = getattr(node, "parent", None)
        while cur is not None and cur is not root:
            if cur.parent is None or not cur.is_big_page_node() or cur.big_page_buffer_idx is None:
                break
            if include_eligible_ancestors:
                if not getattr(cur, "_l2_eligible", False):
                    break
            elif not getattr(cur, "_l2_pending", False):
                break
            chain.append(cur)
            cur = cur.parent
        chain.reverse()
        return chain

    def _collect_eviction_frontier_candidates(
        self,
        inflight_keys: set,
        max_candidates: int = 8,
        *,
        hot_only: bool = True,
        max_frontier_tokens: Optional[int] = None,
    ) -> List[Any]:
        """Inspect HBM's LRU eviction frontier for L2-eligible big pages about to be evicted.

        Walks past trailing small-page leaves (15/16 of real prompts) up to their nearest
        big-page ancestor so prefixes ending on non-big-page boundaries are rescued before
        HBM eviction. When ``max_frontier_tokens`` is set (``victim_lru`` mode), bounds
        the danger zone to the oldest ``max_frontier_tokens`` of unreferenced HBM capacity
        so L2 acts as an exclusive victim cache rather than mirroring young HBM-resident pages.
        """
        evict_set = getattr(self.radix_cache, "_evict_tree_set", None)
        if not evict_set:
            return []
        root = self.radix_cache.root_node
        rescued = []
        seen_bp_ids: Set[int] = set()
        visited_nodes: Set[int] = set()
        frontier_tokens = 0
        scanned = 0
        max_scan = max(256, max_candidates * 32)
        for cand in evict_set:
            if scanned >= max_scan or len(rescued) >= max_candidates:
                break
            if max_frontier_tokens is not None and frontier_tokens >= max_frontier_tokens:
                break
            scanned += 1
            if cand is None or cand is root or cand.parent is None:
                continue
            if getattr(cand, "ref_counter", 0) > 0:
                break
            # Accumulate unique unreferenced exclusive-tail tokens along this eviction branch.
            if max_frontier_tokens is not None:
                cur = cand
                while cur is not None and cur is not root and getattr(cur, "ref_counter", 0) == 0:
                    cid = id(cur)
                    if cid in visited_nodes:
                        break
                    visited_nodes.add(cid)
                    frontier_tokens += int(getattr(cur, "node_value_len", 0) or 0)
                    parent = cur.parent
                    if parent is None or parent is root or len(parent.children) > 1:
                        break
                    cur = parent
            # Walk up past trailing small-page nodes to the nearest big-page ancestor.
            bp = cand
            while bp is not None and bp is not root and not bp.is_big_page_node():
                bp = bp.parent
            if bp is None or bp is root or bp.parent is None or bp.big_page_buffer_idx is None:
                continue
            bp_id = id(bp)
            if bp_id in seen_bp_ids:
                continue
            seen_bp_ids.add(bp_id)
            if not getattr(bp, "_l2_eligible", False):
                continue
            if hot_only and getattr(bp, "hit_count", 0) <= 0:
                continue
            key = (int(bp.page_hash), int(bp.node_prefix_total_len))
            if key in inflight_keys:
                continue
            if self._is_node_shared:
                if self._is_known_spilled_lockfree(key):
                    continue
            elif self.store.is_key_ready(key):
                continue
            rescued.append(bp)
        return rescued

    def _try_launch_single_spill(
        self,
        node,
        g_infer_context,
        overlap_stream,
        inflight_keys: set,
        queue,
        deferred_nodes: List[Any],
        *,
        touch_existing: bool = True,
    ) -> Tuple[bool, bool, bool]:
        """Attempt to launch one big-page spill.

        Returns ``(launched, counted_work, stop_ring_full)``.
        """
        if (
            node is None
            or node is self.radix_cache.root_node
            or node.parent is None
            or not node.is_big_page_node()
            or node.big_page_buffer_idx is None
        ):
            return False, True, False
        key = (int(node.page_hash), int(node.node_prefix_total_len))
        if key in inflight_keys:
            return False, False, False
        # F1: lock-free local seqlock filter BEFORE acquiring fcntl.flock!
        if self._is_node_shared and self._is_known_spilled_lockfree(key):
            return False, False, False
        present, is_foreign, is_ready, stamp_gen, stamp_evict, found_slot, found_ver = (
            self.store.lookup_for_spill_dedup(key, touch=touch_existing)
        )
        if present:
            if self._is_node_shared:
                self.spill_dedup_skips += 1
                if is_foreign:
                    self.spill_foreign_dedup_skips += 1
                else:
                    self.spill_same_rank_dedup_skips += 1
                # Memoize confirmed READY keys with exact (gen, slot_id, slot_version).
                if is_ready and found_slot >= 0 and found_ver >= 0:
                    self._remember_spilled_key(
                        key,
                        gen=stamp_gen,
                        evictions_total=stamp_evict,
                        slot_id=found_slot,
                        slot_version=found_ver,
                    )
            return False, False, False

        # Must-Fix #4 + #9: enforce exact union spill-pin cap across shared & disjoint paths + headroom.
        newly_pinned, union_spill_pinned = self._compute_spill_pinned_union_tokens(node)
        can_alloc = int(g_infer_context.get_can_alloc_token_num())
        if (can_alloc - newly_pinned) < self.config.spill_headroom_tokens:
            self.spills_dropped += 1
            return False, True, False
        if union_spill_pinned > self.config.max_spill_pin_tokens:
            has_active_spill_pins = any(not sp.hbm_ref_released for sp in self._inflight_spills)
            if has_active_spill_pins and newly_pinned <= self.config.max_spill_pin_tokens:
                # Transient contention with another active spill's HBM ref: defer once
                # instead of permanently discarding the page.
                deferred_nodes.append(node)
                return False, True, False
            self.spills_dropped += 1
            return False, True, False

        ring_slot = self.store.acquire_ring_slot()
        if ring_slot is None:
            self.spills_dropped += 1
            return False, True, True
        parent_key = self._big_page_parent_key(node, self.radix_cache.root_node)
        slab_slot, gen, is_dedup, is_foreign, is_ready, stamp_evict = self.store.reserve_write_slot_info(
            key, parent_key=parent_key, touch_existing=touch_existing
        )
        if slab_slot is None:
            self.store.release_ring_slot(ring_slot)
            if is_dedup:
                if self._is_node_shared:
                    self.spill_dedup_skips += 1
                    if is_foreign:
                        self.spill_foreign_dedup_skips += 1
                    else:
                        self.spill_same_rank_dedup_skips += 1
            else:
                self.spills_dropped += 1
            return False, True, False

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
        inflight_keys.add(key)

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
                inflight_keys.discard(key)
                self.radix_cache.dec_node_ref_counter(node)
                sp.hbm_ref_released = True
                self.store.finish_write_slot(slab_slot, gen, success=False)
                self.store.release_ring_slot(ring_slot)
                self.spills_dropped += 1
                return False, True, False
        return True, True, False

    def _maybe_launch_spills(self, g_infer_context) -> None:
        queue = getattr(self.radix_cache, "_l2_spill_candidates", None)
        use_victim_lru = self.config.spill_policy == "victim_lru"
        use_hot_mru = self.config.spill_policy == "hot_mru"
        if queue is None:
            return
        free_frac = min(
            self.att_state_manager.full_att_allocator.can_use_mem_size / self._kv_capacity,
            self.att_state_manager.bounded_att_big_page_allocator.free_count / self._big_capacity,
        )
        under_pressure = free_frac <= self.config.spill_start_free_frac
        eager_spill = self._is_node_shared and self.config.effective_node_shared_eager_spill
        if not under_pressure:
            if not eager_spill or not queue:
                return
            # Under cold/lightly-loaded eager sharing (HBM not under eviction pressure), yield PCIe
            # completely to active foreground restores so H2D restore latency never suffers.
            if self._inflight_restores:
                return
        elif not queue and not use_hot_mru and not use_victim_lru:
            return
        if self._is_node_shared:
            self._sync_known_spilled_cache()
        overlap_stream = g_infer_context.get_overlap_stream() if self.use_cuda else None
        # Reserve ring slots for any active restore with queued pages so foreground restores
        # never starve, while allowing spills to use spare ring slots concurrently.
        reserved_restore_slots = sum(
            1 for tx in self._inflight_restores if not tx.aborted for p in tx.pages if p.stage == "queued"
        )
        launches = 0
        work_checked = 0
        inflight_keys = {sp.key for sp in self._inflight_spills}
        deferred_nodes: List[Any] = []

        if use_victim_lru and under_pressure:
            # Exclusive victim-cache spill: spill ONLY unspilled L2-eligible big-page branches
            # inside HBM's oldest eviction danger zone (parent-first, zero L2 LRU poisoning).
            # Young HBM-resident pages stay exclusively in HBM so L2 holds HBM-evicted prefixes
            # even when L2 capacity <= HBM capacity (e.g. 256 GiB L2 vs 17,042-page HBM/node).
            max_frontier_tokens = max(
                self.big_page_tokens,
                int(self._kv_capacity * self.config.victim_frontier_frac),
            )
            evict_candidates = self._collect_eviction_frontier_candidates(
                inflight_keys,
                max_candidates=max(8, self.config.max_spill_scan_per_step),
                hot_only=False,
                max_frontier_tokens=max_frontier_tokens,
            )
            for evict_bp in evict_candidates:
                if (
                    launches >= self.config.max_spills_per_step
                    or work_checked >= self.config.max_spill_scan_per_step
                    or self.store.free_ring_slot_count <= reserved_restore_slots
                ):
                    break
                chain = self._collect_pending_ancestor_chain(evict_bp, include_eligible_ancestors=True)
                stop_all = False
                for target in chain:
                    if (
                        launches >= self.config.max_spills_per_step
                        or work_checked >= self.config.max_spill_scan_per_step
                        or self.store.free_ring_slot_count <= reserved_restore_slots
                    ):
                        break
                    if getattr(target, "_l2_pending", False):
                        try:
                            queue.remove(target)
                        except ValueError:
                            pass
                        target._l2_pending = False
                    launched, counted_work, stop_ring = self._try_launch_single_spill(
                        target,
                        g_infer_context,
                        overlap_stream,
                        inflight_keys,
                        queue,
                        deferred_nodes,
                        touch_existing=False,
                    )
                    if counted_work:
                        work_checked += 1
                    if launched:
                        launches += 1
                    if stop_ring:
                        stop_all = True
                        break
                if stop_all:
                    break
            return

        if use_hot_mru and under_pressure:
            # Rescue proven-hot (hit_count > 0) L2-eligible prefixes sitting at the HBM eviction
            # frontier before HBM evicts them, spilling their eligible ancestor chain parent-first.
            evict_candidates = self._collect_eviction_frontier_candidates(inflight_keys, hot_only=True)
            for evict_leaf in evict_candidates:
                if (
                    launches >= self.config.max_spills_per_step
                    or work_checked >= self.config.max_spill_scan_per_step
                    or self.store.free_ring_slot_count <= reserved_restore_slots
                ):
                    break
                chain = self._collect_pending_ancestor_chain(evict_leaf, include_eligible_ancestors=True)
                for target in chain:
                    if (
                        launches >= self.config.max_spills_per_step
                        or work_checked >= self.config.max_spill_scan_per_step
                        or self.store.free_ring_slot_count <= reserved_restore_slots
                    ):
                        break
                    if getattr(target, "_l2_pending", False):
                        try:
                            queue.remove(target)
                        except ValueError:
                            pass
                        target._l2_pending = False
                    launched, counted_work, stop_ring = self._try_launch_single_spill(
                        target,
                        g_infer_context,
                        overlap_stream,
                        inflight_keys,
                        queue,
                        deferred_nodes,
                        touch_existing=False,
                    )
                    if counted_work:
                        work_checked += 1
                    if launched:
                        launches += 1
                    if stop_ring:
                        break

        # Bounded launches per step to avoid monopolizing staging slots.
        # Allow a larger O(1) skip budget for dead/already-in-L2 ancestor pages so deep prefixes
        # (e.g. 37 already-resident pages on a 300K prompt) do not starve new tail pages.
        scan_budget = min(self.config.max_spill_scan_per_step, len(queue))
        skip_budget = min(max(self.config.max_spill_scan_per_step * 8, 256), len(queue))
        for _ in range(skip_budget):
            if (
                not queue
                or launches >= self.config.max_spills_per_step
                or work_checked >= scan_budget
                or self.store.free_ring_slot_count <= reserved_restore_slots
            ):
                break
            node = queue.pop() if use_hot_mru else queue.popleft()
            if node is not None:
                node._l2_pending = False
            if (
                node is None
                or node is self.radix_cache.root_node
                or node.parent is None
                or not node.is_big_page_node()
                or node.big_page_buffer_idx is None
            ):
                work_checked += 1
                continue
            if use_hot_mru:
                # Lock-free fast-path skip for already-known-spilled tail pages (zero flock!).
                tail_key = (int(node.page_hash), int(node.node_prefix_total_len))
                if self._is_node_shared and self._is_known_spilled_lockfree(tail_key):
                    continue
                chain = self._collect_pending_ancestor_chain(node, include_eligible_ancestors=False)
                chain_stop_ring = False
                for idx, target in enumerate(chain):
                    if (
                        launches >= self.config.max_spills_per_step
                        or work_checked >= scan_budget
                        or self.store.free_ring_slot_count <= reserved_restore_slots
                    ):
                        # Keep remaining unlaunched tail at the top of the MRU stack for next step.
                        deferred_nodes.append(node)
                        break
                    if target is not node and getattr(target, "_l2_pending", False):
                        try:
                            queue.remove(target)
                        except ValueError:
                            pass
                        target._l2_pending = False
                    launched, counted_work, stop_ring = self._try_launch_single_spill(
                        target, g_infer_context, overlap_stream, inflight_keys, queue, deferred_nodes
                    )
                    if counted_work:
                        work_checked += 1
                    if launched:
                        launches += 1
                    if stop_ring:
                        chain_stop_ring = True
                        break
                if chain_stop_ring:
                    break
            else:
                launched, counted_work, stop_ring = self._try_launch_single_spill(
                    node, g_infer_context, overlap_stream, inflight_keys, queue, deferred_nodes
                )
                if counted_work:
                    work_checked += 1
                if launched:
                    launches += 1
                if stop_ring:
                    break

        for deferred in reversed(deferred_nodes):
            if deferred is not None and not getattr(deferred, "_l2_pending", False):
                if queue.maxlen is not None and len(queue) >= queue.maxlen:
                    dropped = queue.popleft()
                    dropped._l2_pending = False
                deferred._l2_pending = True
                queue.append(deferred)

    # ------------------------------------------------------------------
    # CP-Safe Lockstep Collective Protocol (Phase 1 PROGRESS + Phase 2 ADMIT)
    # ------------------------------------------------------------------

    def _alloc_txid(self) -> int:
        txid = self._next_txid
        self._next_txid += 1
        return txid

    def _cp_bcast_frame(
        self,
        *,
        phase: int,
        opcode: int,
        txid: int = 0,
        chunk_idx: int = 0,
        count: int = 0,
        payload: Sequence[int] = (),
    ) -> np.ndarray:
        frame = self._cp_frame_buf
        assert frame is not None and self._cp_collective is not None
        if self._is_cp_leader:
            frame.fill(0)
            frame[0] = _CP_PROTO_VERSION
            frame[1] = self._cp_tick
            frame[2] = phase
            frame[3] = self.store.generation
            frame[4] = opcode
            frame[5] = txid
            frame[6] = chunk_idx
            frame[7] = count
            if payload:
                n = len(payload)
                if n > _CP_PAYLOAD_LEN:
                    raise ValueError(f"CP L2 frame payload overflow: {n} > {_CP_PAYLOAD_LEN}")
                frame[_CP_HEADER_LEN : _CP_HEADER_LEN + n] = payload
        self._cp_collective.broadcast_int64(frame, src=0, out=frame)
        if int(frame[0]) != _CP_PROTO_VERSION or int(frame[1]) != self._cp_tick or int(frame[2]) != phase:
            raise RuntimeError(
                f"CP L2 frame protocol mismatch on rank {self._cp_rank}: "
                f"got (v={int(frame[0])}, tick={int(frame[1])}, phase={int(frame[2])}), "
                f"expected (v={_CP_PROTO_VERSION}, tick={self._cp_tick}, phase={phase})"
            )
        return frame

    def _advance_restore_pipelines_cp(self) -> None:
        for tx in self._inflight_restores:
            if tx.aborted or tx.local_failed:
                continue
            for page in tx.pages:
                if page.stage == "queued":
                    ring_slot = self.store.acquire_ring_slot()
                    if ring_slot is None:
                        return
                    try:
                        fut = self._executor.submit(self._copy_slab_to_ring, page.slab_slot, ring_slot)
                    except Exception as exc:
                        self.store.release_ring_slot(ring_slot)
                        logger.warning("HostPrefixL2 CP restore CPU submit failed on rank %d: %s", self._cp_rank, exc)
                        tx.local_failed = True
                        break
                    page.ring_slot = ring_slot
                    page.cpu_future = fut
                    page.stage = "cpu_copy"

    def _try_sync_cuda_after_query_error(self, event, stream, context: str) -> bool:
        """Attempt to confirm CUDA transfer completion after a ``.query()`` exception.

        Returns True only if ``event.synchronize()`` or ``stream.synchronize()`` succeeds.
        Returns False when completion cannot be proven so callers fail closed without
        clearing handles or releasing ring slots / HBM refs prematurely.
        """
        if event is not None and hasattr(event, "synchronize"):
            try:
                event.synchronize()
                return True
            except Exception as exc:
                logger.warning(
                    "HostPrefixL2 CP %s event.synchronize failed on rank %d: %s",
                    context,
                    self._cp_rank,
                    exc,
                )
        if self.use_cuda and stream is not None and hasattr(stream, "synchronize"):
            try:
                stream.synchronize()
                return True
            except Exception as exc:
                logger.warning(
                    "HostPrefixL2 CP %s stream.synchronize failed on rank %d: %s",
                    context,
                    self._cp_rank,
                    exc,
                )
        return False

    def _poll_aborted_restore_local_cp(self, tx: _InflightRestore) -> bool:
        """Non-blockingly drain local futures/events/ring slots for an aborted CP restore.

        Does NOT free detached KV/big-page slots or unpin slab slots; those are released in
        lockstep only once ALL CP ranks report globally DRAINED.
        Returns True if this rank is fully drained.
        """
        still_busy = False
        for page in tx.pages:
            if page.stage in ("done", "aborted"):
                continue
            if page.stage == "queued":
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
                page.stage = "aborted"
            elif page.stage == "h2d_copy":
                if page.h2d_event is not None:
                    try:
                        done = bool(page.h2d_event.query())
                    except Exception as exc:
                        logger.warning("HostPrefixL2 CP abort h2d_event.query failed on rank %d: %s", self._cp_rank, exc)
                        tx.local_failed = True
                        done = self._try_sync_cuda_after_query_error(
                            page.h2d_event, self._h2d_stream, "abort h2d"
                        )
                    if not done:
                        still_busy = True
                        continue
                    page.h2d_event = None
                    page.cuda_submitted = False
                elif page.cuda_submitted and self.use_cuda and self._h2d_stream is not None:
                    try:
                        done = bool(self._h2d_stream.query())
                    except Exception as exc:
                        logger.warning("HostPrefixL2 CP abort h2d_stream.query failed on rank %d: %s", self._cp_rank, exc)
                        tx.local_failed = True
                        done = self._try_sync_cuda_after_query_error(None, self._h2d_stream, "abort h2d")
                    if not done:
                        still_busy = True
                        continue
                    page.cuda_submitted = False
                if page.ring_slot is not None:
                    self.store.release_ring_slot(page.ring_slot)
                    page.ring_slot = None
                page.stage = "aborted"
        return not still_busy

    def _advance_local_restores_cp(self, g_infer_context) -> None:
        if not self._inflight_restores:
            return
        overlap_stream = g_infer_context.get_overlap_stream() if self.use_cuda else None
        for tx in self._inflight_restores:
            if tx.aborted:
                self._poll_aborted_restore_local_cp(tx)
                continue
            if tx.local_failed:
                # Drain any already-submitted pages locally while waiting for global abort vote.
                self._poll_aborted_restore_local_cp(tx)
                continue
            for page in tx.pages:
                if page.stage == "done":
                    continue
                if page.stage == "cpu_copy":
                    if page.cpu_future is not None and page.cpu_future.done():
                        try:
                            page.cpu_future.result()
                        except Exception as exc:
                            logger.warning("HostPrefixL2 CP restore CPU copy failed on rank %d: %s", self._cp_rank, exc)
                            page.cpu_future = None
                            if page.ring_slot is not None:
                                self.store.release_ring_slot(page.ring_slot)
                                page.ring_slot = None
                            page.stage = "aborted"
                            tx.local_failed = True
                            break
                        page.cpu_future = None
                        # NOTE: In CP mode, slab_slot remains pinned on leader until the entire
                        # transaction is globally committed or globally drained across all ranks!
                        if not self._submit_restore_page_h2d(page, overlap_stream):
                            tx.local_failed = True
                            break
                elif page.stage == "h2d_copy":
                    h2d_done = False
                    try:
                        if page.h2d_event is not None:
                            h2d_done = bool(page.h2d_event.query())
                        elif page.cuda_submitted and self.use_cuda and self._h2d_stream is not None:
                            h2d_done = bool(self._h2d_stream.query())
                        else:
                            h2d_done = True
                    except Exception as exc:
                        logger.warning("HostPrefixL2 CP restore H2D query failed on rank %d: %s", self._cp_rank, exc)
                        tx.local_failed = True
                        if self._try_sync_cuda_after_query_error(
                            page.h2d_event, self._h2d_stream, "restore h2d"
                        ):
                            page.h2d_event = None
                            page.cuda_submitted = False
                            if page.ring_slot is not None:
                                self.store.release_ring_slot(page.ring_slot)
                                page.ring_slot = None
                            page.stage = "aborted"
                        break
                    if h2d_done:
                        page.cuda_submitted = False
                        try:
                            if page.ring_slot is not None:
                                self._copy_ring_bounded_to_pool(page.ring_slot, page.big_page_slot)
                        except Exception as exc:
                            logger.warning(
                                "HostPrefixL2 CP restore bounded copy failed on rank %d: %s", self._cp_rank, exc
                            )
                            if page.ring_slot is not None:
                                self.store.release_ring_slot(page.ring_slot)
                                page.ring_slot = None
                            page.h2d_event = None
                            page.stage = "aborted"
                            tx.local_failed = True
                            break
                        if page.ring_slot is not None:
                            self.store.release_ring_slot(page.ring_slot)
                            page.ring_slot = None
                        page.h2d_event = None
                        page.stage = "done"
        self._advance_restore_pipelines_cp()

    def _has_active_waiter_readonly(self, tx: _InflightRestore, g_infer_context) -> bool:
        req_map = g_infer_context.requests_mapping
        for rid in tx.waiter_req_ids:
            req_obj = req_map.get(rid)
            target_end = tx.waiter_target_end.get(rid, tx.target_end)
            if not (
                req_obj is None
                or req_obj.filter_mark
                or req_obj.infer_aborted
                or req_obj.finish_status.is_finished()
                or getattr(req_obj, "_prefill_started", False)
                or req_obj.cur_kv_len >= target_end
            ):
                return True
        return False

    def _unpin_tx_slab_slots_leader(self, tx: _InflightRestore) -> None:
        if not self._is_cp_leader:
            for p in tx.pages:
                p.slab_slot = -1
            return
        for p in tx.pages:
            if p.slab_slot >= 0:
                self.store.unpin_read_slot(p.slab_slot)
                p.slab_slot = -1

    def _commit_restore_tx_cp(self, tx: _InflightRestore, g_infer_context) -> Tuple[int, int, int]:
        """Commit a globally-ready CP restore and return ``(ok, added_tokens, dup_digest)``."""
        added_tokens = 0
        dup_digest = 0
        ok = 0
        try:
            cur_node = tx.ancestor_node if tx.ancestor_node is not None else self.radix_cache.root_node
            if cur_node.node_prefix_total_len != tx.start_len:
                self._free_detached_restore_resources(tx)
                return 0, 0, 0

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
                if is_dup:
                    dup_digest = ((dup_digest * 131) + idx + 1) & 0x3FFFFFFFFFFFFFFF
                    self.att_state_manager.full_att_allocator.free(page_mems)
                    page.kv_mems_cpu = None
                    self.att_state_manager.bounded_att_big_page_allocator.free([page_slot])
                    page.big_page_slot = -1
                else:
                    page.kv_mems_cpu = None
                    page.big_page_slot = -1
                    added_tokens += self.big_page_tokens
                cur_node = child_node

            g_infer_context.radix_cache_insert_epoch = getattr(g_infer_context, "radix_cache_insert_epoch", 0) + 1
            self.restores_completed += 1
            self.restored_tokens_total += added_tokens
            ok = 1
            return ok, added_tokens, dup_digest
        except Exception as exc:
            logger.warning("HostPrefixL2 CP restore commit failed on rank %d: %s", self._cp_rank, exc)
            self._suppress_waiters_after_failure(tx)
            self._free_detached_restore_resources(tx)
            return 0, added_tokens, dup_digest
        finally:
            if tx.ancestor_node is not None:
                self.radix_cache.dec_node_ref_counter(tx.ancestor_node)
                tx.ancestor_node = None

    def _is_tx_locally_drained_cp(self, tx: _InflightRestore) -> bool:
        for p in tx.pages:
            if p.cpu_future is not None and not p.cpu_future.done():
                return False
            if p.h2d_event is not None:
                try:
                    if not p.h2d_event.query():
                        return False
                except Exception as exc:
                    logger.warning("HostPrefixL2 CP drain h2d_event.query failed on rank %d: %s", self._cp_rank, exc)
                    tx.local_failed = True
                    return False
            if p.cuda_submitted and p.h2d_event is None and self.use_cuda and self._h2d_stream is not None:
                try:
                    if not self._h2d_stream.query():
                        return False
                except Exception as exc:
                    logger.warning("HostPrefixL2 CP drain h2d_stream.query failed on rank %d: %s", self._cp_rank, exc)
                    tx.local_failed = True
                    return False
            if p.ring_slot is not None:
                return False
        return True

    def _poll_transfers_cp(self, g_infer_context) -> int:
        """Phase 1 (PROGRESS): lockstep restore progress/commit/abort + spill ref release & scan."""
        assert self._cp_collective is not None
        self._cp_tick += 1
        committed_tokens = 0

        # 1. Advance local restore pipelines (non-blocking, no tree/slab-pin mutation).
        self._advance_local_restores_cp(g_infer_context)

        # 2. Agree on restore TX status across the CP group (exact same TX list order on all ranks).
        if self._inflight_restores:
            num_txs = len(self._inflight_restores)
            global_masks: List[int] = []
            for base in range(0, num_txs, _CP_FRAME_LEN):
                chunk = self._inflight_restores[base : base + _CP_FRAME_LEN]
                local_vec = np.zeros(len(chunk), dtype=np.int64)
                for i, tx in enumerate(chunk):
                    mask = 0
                    if tx.local_failed:
                        mask |= 1
                    if not all(p.stage == "done" for p in tx.pages):
                        mask |= 2
                    if not tx.aborted or not self._is_tx_locally_drained_cp(tx):
                        mask |= 4
                    if self._is_cp_leader:
                        if not tx.aborted and not self._has_active_waiter_readonly(tx, g_infer_context):
                            mask |= 8
                        if tx.generation != self.store.generation:
                            mask |= 16
                    local_vec[i] = mask
                reduced = self._cp_collective.all_reduce_int64(local_vec, op="bor")
                global_masks.extend(int(x) for x in reduced.tolist())

            remaining: List[_InflightRestore] = []
            for tx_idx, (tx, gmask) in enumerate(zip(self._inflight_restores, global_masks)):
                if tx.aborted:
                    if (gmask & 4) == 0:
                        # ALL CP ranks are drained: free detached resources & unpin slab slots in lockstep.
                        self._free_detached_restore_resources(tx)
                        if tx.ancestor_node is not None:
                            self.radix_cache.dec_node_ref_counter(tx.ancestor_node)
                            tx.ancestor_node = None
                        self._unpin_tx_slab_slots_leader(tx)
                    else:
                        remaining.append(tx)
                    continue

                if (gmask & (1 | 8 | 16)) != 0:
                    if (gmask & 1) != 0:
                        self._suppress_waiters_after_failure(tx)
                    tx.aborted = True
                    for rid in list(tx.waiter_req_ids):
                        self._waiting_req_ids.pop(rid, None)
                    tx.waiter_req_ids.clear()
                    tx.waiter_started_at.clear()
                    tx.waiter_target_end.clear()
                    self._poll_aborted_restore_local_cp(tx)
                    # Wait for next tick's global DRAINED confirmation before unpinning slab slots.
                    remaining.append(tx)
                    continue

                if (gmask & 2) == 0:
                    # ALL CP ranks finished H2D + bounded copy with zero failures -> commit in lockstep!
                    try:
                        c_ok, added, dup_digest = self._commit_restore_tx_cp(tx, g_infer_context)
                        verify = self._cp_collective.all_reduce_int64(
                            [c_ok, added, dup_digest, -added, -dup_digest], op="min"
                        )
                        if (
                            int(verify[0]) != 1
                            or int(verify[1]) != -int(verify[3])
                            or int(verify[2]) != -int(verify[4])
                        ):
                            raise RuntimeError(
                                f"HostPrefixL2 CP restore commit diverged on rank {self._cp_rank} "
                                f"(txid={tx.txid}, local=({c_ok}, {added}, {dup_digest}), "
                                f"reduced={verify.tolist()})"
                            )
                        committed_tokens += added
                    except Exception:
                        self._inflight_restores = remaining + self._inflight_restores[tx_idx + 1 :]
                        raise
                    finally:
                        self._unpin_tx_slab_slots_leader(tx)
                        for rid in list(tx.waiter_req_ids):
                            self._waiting_req_ids.pop(rid, None)
                        tx.waiter_req_ids.clear()
                        tx.waiter_started_at.clear()
                        tx.waiter_target_end.clear()
                else:
                    remaining.append(tx)

            self._inflight_restores = remaining
            if self._inflight_restores:
                self._advance_restore_pipelines_cp()

        # 3. Spill progress & launch lockstep sync (leader decides, peers mirror radix refcounts).
        self._sync_spills_cp(g_infer_context)
        return committed_tokens

    def _leader_prepare_spill_progress_cp(
        self, g_infer_context
    ) -> Tuple[List[int], List[_InflightSpill], int, List[Tuple[int, _InflightSpill]]]:
        """Leader advances local spill futures/events and computes lockstep release & scan decisions."""
        release_txids: List[int] = []
        ready_for_cpu_submit: List[_InflightSpill] = []
        still_inflight: List[_InflightSpill] = []

        for sp in self._inflight_spills:
            if not sp.hbm_ref_released:
                if sp.d2h_event is not None:
                    try:
                        d2h_done = bool(sp.d2h_event.query())
                    except Exception as exc:
                        logger.warning("HostPrefixL2 CP spill d2h_event.query failed: %s", exc)
                        sp.failed = True
                        d2h_done = self._try_sync_cuda_after_query_error(
                            sp.d2h_event, self._d2h_stream, "spill d2h"
                        )
                    if not d2h_done:
                        still_inflight.append(sp)
                        continue
                    sp.d2h_event = None
                    sp.cuda_submitted = False
                elif sp.cuda_submitted and self.use_cuda and self._d2h_stream is not None:
                    try:
                        d2h_done = bool(self._d2h_stream.query())
                    except Exception as exc:
                        logger.warning("HostPrefixL2 CP spill d2h_stream.query failed: %s", exc)
                        sp.failed = True
                        d2h_done = self._try_sync_cuda_after_query_error(None, self._d2h_stream, "spill d2h")
                    if not d2h_done:
                        still_inflight.append(sp)
                        continue
                    sp.cuda_submitted = False
                if not sp.failed:
                    try:
                        for spec in self.layout.bounded_specs:
                            src = spec.state.big_pages_pool.buffer[sp.node.big_page_buffer_idx]
                            dst = (
                                self.store.ring_buffer[sp.ring_slot, spec.byte_start : spec.byte_end]
                                .view(spec.dtype)
                                .view(spec.shape)
                            )
                            _copy_cpu_tensor(dst, src)
                    except Exception as exc:
                        logger.warning("HostPrefixL2 CP spill bounded copy failed: %s", exc)
                        sp.failed = True
                release_txids.append(sp.txid)
                ready_for_cpu_submit.append(sp)
                still_inflight.append(sp)
            else:
                if sp.cpu_future is not None and not sp.cpu_future.done():
                    still_inflight.append(sp)
                    continue
                ok = False
                if not sp.failed and sp.cpu_future is not None:
                    try:
                        sp.cpu_future.result()
                        ok = True
                    except Exception as exc:
                        logger.warning("HostPrefixL2 CP spill CPU copy failed: %s", exc)
                        ok = False
                    sp.cpu_future = None
                committed, finish_gen, finish_evict = self.store.finish_write_slot(
                    sp.slab_slot, sp.generation, success=ok
                )
                self.store.release_ring_slot(sp.ring_slot)
                if committed:
                    self.spills_completed += 1
                    if self._is_node_shared:
                        slot_ver = self.store.get_slot_version_lockfree(sp.slab_slot)
                        self._remember_spilled_key(
                            sp.key,
                            gen=finish_gen,
                            evictions_total=finish_evict,
                            slot_id=sp.slab_slot,
                            slot_version=slot_ver,
                        )
                else:
                    self.spills_dropped += 1

        self._inflight_spills = still_inflight

        # Plan new spill launches (only when no active restores and HBM free <= spill_start_free_frac).
        popped_count = 0
        launched: List[Tuple[int, _InflightSpill]] = []
        queue = getattr(self.radix_cache, "_l2_spill_candidates", None)
        if not self._inflight_restores and queue:
            free_frac = min(
                self.att_state_manager.full_att_allocator.can_use_mem_size / self._kv_capacity,
                self.att_state_manager.bounded_att_big_page_allocator.free_count / self._big_capacity,
            )
            if free_frac <= self.config.spill_start_free_frac and self.store.free_ring_slot_count > 0:
                max_launches_per_frame = min(self.config.max_spills_per_step, (_CP_PAYLOAD_LEN - 1) // 5)
                cumulative_newly_pinned = 0
                can_alloc_base = int(g_infer_context.get_can_alloc_token_num())
                for _ in range(self.config.max_spill_scan_per_step):
                    if not queue or len(launched) >= max_launches_per_frame or not self.store.free_ring_slot_count:
                        break
                    pop_offset = popped_count
                    node = queue.popleft()
                    popped_count += 1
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
                    if self.store.touch_key(key):
                        continue
                    newly_pinned, union_spill_pinned = self._compute_spill_pinned_union_tokens(
                        node, extra_pending_nodes=[s.node for _, s in launched]
                    )
                    if (
                        union_spill_pinned > self.config.max_spill_pin_tokens
                        or (can_alloc_base - cumulative_newly_pinned - newly_pinned) < self.config.spill_headroom_tokens
                    ):
                        self.spills_dropped += 1
                        continue
                    ring_slot = self.store.acquire_ring_slot()
                    if ring_slot is None:
                        self.spills_dropped += 1
                        break
                    parent_key = self._big_page_parent_key(node, self.radix_cache.root_node)
                    reserved = self.store.reserve_write_slot(key, parent_key=parent_key)
                    if reserved is None:
                        self.store.release_ring_slot(ring_slot)
                        self.spills_dropped += 1
                        continue
                    slab_slot, gen = reserved
                    sp = _InflightSpill(
                        node=node,
                        key=key,
                        slab_slot=slab_slot,
                        ring_slot=ring_slot,
                        generation=gen,
                        d2h_event=None,
                        newly_pinned_tokens=newly_pinned,
                        txid=self._alloc_txid(),
                    )
                    cumulative_newly_pinned += newly_pinned
                    launched.append((pop_offset, sp))

        return release_txids, ready_for_cpu_submit, popped_count, launched

    def _leader_finish_spill_actions_cp(
        self,
        ready_for_cpu_submit: List[_InflightSpill],
        launched: List[Tuple[int, _InflightSpill]],
        g_infer_context,
    ) -> None:
        # 1. Release HBM refs on leader & submit ring->slab copies for completed D2H spills.
        if ready_for_cpu_submit:
            finished_failed_txids: Set[int] = set()
            for sp in ready_for_cpu_submit:
                self.radix_cache.dec_node_ref_counter(sp.node)
                sp.hbm_ref_released = True
                if sp.failed or sp.generation != self.store.generation:
                    self.store.finish_write_slot(sp.slab_slot, sp.generation, success=False)
                    self.store.release_ring_slot(sp.ring_slot)
                    self.spills_dropped += 1
                    finished_failed_txids.add(sp.txid)
                    continue
                try:
                    sp.cpu_future = self._executor.submit(self._copy_ring_to_slab, sp.ring_slot, sp.slab_slot)
                except Exception as exc:
                    logger.warning("HostPrefixL2 CP spill CPU submit failed: %s", exc)
                    sp.failed = True
                    self.store.finish_write_slot(sp.slab_slot, sp.generation, success=False)
                    self.store.release_ring_slot(sp.ring_slot)
                    self.spills_dropped += 1
                    finished_failed_txids.add(sp.txid)
            if finished_failed_txids:
                self._inflight_spills = [s for s in self._inflight_spills if s.txid not in finished_failed_txids]

        # 2. Pin newly launched spills on leader & submit GPU D2H.
        if launched:
            overlap_stream = g_infer_context.get_overlap_stream() if self.use_cuda else None
            for _pop_offset, sp in launched:
                self.radix_cache.add_node_ref_counter(sp.node)
                self._inflight_spills.append(sp)
                try:
                    if self.use_cuda and self._d2h_stream is not None:
                        cur_stream = torch.cuda.current_stream()
                        with torch.cuda.stream(self._d2h_stream):
                            self._d2h_stream.wait_stream(cur_stream)
                            if overlap_stream is not None and overlap_stream != cur_stream:
                                self._d2h_stream.wait_stream(overlap_stream)
                            sp.cuda_submitted = True
                            tok_idx = self._stage_indices(sp.ring_slot, sp.node.token_mem_index_value)
                            for state, layout in self.layout.full_layouts:
                                state.write_to_cpu(
                                    token_indices=tok_idx,
                                    cpu_page_buffers=self.store.ring_buffer,
                                    cpu_page_indices=[sp.ring_slot],
                                    layout=layout,
                                )
                            d2h_event = torch.cuda.Event()
                            d2h_event.record(self._d2h_stream)
                            sp.d2h_event = d2h_event
                    else:
                        for state, layout in self.layout.full_layouts:
                            state.write_to_cpu(
                                token_indices=sp.node.token_mem_index_value,
                                cpu_page_buffers=self.store.ring_buffer,
                                cpu_page_indices=[sp.ring_slot],
                                layout=layout,
                            )
                except Exception as exc:
                    # Keep sp in _inflight_spills with sp.failed=True so the NEXT PROGRESS tick
                    # releases HBM ref in lockstep across ALL CP ranks via _OP_SPILL_RELEASE!
                    logger.warning("HostPrefixL2 CP spill D2H submit failed: %s", exc)
                    sp.failed = True
                    if sp.cuda_submitted and self._d2h_stream is not None:
                        try:
                            d2h_event = torch.cuda.Event()
                            d2h_event.record(self._d2h_stream)
                            sp.d2h_event = d2h_event
                        except Exception:
                            sp.d2h_event = None

    def _sync_spills_cp(self, g_infer_context) -> None:
        if self._is_cp_leader:
            release_txids, ready_for_cpu_submit, popped_count, launched = self._leader_prepare_spill_progress_cp(
                g_infer_context
            )
            had_spill_ops = bool(release_txids) or popped_count > 0
            for base in range(0, len(release_txids), _CP_PAYLOAD_LEN):
                chunk = release_txids[base : base + _CP_PAYLOAD_LEN]
                self._cp_bcast_frame(
                    phase=_CP_PHASE_PROGRESS,
                    opcode=_OP_SPILL_RELEASE,
                    count=len(chunk),
                    payload=chunk,
                )
            if popped_count > 0:
                payload = [popped_count]
                for pop_offset, sp in launched:
                    h_lo, h_hi = _hash_to_i64_pair(sp.key[0])
                    payload.extend([pop_offset, sp.txid, h_lo, h_hi, sp.key[1]])
                self._cp_bcast_frame(
                    phase=_CP_PHASE_PROGRESS,
                    opcode=_OP_SPILL_SCAN,
                    count=len(launched),
                    payload=payload,
                )
            self._cp_bcast_frame(phase=_CP_PHASE_PROGRESS, opcode=_OP_END)
            if had_spill_ops:
                replay_ok = int(self._cp_collective.all_reduce_int64([1], op="min")[0])
                if replay_ok != 1:
                    for _pop_offset, sp in launched:
                        self.store.finish_write_slot(sp.slab_slot, sp.generation, success=False)
                        self.store.release_ring_slot(sp.ring_slot)
                    raise RuntimeError(
                        f"HostPrefixL2 CP spill replay diverged across CP group on rank {self._cp_rank}"
                    )
            self._leader_finish_spill_actions_cp(ready_for_cpu_submit, launched, g_infer_context)
            return

        # Followers replay leader's exact spill refcount releases & FIFO pops/pins.
        # Drain through _OP_END and confirm replay_ok collectively when spill ops occurred so all
        # CP ranks fail coherently without stranding the leader in ADMIT.
        queue = getattr(self.radix_cache, "_l2_spill_candidates", None)
        had_spill_ops = False
        replay_err: Optional[Exception] = None
        while True:
            frame = self._cp_bcast_frame(phase=_CP_PHASE_PROGRESS, opcode=_OP_END)
            op = int(frame[4])
            count = int(frame[7])
            if op == _OP_END:
                break
            had_spill_ops = True
            if replay_err is not None:
                continue
            try:
                if op == _OP_SPILL_RELEASE:
                    for i in range(count):
                        txid = int(frame[_CP_HEADER_LEN + i])
                        pin = self._cp_peer_spill_pins.pop(txid, None)
                        if pin is None:
                            raise RuntimeError(
                                f"HostPrefixL2 CP follower rank {self._cp_rank} missing spill pin txid={txid}"
                            )
                        self.radix_cache.dec_node_ref_counter(pin.node)
                elif op == _OP_SPILL_SCAN:
                    popped_count = int(frame[_CP_HEADER_LEN])
                    if queue is None or len(queue) < popped_count:
                        raise RuntimeError(
                            f"HostPrefixL2 CP follower rank {self._cp_rank} spill FIFO underflow "
                            f"(need {popped_count}, have {0 if queue is None else len(queue)})"
                        )
                    popped_nodes = []
                    for _ in range(popped_count):
                        node = queue.popleft()
                        if node is not None:
                            node._l2_pending = False
                        popped_nodes.append(node)
                    for i in range(count):
                        off = _CP_HEADER_LEN + 1 + i * 5
                        pop_idx = int(frame[off])
                        txid = int(frame[off + 1])
                        h_val = _i64_pair_to_hash(int(frame[off + 2]), int(frame[off + 3]))
                        prefix_len = int(frame[off + 4])
                        node = popped_nodes[pop_idx] if 0 <= pop_idx < len(popped_nodes) else None
                        if (
                            node is None
                            or node is self.radix_cache.root_node
                            or node.parent is None
                            or not node.is_big_page_node()
                            or int(node.page_hash) != h_val
                            or int(node.node_prefix_total_len) != prefix_len
                        ):
                            raise RuntimeError(
                                f"HostPrefixL2 CP follower rank {self._cp_rank} spill candidate diverged "
                                f"(txid={txid}, expected prefix_len={prefix_len})"
                            )
                        self.radix_cache.add_node_ref_counter(node)
                        self._cp_peer_spill_pins[txid] = _CpPeerSpillPin(txid=txid, node=node)
                else:
                    raise RuntimeError(f"HostPrefixL2 CP unexpected PROGRESS opcode {op}")
            except Exception as exc:
                replay_err = exc
        if had_spill_ops:
            replay_ok = int(self._cp_collective.all_reduce_int64([1 if replay_err is None else 0], op="min")[0])
            if replay_ok != 1:
                if replay_err is not None:
                    raise replay_err
                raise RuntimeError(
                    f"HostPrefixL2 CP spill replay diverged across CP group on rank {self._cp_rank}"
                )

    def _leader_plan_admit_cp(
        self, ready_reqs: list, g_infer_context, leased_req_indices
    ) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]], List[Tuple[int, int, int, int, List[Tuple[int, int, int]]]]]:
        """Leader evaluates timeouts, dead waiters, coalescing joins, and new restore proposals."""
        now = time.monotonic()
        drops: List[Tuple[int, int, int]] = []  # (req_id, target_end, is_timeout)
        req_map = g_infer_context.requests_mapping

        for rid, tx in list(self._waiting_req_ids.items()):
            target_end = tx.waiter_target_end.get(rid, tx.target_end)
            started_at = tx.waiter_started_at.get(rid, now)
            req_obj = req_map.get(rid)
            if (now - started_at) >= self.config.max_restore_wait_s:
                drops.append((rid, target_end, 1))
            elif (
                req_obj is None
                or req_obj.filter_mark
                or req_obj.infer_aborted
                or req_obj.finish_status.is_finished()
                or getattr(req_obj, "_prefill_started", False)
                or req_obj.cur_kv_len >= target_end
            ):
                drops.append((rid, target_end, 0))

        dropped_rids = {d[0] for d in drops}
        dropped_timeout_targets: Dict[int, int] = dict(self._timed_out_req_targets)
        for rid, target_end, is_timeout in drops:
            if is_timeout:
                dropped_timeout_targets[rid] = max(dropped_timeout_targets.get(rid, 0), target_end)

        joins: List[Tuple[int, int, int]] = []  # (txid, req_id, waiter_target)
        starts: List[Tuple[int, int, int, int, List[Tuple[int, int, int]]]] = []
        # Each start: (txid, req_id, start_len, generation, [(page_hash, prefix_end, slab_slot), ...])

        if (self.store.has_ready_entries() or self._inflight_restores) and ready_reqs:
            min_tokens = self.config.min_tokens
            probes = 0
            max_probes = 32
            count = len(ready_reqs)
            max_total_scan = min(count, 512)
            offset = self._restore_scan_offset % count
            last_idx = offset
            joined_rids: Set[int] = set()
            for step in range(max_total_scan):
                idx = (offset + step) % count
                last_idx = (idx + 1) % count
                req = ready_reqs[idx]
                if req.shm_req.input_len < min_tokens:
                    continue
                if (req.req_id in self._waiting_req_ids and req.req_id not in dropped_rids) or req.req_id in joined_rids:
                    continue
                if not self._is_restore_eligible(req, leased_req_indices):
                    continue
                allow_launch = (
                    len(starts) < self.config.max_restores_per_step
                    and (len(self._inflight_restores) + len(starts)) < self.store.ring_slots
                )
                if not allow_launch and not self._inflight_restores:
                    break
                probes += 1

                start_len = req.cur_kv_len
                hybrid_cache_len = req.hybrid_cache_len or 0
                raw_cap = min(req.shm_req.input_len - 1, hybrid_cache_len)
                pre_media_limit = self.get_pre_media_text_limit(req)
                if pre_media_limit is not None:
                    raw_cap = min(raw_cap, pre_media_limit)
                max_len = (raw_cap // self.big_page_tokens) * self.big_page_tokens
                if max_len <= start_len:
                    continue
                all_hashes = get_req_hybrid_block_hashs(req)
                max_len = min(max_len, (len(all_hashes) // self.big_page_num) * self.big_page_tokens)
                if max_len <= start_len:
                    continue
                timed_out_target = dropped_timeout_targets.get(req.req_id, 0)
                if timed_out_target >= max_len:
                    continue

                probe_keys: List[Tuple[int, int]] = []
                for page_end in range(start_len + self.big_page_tokens, max_len + 1, self.big_page_tokens):
                    blk_idx = page_end // self.hash_page_size - 1
                    probe_keys.append((int(all_hashes[blk_idx]), page_end))
                    if len(probe_keys) >= self.config.max_pages_per_restore:
                        break
                if not probe_keys:
                    continue
                base_node = req.shared_kv_node if req.shared_kv_node is not None else self.radix_cache.root_node
                if probe_keys[0][0] in base_node.children:
                    continue

                # Coalesce onto an active restore if shared missing prefix qualifies.
                first_key = probe_keys[0]
                coalesced = False
                for existing_tx in self._inflight_restores:
                    if (
                        not existing_tx.aborted
                        and existing_tx.generation == self.store.generation
                        and first_key in existing_tx.restoring_keys
                    ):
                        off = next((i for i, p in enumerate(existing_tx.pages) if p.key == first_key), None)
                        if off is None:
                            continue
                        shared_pages = 0
                        while (
                            shared_pages < len(probe_keys)
                            and (off + shared_pages) < len(existing_tx.pages)
                            and probe_keys[shared_pages] == existing_tx.pages[off + shared_pages].key
                        ):
                            shared_pages += 1
                        shared_tokens = shared_pages * self.big_page_tokens
                        if shared_tokens < self.config.min_restore_tokens:
                            continue
                        if shared_pages < len(probe_keys) and (shared_pages * 2) < len(existing_tx.pages):
                            continue
                        waiter_target = start_len + shared_tokens
                        if timed_out_target >= waiter_target:
                            coalesced = True
                            break
                        joins.append((existing_tx.txid, req.req_id, waiter_target))
                        joined_rids.add(req.req_id)
                        coalesced = True
                        break
                if coalesced:
                    if probes >= max_probes:
                        break
                    continue

                if allow_launch:
                    pinned = self.store.lookup_and_pin_prefix(probe_keys)
                    if pinned:
                        can_alloc = max(
                            0, int(g_infer_context.get_can_alloc_token_num()) - self.config.restore_headroom_tokens
                        )
                        take_pages = min(len(pinned), can_alloc // self.big_page_tokens)
                        prospective_target = start_len + take_pages * self.big_page_tokens
                        if (
                            take_pages > 0
                            and take_pages * self.big_page_tokens >= self.config.min_restore_tokens
                            and timed_out_target < prospective_target
                        ):
                            for _, slot_id, _ in pinned[take_pages:]:
                                self.store.unpin_read_slot(slot_id)
                            pinned = pinned[:take_pages]
                            gen = pinned[0][2]
                            page_specs = [(k[0], k[1], slot_id) for k, slot_id, _ in pinned]
                            starts.append((self._alloc_txid(), req.req_id, start_len, gen, page_specs))
                            joined_rids.add(req.req_id)
                        else:
                            for _, slot_id, _ in pinned:
                                self.store.unpin_read_slot(slot_id)

                if probes >= max_probes:
                    break
            self._restore_scan_offset = last_idx

        return drops, joins, starts

    def _apply_cp_drop_waiter(self, req_id: int, target_end: int, is_timeout: bool) -> None:
        if is_timeout:
            prev = self._timed_out_req_targets.get(req_id, 0)
            self._timed_out_req_targets[req_id] = max(prev, target_end)
        tx = self._waiting_req_ids.pop(req_id, None)
        if tx is not None:
            tx.waiter_req_ids.discard(req_id)
            tx.waiter_started_at.pop(req_id, None)
            tx.waiter_target_end.pop(req_id, None)

    def _apply_cp_join(self, txid: int, req_id: int, waiter_target: int, now: float) -> None:
        tx = next((t for t in self._inflight_restores if t.txid == txid), None)
        if tx is None:
            raise RuntimeError(f"HostPrefixL2 CP rank {self._cp_rank} missing restore txid={txid} for JOIN")
        tx.waiter_req_ids.add(req_id)
        tx.waiter_started_at[req_id] = now
        tx.waiter_target_end[req_id] = waiter_target
        self._waiting_req_ids[req_id] = tx

    def _execute_cp_start_proposal(
        self,
        *,
        txid: int,
        req_id: int,
        start_len: int,
        generation: int,
        page_specs: List[Tuple[int, int, int]],
        g_infer_context,
        leased_req_indices,
        now: float,
    ) -> bool:
        """Execute a lockstep pre-mutation vote -> eviction -> pre-alloc vote -> alloc for CP START."""
        assert self._cp_collective is not None
        big_alloc = self.att_state_manager.bounded_att_big_page_allocator
        take_pages = len(page_specs)

        # 1. Pre-mutation local validation (ZERO tree or allocator mutation yet).
        req = g_infer_context.requests_mapping.get(req_id)
        max_pages_local = 0
        if req is not None and big_alloc is not None and take_pages > 0 and self._is_restore_eligible(req, leased_req_indices):
            if req.cur_kv_len == start_len:
                end_len = start_len + take_pages * self.big_page_tokens
                pre_media_limit = self.get_pre_media_text_limit(req)
                all_hashes = get_req_hybrid_block_hashs(req)
                base_node = req.shared_kv_node if req.shared_kv_node is not None else self.radix_cache.root_node
                if (
                    req.shm_req.input_len > end_len
                    and (pre_media_limit is None or end_len <= pre_media_limit)
                    and base_node.node_prefix_total_len == start_len
                    and page_specs[0][0] not in base_node.children
                    and len(all_hashes) >= (end_len // self.hash_page_size)
                ):
                    hashes_match = True
                    for page_hash, prefix_end, _slot in page_specs:
                        blk_idx = prefix_end // self.hash_page_size - 1
                        if int(all_hashes[blk_idx]) != page_hash:
                            hashes_match = False
                            break
                    if hashes_match:
                        can_alloc = max(
                            0, int(g_infer_context.get_can_alloc_token_num()) - self.config.restore_headroom_tokens
                        )
                        max_pages_local = min(take_pages, can_alloc // self.big_page_tokens)

        agreed_cap = int(self._cp_collective.all_reduce_int64([max_pages_local], op="min")[0])
        if agreed_cap <= 0 or agreed_cap * self.big_page_tokens < self.config.min_restore_tokens:
            # Nobody mutated anything -> leader unpins all slab slots cleanly.
            if self._is_cp_leader:
                for _, _, slot_id in page_specs:
                    self.store.unpin_read_slot(slot_id)
            return False

        # 2. Deterministic lockstep eviction on ALL CP ranks for agreed_cap pages.
        # Catch local eviction exceptions so every rank still enters the second all_reduce_int64
        # and fails coherently across the CP group without a 300s hang or silent tree divergence.
        evict_ok = 1
        evict_exc: Optional[Exception] = None
        try:
            self.radix_cache.free_radix_cache_to_get_enough_token(agreed_cap * self.big_page_tokens)
            if big_alloc.free_count < agreed_cap:
                self.radix_cache.free_radix_cache_for_big_pages(agreed_cap)
            avail_kv_pages = int(self.att_state_manager.full_att_allocator.can_use_mem_size) // self.big_page_tokens
            avail_local = min(agreed_cap, avail_kv_pages, int(big_alloc.free_count))
        except Exception as exc:
            logger.warning(
                "HostPrefixL2 CP eviction failed on rank %d (txid=%d): %s", self._cp_rank, txid, exc
            )
            avail_local = 0
            evict_ok = 0
            evict_exc = exc

        # 3. Pre-alloc vote BEFORE calling alloc() so free-list order can NEVER diverge on partial alloc!
        vote = self._cp_collective.all_reduce_int64([avail_local, evict_ok], op="min")
        agreed_pages = int(vote[0])
        if int(vote[1]) != 1:
            if self._is_cp_leader:
                for _, _, slot_id in page_specs:
                    self.store.unpin_read_slot(slot_id)
            raise RuntimeError(
                f"HostPrefixL2 CP eviction diverged on rank {self._cp_rank} "
                f"(txid={txid}, local_evict_ok={evict_ok})"
            ) from evict_exc
        if agreed_pages <= 0 or agreed_pages * self.big_page_tokens < self.config.min_restore_tokens:
            if self._is_cp_leader:
                for _, _, slot_id in page_specs:
                    self.store.unpin_read_slot(slot_id)
            return False

        if self._is_cp_leader:
            for _, _, slot_id in page_specs[agreed_pages:]:
                self.store.unpin_read_slot(slot_id)
        active_specs = page_specs[:agreed_pages]

        # 4. Lockstep allocation + ancestor pin + post-alloc agreement verification.
        local_alloc_ok = 0
        kv_alloc = None
        big_slots = None
        ancestor_node = None
        ancestor_pinned = False
        tx: Optional[_InflightRestore] = None
        try:
            target_end = start_len + agreed_pages * self.big_page_tokens
            need_kv_tokens = agreed_pages * self.big_page_tokens
            kv_alloc = self.att_state_manager.full_att_allocator.alloc(need_kv_tokens)
            big_slots = big_alloc.alloc(agreed_pages) if kv_alloc is not None else None
            if kv_alloc is not None and big_slots is not None:
                ancestor_node = req.shared_kv_node
                if ancestor_node is not None:
                    self.radix_cache.add_node_ref_counter(ancestor_node)
                    ancestor_pinned = True
                token_ids = torch.tensor(
                    req.shm_req.shm_prompt_ids.arr[start_len:target_end], dtype=torch.int64, device="cpu"
                )
                pages: List[_RestorePageState] = []
                for idx, ((page_hash, prefix_end, slot_id), big_slot) in enumerate(zip(active_specs, big_slots)):
                    p_start = idx * self.big_page_tokens
                    p_end = p_start + self.big_page_tokens
                    pages.append(
                        _RestorePageState(
                            key=(page_hash, prefix_end),
                            prefix_end=prefix_end,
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
                    generation=generation,
                    start_len=start_len,
                    target_end=target_end,
                    ancestor_node=ancestor_node,
                    token_ids=token_ids,
                    pages=pages,
                    txid=txid,
                )
                self._inflight_restores.append(tx)
                self._waiting_req_ids[req.req_id] = tx
                # Ownership transferred cleanly to tx.
                kv_alloc = None
                big_slots = None
                ancestor_pinned = False
                local_alloc_ok = 1
        except Exception as exc:
            logger.warning("HostPrefixL2 CP alloc failed on rank %d (txid=%d): %s", self._cp_rank, txid, exc)
        finally:
            if local_alloc_ok == 0:
                if ancestor_pinned and ancestor_node is not None:
                    self.radix_cache.dec_node_ref_counter(ancestor_node)
                if big_slots is not None:
                    big_alloc.free(big_slots)
                if kv_alloc is not None:
                    self.att_state_manager.full_att_allocator.free(kv_alloc)

        alloc_ok = int(self._cp_collective.all_reduce_int64([local_alloc_ok], op="min")[0])
        if alloc_ok != 1:
            # Clean up any locally registered tx & leader slab read pins before raising fatal error.
            if tx is not None:
                if tx in self._inflight_restores:
                    self._inflight_restores.remove(tx)
                if self._waiting_req_ids.get(req_id) is tx:
                    self._waiting_req_ids.pop(req_id, None)
                self._free_detached_restore_resources(tx)
                if tx.ancestor_node is not None:
                    self.radix_cache.dec_node_ref_counter(tx.ancestor_node)
                    tx.ancestor_node = None
            if self._is_cp_leader:
                for _, _, slot_id in active_specs:
                    self.store.unpin_read_slot(slot_id)
            raise RuntimeError(
                f"HostPrefixL2 CP post-eviction allocation diverged on rank {self._cp_rank} "
                f"(txid={txid}, local_alloc_ok={local_alloc_ok})"
            )
        if self._is_cp_leader and tx is not None:
            self.store.promote_prefix_keys([p.key for p in tx.pages], generation=tx.generation)
        return True

    def _maybe_start_restores_cp(self, ready_reqs: list, g_infer_context, leased_req_indices) -> int:
        """Phase 2 (ADMIT): unconditional lockstep timeouts, waiter drops, joins, and restore launches."""
        assert self._cp_collective is not None
        now = time.monotonic()
        started = 0

        if self._is_cp_leader:
            drops, joins, starts = self._leader_plan_admit_cp(ready_reqs, g_infer_context, leased_req_indices)

            # 1. Broadcast waiter drops / timeouts (up to 18 per frame: 3 int64s each).
            max_drops = _CP_PAYLOAD_LEN // 3
            for base in range(0, len(drops), max_drops):
                chunk = drops[base : base + max_drops]
                payload: List[int] = []
                for rid, target_end, is_timeout in chunk:
                    payload.extend([rid, target_end, is_timeout])
                self._cp_bcast_frame(
                    phase=_CP_PHASE_ADMIT,
                    opcode=_OP_DROP_WAITER,
                    count=len(chunk),
                    payload=payload,
                )
                for rid, target_end, is_timeout in chunk:
                    self._apply_cp_drop_waiter(rid, target_end, bool(is_timeout))

            # 2. Broadcast coalescing joins (up to 18 per frame: 3 int64s each).
            max_joins = _CP_PAYLOAD_LEN // 3
            for base in range(0, len(joins), max_joins):
                chunk = joins[base : base + max_joins]
                payload = []
                for txid, rid, waiter_target in chunk:
                    payload.extend([txid, rid, waiter_target])
                self._cp_bcast_frame(
                    phase=_CP_PHASE_ADMIT,
                    opcode=_OP_JOIN,
                    count=len(chunk),
                    payload=payload,
                )
                for txid, rid, waiter_target in chunk:
                    self._apply_cp_join(txid, rid, waiter_target, now)

            # 3. Broadcast new restore proposals (header + continuation frames) & execute lockstep vote.
            first_cap = (_CP_PAYLOAD_LEN - 4) // 3  # 17 pages in header frame
            cont_cap = _CP_PAYLOAD_LEN // 3  # 18 pages per continuation frame
            for txid, req_id, start_len, gen, page_specs in starts:
                total_pages = len(page_specs)
                head_specs = page_specs[:first_cap]
                payload = [req_id, start_len, total_pages, gen]
                for page_hash, _prefix_end, slot_id in head_specs:
                    h_lo, h_hi = _hash_to_i64_pair(page_hash)
                    payload.extend([h_lo, h_hi, slot_id])
                self._cp_bcast_frame(
                    phase=_CP_PHASE_ADMIT,
                    opcode=_OP_START,
                    txid=txid,
                    chunk_idx=0,
                    count=len(head_specs),
                    payload=payload,
                )
                chunk_idx = 1
                pos = len(head_specs)
                while pos < total_pages:
                    sub = page_specs[pos : pos + cont_cap]
                    cpay: List[int] = []
                    for page_hash, _prefix_end, slot_id in sub:
                        h_lo, h_hi = _hash_to_i64_pair(page_hash)
                        cpay.extend([h_lo, h_hi, slot_id])
                    self._cp_bcast_frame(
                        phase=_CP_PHASE_ADMIT,
                        opcode=_OP_START_CONT,
                        txid=txid,
                        chunk_idx=chunk_idx,
                        count=len(sub),
                        payload=cpay,
                    )
                    pos += len(sub)
                    chunk_idx += 1

                if self._execute_cp_start_proposal(
                    txid=txid,
                    req_id=req_id,
                    start_len=start_len,
                    generation=gen,
                    page_specs=page_specs,
                    g_infer_context=g_infer_context,
                    leased_req_indices=leased_req_indices,
                    now=now,
                ):
                    started += 1

            self._cp_bcast_frame(phase=_CP_PHASE_ADMIT, opcode=_OP_END)
            if started > 0:
                self._advance_restore_pipelines_cp()
            return started

        # Followers receive and execute leader's ADMIT frames in exact order.
        while True:
            frame = self._cp_bcast_frame(phase=_CP_PHASE_ADMIT, opcode=_OP_END)
            op = int(frame[4])
            count = int(frame[7])
            if op == _OP_END:
                break
            if op == _OP_DROP_WAITER:
                for i in range(count):
                    off = _CP_HEADER_LEN + i * 3
                    self._apply_cp_drop_waiter(int(frame[off]), int(frame[off + 1]), bool(frame[off + 2]))
            elif op == _OP_JOIN:
                for i in range(count):
                    off = _CP_HEADER_LEN + i * 3
                    self._apply_cp_join(int(frame[off]), int(frame[off + 1]), int(frame[off + 2]), now)
            elif op == _OP_START:
                txid = int(frame[5])
                req_id = int(frame[_CP_HEADER_LEN])
                start_len = int(frame[_CP_HEADER_LEN + 1])
                total_pages = int(frame[_CP_HEADER_LEN + 2])
                gen = int(frame[_CP_HEADER_LEN + 3])
                page_specs: List[Tuple[int, int, int]] = []
                for i in range(count):
                    off = _CP_HEADER_LEN + 4 + i * 3
                    h_val = _i64_pair_to_hash(int(frame[off]), int(frame[off + 1]))
                    slot_id = int(frame[off + 2])
                    prefix_end = start_len + (len(page_specs) + 1) * self.big_page_tokens
                    page_specs.append((h_val, prefix_end, slot_id))
                expected_chunk = 1
                while len(page_specs) < total_pages:
                    cframe = self._cp_bcast_frame(phase=_CP_PHASE_ADMIT, opcode=_OP_END)
                    if (
                        int(cframe[4]) != _OP_START_CONT
                        or int(cframe[5]) != txid
                        or int(cframe[6]) != expected_chunk
                    ):
                        raise RuntimeError(
                            f"HostPrefixL2 CP follower rank {self._cp_rank} expected START_CONT "
                            f"(txid={txid}, chunk={expected_chunk})"
                        )
                    ccount = int(cframe[7])
                    for i in range(ccount):
                        off = _CP_HEADER_LEN + i * 3
                        h_val = _i64_pair_to_hash(int(cframe[off]), int(cframe[off + 1]))
                        slot_id = int(cframe[off + 2])
                        prefix_end = start_len + (len(page_specs) + 1) * self.big_page_tokens
                        page_specs.append((h_val, prefix_end, slot_id))
                    expected_chunk += 1
                if self._execute_cp_start_proposal(
                    txid=txid,
                    req_id=req_id,
                    start_len=start_len,
                    generation=gen,
                    page_specs=page_specs,
                    g_infer_context=g_infer_context,
                    leased_req_indices=leased_req_indices,
                    now=now,
                ):
                    started += 1
            else:
                raise RuntimeError(f"HostPrefixL2 CP unexpected ADMIT opcode {op}")

        if started > 0:
            self._advance_restore_pipelines_cp()
        return started
