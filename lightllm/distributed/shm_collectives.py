# SPDX-License-Identifier: Apache-2.0
"""Lock-free single-node `/dev/shm` atomic collectives for small int64 arrays.

Replaces millisecond-scale Gloo TCP/`eth0` control-plane collectives on single-node
(`nnodes=1`) DP/TP deployments with cache-line-isolated `/dev/shm` epoch barriers
and double-buffered payload banks (~5-20us for 8 processes).

Correctness & ABA Safety Proof
------------------------------
- Each rank ``r`` owns a dedicated 64-byte-aligned arrival counter ``arrive_epoch[r]``
  (monotonic unsigned/signed 64-bit integer, initialized to 0; never wraps in practice)
  and two 64-byte-aligned payload banks ``bank[0][r]`` and ``bank[1][r]``.
- Only rank ``r`` ever writes to ``arrive_epoch[r]`` and ``bank[*][r]``.
- Every collective call increments the rank's local ``epoch`` (1, 2, 3, ...), selects
  ``bank = epoch & 1``, writes its payload into ``bank[b][r]``, publishes
  ``arrive_epoch[r] = epoch``, spins/waits until ``arrive_epoch[s] >= epoch`` for all
  ``s in 0..world_size-1``, and only then reads ``bank[b][*]``.
- Double-buffer non-overwrite invariant: rank ``s`` cannot begin epoch ``E + 2``
  (which would reuse bank ``E & 1``) until rank ``s`` completes epoch ``E + 1``, which
  requires ``arrive_epoch[r] >= E + 1`` for every rank ``r``. Rank ``r`` only writes
  ``arrive_epoch[r] = E + 1`` *after* completing all reads from ``bank[E & 1][*]`` in
  epoch ``E``. Therefore ``max_epoch - min_epoch <= 1`` always holds, eliminating both
  ABA and bank-overwrite races without locks or kernel syscalls on the fast path.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import platform
import time
import weakref
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_SHM_MAGIC = 0x4C4C4D53484D4331  # "LLMSHMC1"
_SHM_VERSION = 1
_CACHE_LINE_BYTES = 64
_NUM_BANKS = 2
_HEADER_BYTES = _CACHE_LINE_BYTES
_SUPPORTED_OPS = ("sum", "max", "min", "band", "bor")
_SUPPORTED_FLOAT_OPS = ("sum", "max", "min")
LIGHTLLM_SHM_NODE_COLLECTIVES_ENV = "LIGHTLLM_SHM_NODE_COLLECTIVES"
LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV = "LIGHTLLM_MULTINODE_DP_SYNC_BACKEND"


def get_multinode_dp_sync_backend() -> str:
    """Return the configured inter-node leader transport for hierarchical multi-node dp_sync.

    Returns one of ``"nccl"``, ``"gloo"``, or ``"disable"``.
    Defaults to ``"nccl"`` when CUDA is available (400GbE RoCEv2 / IB RDMA on a dedicated
    high-priority CUDA stream), otherwise ``"gloo"``.
    """
    raw = os.getenv(LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV)
    if raw is None or raw.strip() == "":
        try:
            import torch

            return "nccl" if torch.cuda.is_available() else "gloo"
        except Exception:
            return "gloo"
    val = raw.strip().lower()
    if val in ("nccl", "rdma"):
        return "nccl"
    if val == "gloo":
        return "gloo"
    if val in ("disable", "disabled", "off", "0", "false", "none"):
        return "disable"
    raise ValueError(
        f"{LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV} must be one of 'nccl', 'gloo', or 'disable', got {raw!r}"
    )


def _is_x86_64_supported() -> bool:
    machine = platform.machine().lower()
    return machine in ("x86_64", "amd64") or os.getenv("LIGHTLLM_SHM_COLLECTIVES_ALLOW_NON_X86", "0") == "1"


def is_shm_node_collectives_enabled() -> bool:
    """Return True when single-node `/dev/shm` collectives are enabled (default ON on x86_64)."""
    raw = os.getenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV)
    if raw is None or raw.strip() == "":
        return _is_x86_64_supported()
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return _is_x86_64_supported()
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{LIGHTLLM_SHM_NODE_COLLECTIVES_ENV} must be boolean (0/1/true/false), got {raw!r}")


def _align_up(value: int, alignment: int = _CACHE_LINE_BYTES) -> int:
    return (value + alignment - 1) // alignment * alignment


def _resolve_shm_dir() -> str:
    shm_dir = os.getenv("LIGHTLLM_SHM_COLLECTIVE_DIR", "/dev/shm").strip() or "/dev/shm"
    if os.path.isdir(shm_dir) and os.access(shm_dir, os.W_OK):
        return shm_dir
    return "/tmp"


def _compute_layout(world_size: int, max_elems: int) -> tuple[int, int, int, int, int]:
    """Return (arrive_offset, bank0_offset, bank_stride, slot_stride, total_bytes)."""
    arrive_offset = _HEADER_BYTES
    arrive_bytes = world_size * _CACHE_LINE_BYTES
    bank0_offset = arrive_offset + arrive_bytes
    slot_stride = _align_up(max_elems * 8, _CACHE_LINE_BYTES)
    bank_stride = world_size * slot_stride
    total_bytes = bank0_offset + _NUM_BANKS * bank_stride
    return arrive_offset, bank0_offset, bank_stride, slot_stride, total_bytes


def _unlink_if_same_inode(path: str, inode: Optional[tuple[int, int]]) -> None:
    if inode is None:
        return
    try:
        st = os.stat(path)
        if (st.st_dev, st.st_ino) != inode:
            return
        os.unlink(path)
    except FileNotFoundError:
        pass


def _finalize_shm_resources(res: Dict[str, Any]) -> None:
    """Release mmap/fd (and unlink creator inode) on GC or interpreter exit if unclosed."""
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
    inode = res.get("inode")
    res["inode"] = None
    if res.get("unlink") and inode is not None:
        _unlink_if_same_inode(res["path"], inode)


class ShmNodeCollective:
    """Lock-free single-node `/dev/shm` collective group for small int64 arrays."""

    def __init__(
        self,
        name: str,
        rank: int,
        world_size: int,
        *,
        max_elems: int = 64,
        create: Optional[bool] = None,
        attach_timeout_sec: float = 30.0,
        default_timeout_sec: float = 300.0,
        spin_iters: int = 2000,
        shm_dir: Optional[str] = None,
        service_name: Optional[str] = None,
        generation: Optional[str] = None,
    ) -> None:
        if not name or "/" in name:
            raise ValueError(f"Invalid collective name: {name!r}")
        if service_name is not None and (not service_name or "/" in service_name):
            raise ValueError(f"Invalid service_name: {service_name!r}")
        if generation is not None and (not generation or "/" in generation):
            raise ValueError(f"Invalid generation: {generation!r}")
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not (0 <= rank < world_size):
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
        if max_elems < 1:
            raise ValueError(f"max_elems must be >= 1, got {max_elems}")

        machine = platform.machine().lower()
        if machine not in ("x86_64", "amd64") and os.getenv("LIGHTLLM_SHM_COLLECTIVES_ALLOW_NON_X86", "0") != "1":
            raise RuntimeError(
                f"ShmNodeCollective relies on x86_64 TSO memory ordering (detected {machine}); "
                "set LIGHTLLM_SHM_COLLECTIVES_ALLOW_NON_X86=1 only after verifying barriers."
            )

        self.name = name
        self.service_name = service_name
        self.generation = generation
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_elems = int(max_elems)
        self.default_timeout_sec = float(default_timeout_sec)
        self.spin_iters = max(1, int(spin_iters))
        self._is_creator = (self.rank == 0) if create is None else bool(create)
        self._shm_dir = shm_dir or _resolve_shm_dir()
        suffix = f"{name}_{generation}" if generation is not None else name
        filename = (
            f"{service_name}_lightllm_shm_coll_{suffix}"
            if service_name is not None
            else f"lightllm_shm_coll_{suffix}"
        )
        self._path = os.path.join(self._shm_dir, filename)
        self._epoch = 0
        self._closed = False
        self._poisoned = False
        self._inode: Optional[tuple[int, int]] = None
        self._poisoned_cell: Optional[ctypes.c_int64] = None
        self._fd: Optional[int] = None
        self._mm: Optional[mmap.mmap] = None
        self._res: Optional[Dict[str, Any]] = None
        self._finalizer: Optional[weakref.finalize] = None

        arrive_offset, bank0_offset, bank_stride, slot_stride, total_bytes = _compute_layout(
            self.world_size, self.max_elems
        )
        self._total_bytes = total_bytes

        if self.world_size == 1:
            self._arrive_cells = []
            self._my_arrive_cell = None
            self._bank_arrays = []
            return

        if self._is_creator:
            self._create_backing_file(total_bytes)
        else:
            self._wait_for_backing_file(total_bytes, attach_timeout_sec)

        fd = os.open(self._path, os.O_RDWR)
        try:
            st = os.fstat(fd)
            if st.st_size < total_bytes:
                raise RuntimeError(
                    f"SHM collective file {self._path} size {st.st_size} < expected {total_bytes}"
                )
            self._inode = (st.st_dev, st.st_ino)
            mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
        except BaseException:
            os.close(fd)
            raise

        self._fd = fd
        self._mm = mm
        self._res = {
            "mm": mm,
            "fd": fd,
            "path": self._path,
            "inode": self._inode,
            "unlink": self._is_creator,
        }
        self._finalizer = weakref.finalize(self, _finalize_shm_resources, self._res)

        # Copy header scalars and drop the numpy view BEFORE any error-path close()
        # so mmap.close() never raises BufferError and leaks self._fd.
        hdr = np.frombuffer(mm, dtype=np.uint64, count=5, offset=0)
        hdr_magic = int(hdr[0])
        hdr_version = int(hdr[1])
        hdr_world = int(hdr[2])
        hdr_max_elems = int(hdr[3])
        del hdr
        if hdr_magic != _SHM_MAGIC or hdr_version != _SHM_VERSION:
            self.close()
            raise RuntimeError(f"SHM collective header mismatch in {self._path}")
        if hdr_world != self.world_size or hdr_max_elems != self.max_elems:
            self.close()
            raise RuntimeError(
                f"SHM collective shape mismatch in {self._path}: "
                f"file=(world={hdr_world}, max_elems={hdr_max_elems}), "
                f"expected=(world={self.world_size}, max_elems={self.max_elems})"
            )

        # Header slot 5 (byte offset 40) stores a cross-process poisoned flag (0=ok, 1=poisoned).
        self._poisoned_cell = ctypes.c_int64.from_buffer(mm, 40)

        # Pre-bind per-rank cache-line-aligned int64 ctypes cells for zero-alloc polling.
        self._arrive_cells: List[ctypes.c_int64] = [
            ctypes.c_int64.from_buffer(mm, arrive_offset + r * _CACHE_LINE_BYTES)
            for r in range(self.world_size)
        ]
        self._my_arrive_cell = self._arrive_cells[self.rank]
        self._peer_arrive_cells: List[tuple[int, ctypes.c_int64]] = [
            (r, self._arrive_cells[r]) for r in range(self.world_size) if r != self.rank
        ]

        # Pre-bind zero-copy int64 numpy views for both banks and every rank.
        self._bank_arrays: List[List[np.ndarray]] = []
        for bank_idx in range(_NUM_BANKS):
            bank_base = bank0_offset + bank_idx * bank_stride
            rank_views = [
                np.frombuffer(mm, dtype=np.int64, count=self.max_elems, offset=bank_base + r * slot_stride)
                for r in range(self.world_size)
            ]
            self._bank_arrays.append(rank_views)

    def _create_backing_file(self, total_bytes: int) -> None:
        os.makedirs(self._shm_dir, exist_ok=True)
        tmp_path = f"{self._path}.tmp.{os.getpid()}.{time.monotonic_ns()}"
        fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.ftruncate(fd, total_bytes)
            mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
            try:
                # Zero-fill is guaranteed on fresh tmpfs files; write header last before replace.
                hdr = np.frombuffer(mm, dtype=np.uint64, count=5, offset=0)
                hdr[1] = _SHM_VERSION
                hdr[2] = self.world_size
                hdr[3] = self.max_elems
                hdr[4] = os.getpid()
                hdr[0] = _SHM_MAGIC
                del hdr
            finally:
                mm.close()
        except BaseException:
            os.close(fd)
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        os.close(fd)
        os.replace(tmp_path, self._path)

    def _wait_for_backing_file(self, total_bytes: int, attach_timeout_sec: float) -> None:
        deadline = time.monotonic() + max(0.1, float(attach_timeout_sec))
        while True:
            try:
                st = os.stat(self._path)
                # Creator publishes the fully truncated & initialized file via atomic os.replace(),
                # so once the header is present we can immediately open and validate shape/size.
                if st.st_size >= _HEADER_BYTES:
                    return
            except FileNotFoundError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Rank {self.rank} timed out waiting for SHM collective file {self._path} "
                    f"after {attach_timeout_sec:.1f}s"
                )
            time.sleep(0.001)

    @property
    def epoch(self) -> int:
        return self._epoch

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"ShmNodeCollective {self.name!r} is already closed")
        if self._poisoned or (self._poisoned_cell is not None and self._poisoned_cell.value != 0):
            self._poisoned = True
            raise RuntimeError(
                f"ShmNodeCollective {self.name!r} is poisoned after an incomplete/timed-out collective; "
                "recreate the collective group before retrying"
            )

    def _wait_peers(self, target_epoch: int, timeout_sec: Optional[float]) -> None:
        # Fast spin path (~5-20us for 8 local processes).
        peers = self._peer_arrive_cells
        poisoned_cell = self._poisoned_cell
        spins = 0
        spin_limit = self.spin_iters
        while True:
            if poisoned_cell.value != 0:
                self._poisoned = True
                raise RuntimeError(
                    f"ShmNodeCollective({self.name!r}) rank={self.rank} aborted: peer poisoned the collective"
                )
            all_ready = True
            for _, cell in peers:
                if cell.value < target_epoch:
                    all_ready = False
                    break
            if all_ready:
                if poisoned_cell.value != 0:
                    self._poisoned = True
                    raise RuntimeError(
                        f"ShmNodeCollective({self.name!r}) rank={self.rank} aborted: peer poisoned the collective"
                    )
                return
            spins += 1
            if spins >= spin_limit:
                break

        # Slow adaptive backoff path when ranks are skewed across a long step.
        effective_timeout = self.default_timeout_sec if timeout_sec is None else float(timeout_sec)
        deadline = time.monotonic() + effective_timeout
        yield_iters = 0
        while True:
            if poisoned_cell.value != 0:
                self._poisoned = True
                raise RuntimeError(
                    f"ShmNodeCollective({self.name!r}) rank={self.rank} aborted: peer poisoned the collective"
                )
            all_ready = True
            for _, cell in peers:
                if cell.value < target_epoch:
                    all_ready = False
                    break
            if all_ready:
                if poisoned_cell.value != 0:
                    self._poisoned = True
                    raise RuntimeError(
                        f"ShmNodeCollective({self.name!r}) rank={self.rank} aborted: peer poisoned the collective"
                    )
                return
            if time.monotonic() >= deadline:
                states = {r: cell.value for r, cell in peers}
                raise TimeoutError(
                    f"ShmNodeCollective({self.name!r}) rank={self.rank} timed out waiting for "
                    f"epoch={target_epoch} after {effective_timeout:.3f}s; peer_epochs={states}"
                )
            yield_iters += 1
            if yield_iters <= 64:
                os.sched_yield()
            elif yield_iters <= 256:
                time.sleep(0.00005)
            else:
                time.sleep(0.0002)

    def _publish_and_wait(self, target_epoch: int, timeout_sec: Optional[float]) -> None:
        # Advance local epoch on publication and poison the shared header if waiting fails,
        # guaranteeing neither this rank nor a late peer can silently succeed or reuse the epoch.
        self._epoch = target_epoch
        self._my_arrive_cell.value = target_epoch
        try:
            self._wait_peers(target_epoch, timeout_sec)
        except BaseException:
            self._poisoned = True
            if self._poisoned_cell is not None:
                self._poisoned_cell.value = 1
            raise

    def barrier(self, timeout_sec: Optional[float] = None) -> None:
        """Synchronize all local ranks."""
        self._ensure_open()
        if self.world_size == 1:
            self._epoch += 1
            return
        next_epoch = self._epoch + 1
        self._publish_and_wait(next_epoch, timeout_sec)
        self._epoch = next_epoch

    def all_reduce_int64(
        self,
        values: Union[np.ndarray, Sequence[int]],
        op: str = "sum",
        out: Optional[np.ndarray] = None,
        timeout_sec: Optional[float] = None,
    ) -> np.ndarray:
        """All-reduce a 1D int64 vector across all local ranks."""
        self._ensure_open()
        if op not in _SUPPORTED_OPS:
            raise ValueError(f"Unsupported op {op!r}; expected one of {_SUPPORTED_OPS}")
        arr = np.asarray(values, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {arr.shape}")
        n = arr.shape[0]
        if n > self.max_elems:
            raise ValueError(f"len(values)={n} exceeds max_elems={self.max_elems}")

        if out is None:
            result = np.empty(n, dtype=np.int64)
        else:
            if out.shape != (n,) or out.dtype != np.int64 or not out.flags.writeable:
                raise ValueError(
                    f"out must be a writeable int64 array of shape ({n},), got {out.shape}/{out.dtype}/writeable={out.flags.writeable}"
                )
            result = out

        if self.world_size == 1:
            self._epoch += 1
            if n > 0:
                np.copyto(result, arr)
            return result

        next_epoch = self._epoch + 1
        bank = self._bank_arrays[next_epoch & 1]
        if n > 0:
            bank[self.rank][:n] = arr
        self._publish_and_wait(next_epoch, timeout_sec)

        if n > 0:
            np.copyto(result, bank[0][:n])
            if op == "sum":
                for r in range(1, self.world_size):
                    np.add(result, bank[r][:n], out=result)
            elif op == "max":
                for r in range(1, self.world_size):
                    np.maximum(result, bank[r][:n], out=result)
            elif op == "min":
                for r in range(1, self.world_size):
                    np.minimum(result, bank[r][:n], out=result)
            elif op == "band":
                for r in range(1, self.world_size):
                    np.bitwise_and(result, bank[r][:n], out=result)
            elif op == "bor":
                for r in range(1, self.world_size):
                    np.bitwise_or(result, bank[r][:n], out=result)

        self._epoch = next_epoch
        return result

    def all_reduce_float64(
        self,
        values: Union[np.ndarray, Sequence[float]],
        op: str = "sum",
        out: Optional[np.ndarray] = None,
        timeout_sec: Optional[float] = None,
    ) -> np.ndarray:
        """All-reduce a 1D float64 vector across all local ranks (sum, max, or min)."""
        self._ensure_open()
        if op not in _SUPPORTED_FLOAT_OPS:
            raise ValueError(f"Unsupported float64 op {op!r}; expected one of {_SUPPORTED_FLOAT_OPS}")
        arr = np.ascontiguousarray(values, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {arr.shape}")
        n = arr.shape[0]
        if n > self.max_elems:
            raise ValueError(f"len(values)={n} exceeds max_elems={self.max_elems}")

        if out is None:
            result = np.empty(n, dtype=np.float64)
        else:
            if out.shape != (n,) or out.dtype != np.float64 or not out.flags.writeable:
                raise ValueError(
                    f"out must be a writeable float64 array of shape ({n},), "
                    f"got {out.shape}/{out.dtype}/writeable={out.flags.writeable}"
                )
            result = out

        if self.world_size == 1:
            self._epoch += 1
            if n > 0:
                np.copyto(result, arr)
            return result

        next_epoch = self._epoch + 1
        bank = self._bank_arrays[next_epoch & 1]
        if n > 0:
            bank[self.rank][:n] = arr.view(np.int64)
        self._publish_and_wait(next_epoch, timeout_sec)

        if n > 0:
            np.copyto(result, bank[0][:n].view(np.float64))
            if op == "sum":
                for r in range(1, self.world_size):
                    np.add(result, bank[r][:n].view(np.float64), out=result)
            elif op == "max":
                for r in range(1, self.world_size):
                    np.maximum(result, bank[r][:n].view(np.float64), out=result)
            elif op == "min":
                for r in range(1, self.world_size):
                    np.minimum(result, bank[r][:n].view(np.float64), out=result)

        self._epoch = next_epoch
        return result

    def all_gather_int64(
        self,
        values: Union[np.ndarray, Sequence[int]],
        out: Optional[np.ndarray] = None,
        timeout_sec: Optional[float] = None,
    ) -> np.ndarray:
        """All-gather a 1D int64 vector of length n into shape (world_size, n)."""
        self._ensure_open()
        arr = np.asarray(values, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {arr.shape}")
        n = arr.shape[0]
        if n > self.max_elems:
            raise ValueError(f"len(values)={n} exceeds max_elems={self.max_elems}")

        if out is None:
            result = np.empty((self.world_size, n), dtype=np.int64)
        else:
            if out.shape != (self.world_size, n) or out.dtype != np.int64 or not out.flags.writeable:
                raise ValueError(
                    f"out must be a writeable int64 array of shape ({self.world_size}, {n}), "
                    f"got {out.shape}/{out.dtype}/writeable={out.flags.writeable}"
                )
            result = out

        if self.world_size == 1:
            self._epoch += 1
            if n > 0:
                np.copyto(result[0], arr)
            return result

        next_epoch = self._epoch + 1
        bank = self._bank_arrays[next_epoch & 1]
        if n > 0:
            bank[self.rank][:n] = arr
        self._publish_and_wait(next_epoch, timeout_sec)

        if n > 0:
            for r in range(self.world_size):
                np.copyto(result[r], bank[r][:n])

        self._epoch = next_epoch
        return result

    def broadcast_int64(
        self,
        values: Union[np.ndarray, Sequence[int]],
        src: int = 0,
        out: Optional[np.ndarray] = None,
        timeout_sec: Optional[float] = None,
    ) -> np.ndarray:
        """Broadcast a 1D int64 vector from rank ``src`` to all local ranks."""
        self._ensure_open()
        if not (0 <= src < self.world_size):
            raise ValueError(f"src must be in [0, {self.world_size}), got {src}")
        arr = np.asarray(values, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {arr.shape}")
        n = arr.shape[0]
        if n > self.max_elems:
            raise ValueError(f"len(values)={n} exceeds max_elems={self.max_elems}")

        if out is None:
            result = np.empty(n, dtype=np.int64)
        else:
            if out.shape != (n,) or out.dtype != np.int64 or not out.flags.writeable:
                raise ValueError(
                    f"out must be a writeable int64 array of shape ({n},), got {out.shape}/{out.dtype}/writeable={out.flags.writeable}"
                )
            result = out

        if self.world_size == 1:
            self._epoch += 1
            if n > 0:
                np.copyto(result, arr)
            return result

        next_epoch = self._epoch + 1
        bank = self._bank_arrays[next_epoch & 1]
        if self.rank == src and n > 0:
            bank[src][:n] = arr
        self._publish_and_wait(next_epoch, timeout_sec)

        if n > 0:
            np.copyto(result, bank[src][:n])

        self._epoch = next_epoch
        return result

    def all_reduce_tensor(
        self,
        tensor,
        op: str = "sum",
        timeout_sec: Optional[float] = None,
    ):
        """In-place all_reduce for a small 1D CPU int32/int64 torch.Tensor."""
        import torch

        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError("all_reduce_tensor expects a CPU torch.Tensor")
        if tensor.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"Unsupported tensor dtype {tensor.dtype}; expected int32 or int64")
        flat = tensor.view(-1)
        if tensor.dtype == torch.int64 and flat.is_contiguous():
            np_view = flat.numpy()
            self.all_reduce_int64(np_view, op=op, out=np_view, timeout_sec=timeout_sec)
        else:
            res = self.all_reduce_int64(flat.to(torch.int64).numpy(), op=op, timeout_sec=timeout_sec)
            flat.copy_(torch.from_numpy(res).to(dtype=tensor.dtype))
        return tensor

    def broadcast_tensor(
        self,
        tensor,
        src: int = 0,
        timeout_sec: Optional[float] = None,
    ):
        """In-place broadcast for a small 1D CPU int32/int64 torch.Tensor."""
        import torch

        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError("broadcast_tensor expects a CPU torch.Tensor")
        if tensor.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"Unsupported tensor dtype {tensor.dtype}; expected int32 or int64")
        flat = tensor.view(-1)
        if tensor.dtype == torch.int64 and flat.is_contiguous():
            np_view = flat.numpy()
            self.broadcast_int64(np_view, src=src, out=np_view, timeout_sec=timeout_sec)
        else:
            res = self.broadcast_int64(flat.to(torch.int64).numpy(), src=src, timeout_sec=timeout_sec)
            flat.copy_(torch.from_numpy(res).to(dtype=tensor.dtype))
        return tensor

    def all_gather_tensor(
        self,
        tensor_list: Sequence,
        tensor,
        timeout_sec: Optional[float] = None,
    ):
        """In-place all_gather for small CPU int32/int64 torch.Tensors."""
        import torch

        if len(tensor_list) != self.world_size:
            raise ValueError(f"len(tensor_list)={len(tensor_list)} != world_size={self.world_size}")
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError("all_gather_tensor expects a CPU torch.Tensor")
        if tensor.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"Unsupported tensor dtype {tensor.dtype}; expected int32 or int64")
        flat = tensor.view(-1)
        gathered = self.all_gather_int64(flat.to(torch.int64).numpy(), timeout_sec=timeout_sec)
        for r, dst_tensor in enumerate(tensor_list):
            dst_tensor.view(-1).copy_(torch.from_numpy(gathered[r]).to(dtype=dst_tensor.dtype))
        return tensor_list

    def close(self, unlink: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        # Release all numpy and ctypes buffer views before closing mmap.
        self._arrive_cells = []
        self._peer_arrive_cells = []
        self._my_arrive_cell = None
        self._poisoned_cell = None
        self._bank_arrays = []
        if self._res is not None:
            self._res["mm"] = None
            self._res["fd"] = None
            self._res["inode"] = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if unlink and self._inode is not None:
            self.unlink()

    def unlink(self) -> None:
        _unlink_if_same_inode(self._path, self._inode)

    def __enter__(self) -> "ShmNodeCollective":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(unlink=self._is_creator)


def create_service_shm_collective(
    name: str,
    *,
    rank: int,
    world_size: int,
    nnodes: int,
    dp_size_in_node: int,
    max_elems: int = 16,
    attach_timeout_sec: float = 120.0,
    default_timeout_sec: float = 300.0,
    spin_iters: int = 2000,
    service_name: Optional[str] = None,
    generation: Optional[str] = None,
    shm_dir: Optional[str] = None,
    require_dp: bool = True,
    allow_multinode_local: bool = False,
) -> Optional[ShmNodeCollective]:
    """Create a service-scoped node-local SHM collective, or return None to fall back to Gloo.

    Active when:
    - ``LIGHTLLM_SHM_NODE_COLLECTIVES`` is enabled (default ON on x86_64)
    - ``nnodes == 1`` (or ``allow_multinode_local=True`` for node-local collectives on multi-node)
      and ``world_size > 1`` (and ``dp_size_in_node > 1`` when ``require_dp=True``)
    - ``LIGHTLLM_UNIQUE_SERVICE_NAME_ID`` (or explicit ``service_name``) is set

    Backing files are named ``{service_name}_lightllm_shm_coll_{name}[_{generation}]`` so
    LightLLM's launcher ``ServiceShmCleanup`` automatically reclaims them even after SIGKILL/crash,
    and ``weakref.finalize`` releases mmap/fd resources on both GC and clean interpreter exit.
    """
    if not is_shm_node_collectives_enabled():
        return None
    if (not allow_multinode_local and int(nnodes) != 1) or int(world_size) <= 1 or (
        require_dp and int(dp_size_in_node) <= 1
    ):
        return None
    resolved_service_name = (
        service_name if service_name is not None else os.getenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID")
    )
    if not resolved_service_name:
        return None
    return ShmNodeCollective(
        name=name,
        rank=rank,
        world_size=world_size,
        max_elems=max_elems,
        create=(int(rank) == 0),
        attach_timeout_sec=attach_timeout_sec,
        default_timeout_sec=default_timeout_sec,
        spin_iters=spin_iters,
        shm_dir=shm_dir,
        service_name=resolved_service_name,
        generation=generation,
    )


class HierarchicalDpCollective:
    """Hierarchical multi-node DP control-plane collective: intra-node SHM + inter-node leader NCCL/Gloo.

    Replaces O(N_nodes * L_local) global TCP/Gloo control-plane collectives on multi-node EP16/EP32
    deployments with a 3-stage hierarchical tree:
      1. Intra-node lock-free ``/dev/shm`` reduce/gather across ``node_world_size`` local ranks (~5-15us).
      2. Inter-node leader-only collective across ``nnodes`` node-0 ranks (2 leaders for EP16,
         4 for EP32) via either a dedicated high-priority NCCL/RDMA stream (~15-60us) or a tiny
         leader-only Gloo group (~150us, zero GPU interaction).
      3. Intra-node lock-free ``/dev/shm`` broadcast from local rank 0 to all local ranks (~5-15us).

    Implements the same duck-typed interface as ``ShmNodeCollective`` so ``DPChunkedPrefillBackend``,
    ``DSparkPlanner``, ``YocoPhaseBatcher``, and ``PrefillTimeLog`` work seamlessly without branching.
    """

    def __init__(
        self,
        local_shm: ShmNodeCollective,
        *,
        nnodes: int,
        node_rank: int,
        inter_node_group: Any,
        inter_node_backend: str = "nccl",
        nccl_stream: Any = None,
        leader_ranks: Optional[Sequence[int]] = None,
        device: Optional[Any] = None,
    ) -> None:
        if int(nnodes) < 2:
            raise ValueError(f"HierarchicalDpCollective requires nnodes >= 2, got {nnodes}")
        if not (0 <= int(node_rank) < int(nnodes)):
            raise ValueError(f"node_rank must be in [0, {nnodes}), got {node_rank}")
        backend = str(inter_node_backend).strip().lower()
        if backend not in ("nccl", "gloo"):
            raise ValueError(f"inter_node_backend must be 'nccl' or 'gloo', got {inter_node_backend!r}")

        self._local_shm = local_shm
        self.name = local_shm.name
        self.nnodes = int(nnodes)
        self.node_rank = int(node_rank)
        self.rank_in_node = int(local_shm.rank)
        self.node_world_size = int(local_shm.world_size)
        self.rank = self.node_rank * self.node_world_size + self.rank_in_node
        self.world_size = self.nnodes * self.node_world_size
        self.max_elems = int(local_shm.max_elems)
        self._is_creator = bool(local_shm._is_creator)
        self.is_node_leader = self.rank_in_node == 0
        self.inter_node_backend = backend
        self._inter_group = inter_node_group if self.is_node_leader else None
        self._leader_ranks = (
            [int(r) for r in leader_ranks]
            if leader_ranks is not None
            else [i * self.node_world_size for i in range(self.nnodes)]
        )
        if len(self._leader_ranks) != self.nnodes:
            raise ValueError(f"leader_ranks length {len(self._leader_ranks)} != nnodes {self.nnodes}")
        if self.is_node_leader and self._inter_group is None:
            raise ValueError("Node leader rank (rank_in_node=0) requires a valid inter_node_group")

        self._closed = False
        self._nccl_stream = None
        self._pin_i64 = None
        self._gpu_i64 = None
        self._gpu_i64_gather = None
        self._pin_i64_gather = None
        self._pin_f64 = None
        self._gpu_f64 = None
        self._cpu_i64 = None
        self._cpu_f64 = None
        self._local_i64_scratch = np.empty(self.max_elems, dtype=np.int64)
        self._local_f64_scratch = np.empty(self.max_elems, dtype=np.float64)

        if self.is_node_leader:
            import torch

            cap = self.max_elems
            if self.inter_node_backend == "nccl":
                resolved_device = (
                    torch.device(device)
                    if device is not None
                    else torch.device(f"cuda:{torch.cuda.current_device()}")
                )
                self._nccl_stream = (
                    nccl_stream if nccl_stream is not None else torch.cuda.Stream(device=resolved_device, priority=-1)
                )
                use_pin = resolved_device.type == "cuda"
                self._pin_i64 = torch.empty(cap, dtype=torch.int64, device="cpu", pin_memory=use_pin)
                self._gpu_i64 = torch.empty(cap, dtype=torch.int64, device=resolved_device)
                self._pin_i64_gather = torch.empty(cap, dtype=torch.int64, device="cpu", pin_memory=use_pin)
                self._gpu_i64_gather = torch.empty(cap, dtype=torch.int64, device=resolved_device)
                self._pin_f64 = torch.empty(cap, dtype=torch.float64, device="cpu", pin_memory=use_pin)
                self._gpu_f64 = torch.empty(cap, dtype=torch.float64, device=resolved_device)
            else:
                self._cpu_i64 = torch.empty(cap, dtype=torch.int64, device="cpu")
                self._cpu_f64 = torch.empty(cap, dtype=torch.float64, device="cpu")

    @property
    def epoch(self) -> int:
        return self._local_shm.epoch

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"HierarchicalDpCollective {self.name!r} is already closed")
        self._local_shm._ensure_open()

    @staticmethod
    def _torch_reduce_op(op: str):
        import torch.distributed as dist

        mapping = {
            "sum": dist.ReduceOp.SUM,
            "max": dist.ReduceOp.MAX,
            "min": dist.ReduceOp.MIN,
            "band": dist.ReduceOp.BAND,
            "bor": dist.ReduceOp.BOR,
        }
        return mapping[op]

    def _inter_all_reduce_i64(self, vec: np.ndarray, op: str) -> None:
        """In-place inter-node all_reduce on a contiguous 1D int64 numpy array (leader only)."""
        import torch
        import torch.distributed as dist

        n = vec.shape[0]
        if n == 0:
            return
        if self.inter_node_backend == "nccl":
            stream = self._nccl_stream
            if op in ("band", "bor"):
                # NCCL does not natively implement bitwise ReduceOp; gather across nnodes leaders
                # (2 or 4 ranks) and reduce locally in numpy.
                total = self.nnodes * n
                pin_in = self._pin_i64[:n]
                np.copyto(pin_in.numpy(), vec)
                gpu_in = self._gpu_i64[:n]
                gpu_out = self._gpu_i64_gather[:total]
                pin_out = self._pin_i64_gather[:total]
                with torch.cuda.stream(stream):
                    gpu_in.copy_(pin_in, non_blocking=True)
                    dist.all_gather_into_tensor(gpu_out, gpu_in, group=self._inter_group)
                    pin_out.copy_(gpu_out, non_blocking=True)
                stream.synchronize()
                mat = pin_out.numpy().reshape(self.nnodes, n)
                if op == "band":
                    np.bitwise_and.reduce(mat, axis=0, out=vec)
                else:
                    np.bitwise_or.reduce(mat, axis=0, out=vec)
                return

            pin_buf = self._pin_i64[:n]
            np.copyto(pin_buf.numpy(), vec)
            gpu_buf = self._gpu_i64[:n]
            reduce_op = self._torch_reduce_op(op)
            with torch.cuda.stream(stream):
                gpu_buf.copy_(pin_buf, non_blocking=True)
                dist.all_reduce(gpu_buf, op=reduce_op, group=self._inter_group)
                pin_buf.copy_(gpu_buf, non_blocking=True)
            stream.synchronize()
            np.copyto(vec, pin_buf.numpy())
            return

        cpu_buf = self._cpu_i64[:n]
        np.copyto(cpu_buf.numpy(), vec)
        dist.all_reduce(cpu_buf, op=self._torch_reduce_op(op), group=self._inter_group)
        np.copyto(vec, cpu_buf.numpy())

    def _inter_all_reduce_f64(self, vec: np.ndarray, op: str) -> None:
        """In-place inter-node all_reduce on a contiguous 1D float64 numpy array (leader only)."""
        import torch
        import torch.distributed as dist

        n = vec.shape[0]
        if n == 0:
            return
        reduce_op = self._torch_reduce_op(op)
        if self.inter_node_backend == "nccl":
            stream = self._nccl_stream
            pin_buf = self._pin_f64[:n]
            np.copyto(pin_buf.numpy(), vec)
            gpu_buf = self._gpu_f64[:n]
            with torch.cuda.stream(stream):
                gpu_buf.copy_(pin_buf, non_blocking=True)
                dist.all_reduce(gpu_buf, op=reduce_op, group=self._inter_group)
                pin_buf.copy_(gpu_buf, non_blocking=True)
            stream.synchronize()
            np.copyto(vec, pin_buf.numpy())
            return

        cpu_buf = self._cpu_f64[:n]
        np.copyto(cpu_buf.numpy(), vec)
        dist.all_reduce(cpu_buf, op=reduce_op, group=self._inter_group)
        np.copyto(vec, cpu_buf.numpy())

    def _inter_all_gather_i64(self, local_flat: np.ndarray, out_flat: np.ndarray) -> None:
        """Gather ``local_flat`` (length M) across ``nnodes`` leaders into ``out_flat`` (length nnodes * M)."""
        import torch
        import torch.distributed as dist

        m = local_flat.shape[0]
        if m == 0:
            return
        total = self.nnodes * m
        if self.inter_node_backend == "nccl":
            stream = self._nccl_stream
            pin_in = self._pin_i64[:m]
            np.copyto(pin_in.numpy(), local_flat)
            gpu_in = self._gpu_i64[:m]
            gpu_out = self._gpu_i64_gather[:total]
            pin_out = self._pin_i64_gather[:total]
            with torch.cuda.stream(stream):
                gpu_in.copy_(pin_in, non_blocking=True)
                dist.all_gather_into_tensor(gpu_out, gpu_in, group=self._inter_group)
                pin_out.copy_(gpu_out, non_blocking=True)
            stream.synchronize()
            np.copyto(out_flat, pin_out.numpy())
            return

        send_t = torch.from_numpy(np.ascontiguousarray(local_flat, dtype=np.int64))
        gathered = [torch.empty(m, dtype=torch.int64, device="cpu") for _ in range(self.nnodes)]
        dist.all_gather(gathered, send_t, group=self._inter_group)
        for idx, tensor in enumerate(gathered):
            out_flat[idx * m : (idx + 1) * m] = tensor.numpy()

    def _inter_broadcast_i64(self, vec: np.ndarray, src_node: int) -> None:
        """Broadcast 1D int64 vector across ``nnodes`` leaders from ``src_node`` (leader only)."""
        import torch
        import torch.distributed as dist

        n = vec.shape[0]
        if n == 0:
            return
        src_global_rank = self._leader_ranks[src_node]
        if self.inter_node_backend == "nccl":
            stream = self._nccl_stream
            pin_buf = self._pin_i64[:n]
            if self.node_rank == src_node:
                np.copyto(pin_buf.numpy(), vec)
            gpu_buf = self._gpu_i64[:n]
            with torch.cuda.stream(stream):
                if self.node_rank == src_node:
                    gpu_buf.copy_(pin_buf, non_blocking=True)
                dist.broadcast(gpu_buf, src=src_global_rank, group=self._inter_group)
                pin_buf.copy_(gpu_buf, non_blocking=True)
            stream.synchronize()
            np.copyto(vec, pin_buf.numpy())
            return

        cpu_buf = self._cpu_i64[:n]
        if self.node_rank == src_node:
            np.copyto(cpu_buf.numpy(), vec)
        dist.broadcast(cpu_buf, src=src_global_rank, group=self._inter_group)
        np.copyto(vec, cpu_buf.numpy())

    def barrier(self, timeout_sec: Optional[float] = None) -> None:
        """Synchronize all ranks across all nodes."""
        self._ensure_open()
        self._local_shm.barrier(timeout_sec=timeout_sec)
        if self.is_node_leader:
            dummy = self._local_i64_scratch[:1]
            dummy[0] = 1
            self._inter_all_reduce_i64(dummy, op="sum")
        self._local_shm.barrier(timeout_sec=timeout_sec)

    def all_reduce_int64(
        self,
        values: Union[np.ndarray, Sequence[int]],
        op: str = "sum",
        out: Optional[np.ndarray] = None,
        timeout_sec: Optional[float] = None,
    ) -> np.ndarray:
        """Hierarchical all-reduce of a 1D int64 vector across all nodes and local ranks."""
        self._ensure_open()
        if op not in _SUPPORTED_OPS:
            raise ValueError(f"Unsupported op {op!r}; expected one of {_SUPPORTED_OPS}")
        arr = np.asarray(values, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {arr.shape}")
        n = arr.shape[0]
        if n > self.max_elems:
            raise ValueError(f"len(values)={n} exceeds max_elems={self.max_elems}")
        if self.inter_node_backend == "nccl" and op in ("band", "bor") and self.nnodes * n > self.max_elems:
            raise ValueError(
                f"NCCL bitwise {op} requires nnodes*n ({self.nnodes * n}) <= max_elems ({self.max_elems})"
            )

        if out is None:
            result = np.empty(n, dtype=np.int64)
        else:
            if out.shape != (n,) or out.dtype != np.int64 or not out.flags.writeable:
                raise ValueError(
                    f"out must be a writeable int64 array of shape ({n},), "
                    f"got {out.shape}/{out.dtype}/writeable={out.flags.writeable}"
                )
            result = out

        buf = self._local_i64_scratch[:n]
        self._local_shm.all_reduce_int64(arr, op=op, out=buf, timeout_sec=timeout_sec)
        if self.is_node_leader:
            self._inter_all_reduce_i64(buf, op=op)
        self._local_shm.broadcast_int64(buf, src=0, out=result, timeout_sec=timeout_sec)
        return result

    def all_reduce_float64(
        self,
        values: Union[np.ndarray, Sequence[float]],
        op: str = "sum",
        out: Optional[np.ndarray] = None,
        timeout_sec: Optional[float] = None,
    ) -> np.ndarray:
        """Hierarchical all-reduce of a 1D float64 vector across all nodes and local ranks."""
        self._ensure_open()
        if op not in _SUPPORTED_FLOAT_OPS:
            raise ValueError(f"Unsupported float64 op {op!r}; expected one of {_SUPPORTED_FLOAT_OPS}")
        arr = np.ascontiguousarray(values, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {arr.shape}")
        n = arr.shape[0]
        if n > self.max_elems:
            raise ValueError(f"len(values)={n} exceeds max_elems={self.max_elems}")

        if out is None:
            result = np.empty(n, dtype=np.float64)
        else:
            if out.shape != (n,) or out.dtype != np.float64 or not out.flags.writeable:
                raise ValueError(
                    f"out must be a writeable float64 array of shape ({n},), "
                    f"got {out.shape}/{out.dtype}/writeable={out.flags.writeable}"
                )
            result = out

        buf = self._local_f64_scratch[:n]
        self._local_shm.all_reduce_float64(arr, op=op, out=buf, timeout_sec=timeout_sec)
        if self.is_node_leader:
            self._inter_all_reduce_f64(buf, op=op)
        bcast_out = self._local_i64_scratch[:n]
        self._local_shm.broadcast_int64(buf.view(np.int64), src=0, out=bcast_out, timeout_sec=timeout_sec)
        if n > 0:
            np.copyto(result, bcast_out.view(np.float64))
        return result

    def all_gather_int64(
        self,
        values: Union[np.ndarray, Sequence[int]],
        out: Optional[np.ndarray] = None,
        timeout_sec: Optional[float] = None,
    ) -> np.ndarray:
        """Hierarchical all-gather of a 1D int64 vector of length n into shape (global_world_size, n)."""
        self._ensure_open()
        arr = np.asarray(values, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {arr.shape}")
        n = arr.shape[0]
        total_elems = self.world_size * n
        if total_elems > self.max_elems:
            raise ValueError(
                f"global_world_size*len(values)={total_elems} exceeds max_elems={self.max_elems}"
            )

        if out is None:
            result = np.empty((self.world_size, n), dtype=np.int64)
        else:
            if out.shape != (self.world_size, n) or out.dtype != np.int64 or not out.flags.writeable:
                raise ValueError(
                    f"out must be a writeable int64 array of shape ({self.world_size}, {n}), "
                    f"got {out.shape}/{out.dtype}/writeable={out.flags.writeable}"
                )
            result = out

        local_mat = self._local_shm.all_gather_int64(arr, timeout_sec=timeout_sec)
        global_flat = self._local_i64_scratch[:total_elems]
        if self.is_node_leader and total_elems > 0:
            self._inter_all_gather_i64(local_mat.reshape(-1), global_flat)
        self._local_shm.broadcast_int64(global_flat, src=0, out=global_flat, timeout_sec=timeout_sec)
        if total_elems > 0:
            np.copyto(result, global_flat.reshape(self.world_size, n))
        return result

    def broadcast_int64(
        self,
        values: Union[np.ndarray, Sequence[int]],
        src: int = 0,
        out: Optional[np.ndarray] = None,
        timeout_sec: Optional[float] = None,
    ) -> np.ndarray:
        """Hierarchical broadcast of a 1D int64 vector from global rank ``src`` to all ranks."""
        self._ensure_open()
        if not (0 <= src < self.world_size):
            raise ValueError(f"src must be in [0, {self.world_size}), got {src}")
        arr = np.asarray(values, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"values must be 1D, got shape {arr.shape}")
        n = arr.shape[0]
        if n > self.max_elems:
            raise ValueError(f"len(values)={n} exceeds max_elems={self.max_elems}")

        if out is None:
            result = np.empty(n, dtype=np.int64)
        else:
            if out.shape != (n,) or out.dtype != np.int64 or not out.flags.writeable:
                raise ValueError(
                    f"out must be a writeable int64 array of shape ({n},), "
                    f"got {out.shape}/{out.dtype}/writeable={out.flags.writeable}"
                )
            result = out

        src_node = int(src) // self.node_world_size
        src_local = int(src) % self.node_world_size
        buf = self._local_i64_scratch[:n]
        if src_local != 0:
            # Stage source payload onto src_node's leader while keeping local SHM epochs symmetric.
            local_src = src_local if self.node_rank == src_node else 0
            self._local_shm.broadcast_int64(arr, src=local_src, out=buf, timeout_sec=timeout_sec)
        elif self.node_rank == src_node and self.is_node_leader and n > 0:
            np.copyto(buf, arr)

        if self.is_node_leader:
            self._inter_broadcast_i64(buf, src_node=src_node)
        self._local_shm.broadcast_int64(buf, src=0, out=result, timeout_sec=timeout_sec)
        return result

    def all_reduce_tensor(self, tensor, op: str = "sum", timeout_sec: Optional[float] = None):
        """In-place all_reduce for a small 1D CPU int32/int64/float64 torch.Tensor."""
        import torch

        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError("all_reduce_tensor expects a CPU torch.Tensor")
        flat = tensor.view(-1)
        if tensor.dtype == torch.float64:
            if flat.is_contiguous():
                np_view = flat.numpy()
                self.all_reduce_float64(np_view, op=op, out=np_view, timeout_sec=timeout_sec)
            else:
                res = self.all_reduce_float64(flat.numpy(), op=op, timeout_sec=timeout_sec)
                flat.copy_(torch.from_numpy(res))
            return tensor
        if tensor.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"Unsupported tensor dtype {tensor.dtype}; expected int32, int64, or float64")
        if tensor.dtype == torch.int64 and flat.is_contiguous():
            np_view = flat.numpy()
            self.all_reduce_int64(np_view, op=op, out=np_view, timeout_sec=timeout_sec)
        else:
            res = self.all_reduce_int64(flat.to(torch.int64).numpy(), op=op, timeout_sec=timeout_sec)
            flat.copy_(torch.from_numpy(res).to(dtype=tensor.dtype))
        return tensor

    def broadcast_tensor(self, tensor, src: int = 0, timeout_sec: Optional[float] = None):
        """In-place broadcast for a small 1D CPU int32/int64 torch.Tensor."""
        import torch

        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError("broadcast_tensor expects a CPU torch.Tensor")
        if tensor.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"Unsupported tensor dtype {tensor.dtype}; expected int32 or int64")
        flat = tensor.view(-1)
        if tensor.dtype == torch.int64 and flat.is_contiguous():
            np_view = flat.numpy()
            self.broadcast_int64(np_view, src=src, out=np_view, timeout_sec=timeout_sec)
        else:
            res = self.broadcast_int64(flat.to(torch.int64).numpy(), src=src, timeout_sec=timeout_sec)
            flat.copy_(torch.from_numpy(res).to(dtype=tensor.dtype))
        return tensor

    def all_gather_tensor(self, tensor_list: Sequence, tensor, timeout_sec: Optional[float] = None):
        """In-place all_gather for small CPU int32/int64 torch.Tensors."""
        import torch

        if len(tensor_list) != self.world_size:
            raise ValueError(f"len(tensor_list)={len(tensor_list)} != world_size={self.world_size}")
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError("all_gather_tensor expects a CPU torch.Tensor")
        if tensor.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"Unsupported tensor dtype {tensor.dtype}; expected int32 or int64")
        flat = tensor.view(-1)
        gathered = self.all_gather_int64(flat.to(torch.int64).numpy(), timeout_sec=timeout_sec)
        for r, dst_tensor in enumerate(tensor_list):
            dst_tensor.view(-1).copy_(torch.from_numpy(gathered[r]).to(dtype=dst_tensor.dtype))
        return tensor_list

    def close(self, unlink: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._pin_i64 = None
        self._gpu_i64 = None
        self._gpu_i64_gather = None
        self._pin_i64_gather = None
        self._pin_f64 = None
        self._gpu_f64 = None
        self._cpu_i64 = None
        self._cpu_f64 = None
        self._nccl_stream = None
        self._local_shm.close(unlink=unlink)

    def __enter__(self) -> "HierarchicalDpCollective":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(unlink=self._is_creator)
