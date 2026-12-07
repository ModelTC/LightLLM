"""Python ctypes bridge & loopback transports for MiniMax-AI/MFlashKV IoLink (`mflashkv::cuda`).

Provides three transport modes behind a unified API:
1. ``doca_rdma``: Calls MiniMax-AI/MFlashKV ``mflashkv::cuda::*`` via ``libmflashkv_bridge.so``
   compiled with ``-DMFLASHKV_WITH_DOCA=1`` against DOCA 3.4 GPUNetIO.
2. ``cuda_loopback``: Calls compiled CUDA kernels in ``libmflashkv_bridge.so`` implementing the
   exact split ``submit_batches`` / ``finish_batches`` + CUDA Graph capture/replay execution model
   with 4 KiB aligned GPU-resident NVMe namespace storage (zero CPU bounce).
3. ``file_loopback``: Persistent per-SSD 4 KiB aligned file-backed NVMe emulator using a sleeping
   thread pool (zero idle CPU), supporting both GPU and CPU page transfers without requiring
   DOCA 3.4 or offline raw NVMe block devices.
"""

from __future__ import annotations

import ctypes
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .lba_allocator import BLOCK_BYTES

_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_LIB_PATH = _THIS_DIR / "libmflashkv_bridge.so"


class Operation(IntEnum):
    READ = 0
    WRITE = 1


class ReadPolicy(IntEnum):
    FUSED = 0
    PIPELINED = 1


class IoCode(IntEnum):
    PENDING = 0
    SUCCESS = 1
    NVME_ERROR = 2
    TRANSPORT_ERROR = 3
    NOT_COMPLETED = 4


class LinkLifecycle(IntEnum):
    EMPTY = 0
    PREPARED = 1
    READY = 2
    CLOSING = 3
    RECOVERY_REQUIRED = 4


class TransportMode(str, Enum):
    AUTO = "auto"
    DOCA_RDMA = "doca_rdma"
    CUDA_LOOPBACK = "cuda_loopback"
    FILE_LOOPBACK = "file_loopback"


@dataclass
class ContextConfig:
    gpu: int = 0
    hca: Optional[str] = None
    gid_index: int = -1
    timeout_ns: int = 5_000_000_000
    rd_atomic: int = 16
    port: int = 1
    path_mtu: int = 0
    traffic_class: int = 0


@dataclass
class LinkConfig:
    ssd_id: int
    block_count: int
    first_block: int = 0
    queue_depth: int = 256
    endpoint_path: Optional[str] = None
    peer_out_path: Optional[str] = None
    backing_file: Optional[str] = None


@dataclass
class LinkStats:
    nvme_submitted: int = 0
    cq_reads: int = 0
    data_reads: int = 0
    sq_doorbells: int = 0
    cq_doorbells: int = 0
    rdma_ops: int = 0
    batches: int = 0
    failures: int = 0
    fault: int = 0


@dataclass(frozen=True)
class ExtentTransfer:
    """Single contiguous LBA extent to transfer on one IoLink."""

    link_idx: int
    start_lba: int
    block_count: int
    gpu_addr: int
    lkey: int = 0


@dataclass
class RegisteredBuffer:
    gpu_addr: int
    size_bytes: int
    lkey: int
    handle: Optional[ctypes.c_void_p] = None


# ---- ctypes mirror structures matching csrc/mflashkv_bridge.cu ----


class _CBridgeLinkStats(ctypes.Structure):
    _fields_ = [
        ("nvme_submitted", ctypes.c_uint64),
        ("cq_reads", ctypes.c_uint64),
        ("data_reads", ctypes.c_uint64),
        ("sq_doorbells", ctypes.c_uint64),
        ("cq_doorbells", ctypes.c_uint64),
        ("rdma_ops", ctypes.c_uint64),
        ("batches", ctypes.c_uint64),
        ("failures", ctypes.c_uint64),
        ("fault", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _CBridgeExtentOp(ctypes.Structure):
    _fields_ = [
        ("link_idx", ctypes.c_uint32),
        ("block_count", ctypes.c_uint32),
        ("start_lba", ctypes.c_uint64),
        ("gpu_addr", ctypes.c_uint64),
        ("lkey", ctypes.c_uint32),
        ("dst_offset", ctypes.c_uint32),
    ]


def _check_rc(rc: int, call_name: str) -> None:
    if rc != 0:
        err_no = -rc if rc < 0 else rc
        msg = os.strerror(err_no) if err_no > 0 else f"code {rc}"
        raise OSError(err_no, f"MFlashKV bridge {call_name} failed: {msg} (rc={rc})")


def _load_bridge_library(lib_path: Optional[Path] = None, auto_build: bool = True) -> ctypes.CDLL:
    import tempfile

    path = Path(lib_path) if lib_path is not None else _DEFAULT_LIB_PATH
    if not path.exists() and auto_build:
        from .build import build_bridge

        # Prefer package directory if writable, otherwise fall back to per-user tmp cache.
        target = path
        if not os.access(target.parent, os.W_OK):
            cache_dir = Path(tempfile.gettempdir()) / f"lightllm_mflashkv_bridge_{os.getuid()}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            target = cache_dir / target.name
            if target.exists():
                path = target
        if not target.exists():
            tmp_out = target.with_name(f".{target.name}.{os.getpid()}.tmp")
            build_bridge(output=tmp_out, verbose=False)
            os.replace(tmp_out, target)
            path = target
    if not path.exists():
        raise FileNotFoundError(f"MFlashKV bridge library not found at {path}")

    lib = ctypes.CDLL(str(path))
    c_vp = ctypes.c_void_p
    c_vpp = ctypes.POINTER(ctypes.c_void_p)
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64

    lib.mflashkv_bridge_has_doca.argtypes = []
    lib.mflashkv_bridge_has_doca.restype = ctypes.c_int

    lib.mflashkv_bridge_abi_version.argtypes = []
    lib.mflashkv_bridge_abi_version.restype = ctypes.c_int

    lib.mflashkv_bridge_create_context.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        c_u64,
        c_u32,
        c_u32,
        c_u32,
        c_u32,
        ctypes.c_int,
        c_vpp,
    ]
    lib.mflashkv_bridge_create_context.restype = ctypes.c_int

    lib.mflashkv_bridge_close_context.argtypes = [c_vpp]
    lib.mflashkv_bridge_close_context.restype = ctypes.c_int

    lib.mflashkv_bridge_register_buffer.argtypes = [
        c_vp,
        c_vp,
        ctypes.c_size_t,
        c_vpp,
        ctypes.POINTER(c_u32),
    ]
    lib.mflashkv_bridge_register_buffer.restype = ctypes.c_int

    lib.mflashkv_bridge_unregister_buffer.argtypes = [c_vp]
    lib.mflashkv_bridge_unregister_buffer.restype = ctypes.c_int

    lib.mflashkv_bridge_prepare_link.argtypes = [
        c_vp,
        c_u32,
        c_vp,
        ctypes.c_size_t,
        c_u64,
        c_u64,
        c_u32,
        c_vpp,
        c_vp,
        ctypes.c_size_t,
    ]
    lib.mflashkv_bridge_prepare_link.restype = ctypes.c_int

    lib.mflashkv_bridge_activate_link.argtypes = [c_vp]
    lib.mflashkv_bridge_activate_link.restype = ctypes.c_int

    lib.mflashkv_bridge_query_link_state.argtypes = [c_vp, ctypes.POINTER(c_u32)]
    lib.mflashkv_bridge_query_link_state.restype = ctypes.c_int

    lib.mflashkv_bridge_close_link.argtypes = [c_vp]
    lib.mflashkv_bridge_close_link.restype = ctypes.c_int

    lib.mflashkv_bridge_get_link_stats.argtypes = [c_vp, ctypes.POINTER(_CBridgeLinkStats)]
    lib.mflashkv_bridge_get_link_stats.restype = ctypes.c_int

    lib.mflashkv_bridge_create_plan.argtypes = [c_vp, c_vpp, c_u32, c_u32, c_u32, c_vpp]
    lib.mflashkv_bridge_create_plan.restype = ctypes.c_int

    lib.mflashkv_bridge_destroy_plan.argtypes = [c_vp]
    lib.mflashkv_bridge_destroy_plan.restype = ctypes.c_int

    lib.mflashkv_bridge_plan_prepare_extents.argtypes = [
        c_vp,
        ctypes.POINTER(_CBridgeExtentOp),
        c_u32,
        ctypes.POINTER(c_u32),
        c_vp,
    ]
    lib.mflashkv_bridge_plan_prepare_extents.restype = ctypes.c_int

    lib.mflashkv_bridge_plan_submit.argtypes = [c_vp, c_u32, c_vp]
    lib.mflashkv_bridge_plan_submit.restype = ctypes.c_int

    lib.mflashkv_bridge_plan_finish.argtypes = [c_vp, c_u32, c_vp]
    lib.mflashkv_bridge_plan_finish.restype = ctypes.c_int

    lib.mflashkv_bridge_plan_execute.argtypes = [c_vp, c_u32, c_u32, ctypes.c_int, c_vp]
    lib.mflashkv_bridge_plan_execute.restype = ctypes.c_int

    lib.mflashkv_bridge_plan_get_error_summary.argtypes = [
        c_vp,
        ctypes.POINTER(c_u32),
        ctypes.POINTER(c_u32),
    ]
    lib.mflashkv_bridge_plan_get_error_summary.restype = ctypes.c_int

    return lib


def _stream_handle(stream: Optional[torch.cuda.Stream]) -> ctypes.c_void_p:
    if stream is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(stream.cuda_stream))


class BaseIoLinkTransport:
    """Common interface for DOCA RDMA, CUDA Loopback, and File Loopback IoLink transports."""

    mode: TransportMode
    num_links: int

    def register_gpu_tensor(self, tensor: torch.Tensor) -> RegisteredBuffer:
        raise NotImplementedError

    def register_gpu_range(self, gpu_addr: int, size_bytes: int) -> RegisteredBuffer:
        raise NotImplementedError

    def unregister_buffer(self, reg: RegisteredBuffer) -> None:
        raise NotImplementedError

    def unregister_all_buffers(self) -> None:
        raise NotImplementedError

    def execute_extents(
        self,
        extents: Sequence[ExtentTransfer],
        op: Operation,
        *,
        stream: Optional[torch.cuda.Stream] = None,
        read_policy: ReadPolicy = ReadPolicy.FUSED,
        use_cuda_graph: bool = True,
        sync: bool = True,
    ) -> Tuple[bool, int, IoCode]:
        raise NotImplementedError

    def submit_extents(
        self,
        extents: Sequence[ExtentTransfer],
        op: Operation,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        raise NotImplementedError

    def finish_extents(
        self,
        *,
        read_policy: ReadPolicy = ReadPolicy.FUSED,
        stream: Optional[torch.cuda.Stream] = None,
        sync: bool = True,
    ) -> Tuple[bool, int, IoCode]:
        raise NotImplementedError

    def get_link_stats(self, link_idx: int) -> LinkStats:
        raise NotImplementedError

    def query_link_state(self, link_idx: int) -> LinkLifecycle:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class NativeCudaIoLinkTransport(BaseIoLinkTransport):
    """Native C++/CUDA MFlashKV bridge supporting DOCA 3.4 RDMA and GPU-kernel loopback."""

    def __init__(
        self,
        context_cfg: ContextConfig,
        link_configs: Sequence[LinkConfig],
        *,
        use_loopback: bool = True,
        max_requests_per_link: int = 16384,
        max_extents: int = 4096,
        lib_path: Optional[Path] = None,
        auto_build: bool = True,
    ) -> None:
        if not link_configs:
            raise ValueError("link_configs must not be empty")
        if not torch.cuda.is_available():
            raise RuntimeError("NativeCudaIoLinkTransport requires a CUDA GPU")

        self._lib = _load_bridge_library(lib_path=lib_path, auto_build=auto_build)
        self.has_doca: bool = bool(self._lib.mflashkv_bridge_has_doca())
        self.abi_version: int = int(self._lib.mflashkv_bridge_abi_version())
        if not use_loopback and not self.has_doca:
            raise RuntimeError("Requested doca_rdma transport, but libmflashkv_bridge.so was compiled without DOCA 3.4")

        self.mode = TransportMode.CUDA_LOOPBACK if use_loopback else TransportMode.DOCA_RDMA
        self.context_cfg = context_cfg
        self.link_configs = list(link_configs)
        self.num_links = len(self.link_configs)
        self.max_requests_per_link = int(max_requests_per_link)
        self.max_extents = int(max_extents)
        self._lock = threading.RLock()
        self._closed = False

        self._ctx = ctypes.c_void_p(0)
        self._links: List[ctypes.c_void_p] = []
        self._buffers: Dict[Tuple[int, int], RegisteredBuffer] = {}
        self._plan = ctypes.c_void_p(0)
        self._default_stream = torch.cuda.Stream(device=context_cfg.gpu)

        try:
            hca_bytes = context_cfg.hca.encode("utf-8") if context_cfg.hca else None
            rc = self._lib.mflashkv_bridge_create_context(
                int(context_cfg.gpu),
                hca_bytes,
                int(context_cfg.gid_index),
                int(context_cfg.timeout_ns),
                int(context_cfg.rd_atomic),
                int(context_cfg.port),
                int(context_cfg.path_mtu),
                int(context_cfg.traffic_class),
                1 if use_loopback else 0,
                ctypes.byref(self._ctx),
            )
            _check_rc(rc, "create_context")

            for lcfg in self.link_configs:
                ep_buf = None
                ep_size = 0
                if not use_loopback:
                    if not lcfg.endpoint_path or not os.path.exists(lcfg.endpoint_path):
                        raise FileNotFoundError(f"Missing MFlashKV target endpoint file: {lcfg.endpoint_path}")
                    with open(lcfg.endpoint_path, "rb") as f:
                        raw_ep = f.read()
                    ep_buf = ctypes.create_string_buffer(raw_ep, len(raw_ep))
                    ep_size = len(raw_ep)

                peer_buf = ctypes.create_string_buffer(ep_size) if ep_size > 0 else None
                link_handle = ctypes.c_void_p(0)
                rc = self._lib.mflashkv_bridge_prepare_link(
                    self._ctx,
                    int(lcfg.ssd_id),
                    ctypes.cast(ep_buf, ctypes.c_void_p) if ep_buf is not None else ctypes.c_void_p(0),
                    ep_size,
                    int(lcfg.first_block),
                    int(lcfg.block_count),
                    int(lcfg.queue_depth),
                    ctypes.byref(link_handle),
                    ctypes.cast(peer_buf, ctypes.c_void_p) if peer_buf is not None else ctypes.c_void_p(0),
                    ep_size,
                )
                _check_rc(rc, f"prepare_link(ssd_id={lcfg.ssd_id})")
                self._links.append(link_handle)

                if not use_loopback and lcfg.peer_out_path and peer_buf is not None:
                    with open(lcfg.peer_out_path, "wb") as f:
                        f.write(peer_buf.raw)

                rc = self._lib.mflashkv_bridge_activate_link(link_handle)
                _check_rc(rc, f"activate_link(ssd_id={lcfg.ssd_id})")

            link_array = (ctypes.c_void_p * self.num_links)(*self._links)
            rc = self._lib.mflashkv_bridge_create_plan(
                self._ctx,
                link_array,
                self.num_links,
                self.max_requests_per_link,
                self.max_extents,
                ctypes.byref(self._plan),
            )
            _check_rc(rc, "create_plan")
        except Exception:
            self.close()
            raise

    def register_gpu_tensor(self, tensor: torch.Tensor) -> RegisteredBuffer:
        if not tensor.is_cuda:
            raise ValueError("register_gpu_tensor requires a CUDA tensor")
        if not tensor.is_contiguous():
            raise ValueError("register_gpu_tensor requires a contiguous CUDA tensor")
        return self.register_gpu_range(int(tensor.data_ptr()), int(tensor.numel() * tensor.element_size()))

    def register_gpu_range(self, gpu_addr: int, size_bytes: int) -> RegisteredBuffer:
        key = (int(gpu_addr), int(size_bytes))
        with self._lock:
            existing = self._buffers.get(key)
            if existing is not None:
                return existing
            buf_handle = ctypes.c_void_p(0)
            lkey = ctypes.c_uint32(0)
            rc = self._lib.mflashkv_bridge_register_buffer(
                self._ctx,
                ctypes.c_void_p(key[0]),
                key[1],
                ctypes.byref(buf_handle),
                ctypes.byref(lkey),
            )
            _check_rc(rc, "register_buffer")
            reg = RegisteredBuffer(
                gpu_addr=key[0],
                size_bytes=key[1],
                lkey=int(lkey.value),
                handle=buf_handle,
            )
            self._buffers[key] = reg
            return reg

    def unregister_buffer(self, reg: RegisteredBuffer) -> None:
        key = (int(reg.gpu_addr), int(reg.size_bytes))
        with self._lock:
            existing = self._buffers.pop(key, None)
            if existing is not None and existing.handle:
                self._lib.mflashkv_bridge_unregister_buffer(existing.handle)

    def unregister_all_buffers(self) -> None:
        with self._lock:
            for reg in list(self._buffers.values()):
                if reg.handle:
                    self._lib.mflashkv_bridge_unregister_buffer(reg.handle)
            self._buffers.clear()

    def _partition_extents(self, extents: Sequence[ExtentTransfer]) -> List[Tuple[List[_CBridgeExtentOp], List[int]]]:
        """Split extents into waves that fit within plan capacity (max_requests_per_link & max_extents)."""
        waves: List[Tuple[List[_CBridgeExtentOp], List[int]]] = []
        cur_ops: List[_CBridgeExtentOp] = []
        cur_counts = [0] * self.num_links

        for ext in extents:
            if ext.link_idx < 0 or ext.link_idx >= self.num_links:
                raise ValueError(f"Invalid link_idx={ext.link_idx} (num_links={self.num_links})")
            rem_blocks = int(ext.block_count)
            cur_lba = int(ext.start_lba)
            cur_addr = int(ext.gpu_addr)

            while rem_blocks > 0:
                avail = self.max_requests_per_link - cur_counts[ext.link_idx]
                if avail <= 0 or len(cur_ops) >= self.max_extents:
                    waves.append((cur_ops, cur_counts))
                    cur_ops = []
                    cur_counts = [0] * self.num_links
                    avail = self.max_requests_per_link

                take = min(rem_blocks, avail)
                dst_off = cur_counts[ext.link_idx]
                cur_ops.append(
                    _CBridgeExtentOp(
                        link_idx=ext.link_idx,
                        block_count=take,
                        start_lba=cur_lba,
                        gpu_addr=cur_addr,
                        lkey=ext.lkey,
                        dst_offset=dst_off,
                    )
                )
                cur_counts[ext.link_idx] += take
                rem_blocks -= take
                cur_lba += take
                cur_addr += take * BLOCK_BYTES

        if cur_ops:
            waves.append((cur_ops, cur_counts))
        return waves

    def _prepare_wave_locked(
        self,
        ops: List[_CBridgeExtentOp],
        counts: List[int],
        stream: torch.cuda.Stream,
    ) -> None:
        arr_ops = (_CBridgeExtentOp * len(ops))(*ops) if ops else None
        arr_counts = (ctypes.c_uint32 * self.num_links)(*counts)
        rc = self._lib.mflashkv_bridge_plan_prepare_extents(
            self._plan,
            arr_ops,
            len(ops),
            arr_counts,
            _stream_handle(stream),
        )
        _check_rc(rc, "plan_prepare_extents")

    def _resolve_stream(self, stream: Optional[torch.cuda.Stream]) -> Tuple[torch.cuda.Stream, bool]:
        """Return a guaranteed non-default CUDA stream and whether it differs from caller's current stream."""
        if stream is not None and int(stream.cuda_stream) != 0:
            return stream, False
        cur = torch.cuda.current_stream(device=self.context_cfg.gpu)
        if int(cur.cuda_stream) != 0:
            return cur, False
        # Legacy default stream (0) cannot be CUDA-Graph captured; synchronize onto _default_stream.
        self._default_stream.wait_stream(cur)
        return self._default_stream, True

    def execute_extents(
        self,
        extents: Sequence[ExtentTransfer],
        op: Operation,
        *,
        stream: Optional[torch.cuda.Stream] = None,
        read_policy: ReadPolicy = ReadPolicy.FUSED,
        use_cuda_graph: bool = True,
        sync: bool = True,
    ) -> Tuple[bool, int, IoCode]:
        if not extents:
            return True, 0, IoCode.SUCCESS

        s, used_fallback_stream = self._resolve_stream(stream)
        waves = self._partition_extents(extents)
        total_errors = 0
        first_code = IoCode.SUCCESS

        with self._lock:
            if self._closed:
                raise RuntimeError("MFlashKV transport is closed")
            for idx, (ops, counts) in enumerate(waves):
                self._prepare_wave_locked(ops, counts, s)
                rc = self._lib.mflashkv_bridge_plan_execute(
                    self._plan,
                    int(op),
                    int(read_policy),
                    1 if use_cuda_graph else 0,
                    _stream_handle(s),
                )
                _check_rc(rc, "plan_execute")
                # Must synchronize between waves to safely reuse plan staging & inspect errors.
                if sync or idx < len(waves) - 1:
                    s.synchronize()
                    err_cnt = ctypes.c_uint32(0)
                    code = ctypes.c_uint32(int(IoCode.SUCCESS))
                    rc = self._lib.mflashkv_bridge_plan_get_error_summary(
                        self._plan, ctypes.byref(err_cnt), ctypes.byref(code)
                    )
                    _check_rc(rc, "plan_get_error_summary")
                    if err_cnt.value > 0:
                        total_errors += int(err_cnt.value)
                        if first_code == IoCode.SUCCESS:
                            first_code = IoCode(int(code.value))
            if not sync and used_fallback_stream:
                torch.cuda.current_stream(device=self.context_cfg.gpu).wait_stream(s)

        return total_errors == 0, total_errors, first_code

    def submit_extents(
        self,
        extents: Sequence[ExtentTransfer],
        op: Operation,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Split-phase submit: prepares device descriptors and enqueues submit_batches on stream.

        Callers can enqueue independent GPU compute on ``stream`` before calling ``finish_extents``.
        Requires the extents to fit in a single plan wave (<= max_requests_per_link per link).
        """
        waves = self._partition_extents(extents)
        if len(waves) > 1:
            raise ValueError(
                f"submit_extents requires single-wave batch (got {len(waves)} waves); "
                "increase max_requests_per_link or use execute_extents()"
            )
        s, _ = self._resolve_stream(stream)
        with self._lock:
            if self._closed:
                raise RuntimeError("MFlashKV transport is closed")
            ops, counts = waves[0] if waves else ([], [0] * self.num_links)
            self._prepare_wave_locked(ops, counts, s)
            rc = self._lib.mflashkv_bridge_plan_submit(self._plan, int(op), _stream_handle(s))
            _check_rc(rc, "plan_submit")

    def finish_extents(
        self,
        *,
        read_policy: ReadPolicy = ReadPolicy.FUSED,
        stream: Optional[torch.cuda.Stream] = None,
        sync: bool = True,
    ) -> Tuple[bool, int, IoCode]:
        """Split-phase finish: enqueues finish_batches + result check on stream."""
        s, used_fallback_stream = self._resolve_stream(stream)
        with self._lock:
            if self._closed:
                raise RuntimeError("MFlashKV transport is closed")
            rc = self._lib.mflashkv_bridge_plan_finish(self._plan, int(read_policy), _stream_handle(s))
            _check_rc(rc, "plan_finish")
            if not sync:
                if used_fallback_stream:
                    torch.cuda.current_stream(device=self.context_cfg.gpu).wait_stream(s)
                return True, 0, IoCode.PENDING
            s.synchronize()
            err_cnt = ctypes.c_uint32(0)
            code = ctypes.c_uint32(int(IoCode.SUCCESS))
            rc = self._lib.mflashkv_bridge_plan_get_error_summary(self._plan, ctypes.byref(err_cnt), ctypes.byref(code))
            _check_rc(rc, "plan_get_error_summary")
            ok = err_cnt.value == 0
            return ok, int(err_cnt.value), IoCode(int(code.value))

    def query_link_state(self, link_idx: int) -> LinkLifecycle:
        with self._lock:
            st = ctypes.c_uint32(0)
            rc = self._lib.mflashkv_bridge_query_link_state(self._links[link_idx], ctypes.byref(st))
            _check_rc(rc, "query_link_state")
            return LinkLifecycle(int(st.value))

    def get_link_stats(self, link_idx: int) -> LinkStats:
        with self._lock:
            raw = _CBridgeLinkStats()
            rc = self._lib.mflashkv_bridge_get_link_stats(self._links[link_idx], ctypes.byref(raw))
            _check_rc(rc, "get_link_stats")
            return LinkStats(
                nvme_submitted=int(raw.nvme_submitted),
                cq_reads=int(raw.cq_reads),
                data_reads=int(raw.data_reads),
                sq_doorbells=int(raw.sq_doorbells),
                cq_doorbells=int(raw.cq_doorbells),
                rdma_ops=int(raw.rdma_ops),
                batches=int(raw.batches),
                failures=int(raw.failures),
                fault=int(raw.fault),
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._plan:
                self._lib.mflashkv_bridge_destroy_plan(self._plan)
                self._plan = ctypes.c_void_p(0)
            for reg in list(self._buffers.values()):
                if reg.handle:
                    self._lib.mflashkv_bridge_unregister_buffer(reg.handle)
            self._buffers.clear()
            for lk in self._links:
                if lk:
                    self._lib.mflashkv_bridge_close_link(lk)
            self._links.clear()
            if self._ctx:
                self._lib.mflashkv_bridge_close_context(ctypes.byref(self._ctx))
                self._ctx = ctypes.c_void_p(0)


class FileLoopbackIoLinkTransport(BaseIoLinkTransport):
    """File-backed 4 KiB block NVMe loopback emulator (zero idle CPU, persistent across sessions).

    Maps each IoLink to a dedicated backing file (e.g. ``ssd_link_0.blk``) using thread-safe
    4 KiB aligned ``os.pread`` / ``os.pwrite`` operations across a sleeping ``ThreadPoolExecutor``.
    Supports both direct CPU-memoryview transfers and GPU-tensor transfers (via pinned staging).
    """

    def __init__(
        self,
        link_configs: Sequence[LinkConfig],
        *,
        num_workers: int = 8,
        gpu: int = 0,
    ) -> None:
        if not link_configs:
            raise ValueError("link_configs must not be empty")
        self.mode = TransportMode.FILE_LOOPBACK
        self.link_configs = list(link_configs)
        self.num_links = len(self.link_configs)
        self.gpu = int(gpu)
        self._lock = threading.RLock()
        self._closed = False
        self._fds: List[int] = []
        self._stats: List[LinkStats] = [LinkStats() for _ in range(self.num_links)]
        self._lifecycle: List[LinkLifecycle] = [LinkLifecycle.EMPTY for _ in range(self.num_links)]
        self._registered_tensors: Dict[int, torch.Tensor] = {}
        self._next_lkey = 0x2000
        self._pending_split: Optional[Tuple[Sequence[ExtentTransfer], Operation]] = None
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, min(num_workers, self.num_links * 2)),
            thread_name_prefix="mflashkv-file-loopback",
        )

        try:
            for idx, lcfg in enumerate(self.link_configs):
                if not lcfg.backing_file:
                    raise ValueError(f"FileLoopbackIoLinkTransport requires backing_file for link {idx}")
                os.makedirs(os.path.dirname(os.path.abspath(lcfg.backing_file)), exist_ok=True)
                fd = os.open(lcfg.backing_file, os.O_RDWR | os.O_CREAT, 0o644)
                self._fds.append(fd)
                self._lifecycle[idx] = LinkLifecycle.READY
        except Exception:
            self.close()
            raise

    def register_gpu_tensor(self, tensor: torch.Tensor) -> RegisteredBuffer:
        ptr = int(tensor.data_ptr())
        size_bytes = int(tensor.numel() * tensor.element_size())
        with self._lock:
            self._registered_tensors[ptr] = tensor.contiguous().view(torch.uint8).reshape(-1)
            lkey = self._next_lkey
            self._next_lkey += 1
        return RegisteredBuffer(gpu_addr=ptr, size_bytes=size_bytes, lkey=lkey)

    def register_gpu_range(self, gpu_addr: int, size_bytes: int) -> RegisteredBuffer:
        with self._lock:
            lkey = self._next_lkey
            self._next_lkey += 1
        return RegisteredBuffer(gpu_addr=int(gpu_addr), size_bytes=int(size_bytes), lkey=lkey)

    def unregister_buffer(self, reg: RegisteredBuffer) -> None:
        with self._lock:
            self._registered_tensors.pop(int(reg.gpu_addr), None)

    def unregister_all_buffers(self) -> None:
        with self._lock:
            self._registered_tensors.clear()

    def _resolve_tensor_slice(self, addr: int, nbytes: int) -> torch.Tensor:
        for base_ptr, flat in self._registered_tensors.items():
            end_ptr = base_ptr + flat.numel()
            if base_ptr <= addr and addr + nbytes <= end_ptr:
                off = addr - base_ptr
                return flat[off : off + nbytes]
        raise KeyError(
            f"Address 0x{addr:x} (len={nbytes}) not found in registered buffers for FileLoopbackIoLinkTransport"
        )

    def _io_one_link(
        self,
        link_idx: int,
        link_extents: List[Tuple[int, int, torch.Tensor]],
        op: Operation,
    ) -> Tuple[int, IoCode]:
        fd = self._fds[link_idx]
        max_blocks = self.link_configs[link_idx].block_count
        errors = 0
        first_code = IoCode.SUCCESS
        total_blocks = 0

        for start_lba, block_count, host_slice in link_extents:
            if start_lba < 0 or start_lba + block_count > max_blocks:
                errors += block_count
                if first_code == IoCode.SUCCESS:
                    first_code = IoCode.NVME_ERROR
                continue
            byte_off = start_lba * BLOCK_BYTES
            nbytes = block_count * BLOCK_BYTES
            mv = memoryview(host_slice.numpy()).cast("B")
            if op == Operation.WRITE:
                written = 0
                while written < nbytes:
                    n = os.pwrite(fd, mv[written:nbytes], byte_off + written)
                    if n <= 0:
                        errors += block_count
                        if first_code == IoCode.SUCCESS:
                            first_code = IoCode.TRANSPORT_ERROR
                        break
                    written += n
            else:
                buf = bytearray(nbytes)
                got = 0
                while got < nbytes:
                    chunk = os.pread(fd, nbytes - got, byte_off + got)
                    if not chunk:
                        # Sparse unwritten blocks read as zero (NVMe deallocated/zero semantics).
                        break
                    buf[got : got + len(chunk)] = chunk
                    got += len(chunk)
                mv[:nbytes] = buf
            total_blocks += block_count

        with self._lock:
            st = self._stats[link_idx]
            st.nvme_submitted += total_blocks
            st.batches += 1
            st.cq_reads += 1
            st.sq_doorbells += 1
            st.cq_doorbells += 1
            st.rdma_ops += total_blocks + 2
            if op == Operation.READ:
                st.data_reads += max(0, total_blocks - errors)
            st.failures += errors

        return errors, first_code

    def execute_host_extents(
        self,
        host_extents: Sequence[Tuple[int, int, int, torch.Tensor]],
        op: Operation,
    ) -> Tuple[bool, int, IoCode]:
        """Execute ``(link_idx, start_lba, block_count, cpu_uint8_1d_slice)`` directly without GPU copy."""
        if not host_extents:
            return True, 0, IoCode.SUCCESS
        per_link: Dict[int, List[Tuple[int, int, torch.Tensor]]] = {}
        for link_idx, start_lba, block_count, host_slice in host_extents:
            per_link.setdefault(link_idx, []).append((start_lba, block_count, host_slice))

        if len(per_link) == 1:
            ((lidx, items),) = per_link.items()
            errs, code = self._io_one_link(lidx, items, op)
            return errs == 0, errs, code

        futs = [self._pool.submit(self._io_one_link, lidx, items, op) for lidx, items in per_link.items()]
        total_errs = 0
        first_code = IoCode.SUCCESS
        for fut in futs:
            errs, code = fut.result()
            if errs > 0:
                total_errs += errs
                if first_code == IoCode.SUCCESS:
                    first_code = code
        return total_errs == 0, total_errs, first_code

    def execute_extents(
        self,
        extents: Sequence[ExtentTransfer],
        op: Operation,
        *,
        stream: Optional[torch.cuda.Stream] = None,
        read_policy: ReadPolicy = ReadPolicy.FUSED,
        use_cuda_graph: bool = True,
        sync: bool = True,
    ) -> Tuple[bool, int, IoCode]:
        if not extents:
            return True, 0, IoCode.SUCCESS

        if stream is not None and torch.cuda.is_available():
            stream.synchronize()

        host_extents: List[Tuple[int, int, int, torch.Tensor]] = []
        gpu_writeback: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for ext in extents:
            nbytes = ext.block_count * BLOCK_BYTES
            t_slice = self._resolve_tensor_slice(ext.gpu_addr, nbytes)
            if t_slice.is_cuda:
                if op == Operation.WRITE:
                    host_buf = t_slice.detach().to("cpu", non_blocking=False)
                else:
                    host_buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
                    gpu_writeback.append((t_slice, host_buf))
            else:
                host_buf = t_slice
            host_extents.append((ext.link_idx, ext.start_lba, ext.block_count, host_buf))

        ok, errs, code = self.execute_host_extents(host_extents, op)

        if op == Operation.READ and gpu_writeback:
            if stream is not None and torch.cuda.is_available():
                with torch.cuda.stream(stream):
                    for dst_gpu, src_host in gpu_writeback:
                        dst_gpu.copy_(src_host, non_blocking=True)
                if sync:
                    stream.synchronize()
            else:
                for dst_gpu, src_host in gpu_writeback:
                    dst_gpu.copy_(src_host, non_blocking=False)

        return ok, errs, code

    def submit_extents(
        self,
        extents: Sequence[ExtentTransfer],
        op: Operation,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        self._pending_split = (list(extents), op)

    def finish_extents(
        self,
        *,
        read_policy: ReadPolicy = ReadPolicy.FUSED,
        stream: Optional[torch.cuda.Stream] = None,
        sync: bool = True,
    ) -> Tuple[bool, int, IoCode]:
        if self._pending_split is None:
            return True, 0, IoCode.SUCCESS
        extents, op = self._pending_split
        self._pending_split = None
        return self.execute_extents(extents, op, stream=stream, read_policy=read_policy, sync=sync)

    def query_link_state(self, link_idx: int) -> LinkLifecycle:
        return self._lifecycle[link_idx]

    def get_link_stats(self, link_idx: int) -> LinkStats:
        with self._lock:
            st = self._stats[link_idx]
            return LinkStats(
                nvme_submitted=st.nvme_submitted,
                cq_reads=st.cq_reads,
                data_reads=st.data_reads,
                sq_doorbells=st.sq_doorbells,
                cq_doorbells=st.cq_doorbells,
                rdma_ops=st.rdma_ops,
                batches=st.batches,
                failures=st.failures,
                fault=st.fault,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pool.shutdown(wait=True)
            for i, fd in enumerate(self._fds):
                try:
                    os.close(fd)
                except OSError:
                    pass
                self._lifecycle[i] = LinkLifecycle.EMPTY
            self._fds.clear()
            self._registered_tensors.clear()


def create_transport(
    mode: TransportMode | str,
    context_cfg: ContextConfig,
    link_configs: Sequence[LinkConfig],
    *,
    num_workers: int = 8,
    max_requests_per_link: int = 16384,
    max_extents: int = 4096,
    lib_path: Optional[Path] = None,
    auto_build: bool = True,
) -> BaseIoLinkTransport:
    """Create the appropriate MFlashKV IoLink transport for the environment."""
    resolved = TransportMode(mode) if isinstance(mode, str) else mode

    if resolved == TransportMode.DOCA_RDMA:
        return NativeCudaIoLinkTransport(
            context_cfg,
            link_configs,
            use_loopback=False,
            max_requests_per_link=max_requests_per_link,
            max_extents=max_extents,
            lib_path=lib_path,
            auto_build=auto_build,
        )

    if resolved == TransportMode.CUDA_LOOPBACK:
        return NativeCudaIoLinkTransport(
            context_cfg,
            link_configs,
            use_loopback=True,
            max_requests_per_link=max_requests_per_link,
            max_extents=max_extents,
            lib_path=lib_path,
            auto_build=auto_build,
        )

    if resolved == TransportMode.FILE_LOOPBACK:
        return FileLoopbackIoLinkTransport(link_configs, num_workers=num_workers, gpu=context_cfg.gpu)

    # AUTO selection:
    # 1. If DOCA endpoints are provided and DOCA bridge is compiled -> DOCA RDMA.
    # 2. If CUDA is available and backing_files are NOT explicitly requested -> CUDA loopback.
    # 3. Otherwise -> File loopback.
    has_endpoints = all(cfg.endpoint_path for cfg in link_configs)
    if torch.cuda.is_available() and has_endpoints:
        try:
            lib = _load_bridge_library(lib_path=lib_path, auto_build=auto_build)
            if lib.mflashkv_bridge_has_doca():
                return NativeCudaIoLinkTransport(
                    context_cfg,
                    link_configs,
                    use_loopback=False,
                    max_requests_per_link=max_requests_per_link,
                    max_extents=max_extents,
                    lib_path=lib_path,
                    auto_build=auto_build,
                )
        except Exception:
            pass

    if torch.cuda.is_available() and not all(cfg.backing_file for cfg in link_configs):
        return NativeCudaIoLinkTransport(
            context_cfg,
            link_configs,
            use_loopback=True,
            max_requests_per_link=max_requests_per_link,
            max_extents=max_extents,
            lib_path=lib_path,
            auto_build=auto_build,
        )

    return FileLoopbackIoLinkTransport(link_configs, num_workers=num_workers, gpu=context_cfg.gpu)
