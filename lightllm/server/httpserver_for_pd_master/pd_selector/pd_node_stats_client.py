"""Worker-side access to PD node dispatch statistics."""

import asyncio
import contextlib
import fcntl
import hashlib
import math
import os
import platform
import struct
import threading
import time
import weakref
import zlib

import atomics
from rpyc.utils.classic import obtain
from rpyc.utils.factory import unix_connect

from lightllm.server.pd_io_struct import PD_Client_Obj
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_pd_master_unix_socket_address
from lightllm.utils.shm_utils import create_or_link_shm, get_service_shm_name
from ..async_utils import await_cancellation_safe

RPC_TIMEOUT_SECONDS = 5
RECONNECT_COOLDOWN_SECONDS = 1.0
ERROR_LOG_INTERVAL_SECONDS = 30.0
logger = init_logger(__name__)

# Lock-free POSIX shared-memory table layout for cross-worker PD node dispatch stats.
# Header (64 bytes, cache-line aligned):
#   0..8:   uint64 magic ("LPDSTAT1")
#   8..12:  uint32 version
#   12..16: uint32 max_slots
#   16..24: int64  used_slots (atomic)
#   24..64: reserved
# Per-slot (256 bytes, 4 cache lines -> zero false sharing between adjacent slots):
#   0..8:   int64  state (atomic: 0=EMPTY, 1=CLAIMING, 2=READY)
#   8..16:  int64  pending_chars (atomic)
#   16..24: int64  pending_requests (atomic)
#   24..28: uint32 key_len
#   28..32: uint32 usage_rate_encoded (bit 31 = valid, bits 0..30 = usage_rate * 1e6)
#   32..256: bytes[224] key_bytes
SHM_PD_NODE_STATS_NAME = "pd_node_stats"
SHM_MAGIC = 0x4C50445354415431
SHM_VERSION = 1
SHM_HEADER_SIZE = 64
SHM_SLOT_SIZE = 256
SHM_MAX_SLOTS = 4096
SHM_MAX_KEY_BYTES = SHM_SLOT_SIZE - 32
SHM_SLOT_STATE_OFFSET = 0
SHM_SLOT_CHARS_OFFSET = 8
SHM_SLOT_REQS_OFFSET = 16
SHM_SLOT_KEYLEN_OFFSET = 24
SHM_SLOT_USAGE_OFFSET = 28
SHM_SLOT_KEY_OFFSET = 32
_SHM_USAGE_VALID_BIT = 0x80000000
_SHM_USAGE_VALUE_MASK = 0x7FFFFFFF
_SHM_USAGE_SCALE = 1_000_000.0
_SHM_USAGE_MAX_RATE = 2000.0
SHM_STATE_EMPTY = 0
SHM_STATE_CLAIMING = 1
SHM_STATE_READY = 2
SHM_CLAIM_WAIT_TIMEOUT_SECONDS = 2.0
_IS_X86_64 = platform.machine() in ("x86_64", "AMD64")


def _cleanup_shm_resources(exit_stack: contextlib.ExitStack, shm) -> None:
    try:
        exit_stack.close()
    except Exception:
        pass
    if shm is not None:
        try:
            shm.close()
        except Exception:
            pass


def _encode_slot_key(connection_key: str) -> bytes:
    if not isinstance(connection_key, str) or not connection_key:
        raise ValueError("PD statistics key must be a nonempty string")
    raw = connection_key.encode("utf-8")
    if len(raw) <= SHM_MAX_KEY_BYTES:
        return raw
    # Preserve collision-resistant deterministic identity for unusually long keys.
    return b"\xff" + hashlib.blake2b(raw, digest_size=32).digest()


def _encode_usage_rate(usage_rate: float) -> int:
    try:
        rate = float(usage_rate)
    except (TypeError, ValueError):
        rate = 0.0
    if not math.isfinite(rate) or rate < 0.0:
        rate = 0.0
    elif rate > _SHM_USAGE_MAX_RATE:
        rate = _SHM_USAGE_MAX_RATE
    scaled = min(_SHM_USAGE_VALUE_MASK, int(round(rate * _SHM_USAGE_SCALE)))
    return _SHM_USAGE_VALID_BIT | scaled


def _atomic_add_clamped(view, delta: int) -> None:
    if delta == 0:
        return
    if delta > 0:
        view.fetch_add(delta)
        return
    cur = view.load()
    while True:
        nxt = cur + delta
        if nxt < 0:
            nxt = 0
        if nxt == cur:
            return
        res = view.cmpxchg_weak(cur, nxt)
        if res.success:
            return
        cur = res.expected


class ShmPDNodeStats:
    """Lock-free atomic POSIX shared-memory dispatch statistics shared across PD master workers."""

    def __init__(
        self,
        shm_name: str = SHM_PD_NODE_STATS_NAME,
        *,
        max_slots: int = SHM_MAX_SLOTS,
        create: bool = False,
        force_mode: str | None = None,
    ):
        if max_slots < 1:
            raise ValueError(f"max_slots must be >= 1, got {max_slots}")
        self._shm_name = shm_name
        self._max_slots = int(max_slots)
        self._total_size = SHM_HEADER_SIZE + self._max_slots * SHM_SLOT_SIZE
        self._local_lock = threading.Lock()
        self._exit_stack = contextlib.ExitStack()
        self._closed = False
        # key -> (chars_offset, chars_atomic_view, reqs_atomic_view, usage_atomic_view)
        self._key_to_slot: dict[str, tuple[int, object, object, object]] = {}

        def _init_shm(shm_obj) -> None:
            shm_obj.buf[: self._total_size] = b"\x00" * self._total_size
            struct.pack_into("<QII", shm_obj.buf, 0, SHM_MAGIC, SHM_VERSION, self._max_slots)

        mode = "create" if create else force_mode
        self.shm = create_or_link_shm(
            self._shm_name,
            self._total_size,
            force_mode=mode,
            init_fn=_init_shm,
        )
        self._buf = self.shm.buf
        self._finalizer = weakref.finalize(self, _cleanup_shm_resources, self._exit_stack, self.shm)

        magic, version, shm_max_slots = struct.unpack_from("<QII", self._buf, 0)
        if magic != SHM_MAGIC or version != SHM_VERSION or shm_max_slots != self._max_slots:
            self.close()
            raise ValueError(
                f"Invalid ShmPDNodeStats header: magic={magic:#x}, version={version}, max_slots={shm_max_slots}"
            )
        self._used_slots_view = self._exit_stack.enter_context(
            atomics.atomicview(self._buf[16:24], atype=atomics.INT)
        )
        self._slot_lock_path = f"/tmp/{get_service_shm_name(self._shm_name)}.slot.lock"
        self._table_full_logged = False

    def _find_ready_slot_unlocked(self, key_bytes: bytes, key_len: int, start_slot: int) -> int | None:
        """Lock-free scan of existing READY slots along the linear-probe chain."""
        buf = self._buf
        max_slots = self._max_slots
        for probe in range(max_slots):
            cur_slot = (start_slot + probe) % max_slots
            base = SHM_HEADER_SIZE + cur_slot * SHM_SLOT_SIZE
            with atomics.atomicview(
                buf[base + SHM_SLOT_STATE_OFFSET : base + SHM_SLOT_STATE_OFFSET + 8],
                atype=atomics.INT,
            ) as state_view:
                state = state_view.load()
            if state == SHM_STATE_EMPTY:
                return None
            if state == SHM_STATE_READY:
                existing_len = struct.unpack_from("<I", buf, base + SHM_SLOT_KEYLEN_OFFSET)[0]
                if (
                    existing_len == key_len
                    and bytes(buf[base + SHM_SLOT_KEY_OFFSET : base + SHM_SLOT_KEY_OFFSET + existing_len])
                    == key_bytes
                ):
                    return cur_slot
        return None

    def _register_slot_under_flock(self, key_bytes: bytes, key_len: int, start_slot: int) -> int | None:
        """Serialize rare new-key slot creation via kernel-reclaimed flock (zero duplicate-slot hazard)."""
        buf = self._buf
        max_slots = self._max_slots
        fd = os.open(self._slot_lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                first_free_slot = None
                for probe in range(max_slots):
                    cur_slot = (start_slot + probe) % max_slots
                    base = SHM_HEADER_SIZE + cur_slot * SHM_SLOT_SIZE
                    with atomics.atomicview(
                        buf[base + SHM_SLOT_STATE_OFFSET : base + SHM_SLOT_STATE_OFFSET + 8],
                        atype=atomics.INT,
                    ) as state_view:
                        state = state_view.load()
                        if state == SHM_STATE_READY:
                            existing_len = struct.unpack_from("<I", buf, base + SHM_SLOT_KEYLEN_OFFSET)[0]
                            if (
                                existing_len == key_len
                                and bytes(buf[base + SHM_SLOT_KEY_OFFSET : base + SHM_SLOT_KEY_OFFSET + existing_len])
                                == key_bytes
                            ):
                                return cur_slot
                            continue
                        # Under exclusive flock, any EMPTY or orphaned CLAIMING slot (from a
                        # crashed previous creator) can be safely claimed or reclaimed.
                        if first_free_slot is None:
                            first_free_slot = cur_slot
                        if state == SHM_STATE_EMPTY:
                            break

                if first_free_slot is None:
                    return None

                base = SHM_HEADER_SIZE + first_free_slot * SHM_SLOT_SIZE
                with atomics.atomicview(
                    buf[base + SHM_SLOT_STATE_OFFSET : base + SHM_SLOT_STATE_OFFSET + 8],
                    atype=atomics.INT,
                ) as state_view:
                    prev_state = state_view.exchange(SHM_STATE_CLAIMING)
                    struct.pack_into("<qqII", buf, base + SHM_SLOT_CHARS_OFFSET, 0, 0, key_len, 0)
                    buf[base + SHM_SLOT_KEY_OFFSET : base + SHM_SLOT_KEY_OFFSET + key_len] = key_bytes
                    # Release-publish READY so key bytes and zeroed counters are visible first.
                    state_view.store(SHM_STATE_READY)
                if prev_state == SHM_STATE_EMPTY:
                    self._used_slots_view.fetch_add(1)
                return first_free_slot
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _get_or_create_slot(self, connection_key: str) -> tuple[int, object, object, object] | None:
        entry = self._key_to_slot.get(connection_key)
        if entry is not None:
            return entry

        key_bytes = _encode_slot_key(connection_key)
        key_len = len(key_bytes)
        start_slot = zlib.crc32(key_bytes) % self._max_slots

        with self._local_lock:
            if self._closed:
                raise RuntimeError("ShmPDNodeStats is closed")
            entry = self._key_to_slot.get(connection_key)
            if entry is not None:
                return entry

            slot_idx = self._find_ready_slot_unlocked(key_bytes, key_len, start_slot)
            if slot_idx is None:
                slot_idx = self._register_slot_under_flock(key_bytes, key_len, start_slot)

            if slot_idx is None:
                if not self._table_full_logged:
                    self._table_full_logged = True
                    logger.warning(
                        "ShmPDNodeStats table is full (max_slots=%d); degrading advisory stats gracefully",
                        self._max_slots,
                    )
                return None

            buf = self._buf
            base = SHM_HEADER_SIZE + slot_idx * SHM_SLOT_SIZE
            chars_offset = base + SHM_SLOT_CHARS_OFFSET
            reqs_offset = base + SHM_SLOT_REQS_OFFSET
            usage_offset = base + SHM_SLOT_USAGE_OFFSET
            chars_view = self._exit_stack.enter_context(
                atomics.atomicview(buf[chars_offset : chars_offset + 8], atype=atomics.INT)
            )
            reqs_view = self._exit_stack.enter_context(
                atomics.atomicview(buf[reqs_offset : reqs_offset + 8], atype=atomics.INT)
            )
            usage_view = self._exit_stack.enter_context(
                atomics.atomicview(buf[usage_offset : usage_offset + 4], atype=atomics.UINT)
            )
            entry = (chars_offset, chars_view, reqs_view, usage_view)
            self._key_to_slot[connection_key] = entry
            return entry

    def get_dispatched_info(self, connection_keys: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
        if self._closed:
            raise RuntimeError("ShmPDNodeStats is closed")
        buf = self._buf
        key_to_slot = self._key_to_slot
        out = []
        if _IS_X86_64:
            for key in connection_keys:
                entry = key_to_slot.get(key)
                if entry is None:
                    entry = self._get_or_create_slot(key)
                if entry is None:
                    out.append((0, 0))
                    continue
                chars, reqs = struct.unpack_from("<qq", buf, entry[0])
                out.append((chars, reqs))
        else:
            for key in connection_keys:
                entry = key_to_slot.get(key)
                if entry is None:
                    entry = self._get_or_create_slot(key)
                if entry is None:
                    out.append((0, 0))
                    continue
                out.append((entry[1].load(), entry[2].load()))
        return tuple(out)

    def add_dispatched_info_sync(self, connection_key: str, chars: int, req_num: int) -> None:
        if self._closed:
            raise RuntimeError("ShmPDNodeStats is closed")
        chars_int = int(chars)
        reqs_int = int(req_num)
        entry = self._key_to_slot.get(connection_key)
        if entry is None:
            entry = self._get_or_create_slot(connection_key)
            if entry is None:
                return
        # Increment req_num before chars so concurrent readers never observe (reqs==0, chars>0).
        _atomic_add_clamped(entry[2], reqs_int)
        _atomic_add_clamped(entry[1], chars_int)

    def sub_dispatched_info_sync(self, connection_key: str, chars: int, req_num: int) -> None:
        if self._closed:
            raise RuntimeError("ShmPDNodeStats is closed")
        chars_int = int(chars)
        reqs_int = int(req_num)
        entry = self._key_to_slot.get(connection_key)
        if entry is None:
            entry = self._get_or_create_slot(connection_key)
            if entry is None:
                return
        # Decrement chars before req_num so concurrent readers never observe (reqs==0, chars>0).
        _atomic_add_clamped(entry[1], -chars_int)
        _atomic_add_clamped(entry[2], -reqs_int)

    def set_node_usage_rate_sync(self, connection_key: str, usage_rate: float) -> None:
        if self._closed:
            return
        entry = self._key_to_slot.get(connection_key)
        if entry is None:
            entry = self._get_or_create_slot(connection_key)
            if entry is None:
                return
        entry[3].store(_encode_usage_rate(usage_rate))

    def clear_node_usage_rate_sync(self, connection_key: str) -> None:
        if self._closed:
            return
        entry = self._key_to_slot.get(connection_key)
        if entry is None:
            entry = self._get_or_create_slot(connection_key)
            if entry is None:
                return
        entry[3].store(0)

    async def update_dispatched_info(self, p_nodes: list[PD_Client_Obj]) -> None:
        if not p_nodes or self._closed:
            return
        buf = self._buf
        key_to_slot = self._key_to_slot
        if _IS_X86_64:
            for node in p_nodes:
                key = node.connection_key
                entry = key_to_slot.get(key)
                if entry is None:
                    entry = self._get_or_create_slot(key)
                    if entry is None:
                        continue
                chars, reqs, _key_len, usage_raw = struct.unpack_from("<qqII", buf, entry[0])
                node.dispatched_prompt_chars = chars
                node.dispatched_req_num = reqs
                if (usage_raw & _SHM_USAGE_VALID_BIT) != 0:
                    run_status = getattr(node, "run_status", None)
                    if run_status is not None:
                        run_status.total_token_usage_rate = (usage_raw & _SHM_USAGE_VALUE_MASK) / _SHM_USAGE_SCALE
        else:
            for node in p_nodes:
                key = node.connection_key
                entry = key_to_slot.get(key)
                if entry is None:
                    entry = self._get_or_create_slot(key)
                    if entry is None:
                        continue
                node.dispatched_prompt_chars = entry[1].load()
                node.dispatched_req_num = entry[2].load()
                usage_raw = entry[3].load()
                if (usage_raw & _SHM_USAGE_VALID_BIT) != 0:
                    run_status = getattr(node, "run_status", None)
                    if run_status is not None:
                        run_status.total_token_usage_rate = (usage_raw & _SHM_USAGE_VALUE_MASK) / _SHM_USAGE_SCALE

    async def add_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        self.add_dispatched_info_sync(p_node.connection_key, chars, req_num)

    async def sub_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        self.sub_dispatched_info_sync(p_node.connection_key, chars, req_num)

    def close(self) -> None:
        with self._local_lock:
            if self._closed:
                return
            self._closed = True
            self._key_to_slot.clear()
            self._used_slots_view = None
            self._buf = None
            self._finalizer.detach()
            _cleanup_shm_resources(self._exit_stack, self.shm)
            self.shm = None

    def unlink(self) -> None:
        shm = self.shm
        slot_lock_path = getattr(self, "_slot_lock_path", None)
        self.close()
        if shm is not None:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
        if slot_lock_path:
            try:
                os.unlink(slot_lock_path)
            except FileNotFoundError:
                pass


class LocalPDNodeStats:
    """Keep dispatch statistics on the worker's node objects."""

    async def update_dispatched_info(self, p_nodes: list[PD_Client_Obj]) -> None:
        return

    async def add_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        p_node.dispatched_prompt_chars += chars
        p_node.dispatched_req_num += req_num

    async def sub_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        p_node.dispatched_prompt_chars = max(0, p_node.dispatched_prompt_chars - chars)
        p_node.dispatched_req_num = max(0, p_node.dispatched_req_num - req_num)


class RemotePDNodeStats:
    """Share dispatch statistics between PD master workers through RPyC."""

    def __init__(self):
        self.socket_path = get_pd_master_unix_socket_address("pd_node_stats")
        self.lock = threading.Lock()
        self.async_lock = asyncio.Lock()
        self.connection = None
        self._next_reconnect_time = 0.0
        self._last_error_log_time = 0.0
        self._suppressed_error_count = 0
        self._connect_locked()

    def _connect_locked(self) -> None:
        conn = None
        try:
            conn = unix_connect(
                self.socket_path,
                config={
                    "sync_request_timeout": RPC_TIMEOUT_SECONDS,
                    "allow_pickle": True,
                },
            )
        except Exception:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            self._next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
            raise
        self.connection = conn
        self._next_reconnect_time = 0.0

    def _ensure_connected_locked(self) -> None:
        if self.connection is not None:
            return
        now = time.monotonic()
        if now < self._next_reconnect_time:
            raise ConnectionError("Shared PD node statistics reconnect backoff active")
        self._connect_locked()

    def _reset_connection_locked(self) -> None:
        conn = self.connection
        self.connection = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _log_rpc_error_rate_limited(self, op_name: str, exc: Exception) -> None:
        now = time.monotonic()
        with self.lock:
            if self._last_error_log_time == 0.0 or (now - self._last_error_log_time) >= ERROR_LOG_INTERVAL_SECONDS:
                suppressed = self._suppressed_error_count
                self._suppressed_error_count = 0
                self._last_error_log_time = now
            else:
                self._suppressed_error_count += 1
                return
        logger.warning(
            "Shared PD node statistics RPC %s failed (%s: %s); falling back gracefully and resetting connection "
            "(suppressed=%d)",
            op_name,
            type(exc).__name__,
            exc,
            suppressed,
        )

    async def update_dispatched_info(self, p_nodes: list[PD_Client_Obj]) -> None:
        p_nodes = list(p_nodes)
        result = await self._run_rpc(
            "get_dispatched_info",
            self._get_dispatched_info,
            None,
            tuple(node.connection_key for node in p_nodes),
        )
        if result is None:
            return
        if len(result) != len(p_nodes):
            raise RuntimeError("Shared PD node statistics returned an invalid result")
        for node, dispatched_info in zip(p_nodes, result):
            node.dispatched_prompt_chars, node.dispatched_req_num = dispatched_info

    async def add_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        await self._run_rpc(
            "add_dispatched_info",
            self._add_dispatched_info,
            None,
            p_node.connection_key,
            chars,
            req_num,
        )

    async def sub_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        await self._run_rpc(
            "sub_dispatched_info",
            self._sub_dispatched_info,
            None,
            p_node.connection_key,
            chars,
            req_num,
        )

    async def _run_rpc(self, op_name: str, operation, fallback, *args):
        async def run_serialized():
            async with self.async_lock:
                return await asyncio.to_thread(operation, *args)

        try:
            # 从等待异步锁开始保护整个操作，调用者取消只能在 RPC 完成后生效。
            return await await_cancellation_safe(run_serialized())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # 瞬时 RPyC 超时或断连不应终止整个 pd_master；重置连接并按冷却期重连。
            self._log_rpc_error_rate_limited(op_name, exc)
            with self.lock:
                self._reset_connection_locked()
                self._next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
            return fallback

    def _get_dispatched_info(self, connection_keys: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
        with self.lock:
            self._ensure_connected_locked()
            return obtain(self.connection.root.get_dispatched_info(connection_keys))

    def _add_dispatched_info(self, connection_key: str, chars: int, req_num: int) -> None:
        with self.lock:
            self._ensure_connected_locked()
            obtain(self.connection.root.add_dispatched_info(connection_key, chars, req_num))

    def _sub_dispatched_info(self, connection_key: str, chars: int, req_num: int) -> None:
        with self.lock:
            self._ensure_connected_locked()
            obtain(self.connection.root.sub_dispatched_info(connection_key, chars, req_num))


def _use_shm_pd_node_stats() -> bool:
    return os.getenv("LIGHTLLM_PD_NODE_STATS_SHM", "1").strip() != "0"


def create_pd_node_stats_client():
    if get_env_start_args().httpserver_workers > 1:
        if _use_shm_pd_node_stats():
            try:
                return ShmPDNodeStats()
            except Exception as exc:
                logger.warning(
                    "Failed to initialize shared-memory PD node statistics (%s: %s); falling back to RPyC",
                    type(exc).__name__,
                    exc,
                )
        return RemotePDNodeStats()
    return LocalPDNodeStats()
