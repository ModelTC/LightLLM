"""Worker-side access to the local or shared prompt cache tree."""

import asyncio
from collections import deque
import os
import threading
import time
from typing import Optional
import weakref

from rpyc.utils.classic import obtain
from rpyc.utils.factory import unix_connect

from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_pd_master_unix_socket_address
from ..async_utils import await_cancellation_safe
from .prompt_cache_tree import PromptCacheMatchResult, PromptCacheTree

RPC_TIMEOUT_SECONDS = 5
RECONNECT_COOLDOWN_SECONDS = 1.0
ERROR_LOG_INTERVAL_SECONDS = 30.0
DEFAULT_READ_BATCH_SIZE = 64
logger = init_logger(__name__)


def _resolve_read_batch_size() -> int:
    raw = os.getenv("LIGHTLLM_PD_CACHE_TREE_READ_BATCH_SIZE", "").strip()
    if not raw:
        return DEFAULT_READ_BATCH_SIZE
    value = int(raw)
    if value < 1:
        raise ValueError(f"LIGHTLLM_PD_CACHE_TREE_READ_BATCH_SIZE must be >= 1, got {raw!r}")
    return value


class _ReadBatchState:
    __slots__ = ("pending", "flusher_task")

    def __init__(self) -> None:
        self.pending: deque[tuple[tuple[str, int, int], asyncio.Future]] = deque()
        self.flusher_task: Optional[asyncio.Task] = None


class LocalPromptCacheTreeClient:
    """Adapt the worker-local prompt cache tree to the async client interface."""

    def __init__(self, config):
        self.prompt_cache_tree = PromptCacheTree(
            sample_stride=config.sample_stride,
            max_node_count=config.max_node_count,
            evict_node_batch=config.evict_node_batch,
        )
        self._drain_scheduled = False

    def _schedule_drain(self) -> None:
        if not self.prompt_cache_tree.has_pending_eviction():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            while self.prompt_cache_tree.has_pending_eviction():
                self.prompt_cache_tree.drain_eviction(max_nodes=256)
            return
        if self._drain_scheduled:
            return
        self._drain_scheduled = True

        def _drain_step() -> None:
            self._drain_scheduled = False
            if self.prompt_cache_tree.has_pending_eviction():
                self.prompt_cache_tree.drain_eviction(max_nodes=256)
                if self.prompt_cache_tree.has_pending_eviction():
                    self._schedule_drain()

        loop.call_soon(_drain_step)

    async def prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        return self.prompt_cache_tree.prefix_match_sampled(key, input_char_count, sample_stride)

    async def insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        self.prompt_cache_tree.insert_sampled(key, prefill_node, sample_stride)
        self._schedule_drain()

    async def insert_sampled_checked(self, key: str, prefill_node: str, sample_stride: int) -> bool:
        self.prompt_cache_tree.insert_sampled(key, prefill_node, sample_stride)
        self._schedule_drain()
        return True

    async def reserve_sampled(self, key: str, prefill_node: str, sample_stride: int, ttl_s: float) -> float:
        tok = self.prompt_cache_tree.reserve_sampled(key, prefill_node, sample_stride, ttl_s)
        self._schedule_drain()
        return tok

    async def cancel_inflight_sampled(
        self, key, prefill_node: str, sample_stride: int, reserve_ts: float
    ) -> int:
        return self.prompt_cache_tree.cancel_inflight_sampled(key, prefill_node, sample_stride, reserve_ts)

    def invalidate_owner_sync(self, prefill_node: str) -> bool:
        changed = self.prompt_cache_tree.invalidate_owner(prefill_node)
        if changed:
            self._schedule_drain()
        return changed

    async def invalidate_owner(self, prefill_node: str) -> bool:
        return self.invalidate_owner_sync(prefill_node)


class RemotePromptCacheTreeClient:
    """Share the prompt cache tree between PD master workers through RPyC."""

    def __init__(self):
        self.socket_path = get_pd_master_unix_socket_address("prompt_cache_tree")
        # Read channel (prefix_match_sampled) — kept on self.connection/self.async_lock
        # for backwards compatibility while writes use a dedicated channel so read-path
        # select_ms never queues behind insert_sampled/reserve_sampled hints.
        self.lock = threading.Lock()
        self.async_lock = asyncio.Lock()
        self.connection = None
        self._prefix_match_rpc = None
        self._prefix_match_batch_rpc = None
        self._next_reconnect_time = 0.0
        self._read_batch_size = _resolve_read_batch_size()
        self._read_batch_states: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _ReadBatchState] = (
            weakref.WeakKeyDictionary()
        )
        # Dedicated write channel (insert_sampled, reserve_sampled, cancel_inflight_sampled),
        # lazily connected on first write.
        self._write_lock = threading.Lock()
        self._write_async_lock = asyncio.Lock()
        self._write_connection = None
        self._insert_rpc = None
        self._reserve_rpc = None
        self._cancel_rpc = None
        self._invalidate_owner_rpc = None
        self._write_next_reconnect_time = 0.0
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
            prefix_match_rpc = getattr(conn.root, "prefix_match_sampled_multi", None)
            if prefix_match_rpc is None:
                prefix_match_rpc = conn.root.prefix_match_sampled
            prefix_match_batch_rpc = getattr(conn.root, "prefix_match_sampled_batch", None)
        except Exception:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            self._next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
            raise
        self.connection = conn
        self._prefix_match_rpc = prefix_match_rpc
        self._prefix_match_batch_rpc = prefix_match_batch_rpc
        self._next_reconnect_time = 0.0

    def _connect_write_locked(self) -> None:
        conn = None
        try:
            conn = unix_connect(
                self.socket_path,
                config={
                    "sync_request_timeout": RPC_TIMEOUT_SECONDS,
                    "allow_pickle": True,
                },
            )
            insert_rpc = conn.root.insert_sampled
            reserve_rpc = getattr(conn.root, "reserve_sampled", None)
            cancel_rpc = getattr(conn.root, "cancel_inflight_sampled", None)
            invalidate_owner_rpc = getattr(conn.root, "invalidate_owner", None)
        except Exception:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            self._write_next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
            raise
        self._write_connection = conn
        self._insert_rpc = insert_rpc
        self._reserve_rpc = reserve_rpc
        self._cancel_rpc = cancel_rpc
        self._invalidate_owner_rpc = invalidate_owner_rpc
        self._write_next_reconnect_time = 0.0

    def _ensure_connected_locked(self) -> None:
        if self.connection is not None:
            return
        now = time.monotonic()
        if now < self._next_reconnect_time:
            raise ConnectionError("Shared prompt cache tree reconnect backoff active")
        self._connect_locked()

    def _ensure_write_connected_locked(self) -> None:
        if self._write_connection is not None:
            return
        now = time.monotonic()
        if now < self._write_next_reconnect_time:
            raise ConnectionError("Shared prompt cache tree write reconnect backoff active")
        self._connect_write_locked()

    def _reset_connection_locked(self) -> None:
        conn = self.connection
        self.connection = None
        self._prefix_match_rpc = None
        self._prefix_match_batch_rpc = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _reset_write_connection_locked(self) -> None:
        conn = self._write_connection
        self._write_connection = None
        self._insert_rpc = None
        self._reserve_rpc = None
        self._cancel_rpc = None
        self._invalidate_owner_rpc = None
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
            "Shared prompt cache tree RPC %s failed (%s: %s); falling back gracefully and resetting connection "
            "(suppressed=%d)",
            op_name,
            type(exc).__name__,
            exc,
            suppressed,
        )

    async def prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        fallback = PromptCacheMatchResult(
            prefill_node=None,
            matched_char_count=0,
            input_char_count=input_char_count,
            last_insert_time=None,
        )
        # Preserve direct single-call path when batching is disabled, a test monkeypatches
        # _prefix_match_sampled, or the connected server lacks prefix_match_sampled_batch.
        if (
            self._read_batch_size <= 1
            or "_prefix_match_sampled" in self.__dict__
            or (self.connection is not None and self._prefix_match_batch_rpc is None)
        ):
            return await self._run_rpc(
                "prefix_match_sampled",
                self._prefix_match_sampled,
                fallback,
                key,
                input_char_count,
                sample_stride,
            )
        loop = asyncio.get_running_loop()
        state = self._read_batch_states.get(loop)
        if state is None:
            state = _ReadBatchState()
            self._read_batch_states[loop] = state
        fut: asyncio.Future[PromptCacheMatchResult] = loop.create_future()
        state.pending.append(((key, input_char_count, sample_stride), fut))
        if state.flusher_task is None:
            self._spawn_read_batch_flusher(loop, state)
        return await fut

    def _spawn_read_batch_flusher(self, loop: asyncio.AbstractEventLoop, state: _ReadBatchState) -> None:
        task = loop.create_task(self._flush_read_batch_loop(loop, state))
        state.flusher_task = task
        task.add_done_callback(lambda t: self._on_read_batch_flusher_done(t, state))

    @staticmethod
    def _on_read_batch_flusher_done(task: asyncio.Task, state: _ReadBatchState) -> None:
        # Only clean up if this task still owns state.flusher_task (i.e., cancelled before
        # entering its try/finally). Never touch a queue already handed off to a new flusher.
        if state.flusher_task is not task:
            return
        state.flusher_task = None
        if not task.cancelled():
            try:
                exc = task.exception()
            except asyncio.CancelledError:
                exc = None
            if exc is None:
                return
        while state.pending:
            _, fut = state.pending.popleft()
            if not fut.done():
                fut.cancel()

    async def _flush_read_batch_loop(self, loop: asyncio.AbstractEventLoop, state: _ReadBatchState) -> None:
        max_batch = self._read_batch_size
        batch_items: list[tuple[str, int, int]] = []
        batch_futs: list[asyncio.Future[PromptCacheMatchResult]] = []
        cancelled = False
        try:
            while state.pending:
                # Drain up to max_batch active waiters accumulated while any previous RPC ran.
                batch_items = []
                batch_futs = []
                while state.pending and len(batch_items) < max_batch:
                    item, fut = state.pending.popleft()
                    if not fut.cancelled():
                        batch_items.append(item)
                        batch_futs.append(fut)
                if not batch_items:
                    continue
                try:
                    async with self.async_lock:
                        try:
                            results = await asyncio.to_thread(self._prefix_match_sampled_batch, batch_items)
                        except Exception:
                            with self.lock:
                                self._reset_connection_locked()
                            raise
                except asyncio.CancelledError:
                    cancelled = True
                    for fut in batch_futs:
                        if not fut.done():
                            fut.cancel()
                    while state.pending:
                        _, fut = state.pending.popleft()
                        if not fut.done():
                            fut.cancel()
                    raise
                except Exception as exc:
                    self._log_rpc_error_rate_limited("prefix_match_sampled", exc)
                    for (_, input_char_count, _), fut in zip(batch_items, batch_futs):
                        if not fut.done():
                            fut.set_result(
                                PromptCacheMatchResult(
                                    prefill_node=None,
                                    matched_char_count=0,
                                    input_char_count=input_char_count,
                                    last_insert_time=None,
                                )
                            )
                else:
                    for fut, res in zip(batch_futs, results):
                        if not fut.done():
                            fut.set_result(res)
                finally:
                    batch_items = []
                    batch_futs = []
        except asyncio.CancelledError:
            cancelled = True
            for fut in batch_futs:
                if not fut.done():
                    fut.cancel()
            while state.pending:
                _, fut = state.pending.popleft()
                if not fut.done():
                    fut.cancel()
            raise
        finally:
            current_task = asyncio.current_task(loop)
            if state.flusher_task is current_task:
                state.flusher_task = None
                if not cancelled and state.pending and not loop.is_closed():
                    self._spawn_read_batch_flusher(loop, state)

    async def insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        await self._run_write_rpc(
            "insert_sampled",
            self._insert_sampled,
            None,
            key,
            prefill_node,
            sample_stride,
        )

    async def insert_sampled_checked(self, key: str, prefill_node: str, sample_stride: int) -> bool:
        return bool(
            await self._run_write_rpc(
                "insert_sampled",
                self._insert_sampled_checked,
                False,
                key,
                prefill_node,
                sample_stride,
            )
        )

    async def reserve_sampled(
        self, key: str, prefill_node: str, sample_stride: int, ttl_s: float
    ):
        return await self._run_write_rpc(
            "reserve_sampled",
            self._reserve_sampled,
            None,
            key,
            prefill_node,
            sample_stride,
            ttl_s,
        )

    async def cancel_inflight_sampled(
        self, key, prefill_node: str, sample_stride: int, reserve_ts: float
    ) -> int:
        return await self._run_write_rpc(
            "cancel_inflight_sampled",
            self._cancel_inflight_sampled,
            0,
            key,
            prefill_node,
            sample_stride,
            reserve_ts,
        )

    async def invalidate_owner(self, prefill_node: str) -> bool:
        return bool(
            await self._run_write_rpc(
                "invalidate_owner",
                self._invalidate_owner,
                False,
                prefill_node,
            )
        )

    async def _run_rpc(self, op_name, operation, fallback, *args):
        return await self._run_channel_rpc(
            op_name,
            operation,
            fallback,
            self.async_lock,
            self.lock,
            self._reset_connection_locked,
            *args,
        )

    async def _run_write_rpc(self, op_name, operation, fallback, *args):
        return await self._run_channel_rpc(
            op_name,
            operation,
            fallback,
            self._write_async_lock,
            self._write_lock,
            self._reset_write_connection_locked,
            *args,
        )

    async def _run_channel_rpc(self, op_name, operation, fallback, async_lock, thread_lock, reset_fn, *args):
        async def run_serialized():
            async with async_lock:
                try:
                    return await asyncio.to_thread(operation, *args)
                except Exception:
                    with thread_lock:
                        reset_fn()
                    raise

        try:
            # 等待锁和 RPC 执行期间均延后传播取消，避免半途断开连接状态。
            return await await_cancellation_safe(run_serialized())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Prompt cache tree 仅提供选点亲和提示：瞬时超时或断连时绝不终止在线 worker，
            # 连接已在持锁区重置，这里仅限频告警并降级返回（未命中 / 跳过本次 hint 写入），后续自动重连。
            self._log_rpc_error_rate_limited(op_name, exc)
            return fallback

    @staticmethod
    def _decode_prefix_match_tuple(result) -> PromptCacheMatchResult:
        if len(result) >= 5:
            prefill_node, matched_char_count, input_char_count, last_insert_time, candidate_matches = result[:5]
            return PromptCacheMatchResult(
                prefill_node=prefill_node,
                matched_char_count=matched_char_count,
                input_char_count=input_char_count,
                last_insert_time=last_insert_time,
                candidate_matches=tuple(candidate_matches) if candidate_matches else (),
            )
        prefill_node, matched_char_count, input_char_count, last_insert_time = result
        return PromptCacheMatchResult(
            prefill_node=prefill_node,
            matched_char_count=matched_char_count,
            input_char_count=input_char_count,
            last_insert_time=last_insert_time,
        )

    def _prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        with self.lock:
            try:
                self._ensure_connected_locked()
                raw = self._prefix_match_rpc(key, input_char_count, sample_stride)
                result = raw if type(raw) is tuple else obtain(raw)
            except Exception:
                self._reset_connection_locked()
                raise
        return self._decode_prefix_match_tuple(result)

    def _prefix_match_sampled_batch(
        self, items: list[tuple[str, int, int]]
    ) -> list[PromptCacheMatchResult]:
        if len(items) == 1:
            return [self._prefix_match_sampled(*items[0])]
        legacy_results: Optional[list[PromptCacheMatchResult]] = None
        legacy_error: Optional[Exception] = None
        with self.lock:
            try:
                self._ensure_connected_locked()
                if self._prefix_match_batch_rpc is not None:
                    raw = self._prefix_match_batch_rpc(tuple(items))
                    raw_results = raw if type(raw) is tuple else obtain(raw)
                    if len(raw_results) != len(items):
                        raise RuntimeError(
                            f"prefix_match_sampled_batch cardinality mismatch: expected {len(items)}, got {len(raw_results)}"
                        )
                else:
                    # Connected to a legacy server without batch RPC: deliver already-succeeded
                    # hits independently if a later item fails on the socket.
                    legacy_results = []
                    for idx, (k, n, s) in enumerate(items):
                        try:
                            res = self._prefix_match_rpc(k, n, s)
                            tup = res if type(res) is tuple else obtain(res)
                            legacy_results.append(self._decode_prefix_match_tuple(tup))
                        except Exception as exc:
                            self._reset_connection_locked()
                            legacy_error = exc
                            for _, rem_chars, _ in items[idx:]:
                                legacy_results.append(
                                    PromptCacheMatchResult(
                                        prefill_node=None,
                                        matched_char_count=0,
                                        input_char_count=rem_chars,
                                        last_insert_time=None,
                                    )
                                )
                            break
            except Exception:
                self._reset_connection_locked()
                raise
        if legacy_results is not None:
            if legacy_error is not None:
                self._log_rpc_error_rate_limited("prefix_match_sampled", legacy_error)
            return legacy_results
        return [self._decode_prefix_match_tuple(res) for res in raw_results]

    def _insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        with self._write_lock:
            try:
                self._ensure_write_connected_locked()
                self._insert_rpc(key, prefill_node, sample_stride)
            except Exception:
                self._reset_write_connection_locked()
                raise

    def _insert_sampled_checked(self, key: str, prefill_node: str, sample_stride: int) -> bool:
        self._insert_sampled(key, prefill_node, sample_stride)
        return True

    def _reserve_sampled(self, key: str, prefill_node: str, sample_stride: int, ttl_s: float):
        with self._write_lock:
            try:
                self._ensure_write_connected_locked()
                if self._reserve_rpc is None:
                    return None
                raw = self._reserve_rpc(key, prefill_node, sample_stride, ttl_s)
                return raw if type(raw) in (float, int, type(None)) else obtain(raw)
            except Exception:
                self._reset_write_connection_locked()
                raise

    def _cancel_inflight_sampled(self, key, prefill_node: str, sample_stride: int, reserve_ts: float) -> int:
        with self._write_lock:
            try:
                self._ensure_write_connected_locked()
                if self._cancel_rpc is None:
                    return 0
                raw = self._cancel_rpc(key, prefill_node, sample_stride, reserve_ts)
                return int(raw if type(raw) is int else obtain(raw))
            except Exception:
                self._reset_write_connection_locked()
                raise

    def _invalidate_owner(self, prefill_node: str) -> bool:
        with self._write_lock:
            try:
                self._ensure_write_connected_locked()
                if self._invalidate_owner_rpc is None:
                    return False
                raw = self._invalidate_owner_rpc(prefill_node)
                return bool(raw if type(raw) is bool else obtain(raw))
            except Exception:
                self._reset_write_connection_locked()
                raise


def create_prompt_cache_tree_client(config):
    if get_env_start_args().httpserver_workers > 1:
        return RemotePromptCacheTreeClient()
    return LocalPromptCacheTreeClient(config=config)
