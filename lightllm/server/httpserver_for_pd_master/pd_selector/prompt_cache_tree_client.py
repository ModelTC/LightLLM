"""Worker-side access to the local or shared prompt cache tree."""

import asyncio
from collections import deque
import threading
import time

from rpyc.utils.classic import obtain
from rpyc.utils.factory import unix_connect

from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_pd_master_unix_socket_address
from ..async_utils import await_cancellation_safe
from .prompt_cache_tree import PromptCacheMatchResult, PromptCacheTree

RPC_TIMEOUT_SECONDS = 150
RECONNECT_COOLDOWN_SECONDS = 1.0
ERROR_LOG_INTERVAL_SECONDS = 30.0
logger = init_logger(__name__)


def _cache_miss(input_char_count: int) -> PromptCacheMatchResult:
    return PromptCacheMatchResult(
        prefill_node=None,
        matched_char_count=0,
        input_char_count=input_char_count,
        last_insert_time=None,
    )


class LocalPromptCacheTreeClient:
    """Adapt the worker-local prompt cache tree to the async client interface."""

    def __init__(self, config):
        self.prompt_cache_tree = PromptCacheTree(
            sample_stride=config.sample_stride,
            max_node_count=config.max_node_count,
            evict_node_batch=config.evict_node_batch,
        )

    async def prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        return self.prompt_cache_tree.prefix_match_sampled(key, input_char_count, sample_stride)

    async def insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        self.prompt_cache_tree.insert_sampled(key, prefill_node, sample_stride)


class RemotePromptCacheTreeClient:
    """Share the prompt cache tree between PD master workers through RPyC."""

    def __init__(self):
        self.socket_path = get_pd_master_unix_socket_address("prompt_cache_tree")
        self.lock = threading.Lock()
        self.async_lock = asyncio.Lock()
        self.write_lock = threading.Lock()
        self.write_async_lock = asyncio.Lock()
        self._reads = deque()
        self._reader = None
        self._writes = deque()
        self._writer = None
        self.connection = None
        self._prefix_match_rpc = None
        self._prefix_match_batch_rpc = None
        self._next_reconnect_time = 0.0
        self.write_connection = None
        self._insert_rpc = None
        self._write_next_reconnect_time = 0.0
        self._write_failures = 0
        self._log_lock = threading.Lock()
        self._last_error_log_time = 0.0
        self._suppressed_error_count = 0
        self._connect_read_locked()
        try:
            self._connect_write_locked()
        except BaseException:
            self._close_connection(self.connection)
            self.connection = None
            self._prefix_match_rpc = None
            self._prefix_match_batch_rpc = None
            raise

    @staticmethod
    def _close_connection(conn) -> None:
        if conn is None:
            return
        try:
            conn.close()
        except Exception:
            pass

    def _connect(self):
        return unix_connect(
            self.socket_path,
            config={
                "sync_request_timeout": RPC_TIMEOUT_SECONDS,
                "allow_pickle": True,
            },
        )

    def _connect_read_locked(self) -> None:
        conn = None
        try:
            conn = self._connect()
            prefix_match_rpc = conn.root.prefix_match_sampled
            prefix_match_batch_rpc = getattr(conn.root, "prefix_match_sampled_batch", None)
        except BaseException:
            self._close_connection(conn)
            self._next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
            raise
        self.connection = conn
        self._prefix_match_rpc = prefix_match_rpc
        self._prefix_match_batch_rpc = prefix_match_batch_rpc
        self._next_reconnect_time = 0.0

    def _connect_write_locked(self) -> None:
        conn = None
        try:
            conn = self._connect()
            insert_rpc = conn.root.insert_sampled
        except BaseException:
            self._close_connection(conn)
            self._write_next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
            raise
        self.write_connection = conn
        self._insert_rpc = insert_rpc
        self._write_next_reconnect_time = 0.0

    def _ensure_read_connected_locked(self) -> None:
        if self.connection is not None and self._prefix_match_rpc is not None:
            return
        if time.monotonic() < self._next_reconnect_time:
            raise ConnectionError("Shared prompt cache tree read channel in reconnect cooldown")
        self._connect_read_locked()

    def _ensure_write_connected_locked(self) -> None:
        if self.write_connection is not None and self._insert_rpc is not None:
            return
        if time.monotonic() < self._write_next_reconnect_time:
            raise ConnectionError("Shared prompt cache tree write channel in reconnect cooldown")
        self._connect_write_locked()

    def _reset_read_connection_locked(self) -> None:
        conn = self.connection
        self.connection = None
        self._prefix_match_rpc = None
        self._prefix_match_batch_rpc = None
        self._next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
        self._close_connection(conn)

    def _reset_write_connection_locked(self) -> None:
        conn = self.write_connection
        self.write_connection = None
        self._insert_rpc = None
        self._write_next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
        self._close_connection(conn)

    def _log_rpc_error_rate_limited(self, op_name: str, exc: Exception) -> None:
        now = time.monotonic()
        with self._log_lock:
            if self._last_error_log_time != 0.0 and now - self._last_error_log_time < ERROR_LOG_INTERVAL_SECONDS:
                self._suppressed_error_count += 1
                return
            suppressed = self._suppressed_error_count
            self._suppressed_error_count = 0
            self._last_error_log_time = now
        suffix = f" ({suppressed} similar errors suppressed)" if suppressed else ""
        logger.warning(
            "Shared prompt cache tree %s RPC failed; degrading gracefully without terminating worker: %s%s",
            op_name,
            exc,
            suffix,
        )

    async def prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        future = asyncio.get_running_loop().create_future()
        self._reads.append((future, (key, input_char_count, sample_stride)))
        if self._reader is None or self._reader.done():
            self._reader = asyncio.create_task(self._drain_reads())
        return await future

    async def _drain_reads(self):
        # Coalesce only already queued lookups. Never wait to fill a batch.
        while self._reads:
            group = [self._reads.popleft() for _ in range(min(64, len(self._reads)))]
            active = [(f, args) for f, args in group if not f.done()]
            if not active:
                continue
            try:
                if len(active) == 1:
                    rows = [await self._run_rpc(self.async_lock, self._prefix_match_sampled, *active[0][1])]
                else:
                    rows = await self._run_rpc(self.async_lock, self._read_batch, tuple(args for _, args in active))
            except asyncio.CancelledError:
                for future, _ in active + list(self._reads):
                    if not future.done():
                        future.cancel()
                self._reads.clear()
                raise
            except Exception as exc:
                self._log_rpc_error_rate_limited("prefix_match_sampled", exc)
                for future, (_, input_char_count, _) in active + list(self._reads):
                    if not future.done():
                        future.set_result(_cache_miss(input_char_count))
                self._reads.clear()
                return
            for (future, _), row in zip(active, rows):
                if not future.done():
                    future.set_result(row)

    def _read_batch(self, items):
        with self.lock:
            try:
                self._ensure_read_connected_locked()
                if self._prefix_match_batch_rpc is not None:
                    rows = obtain(self._prefix_match_batch_rpc(items))
                else:
                    rows = tuple(obtain(self._prefix_match_rpc(*item)) for item in items)
                if len(rows) != len(items):
                    raise RuntimeError("Incomplete prefix-match batch")
            except Exception:
                self._reset_read_connection_locked()
                raise
        return [PromptCacheMatchResult(*row) for row in rows]

    def enqueue_hint(self, key, prefill_node, sample_stride):
        # Retain only the sampled key. Overload may discard an old routing hint,
        # never a generation result or a KV transfer acknowledgement.
        if len(self._writes) >= 512:
            self._writes.popleft()
            logger.warning("Prompt cache hint queue full, dropped oldest hint")
        self._writes.append((key, prefill_node, sample_stride))
        if self._writer is None or self._writer.done():
            self._writer = asyncio.create_task(self._drain_writes())

    async def _drain_writes(self):
        while self._writes:
            failures_before = self._write_failures
            await self.insert_sampled(*self._writes.popleft())
            if self._write_failures != failures_before:
                self._writes.clear()
                return

    async def insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        try:
            await self._run_rpc(
                self.write_async_lock,
                self._insert_sampled,
                key,
                prefill_node,
                sample_stride,
            )
        except Exception as exc:
            self._write_failures += 1
            self._log_rpc_error_rate_limited("insert_sampled", exc)

    async def _run_rpc(self, channel_lock, operation, *args):
        async def run_serialized():
            async with channel_lock:
                return await asyncio.to_thread(operation, *args)

        # 读写各自使用独立的串行连接，等待锁和 RPC 执行期间均延后传播取消。
        return await await_cancellation_safe(run_serialized())

    def _prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        with self.lock:
            try:
                self._ensure_read_connected_locked()
                result = obtain(self._prefix_match_rpc(key, input_char_count, sample_stride))
            except Exception:
                self._reset_read_connection_locked()
                raise
        prefill_node, matched_char_count, input_char_count, last_insert_time = result
        return PromptCacheMatchResult(
            prefill_node=prefill_node,
            matched_char_count=matched_char_count,
            input_char_count=input_char_count,
            last_insert_time=last_insert_time,
        )

    def _insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        with self.write_lock:
            try:
                self._ensure_write_connected_locked()
                obtain(self._insert_rpc(key, prefill_node, sample_stride))
            except Exception:
                self._reset_write_connection_locked()
                raise


def create_prompt_cache_tree_client(config):
    if get_env_start_args().httpserver_workers > 1:
        return RemotePromptCacheTreeClient()
    return LocalPromptCacheTreeClient(config=config)
