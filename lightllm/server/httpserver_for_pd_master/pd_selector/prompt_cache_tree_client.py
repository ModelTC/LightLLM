"""Worker-side access to the local or shared prompt cache tree."""

import asyncio
import threading
import time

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
logger = init_logger(__name__)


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

    async def reserve_sampled(self, key: str, prefill_node: str, sample_stride: int, ttl_s: float) -> float:
        return self.prompt_cache_tree.reserve_sampled(key, prefill_node, sample_stride, ttl_s)

    async def cancel_inflight_sampled(
        self, key: str, prefill_node: str, sample_stride: int, reserve_ts: float
    ) -> int:
        return self.prompt_cache_tree.cancel_inflight_sampled(key, prefill_node, sample_stride, reserve_ts)


class RemotePromptCacheTreeClient:
    """Share the prompt cache tree between PD master workers through RPyC."""

    def __init__(self):
        self.socket_path = get_pd_master_unix_socket_address("prompt_cache_tree")
        self.lock = threading.Lock()
        self.async_lock = asyncio.Lock()
        self.connection = None
        self._prefix_match_rpc = None
        self._insert_rpc = None
        self._reserve_rpc = None
        self._cancel_rpc = None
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
            prefix_match_rpc = conn.root.prefix_match_sampled
            insert_rpc = conn.root.insert_sampled
            reserve_rpc = getattr(conn.root, "reserve_sampled", None)
            cancel_rpc = getattr(conn.root, "cancel_inflight_sampled", None)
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
        self._insert_rpc = insert_rpc
        self._reserve_rpc = reserve_rpc
        self._cancel_rpc = cancel_rpc
        self._next_reconnect_time = 0.0

    def _ensure_connected_locked(self) -> None:
        if self.connection is not None:
            return
        now = time.monotonic()
        if now < self._next_reconnect_time:
            raise ConnectionError("Shared prompt cache tree reconnect backoff active")
        self._connect_locked()

    def _reset_connection_locked(self) -> None:
        conn = self.connection
        self.connection = None
        self._prefix_match_rpc = None
        self._insert_rpc = None
        self._reserve_rpc = None
        self._cancel_rpc = None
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
        return await self._run_rpc(
            "prefix_match_sampled",
            self._prefix_match_sampled,
            fallback,
            key,
            input_char_count,
            sample_stride,
        )

    async def insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        await self._run_rpc(
            "insert_sampled",
            self._insert_sampled,
            None,
            key,
            prefill_node,
            sample_stride,
        )

    async def reserve_sampled(
        self, key: str, prefill_node: str, sample_stride: int, ttl_s: float
    ):
        return await self._run_rpc(
            "reserve_sampled",
            self._reserve_sampled,
            None,
            key,
            prefill_node,
            sample_stride,
            ttl_s,
        )

    async def cancel_inflight_sampled(
        self, key: str, prefill_node: str, sample_stride: int, reserve_ts: float
    ) -> int:
        return await self._run_rpc(
            "cancel_inflight_sampled",
            self._cancel_inflight_sampled,
            0,
            key,
            prefill_node,
            sample_stride,
            reserve_ts,
        )

    async def _run_rpc(self, op_name, operation, fallback, *args):
        async def run_serialized():
            async with self.async_lock:
                try:
                    return await asyncio.to_thread(operation, *args)
                except Exception:
                    with self.lock:
                        self._reset_connection_locked()
                    raise

        try:
            # 树查询和写入共用一个连接；等待锁和 RPC 执行期间均延后传播取消。
            return await await_cancellation_safe(run_serialized())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Prompt cache tree 仅提供选点亲和提示：瞬时超时或断连时绝不终止在线 worker，
            # 连接已在持锁区重置，这里仅限频告警并降级返回（未命中 / 跳过本次 hint 写入），后续自动重连。
            self._log_rpc_error_rate_limited(op_name, exc)
            return fallback

    def _prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        with self.lock:
            try:
                self._ensure_connected_locked()
                result = obtain(self._prefix_match_rpc(key, input_char_count, sample_stride))
            except Exception:
                self._reset_connection_locked()
                raise
        prefill_node, matched_char_count, input_char_count, last_insert_time = result
        return PromptCacheMatchResult(
            prefill_node=prefill_node,
            matched_char_count=matched_char_count,
            input_char_count=input_char_count,
            last_insert_time=last_insert_time,
        )

    def _insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        with self.lock:
            try:
                self._ensure_connected_locked()
                self._insert_rpc(key, prefill_node, sample_stride)
            except Exception:
                self._reset_connection_locked()
                raise

    def _reserve_sampled(self, key: str, prefill_node: str, sample_stride: int, ttl_s: float):
        with self.lock:
            try:
                self._ensure_connected_locked()
                if self._reserve_rpc is None:
                    return None
                return obtain(self._reserve_rpc(key, prefill_node, sample_stride, ttl_s))
            except Exception:
                self._reset_connection_locked()
                raise

    def _cancel_inflight_sampled(self, key: str, prefill_node: str, sample_stride: int, reserve_ts: float) -> int:
        with self.lock:
            try:
                self._ensure_connected_locked()
                if self._cancel_rpc is None:
                    return 0
                return int(obtain(self._cancel_rpc(key, prefill_node, sample_stride, reserve_ts)))
            except Exception:
                self._reset_connection_locked()
                raise


def create_prompt_cache_tree_client(config):
    if get_env_start_args().httpserver_workers > 1:
        return RemotePromptCacheTreeClient()
    return LocalPromptCacheTreeClient(config=config)
