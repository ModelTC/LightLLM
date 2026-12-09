"""Process-owned prompt cache tree and its RPyC service."""

import gc
import math
import os
import threading
import weakref

import rpyc
from rpyc.utils.classic import obtain

from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_pd_master_unix_socket_address
from .cache_aware import build_cache_aware_config_from_env
from .prompt_cache_tree import PromptCacheTree

DEFAULT_MAX_EVICT_PER_INSERT = 64
DEFAULT_DRAIN_SLICE = 64
DEFAULT_DRAIN_INTERVAL_MS = 2.0
logger = init_logger(__name__)

_PRIMITIVE_TYPES = (str, bytes, int, float, bool, type(None))


def _unwrap_primitive(val):
    return val if type(val) in _PRIMITIVE_TYPES else obtain(val)


def _resolve_max_evict_per_insert() -> int:
    raw = os.getenv("LIGHTLLM_PD_CACHE_TREE_MAX_EVICT_PER_INSERT", "").strip()
    if not raw:
        return DEFAULT_MAX_EVICT_PER_INSERT
    value = int(raw)
    if value < 1:
        raise ValueError(f"LIGHTLLM_PD_CACHE_TREE_MAX_EVICT_PER_INSERT must be >= 1, got {raw!r}")
    return value


def _resolve_drain_slice() -> int:
    raw = os.getenv("LIGHTLLM_PD_CACHE_TREE_DRAIN_SLICE", "").strip()
    if not raw:
        return DEFAULT_DRAIN_SLICE
    value = int(raw)
    if value < 1:
        raise ValueError(f"LIGHTLLM_PD_CACHE_TREE_DRAIN_SLICE must be >= 1, got {raw!r}")
    return value


def _resolve_drain_interval_seconds() -> float:
    raw = os.getenv("LIGHTLLM_PD_CACHE_TREE_DRAIN_INTERVAL_MS", "").strip()
    if not raw:
        return DEFAULT_DRAIN_INTERVAL_MS / 1000.0
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"LIGHTLLM_PD_CACHE_TREE_DRAIN_INTERVAL_MS must be finite and >= 0, got {raw!r}")
    return value / 1000.0


def _background_drain_worker(
    tree_ref: weakref.ReferenceType,
    stop_event: threading.Event,
    evict_event: threading.Event,
    drain_slice: int,
    drain_interval_s: float,
) -> None:
    """Standalone daemon drain loop holding only a weakref so PromptCacheTreeState can be GC'd."""
    while not stop_event.is_set():
        evict_event.wait(timeout=0.5)
        evict_event.clear()
        while not stop_event.is_set():
            tree = tree_ref()
            if tree is None:
                return
            if not tree.has_pending_eviction():
                tree = None
                break
            removed = tree.drain_eviction(max_nodes=drain_slice)
            over_emergency = tree.max_node_count > 0 and tree._node_count > int(tree.max_node_count * 1.1)
            still_pending = tree.has_pending_eviction()
            tree = None
            if removed == 0 or not still_pending:
                break
            sleep_s = min(drain_interval_s, 0.0002) if over_emergency else drain_interval_s
            if sleep_s > 0.0:
                stop_event.wait(timeout=sleep_s)


def _stop_drain_thread(stop_event: threading.Event, evict_event: threading.Event, thread: threading.Thread) -> None:
    stop_event.set()
    evict_event.set()
    if thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=2.0)


@rpyc.service
class PromptCacheTreeState(rpyc.Service):
    """RPyC service owning the shared prompt cache tree."""

    def __init__(self, *, start_drain_thread: bool = True):
        self.config = build_cache_aware_config_from_env()
        self.prompt_cache_tree = PromptCacheTree(
            sample_stride=self.config.sample_stride,
            max_node_count=self.config.max_node_count,
            evict_node_batch=self.config.evict_node_batch,
            max_evict_per_insert=_resolve_max_evict_per_insert(),
        )
        # Share the tree's single RLock directly instead of nesting two locks per RPC.
        self.lock = self.prompt_cache_tree._lock
        self._drain_slice = _resolve_drain_slice()
        self._drain_interval_s = _resolve_drain_interval_seconds()
        self._stop_event = threading.Event()
        self._evict_event = threading.Event()
        self._drain_thread: threading.Thread | None = None
        self._finalizer = None
        if start_drain_thread:
            tree_ref = weakref.ref(self.prompt_cache_tree)
            self._drain_thread = threading.Thread(
                target=_background_drain_worker,
                args=(tree_ref, self._stop_event, self._evict_event, self._drain_slice, self._drain_interval_s),
                name="prompt_cache_tree_evict_drain",
                daemon=True,
            )
            self._drain_thread.start()
            self._finalizer = weakref.finalize(
                self,
                _stop_drain_thread,
                self._stop_event,
                self._evict_event,
                self._drain_thread,
            )

    def _maybe_schedule_drain(self) -> None:
        if self.prompt_cache_tree.has_pending_eviction():
            self._evict_event.set()

    def on_disconnect(self, conn) -> None:
        # RPyC Connection._HANDLERS holds bound methods referencing conn, creating a reference
        # cycle that leaks when cyclic GC is disabled. Clear dict contents without deleting
        # the attribute so RPyC's own Connection._cleanup() remains safe.
        if conn is None:
            return
        for attr in ("_HANDLERS", "_request_callbacks", "_local_objects", "_proxy_cache"):
            obj = getattr(conn, attr, None)
            if isinstance(obj, dict):
                obj.clear()

    def close(self) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        if self._drain_thread is not None:
            _stop_drain_thread(self._stop_event, self._evict_event, self._drain_thread)

    @rpyc.exposed
    def prefix_match_sampled(self, key, input_char_count, sample_stride):
        key = _unwrap_primitive(key)
        input_char_count = _unwrap_primitive(input_char_count)
        sample_stride = _unwrap_primitive(sample_stride)
        result = self.prompt_cache_tree.prefix_match_sampled(key, input_char_count, sample_stride)
        # Preserve exact 4-tuple wire contract for backwards compatibility with older RPyC clients.
        return (
            result.prefill_node,
            result.matched_char_count,
            result.input_char_count,
            result.last_insert_time,
        )

    @rpyc.exposed
    def prefix_match_sampled_multi(self, key, input_char_count, sample_stride):
        key = _unwrap_primitive(key)
        input_char_count = _unwrap_primitive(input_char_count)
        sample_stride = _unwrap_primitive(sample_stride)
        result = self.prompt_cache_tree.prefix_match_sampled(key, input_char_count, sample_stride)
        # Versioned 5-tuple endpoint carrying multi-owner candidates for new RPyC clients.
        return (
            result.prefill_node,
            result.matched_char_count,
            result.input_char_count,
            result.last_insert_time,
            result.candidate_matches,
        )

    @rpyc.exposed
    def prefix_match_sampled_batch(self, items):
        """Batch multiple prefix_match_sampled queries in a single RPyC round-trip.

        Unwraps arguments outside the tree lock and lets each tree lookup acquire
        its own lock so large batches cannot starve concurrent writers or evictions.
        Per-item validation errors degrade to a miss tuple without breaking peer hits.
        """
        if type(items) is not tuple and type(items) is not list:
            items = obtain(items)
        unwrapped = []
        for item in items:
            try:
                key, input_char_count, sample_stride = item
                unwrapped.append(
                    (
                        _unwrap_primitive(key),
                        _unwrap_primitive(input_char_count),
                        _unwrap_primitive(sample_stride),
                    )
                )
            except (ValueError, TypeError):
                unwrapped.append(None)
        tree = self.prompt_cache_tree
        results = []
        for entry in unwrapped:
            if entry is None:
                results.append((None, 0, 0, None, ()))
                continue
            key, input_char_count, sample_stride = entry
            try:
                result = tree.prefix_match_sampled(key, input_char_count, sample_stride)
            except (ValueError, TypeError, AssertionError):
                safe_chars = input_char_count if isinstance(input_char_count, int) and input_char_count >= 0 else 0
                results.append((None, 0, safe_chars, None, ()))
                continue
            results.append(
                (
                    result.prefill_node,
                    result.matched_char_count,
                    result.input_char_count,
                    result.last_insert_time,
                    result.candidate_matches,
                )
            )
        return tuple(results)

    @rpyc.exposed
    def insert_sampled(self, key, prefill_node, sample_stride) -> None:
        key = _unwrap_primitive(key)
        prefill_node = _unwrap_primitive(prefill_node)
        sample_stride = _unwrap_primitive(sample_stride)
        self.prompt_cache_tree.insert_sampled(key, prefill_node, sample_stride)
        self._maybe_schedule_drain()

    @rpyc.exposed
    def reserve_sampled(self, key, prefill_node, sample_stride, ttl_s) -> float:
        key = _unwrap_primitive(key)
        prefill_node = _unwrap_primitive(prefill_node)
        sample_stride = _unwrap_primitive(sample_stride)
        ttl_s = _unwrap_primitive(ttl_s)
        token = float(self.prompt_cache_tree.reserve_sampled(key, prefill_node, sample_stride, ttl_s))
        self._maybe_schedule_drain()
        return token

    @rpyc.exposed
    def cancel_inflight_sampled(self, key, prefill_node, sample_stride, reserve_ts) -> int:
        key = _unwrap_primitive(key)
        prefill_node = _unwrap_primitive(prefill_node)
        sample_stride = _unwrap_primitive(sample_stride)
        reserve_ts = _unwrap_primitive(reserve_ts)
        return int(self.prompt_cache_tree.cancel_inflight_sampled(key, prefill_node, sample_stride, reserve_ts))

    @rpyc.exposed
    def invalidate_owner(self, prefill_node) -> bool:
        prefill_node = _unwrap_primitive(prefill_node)
        changed = bool(self.prompt_cache_tree.invalidate_owner(prefill_node))
        self._maybe_schedule_drain()
        return changed


def _create_cycle_free_threaded_server(service, **kwargs):
    from rpyc.utils.server import ThreadedServer

    class _CycleFreeThreadedServer(ThreadedServer):
        """ThreadedServer that breaks RPyC Connection cycles and reclaims Gen-0 frames on disconnect."""

        def _handle_connection(self, conn):
            try:
                super()._handle_connection(conn)
            finally:
                handlers = getattr(conn, "_HANDLERS", None)
                if isinstance(handlers, dict):
                    handlers.clear()
                conn = None

        def _authenticate_and_serve_client(self, sock):
            try:
                super()._authenticate_and_serve_client(sock)
            finally:
                # Reclaim only Gen-0 disconnect traceback frame cycles (<0.1ms) without scanning Gen-2 trie nodes.
                gc.collect(0)

    return _CycleFreeThreadedServer(service, **kwargs)


def start_prompt_cache_tree_server(args, pipe_writer):
    from lightllm.utils.graceful_utils import graceful_registry
    from lightllm.utils.process_check import start_parent_check_thread
    from lightllm.utils.envs_utils import get_unique_server_name
    import setproctitle

    start_parent_check_thread()
    graceful_registry("start_prompt_cache_tree_server")
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::prompt_cache_tree_server")
    state = PromptCacheTreeState()
    if os.getenv("LIGHTLLM_PD_CACHE_TREE_ENABLE_GC") != "1":
        # PromptCacheTree 节点含 parent/children 引用，在 24M 节点规模下一次 Gen-2 循环 GC
        # 会停顿 10-20s 触发全员 RPyC 超时。驱逐与 clear() 已显式断开双向引用，关闭自动循环 GC
        # 仅依赖引用计数即时回收，消除停顿且不泄漏内存。
        gc.collect()
        gc.disable()
        logger.info("Disabled cyclic GC in prompt_cache_tree_server to avoid Gen-2 stop-the-world stalls")
    server = _create_cycle_free_threaded_server(
        state,
        socket_path=get_pd_master_unix_socket_address("prompt_cache_tree"),
        protocol_config={"allow_pickle": True},
    )
    pipe_writer.send("init ok")
    try:
        server.start()
    finally:
        state.close()
