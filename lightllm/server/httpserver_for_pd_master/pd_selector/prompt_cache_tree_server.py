"""Process-owned prompt cache tree and its RPyC service."""

import gc
import os
import threading
import time

import rpyc
from rpyc.utils.classic import obtain

from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_pd_master_unix_socket_address
from .cache_aware import CacheAwareConfig
from .prompt_cache_tree import PromptCacheTree

DEFAULT_DRAIN_INTERVAL_SECONDS = 0.002
_PRIMITIVE_TYPES = (str, bytes, int, float, bool, type(None))
logger = init_logger(__name__)


def _unwrap_primitive(val):
    return val if type(val) in _PRIMITIVE_TYPES else obtain(val)


@rpyc.service
class PromptCacheTreeState(rpyc.Service):
    """RPyC service owning the shared prompt cache tree."""

    def __init__(self, background_eviction=False):
        self._eviction = threading.Event()
        self.config = CacheAwareConfig()
        self.prompt_cache_tree = PromptCacheTree(
            sample_stride=self.config.sample_stride,
            max_node_count=self.config.max_node_count,
            evict_node_batch=self.config.evict_node_batch,
            max_evict_per_insert=64 if background_eviction else None,
        )
        # Share the tree's single RLock directly instead of nesting two locks per RPC.
        self.lock = self.prompt_cache_tree._lock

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

    @rpyc.exposed
    def prefix_match_sampled(self, key, input_char_count, sample_stride):
        key = _unwrap_primitive(key)
        input_char_count = _unwrap_primitive(input_char_count)
        sample_stride = _unwrap_primitive(sample_stride)
        result = self.prompt_cache_tree.prefix_match_sampled(key, input_char_count, sample_stride)
        # 仅返回基础类型组成的 tuple，使 RPyC 通过 brine 按值传输，避免返回 dataclass Netref。
        return (
            result.prefill_node,
            result.matched_char_count,
            result.input_char_count,
            result.last_insert_time,
        )

    @rpyc.exposed
    def prefix_match_sampled_batch(self, items):
        # Tuple-of-tuples travels by value. Release the lock between lookups.
        if type(items) is not tuple and type(items) is not list:
            items = obtain(items)
        return tuple(self.prefix_match_sampled(*item) for item in items)

    def _drain_eviction(self):
        while True:
            self._eviction.wait()
            self._eviction.clear()
            while self.prompt_cache_tree.has_pending_eviction():
                removed = self.prompt_cache_tree.drain_eviction(64)
                if removed == 0:
                    break
                time.sleep(DEFAULT_DRAIN_INTERVAL_SECONDS)

    @rpyc.exposed
    def insert_sampled(self, key, prefill_node, sample_stride) -> None:
        key = _unwrap_primitive(key)
        prefill_node = _unwrap_primitive(prefill_node)
        sample_stride = _unwrap_primitive(sample_stride)
        self.prompt_cache_tree.insert_sampled(key, prefill_node, sample_stride)
        if self.prompt_cache_tree.has_pending_eviction():
            self._eviction.set()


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
    state = PromptCacheTreeState(background_eviction=True)
    if os.getenv("LIGHTLLM_PD_CACHE_TREE_ENABLE_GC") != "1":
        # PromptCacheTree nodes break parent/children links on eviction and clear();
        # disabling cyclic GC avoids stop-the-world Gen-2 pauses stalling all RPyC workers.
        gc.collect()
        gc.disable()
        logger.info("Disabled cyclic GC in prompt_cache_tree_server to avoid Gen-2 stop-the-world stalls")
    threading.Thread(target=state._drain_eviction, name="prompt-tree-evict", daemon=True).start()
    server = _create_cycle_free_threaded_server(
        state,
        socket_path=get_pd_master_unix_socket_address("prompt_cache_tree"),
        protocol_config={"allow_pickle": True},
    )
    pipe_writer.send("init ok")
    server.start()
