"""Process-owned prompt cache tree and its RPyC service."""

import threading
import time

import rpyc
from rpyc.utils.classic import obtain

from lightllm.utils.net_utils import get_pd_master_unix_socket_address
from .cache_aware import CacheAwareConfig
from .prompt_cache_tree import PromptCacheTree


@rpyc.service
class PromptCacheTreeState(rpyc.Service):
    """RPyC service owning the shared prompt cache tree."""

    def __init__(self, background_eviction=False):
        self.lock = threading.Lock()
        self._eviction = threading.Event()
        self.config = CacheAwareConfig()
        self.prompt_cache_tree = PromptCacheTree(
            sample_stride=self.config.sample_stride,
            max_node_count=self.config.max_node_count,
            evict_node_batch=self.config.evict_node_batch,
            max_evict_per_insert=64 if background_eviction else None,
        )

    @rpyc.exposed
    def prefix_match_sampled(self, key, input_char_count, sample_stride):
        key, input_char_count, sample_stride = obtain((key, input_char_count, sample_stride))
        with self.lock:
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
        return tuple(self.prefix_match_sampled(*item) for item in items)

    def _drain_eviction(self):
        while True:
            self._eviction.wait()
            self._eviction.clear()
            while self.prompt_cache_tree.has_pending_eviction():
                self.prompt_cache_tree.drain_eviction(64)
                time.sleep(0)

    @rpyc.exposed
    def insert_sampled(self, key, prefill_node, sample_stride) -> None:
        key, prefill_node, sample_stride = obtain((key, prefill_node, sample_stride))
        with self.lock:
            self.prompt_cache_tree.insert_sampled(key, prefill_node, sample_stride)
            if self.prompt_cache_tree.has_pending_eviction():
                self._eviction.set()


def start_prompt_cache_tree_server(args, pipe_writer):
    from lightllm.utils.graceful_utils import graceful_registry
    from lightllm.utils.process_check import start_parent_check_thread
    from lightllm.utils.envs_utils import get_unique_server_name
    from rpyc.utils.server import ThreadedServer
    import setproctitle

    start_parent_check_thread()
    graceful_registry("start_prompt_cache_tree_server")
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::prompt_cache_tree_server")
    state = PromptCacheTreeState(background_eviction=True)
    threading.Thread(target=state._drain_eviction, name="prompt-tree-evict", daemon=True).start()
    server = ThreadedServer(
        state,
        socket_path=get_pd_master_unix_socket_address("prompt_cache_tree"),
        protocol_config={"allow_pickle": True},
    )
    pipe_writer.send("init ok")
    server.start()
