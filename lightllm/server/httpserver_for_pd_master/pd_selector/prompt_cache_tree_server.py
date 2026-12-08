"""Process-owned prompt cache tree and its RPyC service."""

import gc
import os
import threading

import rpyc
from rpyc.utils.classic import obtain

from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_pd_master_unix_socket_address
from .cache_aware import build_cache_aware_config_from_env
from .prompt_cache_tree import PromptCacheTree

DEFAULT_MAX_EVICT_PER_INSERT = 2048
logger = init_logger(__name__)


def _resolve_max_evict_per_insert() -> int:
    raw = os.getenv("LIGHTLLM_PD_CACHE_TREE_MAX_EVICT_PER_INSERT", "").strip()
    if not raw:
        return DEFAULT_MAX_EVICT_PER_INSERT
    value = int(raw)
    if value < 1:
        raise ValueError(f"LIGHTLLM_PD_CACHE_TREE_MAX_EVICT_PER_INSERT must be >= 1, got {raw!r}")
    return value


@rpyc.service
class PromptCacheTreeState(rpyc.Service):
    """RPyC service owning the shared prompt cache tree."""

    def __init__(self):
        self.lock = threading.Lock()
        self.config = build_cache_aware_config_from_env()
        self.prompt_cache_tree = PromptCacheTree(
            sample_stride=self.config.sample_stride,
            max_node_count=self.config.max_node_count,
            evict_node_batch=self.config.evict_node_batch,
            max_evict_per_insert=_resolve_max_evict_per_insert(),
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
    def insert_sampled(self, key, prefill_node, sample_stride) -> None:
        key, prefill_node, sample_stride = obtain((key, prefill_node, sample_stride))
        with self.lock:
            self.prompt_cache_tree.insert_sampled(key, prefill_node, sample_stride)

    @rpyc.exposed
    def reserve_sampled(self, key, prefill_node, sample_stride, ttl_s) -> float:
        key, prefill_node, sample_stride, ttl_s = obtain((key, prefill_node, sample_stride, ttl_s))
        with self.lock:
            return float(self.prompt_cache_tree.reserve_sampled(key, prefill_node, sample_stride, ttl_s))

    @rpyc.exposed
    def cancel_inflight_sampled(self, key, prefill_node, sample_stride, reserve_ts) -> int:
        key, prefill_node, sample_stride, reserve_ts = obtain((key, prefill_node, sample_stride, reserve_ts))
        with self.lock:
            return int(self.prompt_cache_tree.cancel_inflight_sampled(key, prefill_node, sample_stride, reserve_ts))


def start_prompt_cache_tree_server(args, pipe_writer):
    from lightllm.utils.graceful_utils import graceful_registry
    from lightllm.utils.process_check import start_parent_check_thread
    from lightllm.utils.envs_utils import get_unique_server_name
    from rpyc.utils.server import ThreadedServer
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
    server = ThreadedServer(
        state,
        socket_path=get_pd_master_unix_socket_address("prompt_cache_tree"),
        protocol_config={"allow_pickle": True},
    )
    pipe_writer.send("init ok")
    server.start()
