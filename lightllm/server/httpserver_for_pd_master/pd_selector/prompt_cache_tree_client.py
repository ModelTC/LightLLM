"""Worker-side access to the local or shared prompt cache tree."""

import asyncio
import os
import signal
import threading

from rpyc.utils.classic import obtain
from rpyc.utils.factory import unix_connect

from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_pd_master_unix_socket_address
from ..async_utils import await_cancellation_safe
from .prompt_cache_tree import PromptCacheMatchResult, PromptCacheTree

RPC_TIMEOUT_SECONDS = 5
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


class RemotePromptCacheTreeClient:
    """Share the prompt cache tree between PD master workers through RPyC."""

    def __init__(self):
        self.socket_path = get_pd_master_unix_socket_address("prompt_cache_tree")
        self.lock = threading.Lock()
        self.async_lock = asyncio.Lock()
        self.write_lock = threading.Lock()
        self.write_async_lock = asyncio.Lock()
        self.connection = self._connect()
        try:
            self.write_connection = self._connect()
        except BaseException:
            self.connection.close()
            raise

    def _connect(self):
        return unix_connect(
            self.socket_path,
            config={
                "sync_request_timeout": RPC_TIMEOUT_SECONDS,
                "allow_pickle": True,
            },
        )

    async def prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        return await self._run_rpc(
            self.async_lock,
            self._prefix_match_sampled,
            key,
            input_char_count,
            sample_stride,
        )

    async def insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        await self._run_rpc(
            self.write_async_lock,
            self._insert_sampled,
            key,
            prefill_node,
            sample_stride,
        )

    async def _run_rpc(self, channel_lock, operation, *args):
        async def run_serialized():
            async with channel_lock:
                return await asyncio.to_thread(operation, *args)

        try:
            # 读写各自使用独立的串行连接，等待锁和 RPC 执行期间均延后传播取消。
            return await await_cancellation_safe(run_serialized())
        except asyncio.CancelledError:
            raise
        except BaseException:
            # Prompt Cache 是多 worker 共享选点状态，连接异常后不能退化为各进程私有状态。
            logger.exception("Shared prompt cache tree RPC failed; terminating worker")
            os.kill(os.getpid(), signal.SIGTERM)
            raise

    def _prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int) -> PromptCacheMatchResult:
        with self.lock:
            result = obtain(self.connection.root.prefix_match_sampled(key, input_char_count, sample_stride))
        prefill_node, matched_char_count, input_char_count, last_insert_time = result
        return PromptCacheMatchResult(
            prefill_node=prefill_node,
            matched_char_count=matched_char_count,
            input_char_count=input_char_count,
            last_insert_time=last_insert_time,
        )

    def _insert_sampled(self, key: str, prefill_node: str, sample_stride: int) -> None:
        with self.write_lock:
            obtain(self.write_connection.root.insert_sampled(key, prefill_node, sample_stride))


def create_prompt_cache_tree_client(config):
    if get_env_start_args().httpserver_workers > 1:
        return RemotePromptCacheTreeClient()
    return LocalPromptCacheTreeClient(config=config)
