import asyncio
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Union, List, Tuple, Optional

from lightllm.server.pd_io_struct import PD_Client_Obj
from lightllm.server.core.objs import SamplingParams
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger
from .prompt_cache_tree import sample_prompt_key


logger = init_logger(__name__)


@dataclass(slots=True)
class PDSelectionExtraInfo:
    """PD 节点调度的附加返回信息。"""

    estimated_cache_hit_rate: float = 0.0
    cache_last_insert_time: Optional[float] = None
    effective_prefill_load_chars: Optional[int] = None
    is_long_prefill: bool = False
    cache_rpc_ms: float = 0.0


class PDSelector:
    def __init__(self, pd_manager):
        from .pd_node_stats_client import create_pd_node_stats_client

        self.prefill_nodes: List[PD_Client_Obj] = []
        self.decode_nodes: List[PD_Client_Obj] = []
        self.pd_manager = pd_manager
        self.pd_node_stats = create_pd_node_stats_client()
        # 只有依赖共享在途统计的策略需要覆盖“读取、选点、预占”全过程。
        # 其他策略使用异步空上下文，避免无意义地串行化请求。
        self.selection_lock = nullcontext()
        self.decode_selection_lock = nullcontext()

    def update_nodes(self, prefill_nodes, decode_nodes):
        self.prefill_nodes = [n for n in prefill_nodes if not getattr(n, "draining", False)]
        self.decode_nodes = [n for n in decode_nodes if not getattr(n, "draining", False)]

    def _check_available_nodes(self):
        if not self.prefill_nodes or not self.decode_nodes:
            raise ServerBusyError("No available prefill or decode nodes")

    def _check_available_decode_nodes(self):
        if not self.decode_nodes:
            raise ServerBusyError("No available decode nodes")

    def tracks_decode_load(self) -> bool:
        return False

    async def prefetch_prompt_cache(self, prompt: Union[str, List[int]]):
        return None

    async def select_p_d_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
        prefetched_cache=None,
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        raise NotImplementedError("Subclass must implement this method")

    async def select_decode_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
    ) -> PD_Client_Obj:
        if self.tracks_decode_load():
            _, d_node, _ = await self.select_p_d_node(
                prompt, sampling_params, multimodal_params, input_token_num=input_token_num
            )
        else:
            _, d_node, _ = await self.select_p_d_node(prompt, sampling_params, multimodal_params)
        return d_node

    def record_prompt_cache_hit_rate(self, cache_hit_rate: float) -> None:
        """记录推理侧返回的 prompt cache 命中率；非 cache-aware 策略无需处理。"""
        return

    async def insert_prompt_cache(self, prompt: str, p_node: PD_Client_Obj) -> None:
        """记录成功进入推理的 prompt；非 cache-aware 策略无需处理。"""
        return

    async def reserve_prompt_cache(
        self, prompt: str, p_node: PD_Client_Obj, ttl_s: float = 45.0
    ) -> Optional[float]:
        """派发时预占在途 prompt 前缀；非 cache-aware 策略无需处理。"""
        return None

    async def cancel_inflight_prompt_cache(
        self, prompt: str, p_node: PD_Client_Obj, reserve_token: float
    ) -> None:
        """取消未提交的在途前缀预占；非 cache-aware 策略无需处理。"""
        return

    def reserve_local_inflight_cache(
        self, prompt: str, p_node: PD_Client_Obj, ttl_s: float = 45.0
    ) -> Optional[float]:
        """Synchronously record an in-flight prefix reservation in this worker's local fast table."""
        return None

    def cancel_local_inflight_cache(
        self, prompt: str, p_node: PD_Client_Obj, reserve_token: Optional[float]
    ) -> None:
        """Synchronously clear a worker-local in-flight prefix reservation."""
        return

    def invalidate_prefill_node(self, prefill_node: str) -> None:
        """Epoch-invalidate cached prefix ownership for a disconnected/restarted P-node."""
        return

class RandomSelector(PDSelector):
    """随机选择器"""

    async def select_p_d_node(
        self, prompt: Union[str, List[int]], sampling_params: SamplingParams, multimodal_params: MultimodalParams
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        p_node = random.choice(self.prefill_nodes)
        d_node = random.choice(self.decode_nodes)
        return p_node, d_node, PDSelectionExtraInfo()

    async def select_decode_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
    ) -> PD_Client_Obj:
        self._check_available_decode_nodes()
        return random.choice(self.decode_nodes)


class RoundRobinSelector(PDSelector):
    """轮询选择器"""

    def __init__(self, pd_manager):
        super().__init__(pd_manager)
        self.prefill_node_index: int = 0
        self.decode_node_index: int = 0

    async def select_p_d_node(
        self, prompt: Union[str, List[int]], sampling_params: SamplingParams, multimodal_params: MultimodalParams
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        self.prefill_node_index = self.prefill_node_index % len(self.prefill_nodes)
        self.decode_node_index = self.decode_node_index % len(self.decode_nodes)
        p_node = self.prefill_nodes[self.prefill_node_index]
        d_node = self.decode_nodes[self.decode_node_index]
        self.prefill_node_index += 1
        self.decode_node_index += 1
        return p_node, d_node, PDSelectionExtraInfo()

    async def select_decode_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
    ) -> PD_Client_Obj:
        self._check_available_decode_nodes()
        self.decode_node_index = self.decode_node_index % len(self.decode_nodes)
        d_node = self.decode_nodes[self.decode_node_index]
        self.decode_node_index += 1
        return d_node


class AdaptiveLoadSelector(PDSelector):
    """基于负载使用情况的选择器"""

    async def select_p_d_node(
        self, prompt: Union[str, List[int]], sampling_params: SamplingParams, multimodal_params: MultimodalParams
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        p_node = self._importance_sampling(self.prefill_nodes)
        d_node = self._importance_sampling(self.decode_nodes)

        return p_node, d_node, PDSelectionExtraInfo()

    async def select_decode_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
    ) -> PD_Client_Obj:
        self._check_available_decode_nodes()
        return self._importance_sampling(self.decode_nodes)

    def _importance_sampling(self, nodes: List[PD_Client_Obj]):
        return random.choices(nodes, weights=[max(1.0 - e.run_status.total_token_usage_rate, 0.02) for e in nodes])[0]


class LoadBalancedCacheAwareSelector(AdaptiveLoadSelector):
    """Cache-aware prefill 选点：按抽稀后的 prompt 前缀匹配 + 负载均衡。"""

    accepts_input_token_num: bool = True

    def __init__(self, pd_manager):
        from .prompt_cache_tree_client import create_prompt_cache_tree_client
        from .cache_aware import CacheAwarePolicy, build_cache_aware_config_from_env
        from .decode_balancer import build_decode_balancer_from_env

        super().__init__(pd_manager)
        self.selection_lock = asyncio.Lock()
        config = build_cache_aware_config_from_env()
        self.policy = CacheAwarePolicy(
            prompt_cache_tree=create_prompt_cache_tree_client(config=config),
            config=config,
        )
        self.decode_balancer = build_decode_balancer_from_env()
        self.cluster_router = None
        if os.getenv("LIGHTLLM_CLUSTER_L2_NODES"):
            from .cluster_cache import ClusterRouter, ClusterConfig

            self.cluster_router = ClusterRouter(ClusterConfig.from_env())
        if self.decode_balancer is not None:
            self.decode_selection_lock = asyncio.Lock()

    def tracks_decode_load(self) -> bool:
        return self.decode_balancer is not None

    @staticmethod
    def _estimate_req_kv_tokens(prompt: Union[str, List[int]], input_token_num: Optional[int]) -> int:
        if input_token_num is not None and input_token_num > 0:
            return int(input_token_num)
        if isinstance(prompt, list):
            return max(1, len(prompt))
        return max(1, len(prompt) // 3)

    async def prefetch_prompt_cache(self, prompt: Union[str, List[int]], *, sampled_key: Optional[bytes] = None):
        """Run the read-only prompt cache lookup outside selection_lock to prevent FIFO convoys."""
        if isinstance(prompt, str) and len(prompt) > 1:
            if sampled_key is not None:
                key = sampled_key
            elif len(prompt) >= 262_144:
                key = await asyncio.to_thread(self.policy.compute_sampled_key, prompt)
            else:
                key = self.policy.compute_sampled_key(prompt)
            match, rpc_ms = await self.policy.prefetch_cache_match(prompt, sampled_key=key)
            return match, rpc_ms, key
        return None

    async def select_p_d_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
        prefetched_cache=None,
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        if isinstance(prompt, list):
            if self.decode_balancer is None:
                return await super().select_p_d_node(prompt, sampling_params, multimodal_params)
            self._check_available_nodes()
            if len(self.decode_nodes) > 1:
                await self.pd_node_stats.update_dispatched_info(p_nodes=self.decode_nodes)
                self._check_available_nodes()
            p_node = self._importance_sampling(self.prefill_nodes)
            d_node = (
                self.decode_nodes[0]
                if len(self.decode_nodes) == 1
                else self.decode_balancer.select_decode_node(
                    self.decode_nodes,
                    req_kv_tokens=self._estimate_req_kv_tokens(prompt, input_token_num),
                )
            )
            return p_node, d_node, PDSelectionExtraInfo()
        self._check_available_nodes()
        stats_nodes = (
            self.prefill_nodes + self.decode_nodes
            if (self.decode_balancer is not None and len(self.decode_nodes) > 1)
            else self.prefill_nodes
        )
        await self.pd_node_stats.update_dispatched_info(p_nodes=stats_nodes)
        if getattr(self, "cluster_router", None) and hasattr(prefetched_cache, "locations") and input_token_num:
            p_node, selection_extra_info = self.cluster_router.select(
                prefetched_cache, self.prefill_nodes, self.policy, len(prompt), input_token_num
            )
        else:
            p_node, selection_extra_info = await self.policy.select_worker(
                self.prefill_nodes,
                request_text=prompt,
                prefetched_cache=prefetched_cache,
                input_token_num=input_token_num,
            )
        # 前缀查询期间 P 节点可能已经重连；即使 connection_key 相同，旧对象持有的 WebSocket 也已失效。
        # 必须按对象身份确认选中节点仍是当前连接，让上层通过 ServerBusyError 重新选点。
        if not any(node is p_node for node in self.prefill_nodes):
            raise ServerBusyError("Selected PD connection changed during cache lookup")
        if len(self.decode_nodes) == 1:
            d_node = self.decode_nodes[0]
        elif self.decode_balancer is not None:
            d_node = self.decode_balancer.select_decode_node(
                self.decode_nodes,
                req_kv_tokens=self._estimate_req_kv_tokens(prompt, input_token_num),
            )
        else:
            d_node = self._importance_sampling(self.decode_nodes)

        return p_node, d_node, selection_extra_info

    async def select_decode_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
    ) -> PD_Client_Obj:
        self._check_available_decode_nodes()
        if len(self.decode_nodes) == 1:
            return self.decode_nodes[0]
        if self.decode_balancer is None:
            return self._importance_sampling(self.decode_nodes)
        await self.pd_node_stats.update_dispatched_info(p_nodes=self.decode_nodes)
        self._check_available_decode_nodes()
        return self.decode_balancer.select_decode_node(
            self.decode_nodes,
            req_kv_tokens=self._estimate_req_kv_tokens(prompt, input_token_num),
        )

    def record_prompt_cache_hit_rate(self, cache_hit_rate: float) -> None:
        self.policy.record_prompt_cache_hit_rate(cache_hit_rate)

    async def insert_prompt_cache(
        self, prompt: str, p_node: PD_Client_Obj, *, sampled_key: Optional[bytes] = None
    ) -> bool:
        sample_stride = self.policy.config.sample_stride
        key = sampled_key if sampled_key is not None else sample_prompt_key(prompt, sample_stride)
        tree = self.policy.prompt_cache_tree
        checked_fn = getattr(tree, "insert_sampled_checked", None)
        if callable(checked_fn):
            return bool(await checked_fn(key, p_node.connection_key, sample_stride))
        await tree.insert_sampled(key, p_node.connection_key, sample_stride)
        return True

    async def reserve_prompt_cache(
        self, prompt: str, p_node: PD_Client_Obj, ttl_s: float = 45.0, *, sampled_key: Optional[bytes] = None
    ) -> Optional[float]:
        tree = self.policy.prompt_cache_tree
        if not hasattr(tree, "reserve_sampled"):
            return None
        sample_stride = self.policy.config.sample_stride
        key = sampled_key if sampled_key is not None else sample_prompt_key(prompt, sample_stride)
        return await tree.reserve_sampled(key, p_node.connection_key, sample_stride, ttl_s)

    async def cancel_inflight_prompt_cache(
        self, prompt: str, p_node: PD_Client_Obj, reserve_token: float, *, sampled_key: Optional[bytes] = None
    ) -> None:
        if reserve_token is None:
            return
        tree = self.policy.prompt_cache_tree
        if not hasattr(tree, "cancel_inflight_sampled"):
            return
        sample_stride = self.policy.config.sample_stride
        key = sampled_key if sampled_key is not None else sample_prompt_key(prompt, sample_stride)
        await tree.cancel_inflight_sampled(key, p_node.connection_key, sample_stride, reserve_token)

    def invalidate_prefill_node(self, prefill_node: str) -> None:
        if not prefill_node:
            return
        invalidate_local = getattr(self.policy, "invalidate_local_owner", None)
        if callable(invalidate_local):
            invalidate_local(prefill_node)
        tree = self.policy.prompt_cache_tree
        invalidate_fn = getattr(tree, "invalidate_owner", None)
        if not callable(invalidate_fn):
            return
        # LocalPromptCacheTreeClient owns the underlying PromptCacheTree directly: invalidate synchronously
        # and schedule incremental draining so sync callers also reclaim detached roots cleanly.
        sync_invalidate = getattr(tree, "invalidate_owner_sync", None)
        if callable(sync_invalidate):
            sync_invalidate(prefill_node)
            return
        local_tree = getattr(tree, "prompt_cache_tree", None)
        if local_tree is not None and hasattr(local_tree, "invalidate_owner"):
            local_tree.invalidate_owner(prefill_node)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(invalidate_fn(prefill_node))
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

    def reserve_local_inflight_cache(
        self, prompt: str, p_node: PD_Client_Obj, ttl_s: float = 45.0, *, sampled_key: Optional[bytes] = None
    ) -> Optional[float]:
        if not isinstance(prompt, str) or len(prompt) <= 1:
            return None
        return self.policy.reserve_local_inflight(prompt, p_node.connection_key, ttl_s, sampled_key=sampled_key)

    def cancel_local_inflight_cache(
        self, prompt: str, p_node: PD_Client_Obj, reserve_token: Optional[float], *, sampled_key: Optional[bytes] = None
    ) -> None:
        if reserve_token is None or not isinstance(prompt, str) or len(prompt) <= 1:
            return
        self.policy.cancel_local_inflight(prompt, p_node.connection_key, reserve_token, sampled_key=sampled_key)
