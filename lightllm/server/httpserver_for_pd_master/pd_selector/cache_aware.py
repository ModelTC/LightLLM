"""
PD Master 的 cache-aware prefill 选点策略。

目标：
  在多 prefill 节点场景下，尽量把 prompt 前缀相近的请求打到同一 P 节点，
  以提高该节点上的前缀 KV cache 命中率；同时在节点负载差距过大时优先做
  负载均衡，避免热点。

实现要点：
  - 用前缀树（见 PromptCacheTree）记录「成功进入推理的 prompt -> 处理它的 worker」；
  - 树中的 prefill_node 对应 worker.connection_key，可区分同一服务的不同 DP 连接；
  - prompt 会按 sample_stride 抽稀后再插入/匹配，降低树的深度与内存；
  - 根据推理侧返回的平均 prompt cache 命中率，动态调整 cache 亲和与负载均衡的权重；
  - 优先使用 dispatched_req_num 为 0 的空闲节点，避免 GPU 闲置；
  - 所有节点都忙时，用 worker.dispatched_prompt_chars 做负载均衡。

选点流程见 CacheAwarePolicy.select_worker。
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from typing import List, Optional

from lightllm.server.pd_io_struct import PD_Client_Obj
from lightllm.utils.log_utils import init_logger

from .pd_selector import PDSelectionExtraInfo
from .prompt_cache_tree import PromptCacheMatchResult, PromptCacheTree


logger = init_logger(__name__)


@dataclass(slots=True)
class CacheAwareConfig:
    """cache-aware 策略超参。"""

    # 前缀匹配成功率阈值：matched_char_count / input_char_count 超过该值才路由到命中节点。
    cache_threshold: float = 0.5
    # cache 命中节点的在途量超过最空闲节点该倍数时，优先选择最空闲节点。
    balance_rel_threshold: float = 1.5
    # 动态调整 balance_rel_threshold 时允许的上下限。
    min_balance_rel_threshold: float = 1.0
    max_balance_rel_threshold: float = 2.0
    # 每轮用于统计平均 prompt cache 命中率的请求数。
    cache_hit_rate_window_size: int = 1000
    # 相邻统计周期命中率变化时，负载均衡阈值的调整步长。
    balance_rel_threshold_step: float = 0.05
    # 前缀树允许的最大节点数（不含 root）。
    max_node_count: int = 1_000_000
    # 每次 LRU 驱逐的叶节点数量。
    evict_node_batch: int = 10_000
    # 每隔 sample_stride 个字符抽 1 个作为前缀树 key，降低匹配开销与内存。
    sample_stride: int = 512
    # Opt-in uncached-work-aware routing (LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST=1):
    # compares projected uncached work (queue + uncached_req) vs cold work (cold_queue + full_req)
    # without unconditionally bouncing warm cache hits onto idle cold P nodes.
    uncached_cost_routing: bool = False


def build_cache_aware_config_from_env() -> CacheAwareConfig:
    """Create CacheAwareConfig, honoring optional env overrides."""
    kwargs = {}
    max_node_count_raw = os.getenv("LIGHTLLM_PD_CACHE_TREE_MAX_NODES", "").strip()
    if max_node_count_raw:
        max_node_count = int(max_node_count_raw)
        if max_node_count < 0:
            raise ValueError(f"LIGHTLLM_PD_CACHE_TREE_MAX_NODES must be >= 0, got {max_node_count_raw!r}")
        kwargs["max_node_count"] = max_node_count
    evict_batch_raw = os.getenv("LIGHTLLM_PD_CACHE_TREE_EVICT_BATCH", "").strip()
    if evict_batch_raw:
        evict_batch = int(evict_batch_raw)
        if evict_batch < 1:
            raise ValueError(f"LIGHTLLM_PD_CACHE_TREE_EVICT_BATCH must be >= 1, got {evict_batch_raw!r}")
        kwargs["evict_node_batch"] = evict_batch

    uncached_cost = os.getenv("LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST") == "1"
    if not uncached_cost:
        return CacheAwareConfig(**kwargs)
    cache_threshold = float(os.getenv("LIGHTLLM_PD_CACHE_AWARE_THRESHOLD", "0.25"))
    rel_threshold = float(os.getenv("LIGHTLLM_PD_CACHE_AWARE_REL_THRESHOLD", "2.5"))
    min_rel_raw = os.getenv("LIGHTLLM_PD_CACHE_AWARE_MIN_REL_THRESHOLD", "").strip()
    # Pin min_balance_rel_threshold to rel_threshold by default so BalanceRelThresholdController
    # cannot ratchet an explicit uncached-cost threshold down toward 1.0 over long runs.
    min_rel_threshold = float(min_rel_raw) if min_rel_raw else rel_threshold
    if min_rel_threshold < 1.0 or min_rel_threshold > rel_threshold:
        raise ValueError(
            f"LIGHTLLM_PD_CACHE_AWARE_MIN_REL_THRESHOLD must be in [1.0, {rel_threshold}], got {min_rel_threshold}"
        )
    max_rel_threshold = max(3.0, rel_threshold)
    return CacheAwareConfig(
        cache_threshold=cache_threshold,
        balance_rel_threshold=rel_threshold,
        min_balance_rel_threshold=min_rel_threshold,
        max_balance_rel_threshold=max_rel_threshold,
        uncached_cost_routing=True,
        **kwargs,
    )


class BalanceRelThresholdController:
    """根据最近请求的 prompt cache 命中率动态调整负载均衡阈值。"""

    def __init__(self) -> None:
        self._cache_hit_rates = []
        self._last_average_cache_hit_rate = None

    def append(self, cache_hit_rate: float) -> None:
        """追加一次真实 prompt cache 命中率。"""
        cache_hit_rate = min(max(cache_hit_rate, 0.0), 1.0)
        self._cache_hit_rates.append(cache_hit_rate)

    def update_config(self, config: CacheAwareConfig) -> None:
        """每收集一个统计窗口，根据命中率趋势调整负载均衡阈值。"""
        if len(self._cache_hit_rates) < config.cache_hit_rate_window_size:
            return

        average_cache_hit_rate = (
            sum(self._cache_hit_rates[-config.cache_hit_rate_window_size :]) / config.cache_hit_rate_window_size
        )
        self._cache_hit_rates.clear()

        if self._last_average_cache_hit_rate is not None:
            if average_cache_hit_rate > self._last_average_cache_hit_rate:
                config.balance_rel_threshold += config.balance_rel_threshold_step
            elif average_cache_hit_rate < self._last_average_cache_hit_rate:
                config.balance_rel_threshold -= config.balance_rel_threshold_step
            config.balance_rel_threshold = min(
                max(config.balance_rel_threshold, config.min_balance_rel_threshold),
                config.max_balance_rel_threshold,
            )

        self._last_average_cache_hit_rate = average_cache_hit_rate


class CacheAwarePolicy:
    """
    使用外部提供的 prompt 前缀树，为请求选择 prefill worker。

    树生命周期：
      - 请求成功进入推理后，把当前 prompt 插入实际 worker 对应的 prefill_node；
      - insert 时若超 max_node_count 会 lazy 触发 LRU 驱逐。
    """

    def __init__(
        self,
        prompt_cache_tree,
        config: CacheAwareConfig,
    ) -> None:
        """初始化选点策略，前缀树和配置均由调用者提供。"""
        self.config = config
        self.prompt_cache_tree = prompt_cache_tree
        self.balance_rel_threshold_controller = BalanceRelThresholdController()
        # Fast worker-local speculative reservation table updated synchronously inside
        # selection_lock so concurrent requests on the same worker coalesce immediately
        # while the remote reserve_sampled RPC completes asynchronously off select_ms.
        self._local_inflight_tree = PromptCacheTree(
            sample_stride=config.sample_stride,
            max_node_count=32_768,
            evict_node_batch=4_096,
            max_evict_per_insert=64,
        )

    def reserve_local_inflight(self, request_text: str, prefill_node: str, ttl_s: float) -> float:
        stride = self.config.sample_stride
        return self._local_inflight_tree.reserve_sampled(
            request_text[::stride], prefill_node, stride, ttl_s
        )

    def cancel_local_inflight(self, request_text: str, prefill_node: str, reserve_token: Optional[float]) -> None:
        if reserve_token is None or self._local_inflight_tree._node_count <= 0:
            return
        stride = self.config.sample_stride
        self._local_inflight_tree.cancel_inflight_sampled(
            request_text[::stride],
            prefill_node,
            stride,
            reserve_token,
            prune_empty_leaves=True,
        )

    def _merge_local_inflight_match(
        self,
        workers: List[PD_Client_Obj],
        request_text: str,
        cache_match: PromptCacheMatchResult,
    ) -> PromptCacheMatchResult:
        if self._local_inflight_tree._node_count <= 0:
            return cache_match
        stride = self.config.sample_stride
        local_match = self._local_inflight_tree.prefix_match_sampled(
            request_text[::stride], len(request_text), stride
        )
        if local_match.prefill_node is None:
            return cache_match
        # Resolve both candidates against live workers so a stale local reservation on a
        # disconnected node can never shadow a usable shared hit on a live worker.
        local_worker = self._resolve_cache_worker(workers, local_match)
        if local_worker is None:
            return cache_match
        shared_worker = self._resolve_cache_worker(workers, cache_match)
        if shared_worker is None or local_match.matched_char_count > cache_match.matched_char_count:
            return local_match
        return cache_match

    async def select_worker(
        self,
        workers: List[PD_Client_Obj],
        request_text: str,
        loads=None,
        prefetched_cache=None,
    ) -> tuple[Optional[PD_Client_Obj], PDSelectionExtraInfo]:
        """
        为一次请求选择 prefill worker。

        Args:
            workers: 当前可用的 prefill worker 列表。
            request_text: 原始 prompt 文本，长度必须大于 1。

        Raises:
            ValueError: request_text 长度不大于 1 时抛出。

        决策顺序：
          1) workers 为空 -> 返回 None；
          2) 对 request_text 做前缀匹配，计算
             match_rate = matched_char_count / input_char_count；
          3) match_rate > cache_threshold 且命中 prefill_node 仍在线 -> 得到 cache 命中节点；
          4) 存在 dispatched_req_num 为 0 的空闲节点 -> 强制从空闲节点中选择；
             多个节点空闲时优先选择 cache 命中节点；
          5) cache 命中节点负载未严重高于最空闲节点 -> 选择 cache 命中节点；
          6) 未命中或负载严重失衡 -> 选择最空闲节点；
        """
        if not workers:
            return None, PDSelectionExtraInfo()
        if len(request_text) <= 1:
            raise ValueError(f"request_text length must be > 1, got {len(request_text)}")

        if loads is None:
            loads = {
                worker.connection_key: (worker.dispatched_req_num, worker.dispatched_prompt_chars) for worker in workers
            }
        if prefetched_cache is not None:
            cache_match, cache_rpc_ms = prefetched_cache
        else:
            cache_match, cache_rpc_ms = await self.prefetch_cache_match(request_text)
        cache_match = self._merge_local_inflight_match(workers, request_text, cache_match)
        cache_worker = self._resolve_cache_worker(workers, cache_match)

        if self.config.uncached_cost_routing:
            match_rate = (
                0.0
                if cache_match.input_char_count == 0
                else cache_match.matched_char_count / cache_match.input_char_count
            )
            selected_worker = self._select_worker_by_uncached_cost(
                workers, cache_worker, len(request_text), match_rate, loads
            )
        else:
            # ---- 1. 空闲优先：避免有可用 GPU 闲置 ----
            if cache_worker is not None and loads[cache_worker.connection_key][0] == 0:
                idle_worker = cache_worker
            else:
                idle_worker = self._select_idle_worker(workers, loads)
            if idle_worker is not None:
                selected_worker = idle_worker
            else:
                # ---- 2. 所有节点都忙时，在 cache 亲和与负载均衡之间权衡 ----
                selected_worker = self._select_worker_by_cache_and_load(workers, cache_worker, len(request_text), loads)

        selection_extra_info = PDSelectionExtraInfo(cache_rpc_ms=cache_rpc_ms)
        if self._matches_worker(cache_match, selected_worker) and cache_match.input_char_count != 0:
            selection_extra_info = PDSelectionExtraInfo(
                estimated_cache_hit_rate=cache_match.matched_char_count / cache_match.input_char_count,
                cache_last_insert_time=cache_match.last_insert_time,
                cache_rpc_ms=cache_rpc_ms,
            )
        return selected_worker, selection_extra_info

    @staticmethod
    def _matches_worker(result, worker: PD_Client_Obj) -> bool:
        epoch = getattr(result, "prefill_node_epoch", None)
        return result.prefill_node == worker.connection_key and (epoch is None or epoch == worker.node_id)

    def record_prompt_cache_hit_rate(self, cache_hit_rate: float) -> None:
        """记录推理侧上报的真实 cache 命中率，并更新动态负载阈值。"""
        self.balance_rel_threshold_controller.append(cache_hit_rate)
        self.balance_rel_threshold_controller.update_config(self.config)

    async def prefetch_cache_match(self, request_text: str) -> tuple[PromptCacheMatchResult, float]:
        """Execute the read-only prompt cache prefix match RPC outside selection_lock."""
        t_rpc0 = time.perf_counter()
        result = await self.prompt_cache_tree.prefix_match_sampled(
            request_text[:: self.config.sample_stride],
            len(request_text),
            self.config.sample_stride,
        )
        cache_rpc_ms = (time.perf_counter() - t_rpc0) * 1000.0
        return result, cache_rpc_ms

    def _resolve_cache_worker(
        self, workers: List[PD_Client_Obj], result: PromptCacheMatchResult
    ) -> Optional[PD_Client_Obj]:
        match_rate = 0.0 if result.input_char_count == 0 else result.matched_char_count / result.input_char_count
        if match_rate <= self.config.cache_threshold or result.prefill_node is None:
            return None
        for worker in workers:
            if self._matches_worker(result, worker):
                return worker
        return None

    async def _get_cache_worker(
        self, workers: List[PD_Client_Obj], request_text: str
    ) -> tuple[Optional[PD_Client_Obj], PromptCacheMatchResult]:
        """在指定候选节点中返回达到匹配阈值的 cache 节点。"""
        result, _ = await self.prefetch_cache_match(request_text)
        return self._resolve_cache_worker(workers, result), result

    def _select_idle_worker(self, workers: List[PD_Client_Obj], loads) -> Optional[PD_Client_Obj]:
        """随机返回一个空闲节点。"""
        idle_workers = [worker for worker in workers if loads[worker.connection_key][0] == 0]
        if not idle_workers:
            return None

        selected_worker = random.choice(idle_workers)
        return selected_worker

    def _select_worker_by_cache_and_load(
        self,
        workers: List[PD_Client_Obj],
        cache_worker: Optional[PD_Client_Obj],
        request_load: int,
        loads,
    ) -> PD_Client_Obj:
        """所有节点都忙时，在 cache 亲和与 prompt 负载之间选择节点。"""
        least_loaded_worker = min(workers, key=lambda worker: loads[worker.connection_key][1])
        least_projected_load = loads[least_loaded_worker.connection_key][1] + request_load
        cache_projected_load = None
        cache_worker_is_overloaded = False
        if cache_worker is not None:
            cache_projected_load = loads[cache_worker.connection_key][1] + request_load
            cache_worker_is_overloaded = cache_projected_load > least_projected_load * self.config.balance_rel_threshold

        if cache_worker is None or cache_worker_is_overloaded:
            selected_worker = least_loaded_worker
        else:
            selected_worker = cache_worker

        return selected_worker

    def _select_worker_by_uncached_cost(
        self,
        workers: List[PD_Client_Obj],
        cache_worker: Optional[PD_Client_Obj],
        request_load: int,
        match_rate: float,
        loads,
    ) -> PD_Client_Obj:
        """Unified uncached-work routing: avoid bouncing warm hits onto cold idle nodes unless overloaded."""
        if cache_worker is not None and loads[cache_worker.connection_key][0] == 0:
            return cache_worker

        cold_worker = self._select_idle_worker(workers, loads)
        if cold_worker is None:
            cold_worker = min(workers, key=lambda worker: loads[worker.connection_key][1])

        if cache_worker is None or cache_worker is cold_worker:
            return cold_worker

        clamped_hit = min(max(match_rate, 0.0), 1.0)
        uncached_request_load = max(1, int(request_load * (1.0 - clamped_hit)))
        cold_projected_load = loads[cold_worker.connection_key][1] + request_load
        cache_projected_load = loads[cache_worker.connection_key][1] + uncached_request_load
        if cache_projected_load <= cold_projected_load * self.config.balance_rel_threshold:
            return cache_worker
        return cold_worker
