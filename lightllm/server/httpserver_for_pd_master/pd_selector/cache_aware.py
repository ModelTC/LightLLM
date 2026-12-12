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

import asyncio
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional

from lightllm.server.pd_io_struct import PD_Client_Obj
from lightllm.utils.log_utils import init_logger

from .pd_selector import PDSelectionExtraInfo
from .prompt_cache_tree import PromptCacheMatchResult, PromptCacheTree, sample_prompt_key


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
    # Optional maximum queued work per reusable prefix character.
    prefix_credit: Optional[float] = field(default=None, kw_only=True)
    # Absolute matched-token floor (LIGHTLLM_CACHE_AWARE_MIN_MATCHED_TOKENS): routes to a cache
    # hit when match_rate > cache_threshold OR estimated matched tokens >= min_matched_tokens
    # (0 disables the absolute token floor; recovers e.g. 45K shared prefixes on 200K prompts).
    min_matched_tokens: int = 0
    # Additive prompt-char load difference floor (LIGHTLLM_PD_CACHE_AWARE_ABS_THRESHOLD):
    # a warm P-node is only overridden when BOTH relative load exceeds balance_rel_threshold
    # AND (cache_projected_load - cold_projected_load) > balance_abs_threshold. In legacy mode
    # (uncached_cost_routing=False), idle-node-first precedence still runs before this check.
    balance_abs_threshold: int = field(default=0, kw_only=True)
    # Multi-owner recency staleness TTL in seconds (LIGHTLLM_PD_CACHE_AWARE_OWNER_STALE_TTL_S):
    # owners whose recorded owner_ts is older than this TTL are demoted behind fresher co-owners
    # so a P-node that likely evicted a prefix does not steal hits from a fresher owner (0 disables).
    owner_stale_ttl_s: float = field(default=600.0, kw_only=True)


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

    min_matched_raw = os.getenv("LIGHTLLM_CACHE_AWARE_MIN_MATCHED_TOKENS", "").strip()
    if not min_matched_raw:
        min_matched_raw = os.getenv("LIGHTLLM_PD_CACHE_AWARE_MIN_MATCHED_TOKENS", "").strip()
    if min_matched_raw:
        min_matched_tokens = int(min_matched_raw)
        if min_matched_tokens < 0:
            raise ValueError(
                f"LIGHTLLM_CACHE_AWARE_MIN_MATCHED_TOKENS must be >= 0, got {min_matched_raw!r}"
            )
        kwargs["min_matched_tokens"] = min_matched_tokens

    abs_threshold_raw = os.getenv("LIGHTLLM_PD_CACHE_AWARE_ABS_THRESHOLD", "").strip()
    if abs_threshold_raw:
        abs_threshold = int(abs_threshold_raw)
        if abs_threshold < 0:
            raise ValueError(
                f"LIGHTLLM_PD_CACHE_AWARE_ABS_THRESHOLD must be >= 0, got {abs_threshold_raw!r}"
            )
        kwargs["balance_abs_threshold"] = abs_threshold

    stale_ttl_raw = os.getenv("LIGHTLLM_PD_CACHE_AWARE_OWNER_STALE_TTL_S", "").strip()
    if stale_ttl_raw:
        stale_ttl = float(stale_ttl_raw)
        if stale_ttl < 0.0:
            raise ValueError(
                f"LIGHTLLM_PD_CACHE_AWARE_OWNER_STALE_TTL_S must be >= 0, got {stale_ttl_raw!r}"
            )
        kwargs["owner_stale_ttl_s"] = stale_ttl

    uncached_cost = os.getenv("LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST") == "1"
    if not uncached_cost:
        threshold_raw = os.getenv("LIGHTLLM_PD_CACHE_AWARE_THRESHOLD", "").strip()
        if threshold_raw:
            kwargs["cache_threshold"] = float(threshold_raw)
        return CacheAwareConfig(**kwargs)
    credit = os.getenv("LIGHTLLM_PD_CACHE_AWARE_PREFIX_CREDIT", "").strip()
    if credit:
        value = float(credit)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("LIGHTLLM_PD_CACHE_AWARE_PREFIX_CREDIT must be finite and positive")
        kwargs["prefix_credit"] = value
    cache_threshold = float(os.getenv("LIGHTLLM_PD_CACHE_AWARE_THRESHOLD", "0.05"))
    if "min_matched_tokens" not in kwargs:
        kwargs["min_matched_tokens"] = 4096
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
        self._local_drain_scheduled = False

    def _schedule_local_inflight_drain(self) -> None:
        if not self._local_inflight_tree.has_pending_eviction():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            while self._local_inflight_tree.has_pending_eviction():
                self._local_inflight_tree.drain_eviction(max_nodes=256)
            return
        if self._local_drain_scheduled:
            return
        self._local_drain_scheduled = True

        def _drain_step() -> None:
            self._local_drain_scheduled = False
            if self._local_inflight_tree.has_pending_eviction():
                self._local_inflight_tree.drain_eviction(max_nodes=256)
                if self._local_inflight_tree.has_pending_eviction():
                    self._schedule_local_inflight_drain()

        loop.call_soon(_drain_step)

    def compute_sampled_key(self, request_text: str) -> bytes:
        return sample_prompt_key(request_text, self.config.sample_stride)

    def reserve_local_inflight(
        self, request_text: str, prefill_node: str, ttl_s: float, *, sampled_key: Optional[bytes] = None
    ) -> float:
        stride = self.config.sample_stride
        key = sampled_key if sampled_key is not None else sample_prompt_key(request_text, stride)
        return self._local_inflight_tree.reserve_sampled(key, prefill_node, stride, ttl_s)

    def cancel_local_inflight(
        self,
        request_text: str,
        prefill_node: str,
        reserve_token: Optional[float],
        *,
        sampled_key: Optional[bytes] = None,
    ) -> None:
        if reserve_token is None or self._local_inflight_tree._node_count <= 0:
            return
        stride = self.config.sample_stride
        key = sampled_key if sampled_key is not None else sample_prompt_key(request_text, stride)
        self._local_inflight_tree.cancel_inflight_sampled(
            key,
            prefill_node,
            stride,
            reserve_token,
            prune_empty_leaves=True,
        )

    def invalidate_local_owner(self, prefill_node: str) -> bool:
        invalidated = self._local_inflight_tree.invalidate_owner(prefill_node)
        if invalidated and self._local_inflight_tree.has_pending_eviction():
            self._schedule_local_inflight_drain()
        return invalidated

    def _merge_local_inflight_match(
        self,
        workers: List[PD_Client_Obj],
        request_text: str,
        cache_match: PromptCacheMatchResult,
        loads=None,
        input_token_num: Optional[int] = None,
        sampled_key: Optional[bytes] = None,
    ) -> PromptCacheMatchResult:
        if self._local_inflight_tree._node_count <= 0:
            return cache_match
        stride = self.config.sample_stride
        key = sampled_key if sampled_key is not None else sample_prompt_key(request_text, stride)
        local_match = self._local_inflight_tree.prefix_match_sampled(key, len(request_text), stride)
        if local_match.prefill_node is None:
            return cache_match
        # Resolve both candidates against live workers so a stale local reservation on a
        # disconnected node can never shadow a usable shared hit on a live worker.
        local_worker = self._resolve_cache_worker(
            workers, local_match, loads=loads, request_load=len(request_text), input_token_num=input_token_num
        )
        if local_worker is None:
            return cache_match
        shared_worker = self._resolve_cache_worker(
            workers, cache_match, loads=loads, request_load=len(request_text), input_token_num=input_token_num
        )
        if shared_worker is None or local_match.matched_char_count > cache_match.matched_char_count:
            return local_match
        return cache_match

    async def select_worker(
        self,
        workers: List[PD_Client_Obj],
        request_text: str,
        loads=None,
        prefetched_cache=None,
        input_token_num: Optional[int] = None,
    ) -> tuple[Optional[PD_Client_Obj], PDSelectionExtraInfo]:
        """
        为一次请求选择 prefill worker。

        Args:
            workers: 当前可用的 prefill worker 列表。
            request_text: 原始 prompt 文本（长度 <= 1 时作为 cache miss 正常路由）。

        决策顺序：
          1) workers 为空 -> 返回 None；
          2) 对 request_text 做前缀匹配，计算
             match_rate = matched_char_count / input_char_count；
          3) match_rate > cache_threshold 或 matched_tokens >= min_matched_tokens 且命中 prefill_node 仍在线
             -> 在满足 >=95% 最大匹配长度的多 owner 中选择最空闲的 cache 命中节点；
          4) 存在 dispatched_req_num 为 0 的空闲节点 -> 强制从空闲节点中选择；
             多个节点空闲时优先选择 cache 命中节点；
          5) cache 命中节点负载未严重高于最空闲节点 -> 选择 cache 命中节点；
          6) 未命中或负载严重失衡 -> 选择最空闲节点；
        """
        if not workers:
            return None, PDSelectionExtraInfo()

        if loads is None:
            loads = {
                worker.connection_key: (worker.dispatched_req_num, worker.dispatched_prompt_chars) for worker in workers
            }
        if len(request_text) <= 1:
            cache_match = PromptCacheMatchResult(
                prefill_node=None,
                matched_char_count=0,
                input_char_count=len(request_text),
                last_insert_time=None,
            )
            cache_rpc_ms = 0.0
        else:
            sampled_key = None
            if prefetched_cache is not None:
                if len(prefetched_cache) == 3:
                    cache_match, cache_rpc_ms, sampled_key = prefetched_cache
                else:
                    cache_match, cache_rpc_ms = prefetched_cache
            else:
                sampled_key = self.compute_sampled_key(request_text)
                cache_match, cache_rpc_ms = await self.prefetch_cache_match(request_text, sampled_key=sampled_key)
            cache_match = self._merge_local_inflight_match(
                workers,
                request_text,
                cache_match,
                loads=loads,
                input_token_num=input_token_num,
                sampled_key=sampled_key,
            )
        if self.config.uncached_cost_routing and self.config.prefix_credit is not None:
            return self._select_by_prefix_credit(workers, loads, cache_match, cache_rpc_ms, input_token_num)

        cache_worker, matched_chars, matched_insert_time = self._resolve_best_cache_candidate(
            workers, cache_match, loads=loads, request_load=len(request_text), input_token_num=input_token_num
        )

        if self.config.uncached_cost_routing:
            match_rate = (
                0.0
                if cache_match.input_char_count == 0
                else matched_chars / cache_match.input_char_count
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
        if cache_worker is not None and selected_worker is cache_worker and cache_match.input_char_count != 0:
            selection_extra_info = PDSelectionExtraInfo(
                estimated_cache_hit_rate=matched_chars / cache_match.input_char_count,
                cache_last_insert_time=matched_insert_time,
                cache_rpc_ms=cache_rpc_ms,
            )
        elif selected_worker is not None and cache_match.input_char_count != 0:
            sel_match = self._find_worker_match_info(cache_match, selected_worker)
            if sel_match is not None:
                sel_chars, sel_ts = sel_match
                selection_extra_info = PDSelectionExtraInfo(
                    estimated_cache_hit_rate=sel_chars / cache_match.input_char_count,
                    cache_last_insert_time=sel_ts,
                    cache_rpc_ms=cache_rpc_ms,
                )
        return selected_worker, selection_extra_info

    @staticmethod
    def _find_worker_match_info(result, worker: PD_Client_Obj) -> Optional[tuple[int, Optional[float]]]:
        epoch = getattr(result, "prefill_node_epoch", None)
        if epoch is not None and epoch != getattr(worker, "node_id", None):
            return None
        key = worker.connection_key
        candidates = getattr(result, "candidate_matches", ())
        if candidates:
            for owner_key, owner_chars, owner_ts in candidates:
                if owner_key == key:
                    return owner_chars, owner_ts
            return None
        if result.prefill_node == key:
            return result.matched_char_count, result.last_insert_time
        return None

    @staticmethod
    def _matches_worker(result, worker: PD_Client_Obj) -> bool:
        return CacheAwarePolicy._find_worker_match_info(result, worker) is not None

    def _qualifies_cache_match(
        self,
        matched_char_count: int,
        input_char_count: int,
        input_token_num: Optional[int] = None,
    ) -> bool:
        if input_char_count <= 0 or matched_char_count <= 0:
            return False
        match_rate = matched_char_count / input_char_count
        if match_rate > self.config.cache_threshold:
            return True
        min_matched_tokens = self.config.min_matched_tokens
        if min_matched_tokens > 0:
            if input_token_num is not None and input_token_num > 0:
                est_tokens = (matched_char_count * input_token_num) // input_char_count
            else:
                est_tokens = matched_char_count // 3
            if est_tokens >= min_matched_tokens:
                return True
        return False

    def _resolve_best_cache_candidate(
        self,
        workers: List[PD_Client_Obj],
        result: PromptCacheMatchResult,
        loads=None,
        request_load: int = 0,
        input_token_num: Optional[int] = None,
    ) -> tuple[Optional[PD_Client_Obj], int, Optional[float]]:
        candidates = getattr(result, "candidate_matches", ())
        if not candidates:
            if result.prefill_node is None:
                return None, 0, None
            if not self._qualifies_cache_match(
                result.matched_char_count, result.input_char_count, input_token_num=input_token_num
            ):
                return None, 0, None
            epoch = getattr(result, "prefill_node_epoch", None)
            for worker in workers:
                if worker.connection_key == result.prefill_node and (
                    epoch is None or epoch == getattr(worker, "node_id", None)
                ):
                    return worker, result.matched_char_count, result.last_insert_time
            return None, 0, None

        workers_by_key = {worker.connection_key: worker for worker in workers}
        epoch = getattr(result, "prefill_node_epoch", None)
        best_choice = None
        best_rank = None
        input_chars = result.input_char_count
        eff_req_load = request_load if request_load > 0 else input_chars
        use_uncached = self.config.uncached_cost_routing
        primary_key = result.prefill_node
        stale_ttl_s = max(0.0, float(getattr(self.config, "owner_stale_ttl_s", 0.0) or 0.0))
        now = time.monotonic() if stale_ttl_s > 0.0 else 0.0
        fresh_window_s = stale_ttl_s * 0.25 if stale_ttl_s > 0.0 else 0.0

        for owner_key, owner_chars, owner_ts in candidates:
            worker = workers_by_key.get(owner_key)
            if worker is None:
                continue
            if epoch is not None and epoch != getattr(worker, "node_id", None):
                continue
            if not self._qualifies_cache_match(owner_chars, input_chars, input_token_num=input_token_num):
                continue
            if loads is not None and owner_key in loads:
                req_num, prompt_chars = loads[owner_key]
            else:
                req_num = getattr(worker, "dispatched_req_num", 0)
                prompt_chars = getattr(worker, "dispatched_prompt_chars", 0)

            has_valid_ts = owner_ts is not None and owner_ts >= 0.0
            is_stale = False
            recency_factor = 1.0
            if stale_ttl_s > 0.0 and has_valid_ts:
                age_s = max(0.0, now - owner_ts)
                if age_s > stale_ttl_s:
                    is_stale = True
                    recency_factor = 0.0
                elif age_s > fresh_window_s and stale_ttl_s > fresh_window_s:
                    decay_progress = (age_s - fresh_window_s) / (stale_ttl_s - fresh_window_s)
                    recency_factor = max(0.5, 1.0 - 0.5 * decay_progress)

            if use_uncached and input_chars > 0:
                hit_rate = min(max(owner_chars / input_chars, 0.0), 1.0) * recency_factor
                proj_load = prompt_chars + max(1, int(eff_req_load * (1.0 - hit_rate)))
            else:
                proj_load = prompt_chars
            recency_ts = owner_ts if has_valid_ts else -1.0
            # Prefer fresh (non-stale) owner first, then idle owner, then lowest projected load,
            # then longest match, then fresher owner_ts, then primary owner.
            rank = (
                1 if is_stale else 0,
                0 if req_num == 0 else 1,
                proj_load,
                -owner_chars,
                -recency_ts,
                0 if owner_key == primary_key else 1,
            )
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_choice = (worker, owner_chars, owner_ts)

        if best_choice is None:
            return None, 0, None
        return best_choice

    def record_prompt_cache_hit_rate(self, cache_hit_rate: float) -> None:
        """记录推理侧上报的真实 cache 命中率，并更新动态负载阈值。"""
        self.balance_rel_threshold_controller.append(cache_hit_rate)
        self.balance_rel_threshold_controller.update_config(self.config)

    async def prefetch_cache_match(
        self, request_text: str, *, sampled_key: Optional[bytes] = None
    ) -> tuple[PromptCacheMatchResult, float]:
        """Execute the read-only prompt cache prefix match RPC outside selection_lock."""
        t_rpc0 = time.perf_counter()
        stride = self.config.sample_stride
        key = sampled_key if sampled_key is not None else sample_prompt_key(request_text, stride)
        result = await self.prompt_cache_tree.prefix_match_sampled(
            key,
            len(request_text),
            stride,
        )
        cache_rpc_ms = (time.perf_counter() - t_rpc0) * 1000.0
        return result, cache_rpc_ms

    def _resolve_cache_worker(
        self,
        workers: List[PD_Client_Obj],
        result: PromptCacheMatchResult,
        loads=None,
        request_load: int = 0,
        input_token_num: Optional[int] = None,
    ) -> Optional[PD_Client_Obj]:
        worker, _, _ = self._resolve_best_cache_candidate(
            workers, result, loads=loads, request_load=request_load, input_token_num=input_token_num
        )
        return worker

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
            abs_threshold = self.config.balance_abs_threshold
            cache_worker_is_overloaded = cache_projected_load > least_projected_load * self.config.balance_rel_threshold and (
                abs_threshold <= 0 or (cache_projected_load - least_projected_load) > abs_threshold
            )

        if cache_worker is None or cache_worker_is_overloaded:
            selected_worker = least_loaded_worker
        else:
            selected_worker = cache_worker

        return selected_worker

    def _select_by_prefix_credit(self, workers, loads, result, cache_rpc_ms, input_token_num):
        """Compare queued work minus saved prefill across all live owners, including cold workers."""
        ttl = self.config.owner_stale_ttl_s
        cutoff = time.monotonic() - ttl if ttl > 0 else None
        best = None
        choices = []
        for worker in workers:
            requests, queued = loads[worker.connection_key]
            match = self._find_worker_match_info(result, worker)
            saved, timestamp = match if match else (0, None)
            if (cutoff is not None and timestamp is not None and timestamp < cutoff) or not self._qualifies_cache_match(
                saved, result.input_char_count, input_token_num
            ):
                saved, timestamp = 0, None
            saved = min(saved, result.input_char_count)
            # The full prompt cost is constant across workers. Only discount the reusable part.
            rank = (queued - saved * self.config.prefix_credit, -saved, requests)
            if best is None or rank < best:
                best = rank
                choices.clear()
            if rank == best:
                choices.append((worker, saved, timestamp))
        selected, saved, timestamp = random.choice(choices)
        return selected, PDSelectionExtraInfo(
            estimated_cache_hit_rate=saved / max(1, result.input_char_count),
            cache_last_insert_time=timestamp,
            cache_rpc_ms=cache_rpc_ms,
        )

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
        abs_threshold = self.config.balance_abs_threshold
        cache_worker_is_overloaded = cache_projected_load > cold_projected_load * self.config.balance_rel_threshold and (
            abs_threshold <= 0 or (cache_projected_load - cold_projected_load) > abs_threshold
        )
        if not cache_worker_is_overloaded:
            return cache_worker
        return cold_worker
