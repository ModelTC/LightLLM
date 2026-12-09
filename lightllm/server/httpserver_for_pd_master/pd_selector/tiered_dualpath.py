"""Length-tiered cache-aware Prefill routing paired with shared-stats DualPath 2D Decode balancing.

Opt-in via ``--select_p_d_node_strategy tiered_dualpath`` (default remains ``cache_aware``):
1. Prefill Length-Tier Bucketing (<16K / 16-64K / 64-256K / >=256K):
   - Dynamically allocates prefill workers across 4 length tiers proportional to EMA
     effective prefill work share while reserving >= 1 fast-lane engine for short requests.
   - Protects the short fast lane from head-of-line blocking behind cold long prompts
     (e.g. 256K-962K), while allowing short requests to spill into idle/light nodes and
     preserving prefix-cache affinity using effective uncached work ``len * max(floor, 1 - hit)``.
2. Decode 2D Load Balancing:
   - Reuses ``DualPathDecodeBalancer`` backed by shared ``pd_node_stats`` across all
     PD master HTTP workers so multi-worker masters balance active BS and KV cluster-wide.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

from lightllm.server.core.objs import SamplingParams
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import PD_Client_Obj
from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger

from .cache_aware import CacheAwareConfig, CacheAwarePolicy, build_cache_aware_config_from_env
from .decode_balancer import DualPathDecodeBalancer, DualPathDecodeConfig
from .pd_selector import LoadBalancedCacheAwareSelector, PDSelectionExtraInfo
from .prompt_cache_tree import PromptCacheMatchResult

logger = init_logger(__name__)


@dataclass(slots=True)
class LengthTieredCacheAwareConfig(CacheAwareConfig):
    """Configuration for 4-tier soft-partitioned cache-aware prefill routing."""

    # DeepInfer 4 context-length tiers: <16K, 16-64K, 64-256K, >=256K
    short_tier_max_tokens: int = 16_384
    medium_tier_max_tokens: int = 65_536
    long_tier_max_tokens: int = 262_144
    # SLA fast-lane ceiling (<=32K short TTFT bucket)
    sla_short_max_tokens: int = 32_768
    # Fallback chars/token estimate when input_token_num is unavailable
    chars_per_token_estimate: float = 2.5
    # Minimum effective work fraction charged to a cache-hit request (covers KV-read / indexer cost)
    cache_min_load_floor: float = 0.08
    # EMA smoothing factor for dynamic 4-tier compute share estimation
    tier_ema_alpha: float = 0.002
    # Threshold (in effective uncached tokens) above which an in-flight prefill counts as long
    long_req_token_threshold: int = 65_536
    # Soft-partitioning penalties (multipliers on projected effective load)
    long_req_penalty_short: float = 2.5
    long_req_penalty_sla_short: float = 1.8
    short_lane_protect_mult: float = 5.0
    short_lane_protect_bias_chars: float = 640_000.0
    cross_tier_penalty: float = 1.20
    medium_to_short_idle_penalty: float = 2.2
    medium_to_short_busy_penalty: float = 4.0

    @classmethod
    def from_env(cls) -> "LengthTieredCacheAwareConfig":
        """Inherit prompt-cache-tree & cache-aware env overrides cleanly."""
        base = build_cache_aware_config_from_env()
        return cls(
            cache_threshold=base.cache_threshold,
            balance_rel_threshold=base.balance_rel_threshold,
            min_balance_rel_threshold=base.min_balance_rel_threshold,
            max_balance_rel_threshold=base.max_balance_rel_threshold,
            cache_hit_rate_window_size=base.cache_hit_rate_window_size,
            balance_rel_threshold_step=base.balance_rel_threshold_step,
            max_node_count=base.max_node_count,
            evict_node_batch=base.evict_node_batch,
            sample_stride=base.sample_stride,
            uncached_cost_routing=base.uncached_cost_routing,
            min_matched_tokens=base.min_matched_tokens,
            balance_abs_threshold=base.balance_abs_threshold,
        )


class LengthTieredCacheAwarePolicy(CacheAwarePolicy):
    """4-tier soft-partitioned prefill policy combining length tiers, uncached-load cache affinity, and work-stealing."""

    def __init__(
        self,
        prompt_cache_tree,
        config: Optional[LengthTieredCacheAwareConfig] = None,
    ) -> None:
        self.tiered_config = config or LengthTieredCacheAwareConfig.from_env()
        super().__init__(prompt_cache_tree=prompt_cache_tree, config=self.tiered_config)
        # Warm prior in token scale matching observed DeepSeek-V4.1 uncached work share across
        # the 4 tiers; dynamically updated via EMA as traffic flows.
        self.tier_ema_work: List[float] = [s * 60_000.0 for s in (0.10, 0.28, 0.43, 0.19)]

    def get_length_tier(self, prompt_tokens: int) -> int:
        if prompt_tokens < self.tiered_config.short_tier_max_tokens:
            return 0
        if prompt_tokens < self.tiered_config.medium_tier_max_tokens:
            return 1
        if prompt_tokens < self.tiered_config.long_tier_max_tokens:
            return 2
        return 3

    def estimate_prompt_tokens(
        self, prompt: Union[str, List[int]], input_token_num: Optional[int] = None
    ) -> int:
        if input_token_num is not None and input_token_num > 0:
            return int(input_token_num)
        if isinstance(prompt, list):
            return max(1, len(prompt))
        return max(1, int(len(prompt) / self.tiered_config.chars_per_token_estimate))

    def allocate_tier_pools(self, workers: Sequence[PD_Client_Obj]) -> List[List[str]]:
        """Dynamically partition workers across the 4 tiers based on EMA effective work share.

        Guarantees at least 1 engine in tier 0 (short fast lane) whenever len(workers) >= 2.
        """
        keys = sorted(worker.connection_key for worker in workers)
        n = len(keys)
        if n == 0:
            return [[], [], [], []]
        if n == 1:
            return [list(keys), list(keys), list(keys), list(keys)]

        raw_total = sum(max(0.0, w) for w in self.tier_ema_work)
        if raw_total > 0.0:
            raw_shares = [max(0.0, w) / raw_total for w in self.tier_ema_work]
        else:
            raw_shares = [0.25, 0.25, 0.25, 0.25]
        clamped = [max(0.04, s) for s in raw_shares]
        total = sum(clamped)
        shares = [s / total for s in clamped]

        counts = [1, 0, 0, 0]
        remaining = n - 1
        residuals = [max(0.0, shares[i] * n - counts[i]) for i in range(4)]
        for _ in range(remaining):
            best_tier = max(range(4), key=lambda i: residuals[i])
            counts[best_tier] += 1
            residuals[best_tier] -= 1.0

        pools: List[List[str]] = []
        cursor = 0
        for count in counts:
            pools.append(keys[cursor : cursor + count])
            cursor += count

        for i in range(4):
            if not pools[i]:
                for offset in (1, -1, 2, -2, 3, -3):
                    j = i + offset
                    if 0 <= j < 4 and pools[j]:
                        pools[i] = list(pools[j])
                        break
        return pools

    async def select_worker(
        self,
        workers: List[PD_Client_Obj],
        request_text: Union[str, List[int]],
        loads=None,
        input_token_num: Optional[int] = None,
        prefetched_cache=None,
    ) -> Tuple[Optional[PD_Client_Obj], PDSelectionExtraInfo]:
        if not workers:
            return None, PDSelectionExtraInfo()

        cfg = self.tiered_config
        prompt_tokens = self.estimate_prompt_tokens(request_text, input_token_num=input_token_num)
        is_str_prompt = isinstance(request_text, str)
        if is_str_prompt:
            request_load_chars = max(1, len(request_text))
        else:
            request_load_chars = max(1, int(prompt_tokens * cfg.chars_per_token_estimate))

        if loads is None:
            loads = {
                worker.connection_key: (worker.dispatched_req_num, worker.dispatched_prompt_chars)
                for worker in workers
            }

        cache_match = PromptCacheMatchResult(
            prefill_node=None,
            matched_char_count=0,
            input_char_count=request_load_chars,
            last_insert_time=None,
        )
        warm_owner_matches: dict[str, Tuple[int, Optional[float]]] = {}
        cache_rpc_ms = 0.0
        if is_str_prompt and len(request_text) > 1:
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
            workers_by_key = {worker.connection_key: worker for worker in workers}
            epoch = getattr(cache_match, "prefill_node_epoch", None)
            input_chars = cache_match.input_char_count
            candidates = getattr(cache_match, "candidate_matches", ())
            if candidates:
                for owner_key, owner_chars, owner_ts in candidates:
                    worker = workers_by_key.get(owner_key)
                    if worker is None:
                        continue
                    if epoch is not None and epoch != getattr(worker, "node_id", None):
                        continue
                    if not self._qualifies_cache_match(owner_chars, input_chars, input_token_num=input_token_num):
                        continue
                    prev = warm_owner_matches.get(owner_key)
                    if prev is None or owner_chars > prev[0]:
                        warm_owner_matches[owner_key] = (owner_chars, owner_ts)
            elif cache_match.prefill_node is not None:
                worker = workers_by_key.get(cache_match.prefill_node)
                if (
                    worker is not None
                    and (epoch is None or epoch == getattr(worker, "node_id", None))
                    and self._qualifies_cache_match(
                        cache_match.matched_char_count, input_chars, input_token_num=input_token_num
                    )
                ):
                    warm_owner_matches[cache_match.prefill_node] = (
                        cache_match.matched_char_count,
                        cache_match.last_insert_time,
                    )

        tier_idx = self.get_length_tier(prompt_tokens)
        pools = self.allocate_tier_pools(workers)
        short_reserved = set(pools[0]) if len(workers) >= 2 else set()
        own_pool = set(pools[tier_idx])
        max_matched_chars = max((c for c, _ in warm_owner_matches.values()), default=0)
        min_near_longest_chars = max_matched_chars * 0.95
        input_chars_denom = cache_match.input_char_count

        # Pass 1: compute comparable post-penalty raw_projected for every worker using each
        # qualifying warm co-owner's own matched prefix length so co-owners are never charged cold work.
        worker_evals: List[Tuple[PD_Client_Obj, bool, float, int, int, int]] = []
        for worker in workers:
            key = worker.connection_key
            req_num, pending_chars = loads[key]
            # dispatched_long_req_num is worker-local advisory; pending_chars is cluster-shared via pd_node_stats.
            pending_long = getattr(worker, "dispatched_long_req_num", 0)
            owner_match = warm_owner_matches.get(key)
            if owner_match is not None and input_chars_denom > 0:
                owner_chars = owner_match[0]
                owner_rate = min(max(owner_chars / input_chars_denom, 0.0), 1.0)
                eff_load_chars = max(
                    1, int(round(request_load_chars * max(cfg.cache_min_load_floor, 1.0 - owner_rate)))
                )
                eff_tokens = max(1, int(round(prompt_tokens * max(cfg.cache_min_load_floor, 1.0 - owner_rate))))
                is_near_longest_owner = owner_chars >= min_near_longest_chars
            else:
                eff_load_chars = request_load_chars
                eff_tokens = prompt_tokens
                is_near_longest_owner = False

            work_chars = float(eff_load_chars)
            work_tokens = eff_tokens
            projected = float(pending_chars) + work_chars

            if tier_idx == 0:
                if pending_long > 0:
                    projected *= cfg.long_req_penalty_short
                elif key not in own_pool:
                    projected *= 1.15
            elif prompt_tokens <= cfg.sla_short_max_tokens:
                if pending_long > 0:
                    projected *= cfg.long_req_penalty_sla_short
                elif key not in own_pool and key not in short_reserved:
                    projected *= 1.15
            elif tier_idx == 1:
                if key in short_reserved:
                    projected *= (
                        cfg.medium_to_short_idle_penalty if req_num == 0 else cfg.medium_to_short_busy_penalty
                    )
                elif key not in own_pool:
                    projected *= cfg.cross_tier_penalty
            else:
                if key in short_reserved and work_tokens > cfg.sla_short_max_tokens:
                    projected = projected * cfg.short_lane_protect_mult + cfg.short_lane_protect_bias_chars
                elif key not in own_pool:
                    projected *= cfg.cross_tier_penalty

            worker_evals.append((worker, is_near_longest_owner, projected, req_num, eff_load_chars, eff_tokens))

        abs_threshold = cfg.balance_abs_threshold
        non_owner_projs = [raw_proj for _, is_owner, raw_proj, _, _, _ in worker_evals if not is_owner]
        has_non_owners = bool(non_owner_projs)
        min_non_owner_proj = min(non_owner_projs) if has_non_owners else 0.0

        # Pass 2: apply cache affinity and optional post-penalty balance_abs_threshold protection.
        best_score: Optional[Tuple[int, float, int]] = None
        best_workers: List[Tuple[PD_Client_Obj, int, int]] = []
        for worker, is_near_longest_owner, raw_projected, req_num, eff_load_chars, eff_tokens in worker_evals:
            projected = (raw_projected / max(1.0, cfg.balance_rel_threshold)) if is_near_longest_owner else raw_projected
            abs_prio = (
                -1
                if (
                    abs_threshold > 0
                    and has_non_owners
                    and is_near_longest_owner
                    and (raw_projected - min_non_owner_proj) <= abs_threshold
                )
                else 0
            )
            score = (abs_prio, projected, req_num)
            if best_score is None or score < best_score:
                best_score = score
                best_workers = [(worker, eff_load_chars, eff_tokens)]
            elif score == best_score:
                best_workers.append((worker, eff_load_chars, eff_tokens))

        selected_worker, effective_load_chars, effective_tokens = random.choice(best_workers)
        is_long_prefill = effective_tokens > cfg.long_req_token_threshold

        # Update dynamic 4-tier EMA work shares
        alpha = cfg.tier_ema_alpha
        for ti in range(4):
            self.tier_ema_work[ti] = (1.0 - alpha) * self.tier_ema_work[ti] + (
                alpha * float(effective_tokens) if ti == tier_idx else 0.0
            )

        selected_match_info = self._find_worker_match_info(cache_match, selected_worker)
        extra = PDSelectionExtraInfo(
            estimated_cache_hit_rate=(
                selected_match_info[0] / cache_match.input_char_count
                if selected_match_info is not None and cache_match.input_char_count > 0
                else 0.0
            ),
            cache_last_insert_time=(selected_match_info[1] if selected_match_info is not None else None),
            effective_prefill_load_chars=effective_load_chars,
            is_long_prefill=is_long_prefill,
            cache_rpc_ms=cache_rpc_ms,
        )
        return selected_worker, extra


class TieredDualPathSelector(LoadBalancedCacheAwareSelector):
    """PD Master selector combining 4-tier cache-aware Prefill routing with shared-stats DualPath 2D Decode balancing."""

    def __init__(self, pd_manager):
        super().__init__(pd_manager)
        config = LengthTieredCacheAwareConfig.from_env()
        self.policy = LengthTieredCacheAwarePolicy(
            prompt_cache_tree=self.policy.prompt_cache_tree,
            config=config,
        )
        # Always enable cluster-wide DualPath 2D decode balancing backed by shared pd_node_stats.
        if self.decode_balancer is None:
            self.decode_balancer = DualPathDecodeBalancer(DualPathDecodeConfig(mode="dualpath"))
        self.decode_selection_lock = asyncio.Lock()

    def tracks_decode_load(self) -> bool:
        return True

    async def select_p_d_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
        prefetched_cache=None,
    ) -> Tuple[PD_Client_Obj, PD_Client_Obj, PDSelectionExtraInfo]:
        self._check_available_nodes()
        prompt_tokens = self.policy.estimate_prompt_tokens(prompt, input_token_num=input_token_num)

        await self.pd_node_stats.update_dispatched_info(p_nodes=self.prefill_nodes + self.decode_nodes)
        p_node, selection_extra_info = await self.policy.select_worker(
            self.prefill_nodes,
            request_text=prompt,
            input_token_num=prompt_tokens,
            prefetched_cache=prefetched_cache,
        )

        self._check_available_nodes()
        if not any(node is p_node for node in self.prefill_nodes):
            raise ServerBusyError("Selected PD connection changed during cache lookup")

        d_node = self.decode_balancer.select_decode_node(self.decode_nodes, req_kv_tokens=prompt_tokens)
        return p_node, d_node, selection_extra_info

    async def select_decode_node(
        self,
        prompt: Union[str, List[int]],
        sampling_params: SamplingParams,
        multimodal_params: MultimodalParams,
        input_token_num: Optional[int] = None,
    ) -> PD_Client_Obj:
        self._check_available_decode_nodes()
        prompt_tokens = self.policy.estimate_prompt_tokens(prompt, input_token_num=input_token_num)
        await self.pd_node_stats.update_dispatched_info(p_nodes=self.decode_nodes)
        self._check_available_decode_nodes()
        return self.decode_balancer.select_decode_node(self.decode_nodes, req_kv_tokens=prompt_tokens)
