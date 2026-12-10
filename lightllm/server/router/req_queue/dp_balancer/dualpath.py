"""DualPath 2D Decode DP balancer (--dp_balancer dualpath).

Simultaneously balances request count (GEMM/MoE batch size) and total KV cache
length (FlashMLA attention latency & KV memory headroom) across local DP ranks:
  - Long requests (>= running EMA KV length) route to the DP rank with smallest
    total KV within bounded batch-size slack, preventing 256K-960K prompts from
    piling onto one straggler GPU rank.
  - Short requests (< running EMA KV length) route to the DP rank with lowest
    request count and HIGHEST total KV (within safe KV capacity), equalizing
    batch size while keeping low-KV ranks open for upcoming long prompts.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from lightllm.server.router.batch import Batch, Req
from lightllm.server.router.req_queue.base_queue import BaseQueue

from .base import DpBalancer
from .cache_aware import (
    CACHE_AWARE_MIN_MATCHED_TOKENS_ENV,
    DP_CACHE_AWARE_ABS_THRESHOLD_ENV,
    DP_CACHE_AWARE_BLOCK_SIZE_ENV,
    DP_CACHE_AWARE_CACHE_THRESHOLD_ENV,
    DP_CACHE_AWARE_MAX_ENTRIES_ENV,
    DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV,
    DP_CACHE_AWARE_REL_THRESHOLD_ENV,
    DpCacheAwareBalancer,
    DpCacheAwareConfig,
    _effective_balance_rel_threshold,
    _min_qualifying_tokens,
    _read_nonneg_int_env,
    _read_pos_float_env,
    _read_pos_int_env,
    _read_unit_float_env,
)


VALID_DP_DUALPATH_MODES = ("dualpath", "least_reqs")
DP_DUALPATH_MODE_ENV = "LIGHTLLM_DP_DUALPATH_MODE"
DP_DUALPATH_LONG_BS_SLACK_MIN_ENV = "LIGHTLLM_DP_DUALPATH_LONG_BS_SLACK_MIN"
DP_DUALPATH_LONG_BS_SLACK_RATIO_ENV = "LIGHTLLM_DP_DUALPATH_LONG_BS_SLACK_RATIO"
DP_DUALPATH_SHORT_BS_SLACK_ENV = "LIGHTLLM_DP_DUALPATH_SHORT_BS_SLACK"
DP_DUALPATH_KV_SAFE_WATERMARK_ENV = "LIGHTLLM_DP_DUALPATH_KV_SAFE_WATERMARK"


def _read_nonneg_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    val = float(raw)
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {raw!r}")
    return val


@dataclass(slots=True)
class DpDualPathConfig:
    """Configuration for DualPath 2D / strict least_reqs DP load balancing."""

    mode: str = "dualpath"
    initial_kv_mean: float = 32_768.0
    kv_mean_ema_alpha: float = 0.005
    long_req_bs_slack_min: int = 2
    long_req_bs_slack_ratio: float = 0.15
    short_req_bs_slack: int = 1
    short_kv_safe_watermark: float = 0.88

    @classmethod
    def from_env(cls, *, default_mode: str = "dualpath", allow_mode_env_override: bool = True) -> "DpDualPathConfig":
        defaults = cls(mode=default_mode)
        raw_mode = os.getenv(DP_DUALPATH_MODE_ENV, "").strip().lower() if allow_mode_env_override else ""
        mode = raw_mode if raw_mode else default_mode
        if mode not in VALID_DP_DUALPATH_MODES:
            raise ValueError(
                f"{DP_DUALPATH_MODE_ENV} must be one of {VALID_DP_DUALPATH_MODES}, got {raw_mode!r}"
            )
        if mode == "least_reqs":
            default_long_min = 0
            default_long_ratio = 0.0
            default_short_slack = 0
        else:
            default_long_min = defaults.long_req_bs_slack_min
            default_long_ratio = defaults.long_req_bs_slack_ratio
            default_short_slack = defaults.short_req_bs_slack
        return cls(
            mode=mode,
            initial_kv_mean=defaults.initial_kv_mean,
            kv_mean_ema_alpha=defaults.kv_mean_ema_alpha,
            long_req_bs_slack_min=_read_nonneg_int_env((DP_DUALPATH_LONG_BS_SLACK_MIN_ENV,), default_long_min),
            long_req_bs_slack_ratio=_read_nonneg_float_env(DP_DUALPATH_LONG_BS_SLACK_RATIO_ENV, default_long_ratio),
            short_req_bs_slack=_read_nonneg_int_env((DP_DUALPATH_SHORT_BS_SLACK_ENV,), default_short_slack),
            short_kv_safe_watermark=_read_unit_float_env(
                DP_DUALPATH_KV_SAFE_WATERMARK_ENV, defaults.short_kv_safe_watermark
            ),
        )


class DpDualPathBalancer(DpBalancer):
    """Decode DP balancer supporting DualPath 2D and strict least_reqs (bs_slack=0, tie-break by KV len)."""

    def __init__(
        self,
        dp_size_in_node: int,
        inner_queues: List[BaseQueue],
        config: Optional[DpDualPathConfig] = None,
    ) -> None:
        super().__init__(dp_size_in_node, inner_queues)
        self.config = config or DpDualPathConfig()
        if self.config.mode not in VALID_DP_DUALPATH_MODES:
            raise ValueError(
                f"Unsupported DpDualPathBalancer mode {self.config.mode!r}; expected one of {VALID_DP_DUALPATH_MODES}"
            )
        self.running_kv_mean: float = self.config.initial_kv_mean

    def _collect_dp_state(self, current_batch: Optional[Batch]) -> Tuple[List[int], List[int], List[int], List[int]]:
        req_count = [len(q.waiting_req_list) for q in self.inner_queues]
        total_kv = [sum(max(1, req.input_len) for req in q.waiting_req_list) for q in self.inner_queues]
        kv_cap = [int(getattr(q, "max_total_tokens", 0) or 0) for q in self.inner_queues]
        free_req_slots = [
            int(getattr(q, "running_max_req_size", 0) or 0) - req_count[i] for i, q in enumerate(self.inner_queues)
        ]

        if current_batch is not None:
            for req in current_batch.reqs:
                dp_index = req.sample_params.suggested_dp_index
                if 0 <= dp_index < self.dp_size_in_node:
                    req_count[dp_index] += 1
                    cur_kv = max(req.input_len, int(getattr(req, "shm_cur_kv_len", 0) or 0))
                    total_kv[dp_index] += max(1, cur_kv)
                    free_req_slots[dp_index] -= 1

        return req_count, total_kv, free_req_slots, kv_cap

    def assign_reqs_to_dp(self, current_batch: Batch, reqs_waiting_for_dp_index: List[List[Req]]) -> None:
        if not reqs_waiting_for_dp_index:
            return

        cfg = self.config
        all_dp_indexes = list(range(self.dp_size_in_node))
        req_count, total_kv, free_req_slots, kv_cap = self._collect_dp_state(current_batch)

        for req_group in reqs_waiting_for_dp_index:
            group_size = len(req_group)
            group_kv = sum(max(1, req.input_len) for req in req_group)

            threshold = self.running_kv_mean
            self.running_kv_mean = (
                (1.0 - cfg.kv_mean_ema_alpha) * self.running_kv_mean + cfg.kv_mean_ema_alpha * float(group_kv)
            )

            dp_indexes = [dp for dp in all_dp_indexes if free_req_slots[dp] >= group_size] or all_dp_indexes

            if cfg.mode == "least_reqs":
                # Strict request-count equalization (bs_slack=0) with KV-headroom guard and
                # lowest-KV tie-breaking to eliminate Decode DP rank skew under DP_MAX_FREE_FILL.
                kv_safe = [
                    dp
                    for dp in dp_indexes
                    if kv_cap[dp] <= 0 or (total_kv[dp] + group_kv) < cfg.short_kv_safe_watermark * kv_cap[dp]
                ]
                pool = kv_safe or dp_indexes
                min_req = min(req_count[dp] for dp in pool)
                candidates = [dp for dp in pool if req_count[dp] == min_req]
                best_kv = min(total_kv[dp] for dp in candidates)
                tied = [dp for dp in candidates if total_kv[dp] == best_kv]
            else:
                min_req = min(req_count[dp] for dp in dp_indexes)
                if group_kv >= threshold:
                    # Long request: choose rank with smallest total KV within bounded BS slack.
                    slack = max(cfg.long_req_bs_slack_min, int(cfg.long_req_bs_slack_ratio * max(min_req, 1)))
                    candidates = [dp for dp in dp_indexes if req_count[dp] <= min_req + slack] or dp_indexes
                    best_key = min((total_kv[dp], req_count[dp]) for dp in candidates)
                    tied = [dp for dp in candidates if (total_kv[dp], req_count[dp]) == best_key]
                else:
                    # Short request (DualPath anti-correlation): choose rank with lowest concurrency
                    # and HIGHEST total KV (within safe KV headroom).
                    candidates = [
                        dp
                        for dp in dp_indexes
                        if req_count[dp] <= min_req + cfg.short_req_bs_slack
                        and (kv_cap[dp] <= 0 or (total_kv[dp] + group_kv) < cfg.short_kv_safe_watermark * kv_cap[dp])
                    ]
                    if not candidates:
                        candidates = [dp for dp in dp_indexes if req_count[dp] == min_req] or dp_indexes
                    best_key = min((req_count[dp], -total_kv[dp]) for dp in candidates)
                    tied = [dp for dp in candidates if (req_count[dp], -total_kv[dp]) == best_key]

            selected_dp_index = random.choice(tied)
            for req in req_group:
                req.sample_params.suggested_dp_index = selected_dp_index
            self.inner_queues[selected_dp_index].extend(req_group)
            req_count[selected_dp_index] += group_size
            total_kv[selected_dp_index] += group_kv
            free_req_slots[selected_dp_index] -= group_size

        reqs_waiting_for_dp_index.clear()


@dataclass(slots=True)
class DpTieredCacheAwareConfig(DpCacheAwareConfig):
    """Configuration for length-tiered cache-aware DP balancing."""

    short_tier_max_tokens: int = 16_384
    sla_short_max_tokens: int = 32_768
    long_req_token_threshold: int = 65_536
    cache_min_load_floor: float = 0.08
    long_req_penalty_short: float = 2.5
    long_req_penalty_sla_short: float = 1.8
    short_lane_protect_mult: float = 5.0
    short_lane_protect_bias_tokens: float = 262_144.0
    next_step_chunk_budget: int = 8_192
    allow_idle_short_lane_borrow: bool = False

    @classmethod
    def from_env(cls, args=None) -> "DpTieredCacheAwareConfig":
        import os
        from .cache_aware import _read_bool_env

        defaults = cls()
        raw_chunk_budget = os.getenv("LIGHTLLM_DP_TIERED_NEXT_STEP_CHUNK_BUDGET", "").strip()
        if raw_chunk_budget:
            next_step_chunk_budget = int(raw_chunk_budget)
            if next_step_chunk_budget <= 0:
                raise ValueError(
                    f"LIGHTLLM_DP_TIERED_NEXT_STEP_CHUNK_BUDGET must be > 0, got {raw_chunk_budget!r}"
                )
        elif args is not None and getattr(args, "chunked_prefill_size", None):
            next_step_chunk_budget = max(1, int(args.chunked_prefill_size))
        elif args is not None and getattr(args, "batch_max_tokens", None):
            next_step_chunk_budget = max(1, int(args.batch_max_tokens))
        else:
            next_step_chunk_budget = defaults.next_step_chunk_budget
        max_cache_entries = _read_nonneg_int_env((DP_CACHE_AWARE_MAX_ENTRIES_ENV,), defaults.max_cache_entries)
        evict_entries = min(defaults.evict_entries, max(1, max_cache_entries // 10))
        return cls(
            cache_threshold=_read_unit_float_env(DP_CACHE_AWARE_CACHE_THRESHOLD_ENV, defaults.cache_threshold),
            balance_rel_threshold=_read_pos_float_env(DP_CACHE_AWARE_REL_THRESHOLD_ENV, defaults.balance_rel_threshold),
            balance_abs_threshold=_read_nonneg_int_env((DP_CACHE_AWARE_ABS_THRESHOLD_ENV,), defaults.balance_abs_threshold),
            block_size=_read_pos_int_env(DP_CACHE_AWARE_BLOCK_SIZE_ENV, defaults.block_size),
            max_cache_entries=max_cache_entries,
            evict_entries=evict_entries,
            min_matched_tokens=_read_nonneg_int_env(
                (DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV, CACHE_AWARE_MIN_MATCHED_TOKENS_ENV),
                defaults.min_matched_tokens,
            ),
            next_step_chunk_budget=next_step_chunk_budget,
            allow_idle_short_lane_borrow=_read_bool_env(
                "LIGHTLLM_DP_TIERED_IDLE_SHORT_BORROW", defaults.allow_idle_short_lane_borrow
            ),
        )


class DpTieredCacheAwareBalancer(DpCacheAwareBalancer):
    """Length-tiered cache-aware DP balancer for Prefill, delegating Decode to DualPath 2D."""

    def __init__(
        self,
        dp_size_in_node: int,
        inner_queues: List[BaseQueue],
        run_mode: str,
        config: Optional[DpTieredCacheAwareConfig] = None,
        args=None,
    ) -> None:
        if args is None and inner_queues:
            args = getattr(inner_queues[0], "args", None)
        self.tiered_config = config or DpTieredCacheAwareConfig.from_env(args=args)
        super().__init__(dp_size_in_node, inner_queues, run_mode=run_mode, config=self.tiered_config)
        self.decode_dualpath = DpDualPathBalancer(
            dp_size_in_node, inner_queues, config=DpDualPathConfig.from_env()
        )
        # Reserve ~1/6 of local DP ranks (at least 1 when dp >= 2, e.g., rank 0 on DP8)
        # as a soft-protected short-request fast lane.
        self.short_reserved_count = max(1, dp_size_in_node // 6) if dp_size_in_node >= 2 else 0
        self.short_reserved_ranks = frozenset(range(self.short_reserved_count))

    def assign_reqs_to_dp(
        self,
        current_batch: Batch,
        reqs_waiting_for_dp_index: List[List[Req]],
        *,
        eligible_dp_ranks: Optional[List[int]] = None,
        extra_pending_short_groups: int = 0,
    ) -> None:
        if not reqs_waiting_for_dp_index:
            return
        if self.run_mode == "decode":
            self.decode_dualpath.assign_reqs_to_dp(current_batch, reqs_waiting_for_dp_index)
            return

        cfg = self.tiered_config
        all_dp_indexes = (
            [dp for dp in eligible_dp_ranks if 0 <= dp < self.dp_size_in_node]
            if eligible_dp_ranks is not None
            else list(range(self.dp_size_in_node))
        )
        if not all_dp_indexes:
            all_dp_indexes = list(range(self.dp_size_in_node))

        chunk_budget = max(1, int(cfg.next_step_chunk_budget))
        total_load_per_dp = [
            sum(getattr(req, "_dp_cache_aware_est_uncached", req.input_len) for req in queue.waiting_req_list)
            for queue in self.inner_queues
        ]
        next_step_runnable_per_dp = [
            min(
                chunk_budget,
                sum(
                    min(chunk_budget, max(0, getattr(req, "_dp_cache_aware_est_uncached", req.input_len)))
                    for req in queue.waiting_req_list
                ),
            )
            for queue in self.inner_queues
        ]
        long_reqs_per_dp = [
            sum(
                1
                for req in queue.waiting_req_list
                if getattr(req, "_dp_cache_aware_est_uncached", req.input_len) > cfg.long_req_token_threshold
            )
            for queue in self.inner_queues
        ]
        req_count_per_dp = [len(queue.waiting_req_list) for queue in self.inner_queues]
        free_req_slots = [queue.running_max_req_size - len(queue.waiting_req_list) for queue in self.inner_queues]

        if current_batch is not None:
            for req in current_batch.reqs:
                dp_index = req.sample_params.suggested_dp_index
                cur_kv = int(getattr(req, "shm_cur_kv_len", 0) or 0)
                rem = max(0, req.input_len - cur_kv)
                if cur_kv == 0:
                    rem = min(rem, getattr(req, "_dp_cache_aware_est_uncached", rem))
                total_load_per_dp[dp_index] += rem
                next_step_runnable_per_dp[dp_index] = min(chunk_budget, next_step_runnable_per_dp[dp_index] + rem)
                req_count_per_dp[dp_index] += 1
                free_req_slots[dp_index] -= 1
                if rem > cfg.long_req_token_threshold:
                    long_reqs_per_dp[dp_index] += 1

        pending_short_groups = max(0, int(extra_pending_short_groups)) + sum(
            1 for grp in reqs_waiting_for_dp_index if max(1, grp[0].input_len) <= cfg.sla_short_max_tokens
        )

        for req_group in reqs_waiting_for_dp_index:
            first_req = req_group[0]
            group_size = len(req_group)
            group_load = sum(max(1, req.input_len) for req in req_group)
            prompt_tokens = max(1, first_req.input_len)
            if prompt_tokens <= cfg.sla_short_max_tokens:
                pending_short_groups = max(0, pending_short_groups - 1)

            dp_indexes = [dp for dp in all_dp_indexes if free_req_slots[dp] >= group_size] or all_dp_indexes

            linked_prompt_ids = False
            if not hasattr(first_req, "shm_prompt_ids"):
                first_req.link_prompt_ids_shm_array()
                linked_prompt_ids = True
            try:
                prefix_hashes = self.prefix_cache.hash_prefixes(first_req.get_prompt_ids_numpy())
            finally:
                if linked_prompt_ids:
                    first_req.shm_prompt_ids.detach_shm()
                    del first_req.shm_prompt_ids

            allowed_dp_mask = 0
            for dp in dp_indexes:
                allowed_dp_mask |= 1 << dp

            dp_to_matched_tokens: Dict[int, int] = {}
            if not first_req.sample_params.disable_prompt_cache and prompt_tokens > 0:
                min_tok = _min_qualifying_tokens(prompt_tokens, cfg.cache_threshold, cfg.min_matched_tokens)
                raw_matches = self.prefix_cache.match_all_owners(
                    prefix_hashes, allowed_dp_mask=allowed_dp_mask, min_token_count=min_tok
                )
                for dp, tok in raw_matches.items():
                    rate = tok / prompt_tokens
                    if rate > cfg.cache_threshold or (cfg.min_matched_tokens > 0 and tok >= cfg.min_matched_tokens):
                        dp_to_matched_tokens[dp] = tok

            has_cache_hit = bool(dp_to_matched_tokens)
            max_matched = max(dp_to_matched_tokens.values()) if dp_to_matched_tokens else 0
            min_near_longest = max_matched * 0.95
            abs_threshold = cfg.balance_abs_threshold

            non_reserved_saturated = all(
                next_step_runnable_per_dp[dp] >= chunk_budget
                for dp in range(self.dp_size_in_node)
                if dp not in self.short_reserved_ranks
            )
            can_borrow_idle_short_lane = (
                cfg.allow_idle_short_lane_borrow
                and not has_cache_hit
                and pending_short_groups == 0
                and non_reserved_saturated
            )

            # Pass 1: compute comparable post-penalty raw_projected for every rank so
            # balance_abs_threshold compares identical post-penalty units across owners & non-owners.
            rank_evals: List[Tuple[int, bool, float, float, float, bool]] = []
            for dp in dp_indexes:
                dp_matched = dp_to_matched_tokens.get(dp, 0)
                is_cache_hit = dp_matched > 0
                if is_cache_hit:
                    dp_match_rate = dp_matched / prompt_tokens
                    dp_eff_load = max(1, int(round(group_load * max(cfg.cache_min_load_floor, 1.0 - dp_match_rate))))
                    work = float(dp_eff_load)
                    dp_eff_rel = _effective_balance_rel_threshold(
                        dp_match_rate, cfg.cache_threshold, cfg.balance_rel_threshold
                    )
                else:
                    work = float(group_load)
                    dp_eff_rel = 1.0
                projected = float(total_load_per_dp[dp]) + work
                # Allow clean Rank-0 borrow whenever Rank 0 is under-filled on the next chunk step
                # and holds no long request yet, so Rank 0 does not idle when non-reserved ranks
                # are saturated while still yielding at the next chunk quantum when a short arrives.
                is_idle_short_borrow = (
                    can_borrow_idle_short_lane
                    and dp in self.short_reserved_ranks
                    and next_step_runnable_per_dp[dp] < chunk_budget
                    and long_reqs_per_dp[dp] == 0
                )

                if prompt_tokens < cfg.short_tier_max_tokens:
                    if long_reqs_per_dp[dp] > 0:
                        projected *= cfg.long_req_penalty_short
                    elif dp not in self.short_reserved_ranks:
                        projected *= 1.15
                elif prompt_tokens <= cfg.sla_short_max_tokens:
                    if long_reqs_per_dp[dp] > 0:
                        projected *= cfg.long_req_penalty_sla_short
                else:
                    if (
                        dp in self.short_reserved_ranks
                        and work > cfg.sla_short_max_tokens
                        and not is_idle_short_borrow
                    ):
                        projected = projected * cfg.short_lane_protect_mult + cfg.short_lane_protect_bias_tokens

                is_near_longest_owner = is_cache_hit and dp_matched >= min_near_longest
                rank_evals.append((dp, is_near_longest_owner, dp_eff_rel, projected, work, is_idle_short_borrow))

            non_owner_projs = [raw_proj for _, is_owner, _, raw_proj, _, _ in rank_evals if not is_owner]
            has_non_owners = bool(non_owner_projs)
            min_non_owner_proj = min(non_owner_projs) if has_non_owners else 0.0

            # Pass 2: apply cache affinity and optional post-penalty balance_abs_threshold protection.
            best_score: Optional[Tuple[int, float, int]] = None
            tied_dps: List[int] = []
            for dp, is_near_longest_owner, dp_eff_rel, raw_projected, work, is_idle_short_borrow in rank_evals:
                projected = (raw_projected / max(1.0, dp_eff_rel)) if is_near_longest_owner else raw_projected

                # For cold arrivals only, prefer filling under-filled/idle ranks on the next
                # 8192-token DP step (respecting short-lane protection unless idle-borrow applies).
                if not has_cache_hit:
                    if (
                        prompt_tokens > cfg.sla_short_max_tokens
                        and dp in self.short_reserved_ranks
                        and work > cfg.sla_short_max_tokens
                        and not is_idle_short_borrow
                    ):
                        step_fill = chunk_budget + 1
                    else:
                        step_fill = next_step_runnable_per_dp[dp]
                else:
                    # When balance_abs_threshold > 0 and non-owners exist, protect near-longest
                    # warm owners whose post-penalty excess over the lightest non-owner is <= abs_threshold.
                    step_fill = (
                        -1
                        if (
                            abs_threshold > 0
                            and has_non_owners
                            and is_near_longest_owner
                            and (raw_projected - min_non_owner_proj) <= abs_threshold
                        )
                        else 0
                    )

                score = (step_fill, projected, req_count_per_dp[dp])
                if best_score is None or score < best_score:
                    best_score = score
                    tied_dps = [dp]
                elif score == best_score:
                    tied_dps.append(dp)

            selected_dp_index = random.choice(tied_dps)
            selected_matched = dp_to_matched_tokens.get(selected_dp_index, 0)
            selected_is_cache = selected_matched > 0
            selected_match_rate = selected_matched / prompt_tokens if (selected_is_cache and prompt_tokens) else 0.0
            eff_factor = max(cfg.cache_min_load_floor, 1.0 - selected_match_rate) if selected_is_cache else 1.0
            for req in req_group:
                req.sample_params.suggested_dp_index = selected_dp_index
                req._dp_cache_aware_est_uncached = (
                    max(1, int(round(max(1, req.input_len) * eff_factor))) if selected_is_cache else max(1, req.input_len)
                )
            self.inner_queues[selected_dp_index].extend(req_group)

            assigned_load = max(1, int(round(group_load * eff_factor))) if selected_is_cache else group_load
            total_load_per_dp[selected_dp_index] += assigned_load
            next_step_runnable_per_dp[selected_dp_index] = min(
                chunk_budget, next_step_runnable_per_dp[selected_dp_index] + assigned_load
            )
            req_count_per_dp[selected_dp_index] += group_size
            free_req_slots[selected_dp_index] -= group_size
            if assigned_load > cfg.long_req_token_threshold:
                long_reqs_per_dp[selected_dp_index] += 1

            if not first_req.sample_params.disable_prompt_cache:
                self.prefix_cache.insert(prefix_hashes, selected_dp_index)

        reqs_waiting_for_dp_index.clear()
