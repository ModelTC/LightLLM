"""DP-local cache-affinity routing based on bounded token-prefix history.

The router owns this heuristic index. It records dispatch history rather than querying
the infer processes' radix trees, so stale entries can only affect placement, not KV
cache correctness. Prefill load uses remaining prompt tokens; other modes count requests.
"""

from __future__ import annotations

import os
import random
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Optional, Tuple

import xxhash

from lightllm.server.router.batch import Batch, Req
from lightllm.server.router.req_queue.base_queue import BaseQueue

from .base import DpBalancer


PrefixHash = Tuple[int, int]

DP_CACHE_AWARE_UNCACHED_COST_ENV = "LIGHTLLM_DP_CACHE_AWARE_UNCACHED_COST"
DP_CACHE_AWARE_REL_THRESHOLD_ENV = "LIGHTLLM_DP_CACHE_AWARE_REL_THRESHOLD"
DP_CACHE_AWARE_CACHE_THRESHOLD_ENV = "LIGHTLLM_DP_CACHE_AWARE_CACHE_THRESHOLD"


def _read_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be boolean (0/1/true/false), got {raw!r}")


def _read_pos_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = float(raw)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {raw!r}")
    return val


def _read_unit_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = float(raw)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {raw!r}")
    return val


@dataclass(slots=True)
class DpCacheAwareConfig:
    cache_threshold: float = 0.5
    balance_rel_threshold: float = 1.8
    # DeepSeek-V4 prompt-cache entries are reusable only at 256-token boundaries.
    block_size: int = 256
    max_cache_entries: int = 1_000_000
    evict_entries: int = 10_000
    use_uncached_cost: bool = False


class TokenPrefixCache:
    """Bounded LRU mapping from cumulative token-prefix hashes to local DP indexes."""

    def __init__(self, block_size: int, max_entries: int, evict_entries: int) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if max_entries < 0:
            raise ValueError(f"max_entries must be >= 0, got {max_entries}")
        if evict_entries < 1:
            raise ValueError(f"evict_entries must be >= 1, got {evict_entries}")
        self.block_size = block_size
        self.max_entries = max_entries
        self.evict_entries = evict_entries
        self._prefix_to_dp: OrderedDict[int, int] = OrderedDict()

    def hash_prefixes(self, prompt_ids) -> List[PrefixHash]:
        cacheable_token_count = max(0, len(prompt_ids) - 1)
        cacheable_token_count = cacheable_token_count // self.block_size * self.block_size
        if cacheable_token_count == 0:
            return []

        token_view = memoryview(prompt_ids)
        item_size = token_view.itemsize
        prompt_bytes = token_view.cast("B")
        # A collision only changes a routing hint; it cannot affect cache correctness.
        # xxh3-64 keeps the 1M-entry index compact and hashes 1M-token prompts faster.
        hasher = xxhash.xxh3_64()
        prefix_hashes = []
        for start in range(0, cacheable_token_count, self.block_size):
            end = start + self.block_size
            hasher.update(prompt_bytes[start * item_size : end * item_size])
            prefix_hashes.append((hasher.intdigest(), end))
        return prefix_hashes

    def match(self, prefix_hashes: List[PrefixHash]) -> Tuple[Optional[int], int]:
        for prefix_hash, token_count in reversed(prefix_hashes):
            try:
                dp_index = self._prefix_to_dp[prefix_hash]
            except KeyError:
                continue
            self._prefix_to_dp.move_to_end(prefix_hash)
            return dp_index, token_count
        return None, 0

    def insert(self, prefix_hashes: List[PrefixHash], dp_index: int, start_index: int = 0) -> None:
        for prefix_index in range(start_index, len(prefix_hashes)):
            prefix_hash = prefix_hashes[prefix_index][0]
            self._prefix_to_dp[prefix_hash] = dp_index
            self._prefix_to_dp.move_to_end(prefix_hash)

        if len(self._prefix_to_dp) > self.max_entries:
            evict_count = len(self._prefix_to_dp) - self.max_entries + self.evict_entries
            for _ in range(min(evict_count, len(self._prefix_to_dp))):
                self._prefix_to_dp.popitem(last=False)

    def __len__(self) -> int:
        return len(self._prefix_to_dp)


class DpCacheAwareBalancer(DpBalancer):
    """Route matching token prefixes to the same local DP unless load requires rebalancing."""

    def __init__(
        self,
        dp_size_in_node: int,
        inner_queues: List[BaseQueue],
        run_mode: str,
        config: Optional[DpCacheAwareConfig] = None,
    ) -> None:
        super().__init__(dp_size_in_node, inner_queues)
        self.run_mode = run_mode
        if config is None:
            use_uncached_cost = _read_bool_env(DP_CACHE_AWARE_UNCACHED_COST_ENV, False)
            config = DpCacheAwareConfig(
                cache_threshold=_read_unit_float_env(DP_CACHE_AWARE_CACHE_THRESHOLD_ENV, 0.5),
                balance_rel_threshold=_read_pos_float_env(DP_CACHE_AWARE_REL_THRESHOLD_ENV, 1.8),
                use_uncached_cost=use_uncached_cost,
            )
        self.config = config
        self.prefix_cache = TokenPrefixCache(
            block_size=self.config.block_size,
            max_entries=self.config.max_cache_entries,
            evict_entries=self.config.evict_entries,
        )

    def assign_reqs_to_dp(self, current_batch: Batch, reqs_waiting_for_dp_index: List[List[Req]]) -> None:
        if not reqs_waiting_for_dp_index:
            return

        prefill = self.run_mode == "prefill"
        use_uncached_cost = prefill and self.config.use_uncached_cost
        all_dp_indexes = range(self.dp_size_in_node)
        if prefill:
            if use_uncached_cost:
                total_load_per_dp = [
                    sum(getattr(req, "_dp_cache_aware_est_uncached", req.input_len) for req in queue.waiting_req_list)
                    for queue in self.inner_queues
                ]
            else:
                # Queued requests have not matched real KV yet; dispatch history is only a routing hint.
                total_load_per_dp = [sum(req.input_len for req in queue.waiting_req_list) for queue in self.inner_queues]
            free_req_slots = [queue.running_max_req_size - len(queue.waiting_req_list) for queue in self.inner_queues]
            if current_batch is not None:
                for req in current_batch.reqs:
                    dp_index = req.sample_params.suggested_dp_index
                    rem = max(0, req.input_len - req.shm_cur_kv_len)
                    if use_uncached_cost and req.shm_cur_kv_len == 0:
                        rem = min(rem, getattr(req, "_dp_cache_aware_est_uncached", rem))
                    total_load_per_dp[dp_index] += rem
                    free_req_slots[dp_index] -= 1
        else:
            current_load_per_dp = [0 for _ in range(self.dp_size_in_node)]
            if current_batch is not None:
                current_load_per_dp = current_batch.get_all_dp_req_num()
            total_load_per_dp = [
                current_load_per_dp[dp_index] + len(self.inner_queues[dp_index].waiting_req_list)
                for dp_index in range(self.dp_size_in_node)
            ]

        for req_group in reqs_waiting_for_dp_index:
            first_req = req_group[0]
            group_size = len(req_group)
            group_load = sum(req.input_len for req in req_group) if prefill else group_size
            dp_indexes = all_dp_indexes
            if prefill:
                # Prefer ranks that can admit the whole group. Queue by token load if all ranks are full.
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

            cache_dp_index = None
            matched_token_count = 0
            if not first_req.sample_params.disable_prompt_cache:
                matched_dp_index, matched_token_count = self.prefix_cache.match(prefix_hashes)
                match_rate = matched_token_count / first_req.input_len if first_req.input_len else 0.0
                if match_rate > self.config.cache_threshold and matched_dp_index in dp_indexes:
                    cache_dp_index = matched_dp_index

            cache_group_load = (
                sum(max(1, req.input_len - min(req.input_len, matched_token_count)) for req in req_group)
                if use_uncached_cost and cache_dp_index is not None
                else group_load
            )

            idle_dp_indexes = [dp for dp in dp_indexes if total_load_per_dp[dp] == 0]
            if use_uncached_cost:
                if cache_dp_index is not None and cache_dp_index in idle_dp_indexes:
                    selected_dp_index = cache_dp_index
                elif cache_dp_index is None:
                    if idle_dp_indexes:
                        selected_dp_index = random.choice(idle_dp_indexes)
                    else:
                        min_load = min(total_load_per_dp[dp] for dp in dp_indexes)
                        least_loaded_dp_indexes = [dp for dp in dp_indexes if total_load_per_dp[dp] == min_load]
                        selected_dp_index = random.choice(least_loaded_dp_indexes)
                else:
                    if idle_dp_indexes:
                        least_loaded_dp_index = random.choice(idle_dp_indexes)
                    else:
                        min_load = min(total_load_per_dp[dp] for dp in dp_indexes)
                        least_loaded_dp_indexes = [dp for dp in dp_indexes if total_load_per_dp[dp] == min_load]
                        least_loaded_dp_index = random.choice(least_loaded_dp_indexes)
                    cache_projected_load = total_load_per_dp[cache_dp_index] + cache_group_load
                    least_projected_load = total_load_per_dp[least_loaded_dp_index] + group_load
                    if cache_projected_load > least_projected_load * self.config.balance_rel_threshold:
                        selected_dp_index = least_loaded_dp_index
                    else:
                        selected_dp_index = cache_dp_index
            elif idle_dp_indexes:
                if cache_dp_index in idle_dp_indexes:
                    selected_dp_index = cache_dp_index
                else:
                    selected_dp_index = random.choice(idle_dp_indexes)
            else:
                min_load = min(total_load_per_dp[dp] for dp in dp_indexes)
                least_loaded_dp_indexes = [dp for dp in dp_indexes if total_load_per_dp[dp] == min_load]
                least_loaded_dp_index = random.choice(least_loaded_dp_indexes)
                if cache_dp_index is None:
                    selected_dp_index = least_loaded_dp_index
                else:
                    cache_projected_load = total_load_per_dp[cache_dp_index] + group_load
                    least_projected_load = total_load_per_dp[least_loaded_dp_index] + group_load
                    if cache_projected_load > least_projected_load * self.config.balance_rel_threshold:
                        selected_dp_index = least_loaded_dp_index
                    else:
                        selected_dp_index = cache_dp_index

            for req in req_group:
                req.sample_params.suggested_dp_index = selected_dp_index
                if use_uncached_cost:
                    hit = min(req.input_len, matched_token_count) if selected_dp_index == cache_dp_index else 0
                    req._dp_cache_aware_est_uncached = max(1, req.input_len - hit)
            self.inner_queues[selected_dp_index].extend(req_group)
            assigned_load = (
                cache_group_load if (use_uncached_cost and selected_dp_index == cache_dp_index) else group_load
            )
            total_load_per_dp[selected_dp_index] += assigned_load
            if prefill:
                free_req_slots[selected_dp_index] -= group_size
            insert_start_index = 0
            if cache_dp_index == selected_dp_index:
                insert_start_index = (matched_token_count + self.config.block_size - 1) // self.config.block_size
            self.prefix_cache.insert(prefix_hashes, selected_dp_index, start_index=insert_start_index)

        reqs_waiting_for_dp_index.clear()
