"""DP-local cache-affinity routing based on bounded token-prefix history.

The router owns this heuristic index. It records dispatch history rather than querying
the infer processes' radix trees, so stale entries can only affect placement, not KV
cache correctness. Prefill load uses remaining prompt tokens; other modes count requests.
"""

from __future__ import annotations

import os
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import xxhash

from lightllm.server.router.batch import Batch, Req
from lightllm.server.router.req_queue.base_queue import BaseQueue

from .base import DpBalancer


PrefixHash = Tuple[int, int]

DP_CACHE_AWARE_UNCACHED_COST_ENV = "LIGHTLLM_DP_CACHE_AWARE_UNCACHED_COST"
DP_CACHE_AWARE_REL_THRESHOLD_ENV = "LIGHTLLM_DP_CACHE_AWARE_REL_THRESHOLD"
DP_CACHE_AWARE_ABS_THRESHOLD_ENV = "LIGHTLLM_DP_CACHE_AWARE_ABS_THRESHOLD"
DP_CACHE_AWARE_CACHE_THRESHOLD_ENV = "LIGHTLLM_DP_CACHE_AWARE_CACHE_THRESHOLD"
DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV = "LIGHTLLM_DP_CACHE_AWARE_MIN_MATCHED_TOKENS"
CACHE_AWARE_MIN_MATCHED_TOKENS_ENV = "LIGHTLLM_CACHE_AWARE_MIN_MATCHED_TOKENS"
DP_CACHE_AWARE_MAX_ENTRIES_ENV = "LIGHTLLM_DP_CACHE_AWARE_MAX_ENTRIES"
DP_CACHE_AWARE_BLOCK_SIZE_ENV = "LIGHTLLM_DP_CACHE_AWARE_BLOCK_SIZE"
HOST_PREFIX_L2_ENABLE_ENV = "LIGHTLLM_ENABLE_HOST_PREFIX_L2"
HOST_PREFIX_L2_NODE_SHARED_ENV = "LIGHTLLM_HOST_PREFIX_L2_NODE_SHARED"
HOST_PREFIX_L2_MIN_TOKENS_ENV = "LIGHTLLM_HOST_PREFIX_L2_MIN_TOKENS"
HOST_PREFIX_L2_MIN_RESTORE_TOKENS_ENV = "LIGHTLLM_HOST_PREFIX_L2_MIN_RESTORE_TOKENS"
HOST_PREFIX_L2_MAX_RESTORE_PAGES_ENV = "LIGHTLLM_HOST_PREFIX_L2_MAX_RESTORE_PAGES"
DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD_ENV = "LIGHTLLM_DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD"
DP_CACHE_AWARE_SHARED_L2_H2D_COST_RATIO_ENV = "LIGHTLLM_DP_CACHE_AWARE_SHARED_L2_H2D_COST_RATIO"
DP_CACHE_AWARE_SHARED_L2_MIN_READY_PAGES_ENV = "LIGHTLLM_DP_CACHE_AWARE_SHARED_L2_MIN_READY_PAGES"


def _is_l2_flag_enabled(name: str) -> bool:
    """Match HostPrefixL2Config boolean flag parsing (strict ``== '1'``)."""
    return os.getenv(name, "0").strip() == "1"


def _read_nonneg_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = float(raw)
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0, got {raw!r}")
    return val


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


def _read_nonneg_int_env(names: Tuple[str, ...], default: int) -> int:
    for name in names:
        raw = os.getenv(name)
        if raw is None or raw.strip() == "":
            continue
        val = int(raw.strip())
        if val < 0:
            raise ValueError(f"{name} must be >= 0, got {raw!r}")
        return val
    return default


def _read_pos_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = int(raw.strip())
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {raw!r}")
    return val


def _effective_balance_rel_threshold(
    match_rate: float,
    cache_threshold: float,
    balance_rel_threshold: float,
) -> float:
    """Bound cache preference when a hit qualifies only via min_matched_tokens.

    Ratio-qualified hits (``match_rate > cache_threshold``) keep the full
    ``balance_rel_threshold``. Absolute-threshold-only hits scale the bonus
    linearly from ``1.0`` up to ``balance_rel_threshold`` so a small prefix
    match on a huge prompt cannot route onto a heavily overloaded rank.
    """
    if match_rate > cache_threshold or cache_threshold <= 0.0 or balance_rel_threshold <= 1.0:
        return balance_rel_threshold
    ratio = max(0.0, min(1.0, match_rate / cache_threshold))
    return 1.0 + (balance_rel_threshold - 1.0) * ratio


def _min_qualifying_tokens(prompt_tokens: int, cache_threshold: float, min_matched_tokens: int) -> int:
    """Return a safe lower bound on matched tokens that can qualify as a cache hit."""
    if prompt_tokens <= 0:
        return 1
    # Use int(prompt_tokens * cache_threshold) rather than +1 so IEEE-754 rounding
    # (where matched / prompt_tokens > cache_threshold yet prompt_tokens * cache_threshold
    # rounds up to matched) never skips a strictly qualifying block; callers still enforce
    # strict ``matched / prompt_tokens > cache_threshold``.
    ratio_floor = max(1, int(prompt_tokens * cache_threshold))
    if min_matched_tokens > 0:
        return min(ratio_floor, min_matched_tokens)
    return ratio_floor


def _resolve_shared_l2_from_args(args, dp_size_in_node: int, run_mode: str) -> Tuple[bool, int]:
    """Mirror HostPrefixL2Manager fail-closed eligibility checks on router ``args``."""
    default_big_page_tokens = 8192
    if run_mode != "prefill" or dp_size_in_node <= 1:
        return False, default_big_page_tokens
    if args is None:
        return True, default_big_page_tokens

    tp = int(getattr(args, "tp", 1) or 1)
    dp = int(getattr(args, "dp", 1) or 1)
    if dp > 0 and tp > 0 and (tp // dp) > 1:
        return False, default_big_page_tokens
    if getattr(args, "enable_cpu_cache", False):
        return False, default_big_page_tokens
    if getattr(args, "enable_prompt_logprobs", False) or getattr(args, "enable_return_routed_experts", False):
        return False, default_big_page_tokens

    has_linear_att = hasattr(args, "linear_att_hash_page_size") or hasattr(args, "linear_att_page_block_num")
    block_num = 0
    if has_linear_att:
        hash_page_size = int(getattr(args, "linear_att_hash_page_size", 0) or 0)
        block_num = int(getattr(args, "linear_att_page_block_num", 0) or 0)
        big_page_tokens = hash_page_size * block_num
    else:
        big_page_tokens = default_big_page_tokens

    max_req_total_len = int(getattr(args, "max_req_total_len", 0) or 0)
    max_total_token_num = int(getattr(args, "max_total_token_num", 0) or 0)
    if (
        big_page_tokens <= 0
        or (max_req_total_len > 0 and big_page_tokens > max_req_total_len)
        or (max_total_token_num > 0 and big_page_tokens > max_total_token_num)
        or (has_linear_att and max_req_total_len <= 0 and max_total_token_num <= 0 and block_num >= 10_000_000)
    ):
        return False, default_big_page_tokens
    return True, big_page_tokens


def _compute_shared_l2_aligned_tokens(
    input_len: int,
    node_matched_tokens: int,
    *,
    big_page_tokens: int,
    min_tokens: int,
    min_restore_tokens: int,
    max_restore_pages: int = 0,
) -> int:
    """Return node-wide big-page-aligned tokens in Shared L2, or 0 if ineligible.

    Per-candidate ``max_restore_pages`` capping is applied relative to each candidate rank's
    ``base_aligned`` inside :func:`_shared_l2_effective_hit_and_restore` (passing ``max_restore_pages``
    here is kept only for optional callers checking cold-rank single-tx capacity).
    """
    if big_page_tokens <= 0 or input_len < min_tokens or input_len <= 1 or node_matched_tokens <= 0:
        return 0
    raw_cap = min(input_len - 1, node_matched_tokens)
    aligned = (raw_cap // big_page_tokens) * big_page_tokens
    if max_restore_pages > 0:
        aligned = min(aligned, max_restore_pages * big_page_tokens)
    if aligned < min_restore_tokens:
        return 0
    return aligned


def _shared_l2_effective_hit_and_restore(
    input_len: int,
    hbm_matched: int,
    shared_l2_aligned: int,
    *,
    big_page_tokens: int,
    min_tokens: int,
    min_restore_tokens: int,
    max_restore_pages: int = 0,
) -> Tuple[int, int]:
    """Return ``(effective_cached_tokens, l2_restored_tokens)`` for one request on a candidate rank."""
    hbm_hit = min(max(0, input_len), max(0, hbm_matched))
    if shared_l2_aligned <= 0 or big_page_tokens <= 0 or input_len < min_tokens or input_len <= 1:
        return hbm_hit, 0
    # HostPrefixL2 restores from the big-page boundary at/below local HBM match up to
    # min(max_len, base_aligned + max_restore_pages * big_page_tokens).
    base_aligned = (hbm_hit // big_page_tokens) * big_page_tokens
    target = min(input_len - 1, shared_l2_aligned)
    target = (target // big_page_tokens) * big_page_tokens
    if max_restore_pages > 0:
        target = min(target, base_aligned + max_restore_pages * big_page_tokens)
    if target <= base_aligned or (target - hbm_hit) < min_restore_tokens:
        return hbm_hit, 0
    return target, target - base_aligned


def _shared_l2_req_work(
    input_len: int,
    hbm_matched: int,
    shared_l2_aligned: int,
    config: "DpCacheAwareConfig",
    *,
    max_restore_pages: Optional[int] = None,
) -> Tuple[int, int]:
    """Return ``(projected_work_tokens, l2_restored_tokens)`` for one request on a candidate rank."""
    eff_max_pages = config.shared_l2_max_restore_pages if max_restore_pages is None else max_restore_pages
    eff_hit, l2_restored = _shared_l2_effective_hit_and_restore(
        input_len,
        hbm_matched,
        shared_l2_aligned,
        big_page_tokens=config.shared_l2_big_page_tokens,
        min_tokens=config.shared_l2_min_tokens,
        min_restore_tokens=config.shared_l2_min_restore_tokens,
        max_restore_pages=eff_max_pages,
    )
    uncached = max(1, input_len - eff_hit)
    if l2_restored > 0 and config.shared_l2_h2d_cost_ratio > 0.0:
        h2d_cost = max(1, int(round(l2_restored * config.shared_l2_h2d_cost_ratio)))
        return min(max(1, input_len), uncached + h2d_cost), l2_restored
    return uncached, l2_restored


def _maybe_create_shared_l2_status_reader():
    """Return a lock-free NodeSharedL2StatusReader if available, else None."""
    try:
        from lightllm.common.kv_cache.host_prefix_l2 import NodeSharedL2StatusReader
    except Exception:
        return None
    try:
        return NodeSharedL2StatusReader()
    except Exception:
        return None


def _req_tracking_key(req) -> Tuple[int, object]:
    return (id(req), getattr(req, "request_id", None))


def _shared_l2_group_work(
    req_group: List[Req],
    hbm_matched: int,
    shared_l2_aligned: int,
    config: "DpCacheAwareConfig",
    *,
    max_restore_pages: Optional[int] = None,
) -> Tuple[int, int]:
    """Return ``(total_group_work_tokens, total_l2_restored_tokens)`` for a request group."""
    total_work = 0
    total_restored = 0
    for req in req_group:
        req_work, req_restored = _shared_l2_req_work(
            req.input_len, hbm_matched, shared_l2_aligned, config, max_restore_pages=max_restore_pages
        )
        total_work += req_work
        total_restored += req_restored
    return total_work, total_restored


@dataclass(slots=True)
class DpCacheAwareConfig:
    cache_threshold: float = 0.5
    balance_rel_threshold: float = 1.8
    # DeepSeek-V4 prompt-cache entries are reusable only at 256-token boundaries.
    block_size: int = 256
    max_cache_entries: int = 1_000_000
    evict_entries: int = 10_000
    use_uncached_cost: bool = False
    min_matched_tokens: int = 0
    # Additive token-load difference floor (prefill mode only; ignored in decode request-count mode):
    # a warm DP owner is only overridden when BOTH relative load exceeds balance_rel_threshold
    # AND (cache_proj - least_proj) > balance_abs_threshold. In legacy mode (use_uncached_cost=False),
    # idle-rank-first precedence still runs before the busy-cluster overload check.
    balance_abs_threshold: int = field(default=0, kw_only=True)
    # Opt-in Node-Shared Host-DRAM L2 aware balancing (default OFF).
    shared_l2_enabled: bool = False
    shared_l2_rel_threshold: float = 1.35
    shared_l2_big_page_tokens: int = 8192
    shared_l2_min_tokens: int = 32_768
    shared_l2_min_restore_tokens: int = 8192
    shared_l2_max_restore_pages: int = 64
    shared_l2_h2d_cost_ratio: float = 0.01
    # Minimum backend ready_pages before Shared-L2 spillover activates (prevents premature scattering
    # on the very first single spilled page; env-configured production defaults to 64).
    shared_l2_min_ready_pages: int = field(default=1, kw_only=True)
    # Hybrid attention hash page size (tokens/block) used to map req.hybrid_token_hash_list to
    # Shared-L2 big-page keys for lock-free Bloom residency verification (0 disables probe).
    shared_l2_hash_page_size: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        if self.shared_l2_rel_threshold <= 0.0:
            raise ValueError(f"shared_l2_rel_threshold must be > 0, got {self.shared_l2_rel_threshold!r}")
        if self.shared_l2_h2d_cost_ratio < 0.0:
            raise ValueError(f"shared_l2_h2d_cost_ratio must be >= 0, got {self.shared_l2_h2d_cost_ratio!r}")
        if self.shared_l2_min_ready_pages < 1:
            raise ValueError(f"shared_l2_min_ready_pages must be >= 1, got {self.shared_l2_min_ready_pages!r}")
        if self.shared_l2_hash_page_size < 0:
            raise ValueError(f"shared_l2_hash_page_size must be >= 0, got {self.shared_l2_hash_page_size!r}")
        if self.shared_l2_enabled:
            if self.shared_l2_big_page_tokens < 1:
                raise ValueError(f"shared_l2_big_page_tokens must be >= 1, got {self.shared_l2_big_page_tokens!r}")
            if self.shared_l2_min_tokens < 0:
                raise ValueError(f"shared_l2_min_tokens must be >= 0, got {self.shared_l2_min_tokens!r}")
            if self.shared_l2_min_restore_tokens < 1:
                raise ValueError(
                    f"shared_l2_min_restore_tokens must be >= 1, got {self.shared_l2_min_restore_tokens!r}"
                )
            if self.shared_l2_max_restore_pages < 0:
                raise ValueError(
                    f"shared_l2_max_restore_pages must be >= 0, got {self.shared_l2_max_restore_pages!r}"
                )


class TokenPrefixCache:
    """Bounded LRU mapping from cumulative token-prefix hashes to local DP owner bitmasks."""

    def __init__(
        self,
        block_size: int,
        max_entries: int,
        evict_entries: int,
        *,
        track_committed: bool = False,
    ) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if max_entries < 0:
            raise ValueError(f"max_entries must be >= 0, got {max_entries}")
        if evict_entries < 1:
            raise ValueError(f"evict_entries must be >= 1, got {evict_entries}")
        self.block_size = block_size
        self.max_entries = max_entries
        self.evict_entries = evict_entries
        self.track_committed = bool(track_committed)
        # Maps cumulative prefix hash -> bitmask of owning local DP ranks (1 << dp_index).
        self._prefix_to_dp: OrderedDict[int, int] = OrderedDict()
        # Maps cumulative prefix hash -> bitmask of DP ranks that have *completed* prefill for this prefix.
        # Populated only when track_committed=True so default-OFF mode pays zero extra memory/CPU.
        self._prefix_to_committed_dp: Dict[int, int] = {}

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

    def has_owner(self, prefix_hash: int, dp_index: int) -> bool:
        """Return True if ``prefix_hash`` is currently indexed with ``dp_index`` as an owner."""
        if dp_index < 0:
            return False
        return bool(self._prefix_to_dp.get(prefix_hash, 0) & (1 << dp_index))

    def match_owners(
        self,
        prefix_hashes: List[PrefixHash],
        allowed_dp_mask: Optional[int] = None,
        min_token_count: int = 1,
    ) -> Tuple[int, int]:
        """Return ``(owner_mask, token_count)`` for the deepest matched prefix block."""
        if not prefix_hashes or allowed_dp_mask == 0:
            return 0, 0
        floor_idx = max(0, (min_token_count - 1) // self.block_size) if min_token_count > 0 else 0
        if floor_idx >= len(prefix_hashes):
            return 0, 0
        for idx in range(len(prefix_hashes) - 1, floor_idx - 1, -1):
            prefix_hash, token_count = prefix_hashes[idx]
            owner_mask = self._prefix_to_dp.get(prefix_hash)
            if owner_mask is None:
                continue
            if allowed_dp_mask is not None:
                owner_mask &= allowed_dp_mask
                if not owner_mask:
                    continue
            self._prefix_to_dp.move_to_end(prefix_hash)
            return owner_mask, token_count
        return 0, 0

    def match_all_owners(
        self,
        prefix_hashes: List[PrefixHash],
        allowed_dp_mask: int,
        min_token_count: int = 1,
    ) -> Dict[int, int]:
        """Return ``{dp_index: deepest_matched_tokens}`` for every allowed DP owning ``>= min_token_count``."""
        if not prefix_hashes or allowed_dp_mask == 0:
            return {}
        floor_idx = max(0, (min_token_count - 1) // self.block_size) if min_token_count > 0 else 0
        if floor_idx >= len(prefix_hashes):
            return {}

        dp_to_tokens: Dict[int, int] = {}
        remaining = allowed_dp_mask
        prefix_to_dp = self._prefix_to_dp
        for idx in range(len(prefix_hashes) - 1, floor_idx - 1, -1):
            prefix_hash, token_count = prefix_hashes[idx]
            owner_mask = prefix_to_dp.get(prefix_hash)
            if not owner_mask:
                continue
            matched = owner_mask & remaining
            if not matched:
                continue
            prefix_to_dp.move_to_end(prefix_hash)
            m = matched
            while m:
                lsb = m & -m
                dp_to_tokens[lsb.bit_length() - 1] = token_count
                m ^= lsb
            remaining &= ~matched
            if not remaining:
                break
        return dp_to_tokens

    def match_committed_owners(
        self,
        prefix_hashes: List[PrefixHash],
        allowed_dp_mask: Optional[int] = None,
        min_token_count: int = 1,
    ) -> Tuple[int, int]:
        """Return ``(owner_mask, token_count)`` for the deepest *committed* prefix block."""
        if not prefix_hashes or allowed_dp_mask == 0 or not self._prefix_to_committed_dp:
            return 0, 0
        floor_idx = max(0, (min_token_count - 1) // self.block_size) if min_token_count > 0 else 0
        if floor_idx >= len(prefix_hashes):
            return 0, 0
        committed_map = self._prefix_to_committed_dp
        prefix_to_dp = self._prefix_to_dp
        for idx in range(len(prefix_hashes) - 1, floor_idx - 1, -1):
            prefix_hash, token_count = prefix_hashes[idx]
            owner_mask = committed_map.get(prefix_hash)
            if not owner_mask:
                continue
            if allowed_dp_mask is not None:
                owner_mask &= allowed_dp_mask
                if not owner_mask:
                    continue
            if prefix_hash in prefix_to_dp:
                prefix_to_dp.move_to_end(prefix_hash)
            return owner_mask, token_count
        return 0, 0

    def match(self, prefix_hashes: List[PrefixHash]) -> Tuple[Optional[int], int]:
        owner_mask, token_count = self.match_owners(prefix_hashes)
        if not owner_mask:
            return None, 0
        # Return lowest-index owning DP rank deterministically for single-owner callers.
        return (owner_mask & -owner_mask).bit_length() - 1, token_count

    def insert(
        self,
        prefix_hashes: List[PrefixHash],
        dp_index: int,
        start_index: int = 0,
        *,
        committed: bool = True,
    ) -> None:
        if dp_index < 0:
            raise ValueError(f"dp_index must be >= 0, got {dp_index}")
        bit = 1 << dp_index
        write_committed = self.track_committed and committed
        for prefix_index in range(start_index, len(prefix_hashes)):
            prefix_hash = prefix_hashes[prefix_index][0]
            self._prefix_to_dp[prefix_hash] = self._prefix_to_dp.get(prefix_hash, 0) | bit
            self._prefix_to_dp.move_to_end(prefix_hash)
            if write_committed:
                self._prefix_to_committed_dp[prefix_hash] = self._prefix_to_committed_dp.get(prefix_hash, 0) | bit

        if len(self._prefix_to_dp) > self.max_entries:
            evict_count = len(self._prefix_to_dp) - self.max_entries + self.evict_entries
            has_committed = bool(self._prefix_to_committed_dp)
            for _ in range(min(evict_count, len(self._prefix_to_dp))):
                evicted_hash, _ = self._prefix_to_dp.popitem(last=False)
                if has_committed:
                    self._prefix_to_committed_dp.pop(evicted_hash, None)

    def mark_committed(self, prefix_hashes: List[PrefixHash], dp_index: int) -> None:
        """Promote previously inserted prefix hashes on ``dp_index`` to committed status."""
        if not self.track_committed or dp_index < 0 or not prefix_hashes:
            return
        bit = 1 << dp_index
        prefix_to_dp = self._prefix_to_dp
        committed_map = self._prefix_to_committed_dp
        for prefix_hash, _ in prefix_hashes:
            if prefix_hash in prefix_to_dp:
                committed_map[prefix_hash] = committed_map.get(prefix_hash, 0) | bit

    def clear_committed(self) -> None:
        """Invalidate all committed markers (e.g. after backend L2 flush/generation bump)."""
        self._prefix_to_committed_dp.clear()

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
        args=None,
        shared_l2_status_reader=None,
    ) -> None:
        super().__init__(dp_size_in_node, inner_queues)
        self.run_mode = run_mode
        if args is None and inner_queues:
            args = getattr(inner_queues[0], "args", None)
        env_configured = config is None
        if config is None:
            use_uncached_cost = _read_bool_env(DP_CACHE_AWARE_UNCACHED_COST_ENV, False)
            default_min_matched = 4096 if use_uncached_cost else 0
            max_cache_entries = _read_nonneg_int_env((DP_CACHE_AWARE_MAX_ENTRIES_ENV,), 1_000_000)
            evict_entries = min(10_000, max(1, max_cache_entries // 10))
            shared_l2_env_on = _is_l2_flag_enabled(HOST_PREFIX_L2_ENABLE_ENV) and _is_l2_flag_enabled(
                HOST_PREFIX_L2_NODE_SHARED_ENV
            )
            if shared_l2_env_on:
                shared_l2_ok, shared_l2_big_page_tokens = _resolve_shared_l2_from_args(
                    args, dp_size_in_node, run_mode
                )
            else:
                shared_l2_ok, shared_l2_big_page_tokens = False, 8192
            # Parse/validate shared-L2 knobs ONLY when Node-Shared L2 is actually enabled
            # so malformed unused env vars can never break default-OFF/private/CP startup.
            if shared_l2_ok:
                shared_l2_rel_threshold = _read_pos_float_env(DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD_ENV, 1.35)
                shared_l2_h2d_cost_ratio = _read_nonneg_float_env(DP_CACHE_AWARE_SHARED_L2_H2D_COST_RATIO_ENV, 0.01)
                shared_l2_min_tokens = max(0, int(os.getenv(HOST_PREFIX_L2_MIN_TOKENS_ENV, "32768") or "32768"))
                shared_l2_min_restore_tokens = max(
                    1, int(os.getenv(HOST_PREFIX_L2_MIN_RESTORE_TOKENS_ENV, "8192") or "8192")
                )
                shared_l2_max_restore_pages = max(
                    1, int(os.getenv(HOST_PREFIX_L2_MAX_RESTORE_PAGES_ENV, "64") or "64")
                )
                shared_l2_min_ready_pages = _read_pos_int_env(DP_CACHE_AWARE_SHARED_L2_MIN_READY_PAGES_ENV, 64)
                shared_l2_hash_page_size = int(getattr(args, "linear_att_hash_page_size", 0) or 0) if args is not None else 0
            else:
                shared_l2_rel_threshold = 1.35
                shared_l2_h2d_cost_ratio = 0.01
                shared_l2_min_tokens = 32_768
                shared_l2_min_restore_tokens = 8192
                shared_l2_max_restore_pages = 64
                shared_l2_min_ready_pages = 1
                shared_l2_hash_page_size = 0
            config = DpCacheAwareConfig(
                cache_threshold=_read_unit_float_env(DP_CACHE_AWARE_CACHE_THRESHOLD_ENV, 0.5),
                balance_rel_threshold=_read_pos_float_env(DP_CACHE_AWARE_REL_THRESHOLD_ENV, 1.8),
                balance_abs_threshold=_read_nonneg_int_env((DP_CACHE_AWARE_ABS_THRESHOLD_ENV,), 0),
                block_size=_read_pos_int_env(DP_CACHE_AWARE_BLOCK_SIZE_ENV, 256),
                max_cache_entries=max_cache_entries,
                evict_entries=evict_entries,
                use_uncached_cost=use_uncached_cost,
                min_matched_tokens=_read_nonneg_int_env(
                    (DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV, CACHE_AWARE_MIN_MATCHED_TOKENS_ENV),
                    default_min_matched,
                ),
                shared_l2_enabled=shared_l2_ok,
                shared_l2_rel_threshold=shared_l2_rel_threshold,
                shared_l2_big_page_tokens=shared_l2_big_page_tokens,
                shared_l2_min_tokens=shared_l2_min_tokens,
                shared_l2_min_restore_tokens=shared_l2_min_restore_tokens,
                shared_l2_max_restore_pages=shared_l2_max_restore_pages,
                shared_l2_h2d_cost_ratio=shared_l2_h2d_cost_ratio,
                shared_l2_min_ready_pages=shared_l2_min_ready_pages,
                shared_l2_hash_page_size=shared_l2_hash_page_size,
            )
        self.config = config
        self._env_configured = env_configured
        self.prefix_cache = TokenPrefixCache(
            block_size=self.config.block_size,
            max_entries=self.config.max_cache_entries,
            evict_entries=self.config.evict_entries,
            track_committed=self.config.shared_l2_enabled,
        )
        # Track in-flight dispatches so prefixes are promoted to L2-committed status only after
        # completion (preserving S1 in-flight coalescing on the owner rank while prefill is running).
        self._inflight_dispatches: OrderedDict[Tuple[int, object], Tuple[object, int, List[PrefixHash], int, bool]] = (
            OrderedDict()
        )
        self._shared_l2_last_stamp: Optional[Tuple[int, int]] = None
        if shared_l2_status_reader is not None:
            self._shared_l2_status_reader = shared_l2_status_reader
        elif env_configured and self.config.shared_l2_enabled:
            self._shared_l2_status_reader = _maybe_create_shared_l2_status_reader()
        else:
            self._shared_l2_status_reader = None

    def close(self) -> None:
        reader = self._shared_l2_status_reader
        self._shared_l2_status_reader = None
        if reader is not None and hasattr(reader, "close"):
            try:
                reader.close()
            except Exception:
                pass

    def _get_shared_l2_ready_pages(self) -> int:
        """Return backend ready_pages (>0), -1 for explicit test config without reader, or 0 (fail-closed)."""
        reader = self._shared_l2_status_reader
        if reader is None:
            # Fail closed in env-configured production mode if the status reader could not be created;
            # only allow reader-less operation for explicit config= unit tests.
            return 0 if self._env_configured else -1
        try:
            status = reader.get_status()
        except Exception:
            return 0
        if not isinstance(status, dict) or int(status.get("active", 0)) != 1:
            return 0
        gen = status.get("generation")
        if gen is not None:
            stamp = (int(status.get("incarnation", 0) or 0), int(gen))
            if self._shared_l2_last_stamp is not None and stamp != self._shared_l2_last_stamp:
                self.prefix_cache.clear_committed()
            self._shared_l2_last_stamp = stamp
        return max(0, int(status.get("ready_pages", 0)))

    def _probe_verified_shared_l2_tokens(self, req: Req, max_tokens: int) -> Optional[int]:
        """Verify actual Shared-L2 big-page residency via the reader's lock-free Bloom filter when available."""
        reader = self._shared_l2_status_reader
        if reader is None or max_tokens <= 0:
            return None
        probe_fn = getattr(reader, "match_verified_ready_tokens", None)
        if probe_fn is None:
            return None
        hash_page_size = self.config.shared_l2_hash_page_size
        big_page_tokens = self.config.shared_l2_big_page_tokens
        if hash_page_size <= 0 or big_page_tokens <= 0 or (big_page_tokens % hash_page_size) != 0:
            return None
        hash_list = getattr(req, "hybrid_token_hash_list", None)
        if hash_list is None:
            return None
        if int(getattr(hash_list, "size", 0) or 0) <= 0:
            return 0
        try:
            block_hashs = hash_list.get_all()
            if not block_hashs:
                return 0
            return probe_fn(
                block_hashs,
                hash_page_size,
                big_page_tokens // hash_page_size,
                max_tokens,
            )
        except Exception:
            return None

    def _reconcile_inflight_dispatches(self, current_batch: Optional[Batch]) -> None:
        """Promote completed in-flight dispatches to committed prefix status; drop aborted/recycled ones."""
        if not self._inflight_dispatches:
            return
        active_reqs: Dict[Tuple[int, object], object] = {}
        for queue in self.inner_queues:
            for req in queue.waiting_req_list:
                active_reqs[_req_tracking_key(req)] = req
        if current_batch is not None:
            for req in current_batch.reqs:
                active_reqs[_req_tracking_key(req)] = req

        for req_key, (req_obj, dp_index, track_hashes, input_len, was_aborted) in list(
            self._inflight_dispatches.items()
        ):
            live_req = active_reqs.get(req_key)
            if live_req is not None:
                if getattr(live_req, "is_aborted", False):
                    if not was_aborted:
                        self._inflight_dispatches[req_key] = (req_obj, dp_index, track_hashes, input_len, True)
                    continue
                cur_kv = int(getattr(live_req, "shm_cur_kv_len", 0) or 0)
                if input_len > 0 and cur_kv >= input_len:
                    self._inflight_dispatches.pop(req_key, None)
                    self.prefix_cache.mark_committed(track_hashes, dp_index)
                continue

            self._inflight_dispatches.pop(req_key, None)
            same_req_identity = getattr(req_obj, "request_id", None) == req_key[1]
            aborted = was_aborted or bool(getattr(req_obj, "is_aborted", False))
            # Promote on disappearance only when identity still matches and the request was not aborted;
            # drop conservatively if ShmReqManager already recycled the pooled Req slot.
            if same_req_identity and not aborted:
                self.prefix_cache.mark_committed(track_hashes, dp_index)

    def _record_inflight_dispatch(self, req: Req, dp_index: int, prefix_hashes: List[PrefixHash]) -> None:
        if not prefix_hashes:
            return
        # HostPrefixL2 never spills prefixes of requests shorter than min_tokens
        # (InferenceContext._get_req_l2_spill_bounds), so they must not become L2-committed
        # restore credit for later longer requests routed to cold sibling ranks.
        if int(req.input_len) < self.config.shared_l2_min_tokens:
            return
        big_page_tokens = self.config.shared_l2_big_page_tokens
        if big_page_tokens > 0 and big_page_tokens % self.prefix_cache.block_size == 0:
            track_hashes = [ph for ph in prefix_hashes if ph[1] % big_page_tokens == 0]
            if not track_hashes:
                return
        else:
            track_hashes = prefix_hashes
        req_key = _req_tracking_key(req)
        self._inflight_dispatches[req_key] = (
            req,
            dp_index,
            track_hashes,
            int(req.input_len),
            bool(getattr(req, "is_aborted", False)),
        )
        self._inflight_dispatches.move_to_end(req_key)
        max_tracked = max(4096, 8 * sum(max(1, int(getattr(q, "running_max_req_size", 64))) for q in self.inner_queues))
        while len(self._inflight_dispatches) > max_tracked:
            self._inflight_dispatches.popitem(last=False)

    def assign_reqs_to_dp(self, current_batch: Batch, reqs_waiting_for_dp_index: List[List[Req]]) -> None:
        if not reqs_waiting_for_dp_index:
            return

        prefill = self.run_mode == "prefill"
        shared_l2_active = prefill and self.dp_size_in_node > 1 and self.config.shared_l2_enabled
        if shared_l2_active:
            self._reconcile_inflight_dispatches(current_batch)
            shared_l2_ready_pages = self._get_shared_l2_ready_pages()
            shared_l2_backend_ready = (
                shared_l2_ready_pages < 0
                or shared_l2_ready_pages >= self.config.shared_l2_min_ready_pages
            )
            if shared_l2_ready_pages > 0:
                eff_max_restore_pages = (
                    min(self.config.shared_l2_max_restore_pages, shared_l2_ready_pages)
                    if self.config.shared_l2_max_restore_pages > 0
                    else shared_l2_ready_pages
                )
            else:
                eff_max_restore_pages = self.config.shared_l2_max_restore_pages
        else:
            shared_l2_backend_ready = False
            eff_max_restore_pages = self.config.shared_l2_max_restore_pages
        use_uncached_cost = prefill and (self.config.use_uncached_cost or shared_l2_active)
        all_dp_indexes = range(self.dp_size_in_node)
        all_node_dp_mask = (1 << self.dp_size_in_node) - 1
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

            allowed_dp_mask = 0
            for dp in dp_indexes:
                allowed_dp_mask |= 1 << dp

            cache_dp_index = None
            dp_to_matched_tokens: Dict[int, int] = {}
            raw_matches: Dict[int, int] = {}
            matched_token_count = 0
            eff_rel_threshold = self.config.balance_rel_threshold
            shared_l2_aligned = 0
            if not first_req.sample_params.disable_prompt_cache and first_req.input_len > 0:
                min_tok = _min_qualifying_tokens(
                    first_req.input_len, self.config.cache_threshold, self.config.min_matched_tokens
                )
                if shared_l2_active and shared_l2_backend_ready and first_req.input_len >= self.config.shared_l2_min_tokens:
                    l2_floor_tok = max(self.config.shared_l2_big_page_tokens, self.config.shared_l2_min_restore_tokens)
                    _, node_best_matched = self.prefix_cache.match_committed_owners(
                        prefix_hashes,
                        allowed_dp_mask=all_node_dp_mask,
                        min_token_count=l2_floor_tok,
                    )
                    if node_best_matched > 0:
                        verified_l2_tokens = self._probe_verified_shared_l2_tokens(first_req, node_best_matched)
                        if verified_l2_tokens is not None:
                            node_best_matched = min(node_best_matched, verified_l2_tokens)
                    # Do NOT clip by max_restore_pages from root 0 here; per-candidate capping
                    # relative to base_aligned happens inside _shared_l2_effective_hit_and_restore.
                    shared_l2_aligned = _compute_shared_l2_aligned_tokens(
                        first_req.input_len,
                        node_best_matched,
                        big_page_tokens=self.config.shared_l2_big_page_tokens,
                        min_tokens=self.config.shared_l2_min_tokens,
                        min_restore_tokens=self.config.shared_l2_min_restore_tokens,
                        max_restore_pages=0,
                    )

                # When shared_l2_aligned > 0, include sub-page partial HBM matches (< big_page_tokens)
                # so the (target - hbm_hit >= min_restore_tokens) gate matches HostPrefixL2Manager exactly.
                match_min_tok = 1 if shared_l2_aligned > 0 else min_tok
                raw_matches = self.prefix_cache.match_all_owners(
                    prefix_hashes, allowed_dp_mask=allowed_dp_mask, min_token_count=match_min_tok
                )
                for dp, tok in raw_matches.items():
                    rate = tok / first_req.input_len
                    if rate > self.config.cache_threshold or (
                        self.config.min_matched_tokens > 0 and tok >= self.config.min_matched_tokens
                    ):
                        dp_to_matched_tokens[dp] = tok

                if shared_l2_aligned > 0:
                    # With Node-Shared Host-DRAM L2, any sibling rank can recover ``shared_l2_aligned``
                    # tokens via ~6ms H2D. Keep light HBM affinity only for pure-HBM owners that need
                    # no L2 restore; spill to the least-projected-load sibling once overloaded.
                    cap_rel = min(self.config.balance_rel_threshold, self.config.shared_l2_rel_threshold)
                    best_rank = None
                    tied_candidates: List[Tuple[int, int, float]] = []
                    for dp, tok in raw_matches.items():
                        # Only ranks holding at least ``shared_l2_aligned`` in local HBM beat a cold
                        # sibling's Shared-L2 restore and deserve pure-HBM affinity.
                        if tok < shared_l2_aligned:
                            continue
                        dp_work, dp_l2_restored = _shared_l2_group_work(
                            req_group,
                            tok,
                            shared_l2_aligned,
                            self.config,
                            max_restore_pages=eff_max_restore_pages,
                        )
                        if dp_l2_restored > 0:
                            continue
                        rate = tok / first_req.input_len
                        dp_rel = _effective_balance_rel_threshold(rate, self.config.cache_threshold, cap_rel)
                        dp_proj = total_load_per_dp[dp] + dp_work
                        rank = (1, dp_proj / max(1e-9, dp_rel), dp_proj, -tok)
                        if best_rank is None or rank < best_rank:
                            best_rank = rank
                            tied_candidates = [(dp, tok, dp_rel)]
                        elif rank == best_rank:
                            tied_candidates.append((dp, tok, dp_rel))
                    if tied_candidates:
                        cache_dp_index, matched_token_count, eff_rel_threshold = random.choice(tied_candidates)
                elif dp_to_matched_tokens:
                    # In prefill mode, match PD Master PromptCacheTree's >=95% max-match owner
                    # filter so shallow shared-system-prompt ranks cannot bypass balance_rel_threshold
                    # and hijack deep multi-turn HBM/Host-L2 prefix owners. Keep decode mode unchanged.
                    min_near_longest = (max(dp_to_matched_tokens.values()) * 0.95) if prefill else 0.0
                    best_rank = None
                    tied_candidates = []
                    for dp, tok in dp_to_matched_tokens.items():
                        if prefill and tok < min_near_longest:
                            continue
                        rate = tok / first_req.input_len
                        dp_rel = _effective_balance_rel_threshold(
                            rate, self.config.cache_threshold, self.config.balance_rel_threshold
                        )
                        dp_work = (
                            sum(max(1, req.input_len - min(req.input_len, tok)) for req in req_group)
                            if use_uncached_cost
                            else group_load
                        )
                        dp_proj = total_load_per_dp[dp] + dp_work
                        idle_rank = 0 if (not use_uncached_cost and total_load_per_dp[dp] == 0) else 1
                        rank = (idle_rank, dp_proj / max(1e-9, dp_rel), dp_proj, -tok)
                        if best_rank is None or rank < best_rank:
                            best_rank = rank
                            tied_candidates = [(dp, tok, dp_rel)]
                        elif rank == best_rank:
                            tied_candidates.append((dp, tok, dp_rel))
                    cache_dp_index, matched_token_count, eff_rel_threshold = random.choice(tied_candidates)

            def _uncached_group_load(dp: int) -> int:
                matched = dp_to_matched_tokens.get(dp, 0)
                if matched > 0:
                    return sum(max(1, req.input_len - min(req.input_len, matched)) for req in req_group)
                return group_load

            def _pick_fallback_dp(candidates: List[int]) -> int:
                if prefill and dp_to_matched_tokens and len(candidates) > 1:
                    best_fb_tok = max(dp_to_matched_tokens.get(dp, 0) for dp in candidates)
                    if best_fb_tok > 0:
                        candidates = [dp for dp in candidates if dp_to_matched_tokens.get(dp, 0) == best_fb_tok]
                return random.choice(candidates)
            idle_dp_indexes = [dp for dp in dp_indexes if total_load_per_dp[dp] == 0]
            if shared_l2_aligned > 0:
                if cache_dp_index is not None and cache_dp_index in idle_dp_indexes:
                    selected_dp_index = cache_dp_index
                else:
                    # Pick the sibling with lowest projected post-L2 load (accounting for partial HBM hits
                    # and post-L2 remaining uncached tokens + H2D cost instead of full input_len).
                    best_sibling_key: Optional[Tuple[int, int]] = None
                    tied_siblings: List[int] = []
                    best_sibling_proj = 0
                    for dp in dp_indexes:
                        dp_work, _ = _shared_l2_group_work(
                            req_group,
                            raw_matches.get(dp, 0),
                            shared_l2_aligned,
                            self.config,
                            max_restore_pages=eff_max_restore_pages,
                        )
                        dp_proj = total_load_per_dp[dp] + dp_work
                        key = (dp_proj, total_load_per_dp[dp])
                        if best_sibling_key is None or key < best_sibling_key:
                            best_sibling_key = key
                            best_sibling_proj = dp_proj
                            tied_siblings = [dp]
                        elif key == best_sibling_key:
                            tied_siblings.append(dp)
                    least_loaded_dp_index = random.choice(tied_siblings)
                    if cache_dp_index is None:
                        selected_dp_index = least_loaded_dp_index
                    else:
                        cache_work, _ = _shared_l2_group_work(
                            req_group,
                            matched_token_count,
                            shared_l2_aligned,
                            self.config,
                            max_restore_pages=eff_max_restore_pages,
                        )
                        cache_projected_load = total_load_per_dp[cache_dp_index] + cache_work
                        abs_threshold = self.config.balance_abs_threshold if prefill else 0
                        if cache_projected_load > best_sibling_proj * eff_rel_threshold and (
                            abs_threshold <= 0 or (cache_projected_load - best_sibling_proj) > abs_threshold
                        ):
                            selected_dp_index = least_loaded_dp_index
                        else:
                            selected_dp_index = cache_dp_index
            elif use_uncached_cost:
                cache_group_load = (
                    sum(max(1, req.input_len - min(req.input_len, matched_token_count)) for req in req_group)
                    if cache_dp_index is not None
                    else group_load
                )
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
                    fallback_pool = [dp for dp in dp_indexes if dp != cache_dp_index]
                    if not fallback_pool:
                        selected_dp_index = cache_dp_index
                    else:
                        # Select the lowest projected uncached-cost fallback across all alternative
                        # ranks (so a lightly loaded shallow warm owner can beat an idle cold rank),
                        # breaking ties by highest matched tokens then random.
                        fb_projs = {dp: total_load_per_dp[dp] + _uncached_group_load(dp) for dp in fallback_pool}
                        least_projected_load = min(fb_projs.values())
                        best_fb_dps = [dp for dp, proj in fb_projs.items() if proj == least_projected_load]
                        least_loaded_dp_index = _pick_fallback_dp(best_fb_dps)
                        cache_projected_load = total_load_per_dp[cache_dp_index] + cache_group_load
                        abs_threshold = self.config.balance_abs_threshold if prefill else 0
                        if cache_projected_load > least_projected_load * eff_rel_threshold and (
                            abs_threshold <= 0 or (cache_projected_load - least_projected_load) > abs_threshold
                        ):
                            selected_dp_index = least_loaded_dp_index
                        else:
                            selected_dp_index = cache_dp_index
            elif idle_dp_indexes:
                if cache_dp_index in idle_dp_indexes:
                    selected_dp_index = cache_dp_index
                else:
                    selected_dp_index = _pick_fallback_dp(idle_dp_indexes)
            else:
                min_load = min(total_load_per_dp[dp] for dp in dp_indexes)
                least_loaded_dp_indexes = [dp for dp in dp_indexes if total_load_per_dp[dp] == min_load]
                least_loaded_dp_index = _pick_fallback_dp(least_loaded_dp_indexes)
                if cache_dp_index is None:
                    selected_dp_index = least_loaded_dp_index
                else:
                    cache_projected_load = total_load_per_dp[cache_dp_index] + group_load
                    least_projected_load = total_load_per_dp[least_loaded_dp_index] + group_load
                    abs_threshold = self.config.balance_abs_threshold if prefill else 0
                    if cache_projected_load > least_projected_load * eff_rel_threshold and (
                        abs_threshold <= 0 or (cache_projected_load - least_projected_load) > abs_threshold
                    ):
                        selected_dp_index = least_loaded_dp_index
                    else:
                        selected_dp_index = cache_dp_index

            if shared_l2_aligned > 0:
                selected_hbm_matched = raw_matches.get(selected_dp_index, 0)
                assigned_load = 0
                for req in req_group:
                    req.sample_params.suggested_dp_index = selected_dp_index
                    req_work, _ = _shared_l2_req_work(
                        req.input_len,
                        selected_hbm_matched,
                        shared_l2_aligned,
                        self.config,
                        max_restore_pages=eff_max_restore_pages,
                    )
                    req._dp_cache_aware_est_uncached = req_work
                    assigned_load += req_work
            else:
                selected_matched = dp_to_matched_tokens.get(selected_dp_index, 0)
                selected_is_cache = selected_matched > 0
                selected_cache_group_load = (
                    sum(max(1, req.input_len - min(req.input_len, selected_matched)) for req in req_group)
                    if use_uncached_cost and selected_is_cache
                    else group_load
                )
                for req in req_group:
                    req.sample_params.suggested_dp_index = selected_dp_index
                    if use_uncached_cost:
                        hit = min(req.input_len, selected_matched) if selected_is_cache else 0
                        req._dp_cache_aware_est_uncached = max(1, req.input_len - hit)
                assigned_load = selected_cache_group_load if (use_uncached_cost and selected_is_cache) else group_load
            self.inner_queues[selected_dp_index].extend(req_group)
            total_load_per_dp[selected_dp_index] += assigned_load
            if prefill:
                free_req_slots[selected_dp_index] -= group_size
            if not first_req.sample_params.disable_prompt_cache:
                if shared_l2_active:
                    self.prefix_cache.insert(prefix_hashes, selected_dp_index, committed=False)
                    self._record_inflight_dispatch(first_req, selected_dp_index, prefix_hashes)
                else:
                    self.prefix_cache.insert(prefix_hashes, selected_dp_index)

        reqs_waiting_for_dp_index.clear()
