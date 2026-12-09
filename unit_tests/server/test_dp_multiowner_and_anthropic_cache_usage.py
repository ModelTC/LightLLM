"""Unit tests for PR #2: multi-owner TokenPrefixCache, DP min_matched_tokens, and Anthropic cache_read_input_tokens."""

from __future__ import annotations

import asyncio
import json
import os
import random
import unittest
from types import SimpleNamespace

import numpy as np

from lightllm.server import api_anthropic
from lightllm.server.router.req_queue.dp_balancer.cache_aware import (
    CACHE_AWARE_MIN_MATCHED_TOKENS_ENV,
    DP_CACHE_AWARE_CACHE_THRESHOLD_ENV,
    DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV,
    DP_CACHE_AWARE_REL_THRESHOLD_ENV,
    DP_CACHE_AWARE_UNCACHED_COST_ENV,
    DpCacheAwareBalancer,
    DpCacheAwareConfig,
    TokenPrefixCache,
)
from lightllm.server.router.req_queue.dp_balancer.dualpath import (
    DpTieredCacheAwareBalancer,
    DpTieredCacheAwareConfig,
)


def _make_queues(dp_size: int, running_max_req_size: int = 64, max_total_tokens: int = 2_000_000):
    queues = []
    for _ in range(dp_size):
        waiting = []
        queues.append(
            SimpleNamespace(
                waiting_req_list=waiting,
                running_max_req_size=running_max_req_size,
                max_total_tokens=max_total_tokens,
                extend=waiting.extend,
            )
        )
    return queues


def _make_req(req_id, prompt_ids: np.ndarray, *, input_len: int | None = None, dp: int = -1, disable_cache: bool = False):
    arr = np.asarray(prompt_ids, dtype=np.int64)
    return SimpleNamespace(
        request_id=req_id,
        input_len=int(len(arr) if input_len is None else input_len),
        shm_cur_kv_len=0,
        shm_prompt_ids=arr,
        sample_params=SimpleNamespace(suggested_dp_index=dp, disable_prompt_cache=disable_cache),
        get_prompt_ids_numpy=lambda: arr,
    )


class TestTokenPrefixCacheAndDpRouting(unittest.TestCase):
    def setUp(self):
        self._env_keys = (
            DP_CACHE_AWARE_UNCACHED_COST_ENV,
            DP_CACHE_AWARE_REL_THRESHOLD_ENV,
            DP_CACHE_AWARE_CACHE_THRESHOLD_ENV,
            DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV,
            CACHE_AWARE_MIN_MATCHED_TOKENS_ENV,
        )
        self._orig_env = {k: os.environ.get(k) for k in self._env_keys}
        for k in self._env_keys:
            os.environ.pop(k, None)
        self.addCleanup(self._restore_env)
        random.seed(0)

    def _restore_env(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_token_prefix_cache_multi_owner_and_allowed_mask_fallback(self):
        cache = TokenPrefixCache(block_size=256, max_entries=100, evict_entries=10)
        base = np.arange(1, 2049, dtype=np.int64)  # 7 full blocks = 1792 tokens
        ext = np.concatenate([base, np.arange(5000, 7048, dtype=np.int64)])  # 15 full blocks = 3840 tokens

        base_hashes = cache.hash_prefixes(base)
        ext_hashes = cache.hash_prefixes(ext)

        cache.insert(ext_hashes, dp_index=1)
        cache.insert(base_hashes, dp_index=3)

        # Shared prefix retains BOTH owners (non-destructive insert).
        mask_base, tok_base = cache.match_owners(base_hashes)
        self.assertEqual(mask_base, (1 << 1) | (1 << 3))
        self.assertEqual(tok_base, 1792)

        # Backward-compatible single-owner match returns lowest DP index deterministically.
        single_dp, single_tok = cache.match(base_hashes)
        self.assertEqual(single_dp, 1)
        self.assertEqual(single_tok, 1792)

        # Full match hits DP 1 at 3840 tokens; restricting allowed mask to exclude DP 1 falls back to DP 3 at 1792.
        mask_ext, tok_ext = cache.match_owners(ext_hashes)
        self.assertEqual(mask_ext, 1 << 1)
        self.assertEqual(tok_ext, 3840)

        mask_fallback, tok_fallback = cache.match_owners(ext_hashes, allowed_dp_mask=(1 << 2) | (1 << 3))
        self.assertEqual(mask_fallback, 1 << 3)
        self.assertEqual(tok_fallback, 1792)

        # Empty allowed mask yields no match.
        self.assertEqual(cache.match_owners(ext_hashes, allowed_dp_mask=0), (0, 0))

        with self.assertRaises(ValueError):
            cache.insert(base_hashes, dp_index=-1)

    def test_token_prefix_cache_lru_eviction(self):
        cache = TokenPrefixCache(block_size=256, max_entries=5, evict_entries=2)
        p1 = cache.hash_prefixes(np.arange(1, 1025, dtype=np.int64))  # 3 blocks
        p2 = cache.hash_prefixes(np.arange(10_001, 11_025, dtype=np.int64))  # 3 blocks -> total 6 > 5 -> evict 3
        cache.insert(p1, dp_index=0)
        cache.insert(p1, dp_index=2)
        cache.insert(p2, dp_index=1)
        self.assertLessEqual(len(cache), 5)
        self.assertEqual(cache.match_owners(p2), (1 << 1, 768))

    def test_min_matched_tokens_env_precedence_and_validation(self):
        queues = _make_queues(4)
        bal_default = DpCacheAwareBalancer(4, queues, run_mode="prefill")
        self.assertEqual(bal_default.config.min_matched_tokens, 0)

        tiered_default = DpTieredCacheAwareBalancer(4, queues, run_mode="prefill")
        self.assertEqual(tiered_default.tiered_config.min_matched_tokens, 0)

        os.environ[DP_CACHE_AWARE_UNCACHED_COST_ENV] = "1"
        bal_unc = DpCacheAwareBalancer(4, queues, run_mode="prefill")
        self.assertEqual(bal_unc.config.min_matched_tokens, 4096)

        os.environ[CACHE_AWARE_MIN_MATCHED_TOKENS_ENV] = "8192"
        bal_shared = DpCacheAwareBalancer(4, queues, run_mode="prefill")
        tiered_shared = DpTieredCacheAwareBalancer(4, queues, run_mode="prefill")
        self.assertEqual(bal_shared.config.min_matched_tokens, 8192)
        self.assertEqual(tiered_shared.tiered_config.min_matched_tokens, 8192)

        os.environ[DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV] = "4096"
        bal_override = DpCacheAwareBalancer(4, queues, run_mode="prefill")
        tiered_override = DpTieredCacheAwareBalancer(4, queues, run_mode="prefill")
        self.assertEqual(bal_override.config.min_matched_tokens, 4096)
        self.assertEqual(tiered_override.tiered_config.min_matched_tokens, 4096)

        os.environ[DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV] = "-1"
        with self.assertRaises(ValueError):
            DpCacheAwareBalancer(4, queues, run_mode="prefill")
        with self.assertRaises(ValueError):
            DpTieredCacheAwareConfig.from_env()

    def test_dp_cache_aware_min_matched_tokens_and_multi_owner_selection(self):
        queues = _make_queues(4)
        cfg = DpCacheAwareConfig(
            cache_threshold=0.5,
            balance_rel_threshold=1.8,
            block_size=256,
            use_uncached_cost=True,
            min_matched_tokens=4096,
        )
        bal = DpCacheAwareBalancer(4, queues, run_mode="prefill", config=cfg)

        # Shared 8192-token prefix on a 200K request -> match_rate=4.1% (< 50%), but 8192 >= 4096!
        shared = np.arange(1, 8_449, dtype=np.int64)  # 32 full blocks = 8192 tokens
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(shared), dp_index=1)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(shared), dp_index=3)

        # Put heavy load on DP 1; DP 3 (also an owner) has light load; DP 0, 2 are cold idle.
        queues[1].extend([_make_req("busy1", np.arange(900_000, 950_000, dtype=np.int64))])
        queues[3].extend([_make_req("light3", np.arange(800_000, 804_000, dtype=np.int64))])

        req = _make_req("long_turn0", shared, input_len=200_000)
        bal.assign_reqs_to_dp(None, [[req]])
        # Picks least-loaded cached owner DP 3 rather than overloaded DP 1 or cold DP 0/2.
        self.assertEqual(req.sample_params.suggested_dp_index, 3)
        self.assertEqual(req._dp_cache_aware_est_uncached, 200_000 - 8_192)

    def test_tiered_dp_min_matched_tokens_prevents_cold_scatter(self):
        shared = np.arange(1, 8_449, dtype=np.int64)  # 8192 matched tokens

        # With min_matched_tokens=4096: 8192 / 200_000 = 4.1% (< 25%) still routes to cached rank 2.
        queues_on = _make_queues(8)
        cfg_on = DpTieredCacheAwareConfig(cache_threshold=0.25, balance_rel_threshold=1.8, min_matched_tokens=4096)
        bal_on = DpTieredCacheAwareBalancer(8, queues_on, run_mode="prefill", config=cfg_on)
        bal_on.prefix_cache.insert(bal_on.prefix_cache.hash_prefixes(shared), dp_index=2)
        # Give rank 2 a small 4K queued load while ranks 1,3..7 are idle; cache bonus still keeps it on rank 2.
        queues_on[2].extend([_make_req("bg2", np.arange(500_000, 504_000, dtype=np.int64), dp=2)])

        req_on = _make_req("t0_on", shared, input_len=200_000)
        bal_on.assign_reqs_to_dp(None, [[req_on]])
        self.assertEqual(req_on.sample_params.suggested_dp_index, 2)

        # With min_matched_tokens=0 (default): 4.1% < 25% is treated as cold and routes away from busy rank 2.
        queues_off = _make_queues(8)
        cfg_off = DpTieredCacheAwareConfig(cache_threshold=0.25, balance_rel_threshold=1.8, min_matched_tokens=0)
        bal_off = DpTieredCacheAwareBalancer(8, queues_off, run_mode="prefill", config=cfg_off)
        bal_off.prefix_cache.insert(bal_off.prefix_cache.hash_prefixes(shared), dp_index=2)
        queues_off[2].extend([_make_req("bg2", np.arange(500_000, 504_000, dtype=np.int64), dp=2)])

        req_off = _make_req("t0_off", shared, input_len=200_000)
        bal_off.assign_reqs_to_dp(None, [[req_off]])
        self.assertNotEqual(req_off.sample_params.suggested_dp_index, 2)
        self.assertNotEqual(req_off.sample_params.suggested_dp_index, 0)

    def test_tiered_dp_multi_owner_preserves_short_lane_and_balances_cached_ranks(self):
        queues = _make_queues(8)
        cfg = DpTieredCacheAwareConfig(cache_threshold=0.25, balance_rel_threshold=1.8, min_matched_tokens=4096)
        bal = DpTieredCacheAwareBalancer(8, queues, run_mode="prefill", config=cfg)

        shared = np.arange(1, 8_449, dtype=np.int64)  # 8192 matched tokens

        # 1. Short request warms shared prefix on fast-lane rank 0.
        short1 = _make_req("short1", shared, input_len=9_000)
        bal.assign_reqs_to_dp(None, [[short1]])
        self.assertEqual(short1.sample_params.suggested_dp_index, 0)

        # 2. Long request sharing the 8K prefix cannot invade protected rank 0 -> spills to non-reserved rank.
        long1 = _make_req("long1", shared, input_len=120_000)
        bal.assign_reqs_to_dp(None, [[long1]])
        long1_dp = long1.sample_params.suggested_dp_index
        self.assertNotEqual(long1_dp, 0)

        # Prefix cache must retain BOTH rank 0 AND long1_dp as owners!
        owners, matched = bal.prefix_cache.match_owners(bal.prefix_cache.hash_prefixes(shared))
        self.assertEqual(matched, 8192)
        self.assertEqual(owners, (1 << 0) | (1 << long1_dp))

        # 3. Next short request sharing the prefix STILL hits fast-lane rank 0 (clean & cached),
        #    while next long request (after clearing long1's queue) hits long1_dp (non-reserved & cached)!
        queues[0].waiting_req_list.clear()
        short2 = _make_req("short2", shared, input_len=9_000)
        bal.assign_reqs_to_dp(None, [[short2]])
        self.assertEqual(short2.sample_params.suggested_dp_index, 0)

        queues[long1_dp].waiting_req_list.clear()
        long2 = _make_req("long2", shared, input_len=120_000)
        bal.assign_reqs_to_dp(None, [[long2]])
        self.assertEqual(long2.sample_params.suggested_dp_index, long1_dp)

        # 4. When two non-reserved ranks own the prefix and one is busy, tiered balancer picks the idle cached owner.
        other_dp = 1 if long1_dp != 1 else 2
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(shared), dp_index=other_dp)
        long3 = _make_req("long3", shared, input_len=120_000)
        bal.assign_reqs_to_dp(None, [[long3]])
        self.assertEqual(long3.sample_params.suggested_dp_index, other_dp)

    def test_small_min_matched_hit_does_not_route_to_overloaded_owner(self):
        # 200K prompt with only 4096 matched tokens (2.05%) must spill to an idle rank when owner has 150K queued.
        shared_4k = np.arange(1, 4_353, dtype=np.int64)  # 16 full blocks = 4096 tokens
        busy_load = np.arange(900_000, 1_050_000, dtype=np.int64)

        # DpCacheAwareBalancer (use_uncached_cost=True)
        q_ca = _make_queues(4)
        cfg_ca = DpCacheAwareConfig(
            cache_threshold=0.5, balance_rel_threshold=1.8, block_size=256, use_uncached_cost=True, min_matched_tokens=4096
        )
        bal_ca = DpCacheAwareBalancer(4, q_ca, run_mode="prefill", config=cfg_ca)
        bal_ca.prefix_cache.insert(bal_ca.prefix_cache.hash_prefixes(shared_4k), dp_index=1)
        q_ca[1].extend([_make_req("busy_ca", busy_load, dp=1)])
        req_ca = _make_req("long_ca", shared_4k, input_len=200_000)
        bal_ca.assign_reqs_to_dp(None, [[req_ca]])
        self.assertNotEqual(req_ca.sample_params.suggested_dp_index, 1)

        # DpTieredCacheAwareBalancer
        q_t = _make_queues(8)
        cfg_t = DpTieredCacheAwareConfig(cache_threshold=0.25, balance_rel_threshold=1.8, min_matched_tokens=4096)
        bal_t = DpTieredCacheAwareBalancer(8, q_t, run_mode="prefill", config=cfg_t)
        bal_t.prefix_cache.insert(bal_t.prefix_cache.hash_prefixes(shared_4k), dp_index=1)
        q_t[1].extend([_make_req("busy_t", busy_load, dp=1)])
        req_t = _make_req("long_t", shared_4k, input_len=200_000)
        bal_t.assign_reqs_to_dp(None, [[req_t]])
        self.assertNotEqual(req_t.sample_params.suggested_dp_index, 1)
        self.assertNotEqual(req_t.sample_params.suggested_dp_index, 0)

    def test_unequal_depth_multi_owner_prefers_idle_near_identical_prefix_owner(self):
        # Rank 1 owns 65,536 prefix tokens + 100K queued; idle Rank 2 owns 65,280 (1 block shorter).
        prefix_65536 = np.arange(1, 65_793, dtype=np.int64)  # 256 full blocks = 65,536 tokens
        prefix_65280 = prefix_65536[:65_536]  # 255 full blocks = 65,280 tokens
        prefix_16384 = prefix_65536[:16_640]  # 64 full blocks = 16,384 tokens
        busy_100k = np.arange(700_000, 800_000, dtype=np.int64)

        # Verify TokenPrefixCache.match_all_owners finds all 3 distinct depths cleanly.
        cache = TokenPrefixCache(block_size=256, max_entries=10_000, evict_entries=100)
        cache.insert(cache.hash_prefixes(prefix_65536), dp_index=1)
        cache.insert(cache.hash_prefixes(prefix_65280), dp_index=2)
        cache.insert(cache.hash_prefixes(prefix_16384), dp_index=3)
        all_matches = cache.match_all_owners(
            cache.hash_prefixes(prefix_65536), allowed_dp_mask=(1 << 1) | (1 << 2) | (1 << 3), min_token_count=4096
        )
        self.assertEqual(all_matches, {1: 65_536, 2: 65_280, 3: 16_384})

        # DpCacheAwareBalancer selects idle Rank 2 (134,720 proj) over busy Rank 1 (234,464 proj).
        q_ca = _make_queues(4)
        cfg_ca = DpCacheAwareConfig(
            cache_threshold=0.25, balance_rel_threshold=1.8, block_size=256, use_uncached_cost=True, min_matched_tokens=4096
        )
        bal_ca = DpCacheAwareBalancer(4, q_ca, run_mode="prefill", config=cfg_ca)
        bal_ca.prefix_cache.insert(bal_ca.prefix_cache.hash_prefixes(prefix_65536), dp_index=1)
        bal_ca.prefix_cache.insert(bal_ca.prefix_cache.hash_prefixes(prefix_65280), dp_index=2)
        q_ca[1].extend([_make_req("busy1", busy_100k, dp=1)])
        req_ca = _make_req("q_ca", prefix_65536, input_len=200_000)
        bal_ca.assign_reqs_to_dp(None, [[req_ca]])
        self.assertEqual(req_ca.sample_params.suggested_dp_index, 2)

        # DpTieredCacheAwareBalancer also selects idle Rank 2 over busy Rank 1.
        q_t = _make_queues(4)
        cfg_t = DpTieredCacheAwareConfig(cache_threshold=0.25, balance_rel_threshold=1.8, min_matched_tokens=4096)
        bal_t = DpTieredCacheAwareBalancer(4, q_t, run_mode="prefill", config=cfg_t)
        bal_t.prefix_cache.insert(bal_t.prefix_cache.hash_prefixes(prefix_65536), dp_index=1)
        bal_t.prefix_cache.insert(bal_t.prefix_cache.hash_prefixes(prefix_65280), dp_index=2)
        q_t[1].extend([_make_req("busy1", busy_100k, dp=1)])
        req_t = _make_req("q_t", prefix_65536, input_len=200_000)
        bal_t.assign_reqs_to_dp(None, [[req_t]])
        self.assertEqual(req_t.sample_params.suggested_dp_index, 2)

    def test_insert_heals_evicted_shallow_prefix_block_on_reuse(self):
        # Bounded cache where shallow block 0 is LRU-evicted while deeper block 2 survives.
        q = _make_queues(2)
        cfg = DpTieredCacheAwareConfig(
            cache_threshold=0.25,
            balance_rel_threshold=1.8,
            block_size=256,
            max_cache_entries=5,
            evict_entries=1,
            min_matched_tokens=0,
        )
        bal = DpTieredCacheAwareBalancer(2, q, run_mode="prefill", config=cfg)

        base = np.arange(1, 1025, dtype=np.int64)  # 3 full blocks = 768 tokens: b0, b1, b2
        ext = np.concatenate([base, np.arange(2000, 2256, dtype=np.int64)])  # 4 full blocks: b0, b1, b2, b3
        alt_suffix = np.concatenate([base[:256], np.arange(9000, 9513, dtype=np.int64)])  # shares b0 only

        base_h = bal.prefix_cache.hash_prefixes(base)
        bal.prefix_cache.insert(base_h, dp_index=1)
        # Insert 3 unrelated blocks on dp 0 to force eviction of oldest blocks (b0, b1) while b2 survives.
        unrelated = np.arange(50_000, 50_769, dtype=np.int64)  # 3 full blocks -> 6 > 5 -> evicts 2 oldest (b0, b1)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(unrelated), dp_index=0)
        self.assertFalse(bal.prefix_cache.has_owner(base_h[0][0], 1))
        self.assertTrue(bal.prefix_cache.has_owner(base_h[2][0], 1))

        # Reuse extended prompt on dp 1: must heal b0 via start_index=0 rather than skipping b0..b2.
        req_ext = _make_req("ext", ext, input_len=len(ext))
        bal.assign_reqs_to_dp(None, [[req_ext]])
        self.assertEqual(req_ext.sample_params.suggested_dp_index, 1)
        self.assertTrue(bal.prefix_cache.has_owner(base_h[0][0], 1))

        # Subsequent request sharing only b0 now finds dp 1 in prefix_cache.
        owners, matched = bal.prefix_cache.match_owners(bal.prefix_cache.hash_prefixes(alt_suffix))
        self.assertEqual(owners, 1 << 1)
        self.assertEqual(matched, 256)

    def test_match_all_owners_finds_rank_after_floor_eviction_and_partial_reinsert(self):
        # Rank 0 retains 20,480 tokens (80 blocks), rank 1 retains 10,240 tokens (40 blocks).
        cache = TokenPrefixCache(block_size=256, max_entries=10_000, evict_entries=100)
        prompt = np.arange(1, 20_737, dtype=np.int64)  # 80 full blocks = 20,480 tokens
        hashes = cache.hash_prefixes(prompt)
        cache.insert(hashes, dp_index=0)
        cache.insert(hashes[:40], dp_index=1)

        # Case A: Floor block (index 15 -> 4096 tokens) evicted while deeper blocks remain.
        del cache._prefix_to_dp[hashes[15][0]]
        self.assertEqual(
            cache.match_all_owners(hashes, allowed_dp_mask=(1 << 0) | (1 << 1), min_token_count=4096),
            {0: 20_480, 1: 10_240},
        )

        # Case B: Floor block reinserted for rank 0 alone — rank 1 at 10,240 must still be found.
        cache.insert([hashes[15]], dp_index=0)
        self.assertEqual(
            cache.match_all_owners(hashes, allowed_dp_mask=(1 << 0) | (1 << 1), min_token_count=4096),
            {0: 20_480, 1: 10_240},
        )

    def test_insert_heals_evicted_interior_prefix_blocks_on_redispatch(self):
        # 6-block prompt where block 0 and block 5 stay indexed while interior blocks 1 and 2 are evicted.
        prompt = np.arange(1, 1_537 + 256, dtype=np.int64)  # 6 full blocks = 1536 tokens (1792 - 1 = 1791 // 256 = 6)
        share_3 = np.concatenate([prompt[:768], np.arange(90_000, 90_513, dtype=np.int64)])

        for make_bal in (
            lambda q: DpCacheAwareBalancer(
                2, q, run_mode="prefill", config=DpCacheAwareConfig(cache_threshold=0.25, use_uncached_cost=True)
            ),
            lambda q: DpTieredCacheAwareBalancer(
                2, q, run_mode="prefill", config=DpTieredCacheAwareConfig(cache_threshold=0.25)
            ),
        ):
            q = _make_queues(2)
            bal = make_bal(q)
            hashes = bal.prefix_cache.hash_prefixes(prompt)
            self.assertEqual(len(hashes), 6)
            bal.prefix_cache.insert(hashes, dp_index=1)
            # Evict interior blocks 1 and 2 while keeping block 0 and block 5 hot.
            del bal.prefix_cache._prefix_to_dp[hashes[1][0]]
            del bal.prefix_cache._prefix_to_dp[hashes[2][0]]

            req = _make_req("redispatch", prompt, input_len=len(prompt))
            bal.assign_reqs_to_dp(None, [[req]])
            self.assertEqual(req.sample_params.suggested_dp_index, 1)
            self.assertTrue(bal.prefix_cache.has_owner(hashes[1][0], 1))
            self.assertTrue(bal.prefix_cache.has_owner(hashes[2][0], 1))

            # A subsequent prompt sharing the first 3 blocks now matches all 3 blocks (768 tokens).
            owners, matched = bal.prefix_cache.match_owners(bal.prefix_cache.hash_prefixes(share_3))
            self.assertEqual(owners, 1 << 1)
            self.assertEqual(matched, 768)

    def test_min_qualifying_tokens_ieee754_rounding_boundary(self):
        # 768 / 779 > 0.9858793324775352 is strictly True, while 779 * 0.9858793324775352 rounds to 768.0.
        prompt = np.arange(1, 780, dtype=np.int64)  # 779 tokens -> 3 full blocks = 768 tokens
        threshold = 0.9858793324775352
        self.assertGreater(768 / 779, threshold)

        q = _make_queues(4)
        cfg = DpTieredCacheAwareConfig(cache_threshold=threshold, balance_rel_threshold=1.8, min_matched_tokens=0)
        bal = DpTieredCacheAwareBalancer(4, q, run_mode="prefill", config=cfg)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(prompt), dp_index=2)
        q[2].extend([_make_req("bg", np.arange(90_000, 90_256, dtype=np.int64), dp=2)])

        req = _make_req("ieee_boundary", prompt, input_len=779)
        bal.assign_reqs_to_dp(None, [[req]])
        self.assertEqual(req.sample_params.suggested_dp_index, 2)


class TestAnthropicCacheReadInputTokens(unittest.TestCase):
    def test_extract_anthropic_usage_counts_edge_cases(self):
        self.assertEqual(api_anthropic._extract_anthropic_usage_counts(None), (0, 0, 0))
        self.assertEqual(api_anthropic._extract_anthropic_usage_counts({}), (0, 0, 0))
        self.assertEqual(
            api_anthropic._extract_anthropic_usage_counts({"prompt_tokens": 1000, "completion_tokens": 40}),
            (1000, 40, 0),
        )
        self.assertEqual(
            api_anthropic._extract_anthropic_usage_counts(
                {
                    "prompt_tokens": 1000,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 750, "audio_tokens": 0},
                }
            ),
            (250, 40, 750),
        )
        # Full hit and over-range/negative/malformed clamping.
        self.assertEqual(
            api_anthropic._extract_anthropic_usage_counts(
                {"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 1000}}
            ),
            (0, 10, 1000),
        )
        self.assertEqual(
            api_anthropic._extract_anthropic_usage_counts(
                {"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 1500}}
            ),
            (0, 10, 1000),
        )
        self.assertEqual(
            api_anthropic._extract_anthropic_usage_counts(
                {"prompt_tokens": 1000, "completion_tokens": -3, "prompt_tokens_details": {"cached_tokens": -9}}
            ),
            (1000, 0, 0),
        )
        self.assertEqual(
            api_anthropic._extract_anthropic_usage_counts(
                {"prompt_tokens": "bad", "completion_tokens": None, "prompt_tokens_details": {"cached_tokens": "bad"}}
            ),
            (0, 0, 0),
        )

    def test_fallback_non_streaming_reports_cache_read_input_tokens(self):
        resp = api_anthropic._fallback_openai_to_anthropic(
            {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 12_000,
                    "completion_tokens": 64,
                    "prompt_tokens_details": {"cached_tokens": 9_600, "audio_tokens": 0},
                },
            },
            "deepseek-v4.1-flash",
        )
        self.assertEqual(
            resp["usage"],
            {
                "input_tokens": 2_400,
                "output_tokens": 64,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 9_600,
            },
        )
        self.assertEqual(
            resp["usage"]["input_tokens"]
            + resp["usage"]["cache_read_input_tokens"]
            + resp["usage"]["cache_creation_input_tokens"],
            12_000,
        )

    def test_litellm_non_streaming_normalizes_cache_read_input_tokens(self):
        from unittest.mock import patch

        try:
            import litellm  # noqa: F401
        except ImportError:
            self.skipTest("litellm not installed")

        with patch.object(
            api_anthropic,
            "_fallback_openai_to_anthropic",
            side_effect=AssertionError("unexpected fallback"),
        ):
            for cached, completion_toks, expected_out in ((0, 25, 25), (8_192, 25, 25), (10_000, -1, 0)):
                response = SimpleNamespace(
                    model_dump=lambda exclude_none=True, c=cached, ct=completion_toks: {
                        "id": "chatcmpl-test",
                        "model": "test-model",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 10_000,
                            "completion_tokens": ct,
                            "total_tokens": 10_000 + max(0, ct),
                            "prompt_tokens_details": {"cached_tokens": c, "audio_tokens": 0},
                        },
                    }
                )
                result = api_anthropic._chat_response_to_anthropic(response, {}, "test-model")
                usage = result["usage"]
                self.assertEqual(usage["cache_read_input_tokens"], cached)
                self.assertEqual(usage["input_tokens"], 10_000 - cached)
                self.assertEqual(usage["output_tokens"], expected_out)
                self.assertEqual(usage["cache_creation_input_tokens"], 0)
                self.assertEqual(
                    usage["input_tokens"]
                    + usage["cache_read_input_tokens"]
                    + usage["cache_creation_input_tokens"],
                    10_000,
                )

        # Direct _normalize_anthropic_response check: overwrites stale nonzero cache_creation_input_tokens
        # and negative output_tokens so the Anthropic total-input invariant always holds.
        normalized = api_anthropic._normalize_anthropic_response(
            {
                "id": "msg_1",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {
                    "input_tokens": 9999,
                    "output_tokens": -1,
                    "cache_creation_input_tokens": 500,
                    "cache_read_input_tokens": 0,
                },
            },
            "test-model",
            openai_usage={
                "prompt_tokens": 10_000,
                "completion_tokens": -1,
                "prompt_tokens_details": {"cached_tokens": 4_000},
            },
        )
        self.assertEqual(
            normalized["usage"],
            {
                "input_tokens": 6_000,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 4_000,
            },
        )

    def test_streaming_reports_cache_read_input_tokens_in_message_start_and_delta(self):
        # Simulate chat_completions_impl mutating stream_prompt_usage before yielding the first chunk.
        stream_prompt_usage = {"prompt_tokens": 0, "cached_tokens": 0}

        async def structured_chunks():
            stream_prompt_usage["prompt_tokens"] = 16_384
            stream_prompt_usage["cached_tokens"] = 12_288
            yield {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
            yield {"choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]}
            yield {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield {
                "choices": [],
                "usage": {
                    "prompt_tokens": 16_384,
                    "completion_tokens": 7,
                    "total_tokens": 16_391,
                    "prompt_tokens_details": {"cached_tokens": 12_288, "audio_tokens": 0},
                },
            }

        async def collect(initial_usage):
            out = []
            async for raw in api_anthropic._openai_sse_to_anthropic_events(
                structured_chunks(),
                requested_model="test-model",
                message_id="msg_test",
                initial_prompt_usage=initial_usage,
            ):
                lines = raw.decode("utf-8").strip().splitlines()
                out.append((lines[0].split(": ", 1)[1], json.loads(lines[1].split(": ", 1)[1])))
            return out

        events = asyncio.run(collect(stream_prompt_usage))
        msg_start = next(data for etype, data in events if etype == "message_start")
        msg_delta = next(data for etype, data in events if etype == "message_delta")

        self.assertEqual(
            msg_start["message"]["usage"],
            {
                "input_tokens": 4_096,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12_288,
            },
        )
        self.assertEqual(
            msg_delta["usage"],
            {
                "input_tokens": 4_096,
                "output_tokens": 7,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12_288,
            },
        )

        # Without initial_prompt_usage (legacy SSE path), message_delta still reports exact cached tokens.
        events_legacy = asyncio.run(collect(None))
        msg_start_legacy = next(data for etype, data in events_legacy if etype == "message_start")
        msg_delta_legacy = next(data for etype, data in events_legacy if etype == "message_delta")
        self.assertEqual(msg_start_legacy["message"]["usage"]["cache_read_input_tokens"], 0)
        self.assertEqual(
            msg_delta_legacy["usage"],
            {
                "input_tokens": 4_096,
                "output_tokens": 7,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 12_288,
            },
        )

    def test_e2e_chat_completions_preserves_first_token_cache_len_across_pause_recovery(self):
        from unittest.mock import AsyncMock, patch
        from lightllm.server import api_http, api_openai
        from lightllm.server.api_models import ChatCompletionRequest
        from lightllm.server.core.objs import FinishStatus, StartArgs

        fake_args = StartArgs(reasoning_parser=None, tool_call_parser="deepseekv41")

        async def _run_case(first_cached: int, second_cached: int, stream: bool, *, wire_sse: bool = False):
            async def fake_generate(*args, **kwargs):
                yield 0, "A", {"id": 10, "prompt_tokens": 100, "prompt_cache_len": first_cached}, FinishStatus(
                    FinishStatus.NO_FINISH
                )
                # Simulate pause recovery overwriting prompt_cache_len with full resumed KV length on token 2.
                yield 0, "B", {"id": 11, "prompt_tokens": 100, "prompt_cache_len": second_cached}, FinishStatus(
                    FinishStatus.FINISHED_STOP
                )

            fake_mgr = SimpleNamespace(
                tokenizer=None,
                output_grammar_compiler=None,
                generate=fake_generate,
            )
            req = ChatCompletionRequest(model="v41", messages=[{"role": "user", "content": "hi"}], stream=stream)
            with (
                patch.object(api_http, "g_objs", SimpleNamespace(args=fake_args, httpserver_manager=fake_mgr)),
                patch.object(api_openai, "get_env_start_args", return_value=fake_args),
                patch.object(api_openai, "build_prompt", AsyncMock(return_value="hi")),
            ):
                downstream = await api_openai.chat_completions_impl(req, None)
                if not stream:
                    return downstream
                if wire_sse:
                    return [raw.decode("utf-8") async for raw in downstream.body_iterator]
                # Consume real producer-populated _structured_chunk_iterator and _stream_prompt_usage.
                events = []
                async for raw in api_anthropic._openai_sse_to_anthropic_events(
                    downstream._structured_chunk_iterator,
                    requested_model="v41",
                    message_id="msg_e2e",
                    initial_prompt_usage=getattr(downstream, "_stream_prompt_usage", None),
                ):
                    lines = raw.decode("utf-8").strip().splitlines()
                    events.append((lines[0].split(": ", 1)[1], json.loads(lines[1].split(": ", 1)[1])))
                return events

        # Case 1: Cold request paused & resumed (token 1 cached=0, token 2 cached=100) -> must report 0 cached!
        ev_cold = asyncio.run(_run_case(0, 100, stream=True))
        ms_cold = next(d for t, d in ev_cold if t == "message_start")
        md_cold = next(d for t, d in ev_cold if t == "message_delta")
        self.assertEqual(ms_cold["message"]["usage"]["input_tokens"], 100)
        self.assertEqual(ms_cold["message"]["usage"]["cache_read_input_tokens"], 0)
        self.assertEqual(md_cold["usage"]["input_tokens"], 100)
        self.assertEqual(md_cold["usage"]["cache_read_input_tokens"], 0)
        self.assertEqual(md_cold["usage"]["output_tokens"], 2)

        ns_cold_raw = asyncio.run(_run_case(0, 100, stream=False))
        ns_cold_fb = api_anthropic._fallback_openai_to_anthropic(ns_cold_raw.model_dump(exclude_none=True), "v41")
        self.assertEqual(ns_cold_fb["usage"]["input_tokens"], 100)
        self.assertEqual(ns_cold_fb["usage"]["cache_read_input_tokens"], 0)
        self.assertEqual(ns_cold_fb["usage"]["output_tokens"], 2)
        try:
            import litellm  # noqa: F401

            ns_cold_ll = api_anthropic._chat_response_to_anthropic(ns_cold_raw, {}, "v41")
            self.assertEqual(ns_cold_ll["usage"]["input_tokens"], 100)
            self.assertEqual(ns_cold_ll["usage"]["cache_read_input_tokens"], 0)
            self.assertEqual(ns_cold_ll["usage"]["output_tokens"], 2)
        except ImportError:
            pass

        # Case 2: Cached hit (token 1 cached=32, token 2 cached=100) -> must report 32 cached / 68 uncached!
        ev_hit = asyncio.run(_run_case(32, 100, stream=True))
        ms_hit = next(d for t, d in ev_hit if t == "message_start")
        md_hit = next(d for t, d in ev_hit if t == "message_delta")
        self.assertEqual(ms_hit["message"]["usage"]["input_tokens"], 68)
        self.assertEqual(ms_hit["message"]["usage"]["cache_read_input_tokens"], 32)
        self.assertEqual(md_hit["usage"]["input_tokens"], 68)
        self.assertEqual(md_hit["usage"]["cache_read_input_tokens"], 32)
        self.assertEqual(md_hit["usage"]["output_tokens"], 2)

        ns_hit_raw = asyncio.run(_run_case(32, 100, stream=False))
        ns_hit_fb = api_anthropic._fallback_openai_to_anthropic(ns_hit_raw.model_dump(exclude_none=True), "v41")
        self.assertEqual(ns_hit_fb["usage"]["input_tokens"], 68)
        self.assertEqual(ns_hit_fb["usage"]["cache_read_input_tokens"], 32)
        self.assertEqual(ns_hit_fb["usage"]["output_tokens"], 2)

        # Case 3: OpenAI SSE wire purity — private _stream_prompt_usage never leaks and trailing usage keeps 32 cached.
        sse_frames = asyncio.run(_run_case(32, 100, stream=True, wire_sse=True))
        self.assertTrue(all("_stream_prompt_usage" not in frame for frame in sse_frames))
        self.assertEqual(sse_frames[-1].strip(), "data: [DONE]")
        usage_chunk = json.loads(sse_frames[-2].strip()[len("data: ") :])
        self.assertEqual(usage_chunk["usage"]["prompt_tokens"], 100)
        self.assertEqual(usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 32)

    def test_recover_paused_reqs_preserves_original_prompt_cache_len(self):
        from unittest.mock import patch
        import torch
        from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context

        class _WriteTrackingShmReq:
            def __init__(self, prompt_cache_len: int):
                self._prompt_cache_len = prompt_cache_len
                self.prompt_cache_len_writes = 0
                self.is_paused = True
                self.shm_cur_kv_len = 0
                self.shm_prompt_ids = SimpleNamespace(arr=np.arange(1, 513, dtype=np.int64))

            @property
            def prompt_cache_len(self):
                return self._prompt_cache_len

            @prompt_cache_len.setter
            def prompt_cache_len(self, val):
                self.prompt_cache_len_writes += 1
                self._prompt_cache_len = val

        class _FakeTokenIndex:
            def __init__(self):
                self.vals = None

            def reset(self):
                self.vals = None

            def append_token_indexes(self, t):
                self.vals = t

        def _make_real_infer_req(shm_req, *, skip_radix_cache: bool = False):
            req = InferReq.__new__(InferReq)
            req.dp_rank_in_node = 0
            req.shm_req = shm_req
            req.paused = True
            req.skip_radix_cache = skip_radix_cache
            req.cur_kv_len = 0
            req.hold_kv_len = 0
            req.shared_kv_node = None
            req.mm_input_spans = None
            req.token_index = _FakeTokenIndex()
            req.args = SimpleNamespace(page_size=256)
            req.sampling_param = SimpleNamespace(disable_prompt_cache=False)
            req.get_cur_total_len = lambda: 512
            req.kv_cache_alloc_need = lambda total_len: 256
            return req

        fake_node = SimpleNamespace(node_prefix_total_len=256)
        fake_radix = SimpleNamespace(
            match_prefix=lambda key, update_refs=True, mm_input_spans=None: (
                fake_node,
                256,
                torch.arange(256, dtype=torch.int64),
            )
        )

        # Two TP workers on the same DP rank sharing one shm_req: neither worker writes prompt_cache_len
        # during recovery (eliminating any save/restore TOCTOU race), while still updating live KV state!
        for orig_cached in (0, 2048):
            shm_req = _WriteTrackingShmReq(orig_cached)
            worker_a_req = _make_real_infer_req(shm_req, skip_radix_cache=False)
            worker_b_req = _make_real_infer_req(shm_req, skip_radix_cache=False)

            ctx_a = type(g_infer_context).__new__(type(g_infer_context))
            ctx_a.get_can_alloc_token_num = lambda: 65536
            ctx_b = type(g_infer_context).__new__(type(g_infer_context))
            ctx_b.get_can_alloc_token_num = lambda: 65536

            with (
                patch.object(g_infer_context, "is_hybrid_att_model", False, create=True),
                patch.object(g_infer_context, "radix_cache", fake_radix, create=True),
                patch.object(g_infer_context, "backend", SimpleNamespace(dp_rank_in_node=0), create=True),
            ):
                ctx_a.recover_paused_reqs([worker_a_req], is_master_in_dp=True)
                ctx_b.recover_paused_reqs([worker_b_req], is_master_in_dp=False)

            self.assertEqual(shm_req.prompt_cache_len, orig_cached)
            self.assertEqual(shm_req.prompt_cache_len_writes, 0)
            self.assertEqual(worker_a_req.cur_kv_len, 256)
            self.assertEqual(worker_b_req.cur_kv_len, 256)
            self.assertEqual(shm_req.shm_cur_kv_len, 256)
            self.assertFalse(worker_a_req.paused)
            self.assertFalse(worker_b_req.paused)
            self.assertFalse(shm_req.is_paused)

        # skip_radix_cache=True recovery path also suppresses writes to prompt_cache_len.
        shm_skip = _WriteTrackingShmReq(1024)
        req_skip = _make_real_infer_req(shm_skip, skip_radix_cache=True)
        ctx_skip = type(g_infer_context).__new__(type(g_infer_context))
        ctx_skip.get_can_alloc_token_num = lambda: 65536
        with (
            patch.object(g_infer_context, "is_hybrid_att_model", False, create=True),
            patch.object(g_infer_context, "backend", SimpleNamespace(dp_rank_in_node=0), create=True),
        ):
            ctx_skip.recover_paused_reqs([req_skip], is_master_in_dp=True)
        self.assertEqual(shm_skip.prompt_cache_len, 1024)
        self.assertEqual(shm_skip.prompt_cache_len_writes, 0)


if __name__ == "__main__":
    unittest.main()
