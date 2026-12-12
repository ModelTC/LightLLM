import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import (
    CacheAwareConfig,
    CacheAwarePolicy,
    build_cache_aware_config_from_env,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import (
    PromptCacheTree,
    sample_prompt_key,
)


class _LocalTreeAdapter:
    def __init__(self, config: CacheAwareConfig):
        self._tree = PromptCacheTree(
            sample_stride=config.sample_stride,
            max_node_count=config.max_node_count,
            evict_node_batch=config.evict_node_batch,
        )

    async def insert_sampled(self, key: str, prefill_node: str, sample_stride: int):
        self._tree.insert_sampled(key, prefill_node, sample_stride)

    async def prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int):
        return self._tree.prefix_match_sampled(key, input_char_count, sample_stride)


def _worker(address: str, chars: int = 0, reqs: int = 0):
    return SimpleNamespace(
        run_status=SimpleNamespace(transfer_available=True),
        client_ip_port=address,
        connection_key=address,
        node_id=None,
        dispatched_prompt_chars=chars,
        dispatched_req_num=reqs,
    )


class TestCacheAwareUncachedCost(unittest.TestCase):
    def test_default_env_preserves_legacy_idle_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST", None)
            cfg = build_cache_aware_config_from_env()
        self.assertFalse(cfg.uncached_cost_routing)
        policy = CacheAwarePolicy(_LocalTreeAdapter(cfg), cfg)
        warm = _worker("10.0.0.1:8000", chars=100, reqs=1)
        idle = _worker("10.0.0.2:8000", chars=0, reqs=0)
        prompt = "shared prefix " * 500
        asyncio.run(policy.prompt_cache_tree.insert_sampled(sample_prompt_key(prompt, cfg.sample_stride), warm.connection_key, cfg.sample_stride))

        sel, _ = asyncio.run(policy.select_worker([warm, idle], prompt))
        self.assertIs(sel, idle)

    def test_uncached_cost_keeps_warm_hit_over_idle_cold_node(self):
        cfg = CacheAwareConfig(cache_threshold=0.25, balance_rel_threshold=2.5, uncached_cost_routing=True)
        policy = CacheAwarePolicy(_LocalTreeAdapter(cfg), cfg)
        # Warm node has 1 small 10K-char req inflight; incoming prompt is 200K chars with ~95% hit (~10K uncached).
        warm = _worker("10.0.0.1:8000", chars=10_000, reqs=1)
        idle = _worker("10.0.0.2:8000", chars=0, reqs=0)
        prefix = "a" * 190_000
        prompt = prefix + ("b" * 10_000)
        asyncio.run(policy.prompt_cache_tree.insert_sampled(sample_prompt_key(prefix, cfg.sample_stride), warm.connection_key, cfg.sample_stride))

        sel, extra = asyncio.run(policy.select_worker([warm, idle], prompt))
        self.assertIs(sel, warm)
        self.assertGreater(extra.estimated_cache_hit_rate, 0.9)

    def test_uncached_cost_spills_to_idle_when_warm_node_is_heavily_backlogged(self):
        cfg = CacheAwareConfig(cache_threshold=0.25, balance_rel_threshold=2.5, uncached_cost_routing=True)
        policy = CacheAwarePolicy(_LocalTreeAdapter(cfg), cfg)
        # Warm node has 600K chars queued; incoming 20K prompt with 90% hit (2K uncached) -> 602K > 20K * 2.5 = 50K -> spill!
        warm = _worker("10.0.0.1:8000", chars=600_000, reqs=3)
        idle = _worker("10.0.0.2:8000", chars=0, reqs=0)
        prefix = "a" * 18_000
        prompt = prefix + ("b" * 2_000)
        asyncio.run(policy.prompt_cache_tree.insert_sampled(sample_prompt_key(prefix, cfg.sample_stride), warm.connection_key, cfg.sample_stride))

        sel, extra = asyncio.run(policy.select_worker([warm, idle], prompt))
        self.assertIs(sel, idle)
        self.assertEqual(extra.estimated_cache_hit_rate, 0.0)

    def test_uncached_cost_env_builder_defaults_and_overrides(self):
        with patch.dict(
            os.environ,
            {
                "LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST": "1",
                "LIGHTLLM_PD_CACHE_AWARE_THRESHOLD": "0.3",
                "LIGHTLLM_PD_CACHE_AWARE_REL_THRESHOLD": "2.8",
            },
        ):
            cfg = build_cache_aware_config_from_env()
        self.assertTrue(cfg.uncached_cost_routing)
        self.assertAlmostEqual(cfg.cache_threshold, 0.3)
        self.assertAlmostEqual(cfg.balance_rel_threshold, 2.8)
        self.assertAlmostEqual(cfg.min_balance_rel_threshold, 2.8)
        self.assertGreaterEqual(cfg.max_balance_rel_threshold, 3.0)

    def test_explicit_rel_threshold_never_ratchets_below_itself_over_50k_reqs(self):
        with patch.dict(
            os.environ,
            {
                "LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST": "1",
                "LIGHTLLM_PD_CACHE_AWARE_REL_THRESHOLD": "2.5",
            },
            clear=False,
        ):
            os.environ.pop("LIGHTLLM_PD_CACHE_AWARE_MIN_REL_THRESHOLD", None)
            cfg = build_cache_aware_config_from_env()
        policy = CacheAwarePolicy(_LocalTreeAdapter(cfg), cfg)
        # Simulate 50,000 requests with monotonically declining hit rates (worst-case downward ratchet).
        for step in range(50):
            rate = max(0.05, 0.90 - 0.015 * step)
            for _ in range(cfg.cache_hit_rate_window_size):
                policy.record_prompt_cache_hit_rate(rate)
        self.assertGreaterEqual(cfg.balance_rel_threshold, 2.5)
        self.assertAlmostEqual(cfg.balance_rel_threshold, 2.5)

        # With 15 warm cached sessions (each 20K uncached = 300K) on warm node vs 3 cold sessions (120K)
        # on cold node, a 100K-char 90%-hit session (10K uncached) stays on warm (310K <= 220K * 2.5 = 550K)
        # instead of bouncing to cold as it would if rel_threshold had ratcheted to 1.0 (310K > 220K).
        warm = _worker("10.0.0.1:8000", chars=15 * 20_000, reqs=15)
        cold = _worker("10.0.0.2:8000", chars=3 * 40_000, reqs=3)
        prefix = "x" * 90_000
        prompt = prefix + ("y" * 10_000)
        asyncio.run(
            policy.prompt_cache_tree.insert_sampled(sample_prompt_key(prefix, cfg.sample_stride), warm.connection_key, cfg.sample_stride)
        )
        sel, extra = asyncio.run(policy.select_worker([warm, cold], prompt))
        self.assertIs(sel, warm)
        self.assertGreater(extra.estimated_cache_hit_rate, 0.85)

    def test_uncached_load_add_and_release_has_zero_leak_or_negative_drift(self):
        from lightllm.server.httpserver_for_pd_master.pd_selector.pd_node_stats_client import LocalPDNodeStats
        from lightllm.server.httpserver_for_pd_master.pd_selector.pd_node_stats_server import PDNodeStatsState

        stats = LocalPDNodeStats()
        rpyc_state = PDNodeStatsState()
        warm = _worker("10.0.0.1:8000", chars=0, reqs=0)

        # 15 warm cached sessions (200K total, 90% hit -> ~20K uncached each) enqueued then released cleanly.
        loads = [max(1, int(200_000 * (1.0 - 0.90))) for _ in range(15)]
        expected_total = sum(loads)
        for ch in loads:
            asyncio.run(stats.add_dispatched_info(warm, chars=ch, req_num=1))
            rpyc_state.add_dispatched_info(warm.connection_key, ch, 1)
        self.assertEqual(warm.dispatched_prompt_chars, expected_total)
        self.assertEqual(warm.dispatched_req_num, 15)
        self.assertEqual(rpyc_state.get_dispatched_info((warm.connection_key,)), ((expected_total, 15),))

        for ch in loads:
            asyncio.run(stats.sub_dispatched_info(warm, chars=ch, req_num=1))
            rpyc_state.sub_dispatched_info(warm.connection_key, ch, 1)
        self.assertEqual(warm.dispatched_prompt_chars, 0)
        self.assertEqual(warm.dispatched_req_num, 0)
        self.assertEqual(rpyc_state.get_dispatched_info((warm.connection_key,)), ((0, 0),))

        # Extra defensive release must clamp at 0 (no negative drift).
        asyncio.run(stats.sub_dispatched_info(warm, chars=500, req_num=1))
        rpyc_state.sub_dispatched_info(warm.connection_key, 500, 1)
        self.assertEqual(warm.dispatched_prompt_chars, 0)
        self.assertEqual(warm.dispatched_req_num, 0)
        self.assertEqual(rpyc_state.get_dispatched_info((warm.connection_key,)), ((0, 0),))

    def test_min_rel_threshold_validation(self):
        with patch.dict(
            os.environ,
            {
                "LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST": "1",
                "LIGHTLLM_PD_CACHE_AWARE_REL_THRESHOLD": "2.5",
                "LIGHTLLM_PD_CACHE_AWARE_MIN_REL_THRESHOLD": "3.0",
            },
        ):
            with self.assertRaises(ValueError):
                build_cache_aware_config_from_env()
        with patch.dict(
            os.environ,
            {
                "LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST": "1",
                "LIGHTLLM_PD_CACHE_AWARE_REL_THRESHOLD": "2.5",
                "LIGHTLLM_PD_CACHE_AWARE_MIN_REL_THRESHOLD": "0.5",
            },
        ):
            with self.assertRaises(ValueError):
                build_cache_aware_config_from_env()

    def test_cache_tree_capacity_env_overrides_apply_to_config_and_rpyc_state(self):
        from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_server import PromptCacheTreeState

        with patch.dict(
            os.environ,
            {
                "LIGHTLLM_PD_CACHE_TREE_MAX_NODES": "8000000",
                "LIGHTLLM_PD_CACHE_TREE_EVICT_BATCH": "50000",
            },
            clear=False,
        ):
            os.environ.pop("LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST", None)
            cfg = build_cache_aware_config_from_env()
            state = PromptCacheTreeState()
        self.assertFalse(cfg.uncached_cost_routing)
        self.assertEqual(cfg.max_node_count, 8_000_000)
        self.assertEqual(cfg.evict_node_batch, 50_000)
        self.assertEqual(state.prompt_cache_tree.max_node_count, 8_000_000)
        self.assertEqual(state.prompt_cache_tree.evict_node_batch, 50_000)

        with patch.dict(os.environ, {"LIGHTLLM_PD_CACHE_TREE_MAX_NODES": "-1"}):
            with self.assertRaises(ValueError):
                build_cache_aware_config_from_env()
        with patch.dict(os.environ, {"LIGHTLLM_PD_CACHE_TREE_EVICT_BATCH": "0"}):
            with self.assertRaises(ValueError):
                build_cache_aware_config_from_env()

    def test_pd_cache_aware_abs_threshold_protects_short_warm_hit_on_busy_8dp_node(self):
        cfg = CacheAwareConfig(
            cache_threshold=0.05,
            balance_rel_threshold=2.5,
            balance_abs_threshold=800_000,
            uncached_cost_routing=True,
        )
        policy = CacheAwarePolicy(_LocalTreeAdapter(cfg), cfg)
        prefix = "a" * 18_000
        prompt = prefix + ("b" * 2_000)
        warm = _worker("10.0.0.1:8000", chars=600_000, reqs=2)
        idle = _worker("10.0.0.2:8000", chars=0, reqs=0)
        asyncio.run(
            policy.prompt_cache_tree.insert_sampled(sample_prompt_key(prefix, cfg.sample_stride), warm.connection_key, cfg.sample_stride)
        )

        # 602K > 20K * 2.5 = 50K, but excess (582K) <= abs_threshold (800K) -> stays on warm 8-DP node!
        sel, extra = asyncio.run(policy.select_worker([warm, idle], prompt))
        self.assertIs(sel, warm)
        self.assertGreater(extra.estimated_cache_hit_rate, 0.85)

        # Once warm node exceeds BOTH rel AND abs (1,002K - 20K = 982K > 800K), spills to idle.
        warm_heavy = _worker("10.0.0.1:8000", chars=1_000_000, reqs=5)
        sel2, extra2 = asyncio.run(policy.select_worker([warm_heavy, idle], prompt))
        self.assertIs(sel2, idle)
        self.assertEqual(extra2.estimated_cache_hit_rate, 0.0)

        with patch.dict(
            os.environ,
            {
                "LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST": "1",
                "LIGHTLLM_PD_CACHE_AWARE_ABS_THRESHOLD": "1000000",
            },
            clear=False,
        ):
            cfg_env = build_cache_aware_config_from_env()
        self.assertEqual(cfg_env.balance_abs_threshold, 1_000_000)

        with patch.dict(os.environ, {"LIGHTLLM_PD_CACHE_AWARE_ABS_THRESHOLD": "-1"}, clear=False):
            with self.assertRaises(ValueError):
                build_cache_aware_config_from_env()

        # Positional constructor backward compatibility (balance_abs_threshold is kw_only).
        pos_cfg = CacheAwareConfig(0.5, 1.5, 1.0, 2.0)
        self.assertEqual((pos_cfg.cache_threshold, pos_cfg.balance_rel_threshold, pos_cfg.min_balance_rel_threshold, pos_cfg.max_balance_rel_threshold), (0.5, 1.5, 1.0, 2.0))
        self.assertEqual(pos_cfg.balance_abs_threshold, 0)

        # LengthTieredCacheAwareConfig.from_env() propagates LIGHTLLM_PD_CACHE_AWARE_ABS_THRESHOLD
        # and LengthTieredCacheAwarePolicy applies it on comparable post-penalty projections.
        from lightllm.server.httpserver_for_pd_master.pd_selector.tiered_dualpath import (
            LengthTieredCacheAwareConfig,
            LengthTieredCacheAwarePolicy,
        )

        with patch.dict(
            os.environ,
            {
                "LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST": "1",
                "LIGHTLLM_PD_CACHE_AWARE_ABS_THRESHOLD": "800000",
                "LIGHTLLM_CACHE_AWARE_MIN_MATCHED_TOKENS": "8192",
            },
            clear=False,
        ):
            tcfg = LengthTieredCacheAwareConfig.from_env()
        self.assertEqual(tcfg.balance_abs_threshold, 800_000)
        self.assertEqual(tcfg.min_matched_tokens, 8_192)

        tpolicy = LengthTieredCacheAwarePolicy(_LocalTreeAdapter(tcfg), tcfg)
        asyncio.run(
            tpolicy.prompt_cache_tree.insert_sampled(
                sample_prompt_key(prefix, tcfg.sample_stride), warm.connection_key, tcfg.sample_stride
            )
        )
        # Warm node (600K) vs idle cold (0) on 20K warm hit: excess <= 800K -> stays on warm!
        warm_t = _worker("10.0.0.1:8000", chars=600_000, reqs=2)
        idle_t = _worker("10.0.0.2:8000", chars=0, reqs=0)
        tsel, _ = asyncio.run(tpolicy.select_worker([warm_t, idle_t], prompt))
        self.assertIs(tsel, warm_t)

        # Once warm excess exceeds 800K (e.g. 1,500K chars), spills to idle cold node.
        warm_t_heavy = _worker("10.0.0.1:8000", chars=1_500_000, reqs=5)
        tsel2, _ = asyncio.run(tpolicy.select_worker([warm_t_heavy, idle_t], prompt))
        self.assertIs(tsel2, idle_t)

        # All-warm unequal-penalty co-owner regression: both W0 and W1 hold the prefix in
        # candidate_matches. W0 has lower raw pending_chars (50K) so single-owner resolution
        # would pick W0, but W0 carries an active long prefill (2.5x penalty -> ~129K) while W1
        # is clean (80K chars -> ~81.6K). With balance_abs_threshold > 0, both co-owners must be
        # recognized as warm (has_non_owners=False) so W1 is selected with warm hit metadata.
        tpolicy_multi = LengthTieredCacheAwarePolicy(_LocalTreeAdapter(tcfg), tcfg)
        w0 = _worker("10.0.0.1:8000", chars=50_000, reqs=1)
        w0.dispatched_long_req_num = 1
        w1 = _worker("10.0.0.2:8000", chars=80_000, reqs=1)
        w1.dispatched_long_req_num = 0
        asyncio.run(
            tpolicy_multi.prompt_cache_tree.insert_sampled(
                sample_prompt_key(prefix, tcfg.sample_stride), w0.connection_key, tcfg.sample_stride
            )
        )
        asyncio.run(
            tpolicy_multi.prompt_cache_tree.insert_sampled(
                sample_prompt_key(prefix, tcfg.sample_stride), w1.connection_key, tcfg.sample_stride
            )
        )
        tsel_multi, extra_multi = asyncio.run(
            tpolicy_multi.select_worker([w0, w1], prompt, input_token_num=4_000)
        )
        self.assertIs(tsel_multi, w1)
        self.assertGreater(extra_multi.estimated_cache_hit_rate, 0.8)
        self.assertIsNotNone(extra_multi.effective_prefill_load_chars)
        self.assertLess(extra_multi.effective_prefill_load_chars, len(prompt) * 0.25)


class TestPrefixCredit(unittest.TestCase):
    def choose(self, hit, queued, *, credit='1.25', age=0, ttl=0):
        from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import PromptCacheMatchResult
        import time

        env = {'LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST': '1',
               'LIGHTLLM_PD_CACHE_AWARE_PREFIX_CREDIT': credit,
               'LIGHTLLM_PD_CACHE_AWARE_OWNER_STALE_TTL_S': str(ttl)}
        with patch.dict(os.environ, env):
            cfg = build_cache_aware_config_from_env()
        policy = CacheAwarePolicy(_LocalTreeAdapter(cfg), cfg)
        owner = _worker('owner', chars=queued, reqs=1)
        idle = _worker('idle')
        match = PromptCacheMatchResult(prefill_node='owner', matched_char_count=hit,
                                       input_char_count=100000, last_insert_time=time.monotonic() - age)
        selected, info = asyncio.run(policy.select_worker([owner, idle], 'x' * 100000, prefetched_cache=(match, 0)))
        return selected.connection_key, info.estimated_cache_hit_rate

    def test_small_hit_cannot_justify_large_queue(self):
        self.assertEqual(self.choose(6000, 80000), ('idle', 0))
        self.assertEqual(self.choose(6000, 80000, credit=''), ('owner', 0.06))

    def test_large_hit_justifies_wait(self):
        self.assertEqual(self.choose(90000, 100000), ('owner', 0.9))
        self.assertEqual(self.choose(90000, 115000), ('idle', 0))

    def test_expired_owner_gets_no_credit(self):
        self.assertEqual(self.choose(90000, 1000, age=61, ttl=60), ('idle', 0))

    def test_invalid_credit(self):
        for value in ('-1', 'nan', 'inf', '0'):
            with self.assertRaises(ValueError):
                self.choose(6000, 80000, credit=value)


if __name__ == "__main__":
    unittest.main()
