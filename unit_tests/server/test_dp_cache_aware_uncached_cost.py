"""CPU-runnable unittest suite for intra-node DpCacheAwareBalancer uncached-cost routing & PrefillTimeLog."""

from __future__ import annotations

import os
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lightllm.server.router.req_queue.dp_balancer.cache_aware import (
    DP_CACHE_AWARE_ABS_THRESHOLD_ENV,
    DP_CACHE_AWARE_CACHE_THRESHOLD_ENV,
    DP_CACHE_AWARE_REL_THRESHOLD_ENV,
    DP_CACHE_AWARE_UNCACHED_COST_ENV,
    DpCacheAwareBalancer,
    DpCacheAwareConfig,
)
from lightllm.utils.profiler import PrefillTimeLog


class _FakeQueue:
    def __init__(self, running_max_req_size: int = 64):
        self.running_max_req_size = running_max_req_size
        self.waiting_req_list = []

    def extend(self, req_group):
        self.waiting_req_list.extend(req_group)


class _FakeReq:
    def __init__(self, prompt_ids: np.ndarray, *, disable_prompt_cache: bool = False, shm_cur_kv_len: int = 0):
        self._prompt_ids = np.asarray(prompt_ids, dtype=np.int64)
        self.input_len = int(len(self._prompt_ids))
        self.shm_cur_kv_len = int(shm_cur_kv_len)
        self.shm_prompt_ids = True  # Prevent shm attach/detach in unit tests.
        self.sample_params = SimpleNamespace(
            suggested_dp_index=-1,
            disable_prompt_cache=disable_prompt_cache,
        )

    def get_prompt_ids_numpy(self):
        return self._prompt_ids


class _FakeBatch:
    def __init__(self, reqs):
        self.reqs = list(reqs)


class TestDpCacheAwareUncachedCost(unittest.TestCase):
    def setUp(self):
        self._orig_env = {
            k: os.environ.get(k)
            for k in (
                DP_CACHE_AWARE_UNCACHED_COST_ENV,
                DP_CACHE_AWARE_REL_THRESHOLD_ENV,
                DP_CACHE_AWARE_ABS_THRESHOLD_ENV,
                DP_CACHE_AWARE_CACHE_THRESHOLD_ENV,
            )
        }
        for k in self._orig_env:
            os.environ.pop(k, None)
        self.addCleanup(self._restore_env)
        random.seed(0)

    def _restore_env(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _make_balancer(self, dp_size: int = 8, *, use_uncached_cost: bool = False, rel_threshold: float = 1.8):
        queues = [_FakeQueue() for _ in range(dp_size)]
        cfg = DpCacheAwareConfig(
            cache_threshold=0.5,
            balance_rel_threshold=rel_threshold,
            block_size=256,
            use_uncached_cost=use_uncached_cost,
        )
        return DpCacheAwareBalancer(dp_size, queues, run_mode="prefill", config=cfg), queues

    def test_env_defaults_and_validation(self):
        queues = [_FakeQueue() for _ in range(4)]
        bal = DpCacheAwareBalancer(4, queues, run_mode="prefill")
        self.assertFalse(bal.config.use_uncached_cost)
        self.assertAlmostEqual(bal.config.balance_rel_threshold, 1.8)
        self.assertAlmostEqual(bal.config.cache_threshold, 0.5)

        os.environ[DP_CACHE_AWARE_UNCACHED_COST_ENV] = "1"
        os.environ[DP_CACHE_AWARE_REL_THRESHOLD_ENV] = "2.2"
        os.environ[DP_CACHE_AWARE_CACHE_THRESHOLD_ENV] = "0.4"
        bal2 = DpCacheAwareBalancer(4, queues, run_mode="prefill")
        self.assertTrue(bal2.config.use_uncached_cost)
        self.assertAlmostEqual(bal2.config.balance_rel_threshold, 2.2)
        self.assertAlmostEqual(bal2.config.cache_threshold, 0.4)

        os.environ[DP_CACHE_AWARE_UNCACHED_COST_ENV] = "maybe"
        with self.assertRaises(ValueError):
            DpCacheAwareBalancer(4, queues, run_mode="prefill")

        os.environ[DP_CACHE_AWARE_UNCACHED_COST_ENV] = "1"
        os.environ[DP_CACHE_AWARE_REL_THRESHOLD_ENV] = "0"
        with self.assertRaises(ValueError):
            DpCacheAwareBalancer(4, queues, run_mode="prefill")

        os.environ[DP_CACHE_AWARE_REL_THRESHOLD_ENV] = "1.8"
        os.environ[DP_CACHE_AWARE_CACHE_THRESHOLD_ENV] = "1.5"
        with self.assertRaises(ValueError):
            DpCacheAwareBalancer(4, queues, run_mode="prefill")

    def test_high_hit_stays_sticky_even_with_idle_ranks_when_enabled(self):
        prefix = np.arange(1, 50_001, dtype=np.int64)
        follow = np.concatenate([prefix[:48_000], np.arange(900_001, 902_001, dtype=np.int64)])

        # Enabled: rank 2 has 4K queued load, ranks 0,1,3..7 are idle.
        # 50K prompt with 96% hit (2K uncached) -> cache_proj=6K <= 50K*1.8=90K -> stays on rank 2!
        bal_on, queues_on = self._make_balancer(8, use_uncached_cost=True)
        bal_on.prefix_cache.insert(bal_on.prefix_cache.hash_prefixes(prefix), dp_index=2)
        busy_req = _FakeReq(np.arange(700_001, 704_001, dtype=np.int64))
        queues_on[2].extend([busy_req])

        req_on = _FakeReq(follow)
        bal_on.assign_reqs_to_dp(None, [[req_on]])
        self.assertEqual(req_on.sample_params.suggested_dp_index, 2)
        # Cached hit = 47,872 (187*256), uncached = 50,000 - 47,872 = 2,128.
        self.assertLess(req_on._dp_cache_aware_est_uncached, 2500)

        # Default OFF: original idle-rank branch dumps it off rank 2 onto an idle rank!
        bal_off, queues_off = self._make_balancer(8, use_uncached_cost=False)
        bal_off.prefix_cache.insert(bal_off.prefix_cache.hash_prefixes(prefix), dp_index=2)
        queues_off[2].extend([_FakeReq(np.arange(700_001, 704_001, dtype=np.int64))])

        req_off = _FakeReq(follow)
        bal_off.assign_reqs_to_dp(None, [[req_off]])
        self.assertNotEqual(req_off.sample_params.suggested_dp_index, 2)
        self.assertFalse(hasattr(req_off, "_dp_cache_aware_est_uncached"))

    def test_overloaded_cache_rank_still_spills_to_idle_rank(self):
        bal, queues = self._make_balancer(4, use_uncached_cost=True, rel_threshold=1.8)

        # Case 1: Short 2K prompt (60% cached -> ~800 unc) on congested rank 1 (16K load) spills to idle rank.
        short_prefix = np.arange(1, 2_049, dtype=np.int64)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(short_prefix), dp_index=1)
        queues[1].extend([_FakeReq(np.arange(10_000, 26_000, dtype=np.int64))])  # 16K load
        short_req = _FakeReq(np.concatenate([short_prefix[:1_280], np.arange(50_000, 50_768, dtype=np.int64)]))
        bal.assign_reqs_to_dp(None, [[short_req]])
        self.assertNotEqual(short_req.sample_params.suggested_dp_index, 1)

        # Case 2: Large 100K prompt (95% cached -> ~5K unc) when rank 0 has 200K real uncached load spills to idle rank.
        bal2, queues2 = self._make_balancer(4, use_uncached_cost=True, rel_threshold=1.8)
        big_prefix = np.arange(1, 100_001, dtype=np.int64)
        bal2.prefix_cache.insert(bal2.prefix_cache.hash_prefixes(big_prefix), dp_index=0)
        queues2[0].extend([_FakeReq(np.arange(200_000, 400_000, dtype=np.int64))])  # 200K real load
        big_req = _FakeReq(np.concatenate([big_prefix[:95_000], np.arange(800_000, 805_000, dtype=np.int64)]))
        bal2.assign_reqs_to_dp(None, [[big_req]])
        self.assertNotEqual(big_req.sample_params.suggested_dp_index, 0)

    def test_waiting_and_inflight_loads_use_uncached_estimate(self):
        bal, queues = self._make_balancer(2, use_uncached_cost=True)
        # Rank 0 has two 100K 95%-cached reqs queued (real uncached = 5K each -> 10K total).
        prefix = np.arange(1, 100_001, dtype=np.int64)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(prefix), dp_index=0)
        # Rank 1 has one 60K uncached req in current_batch (real uncached = 60K).
        r1 = _FakeReq(np.arange(300_000, 360_000, dtype=np.int64), shm_cur_kv_len=0)
        r1.sample_params.suggested_dp_index = 1
        cur_batch = _FakeBatch([r1])

        follow = np.concatenate([prefix[:95_000], np.arange(900_000, 905_000, dtype=np.int64)])
        c1, c2 = _FakeReq(follow), _FakeReq(follow)
        bal.assign_reqs_to_dp(cur_batch, [[c1], [c2]])
        self.assertEqual(c1.sample_params.suggested_dp_index, 0)
        self.assertEqual(c2.sample_params.suggested_dp_index, 0)

        # Next completely uncached 10K prompt sees rank 0 load ~10K vs rank 1 load 60K -> picks rank 0!
        new_uncached = _FakeReq(np.arange(500_000, 510_000, dtype=np.int64))
        bal.assign_reqs_to_dp(cur_batch, [[new_uncached]])
        self.assertEqual(new_uncached.sample_params.suggested_dp_index, 0)

    def test_prefill_timelog_aggregation_and_unready_event_safety(self):
        with self.assertRaises(ValueError):
            PrefillTimeLog(every=0, rank=0)

        # Non-rank-0 never emits a report.
        tl_r1 = PrefillTimeLog(every=1, rank=1, dp_size=8)
        tl_r1.begin(local_tokens=4096)
        self.assertIsNone(tl_r1.finish(requests=2, skip_decoder=True))

        # Rank-0 aggregates wall/gap/kv_trans/dp_toks/skip_decoder accurately.
        tl = PrefillTimeLog(every=2, rank=0, dp_size=4)
        tl.record_kv_trans(12.5)
        tl.begin(local_tokens=8000)
        tl._cur_dp_toks = [8000, 4000, 4000, 0]  # mean=4000, max=8000, imbalance=2.0
        self.assertIsNone(tl.finish(requests=3, skip_decoder=True))

        tl.begin(local_tokens=6000)
        tl._cur_dp_toks = [6000, 6000, 6000, 6000]  # mean=6000, max=6000, imbalance=1.0
        # Simulate an unready CUDA event (e.g., empty rank 0 skipping sync_event.synchronize()).
        class _UnreadyEvent:
            def elapsed_time(self, _other):
                raise RuntimeError("Both events must be completed before calculating elapsed time")

        tl._cur_events = {"round_start": _UnreadyEvent(), "round_end": _UnreadyEvent()}
        with patch("lightllm.utils.profiler.logger.info") as mock_log:
            report = tl.finish(requests=5, skip_decoder=False)
        self.assertIsNotNone(report)
        self.assertEqual(report["steps"], 2)
        self.assertEqual(report["window"], 2)
        self.assertIsNone(report["gpu_ms"])
        self.assertAlmostEqual(report["kv_trans_ms"], 6.25)
        self.assertEqual(report["kv_trans_hits"], 1)
        self.assertAlmostEqual(report["dp_toks_mean"], 5000.0)
        self.assertAlmostEqual(report["dp_toks_max"], 7000.0)
        self.assertAlmostEqual(report["dp_imbalance"], 1.5)
        self.assertEqual(report["dp_toks_last"], [6000, 6000, 6000, 6000])
        self.assertAlmostEqual(report["reqs_mean"], 4.0)
        self.assertAlmostEqual(report["skip_decoder_pct"], 50.0)
        self.assertEqual(tl.samples, [])
        mock_log.assert_called_once()

    def test_disable_prompt_cache_does_not_pollute_prefix_index_and_env_knobs(self):
        from lightllm.server.router.req_queue.dp_balancer.dualpath import DpTieredCacheAwareBalancer

        with patch.dict(
            os.environ,
            {
                "LIGHTLLM_DP_CACHE_AWARE_MAX_ENTRIES": "2048",
                "LIGHTLLM_DP_CACHE_AWARE_BLOCK_SIZE": "512",
                "LIGHTLLM_DP_CACHE_AWARE_UNCACHED_COST": "1",
            },
            clear=False,
        ):
            queues = [_FakeQueue() for _ in range(2)]
            bal = DpCacheAwareBalancer(dp_size_in_node=2, inner_queues=queues, run_mode="prefill")
            self.assertEqual(bal.config.max_cache_entries, 2048)
            self.assertEqual(bal.config.evict_entries, 204)
            self.assertEqual(bal.config.block_size, 512)
            self.assertEqual(bal.prefix_cache.max_entries, 2048)
            self.assertEqual(bal.prefix_cache.evict_entries, 204)
            self.assertEqual(bal.prefix_cache.block_size, 512)

            prompt = np.arange(1, 2049, dtype=np.int64)
            disabled_req = _FakeReq(prompt)
            disabled_req.sample_params.disable_prompt_cache = True
            bal.assign_reqs_to_dp(None, [[disabled_req]])
            self.assertEqual(len(bal.prefix_cache), 0)

            enabled_req = _FakeReq(prompt)
            bal.assign_reqs_to_dp(None, [[enabled_req]])
            self.assertGreater(len(bal.prefix_cache), 0)

            tqueues = [_FakeQueue() for _ in range(2)]
            tbal = DpTieredCacheAwareBalancer(dp_size_in_node=2, inner_queues=tqueues, run_mode="prefill")
            self.assertEqual(tbal.config.max_cache_entries, 2048)
            self.assertEqual(tbal.config.evict_entries, 204)
            self.assertEqual(tbal.config.block_size, 512)
            disabled_req2 = _FakeReq(prompt)
            disabled_req2.sample_params.disable_prompt_cache = True
            tbal.assign_reqs_to_dp(None, [[disabled_req2]])
            self.assertEqual(len(tbal.prefix_cache), 0)

    def test_shallow_system_prompt_owner_cannot_hijack_deep_multiturn_owner(self):
        """A DP rank holding only a shallow shared system prompt must not bypass rel_threshold=8.0."""
        from lightllm.server.router.req_queue.dp_balancer.dualpath import (
            DpTieredCacheAwareBalancer,
            DpTieredCacheAwareConfig,
        )

        # Shared 10K system prompt on DP5 vs 150K multi-turn session history on DP3 (156K prompt).
        sys_prompt = np.arange(1, 10_241, dtype=np.int64)  # 10,240 tokens -> 9,728 (19*512)
        full_turn4 = np.concatenate([sys_prompt, np.arange(200_000, 340_000, dtype=np.int64)])  # 150,240
        turn5 = np.concatenate([full_turn4, np.arange(500_000, 506_000, dtype=np.int64)])  # 156,240

        # 1) DpCacheAwareBalancer: DP3 has 150K queued (well below 156K * 8.0 = 1.25M), DP5 is idle.
        queues = [_FakeQueue() for _ in range(8)]
        cfg = DpCacheAwareConfig(
            cache_threshold=0.05,
            balance_rel_threshold=8.0,
            block_size=512,
            use_uncached_cost=True,
            min_matched_tokens=4096,
        )
        bal = DpCacheAwareBalancer(8, queues, run_mode="prefill", config=cfg)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(full_turn4), dp_index=3)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(sys_prompt), dp_index=5)
        queues[3].extend([_FakeReq(np.arange(700_000, 850_000, dtype=np.int64))])  # 150K load on DP3

        req = _FakeReq(turn5)
        bal.assign_reqs_to_dp(None, [[req]])
        self.assertEqual(req.sample_params.suggested_dp_index, 3)

        # 2) When DP3 IS genuinely overloaded (> 8.0x), fallback prefers shallow owner DP5 over cold idle ranks!
        queues[3].extend([_FakeReq(np.arange(1_000_000, 2_500_000, dtype=np.int64))])  # +1.5M -> 1.65M load
        req_overflow = _FakeReq(turn5)
        bal.assign_reqs_to_dp(None, [[req_overflow]])
        self.assertEqual(req_overflow.sample_params.suggested_dp_index, 5)
        self.assertLess(req_overflow._dp_cache_aware_est_uncached, len(turn5))

        # 3) DpTieredCacheAwareBalancer parity: DP3 keeps deep multi-turn hit over shallow idle DP5.
        tqueues = [_FakeQueue() for _ in range(8)]
        tcfg = DpTieredCacheAwareConfig(
            cache_threshold=0.05,
            balance_rel_threshold=8.0,
            block_size=512,
            min_matched_tokens=4096,
        )
        tbal = DpTieredCacheAwareBalancer(8, tqueues, run_mode="prefill", config=tcfg)
        tbal.prefix_cache.insert(tbal.prefix_cache.hash_prefixes(full_turn4), dp_index=3)
        tbal.prefix_cache.insert(tbal.prefix_cache.hash_prefixes(sys_prompt), dp_index=5)
        tqueues[3].extend([_FakeReq(np.arange(700_000, 850_000, dtype=np.int64))])
        treq = _FakeReq(turn5)
        tbal.assign_reqs_to_dp(None, [[treq]])
        self.assertEqual(treq.sample_params.suggested_dp_index, 3)

    def test_dp_cache_aware_abs_threshold_protects_short_warm_hit_and_env_validation(self):
        prefix = np.arange(1, 15_361, dtype=np.int64)
        warm_16k = np.concatenate([prefix, np.arange(900_000, 901_024, dtype=np.int64)])  # 16,384 tokens

        # Without abs_threshold: DP0 has 128K queued (1 long cold req), DP1 idle -> 129K > 16K*4=65K -> bounces.
        q0 = [_FakeQueue() for _ in range(2)]
        cfg0 = DpCacheAwareConfig(
            cache_threshold=0.05, balance_rel_threshold=4.0, balance_abs_threshold=0, block_size=512, use_uncached_cost=True
        )
        bal0 = DpCacheAwareBalancer(2, q0, run_mode="prefill", config=cfg0)
        bal0.prefix_cache.insert(bal0.prefix_cache.hash_prefixes(prefix), dp_index=0)
        q0[0].extend([_FakeReq(np.arange(500_000, 628_000, dtype=np.int64))])
        r0 = _FakeReq(warm_16k)
        bal0.assign_reqs_to_dp(None, [[r0]])
        self.assertEqual(r0.sample_params.suggested_dp_index, 1)

        # With abs_threshold=200_000: 129K - 16K = 113K <= 200K -> stays sticky on DP0!
        q1 = [_FakeQueue() for _ in range(2)]
        cfg1 = DpCacheAwareConfig(
            cache_threshold=0.05,
            balance_rel_threshold=4.0,
            balance_abs_threshold=200_000,
            block_size=512,
            use_uncached_cost=True,
        )
        bal1 = DpCacheAwareBalancer(2, q1, run_mode="prefill", config=cfg1)
        bal1.prefix_cache.insert(bal1.prefix_cache.hash_prefixes(prefix), dp_index=0)
        q1[0].extend([_FakeReq(np.arange(500_000, 628_000, dtype=np.int64))])
        r1 = _FakeReq(warm_16k)
        bal1.assign_reqs_to_dp(None, [[r1]])
        self.assertEqual(r1.sample_params.suggested_dp_index, 0)

        # Once load exceeds BOTH rel AND abs (> 200K excess), spills to DP1.
        q1[0].extend([_FakeReq(np.arange(628_000, 756_000, dtype=np.int64))])  # total ~257K (> 200K + 16K)
        r2 = _FakeReq(warm_16k)
        bal1.assign_reqs_to_dp(None, [[r2]])
        self.assertEqual(r2.sample_params.suggested_dp_index, 1)

        # Env parsing & negative validation.
        with patch.dict(os.environ, {DP_CACHE_AWARE_ABS_THRESHOLD_ENV: "65536"}, clear=False):
            bal_env = DpCacheAwareBalancer(2, [_FakeQueue(), _FakeQueue()], run_mode="prefill")
            self.assertEqual(bal_env.config.balance_abs_threshold, 65536)
        with patch.dict(os.environ, {DP_CACHE_AWARE_ABS_THRESHOLD_ENV: "-1"}, clear=False):
            with self.assertRaises(ValueError):
                DpCacheAwareBalancer(2, [_FakeQueue(), _FakeQueue()], run_mode="prefill")

    def test_fallback_uncached_cost_pricing_and_abs_threshold_mode_scope(self):
        from lightllm.server.router.req_queue.dp_balancer.dualpath import (
            DpTieredCacheAwareBalancer,
            DpTieredCacheAwareConfig,
        )

        # 1) 3-rank uncached-cost fallback selection: DP0 is cold idle (load=0, proj=100K),
        #    DP1 is lightly loaded shallow warm (load=1K, 80K match -> uncached=20K, proj=21K),
        #    DP2 is deep warm (load=50K, 90K match -> uncached=10K, proj=60K), rel=2.0.
        #    Fallback MUST select DP1 (proj=21K < cold DP0 proj=100K), then 60K > 21K*2.0=42K spills to DP1!
        p90 = np.arange(1, 90_113, dtype=np.int64)  # 90,112 tokens (176 * 512)
        p80 = p90[:80_385]  # 79,872 tokens (156 * 512) -> < 95% of 90K so DP1 is fallback, not near-longest
        prompt_100k = np.concatenate([p90, np.arange(500_000, 509_888, dtype=np.int64)])
        q = [_FakeQueue() for _ in range(3)]
        cfg = DpCacheAwareConfig(
            cache_threshold=0.05,
            balance_rel_threshold=2.0,
            block_size=512,
            use_uncached_cost=True,
            min_matched_tokens=4096,
        )
        bal = DpCacheAwareBalancer(3, q, run_mode="prefill", config=cfg)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(p80), dp_index=1)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(p90), dp_index=2)
        q[1].extend([_FakeReq(np.arange(600_000, 601_000, dtype=np.int64))])  # 1K load on shallow warm DP1
        q[2].extend([_FakeReq(np.arange(700_000, 750_000, dtype=np.int64))])  # 50K load on deep warm DP2
        req = _FakeReq(prompt_100k)
        bal.assign_reqs_to_dp(None, [[req]])
        self.assertEqual(req.sample_params.suggested_dp_index, 1)

        # 2) Decode mode counts requests (not tokens): ignores balance_abs_threshold AND keeps legacy
        #    all-owners ranking (without prefill >=95% filter or shallow fallback tie-break).
        dq = [_FakeQueue() for _ in range(2)]
        dcfg = DpCacheAwareConfig(
            cache_threshold=0.5,
            balance_rel_threshold=1.5,
            balance_abs_threshold=65_536,
            block_size=256,
        )
        dbal = DpCacheAwareBalancer(2, dq, run_mode="decode", config=dcfg)
        dec_prefix = np.arange(1, 2_049, dtype=np.int64)
        dbal.prefix_cache.insert(dbal.prefix_cache.hash_prefixes(dec_prefix), dp_index=0)
        # DP0 has 5 reqs, DP1 has 1 req -> (5+1)=6 > (1+1)*1.5=3 -> must spill to DP1 despite abs_threshold=65536!
        dq[0].extend([_FakeReq(np.arange(10_000 + i * 10, 10_010 + i * 10, dtype=np.int64)) for i in range(5)])
        dq[1].extend([_FakeReq(np.arange(20_000, 20_010, dtype=np.int64))])
        dreq = _FakeReq(dec_prefix)
        dbal.assign_reqs_to_dp(None, [[dreq]])
        self.assertEqual(dreq.sample_params.suggested_dp_index, 1)

        # Decode mode with deep busy owner (DP0, 100% match, 1 req) vs shallow idle owner (DP1, 60% match, 0 reqs):
        # without prefill >=95% filter, idle qualifying DP1 is chosen directly as cache_dp_index.
        dq2 = [_FakeQueue() for _ in range(2)]
        dcfg2 = DpCacheAwareConfig(cache_threshold=0.5, balance_rel_threshold=8.0, block_size=256)
        dbal2 = DpCacheAwareBalancer(2, dq2, run_mode="decode", config=dcfg2)
        dec_full = np.arange(1, 2_561, dtype=np.int64)
        dec_60 = dec_full[:1_537]
        dbal2.prefix_cache.insert(dbal2.prefix_cache.hash_prefixes(dec_full), dp_index=0)
        dbal2.prefix_cache.insert(dbal2.prefix_cache.hash_prefixes(dec_60), dp_index=1)
        dq2[0].extend([_FakeReq(np.arange(30_000, 30_100, dtype=np.int64))])
        dreq2 = _FakeReq(dec_full)
        dbal2.assign_reqs_to_dp(None, [[dreq2]])
        self.assertEqual(dreq2.sample_params.suggested_dp_index, 1)

        # Positional constructor backward compatibility (balance_abs_threshold is kw_only).
        pos_cfg = DpCacheAwareConfig(0.5, 1.8, 512)
        self.assertEqual((pos_cfg.cache_threshold, pos_cfg.balance_rel_threshold, pos_cfg.block_size), (0.5, 1.8, 512))
        self.assertEqual(pos_cfg.balance_abs_threshold, 0)

        # 3) DpTieredCacheAwareBalancer reads LIGHTLLM_DP_CACHE_AWARE_ABS_THRESHOLD, compares
        #    post-penalty projections consistently, and handles all-owners cleanly.
        with patch.dict(os.environ, {DP_CACHE_AWARE_ABS_THRESHOLD_ENV: "200000"}, clear=False):
            tcfg_env = DpTieredCacheAwareConfig.from_env()
            self.assertEqual(tcfg_env.balance_abs_threshold, 200_000)

        short_pfx = np.arange(1, 15_361, dtype=np.int64)
        warm_16k = np.concatenate([short_pfx, np.arange(900_000, 901_024, dtype=np.int64)])

        # Without abs_threshold: DP2 has 80K load (1 long req -> 1.8x sla-short penalty -> 146K / 2.0 = 73K > 16K) -> bounces.
        tq0 = [_FakeQueue() for _ in range(4)]
        tcfg0 = DpTieredCacheAwareConfig(
            cache_threshold=0.05,
            balance_rel_threshold=2.0,
            balance_abs_threshold=0,
            block_size=512,
            min_matched_tokens=4096,
        )
        tbal0 = DpTieredCacheAwareBalancer(4, tq0, run_mode="prefill", config=tcfg0)
        tbal0.prefix_cache.insert(tbal0.prefix_cache.hash_prefixes(short_pfx), dp_index=2)
        tq0[2].extend([_FakeReq(np.arange(500_000, 580_000, dtype=np.int64))])
        treq0 = _FakeReq(warm_16k)
        tbal0.assign_reqs_to_dp(None, [[treq0]])
        self.assertNotEqual(treq0.sample_params.suggested_dp_index, 2)

        # With abs_threshold=200_000: penalized excess (146K - 16K = 130K <= 200K) -> stays on DP2!
        tq = [_FakeQueue() for _ in range(4)]
        tcfg = DpTieredCacheAwareConfig(
            cache_threshold=0.05,
            balance_rel_threshold=2.0,
            balance_abs_threshold=200_000,
            block_size=512,
            min_matched_tokens=4096,
        )
        tbal = DpTieredCacheAwareBalancer(4, tq, run_mode="prefill", config=tcfg)
        tbal.prefix_cache.insert(tbal.prefix_cache.hash_prefixes(short_pfx), dp_index=2)
        tq[2].extend([_FakeReq(np.arange(500_000, 580_000, dtype=np.int64))])
        treq = _FakeReq(warm_16k)
        tbal.assign_reqs_to_dp(None, [[treq]])
        self.assertEqual(treq.sample_params.suggested_dp_index, 2)

        # Penalized fallback comparison: if all non-owners also carry a 100K long req (post-penalty 210K),
        # DP2 with 130K (post-penalty 236K) has post-penalty excess only 26K <= 50K -> stays on DP2!
        tq_pen = [_FakeQueue() for _ in range(2)]
        tcfg_pen = DpTieredCacheAwareConfig(
            cache_threshold=0.05,
            balance_rel_threshold=1.05,
            balance_abs_threshold=50_000,
            block_size=512,
            min_matched_tokens=4096,
        )
        tbal_pen = DpTieredCacheAwareBalancer(2, tq_pen, run_mode="prefill", config=tcfg_pen)
        tbal_pen.prefix_cache.insert(tbal_pen.prefix_cache.hash_prefixes(short_pfx), dp_index=1)
        tq_pen[0].extend([_FakeReq(np.arange(400_000, 500_000, dtype=np.int64))])  # 100K long -> post-penalty 209.5K
        tq_pen[1].extend([_FakeReq(np.arange(500_000, 630_000, dtype=np.int64))])  # 130K long -> post-penalty 236.4K
        treq_pen = _FakeReq(warm_16k)
        tbal_pen.assign_reqs_to_dp(None, [[treq_pen]])
        self.assertEqual(treq_pen.sample_params.suggested_dp_index, 1)

        # Once penalized excess exceeds 200K (e.g. +80K -> 290K - 16K = 274K > 200K), spills off DP2.
        tq[2].extend([_FakeReq(np.arange(580_000, 660_000, dtype=np.int64))])
        treq_spill = _FakeReq(warm_16k)
        tbal.assign_reqs_to_dp(None, [[treq_spill]])
        self.assertNotEqual(treq_spill.sample_params.suggested_dp_index, 2)

        # All ranks are near-longest owners: picks lightest owner (no bogus default=0.0 override).
        tq_all = [_FakeQueue() for _ in range(2)]
        tbal_all = DpTieredCacheAwareBalancer(2, tq_all, run_mode="prefill", config=tcfg)
        tbal_all.prefix_cache.insert(tbal_all.prefix_cache.hash_prefixes(short_pfx), dp_index=0)
        tbal_all.prefix_cache.insert(tbal_all.prefix_cache.hash_prefixes(short_pfx), dp_index=1)
        tq_all[0].extend([_FakeReq(np.arange(500_000, 580_000, dtype=np.int64))])
        treq_all = _FakeReq(warm_16k)
        tbal_all.assign_reqs_to_dp(None, [[treq_all]])
        self.assertEqual(treq_all.sample_params.suggested_dp_index, 1)


if __name__ == "__main__":
    unittest.main()
