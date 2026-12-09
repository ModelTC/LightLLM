"""CPU-runnable unittest suite for Node-Shared Host-DRAM L2 aware DP cache-aware balancing."""

from __future__ import annotations

import os
import random
from types import SimpleNamespace
import unittest

import numpy as np

from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.router.req_queue.dp_balancer import get_dp_balancer
from lightllm.server.router.req_queue.dp_balancer.cache_aware import (
    DP_CACHE_AWARE_CACHE_THRESHOLD_ENV,
    DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV,
    DP_CACHE_AWARE_REL_THRESHOLD_ENV,
    DP_CACHE_AWARE_SHARED_L2_H2D_COST_RATIO_ENV,
    DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD_ENV,
    DP_CACHE_AWARE_UNCACHED_COST_ENV,
    HOST_PREFIX_L2_ENABLE_ENV,
    HOST_PREFIX_L2_MAX_RESTORE_PAGES_ENV,
    HOST_PREFIX_L2_MIN_RESTORE_TOKENS_ENV,
    HOST_PREFIX_L2_MIN_TOKENS_ENV,
    HOST_PREFIX_L2_NODE_SHARED_ENV,
    DpCacheAwareBalancer,
    DpCacheAwareConfig,
    _compute_shared_l2_aligned_tokens,
    _shared_l2_effective_hit_and_restore,
)


class _FakeQueue:
    def __init__(self, running_max_req_size: int = 64, args=None):
        self.running_max_req_size = running_max_req_size
        self.waiting_req_list = []
        if args is not None:
            self.args = args

    def extend(self, req_group):
        self.waiting_req_list.extend(req_group)


class _FakeReq:
    def __init__(
        self,
        prompt_ids: np.ndarray,
        *,
        input_len: int | None = None,
        disable_prompt_cache: bool = False,
        shm_cur_kv_len: int = 0,
        dp: int = -1,
    ):
        self._prompt_ids = np.asarray(prompt_ids, dtype=np.int64)
        self.input_len = int(len(self._prompt_ids) if input_len is None else input_len)
        self.shm_cur_kv_len = int(shm_cur_kv_len)
        self.shm_prompt_ids = True  # Prevent shm attach/detach in unit tests.
        self.sample_params = SimpleNamespace(
            suggested_dp_index=dp,
            disable_prompt_cache=disable_prompt_cache,
        )

    def get_prompt_ids_numpy(self):
        return self._prompt_ids


class _FakeBatch:
    def __init__(self, reqs):
        self.reqs = list(reqs)


class TestDpCacheAwareSharedL2(unittest.TestCase):
    _ENV_KEYS = (
        DP_CACHE_AWARE_UNCACHED_COST_ENV,
        DP_CACHE_AWARE_REL_THRESHOLD_ENV,
        DP_CACHE_AWARE_CACHE_THRESHOLD_ENV,
        DP_CACHE_AWARE_MIN_MATCHED_TOKENS_ENV,
        HOST_PREFIX_L2_ENABLE_ENV,
        HOST_PREFIX_L2_NODE_SHARED_ENV,
        HOST_PREFIX_L2_MIN_TOKENS_ENV,
        HOST_PREFIX_L2_MIN_RESTORE_TOKENS_ENV,
        HOST_PREFIX_L2_MAX_RESTORE_PAGES_ENV,
        DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD_ENV,
        DP_CACHE_AWARE_SHARED_L2_H2D_COST_RATIO_ENV,
    )

    def setUp(self):
        self._orig_env = {k: os.environ.get(k) for k in self._ENV_KEYS}
        for k in self._ENV_KEYS:
            os.environ.pop(k, None)
        self.addCleanup(self._restore_env)
        random.seed(0)

    def _restore_env(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    @staticmethod
    def _hybrid_args(**overrides) -> StartArgs:
        kwargs = dict(
            dp_balancer="cache_aware",
            run_mode="prefill",
            tp=8,
            dp=8,
            max_req_total_len=1_048_576,
            max_total_token_num=1_048_576,
            linear_att_hash_page_size=512,
            linear_att_page_block_num=16,
            disable_dynamic_prompt_cache=False,
        )
        kwargs.update(overrides)
        return StartArgs(**kwargs)

    @staticmethod
    def _make_balancer(
        dp_size: int = 8,
        *,
        use_uncached_cost: bool = True,
        rel_threshold: float = 8.0,
        cache_threshold: float = 0.05,
        min_matched_tokens: int = 4096,
        shared_l2_enabled: bool = True,
        shared_l2_rel_threshold: float = 1.35,
        shared_l2_big_page_tokens: int = 8192,
        shared_l2_min_tokens: int = 16_384,
        shared_l2_min_restore_tokens: int = 8192,
        shared_l2_max_restore_pages: int = 64,
        shared_l2_h2d_cost_ratio: float = 0.01,
        running_max_req_size: int = 64,
        run_mode: str = "prefill",
    ):
        queues = [_FakeQueue(running_max_req_size=running_max_req_size) for _ in range(dp_size)]
        cfg = DpCacheAwareConfig(
            cache_threshold=cache_threshold,
            balance_rel_threshold=rel_threshold,
            block_size=256,
            use_uncached_cost=use_uncached_cost,
            min_matched_tokens=min_matched_tokens,
            shared_l2_enabled=shared_l2_enabled,
            shared_l2_rel_threshold=shared_l2_rel_threshold,
            shared_l2_big_page_tokens=shared_l2_big_page_tokens,
            shared_l2_min_tokens=shared_l2_min_tokens,
            shared_l2_min_restore_tokens=shared_l2_min_restore_tokens,
            shared_l2_max_restore_pages=shared_l2_max_restore_pages,
            shared_l2_h2d_cost_ratio=shared_l2_h2d_cost_ratio,
        )
        return DpCacheAwareBalancer(dp_size, queues, run_mode=run_mode, config=cfg), queues

    def test_env_gating_args_eligibility_and_factory_wiring(self):
        queues = [_FakeQueue() for _ in range(8)]
        hybrid_args = self._hybrid_args()

        # Default OFF when env vars unset.
        bal_off = get_dp_balancer(hybrid_args, 8, queues)
        self.assertIsInstance(bal_off, DpCacheAwareBalancer)
        self.assertFalse(bal_off.config.shared_l2_enabled)

        # Requires BOTH LIGHTLLM_ENABLE_HOST_PREFIX_L2=1 and LIGHTLLM_HOST_PREFIX_L2_NODE_SHARED=1.
        os.environ[HOST_PREFIX_L2_ENABLE_ENV] = "1"
        self.assertFalse(get_dp_balancer(hybrid_args, 8, queues).config.shared_l2_enabled)

        os.environ.pop(HOST_PREFIX_L2_ENABLE_ENV)
        os.environ[HOST_PREFIX_L2_NODE_SHARED_ENV] = "1"
        os.environ[DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD_ENV] = "1.30"
        self.assertFalse(get_dp_balancer(hybrid_args, 8, queues).config.shared_l2_enabled)

        # Both enabled with valid hybrid args -> active with exact big_page_tokens & env params.
        os.environ[HOST_PREFIX_L2_ENABLE_ENV] = "1"
        os.environ[HOST_PREFIX_L2_MIN_TOKENS_ENV] = "16384"
        os.environ[HOST_PREFIX_L2_MIN_RESTORE_TOKENS_ENV] = "8192"
        os.environ[HOST_PREFIX_L2_MAX_RESTORE_PAGES_ENV] = "32"
        os.environ[DP_CACHE_AWARE_SHARED_L2_H2D_COST_RATIO_ENV] = "0.015"
        bal_on = get_dp_balancer(hybrid_args, 8, queues)
        self.assertTrue(bal_on.config.shared_l2_enabled)
        self.assertEqual(bal_on.config.shared_l2_big_page_tokens, 8192)
        self.assertEqual(bal_on.config.shared_l2_min_tokens, 16_384)
        self.assertEqual(bal_on.config.shared_l2_min_restore_tokens, 8192)
        self.assertEqual(bal_on.config.shared_l2_max_restore_pages, 32)
        self.assertAlmostEqual(bal_on.config.shared_l2_rel_threshold, 1.30)
        self.assertAlmostEqual(bal_on.config.shared_l2_h2d_cost_ratio, 0.015)

        # Custom big page size (512 * 32 = 16384).
        custom_args = self._hybrid_args(linear_att_hash_page_size=512, linear_att_page_block_num=32)
        bal_16k = get_dp_balancer(custom_args, 8, queues)
        self.assertTrue(bal_16k.config.shared_l2_enabled)
        self.assertEqual(bal_16k.config.shared_l2_big_page_tokens, 16_384)

        # Fail-closed cases:
        # 1) Non-hybrid / default StartArgs sentinel (linear_att_page_block_num=10_000_000).
        non_hybrid_args = StartArgs(dp_balancer="cache_aware", run_mode="prefill", tp=8, dp=8)
        self.assertFalse(get_dp_balancer(non_hybrid_args, 8, queues).config.shared_l2_enabled)
        # 2) big_page_tokens > max_req_total_len.
        oversized_args = self._hybrid_args(max_req_total_len=4096)
        self.assertFalse(get_dp_balancer(oversized_args, 8, queues).config.shared_l2_enabled)
        # 3) dp_world_size > 1 (e.g. TP2 DP4).
        tp2_args = self._hybrid_args(tp=8, dp=4)
        self.assertFalse(get_dp_balancer(tp2_args, 4, queues[:4]).config.shared_l2_enabled)
        # 4) Decode mode.
        dec_args = self._hybrid_args(run_mode="decode")
        self.assertFalse(get_dp_balancer(dec_args, 8, queues).config.shared_l2_enabled)
        # 5) DP1 (no sibling ranks).
        self.assertFalse(get_dp_balancer(hybrid_args, 1, queues[:1]).config.shared_l2_enabled)
        # 6) enable_cpu_cache or capture modes.
        self.assertFalse(get_dp_balancer(self._hybrid_args(enable_cpu_cache=True), 8, queues).config.shared_l2_enabled)
        self.assertFalse(
            get_dp_balancer(self._hybrid_args(enable_prompt_logprobs=True), 8, queues).config.shared_l2_enabled
        )
        self.assertFalse(
            get_dp_balancer(self._hybrid_args(enable_return_routed_experts=True), 8, queues).config.shared_l2_enabled
        )

        # Validation errors on bad env values.
        os.environ[DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD_ENV] = "0"
        with self.assertRaises(ValueError):
            DpCacheAwareBalancer(8, queues, run_mode="prefill", args=hybrid_args)
        os.environ[DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD_ENV] = "1.35"
        os.environ[DP_CACHE_AWARE_SHARED_L2_H2D_COST_RATIO_ENV] = "-0.1"
        with self.assertRaises(ValueError):
            DpCacheAwareBalancer(8, queues, run_mode="prefill", args=hybrid_args)

    def test_default_off_preserves_legacy_routing_and_attributes(self):
        prefix = np.arange(1, 100_001, dtype=np.int64)
        follow = np.concatenate([prefix[:95_000], np.arange(500_000, 505_000, dtype=np.int64)])

        # Legacy uncached-cost with rel_threshold=8.0 stays sticky on overloaded rank 0 (100K queued).
        bal_off, q_off = self._make_balancer(
            8, use_uncached_cost=True, rel_threshold=8.0, shared_l2_enabled=False
        )
        bal_off.prefix_cache.insert(bal_off.prefix_cache.hash_prefixes(prefix), dp_index=0)
        q_off[0].extend([_FakeReq(np.arange(700_000, 800_000, dtype=np.int64))])  # 100K load
        req = _FakeReq(follow)
        bal_off.assign_reqs_to_dp(None, [[req]])
        # cache_proj = 100K + 5K = 105K <= least_proj (100K) * 8.0 -> stays on rank 0.
        self.assertEqual(req.sample_params.suggested_dp_index, 0)

        # Legacy use_uncached_cost=False, shared_l2_enabled=False does not set _dp_cache_aware_est_uncached.
        bal_plain, _ = self._make_balancer(
            8, use_uncached_cost=False, rel_threshold=8.0, shared_l2_enabled=False
        )
        req_plain = _FakeReq(follow)
        bal_plain.assign_reqs_to_dp(None, [[req_plain]])
        self.assertFalse(hasattr(req_plain, "_dp_cache_aware_est_uncached"))

    def test_light_hbm_affinity_when_idle_and_spillover_when_hot(self):
        # 100K prompt with 98,304 (12 * 8192) matched prefix on rank 0 -> HBM uncached = 1,696.
        # Sibling via Shared L2 restores 98,304 -> uncached = 1,696 + round(98,304 * 0.01) = 1,696 + 983 = 2,679.
        prefix = np.arange(1, 98_561, dtype=np.int64)  # 385 * 256 -> 98,304 full blocks (>= 98,304)
        follow = np.concatenate([prefix[:98_304], np.arange(900_000, 901_696, dtype=np.int64)])
        self.assertEqual(len(follow), 100_000)

        bal, queues = self._make_balancer(
            8,
            rel_threshold=8.0,
            shared_l2_enabled=True,
            shared_l2_rel_threshold=1.35,
            shared_l2_h2d_cost_ratio=0.01,
        )
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(prefix), dp_index=0)

        # 1) Cluster idle -> stays on HBM owner rank 0 (saves H2D, est_uncached = 1,696).
        # Use distinct new suffixes per follow-up so each request shares only the 98,304-token prefix.
        def _follow(idx: int) -> np.ndarray:
            base = 900_000 + idx * 10_000
            return np.concatenate([prefix[:98_304], np.arange(base, base + 1_696, dtype=np.int64)])

        r1 = _FakeReq(_follow(1))
        bal.assign_reqs_to_dp(None, [[r1]])
        self.assertEqual(r1.sample_params.suggested_dp_index, 0)
        self.assertEqual(r1._dp_cache_aware_est_uncached, 1_696)

        # 2) Rank 0 has 1,696 load, sibling idle proj = 2,679; 3,392 <= 2,679 * 1.35 (3,616.65) -> stays on rank 0!
        r2 = _FakeReq(_follow(2))
        bal.assign_reqs_to_dp(None, [[r2]])
        self.assertEqual(r2.sample_params.suggested_dp_index, 0)
        self.assertEqual(r2._dp_cache_aware_est_uncached, 1_696)

        # 3) Rank 0 now has 3,392 load; next req proj = 5,088 > 3,616.65 -> SPILLS to an idle sibling rank!
        r3 = _FakeReq(_follow(3))
        bal.assign_reqs_to_dp(None, [[r3]])
        spilled_dp = r3.sample_params.suggested_dp_index
        self.assertNotEqual(spilled_dp, 0)
        # CRITICAL load accounting: sibling gets post-L2 uncached + H2D (2,679), NOT full 100,000!
        self.assertEqual(r3._dp_cache_aware_est_uncached, 1_696 + 983)
        self.assertLess(r3._dp_cache_aware_est_uncached, 5_000)

        # 4) Verify spilled rank was NOT over-charged on subsequent cold request routing:
        # Put 20K load on all other ranks except spilled_dp (which has only 2,679 real load).
        for dp in range(8):
            if dp != spilled_dp:
                queues[dp].extend([_FakeReq(np.arange(1_000_000 + dp * 30_000, 1_020_000 + dp * 30_000, dtype=np.int64))])
        cold_req = _FakeReq(np.arange(2_000_000, 2_010_000, dtype=np.int64))
        bal.assign_reqs_to_dp(None, [[cold_req]])
        self.assertEqual(cold_req.sample_params.suggested_dp_index, spilled_dp)

    def test_short_prompt_and_short_match_keep_original_hbm_affinity(self):
        bal, queues = self._make_balancer(
            8,
            rel_threshold=8.0,
            shared_l2_enabled=True,
            shared_l2_rel_threshold=1.35,
            shared_l2_min_tokens=32_768,
            shared_l2_min_restore_tokens=8192,
        )

        # Case A: Short prompt (12K < min_tokens=32,768) with 10K HBM match on rank 2 (which has 40K load).
        # Must use original rel_threshold=8.0 (42K <= 12K * 8 = 96K) -> stays on rank 2!
        short_prefix = np.arange(1, 10_497, dtype=np.int64)  # 40 full blocks = 10,240
        short_follow = np.concatenate([short_prefix[:10_240], np.arange(300_000, 301_760, dtype=np.int64)])
        self.assertEqual(len(short_follow), 12_000)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(short_prefix), dp_index=2)
        queues[2].extend([_FakeReq(np.arange(600_000, 640_000, dtype=np.int64))])  # 40K load
        req_short = _FakeReq(short_follow)
        bal.assign_reqs_to_dp(None, [[req_short]])
        self.assertEqual(req_short.sample_params.suggested_dp_index, 2)

        # Case B: Long prompt (50K >= 32,768) with only 6,144 matched tokens (< min_restore_tokens=8,192).
        # shared_l2_aligned = 0 -> preserves original HBM affinity!
        bal2, queues2 = self._make_balancer(
            8,
            rel_threshold=8.0,
            cache_threshold=0.05,
            shared_l2_enabled=True,
            shared_l2_rel_threshold=1.35,
            shared_l2_min_tokens=32_768,
            shared_l2_min_restore_tokens=8192,
        )
        small_prefix = np.arange(1, 6_401, dtype=np.int64)  # 24 full blocks = 6,144 tokens
        long_follow = np.concatenate([small_prefix[:6_144], np.arange(400_000, 443_856, dtype=np.int64)])
        self.assertEqual(len(long_follow), 50_000)
        bal2.prefix_cache.insert(bal2.prefix_cache.hash_prefixes(small_prefix), dp_index=3)
        queues2[3].extend([_FakeReq(np.arange(700_000, 800_000, dtype=np.int64))])  # 100K load
        req_small_match = _FakeReq(long_follow)
        bal2.assign_reqs_to_dp(None, [[req_small_match]])
        # 100K + 43,856 = 143,856 <= 50K * 8.0 (400K) -> stays on rank 3!
        self.assertEqual(req_small_match.sample_params.suggested_dp_index, 3)

    def test_big_page_alignment_max_restore_cap_and_partial_hbm_delta(self):
        # Alignment & max_restore_pages cap helper checks.
        self.assertEqual(
            _compute_shared_l2_aligned_tokens(
                100_000, 95_000, big_page_tokens=8192, min_tokens=16_384, min_restore_tokens=8192, max_restore_pages=64
            ),
            90_112,
        )
        self.assertEqual(
            _compute_shared_l2_aligned_tokens(
                700_000, 650_000, big_page_tokens=8192, min_tokens=16_384, min_restore_tokens=8192, max_restore_pages=64
            ),
            64 * 8192,
        )
        # Delta below min_restore_tokens does NOT trigger L2 restore.
        self.assertEqual(
            _shared_l2_effective_hit_and_restore(
                100_000, 86_000, 90_112, big_page_tokens=8192, min_tokens=16_384, min_restore_tokens=8192
            ),
            (86_000, 0),
        )
        # Partial HBM (40K) restores from 32,768 up to 90,112 (57,344 delta).
        self.assertEqual(
            _shared_l2_effective_hit_and_restore(
                100_000, 40_000, 90_112, big_page_tokens=8192, min_tokens=16_384, min_restore_tokens=8192
            ),
            (90_112, 57_344),
        )

        # Edge case: min_restore_tokens=16384 > big_page_tokens=8192.
        # Rank 0 owns 20K (busy 80K), Rank 1 owns 8,192 (idle, delta 8,192 < 16,384 -> NO L2 restore, work=91,808),
        # Rank 2 is cold (idle, restores 16,384 from L2 -> work = 83,616 + 164 = 83,780).
        # Must pick cold Rank 2 (83,780) instead of giving false pure-HBM affinity to Rank 1 (91,808)!
        bal, queues = self._make_balancer(
            3,
            shared_l2_enabled=True,
            shared_l2_big_page_tokens=8192,
            shared_l2_min_tokens=16_384,
            shared_l2_min_restore_tokens=16_384,
            shared_l2_rel_threshold=1.35,
            shared_l2_h2d_cost_ratio=0.01,
        )
        p20k = np.arange(1, 20_737, dtype=np.int64)  # 80 * 256 = 20,480
        p8k = p20k[:8_448]  # 32 * 256 = 8,192
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(p20k), dp_index=0)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(p8k), dp_index=1)
        queues[0].extend([_FakeReq(np.arange(800_000, 880_000, dtype=np.int64))])  # 80K load

        follow = np.concatenate([p20k[:20_480], np.arange(500_000, 579_520, dtype=np.int64)])
        self.assertEqual(len(follow), 100_000)
        req = _FakeReq(follow)
        bal.assign_reqs_to_dp(None, [[req]])
        self.assertEqual(req.sample_params.suggested_dp_index, 2)
        self.assertEqual(req._dp_cache_aware_est_uncached, (100_000 - 16_384) + 164)

        # Partial HBM sibling (40K) beats cold sibling (0) when both are idle and HBM owner is overloaded.
        bal_p, queues_p = self._make_balancer(3, shared_l2_enabled=True, shared_l2_h2d_cost_ratio=0.01)
        p95k = np.arange(1, 95_233, dtype=np.int64)
        bal_p.prefix_cache.insert(bal_p.prefix_cache.hash_prefixes(p95k), dp_index=0)
        bal_p.prefix_cache.insert(bal_p.prefix_cache.hash_prefixes(p95k[:40_192]), dp_index=1)
        queues_p[0].extend([_FakeReq(np.arange(900_000, 950_000, dtype=np.int64))])  # 50K load
        req_p = _FakeReq(np.concatenate([p95k[:95_000], np.arange(400_000, 405_000, dtype=np.int64)]))
        bal_p.assign_reqs_to_dp(None, [[req_p]])
        # Rank 1 restores 57,344 (h2d=573) < Rank 2 restores 90,112 (h2d=901) -> picks Rank 1!
        self.assertEqual(req_p.sample_params.suggested_dp_index, 1)
        self.assertEqual(req_p._dp_cache_aware_est_uncached, (100_000 - 90_112) + 573)

    def test_full_owner_slot_exhaustion_still_credits_shared_l2_and_inflight_batch(self):
        # Owner rank 0 has 0 free slots (running_max_req_size=1), yet its 90,112-aligned prefix
        # is in Node-Shared L2 so sibling rank 1 gets post-L2 uncached accounting.
        bal, queues = self._make_balancer(
            2, shared_l2_enabled=True, shared_l2_h2d_cost_ratio=0.01, running_max_req_size=1
        )
        prefix = np.arange(1, 95_233, dtype=np.int64)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(prefix), dp_index=0)
        # Occupy rank 0's only request slot in current_batch.
        inflight = _FakeReq(np.arange(500_000, 520_000, dtype=np.int64), dp=0, shm_cur_kv_len=0)
        cur_batch = _FakeBatch([inflight])

        follow = np.concatenate([prefix[:95_000], np.arange(800_000, 805_000, dtype=np.int64)])
        req = _FakeReq(follow)
        bal.assign_reqs_to_dp(cur_batch, [[req]])
        self.assertEqual(req.sample_params.suggested_dp_index, 1)
        expected_work = (100_000 - 90_112) + 901  # 10,789, NOT 100,000!
        self.assertEqual(req._dp_cache_aware_est_uncached, expected_work)

        # Move req into current_batch with shm_cur_kv_len=0 (waiting for L2 restore):
        # Balancer must continue reading _dp_cache_aware_est_uncached (~10.8K), not 100K!
        bal2, queues2 = self._make_balancer(2, shared_l2_enabled=True, running_max_req_size=8)
        cur_batch2 = _FakeBatch([inflight, req])  # rank 0 = 20K, rank 1 = 10,789
        cold_probe = _FakeReq(np.arange(900_000, 904_000, dtype=np.int64))
        bal2.assign_reqs_to_dp(cur_batch2, [[cold_probe]])
        self.assertEqual(cold_probe.sample_params.suggested_dp_index, 1)

        # Once L2 restore commits (shm_cur_kv_len=90,112), live remaining = 9,888.
        req.shm_cur_kv_len = 90_112
        queues2[0].waiting_req_list.clear()
        queues2[1].waiting_req_list.clear()
        cold_probe2 = _FakeReq(np.arange(910_000, 914_000, dtype=np.int64))
        bal2.assign_reqs_to_dp(cur_batch2, [[cold_probe2]])
        self.assertEqual(cold_probe2.sample_params.suggested_dp_index, 1)

    def test_multi_req_group_disable_cache_and_use_uncached_false_consistency(self):
        # Even when use_uncached_cost=False, enabling shared_l2 maintains consistent uncached accounting.
        bal, queues = self._make_balancer(
            4, use_uncached_cost=False, shared_l2_enabled=True, shared_l2_h2d_cost_ratio=0.01
        )
        prefix = np.arange(1, 98_561, dtype=np.int64)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(prefix), dp_index=0)
        queues[0].extend([_FakeReq(np.arange(700_000, 740_000, dtype=np.int64))])  # 40K load

        follow = np.concatenate([prefix[:98_304], np.arange(900_000, 901_696, dtype=np.int64)])
        # Multi-request group (e.g. n=2) spills together and sets exact per-req est_uncached.
        g1, g2 = _FakeReq(follow), _FakeReq(follow)
        bal.assign_reqs_to_dp(None, [[g1, g2]])
        self.assertEqual(g1.sample_params.suggested_dp_index, g2.sample_params.suggested_dp_index)
        self.assertNotEqual(g1.sample_params.suggested_dp_index, 0)
        self.assertEqual(g1._dp_cache_aware_est_uncached, 1_696 + 983)
        self.assertEqual(g2._dp_cache_aware_est_uncached, 1_696 + 983)

        # disable_prompt_cache=True skips L2 credit and does not pollute prefix_cache.
        bal_dis, _ = self._make_balancer(2, shared_l2_enabled=True)
        disabled = _FakeReq(follow, disable_prompt_cache=True)
        bal_dis.assign_reqs_to_dp(None, [[disabled]])
        self.assertEqual(len(bal_dis.prefix_cache), 0)
        self.assertEqual(disabled._dp_cache_aware_est_uncached, 100_000)

    def test_multi_owner_convergence_without_oscillation(self):
        bal, queues = self._make_balancer(
            4, rel_threshold=8.0, shared_l2_enabled=True, shared_l2_rel_threshold=1.35, shared_l2_h2d_cost_ratio=0.01
        )
        prefix = np.arange(1, 98_561, dtype=np.int64)
        follow = np.concatenate([prefix[:98_304], np.arange(900_000, 904_696, dtype=np.int64)])  # 103K, unc=4,696
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(prefix), dp_index=0)

        # Send 16 concurrent follow-ups sharing the hot 98,304 prefix with distinct 4,696-token tails.
        reqs = [
            _FakeReq(
                np.concatenate(
                    [prefix[:98_304], np.arange(900_000 + i * 10_000, 900_000 + i * 10_000 + 4_696, dtype=np.int64)]
                )
            )
            for i in range(16)
        ]
        bal.assign_reqs_to_dp(None, [[r] for r in reqs])

        counts = [len(q.waiting_req_list) for q in queues]
        # Must spread cleanly across all 4 ranks (no single rank > 5 reqs, no rank idle).
        self.assertTrue(all(c >= 3 for c in counts), f"unexpected skew: {counts}")
        self.assertLessEqual(max(counts) / (sum(counts) / 4.0), 1.35)
        # All 4 ranks now own the shared prefix in prefix_cache.
        owners, matched = bal.prefix_cache.match_owners(bal.prefix_cache.hash_prefixes(prefix))
        self.assertEqual(owners, 0b1111)
        self.assertGreaterEqual(matched, 98_304)

    def test_skewed_hot_prefix_dp8_simulation_reduces_imbalance_dramatically(self):
        """Simulate skewed hot-prefix traffic on DP8 comparing legacy rel=8.0 vs Node-Shared L2."""
        dp_size = 8
        chunk_budget = 8192
        big_page_tokens = 8192

        # Build 2 hot long prefixes (96K & 80K), 4 warm medium prefixes (48K), and 2 short prefixes (8K).
        rng_data = np.random.default_rng(42)
        hot_prefixes = [
            rng_data.integers(10_000, 900_000, size=96_000, dtype=np.int64),
            rng_data.integers(10_000, 900_000, size=80_000, dtype=np.int64),
        ]
        med_prefixes = [
            rng_data.integers(10_000, 900_000, size=48_000, dtype=np.int64) for _ in range(4)
        ]
        short_prefixes = [
            rng_data.integers(10_000, 900_000, size=8_000, dtype=np.int64) for _ in range(2)
        ]

        # Generate deterministic skewed arrival stream: 24 waves x 16 requests = 384 requests.
        # 65% hit the 2 hot long prefixes (4K-16K new suffix), 20% hit medium prefixes, 15% short prompts.
        py_rng = random.Random(1234)
        waves = []
        for wave_idx in range(24):
            wave = []
            for req_idx in range(16):
                u = py_rng.random()
                tail_base = 1_000_000 + (wave_idx * 100 + req_idx) * 30_000
                if u < 0.45:
                    base = hot_prefixes[0]
                    tail_len = py_rng.choice([4096, 8192, 12_288, 16_384])
                    p = np.concatenate([base, np.arange(tail_base, tail_base + tail_len, dtype=np.int64)])
                elif u < 0.65:
                    base = hot_prefixes[1]
                    tail_len = py_rng.choice([4096, 8192, 12_288])
                    p = np.concatenate([base, np.arange(tail_base, tail_base + tail_len, dtype=np.int64)])
                elif u < 0.85:
                    base = med_prefixes[py_rng.randrange(len(med_prefixes))]
                    tail_len = py_rng.choice([4096, 8192])
                    p = np.concatenate([base, np.arange(tail_base, tail_base + tail_len, dtype=np.int64)])
                else:
                    base = short_prefixes[py_rng.randrange(len(short_prefixes))]
                    tail_len = py_rng.choice([1024, 2048])
                    p = np.concatenate([base, np.arange(tail_base, tail_base + tail_len, dtype=np.int64)])
                wave.append(p)
            waves.append(wave)

        def _simulate(shared_l2_enabled: bool):
            random.seed(0)
            bal, queues = self._make_balancer(
                dp_size=dp_size,
                use_uncached_cost=True,
                rel_threshold=8.0,
                cache_threshold=0.05,
                min_matched_tokens=4096,
                shared_l2_enabled=shared_l2_enabled,
                shared_l2_rel_threshold=1.35,
                shared_l2_big_page_tokens=big_page_tokens,
                shared_l2_min_tokens=16_384,
                shared_l2_min_restore_tokens=8192,
                shared_l2_h2d_cost_ratio=0.01,
                running_max_req_size=256,
            )
            # Pre-warm the 2 hot prefixes on rank 0 and rank 1 (classic hot-owner skew).
            hbm_owners_by_block = {dp: set() for dp in range(dp_size)}
            node_l2_blocks = set()

            def _record_kv(dp: int, prompt: np.ndarray, insert_balancer: bool = False):
                hashes = bal.prefix_cache.hash_prefixes(prompt)
                if insert_balancer:
                    bal.prefix_cache.insert(hashes, dp_index=dp)
                for h, tok_end in hashes:
                    hbm_owners_by_block[dp].add(h)
                    if shared_l2_enabled and len(prompt) >= 16_384 and tok_end % big_page_tokens == 0:
                        node_l2_blocks.add(h)

            _record_kv(0, hot_prefixes[0], insert_balancer=True)
            _record_kv(1, hot_prefixes[1], insert_balancer=True)

            # Track per-rank actual remaining GPU compute work.
            running_reqs = []
            imbalances = []
            steady_imbalances = []
            idle_rank_steps = 0
            steady_idle_steps = 0
            total_steps = 0
            dp_toks_means = []

            def _actual_initial_kv(dp: int, prompt: np.ndarray) -> int:
                hashes = bal.prefix_cache.hash_prefixes(prompt)
                hbm_hit = 0
                for h, tok_end in reversed(hashes):
                    if h in hbm_owners_by_block[dp]:
                        hbm_hit = tok_end
                        break
                if shared_l2_enabled and len(prompt) >= 16_384:
                    l2_hit = 0
                    for h, tok_end in reversed(hashes):
                        if tok_end % big_page_tokens == 0 and h in node_l2_blocks:
                            l2_hit = tok_end
                            break
                    if l2_hit - hbm_hit >= 8192:
                        return l2_hit
                return hbm_hit

            def _run_prefill_step(*, in_steady: bool):
                nonlocal idle_rank_steps, steady_idle_steps, total_steps
                # Admit waiting reqs into running_reqs (up to 8 per rank).
                for dp in range(dp_size):
                    active_dp = sum(1 for r in running_reqs if r.sample_params.suggested_dp_index == dp)
                    while queues[dp].waiting_req_list and active_dp < 8:
                        req = queues[dp].waiting_req_list.pop(0)
                        req.shm_cur_kv_len = _actual_initial_kv(dp, req.get_prompt_ids_numpy())
                        running_reqs.append(req)
                        active_dp += 1

                dp_toks = [0] * dp_size
                for dp in range(dp_size):
                    budget = chunk_budget
                    for req in running_reqs:
                        if req.sample_params.suggested_dp_index != dp:
                            continue
                        rem = req.input_len - req.shm_cur_kv_len
                        if rem <= 0 or budget <= 0:
                            continue
                        step_toks = min(rem, budget)
                        req.shm_cur_kv_len += step_toks
                        dp_toks[dp] += step_toks
                        budget -= step_toks

                # Retire finished requests and publish their KV to HBM (+ Node-Shared L2).
                still_running = []
                for req in running_reqs:
                    if req.shm_cur_kv_len >= req.input_len:
                        _record_kv(req.sample_params.suggested_dp_index, req.get_prompt_ids_numpy())
                    else:
                        still_running.append(req)
                running_reqs[:] = still_running

                mean_toks = sum(dp_toks) / dp_size
                if mean_toks > 0:
                    total_steps += 1
                    dp_toks_means.append(mean_toks)
                    imb = max(dp_toks) / mean_toks
                    imbalances.append(imb)
                    has_idle = any(t == 0 for t in dp_toks)
                    if has_idle:
                        idle_rank_steps += 1
                    if in_steady:
                        steady_imbalances.append(imb)
                        if has_idle:
                            steady_idle_steps += 1

            # Feed waves: 1 wave every 2 prefill steps, then drain to completion.
            for wave in waves:
                req_groups = [[_FakeReq(p)] for p in wave]
                bal.assign_reqs_to_dp(_FakeBatch(running_reqs), req_groups)
                for _ in range(2):
                    _run_prefill_step(in_steady=True)

            while running_reqs or any(q.waiting_req_list for q in queues):
                _run_prefill_step(in_steady=False)

            sorted_imb = sorted(imbalances)
            p90_idx = min(len(sorted_imb) - 1, int(0.9 * len(sorted_imb)))
            return {
                "mean_imb": sum(imbalances) / len(imbalances),
                "steady_mean_imb": sum(steady_imbalances) / len(steady_imbalances),
                "p90_imb": sorted_imb[p90_idx],
                "idle_step_frac": idle_rank_steps / max(1, total_steps),
                "steady_idle_frac": steady_idle_steps / max(1, len(steady_imbalances)),
                "dp_toks_mean": sum(dp_toks_means) / len(dp_toks_means),
                "total_steps": total_steps,
            }

        legacy = _simulate(shared_l2_enabled=False)
        shared = _simulate(shared_l2_enabled=True)

        # Legacy rel_threshold=8.0 suffers severe DP imbalance & idle-rank windows.
        self.assertGreater(legacy["mean_imb"], 3.0, f"expected legacy skew, got {legacy}")
        self.assertGreater(legacy["idle_step_frac"], 0.80, f"expected legacy idle steps, got {legacy}")

        # Node-Shared L2 aware balancing dramatically reduces imbalance and lifts throughput!
        self.assertLess(shared["steady_mean_imb"], 1.15, f"expected balanced steady state, got {shared} vs {legacy}")
        self.assertLess(shared["steady_idle_frac"], 0.10, f"expected near-zero steady idle, got {shared} vs {legacy}")
        self.assertLess(shared["mean_imb"], 1.50, f"expected low full-run mean_imb, got {shared} vs {legacy}")
        self.assertLess(shared["p90_imb"], 1.35, f"expected low p90_imb, got {shared} vs {legacy}")
        self.assertLess(shared["idle_step_frac"], 0.25, f"expected low idle_step_frac, got {shared} vs {legacy}")
        self.assertGreater(shared["dp_toks_mean"], legacy["dp_toks_mean"] * 2.0, f"{shared} vs {legacy}")
        self.assertLess(shared["total_steps"], legacy["total_steps"] * 0.50, f"{shared} vs {legacy}")


if __name__ == "__main__":
    unittest.main()
