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
        request_id: int | None = None,
        is_aborted: bool = False,
    ):
        self._prompt_ids = np.asarray(prompt_ids, dtype=np.int64)
        self.input_len = int(len(self._prompt_ids) if input_len is None else input_len)
        self.shm_cur_kv_len = int(shm_cur_kv_len)
        self.shm_prompt_ids = True  # Prevent shm attach/detach in unit tests.
        self.is_aborted = bool(is_aborted)
        if request_id is not None:
            self.request_id = request_id
        self.sample_params = SimpleNamespace(
            suggested_dp_index=dp,
            disable_prompt_cache=disable_prompt_cache,
        )

    def get_prompt_ids_numpy(self):
        return self._prompt_ids


class _FakeStatusReader:
    def __init__(self, status=None):
        self.status = status
        self.closed = False

    def get_status(self):
        return self.status

    def close(self):
        self.closed = True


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
        shared_l2_status_reader=None,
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
        return (
            DpCacheAwareBalancer(
                dp_size,
                queues,
                run_mode=run_mode,
                config=cfg,
                shared_l2_status_reader=shared_l2_status_reader,
            ),
            queues,
        )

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

        # Legacy use_uncached_cost=False, shared_l2_enabled=False does not set _dp_cache_aware_est_uncached
        # and does NOT allocate/populate _prefix_to_committed_dp (Astra R2-11).
        bal_plain, _ = self._make_balancer(
            8, use_uncached_cost=False, rel_threshold=8.0, shared_l2_enabled=False
        )
        req_plain = _FakeReq(follow)
        bal_plain.assign_reqs_to_dp(None, [[req_plain]])
        self.assertFalse(hasattr(req_plain, "_dp_cache_aware_est_uncached"))
        self.assertFalse(bal_plain.prefix_cache.track_committed)
        self.assertEqual(len(bal_plain.prefix_cache._prefix_to_committed_dp), 0)
        self.assertEqual(len(bal_off.prefix_cache._prefix_to_committed_dp), 0)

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

            sorted_steady = sorted(steady_imbalances)
            steady_p90_idx = min(len(sorted_steady) - 1, int(0.9 * len(sorted_steady)))
            return {
                "mean_imb": sum(imbalances) / len(imbalances),
                "steady_mean_imb": sum(steady_imbalances) / len(steady_imbalances),
                "steady_p90_imb": sorted_steady[steady_p90_idx],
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
        self.assertLess(shared["steady_p90_imb"], 1.25, f"expected balanced steady p90, got {shared} vs {legacy}")
        self.assertLess(shared["steady_idle_frac"], 0.05, f"expected near-zero steady idle, got {shared} vs {legacy}")
        self.assertLess(shared["mean_imb"], legacy["mean_imb"] * 0.55, f"{shared} vs {legacy}")
        self.assertLess(shared["idle_step_frac"], 0.25, f"expected low idle_step_frac, got {shared} vs {legacy}")
        self.assertGreater(shared["dp_toks_mean"], legacy["dp_toks_mean"] * 2.0, f"{shared} vs {legacy}")
        self.assertLess(shared["total_steps"], legacy["total_steps"] * 0.50, f"{shared} vs {legacy}")

    def test_f2_inflight_concurrent_prompts_coalesce_on_owner_until_committed(self):
        """Regression for Astra F2: never spill uncommitted in-flight prefixes to cold siblings."""
        bal, queues = self._make_balancer(
            8,
            rel_threshold=8.0,
            shared_l2_enabled=True,
            shared_l2_rel_threshold=1.35,
            shared_l2_big_page_tokens=8192,
            shared_l2_min_tokens=16_384,
            shared_l2_min_restore_tokens=8192,
            shared_l2_h2d_cost_ratio=0.01,
        )
        prefix = np.arange(1, 98_561, dtype=np.int64)
        p1 = np.concatenate([prefix[:98_304], np.arange(900_000, 901_696, dtype=np.int64)])
        p2 = np.concatenate([prefix[:98_304], np.arange(910_000, 911_696, dtype=np.int64)])
        p3 = np.concatenate([prefix[:98_304], np.arange(920_000, 921_696, dtype=np.int64)])
        p4 = np.concatenate([prefix[:98_304], np.arange(930_000, 931_696, dtype=np.int64)])

        # 1) Same-tick concurrent pair [[r1], [r2]] on brand-new cold prefix:
        # r1 goes to some owner DP; r2 MUST stay on the SAME owner DP for prefill-inflight-coalesce!
        r1 = _FakeReq(p1, request_id=101)
        r2 = _FakeReq(p2, request_id=102)
        bal.assign_reqs_to_dp(None, [[r1], [r2]])
        owner_dp = r1.sample_params.suggested_dp_index
        self.assertEqual(r2.sample_params.suggested_dp_index, owner_dp)
        # r1 was cold (100K), r2 hit owner's in-flight prefix (1,696 uncached, no L2 spillover).
        self.assertEqual(r1._dp_cache_aware_est_uncached, 100_000)
        self.assertEqual(r2._dp_cache_aware_est_uncached, 1_696)

        # 2) Move r1 into current_batch mid-prefill (shm_cur_kv_len=32,768 < 100,000):
        # STILL in-flight -> r3 MUST still coalesce onto owner_dp!
        queues[owner_dp].waiting_req_list.remove(r1)
        r1.shm_cur_kv_len = 32_768
        cur_batch = _FakeBatch([r1])
        r3 = _FakeReq(p3, request_id=103)
        bal.assign_reqs_to_dp(cur_batch, [[r3]])
        self.assertEqual(r3.sample_params.suggested_dp_index, owner_dp)

        # 3) Now r1 completes (leaves current_batch), while owner_dp still has heavy queued load (50K):
        # Next tick promotes prefix to committed -> r4 NOW safely spills to an idle sibling with post-L2 cost!
        queues[owner_dp].waiting_req_list.clear()
        queues[owner_dp].extend([_FakeReq(np.arange(700_000, 750_000, dtype=np.int64), request_id=199)])
        r4 = _FakeReq(p4, request_id=104)
        bal.assign_reqs_to_dp(_FakeBatch([]), [[r4]])
        self.assertNotEqual(r4.sample_params.suggested_dp_index, owner_dp)
        self.assertEqual(r4._dp_cache_aware_est_uncached, 1_696 + 983)

    def test_f2_aborted_request_does_not_commit_and_shm_pool_reuse_is_safe(self):
        bal, queues = self._make_balancer(4, rel_threshold=8.0, shared_l2_enabled=True, shared_l2_rel_threshold=1.35)
        prefix = np.arange(1, 98_561, dtype=np.int64)
        p1 = np.concatenate([prefix[:98_304], np.arange(900_000, 901_696, dtype=np.int64)])
        p2 = np.concatenate([prefix[:98_304], np.arange(910_000, 911_696, dtype=np.int64)])

        # Aborted request leaves queue without committing prefix.
        aborted_req = _FakeReq(p1, request_id=201)
        bal.assign_reqs_to_dp(None, [[aborted_req]])
        owner_dp = aborted_req.sample_params.suggested_dp_index
        aborted_req.is_aborted = True
        queues[owner_dp].waiting_req_list.clear()
        queues[owner_dp].extend([_FakeReq(np.arange(700_000, 760_000, dtype=np.int64), request_id=202)])

        # Prefix was NOT committed -> r2 uses original rel=8.0 HBM affinity (stays on owner_dp).
        r2 = _FakeReq(p2, request_id=203)
        bal.assign_reqs_to_dp(None, [[r2]])
        self.assertEqual(r2.sample_params.suggested_dp_index, owner_dp)

        # Simulate ShmReqManager pool reuse after abort (Astra R2-05):
        # If r2's Req object is recycled with a new request_id before _reconcile_inflight_dispatches runs,
        # identity mismatch MUST NOT falsely promote a potentially aborted prefix!
        queues[owner_dp].waiting_req_list.remove(r2)
        r2.request_id = 999  # recycled slot before reconcile
        r2.is_aborted = False
        p3 = np.concatenate([prefix[:98_304], np.arange(920_000, 921_696, dtype=np.int64)])
        r3 = _FakeReq(p3, request_id=204)
        bal.assign_reqs_to_dp(None, [[r3]])
        self.assertEqual(bal.prefix_cache.match_committed_owners(bal.prefix_cache.hash_prefixes(prefix)), (0, 0))
        self.assertEqual(r3.sample_params.suggested_dp_index, owner_dp)

        # Conversely, once r3 finishes cleanly (same identity, not aborted), it DOES promote to committed!
        queues[owner_dp].waiting_req_list.remove(r3)
        p4 = np.concatenate([prefix[:98_304], np.arange(930_000, 931_696, dtype=np.int64)])
        r4 = _FakeReq(p4, request_id=205)
        bal.assign_reqs_to_dp(None, [[r4]])
        self.assertNotEqual(r4.sample_params.suggested_dp_index, owner_dp)
        self.assertEqual(r4._dp_cache_aware_est_uncached, 1_696 + 983)

    def test_v3_short_producer_below_l2_min_tokens_is_never_committed(self):
        """A completed producer shorter than shared_l2_min_tokens is never spilled to Host L2 by the
        backend, so its prefix must not be credited as an L2 restore for a longer follow-up turn."""
        bal, queues = self._make_balancer(
            8,
            rel_threshold=8.0,
            shared_l2_enabled=True,
            shared_l2_rel_threshold=1.35,
            shared_l2_big_page_tokens=8192,
            shared_l2_min_tokens=32_768,
            shared_l2_min_restore_tokens=8192,
            shared_l2_status_reader=_FakeStatusReader(
                status={"active": 1, "ready_pages": 100, "generation": 1, "incarnation": 7}
            ),
        )
        prefix = np.arange(1, 24_577, dtype=np.int64)  # 24,576 tokens = 3 big pages
        short_turn = np.concatenate([prefix, np.arange(500_000, 501_424, dtype=np.int64)])  # 26,000 < 32,768
        producer = _FakeReq(short_turn, request_id=301)
        bal.assign_reqs_to_dp(None, [[producer]])
        owner_dp = producer.sample_params.suggested_dp_index
        # Producer completes and leaves the queue cleanly.
        queues[owner_dp].waiting_req_list.remove(producer)
        # Owner is now heavily loaded relative to its idle siblings.
        queues[owner_dp].extend([_FakeReq(np.arange(700_000, 760_000, dtype=np.int64), request_id=302)])

        follow = np.concatenate([short_turn, np.arange(800_000, 814_000, dtype=np.int64)])  # 40,000 tokens
        r2 = _FakeReq(follow, request_id=303)
        bal.assign_reqs_to_dp(_FakeBatch([]), [[r2]])
        self.assertEqual(bal.prefix_cache.match_committed_owners(bal.prefix_cache.hash_prefixes(follow)), (0, 0))
        # No phantom L2 credit: whichever rank is chosen, the estimate never assumes a Host-L2 restore.
        if r2.sample_params.suggested_dp_index != owner_dp:
            self.assertEqual(r2._dp_cache_aware_est_uncached, 40_000)

        # Control: an eligible (>= 32,768) producer on the same prefix IS committed after completion.
        long_turn = np.concatenate([prefix, np.arange(600_000, 610_000, dtype=np.int64)])  # 34,576 tokens
        producer2 = _FakeReq(long_turn, request_id=304)
        bal.assign_reqs_to_dp(None, [[producer2]])
        dp2 = producer2.sample_params.suggested_dp_index
        queues[dp2].waiting_req_list.remove(producer2)
        bal.assign_reqs_to_dp(_FakeBatch([]), [[_FakeReq(np.arange(2_000_000, 2_000_100, dtype=np.int64))]])
        committed_mask, committed_tok = bal.prefix_cache.match_committed_owners(
            bal.prefix_cache.hash_prefixes(long_turn)
        )
        self.assertEqual((committed_mask, committed_tok), (1 << dp2, 32_768))

    def test_f2_backend_status_reader_fail_closed_and_generation_invalidation(self):
        reader = _FakeStatusReader(status=None)  # Backend L2 init failed / returned None
        bal, queues = self._make_balancer(
            4,
            rel_threshold=8.0,
            shared_l2_enabled=True,
            shared_l2_rel_threshold=1.35,
            shared_l2_status_reader=reader,
        )
        prefix = np.arange(1, 98_561, dtype=np.int64)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(prefix), dp_index=0)
        queues[0].extend([_FakeReq(np.arange(700_000, 760_000, dtype=np.int64))])  # 60K load

        def _req(i: int):
            base = 900_000 + i * 10_000
            return _FakeReq(np.concatenate([prefix[:98_304], np.arange(base, base + 1_696, dtype=np.int64)]))

        # 1) status=None -> fail-closed to legacy rel=8.0 (stays on rank 0).
        r1 = _req(1)
        bal.assign_reqs_to_dp(None, [[r1]])
        self.assertEqual(r1.sample_params.suggested_dp_index, 0)

        # 2) active=1 but ready_pages=0 (cold HBM, EAGER_SPILL=0) -> fail-closed (stays on rank 0).
        reader.status = {"active": 1, "ready_pages": 0, "generation": 1, "incarnation": 101}
        r2 = _req(2)
        bal.assign_reqs_to_dp(None, [[r2]])
        self.assertEqual(r2.sample_params.suggested_dp_index, 0)

        # 3) active=1 and ready_pages > 0 -> shared-L2 spillover activates!
        reader.status = {"active": 1, "ready_pages": 16, "generation": 1, "incarnation": 101}
        r3 = _req(3)
        bal.assign_reqs_to_dp(None, [[r3]])
        spilled_dp = r3.sample_params.suggested_dp_index
        self.assertNotEqual(spilled_dp, 0)
        self.assertEqual(r3._dp_cache_aware_est_uncached, 1_696 + 983)

        # 4) Incarnation bump (overlapping worker restart reusing generation=1, Astra R2-06)
        # clears committed prefixes cleanly!
        queues[spilled_dp].extend([_FakeReq(np.arange(760_000, 820_000, dtype=np.int64))])  # 60K load
        reader.status = {"active": 1, "ready_pages": 16, "generation": 1, "incarnation": 202}
        r4 = _req(4)
        bal.assign_reqs_to_dp(None, [[r4]])
        self.assertEqual(bal.prefix_cache.match_committed_owners(bal.prefix_cache.hash_prefixes(prefix)), (0, 0))
        self.assertIn(r4.sample_params.suggested_dp_index, (0, spilled_dp))
        self.assertEqual(r4._dp_cache_aware_est_uncached, 1_696)

        # 5) Generation bump (flush_cache / recovery) also clears committed prefixes.
        bal.prefix_cache.mark_committed(bal.prefix_cache.hash_prefixes(prefix), dp_index=0)
        reader.status = {"active": 1, "ready_pages": 4, "generation": 2, "incarnation": 202}
        r5 = _req(5)
        bal.assign_reqs_to_dp(None, [[r5]])
        self.assertEqual(bal.prefix_cache.match_committed_owners(bal.prefix_cache.hash_prefixes(prefix)), (0, 0))
        self.assertIn(r5.sample_params.suggested_dp_index, (0, spilled_dp))

        # 6) Astra R2-04: ready_pages=2 caps estimated restore at 2*8192=16,384 tokens (NOT 98,304)!
        # Put 150K load on owners 0 and spilled_dp so r6 spills to an idle cold rank with capped work.
        bal.prefix_cache.mark_committed(bal.prefix_cache.hash_prefixes(prefix), dp_index=0)
        queues[0].extend([_FakeReq(np.arange(820_000, 920_000, dtype=np.int64))])  # +100K -> 160K+
        queues[spilled_dp].extend([_FakeReq(np.arange(820_000, 920_000, dtype=np.int64))])  # +100K -> 160K+
        reader.status = {"active": 1, "ready_pages": 2, "generation": 2, "incarnation": 202}
        r6 = _req(6)
        bal.assign_reqs_to_dp(None, [[r6]])
        self.assertNotIn(r6.sample_params.suggested_dp_index, (0, spilled_dp))
        self.assertEqual(r6._dp_cache_aware_est_uncached, (100_000 - 16_384) + 164)

        bal.close()
        self.assertTrue(reader.closed)

    def test_r2_03_env_configured_missing_status_reader_fails_closed(self):
        """Regression for Astra R2-03: env-configured mode MUST fail closed if status reader is None."""
        from unittest.mock import patch

        os.environ[HOST_PREFIX_L2_ENABLE_ENV] = "1"
        os.environ[HOST_PREFIX_L2_NODE_SHARED_ENV] = "1"
        os.environ[DP_CACHE_AWARE_UNCACHED_COST_ENV] = "1"
        os.environ[DP_CACHE_AWARE_REL_THRESHOLD_ENV] = "8.0"
        os.environ[DP_CACHE_AWARE_CACHE_THRESHOLD_ENV] = "0.05"
        os.environ[HOST_PREFIX_L2_MIN_TOKENS_ENV] = "16384"

        queues = [_FakeQueue() for _ in range(4)]
        with patch(
            "lightllm.server.router.req_queue.dp_balancer.cache_aware._maybe_create_shared_l2_status_reader",
            return_value=None,
        ):
            bal = DpCacheAwareBalancer(4, queues, run_mode="prefill", args=self._hybrid_args(tp=4, dp=4))
        self.assertTrue(bal.config.shared_l2_enabled)
        self.assertIsNone(bal._shared_l2_status_reader)
        self.assertEqual(bal._get_shared_l2_ready_pages(), 0)

        prefix = np.arange(1, 98_561, dtype=np.int64)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(prefix), dp_index=0)
        queues[0].extend([_FakeReq(np.arange(700_000, 760_000, dtype=np.int64))])  # 60K load
        req = _FakeReq(np.concatenate([prefix[:98_304], np.arange(900_000, 901_696, dtype=np.int64)]))
        bal.assign_reqs_to_dp(None, [[req]])
        # Failed-closed to legacy rel=8.0 -> stays on HBM owner rank 0!
        self.assertEqual(req.sample_params.suggested_dp_index, 0)

    def test_f7_per_candidate_max_restore_pages_and_subpage_partial_hbm(self):
        """Regression for Astra F7: cap max_restore_pages from base_aligned and include sub-page HBM hits."""
        # Part A: Per-candidate max_restore_pages from base_aligned (NOT root 0).
        # 700K prompt, 80 big pages (655,360) committed on overloaded rank 0, max_restore_pages=64 (524,288).
        # Rank 1 holds 32 big pages (262,144) in HBM -> can restore all 48 remaining pages up to 655,360!
        # Cold Rank 2 is capped at 0 + 64*8192 = 524,288 (leaves 175,712 uncached).
        self.assertEqual(
            _shared_l2_effective_hit_and_restore(
                700_000,
                262_144,
                655_360,
                big_page_tokens=8192,
                min_tokens=16_384,
                min_restore_tokens=8192,
                max_restore_pages=64,
            ),
            (655_360, 655_360 - 262_144),
        )
        self.assertEqual(
            _shared_l2_effective_hit_and_restore(
                700_000,
                0,
                655_360,
                big_page_tokens=8192,
                min_tokens=16_384,
                min_restore_tokens=8192,
                max_restore_pages=64,
            ),
            (524_288, 524_288),
        )

        # End-to-end balancer check with smaller max_restore_pages=4 (32,768) for fast hashing:
        # 65,536-token prompt, 6 big pages (49,152) committed on busy rank 0.
        # Rank 1 has 2 big pages (16,384) -> restores 4 pages up to 49,152 (unc=16,384 + 328 = 16,712).
        # Cold Rank 2 capped at 4 pages = 32,768 (unc=32,768 + 328 = 33,096).
        bal, queues = self._make_balancer(
            3,
            shared_l2_enabled=True,
            shared_l2_big_page_tokens=8192,
            shared_l2_min_tokens=16_384,
            shared_l2_min_restore_tokens=8192,
            shared_l2_max_restore_pages=4,
            shared_l2_h2d_cost_ratio=0.01,
        )
        p49k = np.arange(1, 49_409, dtype=np.int64)  # 49,152 full tokens
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(p49k), dp_index=0)
        bal.prefix_cache.insert(bal.prefix_cache.hash_prefixes(p49k[:16_640]), dp_index=1)
        queues[0].extend([_FakeReq(np.arange(800_000, 860_000, dtype=np.int64))])  # 60K load
        req = _FakeReq(np.concatenate([p49k[:49_152], np.arange(500_000, 516_384, dtype=np.int64)]))
        self.assertEqual(req.input_len, 65_536)
        bal.assign_reqs_to_dp(None, [[req]])
        self.assertEqual(req.sample_params.suggested_dp_index, 1)
        self.assertEqual(req._dp_cache_aware_est_uncached, (65_536 - 49_152) + 328)

        # Part B: Sub-page partial HBM match (< big_page_tokens=8192) must NOT be dropped!
        # 40K prompt, 1 big page (8,192) committed on overloaded rank 0; min_restore_tokens=8,192.
        # Rank 1 holds 4,096 (< 8,192) in HBM: 8,192 - 4,096 = 4,096 < min_restore_tokens -> NO L2 restore (work=35,904).
        # Cold Rank 2 holds 0: 8,192 - 0 = 8,192 >= min_restore_tokens -> L2 restores 8,192 (work=31,808 + 82 = 31,890).
        # Balancer MUST pick Cold Rank 2 (31,890) over partial-HBM Rank 1 (35,904)!
        bal_sub, queues_sub = self._make_balancer(
            3,
            cache_threshold=0.5,
            min_matched_tokens=0,
            shared_l2_enabled=True,
            shared_l2_big_page_tokens=8192,
            shared_l2_min_tokens=16_384,
            shared_l2_min_restore_tokens=8192,
            shared_l2_h2d_cost_ratio=0.01,
        )
        p8k = np.arange(1, 8_449, dtype=np.int64)  # 8,192 full tokens
        bal_sub.prefix_cache.insert(bal_sub.prefix_cache.hash_prefixes(p8k), dp_index=0)
        bal_sub.prefix_cache.insert(bal_sub.prefix_cache.hash_prefixes(p8k[:4_352]), dp_index=1)  # 4,096 sub-page
        queues_sub[0].extend([_FakeReq(np.arange(800_000, 860_000, dtype=np.int64))])  # 60K load
        req_sub = _FakeReq(np.concatenate([p8k[:8_192], np.arange(500_000, 531_808, dtype=np.int64)]))
        self.assertEqual(req_sub.input_len, 40_000)
        bal_sub.assign_reqs_to_dp(None, [[req_sub]])
        self.assertEqual(req_sub.sample_params.suggested_dp_index, 2)
        self.assertEqual(req_sub._dp_cache_aware_est_uncached, (40_000 - 8_192) + 82)

    def test_f10_unused_shared_l2_env_vars_ignored_when_disabled(self):
        """Regression for Astra F10: malformed SHARED_L2_* env vars never break default-OFF startup."""
        queues = [_FakeQueue() for _ in range(8)]
        hybrid_args = self._hybrid_args()

        os.environ[DP_CACHE_AWARE_SHARED_L2_REL_THRESHOLD_ENV] = "not_a_float"
        os.environ[DP_CACHE_AWARE_SHARED_L2_H2D_COST_RATIO_ENV] = "-99"

        # Default OFF (neither L2 env set) -> succeeds without raising!
        bal_off = DpCacheAwareBalancer(8, queues, run_mode="prefill", args=hybrid_args)
        self.assertFalse(bal_off.config.shared_l2_enabled)

        # Private L2 ON, NODE_SHARED OFF -> succeeds without raising!
        os.environ[HOST_PREFIX_L2_ENABLE_ENV] = "1"
        bal_priv = DpCacheAwareBalancer(8, queues, run_mode="prefill", args=hybrid_args)
        self.assertFalse(bal_priv.config.shared_l2_enabled)

        # Both ON but decode mode (ineligible) -> fails closed without raising!
        os.environ[HOST_PREFIX_L2_NODE_SHARED_ENV] = "1"
        bal_dec = DpCacheAwareBalancer(8, queues, run_mode="decode", args=self._hybrid_args(run_mode="decode"))
        self.assertFalse(bal_dec.config.shared_l2_enabled)

        # Both ON and eligible prefill -> validates and raises ValueError!
        with self.assertRaises(ValueError):
            DpCacheAwareBalancer(8, queues, run_mode="prefill", args=hybrid_args)

    def test_shared_l2_respects_balance_abs_threshold_under_light_load(self):
        """Regression: balance_abs_threshold prevents lightly loaded HBM owners from spilling to idle cold siblings."""
        queues = [_FakeQueue() for _ in range(4)]
        cfg = DpCacheAwareConfig(
            cache_threshold=0.05,
            balance_rel_threshold=8.0,
            balance_abs_threshold=65_536,
            block_size=256,
            use_uncached_cost=True,
            min_matched_tokens=4096,
            shared_l2_enabled=True,
            shared_l2_rel_threshold=1.35,
            shared_l2_big_page_tokens=8192,
            shared_l2_min_tokens=16_384,
            shared_l2_min_restore_tokens=8192,
            shared_l2_max_restore_pages=64,
            shared_l2_h2d_cost_ratio=0.01,
        )
        reader = _FakeStatusReader({"active": 1, "ready_pages": 64, "generation": 1, "incarnation": 1})
        bal = DpCacheAwareBalancer(4, queues, run_mode="prefill", config=cfg, shared_l2_status_reader=reader)

        # Rank 0 commits a 64K prefix in HBM.
        p64k = np.arange(1, 65_537, dtype=np.int64)
        hashes = bal.prefix_cache.hash_prefixes(p64k)
        bal.prefix_cache.insert(hashes, dp_index=0)
        bal.prefix_cache.mark_committed([ph for ph in hashes if ph[1] % 8192 == 0], dp_index=0)

        # Light load on Rank 0 (8K queued) vs idle siblings (0 queued):
        # relative ratio (8K+2K)/(0+2K+655) = 3.76 > 1.35, but delta 7,345 <= abs_threshold (65,536) -> stay on Rank 0!
        queues[0].extend([_FakeReq(np.arange(900_000, 908_192, dtype=np.int64))])
        turn2_light = _FakeReq(np.concatenate([p64k, np.arange(700_000, 702_000, dtype=np.int64)]))
        bal.assign_reqs_to_dp(None, [[turn2_light]])
        self.assertEqual(turn2_light.sample_params.suggested_dp_index, 0)

        # Heavy hotspot on Rank 0 (80K queued > abs_threshold 65,536) -> spills to an idle sibling!
        queues[0].extend([_FakeReq(np.arange(910_000, 982_000, dtype=np.int64))])
        turn2_hot = _FakeReq(np.concatenate([p64k, np.arange(710_000, 712_000, dtype=np.int64)]))
        bal.assign_reqs_to_dp(None, [[turn2_hot]])
        self.assertNotEqual(turn2_hot.sample_params.suggested_dp_index, 0)


if __name__ == "__main__":
    unittest.main()
