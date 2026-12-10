"""Unit tests for DpDualPathBalancer (--dp_balancer dualpath & least_reqs)."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from lightllm.server.router.req_queue.dp_balancer import get_dp_balancer
from lightllm.server.router.req_queue.dp_balancer.dualpath import (
    DP_DUALPATH_MODE_ENV,
    DpDualPathBalancer,
    DpDualPathConfig,
    DpTieredCacheAwareBalancer,
)


def _req(input_len: int, dp_index: int = -1, shm_cur_kv_len: int = 0):
    return SimpleNamespace(
        input_len=input_len,
        shm_cur_kv_len=shm_cur_kv_len,
        sample_params=SimpleNamespace(suggested_dp_index=dp_index),
    )


class _StubQueue:
    def __init__(self, max_total_tokens: int = 2_000_000, running_max_req_size: int = 64):
        self.waiting_req_list = []
        self.max_total_tokens = max_total_tokens
        self.running_max_req_size = running_max_req_size

    def extend(self, req_group):
        self.waiting_req_list.extend(req_group)


class TestDpDualPathBalancer(unittest.TestCase):
    def test_get_dp_balancer_registers_dualpath(self):
        queues = [_StubQueue() for _ in range(4)]
        args = SimpleNamespace(dp_balancer="dualpath", disable_dynamic_prompt_cache=True, run_mode="decode")
        balancer = get_dp_balancer(args, dp_size_in_node=4, inner_queues=queues)
        self.assertIsInstance(balancer, DpDualPathBalancer)

    def test_dualpath_routes_long_to_lowest_kv_and_short_anti_correlated(self):
        queues = [_StubQueue(max_total_tokens=2_000_000, running_max_req_size=64) for _ in range(4)]
        # Rank 0: 2 reqs, 600K KV | Rank 1: 2 reqs, 100K KV | Rank 2: 4 reqs, 50K KV | Rank 3: 3 reqs, 50K KV
        batch = SimpleNamespace(
            reqs=[
                _req(300_000, dp_index=0, shm_cur_kv_len=310_000),
                _req(290_000, dp_index=0, shm_cur_kv_len=290_000),
                _req(50_000, dp_index=1, shm_cur_kv_len=50_000),
                _req(50_000, dp_index=1, shm_cur_kv_len=50_000),
                _req(10_000, dp_index=2),
                _req(10_000, dp_index=2),
                _req(10_000, dp_index=2),
                _req(20_000, dp_index=2),
                _req(20_000, dp_index=3),
                _req(20_000, dp_index=3),
                _req(10_000, dp_index=3),
            ]
        )
        balancer = DpDualPathBalancer(4, queues, DpDualPathConfig(initial_kv_mean=32_768.0))

        # Long request (>=32K): min_req=2, slack=max(2, int(0.15*2))=2 -> all ranks eligible;
        # smallest (total_kv, req_count) is rank 3 (50K, 3) vs rank 2 (50K, 4) -> picks rank 3.
        long_req = _req(200_000)
        waiting = [[long_req]]
        balancer.assign_reqs_to_dp(batch, waiting)
        self.assertEqual(long_req.sample_params.suggested_dp_index, 3)
        self.assertEqual(waiting, [])

        # Short request (<32K): rank 0 (2 reqs, 600K KV) vs rank 1 (2 reqs, 100K KV) ->
        # anti-correlation picks rank 0 (lowest BS, highest KV within safe watermark).
        short_req = _req(2_048)
        waiting = [[short_req]]
        balancer.assign_reqs_to_dp(batch, waiting)
        self.assertEqual(short_req.sample_params.suggested_dp_index, 0)
        self.assertEqual(waiting, [])

    def test_dualpath_respects_kv_safe_watermark_and_free_slots(self):
        queues = [
            _StubQueue(max_total_tokens=1_000_000, running_max_req_size=2),
            _StubQueue(max_total_tokens=1_000_000, running_max_req_size=2),
        ]
        # Rank 0 is near KV watermark (900K / 1M = 0.90 >= 0.88); rank 1 has 100K KV.
        batch = SimpleNamespace(
            reqs=[
                _req(900_000, dp_index=0, shm_cur_kv_len=900_000),
                _req(100_000, dp_index=1, shm_cur_kv_len=100_000),
            ]
        )
        balancer = DpDualPathBalancer(2, queues, DpDualPathConfig(initial_kv_mean=32_768.0))
        short_req = _req(4_096)
        balancer.assign_reqs_to_dp(batch, [[short_req]])
        self.assertEqual(short_req.sample_params.suggested_dp_index, 1)

        # Now rank 1 has 2 reqs (0 free slots), rank 0 has 1 req (1 free slot) -> next req goes to rank 0.
        next_req = _req(4_096)
        balancer.assign_reqs_to_dp(batch, [[next_req]])
        self.assertEqual(next_req.sample_params.suggested_dp_index, 0)

    def test_dualpath_spreads_long_prompts_across_8_ranks_from_cold_start(self):
        queues = [_StubQueue(max_total_tokens=20_000_000, running_max_req_size=128) for _ in range(8)]
        balancer = DpDualPathBalancer(8, queues, DpDualPathConfig(initial_kv_mean=32_768.0))
        waiting = [[_req(500_000)] for _ in range(8)]
        balancer.assign_reqs_to_dp(current_batch=None, reqs_waiting_for_dp_index=waiting)
        assigned = [len(q.waiting_req_list) for q in queues]
        self.assertEqual(assigned, [1] * 8)
        self.assertEqual(waiting, [])

    def test_get_dp_balancer_registers_least_reqs_and_ignores_dualpath_env(self):
        queues = [_StubQueue() for _ in range(4)]
        args = SimpleNamespace(dp_balancer="least_reqs", disable_dynamic_prompt_cache=True, run_mode="decode")
        with mock.patch.dict(os.environ, {DP_DUALPATH_MODE_ENV: "dualpath"}):
            balancer = get_dp_balancer(args, dp_size_in_node=4, inner_queues=queues)
        self.assertIsInstance(balancer, DpDualPathBalancer)
        self.assertEqual(balancer.config.mode, "least_reqs")
        self.assertEqual(balancer.config.long_req_bs_slack_min, 0)
        self.assertEqual(balancer.config.short_req_bs_slack, 0)

    def test_dualpath_env_activates_least_reqs_on_dualpath_and_tiered_decode(self):
        queues = [_StubQueue() for _ in range(4)]
        with mock.patch.dict(os.environ, {DP_DUALPATH_MODE_ENV: "least_reqs"}):
            b1 = get_dp_balancer(
                SimpleNamespace(dp_balancer="dualpath", disable_dynamic_prompt_cache=True, run_mode="decode"),
                dp_size_in_node=4,
                inner_queues=queues,
            )
            self.assertEqual(b1.config.mode, "least_reqs")
            b2 = DpTieredCacheAwareBalancer(4, queues, run_mode="decode")
            self.assertEqual(b2.decode_dualpath.config.mode, "least_reqs")

    def test_least_reqs_enforces_zero_bs_slack_and_breaks_ties_by_lowest_kv(self):
        queues = [_StubQueue(max_total_tokens=2_000_000, running_max_req_size=64) for _ in range(4)]
        # Rank 0: 2 reqs, 600K KV | Rank 1: 2 reqs, 100K KV | Rank 2: 3 reqs, 20K KV | Rank 3: 4 reqs, 10K KV
        batch = SimpleNamespace(
            reqs=[
                _req(300_000, dp_index=0, shm_cur_kv_len=310_000),
                _req(290_000, dp_index=0, shm_cur_kv_len=290_000),
                _req(50_000, dp_index=1, shm_cur_kv_len=50_000),
                _req(50_000, dp_index=1, shm_cur_kv_len=50_000),
                _req(10_000, dp_index=2),
                _req(5_000, dp_index=2),
                _req(5_000, dp_index=2),
                _req(2_500, dp_index=3),
                _req(2_500, dp_index=3),
                _req(2_500, dp_index=3),
                _req(2_500, dp_index=3),
            ]
        )
        balancer = DpDualPathBalancer(4, queues, DpDualPathConfig(mode="least_reqs"))

        # Even for a very long request (200K), strict bs_slack=0 must NEVER pick rank 2 (3 reqs) or rank 3 (4 reqs).
        # Among min_req=2 ranks (rank 0=600K, rank 1=100K), tie-break by lowest KV -> rank 1!
        r1 = _req(200_000)
        balancer.assign_reqs_to_dp(batch, [[r1]])
        self.assertEqual(r1.sample_params.suggested_dp_index, 1)

        # Next request (short 1K): now rank 0 has 2 reqs (600K), rank 1 has 3 reqs (300K) -> strict least_reqs picks rank 0!
        r2 = _req(1_024)
        balancer.assign_reqs_to_dp(batch, [[r2]])
        self.assertEqual(r2.sample_params.suggested_dp_index, 0)

        # Next request: ranks 0 (3 reqs, 601K), 1 (3 reqs, 300K), 2 (3 reqs, 20K) tie on req_count=3 -> picks rank 2 (lowest KV)!
        r3 = _req(4_096)
        balancer.assign_reqs_to_dp(batch, [[r3]])
        self.assertEqual(r3.sample_params.suggested_dp_index, 2)

    def test_least_reqs_eliminates_rank_skew_under_mixed_long_short_stream(self):
        queues = [_StubQueue(max_total_tokens=20_000_000, running_max_req_size=128) for _ in range(8)]
        balancer = DpDualPathBalancer(8, queues, DpDualPathConfig(mode="least_reqs"))
        # Mixed stream of 80 requests (long 300K and short 2K interleaved).
        waiting = [[_req(300_000 if i % 5 == 0 else 2_048)] for i in range(80)]
        balancer.assign_reqs_to_dp(current_batch=None, reqs_waiting_for_dp_index=waiting)
        counts = [len(q.waiting_req_list) for q in queues]
        # Strict bs_slack=0 guarantees exact 10 reqs on every single rank (skew = 1.00x).
        self.assertEqual(counts, [10] * 8)

    def test_least_reqs_respects_kv_watermark_and_free_slots(self):
        queues = [
            _StubQueue(max_total_tokens=1_000_000, running_max_req_size=4),
            _StubQueue(max_total_tokens=1_000_000, running_max_req_size=4),
        ]
        # Rank 0 has 1 req at 920K KV (over 0.88 watermark); rank 1 has 2 reqs at 100K KV (healthy).
        batch = SimpleNamespace(
            reqs=[
                _req(920_000, dp_index=0, shm_cur_kv_len=920_000),
                _req(50_000, dp_index=1, shm_cur_kv_len=50_000),
                _req(50_000, dp_index=1, shm_cur_kv_len=50_000),
            ]
        )
        balancer = DpDualPathBalancer(2, queues, DpDualPathConfig(mode="least_reqs"))
        req = _req(4_096)
        balancer.assign_reqs_to_dp(batch, [[req]])
        # Must prefer KV-healthy rank 1 over KV-saturated rank 0.
        self.assertEqual(req.sample_params.suggested_dp_index, 1)


if __name__ == "__main__":
    unittest.main()
