"""Unit tests for DpDualPathBalancer (--dp_balancer dualpath)."""

import unittest
from types import SimpleNamespace

from lightllm.server.router.req_queue.dp_balancer import get_dp_balancer
from lightllm.server.router.req_queue.dp_balancer.dualpath import DpDualPathBalancer, DpDualPathConfig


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


if __name__ == "__main__":
    unittest.main()
