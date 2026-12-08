"""CPU-runnable unittest suite for PrefillTimeLog and AdaptiveChunkBudgetPlanner."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lightllm.server.router.req_queue.adaptive_chunk import (
    SM90_FLASHMLA_MAX_SAFE_Q_ROWS,
    AdaptiveChunkBudgetPlanner,
)
from lightllm.utils.profiler import PrefillTimeLog


class TestPrefillTimeLogAndAdaptiveChunk(unittest.TestCase):
    def test_prefill_timelog_overlapping_rounds_isolated(self):
        tl = PrefillTimeLog(every=2, rank=0, dp_size=4)
        tl.record_kv_trans(4.0)
        ctx1 = tl.begin(local_tokens=8192)
        ctx1["dp_toks"] = [8192, 8192, 8192, 8192]

        # Thread 2 begins round 2 BEFORE Thread 1 finishes round 1.
        ctx2 = tl.begin(local_tokens=4096)
        ctx2["dp_toks"] = [4096, 4096, 4096, 4096]

        class _FakeEv:
            def __init__(self, t_ms: float):
                self.t_ms = t_ms

            def elapsed_time(self, other):
                return other.t_ms - self.t_ms

        ctx1["events"]["round_start"] = _FakeEv(0.0)
        ctx1["events"]["round_end"] = _FakeEv(300.0)
        ctx2["events"]["round_start"] = _FakeEv(300.0)
        ctx2["events"]["round_end"] = _FakeEv(700.0)

        self.assertIsNone(tl.finish(requests=2, skip_decoder=True, ctx=ctx1))
        with patch("lightllm.utils.profiler.logger.info") as mock_log:
            report = tl.finish(requests=4, skip_decoder=False, ctx=ctx2)
        self.assertIsNotNone(report)
        self.assertAlmostEqual(report["gpu_ms"], 350.0)
        self.assertAlmostEqual(report["dp_toks_mean"], 6144.0)
        self.assertAlmostEqual(report["skip_decoder_pct"], 50.0)
        self.assertIn("step_period_ms", report)
        self.assertAlmostEqual(report["kv_trans_ms"], 2.0)
        self.assertEqual(report["kv_trans_hits"], 1)
        mock_log.assert_called_once()

    def test_adaptive_chunk_planner_quadratic_shrink_and_sm90_cap(self):
        planner = AdaptiveChunkBudgetPlanner(chunked_prefill_size=8192, batch_max_tokens=16384, page_size=256)
        self.assertEqual(planner.max_batch_tokens, SM90_FLASHMLA_MAX_SAFE_Q_ROWS)
        self.assertEqual(planner.max_chunk_tokens, 8192)

        q_c0 = planner.solve_max_q(prefix_len=0, remaining_budget=planner.step_budget, max_q=8192)
        q_c500k = planner.solve_max_q(prefix_len=500_000, remaining_budget=planner.step_budget, max_q=8192)
        self.assertEqual(q_c0, 8192)
        self.assertEqual(q_c500k % 256, 0)
        self.assertGreaterEqual(q_c500k, 2048)
        self.assertLessEqual(q_c500k, 3072)
        self.assertLessEqual(planner.chunk_cost(q_c500k, 500_000), planner.step_budget + 1e-6)

        fake_req = SimpleNamespace(
            cur_kv_len=900_000,
            prefill_need_token_num=lambda is_chuncked_prefill=True: (8192, 8192),
            fit_prefill_chunk=lambda q_lim, can_alloc: (900_000 + q_lim, q_lim, q_lim) if q_lim <= can_alloc else None,
        )
        plan, kv_exh = planner.plan_step_chunk(
            req_obj=fake_req,
            remaining_tokens=8192,
            remaining_budget=1.0,
            can_alloc_token_num=8192,
            is_first_in_batch=True,
        )
        self.assertFalse(kv_exh)
        self.assertIsNotNone(plan)
        chunk_end, tok_num, _, _ = plan
        self.assertEqual(tok_num, 256)
        self.assertEqual(chunk_end, 900_256)


if __name__ == "__main__":
    unittest.main()
