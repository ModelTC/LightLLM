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

    def test_prefill_timelog_phase_breakdown_s1_and_zero_cuda_sync(self):
        import json
        import torch

        tl = PrefillTimeLog(every=2, rank=0, dp_size=4)
        with patch.object(torch.cuda, "synchronize", side_effect=AssertionError("no extra cuda.synchronize")):
            # Round 1 pre-begin phases + S1 counters
            tl.record_phase("router_wait_ms", 10.0)
            tl.record_phase("init_reqs_ms", 5.0)
            tl.record_phase("rematch_ms", 1.5)
            tl.record_phase("dp_barrier_ms", 2.0)
            tl.record_phase("prepare_ms", 3.0)
            tl.record_phase("pd_kv_wait_ms", 4.0)
            tl.record_s1(coalesce_deferred=2, rematch_hits=1, rematch_saved_toks=4096)
            ctx1 = tl.begin(local_tokens=8192)
            tl.record_phase("prepare_ms", 1.0, ctx=ctx1)
            tl.record_phase("overlap_wait_ms", 6.0, ctx=ctx1)
            tl.record_phase("post_handle_ms", 2.5, ctx=ctx1)

            # Round 2 overlaps before round 1 finishes
            tl.record_phase("router_wait_ms", 30.0)
            tl.record_phase("init_reqs_ms", 15.0)
            tl.record_phase("rematch_ms", 0.5)
            tl.record_phase("dp_barrier_ms", 8.0)
            tl.record_phase("prepare_ms", 5.0)
            tl.record_phase("pd_kv_wait_ms", 12.0)
            tl.record_s1(coalesce_deferred=3, rematch_hits=2, rematch_saved_toks=8192)
            ctx2 = tl.begin(local_tokens=4096)
            tl.record_phase("overlap_wait_ms", 14.0, ctx=ctx2)
            tl.record_phase("post_handle_ms", 7.5, ctx=ctx2)

            self.assertIsNone(tl.finish(requests=2, skip_decoder=True, ctx=ctx1))
            with patch("lightllm.utils.profiler.logger.info") as mock_log:
                report = tl.finish(requests=1, skip_decoder=False, ctx=ctx2)

        self.assertIsNotNone(report)
        # Verify valid JSON emitted
        mock_log.assert_called_once()
        payload = json.loads(mock_log.call_args[0][1])
        self.assertEqual(payload, report)

        # Verify all 8 phases (mean + max) and gap_ms_max
        expected_means_maxes = {
            "router_wait_ms": (20.0, 30.0),
            "init_reqs_ms": (10.0, 15.0),
            "rematch_ms": (1.0, 1.5),
            "dp_barrier_ms": (5.0, 8.0),
            "prepare_ms": (4.5, 5.0),
            "post_handle_ms": (5.0, 7.5),
            "overlap_wait_ms": (10.0, 14.0),
            "pd_kv_wait_ms": (8.0, 12.0),
        }
        self.assertIn("gap_ms_max", report)
        for key, (exp_mean, exp_max) in expected_means_maxes.items():
            self.assertAlmostEqual(report[key], exp_mean, places=2)
            self.assertAlmostEqual(report[f"{key}_max"], exp_max, places=2)

        self.assertEqual(report["coalesce_deferred"], 5)
        self.assertEqual(report["rematch_hits"], 3)
        self.assertEqual(report["rematch_saved_toks"], 12288)

    def test_pd_master_completion_log_phase_fields(self):
        import asyncio
        import json
        import time
        from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster

        class _FakeFinishStatus:
            def __init__(self, finished: bool):
                self._finished = finished

            def is_finished(self):
                return self._finished

        class _FakeRequest:
            headers = {"X-Request-Id": "req-1", "X-Session-Id": "sess-1"}

            async def is_disconnected(self):
                return False

        class _FakeMetric:
            def histogram_observe(self, *args, **kwargs):
                pass

        class _FakeStats:
            def add(self, *args, **kwargs):
                pass

        mgr = object.__new__(HttpServerManagerForPDMaster)
        mgr.args = SimpleNamespace(pd_prefill_first=False)
        mgr.first_time_costs = _FakeStats()
        mgr.per_token_costs = _FakeStats()
        mgr.metric_client = _FakeMetric()
        mgr.latest_success_infer_time = 0.0

        async def _two_token_stream(**kwargs):
            yield 101, "tok1", {"prompt_tokens": 1000, "prompt_cache_len": 512}, _FakeFinishStatus(False)
            await asyncio.sleep(0.005)
            yield 101, "tok2", {"prompt_tokens": 1000, "prompt_cache_len": 512}, _FakeFinishStatus(True)

        mgr.fetch_pd_stream = _two_token_stream
        p_node = SimpleNamespace(connection_key="10.120.0.20:8129", node_id=1, estimated_peak_token_count=12345.0)
        d_node = SimpleNamespace(connection_key="10.120.0.33:8129", node_id=2, estimated_peak_token_count=6789.0)
        sp = SimpleNamespace(disable_prompt_cache=False, group_request_id=101, best_of=1)

        async def _drain(gen):
            return [item async for item in gen]

        # Slow request (ttft_ms > 3000ms) emits structured DEBUG req_slow_trace JSON (and ZERO INFO spam)
        with patch("lightllm.server.httpserver_for_pd_master.manager.logger.info") as mock_info, patch(
            "lightllm.server.httpserver_for_pd_master.manager.logger.debug"
        ) as mock_debug:
            items = asyncio.run(
                _drain(
                    mgr._wait_to_token_package(
                        p_node=p_node,
                        d_node=d_node,
                        start_time=time.time() - 3.5,
                        prompt="hello",
                        sampling_params=sp,
                        multimodal_params=SimpleNamespace(),
                        request=_FakeRequest(),
                        origin_request_id=101,
                        select_ms=1.25,
                        cache_rpc_ms=0.45,
                        inflight_reserved=2048,
                    )
                )
            )
        self.assertEqual(len(items), 2)
        mock_info.assert_not_called()
        mock_debug.assert_called_once()
        self.assertEqual(mock_debug.call_args[0][0], "req_slow_trace %s")
        payload = json.loads(mock_debug.call_args[0][1])
        self.assertEqual(payload["req_id"], 101)
        self.assertEqual(payload["in_toks"], 1000)
        self.assertEqual(payload["cached_toks"], 512)
        self.assertEqual(payload["out_toks"], 2)
        self.assertEqual(payload["p_node"], "10.120.0.20:8129")
        self.assertEqual(payload["d_node"], "10.120.0.33:8129")
        self.assertAlmostEqual(payload["select_ms"], 1.25, places=2)
        self.assertAlmostEqual(payload["cache_rpc_ms"], 0.45, places=2)
        self.assertEqual(payload["inflight_reserved"], 2048)
        self.assertGreater(payload["ttft_ms"], 3000.0)
        self.assertIsNotNone(payload["t1_to_t2_ms"])
        self.assertAlmostEqual(payload["p_load"], 12345.0, places=1)
        self.assertAlmostEqual(payload["d_load"], 6789.0, places=1)
        self.assertTrue(payload["slow"])

        # Fast non-sampled request is completely silent
        async def _one_token_stream(**kwargs):
            yield 102, "tok1", {"prompt_tokens": 500, "prompt_cache_len": 0}, _FakeFinishStatus(True)

        mgr.fetch_pd_stream = _one_token_stream
        sp1 = SimpleNamespace(disable_prompt_cache=False, group_request_id=102, best_of=1)
        with patch("lightllm.server.httpserver_for_pd_master.manager.logger.debug") as mock_debug_fast:
            asyncio.run(
                _drain(
                    mgr._wait_to_token_package(
                        p_node=p_node,
                        d_node=d_node,
                        start_time=time.time() - 0.01,
                        prompt="hi",
                        sampling_params=sp1,
                        multimodal_params=SimpleNamespace(),
                        request=_FakeRequest(),
                        origin_request_id=102,
                        select_ms=0.5,
                        cache_rpc_ms=0.1,
                    )
                )
            )
        mock_debug_fast.assert_not_called()

        # Single-token slow completion emits t1_to_t2_ms: null
        with patch("lightllm.server.httpserver_for_pd_master.manager.logger.debug") as mock_debug_slow1:
            asyncio.run(
                _drain(
                    mgr._wait_to_token_package(
                        p_node=p_node,
                        d_node=d_node,
                        start_time=time.time() - 3.5,
                        prompt="hi",
                        sampling_params=sp1,
                        multimodal_params=SimpleNamespace(),
                        request=_FakeRequest(),
                        origin_request_id=102,
                        select_ms=0.5,
                        cache_rpc_ms=0.1,
                    )
                )
            )
        mock_debug_slow1.assert_called_once()
        payload1 = json.loads(mock_debug_slow1.call_args[0][1])
        self.assertIsNone(payload1["t1_to_t2_ms"])
        self.assertTrue(payload1["slow"])

    def test_cache_aware_policy_populates_cache_rpc_ms(self):
        import asyncio
        from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import (
            CacheAwareConfig,
            CacheAwarePolicy,
        )
        from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import PromptCacheMatchResult

        class _FakeTree:
            async def prefix_match_sampled(self, sampled_text, total_len, stride):
                return PromptCacheMatchResult(
                    prefill_node="10.120.0.20:8129",
                    matched_char_count=total_len,
                    input_char_count=total_len,
                    last_insert_time=123.0,
                )

        policy = CacheAwarePolicy(prompt_cache_tree=_FakeTree(), config=CacheAwareConfig())
        w0 = SimpleNamespace(
            connection_key="10.120.0.20:8129",
            node_id=1,
            dispatched_req_num=0,
            dispatched_prompt_chars=0,
        )
        worker, extra = asyncio.run(policy.select_worker([w0], "hello world " * 20))
        self.assertIs(worker, w0)
        self.assertGreaterEqual(extra.cache_rpc_ms, 0.0)
        self.assertAlmostEqual(extra.estimated_cache_hit_rate, 1.0)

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

    def test_prefill_timelog_emits_l2_deltas_and_gauges(self):
        tl = PrefillTimeLog(every=1, rank=0, dp_size=4)
        with patch("lightllm.utils.profiler.logger.info") as mock_info:
            ctx1 = tl.begin(local_tokens=4096)
            report1 = tl.finish(
                requests=2,
                skip_decoder=False,
                ctx=ctx1,
                l2_stats={
                    "l2_spills_total": 5,
                    "l2_spills_dropped_total": 1,
                    "l2_restores_total": 2,
                    "l2_restored_toks_total": 32768,
                    "l2_pages_used": 100,
                    "l2_waiters": 3,
                },
            )
            self.assertEqual(mock_info.call_count, 1)
            self.assertEqual(report1["l2_spills"], 5)
            self.assertEqual(report1["l2_spills_dropped"], 1)
            self.assertEqual(report1["l2_restores"], 2)
            self.assertEqual(report1["l2_restored_toks"], 32768)
            self.assertEqual(report1["l2_pages_used"], 100)
            self.assertEqual(report1["l2_waiters"], 3)

            # Second window reports strict per-window deltas and latest gauges.
            ctx2 = tl.begin(local_tokens=2048)
            report2 = tl.finish(
                requests=1,
                skip_decoder=False,
                ctx=ctx2,
                l2_stats={
                    "l2_spills_total": 8,
                    "l2_spills_dropped_total": 1,
                    "l2_restores_total": 5,
                    "l2_restored_toks_total": 49152,
                    "l2_pages_used": 103,
                    "l2_waiters": 0,
                },
            )
            self.assertEqual(mock_info.call_count, 2)
            self.assertEqual(report2["l2_spills"], 3)
            self.assertEqual(report2["l2_spills_dropped"], 0)
            self.assertEqual(report2["l2_restores"], 3)
            self.assertEqual(report2["l2_restored_toks"], 16384)
            self.assertEqual(report2["l2_pages_used"], 103)
            self.assertEqual(report2["l2_waiters"], 0)

            # Without l2_stats, no L2 fields are emitted.
            ctx3 = tl.begin(local_tokens=1024)
            report3 = tl.finish(requests=1, skip_decoder=False, ctx=ctx3, l2_stats=None)
            self.assertNotIn("l2_spills", report3)


if __name__ == "__main__":
    unittest.main()
