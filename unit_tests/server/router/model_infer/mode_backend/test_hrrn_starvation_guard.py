"""Unit tests for opt-in HRRN max-wait starvation guard and partial continuation packing."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lightllm.server.core.objs import FinishStatus
from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy import create_prefill_queue_strategy


def _make_req(group_id: int, input_len: int, kv_len: int = 0, priority: int = 0, pd_resume=None):
    req = InferReq.__new__(InferReq)
    req.req_id = group_id
    req.req_idx = group_id
    req.cur_kv_len = kv_len
    req.hold_kv_len = kv_len
    req.mm_input_spans = []
    req.pd_resume_processed_tokens = pd_resume
    req.prefill_chunk_end = None
    req.finish_status = FinishStatus(FinishStatus.NO_FINISH)
    req.infer_aborted = False
    req.filter_mark = False
    req.wait_pause = False
    req.paused = False
    req.shm_req = SimpleNamespace(
        input_len=input_len,
        group_req_id=group_id,
        sample_params=SimpleNamespace(high_priority_request=False, infer_high_priority=priority),
    )
    req.get_cur_total_len = lambda: input_len
    req.is_slave_req = lambda: False
    req.alloc_kv_mem = lambda alloc_num: None
    return req


def _make_strategy(name: str = "hrrn_resume", processed: int = 0, batch_max: int = 8192):
    backend = ModeBackend.__new__(ModeBackend)
    backend.args = SimpleNamespace(
        prefill_queue_strategy=name,
        chunked_prefill_size=batch_max,
        batch_max_tokens=batch_max,
    )
    backend.batch_max_tokens = batch_max
    backend.processed_prefill_tokens = processed
    return create_prefill_queue_strategy(backend)


class TestHRRNStarvationGuard(unittest.TestCase):
    def setUp(self):
        self._orig_backend = getattr(g_infer_context, "backend", None)
        g_infer_context.backend = SimpleNamespace(model=SimpleNamespace(prefill_replay_window=0))

    def tearDown(self):
        g_infer_context.backend = self._orig_backend

    def test_default_env_is_disabled_and_validates_bad_values(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTLLM_HRRN_MAX_WAIT_S", None)
            os.environ.pop("LIGHTLLM_HRRN_MAX_WAIT_INTERVAL_BATCHES", None)
            os.environ.pop("LIGHTLLM_HRRN_BASE_CREDIT_TOKENS", None)
            policy = _make_strategy("hrrn_resume")
            self.assertEqual(policy.max_wait_s, 0.0)
            self.assertEqual(policy.max_wait_interval_batches, 2.0)
            self.assertEqual(policy.base_credit_tokens, 0.0)

        with patch.dict(os.environ, {"LIGHTLLM_HRRN_MAX_WAIT_S": "-1"}):
            with self.assertRaisesRegex(ValueError, "LIGHTLLM_HRRN_MAX_WAIT_S"):
                _make_strategy("hrrn")

        with patch.dict(os.environ, {"LIGHTLLM_HRRN_MAX_WAIT_INTERVAL_BATCHES": "0"}):
            with self.assertRaisesRegex(ValueError, "LIGHTLLM_HRRN_MAX_WAIT_INTERVAL_BATCHES"):
                _make_strategy("hrrn")

        with patch.dict(os.environ, {"LIGHTLLM_HRRN_BASE_CREDIT_TOKENS": "-100"}):
            with self.assertRaisesRegex(ValueError, "LIGHTLLM_HRRN_BASE_CREDIT_TOKENS"):
                _make_strategy("hrrn")

    def test_promotes_unstarted_cold_long_prompt_and_respects_cooldown_and_high_priority(self):
        clock = [100.0]
        high = _make_req(1, 1024, priority=-1)
        cold_long = _make_req(2, 400_000, kv_len=0, pd_resume=None)
        short_cached = _make_req(3, 50_000, kv_len=49_800, pd_resume=None)

        with (
            patch.dict(
                os.environ,
                {"LIGHTLLM_HRRN_MAX_WAIT_S": "10.0", "LIGHTLLM_HRRN_MAX_WAIT_INTERVAL_BATCHES": "2.0"},
            ),
            patch(
                "lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy.strategies.time.monotonic",
                side_effect=lambda: clock[0],
            ),
        ):
            policy = _make_strategy("hrrn_resume", processed=0, batch_max=8192)
            # First sight stamps arrival_monotonic_time=100.0 for all normal reqs.
            policy.reorder([high, cold_long, short_cached], no_decode=True)
            # Advance processed tokens slightly and clock to +9.9s (below max_wait_s):
            # short_cached (200 uncached) still wins normal HRRN over cold_long (400K uncached).
            policy.backend.processed_prefill_tokens = 2000
            clock[0] = 109.9
            order = policy.reorder([high, cold_long, short_cached], no_decode=True)
            self.assertEqual(order, [high, short_cached, cold_long])

            # Cross max_wait_s (110.0s): unstarted cold_long promotes ahead of short_cached,
            # while staying strictly behind infer_priority < 0 (high).
            clock[0] = 110.0
            order = policy.reorder([high, cold_long, short_cached], no_decode=True)
            self.assertEqual(order, [high, cold_long, short_cached])
            self.assertEqual(policy.next_max_wait_priority_tokens, 2000 + 2 * 8192)

            # During cooldown (< 2000 + 16384), short requests keep normal HRRN priority (no FCFS collapse!).
            policy.backend.processed_prefill_tokens = 2000 + 8192
            clock[0] = 115.0
            order = policy.reorder([high, cold_long, short_cached], no_decode=True)
            self.assertEqual(order, [high, short_cached, cold_long])

            # Once cooldown elapses, overdue cold_long promotes again.
            policy.backend.processed_prefill_tokens = 2000 + 2 * 8192
            order = policy.reorder([high, cold_long, short_cached], no_decode=True)
            self.assertEqual(order, [high, cold_long, short_cached])

    def test_prefers_draining_started_overdue_continuation_before_unstarted_cold(self):
        clock = [200.0]
        unstarted_older = _make_req(10, 300_000, kv_len=0, pd_resume=None)
        started_newer = _make_req(11, 300_000, kv_len=16384, pd_resume=8192)
        short_fast = _make_req(12, 512, kv_len=0, pd_resume=None)

        with (
            patch.dict(os.environ, {"LIGHTLLM_HRRN_MAX_WAIT_S": "10.0"}),
            patch(
                "lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy.strategies.time.monotonic",
                side_effect=lambda: clock[0],
            ),
        ):
            policy = _make_strategy("hrrn_resume", processed=10_000, batch_max=8192)
            policy.reorder([unstarted_older], no_decode=True)
            clock[0] = 201.0
            policy.reorder([started_newer, short_fast], no_decode=True)

            # Both unstarted_older and started_newer are overdue at t=212.0; started_newer drains first.
            policy.backend.processed_prefill_tokens = 20_000
            clock[0] = 212.0
            order = policy.reorder([short_fast, unstarted_older, started_newer], no_decode=True)
            self.assertEqual(order[0], started_newer)

    def test_base_credit_tokens_fixes_zero_wait_sjf_inversion_while_preserving_max_wait(self):
        clock = [300.0]
        # Queued long req + resuming long chunk already waited 16K tokens.
        queued_long = _make_req(100, 200_000, kv_len=0, pd_resume=None)
        resuming_long = _make_req(101, 200_000, kv_len=8192, pd_resume=8192)
        # Brand-new short reqs arriving with waited_tokens=0.
        brand_new_tiny = _make_req(102, 20_000, kv_len=19_744, pd_resume=None)  # 256 uncached
        brand_new_short = _make_req(103, 4096, kv_len=0, pd_resume=None)  # 4096 uncached

        # Default (base_credit_tokens=0): waited_tokens=0 gives score=0.0, so brand-new tiny loses to queued_long.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIGHTLLM_HRRN_BASE_CREDIT_TOKENS", None)
            os.environ.pop("LIGHTLLM_HRRN_MAX_WAIT_S", None)
            p_def = _make_strategy("hrrn_resume", processed=0, batch_max=8192)
            p_def.reorder([queued_long, resuming_long], no_decode=True)
            p_def.backend.processed_prefill_tokens = 16_384
            order_def = p_def.reorder([queued_long, resuming_long, brand_new_tiny], no_decode=True)
            self.assertEqual(order_def[-1], brand_new_tiny)

        # Opt-in LIGHTLLM_HRRN_BASE_CREDIT_TOKENS=8192: brand-new tiny (score=32.0) and brand-new 4K (score=2.0)
        # jump ahead of queued_long (score=0.12) and resuming_long (score=1.0), while max_wait_s still guards starvation.
        with (
            patch.dict(
                os.environ,
                {
                    "LIGHTLLM_HRRN_BASE_CREDIT_TOKENS": "8192",
                    "LIGHTLLM_HRRN_MAX_WAIT_S": "12.0",
                    "LIGHTLLM_HRRN_MAX_WAIT_INTERVAL_BATCHES": "3.0",
                },
            ),
            patch(
                "lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy.strategies.time.monotonic",
                side_effect=lambda: clock[0],
            ),
        ):
            queued_long2 = _make_req(200, 200_000, kv_len=0, pd_resume=None)
            resuming_long2 = _make_req(201, 200_000, kv_len=8192, pd_resume=8192)
            brand_new_tiny2 = _make_req(202, 20_000, kv_len=19_744, pd_resume=None)
            brand_new_short2 = _make_req(203, 4096, kv_len=0, pd_resume=None)

            p = _make_strategy("hrrn_resume", processed=0, batch_max=8192)
            p.reorder([queued_long2, resuming_long2], no_decode=True)
            p.backend.processed_prefill_tokens = 16_384
            clock[0] = 305.0  # Below max_wait_s=12.0
            order = p.reorder([queued_long2, resuming_long2, brand_new_short2, brand_new_tiny2], no_decode=True)
            self.assertEqual(order, [brand_new_tiny2, brand_new_short2, resuming_long2, queued_long2])

            # Once overdue (>= 12.0s), starvation guard still promotes resuming_long2 to the head!
            clock[0] = 312.0
            order_overdue = p.reorder(
                [queued_long2, resuming_long2, brand_new_short2, brand_new_tiny2], no_decode=True
            )
            self.assertEqual(order_overdue[0], resuming_long2)
            self.assertEqual(order_overdue[1], brand_new_tiny2)

    def test_continuation_partial_packing_respects_env_and_min_threshold(self):
        def _run_pack(env_val, first_len, cont_kv, cont_total):
            backend = ModeBackend.__new__(ModeBackend)
            backend.args = SimpleNamespace(
                enable_cpu_cache=False,
                page_size=256,
                chunked_prefill_size=8192,
                enable_prefill_decode_mixed=False,
                run_mode="prefill",
            )
            backend.support_overlap = False
            backend.disable_chunked_prefill = False
            backend.batch_max_tokens = 8192
            backend.is_master_in_dp = True
            backend._timer_merge_radix_tree = lambda: None
            backend._copy_req_token_indexes_to_gpu = lambda reqs: None
            backend._report_prefill_first_last_chunk = lambda req_obj: None
            backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda reqs, **kw: list(reqs))

            r_short = _make_req(1, first_len, kv_len=0)
            r_short.prefill_need_token_num = lambda is_chuncked_prefill=True: (first_len, first_len)
            r_cont = _make_req(2, cont_total, kv_len=cont_kv)
            r_cont.prefill_need_token_num = lambda is_chuncked_prefill=True: (8192, 8192)

            def _fit(token_budget, kv_budget):
                take = (min(token_budget, 8192) // 256) * 256
                if take <= 0 or take > kv_budget:
                    return None
                return (cont_kv + take, take, take)

            r_cont.fit_prefill_chunk = _fit
            backend._filter_not_ready_reqs = lambda _ids: [r_short, r_cont]

            env = {} if env_val is None else {"LIGHTLLM_PREFILL_CONT_PARTIAL_MIN_TOKENS": str(env_val)}
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(g_infer_context, "get_can_alloc_token_num", return_value=100_000),
                patch.object(g_infer_context, "filter_reqs"),
                patch.object(g_infer_context, "pause_reqs"),
                patch.object(g_infer_context, "cache_placement_controller", SimpleNamespace(set_req_cache_way=lambda _: None)),
            ):
                if env_val is None:
                    os.environ.pop("LIGHTLLM_PREFILL_CONT_PARTIAL_MIN_TOKENS", None)
                return backend._get_classed_reqs(req_ids=[1, 2], no_decode=True), r_cont

        # Default (unset): continuation skipped when remaining=6144 < 8192.
        (pre_def, _, toks_def), r_cont_def = _run_pack(None, first_len=2048, cont_kv=8192, cont_total=32768)
        self.assertEqual([r.req_id for r in pre_def], [1])
        self.assertEqual(toks_def, 2048)
        self.assertIsNone(r_cont_def.prefill_chunk_end)

        # Enabled (min=4096) with remaining=6144 >= 4096: continuation packs cleanly into remaining 6144 tokens!
        (pre_on, _, toks_on), r_cont_on = _run_pack(4096, first_len=2048, cont_kv=8192, cont_total=32768)
        self.assertEqual([r.req_id for r in pre_on], [1, 2])
        self.assertEqual(toks_on, 8192)
        self.assertEqual(r_cont_on.prefill_chunk_end, 8192 + 6144)

        # Enabled (min=4096) with remaining=2048 < 4096: continuation deferred (avoids tiny chunk thrash!).
        (pre_small, _, toks_small), r_cont_small = _run_pack(4096, first_len=6144, cont_kv=8192, cont_total=32768)
        self.assertEqual([r.req_id for r in pre_small], [1])
        self.assertEqual(toks_small, 6144)
        self.assertIsNone(r_cont_small.prefill_chunk_end)


if __name__ == "__main__":
    unittest.main()
