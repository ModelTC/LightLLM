"""CPU-runnable unittest suite for coordinated DP YoCo phase batching."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend import base_backend as base_backend_module
from lightllm.server.router.model_infer.mode_backend.yoco_phase_batcher import (
    LocalYoCoPhaseStats,
    YOCO_PHASE_BATCHING_ENV,
    YOCO_PHASE_MAX_ENCODER_STREAK_ENV,
    YOCO_PHASE_MAX_FINAL_WAIT_MS_ENV,
    YOCO_PHASE_MIN_ENCODER_RANKS_ENV,
    YOCO_PHASE_MIN_INTER_FILL_RATIO_ENV,
    YoCoPhaseBatcher,
    create_yoco_phase_batcher,
)


class _FakeReq:
    def __init__(
        self,
        req_id: int,
        input_len: int,
        cur_kv_len: int = 0,
        chunk_size: int = 8192,
        *,
        aborted: bool = False,
        finished: bool = False,
        paused: bool = False,
        wait_pause: bool = False,
        filter_mark: bool = False,
        slave: bool = False,
    ):
        self.req_id = req_id
        self.req_idx = req_id
        self.cur_kv_len = cur_kv_len
        self.chunk_size = chunk_size
        self.prefill_chunk_end = None
        self.shm_req = SimpleNamespace(input_len=input_len, sample_params=SimpleNamespace(pd_prefill_first=False))
        self.infer_aborted = aborted
        self.finish_status = SimpleNamespace(is_finished=lambda: finished)
        self.paused = paused
        self.wait_pause = wait_pause
        self.filter_mark = filter_mark
        self._slave = slave

    def is_slave_req(self) -> bool:
        return self._slave

    def get_cur_total_len(self) -> int:
        return self.shm_req.input_len

    def get_chuncked_input_token_len(self, chunk_size=None) -> int:
        if self.prefill_chunk_end is not None:
            return self.prefill_chunk_end
        cs = self.chunk_size if chunk_size is None else chunk_size
        return min(self.shm_req.input_len, self.cur_kv_len + cs)

    def prefill_need_token_num(self, is_chuncked_prefill: bool = True):
        target = self.get_chuncked_input_token_len() if is_chuncked_prefill else self.get_cur_total_len()
        tokens = max(0, target - self.cur_kv_len)
        return tokens, tokens

    def fit_prefill_chunk(self, token_budget: int, kv_budget: int):
        end = min(self.get_chuncked_input_token_len(), self.cur_kv_len + min(token_budget, kv_budget))
        tokens = end - self.cur_kv_len
        if tokens <= 0:
            return None
        return end, tokens, tokens

    def alloc_kv_mem(self, token_num: int):
        self._allocated_kv = getattr(self, "_allocated_kv", 0) + token_num


class TestYoCoPhaseBatching(unittest.TestCase):
    def setUp(self):
        self._orig_env = {
            k: os.environ.get(k)
            for k in (
                YOCO_PHASE_BATCHING_ENV,
                YOCO_PHASE_MAX_ENCODER_STREAK_ENV,
                YOCO_PHASE_MIN_ENCODER_RANKS_ENV,
                YOCO_PHASE_MAX_FINAL_WAIT_MS_ENV,
                YOCO_PHASE_MIN_INTER_FILL_RATIO_ENV,
                "LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER",
            )
        }
        for k in self._orig_env:
            os.environ.pop(k, None)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _make_backend_stub(self, **overrides):
        defaults = dict(
            run_mode="prefill",
            dp_size=8,
            disable_chunked_prefill=False,
            model=SimpleNamespace(return_all_prompt_logics=False),
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def test_default_off_and_factory_gating(self):
        # Default OFF
        self.assertIsNone(create_yoco_phase_batcher(self._make_backend_stub()))

        # Requires LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER=1
        os.environ[YOCO_PHASE_BATCHING_ENV] = "1"
        self.assertIsNone(create_yoco_phase_batcher(self._make_backend_stub()))

        os.environ["LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER"] = "1"
        # Inactive on decode / dp=1 / disabled chunked prefill / prompt logprobs
        self.assertIsNone(create_yoco_phase_batcher(self._make_backend_stub(run_mode="decode")))
        self.assertIsNone(create_yoco_phase_batcher(self._make_backend_stub(dp_size=1)))
        self.assertIsNone(create_yoco_phase_batcher(self._make_backend_stub(disable_chunked_prefill=True)))
        self.assertIsNone(
            create_yoco_phase_batcher(
                self._make_backend_stub(model=SimpleNamespace(return_all_prompt_logics=True))
            )
        )

        # Active on DP=8 Prefill with tuned defaults: max_encoder_streak=3, min_encoder_ranks=7
        batcher = create_yoco_phase_batcher(self._make_backend_stub())
        self.assertIsNotNone(batcher)
        self.assertEqual(batcher.max_encoder_streak, 3)
        self.assertEqual(batcher.min_encoder_ranks, 7)

        # Custom env overrides & validation
        os.environ[YOCO_PHASE_MAX_ENCODER_STREAK_ENV] = "2"
        os.environ[YOCO_PHASE_MIN_ENCODER_RANKS_ENV] = "7"
        batcher2 = create_yoco_phase_batcher(self._make_backend_stub())
        self.assertEqual(batcher2.max_encoder_streak, 2)
        self.assertEqual(batcher2.min_encoder_ranks, 7)

        os.environ[YOCO_PHASE_MIN_ENCODER_RANKS_ENV] = "9"
        with self.assertRaises(ValueError):
            create_yoco_phase_batcher(self._make_backend_stub())

    def test_state_machine_alternation_and_min_ranks_guard(self):
        b = YoCoPhaseBatcher(dp_size=8, max_encoder_streak=1, min_encoder_ranks=8)

        # Fewer than min_encoder_ranks (e.g. 6/8) -> never leaves GPUs idle, stays Decoder round!
        self.assertFalse(b.decide_from_global_counts(global_inter_ranks=6, global_final_ranks=8))
        self.assertEqual(b.encoder_streak, 0)

        # All 8 ranks have intermediate work + final work -> strictly alternates Enc, Dec, Enc, Dec!
        self.assertTrue(b.decide_from_global_counts(global_inter_ranks=8, global_final_ranks=8))
        self.assertEqual(b.encoder_streak, 1)
        self.assertFalse(b.decide_from_global_counts(global_inter_ranks=8, global_final_ranks=8))
        self.assertEqual(b.encoder_streak, 0)
        self.assertTrue(b.decide_from_global_counts(global_inter_ranks=8, global_final_ranks=8))

        # No final work anywhere -> natural Encoder-Only without consuming streak!
        self.assertTrue(b.decide_from_global_counts(global_inter_ranks=3, global_final_ranks=0))
        self.assertEqual(b.encoder_streak, 0)

        # No intermediate work anywhere -> Decoder round!
        self.assertFalse(b.decide_from_global_counts(global_inter_ranks=0, global_final_ranks=5))
        self.assertEqual(b.encoder_streak, 0)

        # Hybrid DP/TP check: non-master rank contributes 0 to all_reduce.
        seen = []

        def fake_all_reduce(tensor, op=None, group=None):
            seen.append(tensor.tolist())

        with patch("lightllm.server.router.model_infer.mode_backend.yoco_phase_batcher.all_reduce", fake_all_reduce):
            b.select_encoder_only(
                local_has_intermediate=True,
                local_has_final=True,
                dp_control_group=object(),
                is_master_in_dp=False,
            )
            b.select_encoder_only(
                local_has_intermediate=True,
                local_has_final=True,
                dp_control_group=object(),
                is_master_in_dp=True,
            )
        self.assertEqual(seen, [[0, 0], [1, 1]])

    def test_classify_local_ready_reqs_read_only(self):
        reqs = {
            1: _FakeReq(1, input_len=20_000, cur_kv_len=0),  # intermediate (0 -> 8192 < 20000)
            2: _FakeReq(2, input_len=500, cur_kv_len=0),  # final (0 -> 500 == 500)
            3: _FakeReq(3, input_len=20_000, cur_kv_len=0, aborted=True),  # ignored
            4: _FakeReq(4, input_len=20_000, cur_kv_len=20_000),  # prefill done, ignored
        }
        self.assertEqual(
            YoCoPhaseBatcher.classify_local_ready_reqs(reqs, [3, 4], no_decode=True, strict_prefill=False),
            (False, False),
        )
        self.assertEqual(
            YoCoPhaseBatcher.classify_local_ready_reqs(reqs, [1, 3, 4], no_decode=True, strict_prefill=False),
            (True, False),
        )
        self.assertEqual(
            YoCoPhaseBatcher.classify_local_ready_reqs(reqs, [2, 3, 4], no_decode=True, strict_prefill=False),
            (False, True),
        )
        self.assertEqual(
            YoCoPhaseBatcher.classify_local_ready_reqs(reqs, [1, 2], no_decode=True, strict_prefill=False),
            (True, True),
        )

    def test_get_classed_reqs_encoder_only_skips_final_and_keeps_intermediate(self):
        # Short final prompt (500 tok) + medium final prompt (5000 tok) + long multi-chunk prompt (32768 tok).
        short_final = _FakeReq(1, input_len=500, cur_kv_len=0)
        med_final = _FakeReq(2, input_len=5000, cur_kv_len=0)
        long_inter = _FakeReq(3, input_len=32768, cur_kv_len=0)

        backend = ModeBackend.__new__(ModeBackend)
        backend.args = SimpleNamespace(
            enable_cpu_cache=False,
            page_size=256,
            chunked_prefill_size=8192,
            run_mode="prefill",
            enable_prefill_decode_mixed=False,
        )
        backend.is_deepseek_v4 = True
        backend.support_overlap = False
        backend.disable_chunked_prefill = False
        backend.batch_max_tokens = 8192
        backend.is_master_in_dp = True
        backend._timer_merge_radix_tree = lambda: None
        backend._filter_not_ready_reqs = lambda req_ids: [short_final, med_final, long_inter]
        backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda reqs, **_kw: list(reqs))
        backend._copy_req_token_indexes_to_gpu = lambda *_a, **_kw: None

        fake_ctx = SimpleNamespace(
            infer_req_ids=[1, 2, 3],
            get_can_alloc_token_num=lambda: 1_000_000,
            cache_placement_controller=SimpleNamespace(set_req_cache_way=lambda _r: None),
            filter_reqs=lambda **_kw: None,
            pause_reqs=lambda *_a, **_kw: None,
            recover_paused_reqs=lambda *_a, **_kw: None,
        )

        # 1) Encoder-Only round: skips short_final & med_final, schedules ONLY long_inter (8192 tok, has_output=False)!
        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            prefill_enc, decode_enc, toks_enc = backend._get_classed_reqs(
                req_ids=[1, 2, 3],
                no_decode=True,
                strict_prefill=False,
                encoder_only_prefill=True,
            )
        self.assertEqual([r.req_id for r in prefill_enc], [3])
        self.assertEqual(decode_enc, [])
        self.assertEqual(toks_enc, 8192)
        self.assertLess(prefill_enc[0].get_chuncked_input_token_len(), prefill_enc[0].get_cur_total_len())

        # 2) Normal Decoder round (encoder_only_prefill=False): schedules short_final + med_final (5500 tok)!
        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            prefill_dec, _, toks_dec = backend._get_classed_reqs(
                req_ids=[1, 2, 3],
                no_decode=True,
                strict_prefill=False,
                encoder_only_prefill=False,
            )
        self.assertIn(1, [r.req_id for r in prefill_dec])
        self.assertIn(2, [r.req_id for r in prefill_dec])
        self.assertGreaterEqual(toks_dec, 5500)

    def test_weighted_stray_req_rejection_and_heavy_intermediate_skip(self):
        b = YoCoPhaseBatcher(
            dp_size=8,
            max_encoder_streak=2,
            min_encoder_ranks=8,
            batch_max_tokens=8192,
            max_final_wait_ms=400.0,
            min_inter_fill_ratio=0.75,
        )
        # Invariant 1: 8 ranks each have a tiny stray 512-tok intermediate req (4096 / 65536 = 6.25% < 75%)
        # alongside final work -> MUST reject Encoder-Only!
        self.assertFalse(
            b.decide_from_global_stats(
                global_inter_toks=8 * 512,
                global_final_toks=8 * 4096,
                global_inter_ranks=8,
                global_final_ranks=8,
                max_final_wait_ms=10.0,
            )
        )
        self.assertEqual(b.encoder_streak, 0)

        # Invariant 2: heavy intermediate chunks (>=75% fill) & final wait within deadline -> picks Encoder-Only up to streak
        self.assertTrue(
            b.decide_from_global_stats(
                global_inter_toks=8 * 8192,
                global_final_toks=4096,
                global_inter_ranks=8,
                global_final_ranks=4,
                max_final_wait_ms=120.0,
            )
        )
        self.assertEqual(b.encoder_streak, 1)
        self.assertTrue(
            b.decide_from_global_stats(
                global_inter_toks=8 * 7000,
                global_final_toks=4096,
                global_inter_ranks=8,
                global_final_ranks=4,
                max_final_wait_ms=250.0,
            )
        )
        self.assertEqual(b.encoder_streak, 2)
        # Streak exhausted -> guaranteed Decoder round
        self.assertFalse(
            b.decide_from_global_stats(
                global_inter_toks=8 * 8192,
                global_final_toks=4096,
                global_inter_ranks=8,
                global_final_ranks=4,
                max_final_wait_ms=260.0,
            )
        )
        self.assertEqual(b.encoder_streak, 0)

    def test_weighted_final_chunk_deadline_anti_starvation_and_wait_tracking(self):
        b = YoCoPhaseBatcher(
            dp_size=8,
            max_encoder_streak=2,
            min_encoder_ranks=8,
            batch_max_tokens=8192,
            max_final_wait_ms=400.0,
            min_inter_fill_ratio=0.75,
        )
        # Invariant 3: oldest final chunk wait >= 400ms forces Decoder round even at streak=0 & 100% inter fill!
        self.assertFalse(
            b.decide_from_global_stats(
                global_inter_toks=8 * 8192,
                global_final_toks=512,
                global_inter_ranks=8,
                global_final_ranks=1,
                max_final_wait_ms=400.0,
            )
        )
        self.assertEqual(b.encoder_streak, 0)

        # Verify summarize_local_ready_reqs tracks oldest final wait across monotonic ticks and prunes gone reqs
        reqs = {
            1: _FakeReq(1, input_len=24576, cur_kv_len=0),  # intermediate 8192
            2: _FakeReq(2, input_len=1024, cur_kv_len=0),  # final 1024
        }
        s0 = b.summarize_local_ready_reqs(reqs, [1, 2], no_decode=True, strict_prefill=False, now_s=100.0)
        self.assertEqual(s0.inter_runnable_toks, 8192)
        self.assertEqual(s0.final_runnable_toks, 1024)
        self.assertAlmostEqual(s0.oldest_final_wait_ms, 0.0, places=3)

        s1 = b.summarize_local_ready_reqs(reqs, [1, 2], no_decode=True, strict_prefill=False, now_s=100.45)
        self.assertAlmostEqual(s1.oldest_final_wait_ms, 450.0, places=1)

        # Req 2 finishes -> pruned cleanly
        s2 = b.summarize_local_ready_reqs(reqs, [1], no_decode=True, strict_prefill=False, now_s=100.60)
        self.assertEqual(s2.final_runnable_toks, 0)
        self.assertEqual(s2.oldest_final_wait_ms, 0.0)
        self.assertEqual(b._final_first_seen_ts, {})

    def test_weighted_ep_lockstep_single_collective_identical_decision(self):
        # Invariant 4: 8 DP ranks run select_encoder_only_weighted via 1 all_gather and get identical decisions
        batchers = [
            YoCoPhaseBatcher(
                dp_size=8,
                max_encoder_streak=1,
                min_encoder_ranks=8,
                batch_max_tokens=8192,
                max_final_wait_ms=400.0,
                min_inter_fill_ratio=0.75,
            )
            for _ in range(8)
        ]
        per_rank_stats = [
            LocalYoCoPhaseStats(
                inter_runnable_toks=8192,
                final_runnable_toks=1024 if r == 3 else 0,
                has_intermediate=True,
                has_final=(r == 3),
                oldest_final_wait_ms=150.0 if r == 3 else 0.0,
            )
            for r in range(8)
        ]
        all_gather_calls = 0

        def _make_fake_all_gather(payload_rows):
            def _fake_all_gather(out_list, local_t, group=None):
                nonlocal all_gather_calls
                all_gather_calls += 1
                for buf, vals in zip(out_list, payload_rows):
                    buf[0], buf[1], buf[2], buf[3] = vals

            return _fake_all_gather

        rows_ok = [
            (s.inter_runnable_toks, s.final_runnable_toks, 1, int(round(s.oldest_final_wait_ms)))
            for s in per_rank_stats
        ]
        with patch("torch.distributed.get_world_size", return_value=8), patch(
            "torch.distributed.all_gather", side_effect=_make_fake_all_gather(rows_ok)
        ):
            decisions = [
                batchers[r].select_encoder_only_weighted(
                    local_stats=per_rank_stats[r],
                    dp_control_group=object(),
                    is_master_in_dp=True,
                )
                for r in range(8)
            ]
        self.assertEqual(all_gather_calls, 8)  # 1 collective per rank
        self.assertEqual(decisions, [True] * 8)

        # Now rank 3's final chunk crosses the 400ms deadline -> ALL 8 ranks lockstep-switch to False!
        rows_expired = list(rows_ok)
        rows_expired[3] = (8192, 1024, 1, 420)
        with patch("torch.distributed.get_world_size", return_value=8), patch(
            "torch.distributed.all_gather", side_effect=_make_fake_all_gather(rows_expired)
        ):
            decisions2 = [
                batchers[r].select_encoder_only_weighted(
                    local_stats=per_rank_stats[r],
                    dp_control_group=object(),
                    is_master_in_dp=True,
                )
                for r in range(8)
            ]
        self.assertEqual(decisions2, [False] * 8)


if __name__ == "__main__":
    unittest.main()
