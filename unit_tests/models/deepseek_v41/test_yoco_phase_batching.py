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
    YOCO_PHASE_PACK_FINALS_ON_DECODER_ENV,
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
                YOCO_PHASE_PACK_FINALS_ON_DECODER_ENV,
                "LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER",
                "LIGHTLLM_PREFILL_CONT_PARTIAL_MIN_TOKENS",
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

    def test_yoco_deferred_coalesce_l2_and_rematch_authoritative_before_vote(self):
        # F2: Deferral (coalesce + L2) and rematch run BEFORE the YoCo phase vote on every tick,
        # so deferred finals do not poison final wait timers, while their own wait deadlines still
        # start and expire during continuous Encoder-Only streaks.
        inter_req = _FakeReq(1, input_len=32768, cur_kv_len=0)
        coal_final = _FakeReq(2, input_len=4096, cur_kv_len=0)
        l2_final = _FakeReq(3, input_len=4096, cur_kv_len=0)
        rematch_req = _FakeReq(4, input_len=24576, cur_kv_len=0)  # becomes final after rematch (20480 -> 24576)

        now_box = [100.0]

        class _FakeL2:
            is_cp_mode = False

            def __init__(self):
                self.waiting = {3: 100.0}

            def poll_transfers(self, _ctx):
                return 0

            def maybe_start_restores(self, *_a, **_kw):
                return 0

            def has_waiting_reqs(self):
                return bool(self.waiting)

            def is_req_waiting_restore(self, req_id, now):
                started = self.waiting.get(req_id)
                if started is None:
                    return False
                if now - started >= 2.0:
                    del self.waiting[req_id]
                    return False
                return True

            is_cp_mode = False

            def consume_rematch_needed(self):
                return False

            def expire_timed_out_waiters(self, *_a, **_kw):
                return []

        def fake_should_defer(req_obj, leader_index, now):
            if req_obj.req_id != 2:
                return False
            start_t = getattr(req_obj, "_coalesce_start_time", None)
            if start_t is None:
                req_obj._coalesce_start_time = now
                return True
            return (now - start_t) < 5.0

        backend = ModeBackend.__new__(ModeBackend)
        backend.args = SimpleNamespace(
            enable_cpu_cache=False,
            page_size=256,
            chunked_prefill_size=8192,
            run_mode="prefill",
            enable_prefill_decode_mixed=False,
        )
        backend.support_overlap = False
        backend.disable_chunked_prefill = False
        backend.batch_max_tokens = 8192
        backend.is_master_in_dp = True
        backend.host_prefix_l2 = _FakeL2()
        backend._timer_merge_radix_tree = lambda: None
        backend._filter_not_ready_reqs = lambda req_ids: [inter_req, coal_final, l2_final, rematch_req]
        backend._progressive_publish_ready_reqs = lambda *_a, **_kw: None
        rematch_enabled = [False]

        def fake_rematch(ready_reqs, _leased):
            if rematch_enabled[0]:
                rematch_req.cur_kv_len = 20480  # remaining 4096 <= 8192 -> now a final!
            return 0.0

        backend._rematch_unstarted_prefill_reqs = fake_rematch
        backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda reqs, **_kw: list(reqs))
        backend._build_inflight_leader_index = lambda _reqs: {"active": True}
        backend._sync_tp_monotonic_now = lambda: now_box[0]
        backend._should_defer_coalesced_follower = fake_should_defer
        backend._copy_req_token_indexes_to_gpu = lambda *_a, **_kw: None

        fake_ctx = SimpleNamespace(
            infer_req_ids=[1, 2, 3, 4],
            get_can_alloc_token_num=lambda: 1_000_000,
            cache_placement_controller=SimpleNamespace(set_req_cache_way=lambda _r: None),
            filter_reqs=lambda **_kw: None,
            pause_reqs=lambda *_a, **_kw: None,
            recover_paused_reqs=lambda *_a, **_kw: None,
        )

        batcher = YoCoPhaseBatcher(
            dp_size=8,
            max_encoder_streak=5,
            min_encoder_ranks=7,
            batch_max_tokens=8192,
            max_final_wait_ms=800.0,
        )
        observed = []

        def vote_fn(post_ready_reqs, deferred_ids):
            stats = batcher.summarize_local_ready_reqs(
                None,
                (),
                no_decode=True,
                strict_prefill=False,
                batch_max_tokens=8192,
                now_s=now_box[0],
                ready_reqs=post_ready_reqs,
                deferred_req_ids=deferred_ids,
            )
            observed.append((set(deferred_ids), stats))
            return True  # keep forcing Encoder-Only to verify timeouts still advance!

        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            # Tick 1 (t=100.0): both coal_final (2) and l2_final (3) are deferred -> has_final=False!
            p1, _, _ = backend._get_classed_reqs(
                req_ids=[1, 2, 3, 4], no_decode=True, yoco_phase_select_fn=vote_fn
            )
            self.assertEqual([r.req_id for r in p1], [1])
            self.assertEqual(observed[-1][0], {2, 3})
            self.assertFalse(observed[-1][1].has_final)
            self.assertEqual(getattr(coal_final, "_coalesce_start_time", None), 100.0)

            # Tick 2 (t=102.5): L2 timeout (2.0s) expired during Encoder-Only streak -> req 3 becomes visible final!
            now_box[0] = 102.5
            backend._get_classed_reqs(req_ids=[1, 2, 3, 4], no_decode=True, yoco_phase_select_fn=vote_fn)
            self.assertEqual(observed[-1][0], {2})
            self.assertTrue(observed[-1][1].has_final)
            self.assertEqual(observed[-1][1].final_runnable_toks, 4096)

            # Tick 3 (t=105.5): coalesce timeout (5.0s) expired AND rematch turns req 4 into a final!
            now_box[0] = 105.5
            rematch_enabled[0] = True
            backend._get_classed_reqs(req_ids=[1, 2, 3, 4], no_decode=True, yoco_phase_select_fn=vote_fn)
            self.assertEqual(observed[-1][0], set())
            self.assertTrue(observed[-1][1].has_final)
            # 3 finals (2, 3, 4) x 4096 capped at batch_max_tokens=8192
            self.assertEqual(observed[-1][1].final_runnable_toks, 8192)

    def test_yoco_empty_replica_joins_lockstep_phase_vote(self):
        # F3: Empty DP/CP replica (len(req_ids) == 0) must still invoke yoco_phase_select_fn once.
        backend = ModeBackend.__new__(ModeBackend)
        backend.args = SimpleNamespace(enable_cpu_cache=False, run_mode="prefill")
        backend.host_prefix_l2 = None
        backend._timer_merge_radix_tree = lambda: None
        backend._assert_cp_batch_lockstep = lambda *_a, **_kw: None
        fake_ctx = SimpleNamespace(infer_req_ids=[])
        calls = []

        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            res = backend._get_classed_reqs(
                req_ids=[],
                no_decode=True,
                yoco_phase_select_fn=lambda reqs, defs: (calls.append((list(reqs), set(defs))) or False),
            )
        self.assertEqual(res, ([], [], 0))
        self.assertEqual(calls, [([], set())])

    def test_yoco_pack_finals_on_decoder_respects_hrrn_promotion_and_whole_final_admission(self):
        # F4 + F5: pack_finals_on_decoder defaults OFF; when opted in:
        # 1) Packs multiple ready finals ahead of ordinary intermediates on Decoder rounds.
        # 2) Keeps infer_priority < 0 and HRRN-promoted overdue continuation ahead of ordinary packed finals.
        # 3) Never partially splits a packed final continuation when cont_partial_min_tokens is set;
        #    scans past an oversized final to pack a smaller whole final instead.
        os.environ[YOCO_PHASE_BATCHING_ENV] = "1"
        os.environ["LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER"] = "1"
        batcher_default = create_yoco_phase_batcher(self._make_backend_stub())
        self.assertIsNotNone(batcher_default)
        self.assertFalse(batcher_default.pack_finals_on_decoder)

        os.environ[YOCO_PHASE_PACK_FINALS_ON_DECODER_ENV] = "1"
        batcher_optin = create_yoco_phase_batcher(self._make_backend_stub())
        self.assertTrue(batcher_optin.pack_finals_on_decoder)

        os.environ["LIGHTLLM_PREFILL_CONT_PARTIAL_MIN_TOKENS"] = "4096"

        def _make_backend(reqs, promoted_id=None):
            b = ModeBackend.__new__(ModeBackend)
            b.args = SimpleNamespace(
                enable_cpu_cache=False,
                page_size=256,
                chunked_prefill_size=8192,
                run_mode="prefill",
                enable_prefill_decode_mixed=False,
            )
            b.support_overlap = False
            b.disable_chunked_prefill = False
            b.batch_max_tokens = 8192
            b.is_master_in_dp = True
            b.host_prefix_l2 = None
            b._timer_merge_radix_tree = lambda: None
            b._filter_not_ready_reqs = lambda _ids: list(reqs)
            b._progressive_publish_ready_reqs = lambda *_a, **_kw: None
            b._rematch_unstarted_prefill_reqs = lambda *_a, **_kw: 0.0
            b.prefill_queue_strategy = SimpleNamespace(
                reorder=lambda r, **_kw: list(r),
                _last_promoted_req_id=promoted_id,
            )
            b._build_inflight_leader_index = lambda _r: None
            b._copy_req_token_indexes_to_gpu = lambda *_a, **_kw: None
            return b

        fake_ctx = SimpleNamespace(
            infer_req_ids=[1, 2, 3, 4],
            get_can_alloc_token_num=lambda: 1_000_000,
            cache_placement_controller=SimpleNamespace(set_req_cache_way=lambda _r: None),
            filter_reqs=lambda **_kw: None,
            pause_reqs=lambda *_a, **_kw: None,
            recover_paused_reqs=lambda *_a, **_kw: None,
        )

        # Case A (whole-final packing + F5 no partial split of oversized final):
        # Queue order from HRRN: inter(8192), final_a(4096), final_big_cont(6144, cur_kv=8192), final_small(3000).
        inter = _FakeReq(1, input_len=32768, cur_kv_len=0)
        final_a = _FakeReq(2, input_len=4096, cur_kv_len=0)
        final_big_cont = _FakeReq(3, input_len=8192 + 6144, cur_kv_len=8192)
        final_small = _FakeReq(4, input_len=3000, cur_kv_len=0)
        b_pack = _make_backend([inter, final_a, final_big_cont, final_small], promoted_id=None)
        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            # Decoder round with pack_finals_on_decoder=True:
            # Packs final_a (4096), skips splitting final_big_cont (6144 > 4096 rem), packs final_small (3000) -> 7096,
            # and fills remaining 1096 with partial first chunk of inter (1024 aligned? fit_prefill_chunk returns 1096)!
            prefill_reqs, _, toks = b_pack._get_classed_reqs(
                req_ids=[1, 2, 3, 4],
                no_decode=True,
                yoco_phase_select_fn=lambda _r, _d: False,
                pack_finals_on_decoder=True,
            )
        self.assertEqual([r.req_id for r in prefill_reqs[:2]], [2, 4])
        self.assertNotIn(3, [r.req_id for r in prefill_reqs])  # whole-final guard prevented partial split of req 3!
        self.assertIsNone(final_big_cont.prefill_chunk_end)
        self.assertEqual(toks, 8192)

        # Case B (F4 HRRN starvation protection):
        # Promoted overdue continuation (req 10, 8192 tok) stays ahead of ordinary packed finals (req 11, 12)!
        promoted_inter = _FakeReq(10, input_len=65536, cur_kv_len=8192)
        f1 = _FakeReq(11, input_len=2048, cur_kv_len=0)
        f2 = _FakeReq(12, input_len=2048, cur_kv_len=0)
        b_prom = _make_backend([promoted_inter, f1, f2], promoted_id=10)
        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            prefill_prom, _, toks_prom = b_prom._get_classed_reqs(
                req_ids=[10, 11, 12],
                no_decode=True,
                yoco_phase_select_fn=lambda _r, _d: False,
                pack_finals_on_decoder=True,
            )
        self.assertEqual([r.req_id for r in prefill_prom], [10])
        self.assertEqual(toks_prom, 8192)

    def test_yoco_decision_reason_counters_and_work_ratio_arm(self):
        # F7: verify decision_counts record exact veto gate for 0.89 vs 0.80 work ratio.
        b89 = YoCoPhaseBatcher(dp_size=8, max_encoder_streak=5, min_encoder_ranks=7, enc_vs_dec_work_ratio=0.89)
        self.assertFalse(
            b89.decide_from_global_stats(
                global_inter_toks=7 * 8192,
                global_final_toks=8192,
                global_inter_ranks=7,
                global_final_ranks=1,
                max_final_wait_ms=100.0,
                global_combined_toks=8 * 8192,
            )
        )
        self.assertEqual(b89.last_decision_reason, "work_ratio")
        self.assertEqual(b89.decision_counts.get("work_ratio"), 1)

        b80 = YoCoPhaseBatcher(dp_size=8, max_encoder_streak=5, min_encoder_ranks=6, enc_vs_dec_work_ratio=0.80)
        # 7/8 = 0.875 >= 0.80 -> encoder_only
        self.assertTrue(
            b80.decide_from_global_stats(
                global_inter_toks=7 * 8192,
                global_final_toks=8192,
                global_inter_ranks=7,
                global_final_ranks=1,
                max_final_wait_ms=100.0,
                global_combined_toks=8 * 8192,
            )
        )
        self.assertEqual(b80.last_decision_reason, "encoder_only")
        # 6/8 = 0.750 < 0.80 -> work_ratio veto (rejects throughput-negative 6/8)
        self.assertFalse(
            b80.decide_from_global_stats(
                global_inter_toks=6 * 8192,
                global_final_toks=2 * 8192,
                global_inter_ranks=6,
                global_final_ranks=2,
                max_final_wait_ms=100.0,
                global_combined_toks=8 * 8192,
            )
        )
        self.assertEqual(b80.last_decision_reason, "work_ratio")

    def test_overlap_prefill_skip_decoder_captured_before_handoff(self):
        # F1: Under overlap, successor forward overwriting model._last_prefill_skip_decoder after
        # notify_forward_and_wait_post_handle() must NOT corrupt the current step's tl.finish() label.
        from contextlib import nullcontext
        from lightllm.server.router.model_infer.mode_backend.dp_backend import impl as dp_impl

        for method_name in ("prefill_normal", "prefill_mtp"):
            for req_count in (1, 0):
                for initial_skip in (True, False):
                    backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
                    backend.disable_chunked_prefill = False
                    backend.extra_post_req_handle_func = None
                    backend.pd_prefill_chunked_handle_func = None
                    backend.model = SimpleNamespace(_last_prefill_skip_decoder=initial_skip)
                    recorded = []
                    backend.prefill_timelog = SimpleNamespace(
                        record_phase=lambda *_a, **_kw: None,
                        mark=lambda *_a, **_kw: None,
                        finish=lambda **kw: recorded.append(kw["skip_decoder"]),
                    )
                    backend._forward_prefill_with_fused_decoder_vote = lambda _mi, _pf: SimpleNamespace(
                        logits=SimpleNamespace(device="cpu"),
                        prompt_logics=None,
                    )
                    backend._capture_prompt_logprobs_if_needed = lambda *_a, **_kw: None
                    backend._sample_and_scatter_token = lambda **_kw: (
                        SimpleNamespace(shape=(req_count,)),
                        None,
                        None,
                        None,
                        None,
                    )
                    backend._sync_prefill_cp_replica_writes = lambda _dev: None
                    backend._pre_post_handle = lambda *_a, **_kw: []
                    backend._post_handle = lambda **_kw: None
                    backend.spec_engine = SimpleNamespace(fill_draft_model_kv_state=lambda **_kw: None)

                    def _flip_on_handoff():
                        # Simulate successor overlap thread immediately running forward and flipping the bit.
                        backend.model._last_prefill_skip_decoder = not initial_skip

                    event_pack = SimpleNamespace(
                        notify_post_handle_and_wait_pre_post_handle=lambda: None,
                        notify_forward_and_wait_post_handle=_flip_on_handoff,
                        notify_pre_post_handle=lambda: None,
                    )
                    fake_mi = SimpleNamespace(
                        b_req_idx=SimpleNamespace(device="cpu"),
                        b_mtp_index=None,
                        b_prefill_has_output_cpu=[False] * req_count,
                    )
                    fake_event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
                    fake_ctx = SimpleNamespace(
                        get_overlap_stream=lambda: None,
                        save_hybrid_state_to_cache=lambda **_kw: None,
                    )
                    with patch.object(dp_impl, "prepare_prefill_inputs", return_value=(fake_mi, [object()] * req_count)), \
                        patch.object(dp_impl, "g_infer_context", fake_ctx), \
                        patch.object(dp_impl.torch.cuda, "stream", return_value=nullcontext()), \
                        patch.object(dp_impl.torch.cuda, "Event", return_value=fake_event), \
                        patch.object(dp_impl.DPChunkedPrefillBackend, "_read_prefill_radix_stats", return_value={}):
                        getattr(backend, method_name)(event_pack=event_pack, prefill_reqs=[], timelog_ctx=object())
                    self.assertEqual(
                        recorded,
                        [initial_skip],
                        f"{method_name} req_count={req_count} initial_skip={initial_skip} corrupted by overlap handoff",
                    )

    def test_yoco_pack_finals_adaptive_planner_and_oversized_no_empty_batch_stall(self):
        # Verifier #207 item 1: whole-final packing must never leave an empty batch when
        # adaptive_planner splits a long-prefix final (512K cached + 8192 remaining -> 5376 tok)
        # or when batch_max_tokens < chunked_prefill_size.
        long_prefix_final = _FakeReq(1, input_len=512 * 1024 + 8192, cur_kv_len=512 * 1024, chunk_size=8192)

        class _FakeAdaptivePlanner:
            max_batch_tokens = 8192
            step_budget = 8192.0

            def plan_step_chunk(self, *, req_obj, remaining_tokens, remaining_budget, can_alloc_token_num, is_first_in_batch):
                # Long-prefix quadratic budget caps first-in-batch chunk at 5376 < 8192.
                toks = min(5376, remaining_tokens, req_obj.get_cur_total_len() - req_obj.cur_kv_len)
                end = req_obj.cur_kv_len + toks
                return (end, toks, toks, float(toks)), False

        backend = ModeBackend.__new__(ModeBackend)
        backend.args = SimpleNamespace(
            enable_cpu_cache=False,
            page_size=256,
            chunked_prefill_size=8192,
            run_mode="prefill",
            enable_prefill_decode_mixed=False,
        )
        backend.support_overlap = False
        backend.disable_chunked_prefill = False
        backend.batch_max_tokens = 8192
        backend.is_master_in_dp = True
        backend.host_prefix_l2 = None
        backend._timer_merge_radix_tree = lambda: None
        backend._filter_not_ready_reqs = lambda _ids: [long_prefix_final]
        backend._progressive_publish_ready_reqs = lambda *_a, **_kw: None
        backend._rematch_unstarted_prefill_reqs = lambda *_a, **_kw: 0.0
        backend.prefill_queue_strategy = SimpleNamespace(
            reorder=lambda r, **_kw: list(r),
            use_adaptive_chunk_budget=True,
            chunk_planner=_FakeAdaptivePlanner(),
        )
        backend._build_inflight_leader_index = lambda _r: None
        backend._copy_req_token_indexes_to_gpu = lambda *_a, **_kw: None

        fake_ctx = SimpleNamespace(
            infer_req_ids=[1],
            get_can_alloc_token_num=lambda: 1_000_000,
            cache_placement_controller=SimpleNamespace(set_req_cache_way=lambda _r: None),
            filter_reqs=lambda **_kw: None,
            pause_reqs=lambda *_a, **_kw: None,
            recover_paused_reqs=lambda *_a, **_kw: None,
        )

        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            prefill_reqs, _, toks = backend._get_classed_reqs(
                req_ids=[1],
                no_decode=True,
                yoco_phase_select_fn=lambda _r, _d: (False, 0.0),
                pack_finals_on_decoder=True,
            )
        self.assertEqual([r.req_id for r in prefill_reqs], [1])
        self.assertEqual(toks, 5376)
        self.assertEqual(long_prefix_final.prefill_chunk_end, 512 * 1024 + 5376)

        # Standard path fallback when batch_max_tokens < chunked_prefill_size:
        oversized_final = _FakeReq(2, input_len=6144, cur_kv_len=0, chunk_size=8192)
        backend.batch_max_tokens = 4096
        backend._filter_not_ready_reqs = lambda _ids: [oversized_final]
        backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda r, **_kw: list(r))
        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            prefill_reqs2, _, toks2 = backend._get_classed_reqs(
                req_ids=[2],
                no_decode=True,
                yoco_phase_select_fn=lambda _r, _d: (False, 0.0),
                pack_finals_on_decoder=True,
            )
        self.assertEqual([r.req_id for r in prefill_reqs2], [2])
        self.assertEqual(toks2, 4096)

    def test_yoco_pack_finals_bounds_consecutive_queue_head_bypass(self):
        # Verifier #207 item 2: under HRRN_MAX_WAIT_S=0 / FCFS (_last_promoted_req_id=None),
        # continuous short finals may bypass the leading non-final req at most max_bypass (3) times.
        leading_inter = _FakeReq(100, input_len=65536, cur_kv_len=0)
        backend = ModeBackend.__new__(ModeBackend)
        backend.args = SimpleNamespace(
            enable_cpu_cache=False,
            page_size=256,
            chunked_prefill_size=8192,
            run_mode="prefill",
            enable_prefill_decode_mixed=False,
        )
        backend.support_overlap = False
        backend.disable_chunked_prefill = False
        backend.batch_max_tokens = 8192
        backend.is_master_in_dp = True
        backend.host_prefix_l2 = None
        backend._timer_merge_radix_tree = lambda: None
        backend._progressive_publish_ready_reqs = lambda *_a, **_kw: None
        backend._rematch_unstarted_prefill_reqs = lambda *_a, **_kw: 0.0
        backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda r, **_kw: list(r))
        backend._build_inflight_leader_index = lambda _r: None
        backend._copy_req_token_indexes_to_gpu = lambda *_a, **_kw: None

        fake_ctx = SimpleNamespace(
            infer_req_ids=[100, 101, 102],
            get_can_alloc_token_num=lambda: 1_000_000,
            cache_placement_controller=SimpleNamespace(set_req_cache_way=lambda _r: None),
            filter_reqs=lambda **_kw: None,
            pause_reqs=lambda *_a, **_kw: None,
            recover_paused_reqs=lambda *_a, **_kw: None,
        )

        admitted_per_round = []
        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            for step in range(4):
                fa = _FakeReq(200 + 2 * step, input_len=4096, cur_kv_len=0)
                fb = _FakeReq(201 + 2 * step, input_len=4096, cur_kv_len=0)
                backend._filter_not_ready_reqs = lambda _ids, _a=fa, _b=fb: [leading_inter, _a, _b]
                prefill_reqs, _, _ = backend._get_classed_reqs(
                    req_ids=[100, fa.req_id, fb.req_id],
                    no_decode=True,
                    yoco_phase_select_fn=lambda _r, _d: (False, 0.0),
                    pack_finals_on_decoder=True,
                )
                admitted_per_round.append([r.req_id for r in prefill_reqs])

        # Rounds 0, 1, 2 pack the two 4096-tok finals; round 3 preserves leading_inter (100)!
        self.assertEqual(admitted_per_round[0], [200, 201])
        self.assertEqual(admitted_per_round[1], [202, 203])
        self.assertEqual(admitted_per_round[2], [204, 205])
        self.assertEqual(admitted_per_round[3], [100])

    def test_yoco_prepare_ms_retains_local_scan_and_subtracts_only_barrier_ms(self):
        # Verifier #207 item 3: prepare_ms must include local summarize_local_ready_reqs scan time
        # and subtract ONLY the collective barrier_ms reported by yoco_phase_select_fn.
        import time

        req = _FakeReq(1, input_len=4096, cur_kv_len=0)
        recorded_phases = []
        backend = ModeBackend.__new__(ModeBackend)
        backend.args = SimpleNamespace(
            enable_cpu_cache=False,
            page_size=256,
            chunked_prefill_size=8192,
            run_mode="prefill",
            enable_prefill_decode_mixed=False,
        )
        backend.support_overlap = False
        backend.disable_chunked_prefill = False
        backend.batch_max_tokens = 8192
        backend.is_master_in_dp = True
        backend.host_prefix_l2 = None
        backend.prefill_timelog = SimpleNamespace(
            record_phase=lambda name, val: recorded_phases.append((name, val)),
            record_s1=lambda **_kw: None,
        )
        backend._timer_merge_radix_tree = lambda: None
        backend._filter_not_ready_reqs = lambda _ids: [req]
        backend._progressive_publish_ready_reqs = lambda *_a, **_kw: None
        backend._rematch_unstarted_prefill_reqs = lambda *_a, **_kw: 0.0
        backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda r, **_kw: list(r))
        backend._build_inflight_leader_index = lambda _r: None
        backend._copy_req_token_indexes_to_gpu = lambda *_a, **_kw: None

        fake_ctx = SimpleNamespace(
            infer_req_ids=[1],
            get_can_alloc_token_num=lambda: 1_000_000,
            cache_placement_controller=SimpleNamespace(set_req_cache_way=lambda _r: None),
            filter_reqs=lambda **_kw: None,
            pause_reqs=lambda *_a, **_kw: None,
            recover_paused_reqs=lambda *_a, **_kw: None,
        )

        def fake_vote(_reqs, _defs):
            time.sleep(0.015)  # 15ms local scan work
            return False, 2.0  # 2ms collective barrier only

        with patch.object(base_backend_module, "g_infer_context", fake_ctx):
            backend._get_classed_reqs(req_ids=[1], no_decode=True, yoco_phase_select_fn=fake_vote)

        prep_vals = [val for name, val in recorded_phases if name == "prepare_ms"]
        self.assertEqual(len(prep_vals), 1)
        # Must retain the ~15ms local scan (minus only 2ms barrier -> >= 10ms).
        self.assertGreaterEqual(prep_vals[0], 10.0)

    def test_yoco_empty_decision_reason_distinct_from_no_inter(self):
        # Verifier #207 item 4: globally empty tick records "empty", final-only records "no_inter".
        b = YoCoPhaseBatcher(dp_size=8, max_encoder_streak=3, min_encoder_ranks=7)
        self.assertFalse(
            b.decide_from_global_stats(
                global_inter_toks=0,
                global_final_toks=0,
                global_inter_ranks=0,
                global_final_ranks=0,
                max_final_wait_ms=0.0,
            )
        )
        self.assertEqual(b.last_decision_reason, "empty")
        self.assertEqual(b.decision_counts.get("empty"), 1)
        self.assertEqual(b.decision_counts.get("no_inter", 0), 0)

        self.assertFalse(
            b.decide_from_global_stats(
                global_inter_toks=0,
                global_final_toks=4096,
                global_inter_ranks=0,
                global_final_ranks=1,
                max_final_wait_ms=0.0,
            )
        )
        self.assertEqual(b.last_decision_reason, "no_inter")
        self.assertEqual(b.decision_counts.get("no_inter"), 1)


if __name__ == "__main__":
    unittest.main()
