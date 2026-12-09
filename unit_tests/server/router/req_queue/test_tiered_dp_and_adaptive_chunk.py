"""CPU-runnable unittest suite for DpTieredCacheAwareBalancer, AdaptiveChunkBudgetPlanner, and adaptive_hrrn."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs import FinishStatus
from lightllm.server.router.batch import Batch
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy import create_prefill_queue_strategy
from lightllm.server.router.req_queue.adaptive_chunk import (
    SM90_FLASHMLA_MAX_SAFE_Q_ROWS,
    AdaptiveChunkBudgetPlanner,
    AdaptiveChunkConfig,
)
from lightllm.server.router.req_queue.dp_balancer import get_dp_balancer
from lightllm.server.router.req_queue.dp_balancer.dualpath import (
    DpDualPathBalancer,
    DpTieredCacheAwareBalancer,
)


def _make_req(req_id, input_len, dp=-1, cur_kv=0, prompt=None, disable_cache=False):
    arr = prompt if prompt is not None else np.arange(max(1, min(input_len, 2048)), dtype=np.int64)
    return SimpleNamespace(
        request_id=req_id,
        input_len=input_len,
        shm_cur_kv_len=cur_kv,
        shm_prompt_ids=arr,
        sample_params=SimpleNamespace(suggested_dp_index=dp, disable_prompt_cache=disable_cache),
        get_prompt_ids_numpy=lambda: arr,
    )


def _make_queues(dp_size: int, running_max_req_size: int = 64, max_total_tokens: int = 2_000_000):
    queues = []
    for _ in range(dp_size):
        waiting = []
        queues.append(
            SimpleNamespace(
                waiting_req_list=waiting,
                running_max_req_size=running_max_req_size,
                max_total_tokens=max_total_tokens,
                extend=waiting.extend,
            )
        )
    return queues


class TestTieredDPAndAdaptiveChunk(unittest.TestCase):
    def setUp(self):
        self._orig_env = {
            k: os.environ.get(k)
            for k in (
                "LIGHTLLM_ADAPTIVE_CHUNK_BUDGET_TOKENS",
                "LIGHTLLM_ADAPTIVE_CHUNK_QUAD_PER_100K",
                "LIGHTLLM_ADAPTIVE_CHUNK_MIN_TOKENS",
                "LIGHTLLM_ADAPTIVE_CHUNK_MAX_SAFE_ROWS",
                "LIGHTLLM_HRRN_BASE_CREDIT_TOKENS",
                "LIGHTLLM_HRRN_MAX_WAIT_S",
                "LIGHTLLM_DP_CACHE_AWARE_CACHE_THRESHOLD",
                "LIGHTLLM_DP_CACHE_AWARE_REL_THRESHOLD",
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

    def test_cli_defaults_and_opt_in_factories(self):
        parser = make_argument_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.dp_balancer, "bs_balancer")
        self.assertEqual(default_args.prefill_queue_strategy, "auto")

        args_tiered = parser.parse_args(["--dp_balancer", "tiered_cache_aware", "--run_mode", "prefill"])
        bal = get_dp_balancer(args_tiered, 8, _make_queues(8))
        self.assertIsInstance(bal, DpTieredCacheAwareBalancer)
        self.assertEqual(bal.short_reserved_ranks, frozenset({0}))

        args_disabled_cache = parser.parse_args(
            ["--dp_balancer", "tiered_cache_aware", "--run_mode", "prefill", "--disable_dynamic_prompt_cache"]
        )
        with self.assertRaises(ValueError):
            get_dp_balancer(args_disabled_cache, 8, _make_queues(8))

        # Decode mode allows tiered_cache_aware even without dynamic prompt cache (delegates to DpDualPathBalancer).
        args_dec = parser.parse_args(
            ["--dp_balancer", "tiered_cache_aware", "--run_mode", "decode", "--disable_dynamic_prompt_cache"]
        )
        dec_bal = get_dp_balancer(args_dec, 8, _make_queues(8))
        self.assertIsInstance(dec_bal, DpTieredCacheAwareBalancer)

    def test_tiered_dp_protects_fast_lane_and_delegates_decode(self):
        queues = _make_queues(8)
        bal = DpTieredCacheAwareBalancer(8, queues, run_mode="prefill")
        # Give non-reserved ranks 1..7 moderate load while rank 0 (reserved fast lane) is idle.
        for dp in range(1, 8):
            queues[dp].waiting_req_list.append(_make_req(f"bg_{dp}", 10_000, dp=dp))

        cold_long = _make_req("long", 256_000)
        bal.assign_reqs_to_dp(None, [[cold_long]])
        self.assertNotIn(cold_long.sample_params.suggested_dp_index, bal.short_reserved_ranks)

        # Short request routes preferentially to clean fast lane rank 0.
        short_req = _make_req("short", 2_000)
        bal.assign_reqs_to_dp(None, [[short_req]])
        self.assertEqual(short_req.sample_params.suggested_dp_index, 0)

        # Decode delegation routes long request to low-KV rank and short request to high-KV rank.
        dec_queues = _make_queues(2, running_max_req_size=32, max_total_tokens=2_000_000)
        dec_bal = DpTieredCacheAwareBalancer(2, dec_queues, run_mode="decode")
        running = [
            _make_req("d0", 300_000, dp=0, cur_kv=300_000),
            _make_req("d1", 10_000, dp=1, cur_kv=10_000),
        ]
        batch = Batch(1, running, dp_size_in_node=2)
        long_dec = _make_req("long_dec", 200_000)
        dec_bal.assign_reqs_to_dp(batch, [[long_dec]])
        self.assertEqual(long_dec.sample_params.suggested_dp_index, 1)

    def test_adaptive_chunk_planner_quadratic_shrink_and_sm90_cap(self):
        # Hard cap at SM90_FLASHMLA_MAX_SAFE_Q_ROWS (11,520) even if batch_max_tokens=16384.
        # Default sparse V4.1 calibration is quad_cost_per_100k=0.10 (c=500K -> ~1.5x -> ~5376).
        planner = AdaptiveChunkBudgetPlanner(chunked_prefill_size=8192, batch_max_tokens=16384, page_size=256)
        self.assertEqual(planner.max_batch_tokens, SM90_FLASHMLA_MAX_SAFE_Q_ROWS)
        self.assertEqual(planner.max_chunk_tokens, 8192)
        self.assertAlmostEqual(planner.config.quad_cost_per_100k, 0.10)

        q_c0 = planner.solve_max_q(prefix_len=0, remaining_budget=planner.step_budget, max_q=8192)
        q_c500k = planner.solve_max_q(prefix_len=500_000, remaining_budget=planner.step_budget, max_q=8192)
        self.assertEqual(q_c0, 8192)
        self.assertEqual(q_c500k % 256, 0)
        self.assertGreaterEqual(q_c500k, 4608)
        self.assertLessEqual(q_c500k, 5888)
        self.assertLessEqual(planner.chunk_cost(q_c500k, 500_000), planner.step_budget + 1e-6)

        # Explicit 0.40 config still shrinks c=500K (~3x cost) to ~2560 (256-aligned).
        planner_040 = AdaptiveChunkBudgetPlanner(
            chunked_prefill_size=8192,
            batch_max_tokens=16384,
            page_size=256,
            config=AdaptiveChunkConfig(quad_cost_per_100k=0.40),
        )
        q_c500k_040 = planner_040.solve_max_q(prefix_len=500_000, remaining_budget=planner_040.step_budget, max_q=8192)
        self.assertEqual(q_c500k_040 % 256, 0)
        self.assertGreaterEqual(q_c500k_040, 2048)
        self.assertLessEqual(q_c500k_040, 3072)

        # Forward progress guaranteed even on extreme 960K prompt with tiny budget.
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

    def test_adaptive_hrrn_inherits_hrrn_env_and_composes_with_base_backend(self):
        os.environ["LIGHTLLM_HRRN_BASE_CREDIT_TOKENS"] = "32768"
        os.environ["LIGHTLLM_HRRN_MAX_WAIT_S"] = "18"
        args = make_argument_parser().parse_args(
            ["--prefill_queue_strategy", "adaptive_hrrn", "--chunked_prefill_size", "8192", "--batch_max_tokens", "8192"]
        )
        backend = ModeBackend.__new__(ModeBackend)
        backend.args = args
        backend.batch_max_tokens = 8192
        backend.disable_chunked_prefill = False
        backend.processed_prefill_tokens = 0
        backend.support_overlap = False
        backend.is_deepseek_v4 = True
        backend._timer_merge_radix_tree = lambda: None
        backend._copy_req_token_indexes_to_gpu = lambda reqs: None
        backend._report_prefill_first_last_chunk = lambda req_obj: None
        backend.is_master_in_dp = True
        backend._timer_merge_radix_tree = lambda: None
        backend._alloc_req_kv_mem = MagicMock()

        strategy = create_prefill_queue_strategy(backend)
        self.assertTrue(getattr(strategy, "use_adaptive_chunk_budget", False))
        self.assertEqual(strategy.base_credit_tokens, 32768.0)
        self.assertEqual(strategy.max_wait_s, 18.0)
        backend.prefill_queue_strategy = strategy

        def _make_infer_req(req_id: int, input_len: int, cur_kv_len: int):
            req = SimpleNamespace(
                req_id=req_id,
                req_idx=req_id,
                filter_mark=False,
                infer_aborted=False,
                finish_status=FinishStatus(),
                wait_pause=False,
                paused=False,
                cur_kv_len=cur_kv_len,
                prefill_chunk_end=None,
                pd_resume_processed_tokens=None,
                shm_req=SimpleNamespace(
                    input_len=input_len,
                    sample_params=SimpleNamespace(infer_high_priority=0),
                ),
                is_slave_req=lambda: False,
                alloc_kv_mem=lambda alloc_num: None,
                get_cur_total_len=lambda: input_len,
                get_prefill_input_start=lambda _l: cur_kv_len,
                get_chuncked_input_token_len=lambda: min(input_len, cur_kv_len + 8192),
                prefill_need_token_num=lambda is_chuncked_prefill=True: (
                    min(8192, input_len - cur_kv_len),
                    min(8192, input_len - cur_kv_len),
                ),
                fit_prefill_chunk=lambda q_lim, can_alloc: (
                    (cur_kv_len + q_lim, q_lim, q_lim) if q_lim <= can_alloc else None
                ),
            )
            return req

        # 1 long continuation req (500K cached) + 1 short req (2K uncached) ->
        # adaptive_hrrn shrinks long continuation (~2560) and packs short req in the same step!
        long_req = _make_infer_req(1, input_len=600_000, cur_kv_len=500_000)
        short_req = _make_infer_req(2, input_len=2048, cur_kv_len=0)
        backend._filter_not_ready_reqs = lambda _ids: [long_req, short_req]

        from lightllm.server.router.model_infer.infer_batch import g_infer_context
        from unittest.mock import patch

        with patch.object(g_infer_context, "get_can_alloc_token_num", return_value=100_000), patch.object(
            g_infer_context, "filter_reqs"
        ), patch.object(g_infer_context, "pause_reqs"), patch.object(
            g_infer_context, "cache_placement_controller", SimpleNamespace(set_req_cache_way=lambda _r: None)
        ):
            prefill_reqs, decode_reqs, prefill_tokens = backend._get_classed_reqs(
                req_ids=[1, 2],
                no_decode=True,
                strict_prefill=True,
            )
        self.assertEqual(decode_reqs, [])
        self.assertEqual([r.req_id for r in prefill_reqs], [2, 1])  # HRRN puts short_req first!
        self.assertLess(prefill_tokens, 8192)
        self.assertIsNotNone(long_req.prefill_chunk_end)  # long_req shrunk cleanly by quadratic budget!
        self.assertIsNone(short_req.prefill_chunk_end)  # short_req ran completely!

    def test_tiered_dp_reads_env_thresholds_and_persists_uncached_load(self):
        os.environ["LIGHTLLM_DP_CACHE_AWARE_CACHE_THRESHOLD"] = "0.25"
        os.environ["LIGHTLLM_DP_CACHE_AWARE_REL_THRESHOLD"] = "2.5"
        queues = _make_queues(4)
        bal = DpTieredCacheAwareBalancer(4, queues, run_mode="prefill")
        self.assertEqual(bal.tiered_config.cache_threshold, 0.25)
        self.assertEqual(bal.tiered_config.balance_rel_threshold, 2.5)

        # Warm rank 2 with a 200K prompt; then send an identical 200K cached prompt (~16K effective load).
        prompt = np.arange(200_000, dtype=np.int64)
        hashes = bal.prefix_cache.hash_prefixes(prompt)
        bal.prefix_cache.insert(hashes, 2)

        cached_req = _make_req("cached_200k", 200_000, prompt=prompt)
        bal.assign_reqs_to_dp(None, [[cached_req]])
        self.assertEqual(cached_req.sample_params.suggested_dp_index, 2)
        # Persisted effective uncached load must be ~16K (8% floor), NOT raw 200K!
        self.assertLessEqual(cached_req._dp_cache_aware_est_uncached, 20_000)

        # On the next call, waiting cached_200k on rank 2 must NOT mark rank 2 as having a long_req!
        # Put raw cold long reqs on ranks 0, 1, 3 so rank 2 (with only cached 16K work) is cleanest.
        queues[0].waiting_req_list.append(_make_req("cold0", 200_000, dp=0))
        queues[1].waiting_req_list.append(_make_req("cold1", 200_000, dp=1))
        queues[3].waiting_req_list.append(_make_req("cold3", 200_000, dp=3))
        short_req = _make_req("short", 2_000)
        bal.assign_reqs_to_dp(None, [[short_req]])
        self.assertEqual(short_req.sample_params.suggested_dp_index, 2)

    def test_adaptive_chunk_reports_kv_exhausted_when_first_req_exceeds_remaining_and_kv_full(self):
        planner = AdaptiveChunkBudgetPlanner(chunked_prefill_size=8192, batch_max_tokens=8192, page_size=256)
        fake_req = SimpleNamespace(
            cur_kv_len=0,
            prefill_need_token_num=lambda is_chuncked_prefill=True: (8192, 8192),
            fit_prefill_chunk=lambda q_lim, can_alloc: None,
        )
        plan, kv_exh = planner.plan_step_chunk(
            req_obj=fake_req,
            remaining_tokens=4096,  # full_token_num (8192) > remaining_tokens (4096)
            remaining_budget=planner.step_budget,
            can_alloc_token_num=128,  # < page_size (KV exhausted!)
            is_first_in_batch=True,
        )
        self.assertIsNone(plan)
        self.assertTrue(kv_exh)

    def test_tiered_dp_cold_fills_next_step_and_opt_in_idle_short_borrow(self):
        # 1. Cold arrival prefers under-filled non-reserved rank (rank 3 has 2000 < 8192)
        #    over saturated ranks (ranks 1,2 have 10_000 >= 8192).
        queues = _make_queues(4)
        bal = DpTieredCacheAwareBalancer(4, queues, run_mode="prefill")
        queues[0].waiting_req_list.append(_make_req("s0", 2_000, dp=0))
        queues[1].waiting_req_list.append(_make_req("l1", 10_000, dp=1))
        queues[2].waiting_req_list.append(_make_req("l2", 10_000, dp=2))
        queues[3].waiting_req_list.append(_make_req("p3", 2_000, dp=3))
        cold_med = _make_req("cold_med", 40_000)
        bal.assign_reqs_to_dp(None, [[cold_med]])
        self.assertEqual(cold_med.sample_params.suggested_dp_index, 3)

        # 2. Opt-in LIGHTLLM_DP_TIERED_IDLE_SHORT_BORROW=1 lets idle rank 0 borrow cold long
        #    work when non-reserved ranks are saturated AND no short request is waiting.
        os.environ["LIGHTLLM_DP_TIERED_IDLE_SHORT_BORROW"] = "1"
        try:
            q_borrow = _make_queues(4)
            bal_b = DpTieredCacheAwareBalancer(4, q_borrow, run_mode="prefill")
            self.assertTrue(bal_b.tiered_config.allow_idle_short_lane_borrow)
            for dp in (1, 2, 3):
                q_borrow[dp].waiting_req_list.append(_make_req(f"sat_{dp}", 16_000, dp=dp))

            # If a short request is also waiting in the same arrival batch, rank 0 stays protected!
            long_a = _make_req("long_a", 128_000)
            short_b = _make_req("short_b", 2_000)
            bal_b.assign_reqs_to_dp(None, [[long_a], [short_b]])
            self.assertNotEqual(long_a.sample_params.suggested_dp_index, 0)
            self.assertEqual(short_b.sample_params.suggested_dp_index, 0)

            # With rank 0 idle and NO short request waiting, rank 0 borrows the cold long request!
            q_borrow[0].waiting_req_list.clear()
            long_c = _make_req("long_c", 128_000)
            bal_b.assign_reqs_to_dp(None, [[long_c]])
            self.assertEqual(long_c.sample_params.suggested_dp_index, 0)
        finally:
            os.environ.pop("LIGHTLLM_DP_TIERED_IDLE_SHORT_BORROW", None)

    def test_step927_b128_moe_psum_and_fused_activation_gating(self):
        import torch
        from unittest.mock import patch
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import deepgemm as dg_mod

        all_tokens = 256
        local_e, hidden, inter, blk = 2, 256, 256, 128
        recv_x = (
            torch.zeros((all_tokens, hidden), dtype=torch.float8_e4m3fn),
            torch.ones((all_tokens, hidden // blk), dtype=torch.float32),
        )
        recv_w = torch.ones((all_tokens,), dtype=torch.float32)
        recv_meta = torch.zeros((4, 8), dtype=torch.int32)
        w1 = torch.zeros((local_e, 2 * inter, hidden), dtype=torch.float8_e4m3fn)
        w1_s = torch.ones((local_e, (2 * inter) // blk, hidden // blk), dtype=torch.float32)
        w2 = torch.zeros((local_e, hidden, inter), dtype=torch.float8_e4m3fn)
        w2_s = torch.ones((local_e, hidden // blk, inter // blk), dtype=torch.float32)
        unaligned = torch.tensor([100, 100], dtype=torch.int32)
        expert_ends = torch.tensor([100, 228], dtype=torch.int32)

        gemm_calls = []
        fused_calls = []

        def _fake_gemm(inp, w, out, m_idx, use_psum_layout=False, expected_m_for_psum_layout=None):
            gemm_calls.append((use_psum_layout, expected_m_for_psum_layout, out.shape[0]))
            out.zero_()

        def _fake_fused(input, group_size, dtype, limit=None, alpha=None, use_ue8m0_scales=True, **kw):
            fused_calls.append((alpha, limit, group_size))
            return (
                torch.zeros((input.shape[0], inter), dtype=dtype),
                torch.ones((input.shape[0], inter // group_size), dtype=torch.float32),
            )

        with (
            patch.object(dg_mod, "is_sm90_gpu", return_value=True),
            patch.object(dg_mod, "is_hopper", return_value=True),
            patch.object(dg_mod, "get_mk_alignment_for_contiguous_layout", return_value=128),
            patch.object(dg_mod, "ep_build_m_indices", side_effect=AssertionError("should skip m_indices in psum")),
            patch.object(dg_mod, "ep_zero_padding"),
            patch.object(dg_mod, "ep_gather_chunk"),
            patch.object(dg_mod, "ep_compact_metadata"),
            patch.object(dg_mod, "deepgemm_grouped_fp8_nt_contiguous", side_effect=_fake_gemm),
            patch.object(dg_mod, "silu_and_mul_quant_fp8", side_effect=_fake_fused),
            patch.object(dg_mod, "silu_and_mul_fwd", side_effect=AssertionError("should use fused silu+quant")),
            patch.object(dg_mod.deep_gemm, "m_grouped_gemm_fp8_fp8_bf16_nt_contiguous", object(), create=True),
        ):
            dg_mod.chunked_expanded_moe_forward(
                num_recv_tokens_per_expert_list=[128, 128],
                num_unaligned_recv_tokens_per_expert=unaligned,
                recv_x=recv_x,
                recv_topk_weights=recv_w,
                recv_src_metadata=recv_meta,
                w1=w1,
                w1_scale=w1_s,
                w2=w2,
                w2_scale=w2_s,
                block_size_k=blk,
                hidden_dtype=torch.bfloat16,
                alpha=1.0,
                limit=10.0,
                clamp_up_add_one=False,
                expert_ends=expert_ends,
                use_ue8m0_scales=True,
            )

        self.assertEqual(len(gemm_calls), 2)
        self.assertTrue(all(c[0] is True and c[1] == 128 and c[2] == 256 for c in gemm_calls))
        self.assertEqual(fused_calls, [(1.0, 10.0, 128)])


if __name__ == "__main__":
    unittest.main()
