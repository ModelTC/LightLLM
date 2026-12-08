import gc
import logging
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from lightllm.server.detokenization.decode_req import DecodeReq, LIGHTLLM_DECODE_PREFIX_LENGTH
from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import DSparkPlanner


class _TrackingArray:
    """Tracks any slicing of shm_prompt_ids.arr to verify DecodeReq.__init__ does zero prompt copies."""

    def __init__(self, data: np.ndarray):
        self._data = data
        self.slices = []

    def __getitem__(self, item):
        self.slices.append(item)
        return self._data[item]


class TestDecodeTailOptimizations(unittest.TestCase):
    def test_decode_req_avoids_full_prompt_copy_on_init(self):
        prompt_len = 128_000
        arr = np.arange(prompt_len + 4, dtype=np.int64)
        tracked = _TrackingArray(arr)
        req = SimpleNamespace(
            request_id=7,
            group_req_id=7,
            input_len=prompt_len,
            shm_prompt_ids=SimpleNamespace(arr=tracked),
            candetoken_out_len=2,
            out_tokens_queue=SimpleNamespace(is_full=lambda: False),
            finish_status=SimpleNamespace(is_finished=lambda: False),
            finish_token_index=-1,
        )

        decode_req = DecodeReq(req)
        self.assertEqual(tracked.slices, [])
        self.assertEqual(decode_req.input_len, prompt_len)
        self.assertEqual(decode_req.prefix_offset, prompt_len - LIGHTLLM_DECODE_PREFIX_LENGTH)
        self.assertEqual(decode_req.read_offset, prompt_len)

        tok, idx = decode_req.get_next_token_id_and_index()
        self.assertEqual(int(tok), prompt_len)
        self.assertEqual(idx, prompt_len)
        decode_req.output_ids.append(int(tok))

        prefix_tokens, read_tokens = decode_req.get_decode_tokens()
        self.assertEqual(len(prefix_tokens), LIGHTLLM_DECODE_PREFIX_LENGTH)
        self.assertEqual(len(read_tokens), LIGHTLLM_DECODE_PREFIX_LENGTH + 1)
        self.assertEqual(read_tokens[-1], prompt_len)

        # Lazy property still works for callers/tests inspecting decode_req.prompt_ids.
        self.assertEqual(len(decode_req.prompt_ids), prompt_len)

    def test_dspark_planner_skips_dead_second_width_calculation(self):
        from collections import deque
        from lightllm.server.router.model_infer.mtp_speculative.planner.base import _InferCostMsTable

        planner = DSparkPlanner.__new__(DSparkPlanner)
        planner.max_draft_step = 5
        planner.block_size = 5
        planner.target_infer_costs = _InferCostMsTable()
        planner.target_infer_costs.update(batch_size=32, infer_cost_ms=20.0)
        planner.target_infer_costs.update(batch_size=64, infer_cost_ms=25.0)
        planner.draft_infer_costs = _InferCostMsTable()
        planner.kv_commit_infer_costs = _InferCostMsTable()
        planner._pending_survival_scores = deque(maxlen=2)
        planner._latest_survival_scores = None
        planner._pending_verify_batch_sizes = deque(maxlen=2)
        planner.dp_sync_algorithm = "disable"
        planner.enable_adaptive_cost = False
        planner.backend = SimpleNamespace(model=SimpleNamespace(graph=None), dp_size=8)

        probs = np.full((16, 5), 0.85, dtype=np.float32)
        with mock.patch.object(
            planner,
            "_select_dynamic_batch_size_from_survival_scores",
            side_effect=AssertionError("dead second width calculation must not run"),
        ):
            planner._update_confidence_probs(probs, req_num=16)

        self.assertEqual(len(planner._pending_survival_scores), 1)
        self.assertIsNotNone(planner._latest_survival_scores)
        self.assertEqual(planner._latest_survival_scores[0], 16)
        self.assertEqual(planner._latest_survival_scores[1].shape, (80,))

        # Queued planner still produces valid dynamic batch size using _latest_survival_scores.
        plan = planner.plan_next_queued(decode_reqs=[object()] * 16, origin_batch_size=96)
        self.assertGreaterEqual(plan.dynamic_batch_size, 16)
        self.assertLessEqual(plan.dynamic_batch_size, 96)

    def test_configure_decode_gc_freeze_and_gen2_callback(self):
        from lightllm.server.router.model_infer.mode_backend.dp_backend.impl import DPChunkedPrefillBackend
        from lightllm.utils import gc_utils

        backend = DPChunkedPrefillBackend.__new__(DPChunkedPrefillBackend)
        backend.logger = logging.getLogger("test_decode_gc")
        backend.global_rank = 0
        orig_callbacks = list(gc.callbacks)
        orig_installed = gc_utils._GC_PAUSE_LOGGER_INSTALLED
        gc_utils._GC_PAUSE_LOGGER_INSTALLED = False
        try:
            with (
                mock.patch.dict(
                    "os.environ",
                    {"LIGHTLLM_DISABLE_GC_FREEZE": "0", "LIGHTLLM_D_DECODE_TIMELOG_EVERY": "128"},
                    clear=False,
                ),
                mock.patch.object(gc, "collect") as mock_collect,
                mock.patch.object(gc, "freeze") as mock_freeze,
            ):
                backend._configure_decode_gc()
                self.assertEqual(mock_collect.call_args_list, [mock.call(0), mock.call(1), mock.call(2)])
                mock_freeze.assert_called_once_with()
                self.assertTrue(getattr(backend, "_decode_gc_cb_installed", False))
                self.assertEqual(len(gc.callbacks), len(orig_callbacks) + 1)
        finally:
            gc.callbacks[:] = orig_callbacks
            gc_utils._GC_PAUSE_LOGGER_INSTALLED = orig_installed

    def test_pd_decode_defers_first_gen_token_until_all_kv_tasks_complete(self):
        import torch
        from lightllm.server.router.model_infer.infer_batch import g_infer_context
        from lightllm.server.router.model_infer.mode_backend import base_backend as bb

        handled = []

        class _FakeUpdatePack:
            def __init__(self, req_obj, output_len):
                self.req_obj = req_obj
                self.output_len = output_len

            def handle(self, **kwargs):
                handled.append((self.req_obj.req_idx, self.output_len, kwargs["next_token_id"]))

        req_ok = SimpleNamespace(
            req_idx=0,
            cur_output_len=0,
            pd_task_num=3,
            pd_task_success_num=0,
            pd_task_failed_num=0,
        )
        req_fail = SimpleNamespace(
            req_idx=1,
            cur_output_len=0,
            pd_task_num=2,
            pd_task_success_num=0,
            pd_task_failed_num=0,
        )
        req_legacy_mock = SimpleNamespace(
            req_idx=2,
            cur_output_len=0,
            pd_task_success_num=0,
        )
        next_toks = torch.zeros((3, 6), dtype=torch.int64)
        pending_cmds = []
        backend = SimpleNamespace(
            shm_pd_trans_io_buffer=SimpleNamespace(read_obj=lambda: list(pending_cmds), sub_state=lambda: None),
            is_pd_decode_mode=True,
            model=SimpleNamespace(
                req_manager=SimpleNamespace(
                    req_sampling_params_manager=SimpleNamespace(req_to_next_token_ids=next_toks)
                )
            ),
            eos_id=[1],
            is_master_in_dp=True,
        )

        with (
            mock.patch.object(g_infer_context, "requests_mapping", {10: req_ok, 11: req_fail, 12: req_legacy_mock}),
            mock.patch.object(bb, "InferReqUpdatePack", _FakeUpdatePack),
        ):
            # 1) att_state (with first_gen_token_id) arrives BEFORE the 2 KV pages -> must NOT publish yet.
            pending_cmds[:] = [
                SimpleNamespace(request_id=10, has_error=False, first_gen_token_id=42, first_gen_token_logprob=-0.5),
                SimpleNamespace(request_id=10, has_error=False, first_gen_token_id=None, first_gen_token_logprob=None),
            ]
            bb.ModeBackend._read_pd_trans_io_buffer_and_update_req_status(backend)
            self.assertEqual(req_ok.cur_output_len, 0)
            self.assertEqual(handled, [])

            # 2) Final KV page arrives -> now publishes Token #1 cleanly.
            pending_cmds[:] = [
                SimpleNamespace(request_id=10, has_error=False, first_gen_token_id=None, first_gen_token_logprob=None),
            ]
            bb.ModeBackend._read_pd_trans_io_buffer_and_update_req_status(backend)
            self.assertEqual(req_ok.cur_output_len, 1)
            self.assertEqual(int(next_toks[0, 0].item()), 42)
            self.assertEqual(handled, [(0, 1, 42)])

            # 3) att_state arrives first, then KV page fails -> Token #1 must NEVER be published.
            pending_cmds[:] = [
                SimpleNamespace(request_id=11, has_error=False, first_gen_token_id=99, first_gen_token_logprob=-0.2),
                SimpleNamespace(request_id=11, has_error=True, first_gen_token_id=None, first_gen_token_logprob=None),
            ]
            bb.ModeBackend._read_pd_trans_io_buffer_and_update_req_status(backend)
            self.assertEqual(req_fail.cur_output_len, 0)
            self.assertEqual(handled, [(0, 1, 42)])

            # 4) Legacy mock without pd_task_num still publishes immediately.
            pending_cmds[:] = [
                SimpleNamespace(request_id=12, has_error=False, first_gen_token_id=77, first_gen_token_logprob=-0.1),
            ]
            bb.ModeBackend._read_pd_trans_io_buffer_and_update_req_status(backend)
            self.assertEqual(req_legacy_mock.cur_output_len, 1)
            self.assertEqual(handled[-1], (2, 1, 77))


if __name__ == "__main__":
    unittest.main()
