import copy
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from lightllm.server.router.model_infer.mtp_speculative.planner.base import SpecDecodePlan
from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import DSparkPlanner


class _DummyAsyncMask:
    def __init__(self, values):
        self.tensor = torch.tensor(values, dtype=torch.int32)
        self.waited = 0

    def wait(self):
        self.waited += 1


class _DummyFinishStatus:
    def __init__(self, finished=False):
        self._finished = finished

    def is_finished(self):
        return self._finished


class _DummyReq:
    def __init__(self, req_idx, mtp_step=3, finished=False, aborted=False, cur_kv_len=128):
        self.req_idx = req_idx
        self.mtp_step = mtp_step
        self.infer_aborted = aborted
        self.finish_status = _DummyFinishStatus(finished)
        self.stop_sequences = []
        self.cur_kv_len = cur_kv_len
        self.multimodal_params = {"req": req_idx, "images": [], "audios": []}

    def _kv_cache_alloc_need(self, kv_end):
        return max(0, kv_end - self.cur_kv_len)


def _import_dp_impl():
    import importlib.machinery
    import sys
    import types

    # Allow CPU-only unit test environments without optional audio dependency.
    if "librosa" not in sys.modules:
        mod = types.ModuleType("librosa")
        mod.__spec__ = importlib.machinery.ModuleSpec("librosa", None)
        sys.modules["librosa"] = mod
    from lightllm.server.router.model_infer.mode_backend.dp_backend import impl

    return impl


class TestDSparkDynamicQueue(unittest.TestCase):
    def test_planner_peek_matches_plan_without_mutating_queue(self):
        import numpy as np
        from collections import deque

        planner = DSparkPlanner.__new__(DSparkPlanner)
        planner.max_draft_step = 5
        planner._pending_verify_batch_sizes = deque(maxlen=2)
        planner._pending_survival_scores = deque(maxlen=2)
        planner._latest_survival_scores = None
        planner.dp_sync_algorithm = "disable"
        planner.enable_adaptive_cost = False
        planner._cost_model = None
        planner._graph_batch_sizes = [16, 32, 48, 64]
        planner.target_infer_costs = SimpleNamespace(infer_cost_ms_table={})

        self.assertEqual(planner.peek_dynamic_batch_size(req_num=10, max_batch_size=60), 60)

        # With <2 pending entries, dynamic verify waits until 2 iterations of confidence accumulate.
        scores = np.ones(60, dtype=np.float32)
        planner._pending_survival_scores.append((10, scores))
        planner._latest_survival_scores = (10, scores)
        self.assertEqual(planner.peek_dynamic_batch_size(req_num=10, max_batch_size=60), 60)
        self.assertEqual(len(planner._pending_survival_scores), 1)

        plan = planner.plan_next_queued(decode_reqs=[object()] * 10, origin_batch_size=60)
        self.assertEqual(plan.origin_batch_size, 60)
        self.assertGreaterEqual(plan.dynamic_batch_size, 10)
        self.assertLessEqual(plan.dynamic_batch_size, 60)

    def test_plan_next_dspark_kv_checks_dynamic_bucket_when_queued(self):
        impl = _import_dp_impl()
        checked_rows = []
        backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
        backend.args = SimpleNamespace(mtp_step=5, mtp_dynamic_verify=True)
        backend.extra_post_req_handle_func = None
        backend.draft_models = [SimpleNamespace(block_size=5)]
        backend.model = SimpleNamespace(
            graph=SimpleNamespace(
                can_run=lambda rows, seq_len: (checked_rows.append(("can", rows)) or True),
                need_capture=lambda rows: (checked_rows.append(("cap", rows)) or (rows > 24)),
            ),
            _align_decode_batch_size=lambda rows: rows,
            req_manager=SimpleNamespace(req_to_token_indexs=SimpleNamespace(shape=(96, 512))),
        )
        reqs = [_DummyReq(i, mtp_step=5) for i in range(6)]
        with mock.patch.object(impl.g_infer_context, "get_can_alloc_token_num", lambda: 1024):
            # When planned_rows=None, next_reqs runs at origin_rows=36 -> vetoed by need_capture(36).
            allocs, veto = backend._plan_next_dspark_kv(reqs, planned_rows=None)
            self.assertIsNone(allocs)
            self.assertEqual(veto, "graph_not_captured")
            self.assertEqual(checked_rows[-1], ("cap", 36))

            # When planned_rows=16, next_reqs runs at dynamic_batch_size=16 -> allowed.
            allocs, veto = backend._plan_next_dspark_kv(reqs, planned_rows=16)
            self.assertIsNone(veto)
            self.assertEqual(len(allocs), 6)
            self.assertEqual(checked_rows[-1], ("cap", 16))

    def test_compact_queued_dynamic_target_all_live_and_partial_finish(self):
        impl = _import_dp_impl()
        backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
        backend.args = SimpleNamespace(mtp_step=3)  # width = 4

        req0 = _DummyReq(0, mtp_step=3, finished=False)
        req1 = _DummyReq(1, mtp_step=3, finished=False)
        req2 = _DummyReq(2, mtp_step=3, finished=False)
        # Dynamic selection picked 2 rows for req0, 1 row for req1, 3 rows for req2 -> 6 compacted rows.
        mask = [1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0]
        async_mask = _DummyAsyncMask(mask)

        def make_queued(reqs, mask_obj):
            model_input = SimpleNamespace(
                batch_size=6,
                multimodal_params=[{"row": r} for r in range(6)],
                b_req_idx=torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int32),
                b_seq_len=torch.tensor([10, 11, 20, 30, 31, 32], dtype=torch.int32),
                b_mtp_index=torch.tensor([0, 1, 0, 0, 1, 2], dtype=torch.int32),
                b_position_delta=torch.zeros(6, dtype=torch.int32),
                b_shared_seq_len=torch.zeros(6, dtype=torch.int32),
                b_shared_radix_node_id=torch.full((6,), -1, dtype=torch.int64),
                input_ids=torch.tensor([100, 101, 200, 300, 301, 302], dtype=torch.int64),
            )
            model_output = SimpleNamespace(
                logits=torch.arange(6 * 4, dtype=torch.float32).view(6, 4),
                mtp_collector=SimpleNamespace(spec_hidden=torch.arange(6 * 2, dtype=torch.float32).view(6, 2)),
            )
            return impl.QueuedDSparkTarget(
                requests=reqs,
                model_input=model_input,
                model_output=model_output,
                timing_events=None,
                timing_start=None,
                spec_plan=SpecDecodePlan(origin_batch_size=12, dynamic_batch_size=6, draft_step=3, pre_draft_step=3),
                selected_row_mask_cpu=mask_obj,
            )

        # Case 1: all live -> no GPU index_select, run_reqs matches compacted rows.
        queued = make_queued([req0, req1, req2], async_mask)
        live = backend._compact_queued_dspark_target(queued)
        self.assertEqual(live, [req0, req1, req2])
        self.assertEqual(async_mask.waited, 1)
        self.assertEqual(queued.run_reqs, [req0, req0, req1, req2, req2, req2])
        self.assertEqual(queued.model_input.batch_size, 6)

        # Case 2: req1 finishes -> compacted rows [0, 1, 3, 4, 5] kept cleanly.
        req1_done = _DummyReq(1, mtp_step=3, finished=True)
        async_mask2 = _DummyAsyncMask(mask)
        queued2 = make_queued([req0, req1_done, req2], async_mask2)
        orig_output = queued2.model_output

        class _CpuTensorWrapper:
            def __init__(self, t):
                self._t = t

            def cuda(self, non_blocking=False):
                return self._t

        with mock.patch.object(impl.torch.cuda, "stream", lambda _s: nullcontext()), mock.patch.object(
            impl.g_infer_context, "get_overlap_stream", lambda: None
        ), mock.patch.object(
            impl.g_pin_mem_manager,
            "gen_from_list",
            lambda key, data, dtype: _CpuTensorWrapper(torch.tensor(data, dtype=dtype)),
        ):
            live2 = backend._compact_queued_dspark_target(queued2)

        self.assertEqual(live2, [req0, req2])
        self.assertEqual(queued2.run_reqs, [req0, req0, req2, req2, req2])
        self.assertEqual(queued2.model_input.batch_size, 5)
        self.assertEqual(queued2.model_input.b_req_idx.tolist(), [0, 0, 2, 2, 2])
        self.assertEqual(queued2.model_input.input_ids.tolist(), [100, 101, 300, 301, 302])
        self.assertEqual(queued2.model_output.logits.shape, (5, 4))
        self.assertEqual(queued2.model_output.mtp_collector.spec_hidden.shape, (5, 2))
        # Graph-owned original output tensors must not be mutated in place.
        self.assertEqual(orig_output.logits.shape, (6, 4))

    def test_compact_queued_dynamic_target_all_finished(self):
        impl = _import_dp_impl()
        backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
        backend.args = SimpleNamespace(mtp_step=3)
        req0 = _DummyReq(0, mtp_step=3, finished=True)
        async_mask = _DummyAsyncMask([1, 1, 0, 0])
        queued = impl.QueuedDSparkTarget(
            requests=[req0],
            model_input=SimpleNamespace(
                batch_size=2,
                multimodal_params=[{}, {}],
                b_req_idx=torch.tensor([0, 0], dtype=torch.int32),
                b_seq_len=torch.tensor([10, 11], dtype=torch.int32),
                b_mtp_index=torch.tensor([0, 1], dtype=torch.int32),
                b_position_delta=torch.zeros(2, dtype=torch.int32),
                b_shared_seq_len=torch.zeros(2, dtype=torch.int32),
                b_shared_radix_node_id=torch.full((2,), -1, dtype=torch.int64),
                input_ids=torch.tensor([100, 101], dtype=torch.int64),
            ),
            model_output=SimpleNamespace(
                logits=torch.zeros((2, 4)),
                mtp_collector=SimpleNamespace(spec_hidden=torch.zeros((2, 2))),
            ),
            timing_events=None,
            timing_start=None,
            spec_plan=SpecDecodePlan(origin_batch_size=4, dynamic_batch_size=2, draft_step=3, pre_draft_step=3),
            selected_row_mask_cpu=async_mask,
        )

        class _CpuTensorWrapper:
            def __init__(self, t):
                self._t = t

            def cuda(self, non_blocking=False):
                return self._t

        with mock.patch.object(impl.torch.cuda, "stream", lambda _s: nullcontext()), mock.patch.object(
            impl.g_infer_context, "get_overlap_stream", lambda: None
        ), mock.patch.object(
            impl.g_pin_mem_manager,
            "gen_from_list",
            lambda key, data, dtype: _CpuTensorWrapper(torch.tensor(data, dtype=dtype)),
        ):
            live = backend._compact_queued_dspark_target(queued)

        self.assertEqual(live, [])
        self.assertEqual(queued.run_reqs, [])
        self.assertEqual(queued.model_input.batch_size, 0)
        self.assertEqual(queued.model_output.logits.shape, (0, 4))


if __name__ == "__main__":
    unittest.main()
