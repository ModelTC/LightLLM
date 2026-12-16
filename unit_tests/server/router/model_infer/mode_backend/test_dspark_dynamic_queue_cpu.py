"""Isolated CPU checks for the actual DSpark control methods, without CUDA imports."""

import ast
import copy
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import os
import runpy
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[5]
INFER = ROOT / "lightllm/server/router/model_infer"
BACKEND = INFER / "mode_backend/dp_backend/impl.py"
PLANNER = INFER / "mtp_speculative/planner"


def load_symbols(path, scope, *names, owner=None):
    tree = ast.parse(path.read_text())
    definitions = tree.body
    if owner:
        definitions = next(node.body for node in definitions if isinstance(node, ast.ClassDef) and node.name == owner)
    selected = [node for node in definitions if getattr(node, "name", None) in names]
    module = ast.parse("from __future__ import annotations")
    module.body.extend(selected)
    exec(compile(module, str(path), "exec"), scope)


class Rows(list):
    def index_select(self, dim, indices):
        assert dim == 0
        return Rows(self[i] for i in indices)

    def cuda(self, non_blocking):
        assert non_blocking
        return self

    def tolist(self):
        return list(self)


class DynamicQueueTest(unittest.TestCase):
    def setUp(self):
        self.scope = dict(
            copy=copy,
            dataclass=dataclass,
            os=os,
            deque=deque,
            torch=NS(cuda=NS(stream=lambda _: nullcontext()), int64="int64"),
            g_infer_context=NS(get_overlap_stream=lambda: None, get_can_alloc_token_num=lambda: 100),
            g_pin_mem_manager=NS(gen_from_list=lambda **kwargs: Rows(kwargs["data"])),
            SpecEngine=lambda **_: object(),
        )
        load_symbols(PLANNER / "base.py", self.scope, "SpecDecodePlan")
        load_symbols(
            PLANNER / "dspark.py",
            self.scope,
            "plan",
            "consume_verify_history",
            "plan_next_queued",
            owner="DSparkPlanner",
        )
        load_symbols(BACKEND, self.scope, "QueuedDSparkTarget")
        load_symbols(
            BACKEND,
            self.scope,
            "init_spec_engine",
            "_plan_next_dspark_kv",
            "_compact_queued_dspark_target",
            owner="DPChunkedPrefillBackend",
        )

    def test_mode_flags_are_independent(self):
        for dynamic, flag, expected in (
            (False, "LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET", [False]),
            (True, "LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET", []),
            (False, "LIGHTLLM_DSPARK_QUEUE_NEXT_DYNAMIC_TARGET", []),
            (True, "LIGHTLLM_DSPARK_QUEUE_NEXT_DYNAMIC_TARGET", [True]),
            (True, "NO_OPT_IN", []),
        ):
            with self.subTest(dynamic=dynamic, flag=flag), patch.dict(os.environ, {flag: "1"}, clear=True):
                enabled = []
                backend = NS(
                    args=NS(mtp_mode="dspark", mtp_dynamic_verify=dynamic),
                    run_mode="decode",
                    enable_prefill_microbatch_overlap=False,
                    enable_decode_microbatch_overlap=False,
                    _enable_dspark_target_queue=lambda *, dynamic: enabled.append(dynamic),
                )
                self.scope["init_spec_engine"](backend)
                self.assertEqual(enabled, expected)

    def test_queue_reads_prior_capacity_without_consuming_planner_history(self):
        history = deque([4, 6], maxlen=2)
        planner = NS(max_draft_step=3, _pending_verify_batch_sizes=history)
        planner.consume_verify_history = lambda: self.scope["consume_verify_history"](planner)
        future = self.scope["plan_next_queued"](planner, 3, current_has_proposal=True)
        self.assertEqual((future.origin_batch_size, future.dynamic_batch_size), (12, 6))
        self.assertEqual(list(history), [4, 6])
        self.assertEqual(self.scope["plan"](planner, [0, 1, 2], 12).dynamic_batch_size, 4)
        history.append(12)
        self.assertEqual(self.scope["plan"](planner, [0, 1, 2], 12).dynamic_batch_size, 6)
        self.assertEqual(self.scope["plan_next_queued"](planner, 0, current_has_proposal=False).dynamic_batch_size, 0)
        self.assertEqual(self.scope["plan_next_queued"](planner, 1, current_has_proposal=True).dynamic_batch_size, 4)
        history.append(5)
        self.assertEqual(self.scope["plan_next_queued"](planner, 3, current_has_proposal=False).dynamic_batch_size, 12)
        self.assertEqual(planner.consume_verify_history(), 12)
        self.assertEqual(self.scope["plan"](planner, [0, 1, 2], 12).dynamic_batch_size, 12)
        history.clear()
        self.assertEqual(self.scope["plan_next_queued"](planner, 3, current_has_proposal=True).dynamic_batch_size, 12)

    def test_kv_reservation_and_graph_veto_use_distinct_shapes(self):
        calls = []
        graph = NS(can_run=lambda rows, seq: calls.append((rows, seq)) or rows <= 8, need_capture=lambda _: False)
        req = NS(
            mtp_step=3,
            stop_sequences=[],
            output_constraint=None,
            cur_kv_len=100,
            _kv_cache_alloc_need=lambda end: calls.append(end) or 4,
        )
        backend = NS(
            args=NS(mtp_step=3),
            extra_post_req_handle_func=None,
            draft_models=[NS(block_size=3)],
            model=NS(
                graph=graph,
                _align_decode_batch_size=lambda n: (n + 3) // 4 * 4,
                req_manager=NS(req_to_token_indexs=NS(shape=(16, 128))),
            ),
        )
        plan = self.scope["SpecDecodePlan"](12, 5, 3, 3)
        planner = self.scope["_plan_next_dspark_kv"]
        self.assertEqual(planner(backend, [req] * 3, plan), ([4, 4, 4], None))
        self.assertEqual(calls, [112, 112, 112, (8, 108)])
        self.assertEqual(planner(backend, [req] * 3), (None, "graph_limits"))
        graph.need_capture = lambda _: True
        self.assertEqual(planner(backend, [req] * 3, plan), (None, "graph_not_captured"))
        graph.need_capture = lambda _: False
        self.scope["g_infer_context"].get_can_alloc_token_num = lambda: 11
        self.assertEqual(planner(backend, [req] * 3, plan), (None, "kv_capacity"))
        req.output_constraint = object()
        backend.run_mode = "decode"
        backend.is_deepseek_v4 = True
        self.scope["g_infer_context"].is_hybrid_att_model = True
        req.hybrid_cache_len = 100
        self.assertEqual(planner(backend, [req] * 3, plan), (None, "kv_capacity"))
        self.scope["g_infer_context"].get_can_alloc_token_num = lambda: 100
        self.assertEqual(planner(backend, [req] * 3, plan), ([4, 4, 4], None))
        req.hybrid_cache_len = 101
        self.assertEqual(planner(backend, [req], plan), (None, "output_constraint"))
        req.hybrid_cache_len = 100
        backend.is_deepseek_v4 = False
        self.assertEqual(planner(backend, [req] * 3, plan), (None, "output_constraint"))
        req.output_constraint = None
        req.stop_sequences = [[2]]
        self.assertEqual(planner(backend, [req] * 3, plan), (None, "stop_sequences"))
        req.stop_sequences, req.cur_kv_len = [], 117
        self.assertEqual(planner(backend, [req] * 3, plan), (None, "sequence_capacity"))

    def test_selected_offsets_survive_eos_cancel_and_graph_owned_output(self):
        compact = self.scope["_compact_queued_dspark_target"]
        state = self.scope["QueuedDSparkTarget"]
        plan = self.scope["SpecDecodePlan"](16, 10, 3, 3)
        fields = (
            "b_req_idx",
            "b_seq_len",
            "b_mtp_index",
            "b_position_delta",
            "b_shared_seq_len",
            "b_shared_radix_node_id",
            "input_ids",
        )
        for dead, expected_rows in (
            (set(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
            ({1, 2}, [0, 1, 2, 6, 7, 8, 9]),
            ({0, 1, 2, 3}, []),
        ):
            with self.subTest(dead=dead):
                requests = [
                    NS(
                        req_idx=i,
                        infer_aborted=i == 2 and i in dead,
                        filter_mark=i == 3 and i in dead,
                        finish_status=NS(is_finished=lambda i=i: i in dead and i < 2),
                    )
                    for i in range(4)
                ]
                values = Rows(range(10))
                data = NS(batch_size=10, multimodal_params=values, **dict.fromkeys(fields, values))
                graph_output = NS(logits=values, logits_token_ids=values, mtp_collector=NS(spec_hidden=values))
                waits = []
                mask = NS(
                    tensor=Rows([1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1]), wait=lambda: waits.append(True)
                )
                queued = state(requests, data, graph_output, None, None, plan, mask)
                result = compact(NS(args=NS(mtp_step=3)), queued)
                self.assertEqual(result, [req for i, req in enumerate(requests) if i not in dead])
                self.assertEqual(
                    [req.req_idx for req in queued.run_reqs], [[0, 0, 0, 1, 2, 2, 3, 3, 3, 3][i] for i in expected_rows]
                )
                self.assertEqual(queued.model_input.b_seq_len, expected_rows)
                self.assertEqual(queued.model_output.logits, expected_rows)
                self.assertEqual(queued.model_output.logits_token_ids, expected_rows)
                self.assertEqual(queued.model_output.mtp_collector.spec_hidden, expected_rows)
                self.assertEqual(graph_output.mtp_collector.spec_hidden, list(range(10)))
                self.assertEqual(waits, [True])

    def test_dispatch_reuses_saved_plan_after_every_request_is_cancelled(self):
        scope = self.scope
        calls = []
        scope.update(
            nullcontext=nullcontext,
            torch=NS(
                cuda=NS(
                    stream=lambda _: nullcontext(),
                    Event=lambda: NS(record=lambda: None, synchronize=lambda: calls.append("drained")),
                ),
                empty=lambda shape, **_: Rows(),
                empty_like=lambda _: Rows(),
                int64="int64",
                int32="int32",
            ),
        )
        load_symbols(BACKEND, scope, "decode_mtp", owner="DPChunkedPrefillBackend")
        plan = scope["SpecDecodePlan"](12, 5, 3, 3)
        data = NS(batch_size=0, b_req_idx=NS(device="mock_cuda"))
        output = object()
        queued = scope["QueuedDSparkTarget"]([], data, output, None, None, plan, run_reqs=[])

        def propose(**kwargs):
            self.assertIs(kwargs["target_model_input"], data)
            self.assertIs(kwargs["target_model_output"], output)
            self.assertEqual(kwargs["draft_step"], 3)
            self.assertEqual(kwargs["b_req_mtp_start_loc"], [])
            calls.append("empty_draft")

        backend = NS(
            queue_dspark_target=True,
            decode_timelog=None,
            spec_engine=NS(propose_next=propose, planner=NS(consume_verify_history=lambda: calls.append("advance"))),
        )
        events = NS(
            notify_forward_and_wait_post_handle=lambda: calls.append("handoff"),
            notify_pre_post_handle=lambda: calls.append("published"),
        )
        scope["decode_mtp"](backend, events, [], queued_target=queued)
        self.assertEqual(calls, ["advance", "empty_draft", "handoff", "drained", "published"])

    def test_existing_two_thread_handoff_drains_lease_on_peer_veto_and_shutdown(self):
        overlap = runpy.run_path(str(INFER / "mode_backend/overlap_events.py"))

        timeline, failures = [], []
        history = []
        req = NS(req_idx=7)
        scope = self.scope
        scope.update(time=time, get_current_device_id=lambda: 0)
        scope["torch"].cuda.set_device = lambda _: None
        scope["torch"].cuda.current_stream = lambda: None
        scope["g_infer_context"].get_overlap_stream = lambda: NS(wait_stream=lambda _: None)
        load_symbols(BACKEND, scope, "infer_loop", owner="DPChunkedPrefillBackend")
        backend = NS(
            overlap_event_manager=overlap["OverlapEventManager"](),
            inference_stopped=threading.Event(),
            support_overlap=True,
            queue_dspark_target=True,
            queue_dynamic_dspark_target=True,
            queued_dspark_target=None,
            decode_timelog=None,
            prefill_round_log=None,
            model=NS(eplb_manager=None),
            classed_req_no_decode=False,
            classed_req_strict_prefill=False,
            dp_control_tensor=[False, False, False, False],
            _try_read_new_reqs=lambda: None,
            logger=NS(exception=lambda _: None),
            control_state_machine=NS(
                try_recover_paused_reqs=lambda: False,
                select_run_way=lambda **_: NS(is_prefill=lambda: False, is_decode=lambda: True),
            ),
            spec_engine=NS(planner=NS(plan_next_queued=lambda n, **_: scope["SpecDecodePlan"](4 * n, n, 3, 3))),
            _plan_next_dspark_kv=lambda reqs, plan: ([8 for _ in reqs], None),
            _alloc_req_kv_mem=lambda req, n, **_: timeline.append(("reserve", req.req_idx, n)),
            _compact_queued_dspark_target=lambda pending: [],
        )

        def classify(leased_req_indices, **_):
            history.append(leased_req_indices)
            assert len([step for step in timeline if step[0] == "publish"]) == len(history) - 1
            return [], [req] if len(history) == 1 else [], 0

        def presence(**_):
            if len(history) >= 2:
                backend.dp_control_tensor[2] = True
            return False, True, len(history) == 1

        def decode(event_pack, decode_reqs, queued_target=None, next_reqs=None, next_spec_plan=None):
            if next_reqs:
                assert next_spec_plan.dynamic_batch_size == 1
                backend.queued_dspark_target = NS(requests=next_reqs, is_live=lambda _: False)
            timeline.append(("consume", tuple(r.req_idx for r in decode_reqs), queued_target is not None))
            event_pack.notify_forward_and_wait_post_handle()
            timeline.append(("publish",))
            event_pack.notify_pre_post_handle()

        backend._get_classed_reqs = classify
        backend._dp_all_reduce_req_presence = presence
        backend.decode_mtp = decode

        def worker():
            try:
                scope["infer_loop"](backend)
            except BaseException as error:
                failures.append(error)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)
        self.assertEqual(failures, [])
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(history, [frozenset(), {7}, frozenset()])
        self.assertEqual(
            timeline,
            [
                ("reserve", 7, 8),
                ("consume", (7,), False),
                ("publish",),
                ("consume", (), True),
                ("publish",),
            ],
        )
        self.assertIsNone(backend.queued_dspark_target)


if __name__ == "__main__":
    unittest.main()
