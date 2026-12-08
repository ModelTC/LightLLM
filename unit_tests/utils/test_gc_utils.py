import gc
import unittest
from unittest import mock

from lightllm.utils import gc_utils


class TestGcUtils(unittest.TestCase):
    def setUp(self):
        self._orig_callbacks = list(gc.callbacks)
        self._orig_installed = gc_utils._GC_PAUSE_LOGGER_INSTALLED
        self._orig_threshold = gc.get_threshold()
        gc_utils._GC_PAUSE_LOGGER_INSTALLED = False
        gc_utils._GC_RECENT_PAUSE_MS = 0.0

    def tearDown(self):
        gc.callbacks[:] = self._orig_callbacks
        gc_utils._GC_PAUSE_LOGGER_INSTALLED = self._orig_installed
        gc.set_threshold(*self._orig_threshold)
        gc.unfreeze()
        gc.enable()

    def test_untracked_list_and_untrack_long_lists(self):
        lst = gc_utils.untracked_list()
        self.assertIsInstance(lst, list)
        self.assertFalse(gc.is_tracked(lst))
        lst.extend([1, 2, 3, 4])
        self.assertFalse(gc.is_tracked(lst))

        short_lst = list(range(10))
        long_lst = list(range(300))
        self.assertTrue(gc.is_tracked(short_lst))
        self.assertTrue(gc.is_tracked(long_lst))
        gc_utils.untrack_long_lists([None, short_lst, long_lst], min_len=256)
        self.assertTrue(gc.is_tracked(short_lst))
        self.assertFalse(gc.is_tracked(long_lst))

    def test_freeze_gc_for_cudagraph_capture_restores_state(self):
        self.assertTrue(gc.isenabled())
        with (
            mock.patch.dict("os.environ", {"LIGHTLLM_ENABLE_CUDAGRAPH_GC": "0"}, clear=False),
            gc_utils.freeze_gc_for_cudagraph_capture(),
        ):
            self.assertFalse(gc.isenabled())
        self.assertTrue(gc.isenabled())

    def test_freeze_gc_heap_and_opt_out(self):
        with (
            mock.patch.dict("os.environ", {"LIGHTLLM_DISABLE_GC_FREEZE": "1"}, clear=False),
            mock.patch.object(gc, "freeze") as mock_freeze,
        ):
            self.assertEqual(gc_utils.freeze_gc_heap("router"), 0)
            mock_freeze.assert_not_called()

        with (
            mock.patch.dict("os.environ", {"LIGHTLLM_DISABLE_GC_FREEZE": "0"}, clear=False),
            mock.patch.object(gc, "collect") as mock_collect,
            mock.patch.object(gc, "freeze") as mock_freeze,
            mock.patch.object(gc, "get_freeze_count", return_value=12345),
        ):
            frozen = gc_utils.freeze_gc_heap("model_infer_decode", rank=2)
            self.assertEqual(frozen, 12345)
            self.assertEqual(mock_collect.call_args_list, [mock.call(0), mock.call(1), mock.call(2)])
            mock_freeze.assert_called_once_with()

    def test_attach_gc_pause_logger_idempotent_and_logs_gen2_over_threshold(self):
        clock = [0.0]
        with (
            mock.patch.object(gc_utils.time, "perf_counter", side_effect=lambda: clock[0]),
            mock.patch.object(gc_utils.logger, "warning") as mock_warn,
        ):
            self.assertTrue(gc_utils.attach_gc_pause_logger("model_infer_prefill", rank=1, warn_ms=20.0))
            self.assertFalse(gc_utils.attach_gc_pause_logger("model_infer_prefill", rank=1, warn_ms=20.0))
            cb = gc.callbacks[-1]

            # Gen-0 ignored
            clock[0] = 1.0
            cb("start", {"generation": 0})
            clock[0] = 1.1
            cb("stop", {"generation": 0, "collected": 5, "uncollectable": 0})
            mock_warn.assert_not_called()

            # Gen-2 under threshold ignored
            clock[0] = 2.0
            cb("start", {"generation": 2})
            clock[0] = 2.005
            cb("stop", {"generation": 2, "collected": 1, "uncollectable": 0})
            mock_warn.assert_not_called()

            # Gen-2 >= 20ms logs warning
            clock[0] = 3.0
            cb("start", {"generation": 2})
            clock[0] = 3.035
            cb("stop", {"generation": 2, "collected": 12, "uncollectable": 0})
            mock_warn.assert_called_once()
            self.assertIn("gc_gen2_pause", mock_warn.call_args.args[0])

    def test_configure_process_gc_threshold_env(self):
        with (
            mock.patch.dict(
                "os.environ",
                {"LIGHTLLM_DISABLE_GC_FREEZE": "0", "LIGHTLLM_GC_THRESHOLD": "50000,10,10"},
                clear=False,
            ),
            mock.patch.object(gc, "collect"),
            mock.patch.object(gc, "freeze"),
            mock.patch.object(gc, "set_threshold") as mock_thresh,
        ):
            gc_utils.configure_process_gc("pd_master")
            mock_thresh.assert_called_once_with(50000, 10, 10)
            self.assertTrue(gc_utils._GC_PAUSE_LOGGER_INSTALLED)

    def test_decode_slow_step_and_slow_handoff_debug_traces(self):
        import json
        import logging
        import torch
        from lightllm.utils import profiler

        # Ensure zero cuda.synchronize calls
        with mock.patch.object(torch.cuda, "synchronize", side_effect=AssertionError("no cuda sync")):
            clock = [0.0]
            debug_log = mock.Mock()
            with (
                mock.patch.object(profiler.time, "perf_counter", side_effect=lambda: clock[0]),
                mock.patch.object(profiler.time, "monotonic", side_effect=lambda: clock[0]),
                mock.patch.object(profiler.logger, "isEnabledFor", return_value=True),
                mock.patch.object(profiler.logger, "debug", debug_log),
            ):
                tl = profiler.DecodeTimeLog(every=128, rank=1)
                tl.events = {
                    f"{p}_{b}": mock.Mock(elapsed_time=mock.Mock(return_value=10.0))
                    for p in ("round", "target", "kv_commit", "draft")
                    for b in ("start", "end")
                }
                tl.begin()
                clock[0] = 0.030
                tl.finish(requests=10, verify_rows=40, accepted_tokens=20, free_kv_tokens=50000)

                # Non-sampled slow step (>60ms) triggers decode_slow_step DEBUG trace
                tl.reset_cpu_phases()
                tl.add_cpu_phase("init_reqs_ms", 42.5)
                tl.add_cpu_phase("dp_sync_ms", 5.0)
                tl.begin()
                clock[0] = 0.110  # 80ms step_period_ms
                tl.finish(requests=12, verify_rows=48, accepted_tokens=0, free_kv_tokens=48000)

                self.assertEqual(debug_log.call_count, 1)
                self.assertEqual(debug_log.call_args.args[0], "decode_slow_step %s")
                payload = json.loads(debug_log.call_args.args[1])
                self.assertEqual(payload["rank"], 1)
                self.assertEqual(payload["dominant_phase"], "init_reqs_ms")
                self.assertAlmostEqual(payload["step_period_ms"], 80.0, places=1)
                self.assertEqual(payload["free_kv_tokens"], 48000)

                # PD slow handoff trace
                handoff = profiler.PDDecodeHandoffTimeLog(rank=1)
                self.assertFalse(
                    handoff.maybe_log_slow_handoff(
                        req_id=1, input_len=512, kv_pages=2, kv_alloc_wait_ms=0.2, nixl_trans_ms=100.0, decode_queue_wait_ms=35.0
                    )
                )
                self.assertTrue(
                    handoff.maybe_log_slow_handoff(
                        req_id=2,
                        input_len=131072,
                        kv_pages=17,
                        kv_alloc_wait_ms=0.5,
                        nixl_trans_ms=800.0,
                        decode_queue_wait_ms=40.0,
                        out_of_order_att_state=True,
                    )
                )
                self.assertEqual(debug_log.call_args.args[0], "pd_decode_slow_handoff %s")
                hf_payload = json.loads(debug_log.call_args.args[1])
                self.assertEqual(hf_payload["req_id"], 2)
                self.assertTrue(hf_payload["out_of_order_att_state"])

    def test_profiler_slow_traces_accept_numpy_scalars(self):
        import json
        import numpy as np
        from unittest.mock import MagicMock, patch
        from lightllm.utils import profiler

        class _CustomObj:
            def __str__(self):
                return "custom_val"

        # _safe_json_dumps handles numpy scalars and unknown objects without raising.
        encoded = profiler._safe_json_dumps({"i": np.int64(7), "f": np.float32(1.5), "o": _CustomObj()})
        decoded = json.loads(encoded)
        self.assertEqual(decoded["i"], 7)
        self.assertAlmostEqual(decoded["f"], 1.5, places=5)
        self.assertEqual(decoded["o"], "custom_val")

        tl = profiler.DecodeTimeLog(every=2, rank=np.int64(1))
        fake_events = {}
        for phase in ("round", "target", "kv_commit", "draft"):
            ev_s = MagicMock()
            ev_e = MagicMock()
            ev_s.elapsed_time.return_value = np.float32(55.0 if phase == "round" else 10.0)
            fake_events[f"{phase}_start"] = ev_s
            fake_events[f"{phase}_end"] = ev_e

        with patch.object(profiler.logger, "isEnabledFor", return_value=True), \
             patch.object(profiler.logger, "debug") as debug_log, \
             patch.object(profiler.logger, "info") as info_log:
            # 1) Active sampled slow step (gpu_bubble_ms = 25ms > 10ms) + 60s report with np.int64 args.
            tl.active = True
            tl.steps = 1
            tl.events = fake_events
            tl.wall_start = 0.0
            tl.last_report -= 61.0
            tl.finish(
                requests=np.int64(16),
                verify_rows=np.int64(96),
                accepted_tokens=np.int64(48),
                free_kv_tokens=np.int64(123456),
            )
            self.assertEqual(debug_log.call_args.args[0], "decode_slow_step %s")
            payload = json.loads(debug_log.call_args.args[1])
            self.assertEqual(payload["reqs"], 16)
            self.assertEqual(payload["accepted_tokens"], 48)
            self.assertEqual(payload["free_kv_tokens"], 123456)
            self.assertEqual(info_log.call_args.args[0], "decode_timelog %s")
            report = json.loads(info_log.call_args.args[1])
            self.assertEqual(report["max"]["accepted_tokens"], 48)

            # 2) Non-sampled slow step (gc_pause_ms > 15ms) with np.int64 args.
            debug_log.reset_mock()
            tl.active = False
            gc_utils._GC_RECENT_PAUSE_MS = 25.0
            tl.finish(
                requests=np.int64(8),
                verify_rows=np.int64(48),
                accepted_tokens=np.int64(24),
                free_kv_tokens=np.int64(65432),
            )
            self.assertEqual(debug_log.call_args.args[0], "decode_slow_step %s")
            payload2 = json.loads(debug_log.call_args.args[1])
            self.assertEqual(payload2["reqs"], 8)
            self.assertEqual(payload2["free_kv_tokens"], 65432)

            # 3) PDDecodeHandoffTimeLog with np.int64 / np.float32 args.
            debug_log.reset_mock()
            handoff = profiler.PDDecodeHandoffTimeLog(rank=np.int64(2))
            self.assertTrue(
                handoff.maybe_log_slow_handoff(
                    req_id=np.int64(99),
                    input_len=np.int64(4096),
                    kv_pages=np.int64(4),
                    kv_alloc_wait_ms=np.float32(25.5),
                    nixl_trans_ms=np.float32(120.0),
                    decode_queue_wait_ms=np.float32(80.0),
                    out_of_order_att_state=False,
                )
            )
            hf = json.loads(debug_log.call_args.args[1])
            self.assertEqual(hf["req_id"], 99)
            self.assertEqual(hf["kv_pages"], 4)


if __name__ == "__main__":
    unittest.main()
