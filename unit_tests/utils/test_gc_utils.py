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


if __name__ == "__main__":
    unittest.main()
