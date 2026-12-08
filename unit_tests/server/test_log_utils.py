import json
import logging
import os
import unittest
from unittest.mock import patch

import torch

from lightllm.utils.log_utils import _NOISY_THIRD_PARTY_LOGGERS, clamp_third_party_loggers
from lightllm.utils.profiler import PrefillTimeLog


class TestLogUtilsAndSlowTraces(unittest.TestCase):
    def test_clamp_third_party_loggers_under_debug(self):
        # Simulate noisy third-party loggers set to DEBUG before clamping
        for name in ("hypercorn.access", "uvicorn.access", "httpx", "httpcore", "urllib3", "triton", "rpyc"):
            lg = logging.getLogger(name)
            lg.disabled = False
            lg.setLevel(logging.DEBUG)

        clamp_third_party_loggers(logging.WARNING)

        for name in _NOISY_THIRD_PARTY_LOGGERS:
            lg = logging.getLogger(name)
            self.assertGreaterEqual(lg.level, logging.WARNING, f"{name} should be >= WARNING")
        self.assertTrue(logging.getLogger("hypercorn.access").disabled)
        self.assertTrue(logging.getLogger("uvicorn.access").disabled)

        # LightLLM loggers remain independent and can run at DEBUG
        ll_logger = logging.getLogger("lightllm.test_debug_signal")
        ll_logger.setLevel(logging.DEBUG)
        self.assertTrue(ll_logger.isEnabledFor(logging.DEBUG))

    def test_hypercorn_accesslog_disabled(self):
        from lightllm.server import hypercorn_config

        self.assertIsNone(hypercorn_config.accesslog)
        for path in (
            "lightllm/server/api_start.py",
            "lightllm/server/httpserver_for_pd_master/multiprocess.py",
        ):
            with open(path) as f:
                self.assertNotIn("--access-logfile", f.read(), f"{path} must not override accesslog=None")

    def test_prefill_slow_step_debug_trace_and_zero_cuda_sync(self):
        tl = PrefillTimeLog(every=5, rank=0, dp_size=1)
        tl.slow_gap_ms = 50.0
        tl.slow_gpu_ms = 500.0

        with patch("torch.cuda.synchronize", side_effect=AssertionError("unexpected cuda sync")), patch(
            "lightllm.utils.profiler.logger.debug"
        ) as mock_debug:
            # Step 1: fast step (gap=0ms, gpu=None) -> NO slow trace
            ctx1 = tl.begin(local_tokens=4096)
            tl.finish(
                requests=2,
                skip_decoder=False,
                ctx=ctx1,
                radix_free_toks=100000,
                radix_cached_toks=50000,
                radix_evicted_total=1000,
            )
            mock_debug.assert_not_called()

            # Step 2: slow gap (>50ms) with dominant init_reqs_ms + radix eviction + coalesce wait
            tl.record_phase("init_reqs_ms", 62.5)
            tl.record_phase("prepare_ms", 3.0)
            tl.record_s1(coalesce_deferred=2, coalesce_wait_ms_max=415.2)
            tl._last_end = tl._last_end - 0.080  # force ~80ms gap
            ctx2 = tl.begin(local_tokens=8192)
            tl.finish(
                requests=3,
                skip_decoder=True,
                ctx=ctx2,
                radix_free_toks=92000,
                radix_cached_toks=56000,
                radix_evicted_total=1512,
            )
            mock_debug.assert_called_once()
            self.assertEqual(mock_debug.call_args[0][0], "prefill_slow_step %s")
            payload = json.loads(mock_debug.call_args[0][1])
            self.assertEqual(payload["reason"], "gap")
            self.assertEqual(payload["dominant_phase"], "init_reqs_ms")
            self.assertAlmostEqual(payload["dominant_phase_ms"], 62.5, places=1)
            self.assertGreater(payload["gap_ms"], 50.0)
            self.assertEqual(payload["dp_toks_per_rank"], [8192])
            self.assertEqual(payload["reqs"], 3)
            self.assertTrue(payload["skip_decoder"])
            self.assertEqual(payload["radix_free_toks"], 92000)
            self.assertEqual(payload["radix_cached_toks"], 56000)
            self.assertEqual(payload["radix_evicted_delta"], 512)
            self.assertAlmostEqual(payload["coalesce_wait_ms_max"], 415.2, places=1)

    def test_configure_process_gc_default_threshold_and_env_override(self):
        import gc
        from lightllm.utils.gc_utils import configure_process_gc

        orig = gc.get_threshold()
        try:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LIGHTLLM_GC_THRESHOLD", None)
                configure_process_gc("pd_master", freeze=False, default_threshold=(50000, 20, 20))
                self.assertEqual(gc.get_threshold(), (50000, 20, 20))

            with patch.dict(os.environ, {"LIGHTLLM_GC_THRESHOLD": "12345,15,15"}, clear=False):
                configure_process_gc("pd_master", freeze=False, default_threshold=(50000, 20, 20))
                self.assertEqual(gc.get_threshold(), (12345, 15, 15))
        finally:
            gc.set_threshold(*orig)

    def test_prefill_timelog_samples_dp_all_gather_every_n_steps(self):
        tl = PrefillTimeLog(every=20, rank=0, dp_size=8)
        tl.dp_gather_every = 10
        gather_calls = []

        def _fake_all_gather(out_list, local_t, group=None):
            gather_calls.append(int(local_t.item()))
            for i, buf in enumerate(out_list):
                buf[0] = 8192 if i < 4 else 4096

        with patch("torch.distributed.is_available", return_value=True), patch(
            "torch.distributed.is_initialized", return_value=True
        ), patch("torch.distributed.get_world_size", return_value=8), patch(
            "torch.distributed.all_gather", side_effect=_fake_all_gather
        ), patch(
            "lightllm.utils.profiler.logger.info"
        ):
            report = None
            for _ in range(20):
                ctx = tl.begin(local_tokens=8192, dp_control_group=object())
                report = tl.finish(requests=2, skip_decoder=False, ctx=ctx)

        self.assertEqual(len(gather_calls), 2, "expected 2 Gloo all_gather calls across 20 steps with stride 10")
        self.assertIsNotNone(report)
        self.assertAlmostEqual(report["dp_toks_mean"], 6144.0, places=1)
        self.assertEqual(report["dp_toks_last"], [8192, 8192, 8192, 8192, 4096, 4096, 4096, 4096])


if __name__ == "__main__":
    unittest.main()
