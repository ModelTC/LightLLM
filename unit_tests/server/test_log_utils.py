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


if __name__ == "__main__":
    unittest.main()
