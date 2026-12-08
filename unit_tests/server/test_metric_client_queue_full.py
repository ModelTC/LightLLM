"""CPU-runnable unittest suite for MetricClient queue-full warning rate limiting."""

from __future__ import annotations

import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lightllm.server.metrics import manager as metrics_manager
from lightllm.server.metrics.manager import MetricClient


def _make_metric_client(maxsize: int = 2) -> MetricClient:
    """Construct a MetricClient without opening an RPyC socket or background thread."""
    fake_conn = SimpleNamespace(root=SimpleNamespace(generate_latest=lambda: b""))
    with patch.object(metrics_manager.rpyc, "connect", return_value=fake_conn), patch.object(
        metrics_manager.rpyc, "async_", side_effect=lambda fn: fn
    ), patch.object(MetricClient, "start", return_value=None):
        client = MetricClient(port=0)
    client.task_queue = queue.Queue(maxsize=maxsize)
    return client


class TestMetricClientQueueFullRateLimit(unittest.TestCase):
    def test_first_drop_warns_then_suppresses_until_interval_elapses(self):
        client = _make_metric_client(maxsize=2)
        client._append_task(lambda: None)
        client._append_task(lambda: None)

        clock = [100.0]
        warnings = []
        with patch.object(metrics_manager.time, "monotonic", side_effect=lambda: clock[0]), patch.object(
            metrics_manager.logger, "warning", side_effect=warnings.append
        ):
            # First overflow logs immediately (dropped=1).
            client._append_task(lambda: None)
            self.assertEqual(len(warnings), 1)
            self.assertIn("dropped 1 metric updates", warnings[0])

            # 99 more overflows within 59.9s produce zero extra warnings.
            clock[0] = 159.9
            for _ in range(99):
                client._append_task(lambda: None)
            self.assertEqual(len(warnings), 1)
            self.assertEqual(client._queue_full_dropped, 99)

            # Once >= 60.0s has elapsed, the next overflow logs the accumulated count (99 + 1 = 100).
            clock[0] = 160.0
            client._append_task(lambda: None)
            self.assertEqual(len(warnings), 2)
            self.assertIn("dropped 100 metric updates", warnings[1])
            self.assertEqual(client._queue_full_dropped, 0)

    def test_zero_monotonic_start_still_logs_first_drop(self):
        client = _make_metric_client(maxsize=1)
        client._append_task(lambda: None)

        warnings = []
        with patch.object(metrics_manager.time, "monotonic", return_value=0.0), patch.object(
            metrics_manager.logger, "warning", side_effect=warnings.append
        ):
            client._append_task(lambda: None)
            client._append_task(lambda: None)
        self.assertEqual(len(warnings), 1)
        self.assertIn("dropped 1 metric updates", warnings[0])
        self.assertEqual(client._queue_full_dropped, 1)

    def test_concurrent_overflow_counts_all_drops_without_losing_updates(self):
        client = _make_metric_client(maxsize=1)
        client._append_task(lambda: None)

        warnings = []
        barrier = threading.Barrier(4)

        def worker():
            barrier.wait()
            for _ in range(250):
                client._append_task(lambda: None)

        with patch.object(metrics_manager.time, "monotonic", return_value=50.0), patch.object(
            metrics_manager.logger, "warning", side_effect=warnings.append
        ):
            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        # Exactly 1 warning emitted at t=50.0, and the remaining 999 drops accounted for.
        self.assertEqual(len(warnings), 1)
        self.assertIn("dropped 1 metric updates", warnings[0])
        self.assertEqual(client._queue_full_dropped, 999)

    def test_normal_enqueue_does_not_warn_or_increment_dropped(self):
        client = _make_metric_client(maxsize=4)
        warnings = []
        with patch.object(metrics_manager.logger, "warning", side_effect=warnings.append):
            for _ in range(4):
                client._append_task(lambda: None)
        self.assertEqual(warnings, [])
        self.assertEqual(client._queue_full_dropped, 0)
        self.assertEqual(client.task_queue.qsize(), 4)


if __name__ == "__main__":
    unittest.main()
