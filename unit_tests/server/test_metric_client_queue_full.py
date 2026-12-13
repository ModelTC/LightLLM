import queue
from unittest.mock import patch

from lightllm.server.metrics import manager
from lightllm.utils import log_utils


def test_queue_full_warning_rate_limit(monkeypatch):
    with patch.object(manager.rpyc, "connect"), patch.object(manager.rpyc, "async_"), patch.object(
        manager.MetricClient, "start"
    ):
        client = manager.MetricClient(port=0)
    client.task_queue = queue.Queue(maxsize=1)
    monkeypatch.setattr(log_utils, "_log_time_mark_dict", {})
    with patch.object(log_utils, "time") as clock, patch.object(manager.logger, "warning") as warn:
        clock.time.return_value = 0
        client.counter_inc("queued")
        client.counter_inc("dropped")
        clock.time.return_value = 59.9
        client.counter_inc("dropped")
        warn.assert_not_called()
        clock.time.return_value = 60
        client.counter_inc("dropped")
        client.counter_inc("dropped")
        warn.assert_called_once_with("monitor task queue is full")
        clock.time.return_value = 120
        client.counter_inc("dropped")
        assert warn.call_count == 2
        client.task_queue.get_nowait()()
        client.conn.root.counter_inc.assert_called_once_with("queued")
