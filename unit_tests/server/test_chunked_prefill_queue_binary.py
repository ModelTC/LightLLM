import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from lightllm.server.router.req_queue.chunked_prefill.impl import ChunkedPrefillQueue


class _Req:
    def __init__(self, request_id, tokens):
        self.request_id = request_id
        self.tokens = tokens
        self.sample_params = SimpleNamespace(suggested_dp_index=0, high_priority_request=False)
        self.is_aborted = False

    def get_tuple_tokens(self, is_busy, ema_req_out_len):
        return self.tokens


def _peak(entries):
    if not entries:
        return 0
    entries = sorted(entries, key=lambda x: -x[1])
    left = np.array([e[1] for e in entries])
    has_run = np.array([e[0] for e in entries])
    sizes = np.arange(1, len(entries) + 1)
    return int((left * sizes + np.cumsum(has_run)).max())


def _reference_admission(current, waiting, max_total_tokens, running_max_req_size):
    if len(current) >= running_max_req_size:
        return 0
    entries = [req.tokens for req in current]
    admitted = 0
    for req in waiting:
        entries.append(req.tokens)
        need = _peak(entries)
        if need < max_total_tokens and len(entries) <= running_max_req_size:
            admitted += 1
        else:
            break
    return admitted


def _make_queue(current, waiting, max_total_tokens, running_max_req_size):
    queue = ChunkedPrefillQueue.__new__(ChunkedPrefillQueue)
    queue.dp_index = 0
    queue.dp_size_in_node = 1
    queue.max_total_tokens = max_total_tokens
    queue.router_token_ratio = 0.85
    queue.running_max_req_size = running_max_req_size
    queue.waiting_req_list = list(waiting)
    queue.router = SimpleNamespace(
        router_statics=SimpleNamespace(ema_req_out_len=128),
        get_used_tokens=lambda dp: 0,
        shared_token_load=MagicMock(),
        is_multinode_tp=False,
    )
    return queue


def test_binary_admission_matches_sequential_reference():
    for seed in range(200):
        rng = random.Random(seed)
        current_count = rng.randrange(0, 13)
        waiting_count = rng.randrange(1, 31)
        current = [_Req(i, (rng.randrange(1, 1025), rng.randrange(0, 513))) for i in range(current_count)]
        waiting = [
            _Req(current_count + i, (rng.randrange(1, 1025), rng.randrange(0, 513)))
            for i in range(waiting_count)
        ]
        max_total_tokens = rng.randrange(1, 30001)
        running_max_req_size = rng.randrange(1, current_count + waiting_count + 2)
        expected = _reference_admission(current, waiting, max_total_tokens, running_max_req_size)

        queue = _make_queue(current, waiting, max_total_tokens, running_max_req_size)
        batch = queue.generate_new_batch(SimpleNamespace(reqs=current))
        actual = 0 if batch is None else len(batch.reqs)
        assert actual == expected, (seed, expected, actual)
        assert [req.request_id for req in queue.waiting_req_list] == [
            req.request_id for req in waiting[expected:]
        ]
        if expected:
            expected_peak = _peak([req.tokens for req in current + waiting[:expected]])
            queue.router.shared_token_load.set_estimated_peak_token_count.assert_called_with(expected_peak, 0)
            queue.router.shared_token_load.set_dynamic_max_load.assert_called_with(
                expected_peak / max_total_tokens, 0
            )
        else:
            queue.router.shared_token_load.set_estimated_peak_token_count.assert_not_called()
            queue.router.shared_token_load.set_dynamic_max_load.assert_not_called()


def test_binary_admission_reports_final_peak():
    current = [_Req(0, (64, 32))]
    waiting = [_Req(i, (64, 32)) for i in range(1, 5)]
    queue = _make_queue(current, waiting, max_total_tokens=1000, running_max_req_size=8)
    batch = queue.generate_new_batch(SimpleNamespace(reqs=current))
    assert len(batch.reqs) == 4
    expected_peak = _peak([req.tokens for req in current + waiting])
    queue.router.shared_token_load.set_estimated_peak_token_count.assert_called_with(expected_peak, 0)
    queue.router.shared_token_load.set_dynamic_max_load.assert_called_with(expected_peak / 1000, 0)
