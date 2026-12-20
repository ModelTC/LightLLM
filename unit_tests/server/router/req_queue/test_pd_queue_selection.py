from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lightllm.server.router.req_queue import _get_req_queue_class
from lightllm.server.router.batch import Batch
from lightllm.server.router.req_queue.chunked_prefill.impl_for_pd_decode import PDDecodeQueue
from lightllm.server.router.req_queue.chunked_prefill.impl_for_pd_prefill import PDPrefillQueue
from lightllm.server.router.req_queue.dp_balancer.cache_aware import DpCacheAwareBalancer


def _make_args(run_mode: str):
    return SimpleNamespace(
        run_mode=run_mode,
        diverse_mode=False,
        output_constraint_mode="none",
        disable_chunked_prefill=False,
    )


def test_pd_prefill_uses_prefill_queue():
    args = _make_args("prefill")

    assert _get_req_queue_class(args, router=None, dp_size_in_node=1) is PDPrefillQueue


def test_pd_decode_uses_decode_queue():
    args = _make_args("decode")

    assert _get_req_queue_class(args, router=None, dp_size_in_node=1) is PDDecodeQueue


def test_pd_prefill_peak_tokens_sum_request_tuples():
    queue = PDPrefillQueue.__new__(PDPrefillQueue)
    queue.dp_index = 0
    queue.args = SimpleNamespace(page_size=16)
    queue.is_busy = lambda: False
    queue.router = SimpleNamespace(router_statics=SimpleNamespace(ema_req_out_len=10))
    reqs = [
        SimpleNamespace(
            request_id="req-0",
            input_len=10,
            sample_params=SimpleNamespace(max_new_tokens=1, suggested_dp_index=0),
            get_tuple_tokens=MagicMock(return_value=(11, 34)),
        ),
        SimpleNamespace(
            request_id="req-1",
            input_len=20,
            sample_params=SimpleNamespace(max_new_tokens=1, suggested_dp_index=0),
            get_tuple_tokens=MagicMock(return_value=(21, 34)),
        ),
        SimpleNamespace(
            request_id="req-2",
            input_len=100,
            sample_params=SimpleNamespace(max_new_tokens=1, suggested_dp_index=1),
            get_tuple_tokens=MagicMock(return_value=(101, 34)),
        ),
    ]
    batch = Batch(batch_id=1, reqs=reqs, dp_size_in_node=2)

    assert queue._caclu_batch_estimated_peak_token_num(batch) == 100
    reqs[0].get_tuple_tokens.assert_called_once_with(False, 10)
    reqs[1].get_tuple_tokens.assert_called_once_with(False, 10)
    reqs[2].get_tuple_tokens.assert_not_called()


def test_pd_decode_sums_request_tuples_for_non_decode_requests():
    queue = PDDecodeQueue.__new__(PDDecodeQueue)
    queue.args = SimpleNamespace(page_size=16)
    queue.dp_index = 0
    queue.is_busy = lambda: False
    queue.router = SimpleNamespace(router_statics=SimpleNamespace(ema_req_out_len=10))
    reqs = [
        SimpleNamespace(
            request_id="req-0",
            input_len=20,
            sample_params=SimpleNamespace(max_new_tokens=1, suggested_dp_index=0),
            is_infer_decode=lambda: False,
            get_tuple_tokens=MagicMock(return_value=(21, 34)),
        ),
        SimpleNamespace(
            request_id="req-1",
            input_len=100,
            sample_params=SimpleNamespace(max_new_tokens=1, suggested_dp_index=1),
            is_infer_decode=lambda: False,
            get_tuple_tokens=MagicMock(return_value=(101, 34)),
        ),
    ]
    batch = Batch(batch_id=1, reqs=reqs, dp_size_in_node=2)

    assert queue._caclu_batch_estimated_peak_token_num(batch) == 55
    reqs[0].get_tuple_tokens.assert_called_once_with(False, 10)
    reqs[1].get_tuple_tokens.assert_not_called()


def test_pd_decode_uses_tuple_estimation():
    queue = PDDecodeQueue.__new__(PDDecodeQueue)
    queue.args = SimpleNamespace(page_size=16)
    queue.dp_index = 0
    queue.is_busy = lambda: False
    queue.router = SimpleNamespace(router_statics=SimpleNamespace(ema_req_out_len=10))
    req = SimpleNamespace(
        request_id="req-0",
        sample_params=SimpleNamespace(suggested_dp_index=0),
        is_infer_decode=lambda: True,
        get_tuple_tokens=lambda is_busy, ema_req_out_len: (16, 32),
    )
    batch = Batch(batch_id=1, reqs=[req], dp_size_in_node=1)

    assert queue._caclu_batch_estimated_peak_token_num(batch) == 48


@pytest.mark.parametrize(
    "run_mode,running_counts,waiting_counts,group_sizes,cache_hit,expected",
    [
        ("prefill", (2, 4), (0, 0), (1,), False, (0,)),
        ("prefill", (2, 4), (0, 0), (1,), True, (0,)),
        ("prefill", (2, 3), (0, 0), (1,), True, (1,)),
        ("prefill", (4, 4), (0, 0), (1,), True, (1,)),
        ("prefill", (2, 1), (0, 1), (2, 1), True, (1, 0)),
        ("decode", (2, 4), (0, 0), (1,), True, (1,)),
    ],
)
def test_cache_aware_prefill_respects_rank_request_slots(
    run_mode, running_counts, waiting_counts, group_sizes, cache_hit, expected
):
    prompt = np.arange(1025, dtype=np.int64)

    def req(dp, length, req_id):
        return SimpleNamespace(
            request_id=req_id,
            input_len=length,
            shm_cur_kv_len=0,
            shm_prompt_ids=prompt,
            sample_params=SimpleNamespace(suggested_dp_index=dp, disable_prompt_cache=False),
            get_prompt_ids_numpy=lambda: prompt,
        )

    running = [
        req(dp, (8192, 128)[dp], (dp, index)) for dp, count in enumerate(running_counts) for index in range(count)
    ]
    queues = []
    for dp, count in enumerate(waiting_counts):
        waiting = [req(dp, (8192, 128)[dp], ("waiting", dp, index)) for index in range(count)]
        queues.append(SimpleNamespace(waiting_req_list=waiting, running_max_req_size=4, extend=waiting.extend))
    balancer = DpCacheAwareBalancer(2, queues, run_mode)
    if cache_hit:
        balancer.prefix_cache.insert(balancer.prefix_cache.hash_prefixes(prompt), 1)

    groups = [
        [req(-1, len(prompt), ("new", index, sub)) for sub in range(count)] for index, count in enumerate(group_sizes)
    ]
    pending = groups.copy()
    balancer.assign_reqs_to_dp(Batch(1, running, dp_size_in_node=2), pending)
    assert not pending
    assert [[request.sample_params.suggested_dp_index for request in group] for group in groups] == [
        [dp] * count for dp, count in zip(expected, group_sizes)
    ]


@pytest.mark.parametrize("cold_length", [8, 20])
@pytest.mark.parametrize(
    "strategy,blocked_priority,expect_bypass",
    [
        ("hrrn_resume", False, True),
        ("hrrn_resume", True, False),
        ("cache_srpt", False, True),
        ("cache_srpt", True, False),
        ("default", False, False),
    ],
)
def test_pd_prefill_bypasses_a_blocked_head_once_for_a_single_chunk(
    strategy, blocked_priority, expect_bypass, cold_length
):
    queue = PDPrefillQueue.__new__(PDPrefillQueue)
    queue.dp_index = 0
    queue.dp_size_in_node = 1
    queue.max_total_tokens = 100
    queue.running_max_req_size = 6
    queue._bypassed_request_id = None
    queue.args = SimpleNamespace(
        prefill_queue_strategy=strategy, enable_cpu_cache=True, chunked_prefill_size=8, diverse_mode=False
    )
    queue.is_busy = lambda: False
    queue.filter_aborted_reqs = lambda: None
    queue.router = SimpleNamespace(router_statics=SimpleNamespace(ema_req_out_len=10), shared_token_load=MagicMock())

    def req(req_id, length, host=0, high_priority=False):
        return SimpleNamespace(
            request_id=req_id,
            input_len=length,
            sample_params=SimpleNamespace(suggested_dp_index=0, high_priority_request=high_priority),
            get_host_cache_match_len=lambda: host,
            get_tuple_tokens=lambda *args: (length, 0),
        )

    running = Batch(1, [req("running", 50)], dp_size_in_node=1)
    small = req("small", 10, high_priority=blocked_priority)
    blocked = req("blocked", 70, high_priority=blocked_priority)
    cold = req("cold", cold_length)
    too_large = req("too_large", 45, host=40)
    warm = req("warm", 20, host=16)
    another_warm = req("another_warm", 20, host=16)
    queue.waiting_req_list = [small, blocked, cold, too_large, warm, another_warm]

    batch = queue.generate_new_batch(running)
    selected = cold if cold_length == 8 else warm
    assert batch.reqs == ([small, selected] if expect_bypass else [small])
    expected_waiting = [blocked, cold, too_large, warm, another_warm]
    if expect_bypass:
        expected_waiting.remove(selected)
    assert queue.waiting_req_list == expected_waiting
    assert queue.generate_new_batch(running) is None
    assert queue.generate_new_batch(None).reqs[0] is blocked


def test_pd_bounded_backfill_keeps_capacity_and_age_guard():
    import time

    queue = PDPrefillQueue.__new__(PDPrefillQueue)
    queue.dp_index, queue.dp_size_in_node = 0, 1
    queue.max_total_tokens, queue.running_max_req_size = 100, 12
    queue._bypassed_request_id = None
    queue._bypass_age, queue._bypass_limit, queue._ADMISSION_LOOKAHEAD = 5, 4, 32
    queue.args = SimpleNamespace(
        prefill_queue_strategy="cache_srpt", enable_cpu_cache=True, chunked_prefill_size=8, diverse_mode=False
    )
    queue.is_busy = lambda: False
    queue.filter_aborted_reqs = lambda: None
    queue.router = SimpleNamespace(router_statics=SimpleNamespace(ema_req_out_len=1), shared_token_load=MagicMock())

    def req(i, n):
        return SimpleNamespace(
            request_id=i,
            input_len=n,
            router_arrival_time=time.monotonic(),
            sample_params=SimpleNamespace(suggested_dp_index=0, high_priority_request=False),
            get_host_cache_match_len=lambda: 0,
            get_tuple_tokens=lambda *args: (n, 0),
        )

    head = req(1, 65)
    queue.waiting_req_list = [head] + [req(i, 50) for i in range(2, 12)] + [req(i, 5) for i in range(12, 18)]
    running = [req(0, 70)]
    for count in range(4):
        batch = queue.generate_new_batch(Batch(1, running, dp_size_in_node=1))
        assert [r.request_id for r in batch.reqs] == [12 + count]
        running += batch.reqs
    assert queue.generate_new_batch(Batch(1, running, dp_size_in_node=1)) is None
    queue._bypass_count = 0
    head.router_arrival_time -= 6
    assert queue.generate_new_batch(Batch(1, running, dp_size_in_node=1)) is None
    assert queue.generate_new_batch(None).reqs[0] is head


def test_admission_wait_reasons_exclusive_and_no_load_side_effects():
    from collections import Counter

    q = PDPrefillQueue.__new__(PDPrefillQueue)
    q.router = SimpleNamespace(router_statics=SimpleNamespace(ema_req_out_len=1), shared_token_load=MagicMock())
    q.args = SimpleNamespace(chunked_prefill_size=8)
    q._sample_time = 0
    q._stats, q._waiting = Counter(), Counter()
    q.max_total_tokens, q.running_max_req_size = 100, 8
    q.is_busy = lambda: False

    def request(n):
        return SimpleNamespace(input_len=n, get_host_cache_match_len=lambda: 0, get_tuple_tokens=lambda *args: (n, 0))

    q.waiting_req_list = [request(20), request(10), request(5)]
    q._sample_wait(3, 80)
    q._charge_wait(0.1)
    q._sample_wait(8, 80)
    q._charge_wait(0.3)
    assert q._stats == {
        "own_kv_wait_us": 100000,
        "fits_long_wait_us": 100000,
        "fits_long_2_chunks_us": 100000,
        "fits_one_chunk_wait_us": 100000,
        "slot_wait_us": 600000,
    }
    assert not q.router.shared_token_load.mock_calls


@pytest.mark.parametrize("prefer,expected", [(False, 0), (True, 1)])
def test_prefer_fit_accounts_for_resident_kv_even_when_prefill_work_is_zero(prefer, expected):
    def req(dp, n, matched):
        return SimpleNamespace(
            input_len=n,
            shm_cur_kv_len=matched,
            sample_params=SimpleNamespace(suggested_dp_index=dp, disable_prompt_cache=True),
            shm_prompt_ids=np.arange(n),
            get_prompt_ids_numpy=lambda: np.arange(n),
            get_tuple_tokens=lambda *args: (n, 1),
        )

    queues = []
    for _ in range(2):
        w = []
        queues.append(
            SimpleNamespace(waiting_req_list=w, running_max_req_size=4, max_total_tokens=100, extend=w.extend)
        )
    balancer = DpCacheAwareBalancer(2, queues, "prefill")
    balancer.prefer_fit = prefer
    new = req(-1, 9, 0)
    balancer.assign_reqs_to_dp(SimpleNamespace(reqs=[req(0, 89, 89), req(1, 30, 10)]), [[new]])
    assert new.sample_params.suggested_dp_index == expected


@pytest.mark.parametrize(
    "case,expected",
    [
        ("host_saves_compute", 0),
        ("host_still_needs_capacity", 1),
        ("short_uses_next_step", 0),
        ("long_uses_whole_backlog", 1),
        ("backfill_needs_space_now", 1),
        ("unmodified", 1),
        ("first_group_charged", 0),
    ],
)
def test_chunk_cost_ranking_never_discounts_kv(monkeypatch, case, expected):
    monkeypatch.setenv("LIGHTLLM_PD_CHUNK_COST", "0" if case == "unmodified" else "1")
    monkeypatch.setenv("LIGHTLLM_PD_PREFER_FIT", "1")

    def req(n, host=0, dp=-1):
        return SimpleNamespace(
            input_len=n,
            sample_params=SimpleNamespace(suggested_dp_index=dp, disable_prompt_cache=True),
            shm_prompt_ids=np.arange(n),
            get_prompt_ids_numpy=lambda: np.arange(n),
            shm_cur_kv_len=0,
            get_host_cache_match_len=lambda: host,
            get_tuple_tokens=lambda *args: (n, 1),
        )

    args = SimpleNamespace(
        enable_cpu_cache=True, prefill_queue_strategy="cache_srpt", diverse_mode=False, chunked_prefill_size=10
    )
    waiting = [[req(70, 68)], [req(15)]]
    running = []
    new = req(7)
    if case == "host_still_needs_capacity":
        new = req(30, 28)
    if case in ("short_uses_next_step", "long_uses_whole_backlog"):
        running = [req(60, dp=0), req(12, dp=1), req(12, dp=1)]
        waiting = [[], []]
        new = req(23 if case == "long_uses_whole_backlog" else 7)
    if case == "backfill_needs_space_now":
        running = [req(94, dp=0), req(14, dp=1), req(14, dp=1)]
        waiting = [[req(22)], [req(80)]]
    groups = [[new]]
    if case == "first_group_charged":
        waiting = [[req(84, 79)], []]
        groups.insert(0, [req(94)])
    queues = [
        SimpleNamespace(waiting_req_list=w, running_max_req_size=8, max_total_tokens=100, args=args, extend=w.extend)
        for w in waiting
    ]
    balancer = DpCacheAwareBalancer(2, queues, "prefill")
    balancer.assign_reqs_to_dp(SimpleNamespace(reqs=running), groups)
    assert new.sample_params.suggested_dp_index == expected
    assert not groups


@pytest.mark.parametrize("reason", ["release", "abort", "deadline", "priority", "multi", "disabled", "tp", "paused"])
def test_pd_deferred_binding_rechecks_space_and_preserves_groups(monkeypatch, reason):
    from lightllm.server.router.req_queue.dp_base_queue import DpQueue

    args = SimpleNamespace(tp=16, dp=16, enable_cpu_cache=True, diverse_mode=False)
    if reason == "tp":
        args.tp = 32

    def make(n, dp=-1):
        return SimpleNamespace(
            input_len=n,
            shm_cur_kv_len=0,
            shm_prompt_ids=np.arange(n),
            get_prompt_ids_numpy=lambda: np.arange(n),
            get_tuple_tokens=lambda *a: (n, 1),
            is_aborted=False,
            is_paused=reason == "paused",
            router_arrival_time=2.0,
            sample_params=SimpleNamespace(
                max_new_tokens=1,
                suggested_dp_index=dp,
                disable_prompt_cache=False,
                high_priority_request=reason == "priority",
            ),
        )

    def queue():
        w = []
        return SimpleNamespace(
            args=args,
            waiting_req_list=w,
            extend=w.extend,
            max_total_tokens=100,
            running_max_req_size=8,
            get_wait_req_num=lambda: len(w),
        )

    q = DpQueue.__new__(DpQueue)
    q.inner_queues = [queue(), queue()]
    bal = DpCacheAwareBalancer(2, q.inner_queues, "prefill")
    q.dp_balancer = bal
    bal.prefer_fit, bal.defer_binding, bal.cost_aware = True, reason != "disabled", False
    batch = SimpleNamespace(reqs=[make(85, 0), make(95, 1)])
    req = make(30)
    group = [req, make(31)] if reason == "multi" else [req]
    q.reqs_waiting_for_dp_index = groups = [group]
    monkeypatch.setattr("lightllm.server.router.req_queue.dp_balancer.cache_aware.time.monotonic", lambda: 2.1)
    bal.assign_reqs_to_dp(batch, groups)
    assert q.get_wait_req_num() == len(group)
    if reason in ("release", "abort", "deadline"):
        assert groups == [group] and req.sample_params.suggested_dp_index == -1
        if reason == "release":
            small = make(9)
            groups.append([small])
            bal.assign_reqs_to_dp(batch, groups)
            assert groups == [group] and small.sample_params.suggested_dp_index == 0
            batch.reqs.pop()
        elif reason == "abort":
            req.is_aborted = True
        else:
            req.router_arrival_time = 0.1
        bal.assign_reqs_to_dp(batch, groups)
        if reason == "release":
            assert req.sample_params.suggested_dp_index == 1
    assert not groups
    rank = req.sample_params.suggested_dp_index
    assert rank >= 0 and all(r.sample_params.suggested_dp_index == rank for r in group)
    assert q.inner_queues[rank].waiting_req_list == group


@pytest.mark.parametrize("setting,limit,lookahead", [("short8", 8, 48), ("1", 4, 32), ("0", 1, 8)])
def test_pd_short_backfill_boundaries(monkeypatch, setting, limit, lookahead):
    import time
    from lightllm.server.router.req_queue.base_queue import BaseQueue

    monkeypatch.setenv("LIGHTLLM_PD_BOUNDED_BACKFILL", setting)
    for var in ("LIGHTLLM_PD_ADMISSION_STATS", "LIGHTLLM_PD_STAGED_KV_TOKENS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(BaseQueue, "__init__", lambda *a: None)
    q = PDPrefillQueue(None, None, 0, 1)
    q.dp_index, q.dp_size_in_node = 0, 1
    q.max_total_tokens, q.running_max_req_size = 100, 6
    q.args = SimpleNamespace(
        prefill_queue_strategy="cache_srpt", enable_cpu_cache=True, chunked_prefill_size=8, diverse_mode=False
    )
    q.is_busy = lambda: False
    q.filter_aborted_reqs = lambda: None
    q.router = SimpleNamespace(router_statics=SimpleNamespace(ema_req_out_len=10), shared_token_load=MagicMock())

    def req(i, n, hit=0):
        return SimpleNamespace(
            request_id=i,
            input_len=n,
            router_arrival_time=time.monotonic() - 14,
            sample_params=SimpleNamespace(suggested_dp_index=0, high_priority_request=False),
            get_tuple_tokens=lambda *args: (n, 0),
            get_host_cache_match_len=lambda: hit,
        )

    active = Batch(1, [req(-1, 50)], dp_size_in_node=1)
    head = req(0, 60)
    # A large hit still occupies its full KV. A smaller miss needs more than one chunk.
    prefix = [req(1, 50, 48)] + [req(i, 9) for i in range(2, lookahead + 1)]
    tail = [req(i, 18, 11) for i in range(100, 100 + limit + 1)]
    q.waiting_req_list = [head, *prefix, *tail]
    assert q.generate_new_batch(active) is None
    q.waiting_req_list.pop(lookahead)
    head.sample_params.high_priority_request = True
    assert q.generate_new_batch(active) is None
    head.sample_params.high_priority_request = False
    if setting == "1":
        assert q.generate_new_batch(active) is None
        head.router_arrival_time = time.monotonic()
    q.running_max_req_size = 1
    assert q.generate_new_batch(active) is None
    q.running_max_req_size = 6
    for r in tail[:limit]:
        assert q.generate_new_batch(active).reqs == [r]
    assert q.generate_new_batch(active) is None
    assert q.waiting_req_list[0] is head
    assert q.generate_new_batch(None).reqs[0] is head


@pytest.mark.parametrize("chunks", [1, 2, 4])
def test_multi_chunk_backfill_capacity_order_and_bound(monkeypatch, chunks):
    import time
    from lightllm.server.router.req_queue.base_queue import BaseQueue

    monkeypatch.setenv("LIGHTLLM_PD_BOUNDED_BACKFILL", "short8")
    monkeypatch.setenv("LIGHTLLM_PD_BACKFILL_CHUNKS", str(chunks))
    for var in ("LIGHTLLM_PD_ADMISSION_STATS", "LIGHTLLM_PD_STAGED_KV_TOKENS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(BaseQueue, "__init__", lambda *a: None)
    q = PDPrefillQueue(None, None, 0, 1)
    q.dp_index, q.dp_size_in_node = 0, 1
    q.max_total_tokens, q.running_max_req_size = 100, 6
    q.args = SimpleNamespace(
        prefill_queue_strategy="cache_srpt", enable_cpu_cache=True, chunked_prefill_size=8, diverse_mode=False
    )
    q.is_busy = lambda: False
    q.filter_aborted_reqs = lambda: None
    q.router = SimpleNamespace(router_statics=SimpleNamespace(ema_req_out_len=10), shared_token_load=MagicMock())

    def req(i, n, hit=0, out=1):
        return SimpleNamespace(
            request_id=i,
            input_len=n,
            router_arrival_time=time.monotonic(),
            sample_params=SimpleNamespace(suggested_dp_index=0, high_priority_request=False, max_new_tokens=out),
            get_tuple_tokens=lambda *args: (n, 0),
            get_host_cache_match_len=lambda: hit,
        )

    active = Batch(1, [req(-1, 50)], dp_size_in_node=1)
    head = req(0, 60)
    head.sample_params.high_priority_request = True
    # Reject an exact KV fit and a non-PD output. Prioritize single-chunk requests.
    q.waiting_req_list = [head, req(1, 50, 41), req(2, 9, out=2), req(3, 17), req(4, 16), req(5, 8), req(6, 32)]
    assert q.generate_new_batch(active) is None
    head.sample_params.high_priority_request = False
    assert q.generate_new_batch(active).reqs[0].request_id == 5
    if chunks > 1:
        assert q.generate_new_batch(active).reqs[0].request_id == 4
    if chunks == 4:
        assert q.generate_new_batch(active).reqs[0].request_id == 3
        assert q._bypass_count == 3 and q._multi_count == 2
    assert q.generate_new_batch(active) is None
    assert q.waiting_req_list[0] is head
    assert q.generate_new_batch(None).reqs[0] is head
