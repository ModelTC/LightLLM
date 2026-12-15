from types import SimpleNamespace

import pytest

from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs import FinishStatus
from lightllm.server.pd_io_struct import PDDecodeAllocationPolicy
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context
from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy import (
    PREFILL_QUEUE_STRATEGIES,
    PrefillQueueStrategy,
    create_prefill_queue_strategy,
)


@pytest.fixture(autouse=True)
def prefill_model(monkeypatch):
    model = SimpleNamespace(prefill_replay_window=0)
    monkeypatch.setattr(g_infer_context, "backend", SimpleNamespace(model=model))
    return model


def req(
    group_id,
    input_len,
    kv_len=0,
    priority=0,
    router_priority=False,
    total_len=None,
    finish_status=FinishStatus.NO_FINISH,
    infer_aborted=False,
    filter_mark=False,
    wait_pause=False,
    paused=False,
):
    request = InferReq.__new__(InferReq)
    request.req_id = group_id
    request.cur_kv_len = kv_len
    request.mm_input_spans = []
    request.finish_status = FinishStatus(finish_status)
    request.infer_aborted = infer_aborted
    request.filter_mark = filter_mark
    request.wait_pause = wait_pause
    request.paused = paused
    request.shm_req = SimpleNamespace(
        input_len=input_len,
        group_req_id=group_id,
        sample_params=SimpleNamespace(
            high_priority_request=router_priority,
            infer_high_priority=priority,
        ),
    )
    request.get_cur_total_len = lambda: input_len if total_len is None else total_len
    return request


def strategy(name="default", processed_prefill_tokens=0, **args):
    backend = ModeBackend.__new__(ModeBackend)
    backend.args = SimpleNamespace(prefill_queue_strategy=name, **args)
    backend.disable_chunked_prefill = False
    backend.processed_prefill_tokens = processed_prefill_tokens
    backend.batch_max_tokens = 8192
    return create_prefill_queue_strategy(backend)


@pytest.mark.parametrize("name", PREFILL_QUEUE_STRATEGIES)
def test_empty_and_singleton(name):
    policy = strategy(name)
    assert isinstance(policy, PrefillQueueStrategy)
    assert policy.reorder([]) == []
    request = req(1, 10)
    assert policy.reorder([request]) == [request]


@pytest.mark.parametrize(
    "name, expected",
    [
        ("default", [2, 4, 1, 3]),
        ("promote_shortest", [2, 4, 3, 1]),
        ("hrrn", [2, 4, 1, 3]),
    ],
)
def test_ordering_and_input_preservation(name, expected):
    requests = [req(1, 20), req(2, 50, priority=-2), req(3, 102, 100), req(4, 5, priority=-1)]
    original = list(requests)
    result = strategy(name).reorder(requests)
    assert [r.shm_req.group_req_id for r in result] == expected
    assert all(a is b for a, b in zip(requests, original))
    assert sorted(map(id, result)) == sorted(map(id, original))


def test_inference_priority_is_independent_from_router_priority():
    router_high_priority = req(1, 10, priority=0, router_priority=True)
    infer_high_priority = req(2, 10, priority=-1, router_priority=False)

    assert strategy().reorder([router_high_priority, infer_high_priority]) == [
        infer_high_priority,
        router_high_priority,
    ]


def test_promote_shortest_clamps_remaining_tokens_and_preserves_ties():
    requests = [req(9, 5, 6), req(8, 5, 10), req(7, 5, 5), req(6, 10, 8), req(1, 2)]
    assert strategy("promote_shortest").reorder(requests) == requests


def test_promote_shortest_ignores_finished_request_when_selecting_shortest():
    finished = req(1, 5, kv_len=5, finish_status=FinishStatus.FINISHED_LENGTH)
    long_request = req(2, 20)
    short_request = req(3, 2)

    assert strategy("promote_shortest").reorder([finished, long_request, short_request], no_decode=True) == [
        short_request,
        long_request,
        finished,
    ]


def test_promote_shortest_preserves_arrival_order_for_equal_positive_remaining_tokens():
    long_request = req(1, 20)
    first_short = req(3, 10, kv_len=8)
    second_short = req(2, 2)

    assert strategy("promote_shortest").reorder([long_request, first_short, second_short]) == [
        first_short,
        long_request,
        second_short,
    ]


@pytest.mark.parametrize("name", PREFILL_QUEUE_STRATEGIES)
@pytest.mark.parametrize("mode", [{}, {"no_decode": True}, {"strict_prefill": True}])
def test_finished_aborted_and_cleanup_requests_stay_last(name, mode):
    finished_normal = req(9, 5, kv_len=5, finish_status=FinishStatus.FINISHED_LENGTH)
    finished_high = req(8, 2, priority=-10, finish_status=FinishStatus.FINISHED_STOP)
    finished_decode = req(7, 5, kv_len=4, finish_status=FinishStatus.FINISHED_ERROR)
    aborted = req(6, 2, priority=-10, infer_aborted=True)
    cleanup = req(5, 5, kv_len=4, filter_mark=True)
    long_request = req(1, 20)
    short_request = req(2, 2)
    high_priority = req(3, 100, priority=-1)
    decode = req(4, 5, kv_len=4)
    active = [long_request, short_request, high_priority, decode]
    finished = [finished_normal, finished_high, finished_decode, aborted, cleanup]
    requests = [
        finished_normal,
        long_request,
        finished_high,
        short_request,
        finished_decode,
        high_priority,
        aborted,
        decode,
        cleanup,
    ]
    original = list(requests)
    policy = strategy(name)

    expected_active = policy.reorder(active, **mode)
    result = policy.reorder(requests, **mode)

    assert result == expected_active + finished
    assert all(a is b for a, b in zip(requests, original))
    assert sorted(map(id, result)) == sorted(map(id, original))
    for request in finished:
        assert not hasattr(request, "arrival_processed_prefill_tokens")
        assert not hasattr(request, "uncached_prefill_tokens")


@pytest.mark.parametrize("name", PREFILL_QUEUE_STRATEGIES)
def test_all_finished_requests_preserve_arrival_order(name):
    requests = [
        req(6, 2, finish_status=FinishStatus.FINISHED_ABORTED),
        req(5, 5, kv_len=5, finish_status=FinishStatus.FINISHED_LENGTH),
        req(4, 10, priority=-10, finish_status=FinishStatus.FINISHED_STOP),
        req(3, 5, kv_len=4, infer_aborted=True),
        req(2, 2, filter_mark=True),
        req(1, 5, kv_len=4, finish_status=FinishStatus.FINISHED_PD_DECODE_CAPACITY),
    ]

    assert strategy(name).reorder(requests) == requests


@pytest.mark.parametrize("pause_state", ["wait_pause", "paused"])
def test_promote_shortest_ignores_paused_request_when_selecting_shortest(pause_state):
    suspended = req(1, 2, **{pause_state: True})
    long_request = req(2, 20)
    short_request = req(3, 5)

    assert strategy("promote_shortest").reorder([suspended, long_request, short_request]) == [
        short_request,
        long_request,
        suspended,
    ]
    assert getattr(suspended, pause_state) is True


@pytest.mark.parametrize("name", PREFILL_QUEUE_STRATEGIES)
@pytest.mark.parametrize("mode", [{}, {"no_decode": True}, {"strict_prefill": True}])
def test_paused_requests_keep_arrival_order_at_tail(name, mode):
    paused_high = req(5, 2, priority=-10, paused=True)
    waiting = req(6, 5, kv_len=4, wait_pause=True)
    paused_normal = req(4, 2, paused=True)
    finished = req(7, 5, finish_status=FinishStatus.FINISHED_STOP)
    active = [req(1, 20), req(2, 5), req(3, 100, priority=-1)]
    requests = [paused_high, active[0], waiting, active[1], finished, paused_normal, active[2]]
    original = list(requests)
    policy = strategy(name)

    assert policy.reorder(requests, **mode) == policy.reorder(active, **mode) + [
        paused_high,
        waiting,
        finished,
        paused_normal,
    ]
    assert all(a is b for a, b in zip(requests, original))


@pytest.mark.parametrize("pause_state", ["wait_pause", "paused"])
def test_hrrn_initializes_paused_request_only_after_recovery(pause_state):
    suspended = req(1, 100, **{pause_state: True})
    active = req(2, 20)
    policy = strategy("hrrn", processed_prefill_tokens=1000)

    assert policy.reorder([suspended, active]) == [active, suspended]
    assert not hasattr(suspended, "arrival_processed_prefill_tokens")
    assert not hasattr(suspended, "uncached_prefill_tokens")

    setattr(suspended, pause_state, False)
    suspended.cur_kv_len = 90
    policy.backend.processed_prefill_tokens = 2000
    assert policy.reorder([suspended, active]) == [active, suspended]
    assert suspended.arrival_processed_prefill_tokens == 2000
    assert suspended.uncached_prefill_tokens == 10


def test_hrrn_preserves_existing_aging_snapshot_across_pause_and_recovery():
    request = req(1, 100)
    policy = strategy("hrrn", processed_prefill_tokens=1000)
    policy.reorder([request])

    request.paused = True
    request.cur_kv_len = 0
    policy.backend.processed_prefill_tokens = 2000
    assert policy.reorder([request]) == [request]
    assert request.paused is True

    request.paused = False
    request.cur_kv_len = 90
    policy.backend.processed_prefill_tokens = 3000
    assert policy.reorder([request]) == [request]
    assert request.arrival_processed_prefill_tokens == 1000
    assert request.uncached_prefill_tokens == 100


def test_promote_shortest_keeps_high_priority_requests_first():
    long_high_priority = req(1, 1000, priority=-1)
    short_normal_priority = req(2, 2, priority=0)

    assert strategy("promote_shortest").reorder([short_normal_priority, long_high_priority]) == [
        long_high_priority,
        short_normal_priority,
    ]


def test_promote_shortest_preserves_high_priority_arrival_order():
    first_high_priority = req(1, 100, priority=-1)
    second_high_priority = req(2, 100, priority=-2)

    assert strategy("promote_shortest").reorder([first_high_priority, second_high_priority]) == [
        first_high_priority,
        second_high_priority,
    ]


def test_promote_shortest_moves_only_one_normal_request_and_preserves_other_order():
    first_normal = req(1, 20)
    shortest_normal = req(2, 2)
    third_normal = req(3, 10)
    fourth_normal = req(4, 5)

    assert strategy("promote_shortest").reorder([first_normal, shortest_normal, third_normal, fourth_normal]) == [
        shortest_normal,
        first_normal,
        third_normal,
        fourth_normal,
    ]


def test_hrrn_prioritizes_short_work_for_equally_aged_requests():
    requests = [req(1, 100), req(2, 10), req(3, 2)]
    policy = strategy("hrrn")
    policy.reorder(requests)
    policy.backend.processed_prefill_tokens = 1000

    assert policy.reorder(requests) == [
        requests[2],
        requests[1],
        requests[0],
    ]


def test_hrrn_aging_allows_long_request_to_overtake_new_short_request():
    long_old = req(1, 100)
    short_new = req(2, 2)
    policy = strategy("hrrn")
    policy.reorder([long_old])
    policy.backend.processed_prefill_tokens = 100_000

    assert policy.reorder([short_new, long_old]) == [
        long_old,
        short_new,
    ]


def test_hrrn_aging_starts_at_first_sort_and_survives_later_sorts():
    long_request = req(1, 100)
    short_request = req(2, 2)
    requests = [short_request, long_request]
    policy = strategy("hrrn", processed_prefill_tokens=1000)

    # 首轮两个请求的等待量均为零，使用请求 ID 打破平局。
    assert policy.reorder(requests) == [long_request, short_request]
    policy.backend.processed_prefill_tokens = 2000
    # 后续排序保留首次快照，等龄请求中短请求的响应比更高。
    assert policy.reorder(requests) == [short_request, long_request]


def test_hrrn_ages_pd_continuation_since_last_published_page():
    long_request = req(1, 192293, kv_len=8192)
    cached_request = req(2, 192293, kv_len=8192)
    short_request = req(3, 1024)
    policy = strategy("hrrn", processed_prefill_tokens=980000)
    policy.backend.args.chunked_prefill_size = 8192
    policy.reorder([long_request, cached_request], no_decode=True)
    policy.backend.processed_prefill_tokens = 999488
    policy.reorder([short_request], no_decode=True)

    policy.backend.processed_prefill_tokens = 1000000
    requests = [cached_request, long_request, short_request]
    assert policy.reorder(requests, no_decode=True) == [short_request, long_request, cached_request]

    long_request.pd_resume_processed_tokens = 991808
    assert policy.reorder(requests, no_decode=True) == [long_request, short_request, cached_request]

    long_request.pd_resume_processed_tokens = 1000000
    assert policy.reorder(requests, no_decode=True) == [short_request, long_request, cached_request]


def test_hrrn_binds_uncached_tokens_once_and_uses_request_id_tiebreaker():
    less_cached = req(2, 100, kv_len=0)
    equally_cached_later_id = req(3, 100, kv_len=90)
    more_cached = req(1, 100, kv_len=90)
    policy = strategy("hrrn")

    requests = [less_cached, equally_cached_later_id, more_cached]
    policy.reorder(requests)
    policy.backend.processed_prefill_tokens = 1000
    assert policy.reorder(requests) == [more_cached, equally_cached_later_id, less_cached]
    assert [request.uncached_prefill_tokens for request in requests] == [100, 10, 10]

    less_cached.cur_kv_len = 95
    more_cached.cur_kv_len = 0
    policy.backend.processed_prefill_tokens = 2000
    assert policy.reorder(requests) == [more_cached, equally_cached_later_id, less_cached]


@pytest.mark.parametrize("mm_spans, cost", [([], 160), ([(3900, 4040)], 228)])
def test_hrrn_charges_cached_window_replay(prefill_model, mm_spans, cost):
    prefill_model.prefill_replay_window = 128
    cached = req(1, 4128, kv_len=4096)
    cached.mm_input_spans = mm_spans
    uncached = req(2, 128)
    policy = strategy("hrrn")
    policy.reorder([cached, uncached], no_decode=True)
    policy.backend.processed_prefill_tokens = 8192

    assert policy.reorder([cached, uncached], no_decode=True) == [uncached, cached]
    assert cached.uncached_prefill_tokens == cost
    assert uncached.uncached_prefill_tokens == 128


def test_hrrn_keeps_internal_high_priority_requests_first():
    shortest_normal = req(1, 2, priority=0)
    long_high_priority = req(2, 1000, priority=-1)

    assert strategy("hrrn", processed_prefill_tokens=1000).reorder([shortest_normal, long_high_priority]) == [
        long_high_priority,
        shortest_normal,
    ]


def test_hrrn_resume_promotes_one_published_continuation_per_token_interval():
    high = req(1, 1024, priority=-1)
    short = req(2, 512)
    cached = req(3, 65536, kv_len=8192)
    older = req(4, 131072, kv_len=8192)
    newer = req(5, 131072, kv_len=8192)
    older.pd_resume_processed_tokens = 0
    newer.pd_resume_processed_tokens = 1024

    policy = strategy("hrrn_resume")
    policy.backend.args.chunked_prefill_size = 8192
    policy.backend.batch_max_tokens = 8192
    requests = [short, cached, newer, high, older]
    policy.reorder(requests, no_decode=True)

    policy.backend.processed_prefill_tokens = 4 * 8192 - 1
    assert policy.reorder(requests, no_decode=True)[:2] == [high, short]
    policy.backend.processed_prefill_tokens += 1025
    assert policy.reorder(requests, no_decode=True)[:3] == [high, older, short]

    # The other continuation is overdue but the next priority opportunity
    # opens only after the rank advances another four batches' worth of tokens.
    older.pd_resume_processed_tokens = policy.backend.processed_prefill_tokens + 8192
    policy.backend.processed_prefill_tokens += 4 * 8192 - 1
    assert policy.reorder(requests, no_decode=True)[:2] == [high, short]
    policy.backend.processed_prefill_tokens += 1
    assert policy.reorder(requests, no_decode=True)[:3] == [high, newer, short]


def test_last_chunk_reorders_only_full_continuations_and_still_progresses_oldest():
    chunk = 8192
    args = dict(run_mode="prefill", chunked_prefill_size=chunk)
    early = strategy("hrrn_resume", 3 * chunk, pd_decode_allocation_policy="early", **args)
    last = strategy("hrrn_resume", 3 * chunk, pd_decode_allocation_policy="last_chunk", **args)
    for policy in (early, last):
        policy.backend.batch_max_tokens = chunk

    high = req(1, 300, priority=-1)
    far = req(2, 9 * chunk, kv_len=chunk)
    near = req(3, 3 * chunk, kv_len=chunk)
    boundary = req(4, 9 * chunk, kv_len=chunk)
    # Next chunk stops early for a checkpoint, despite the long remaining prompt.
    boundary.prefill_chunk_end = chunk + 256
    first = req(5, 5 * chunk)
    short = req(6, chunk + 1, kv_len=chunk)
    requests = [far, near, boundary, first, short, high]
    for request in requests:
        request.args = last.backend.args
        request.shm_req.sample_params.pd_decode_allocation_policy = PDDecodeAllocationPolicy.LAST_CHUNK
        request.arrival_processed_prefill_tokens = 0
    far.pd_resume_processed_tokens = 0
    near.pd_resume_processed_tokens = 2 * chunk
    boundary.pd_resume_processed_tokens = chunk
    short.pd_resume_processed_tokens = chunk

    before = early.reorder(requests, no_decode=True)
    expected = before.copy()
    i, j = before.index(far), before.index(near)
    assert i < j
    expected[i], expected[j] = near, far
    assert last.reorder(requests, no_decode=True) == expected

    last.backend.processed_prefill_tokens = 4 * chunk
    assert last.reorder(requests, no_decode=True)[:2] == [high, far]


@pytest.mark.parametrize("name", PREFILL_QUEUE_STRATEGIES)
def test_decode_requests_stay_left_and_are_not_reordered(name):
    decode_normal = req(1, 5, kv_len=4, priority=0)
    prefill_high = req(2, 100, priority=-2)
    decode_high = req(3, 5, kv_len=4, priority=-10)
    prefill_normal = req(4, 2, priority=0)

    assert strategy(name).reorder([decode_normal, prefill_normal, decode_high, prefill_high]) == [
        decode_normal,
        decode_high,
        prefill_high,
        prefill_normal,
    ]


def test_no_decode_and_strict_prefill_match_backend_classification_rules():
    boundary_req = req(1, 5, kv_len=4, priority=0)
    high_priority_prefill = req(2, 10, priority=-1)

    policy = strategy()
    assert policy.reorder([boundary_req, high_priority_prefill]) == [boundary_req, high_priority_prefill]
    assert policy.reorder([boundary_req, high_priority_prefill], no_decode=True) == [
        high_priority_prefill,
        boundary_req,
    ]
    assert policy.reorder([boundary_req, high_priority_prefill], strict_prefill=True) == [
        high_priority_prefill,
        boundary_req,
    ]


@pytest.mark.parametrize("name", PREFILL_QUEUE_STRATEGIES)
def test_cli_strategy_selection(name):
    args = make_argument_parser().parse_args(["--prefill_queue_strategy", name])
    backend = SimpleNamespace(args=args)
    policy = create_prefill_queue_strategy(backend)
    assert isinstance(policy, PREFILL_QUEUE_STRATEGIES[name])
    assert policy.backend is backend


def test_cli_default_and_invalid_strategy():
    parser = make_argument_parser()
    assert parser.parse_args([]).prefill_queue_strategy == "auto"
    assert parser.parse_args(["--prefill_queue_strategy", "auto"]).prefill_queue_strategy == "auto"
    assert set(PREFILL_QUEUE_STRATEGIES) == {"default", "promote_shortest", "hrrn", "hrrn_resume", "cache_srpt"}
    for name in ("unknown", "none"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--prefill_queue_strategy", name])
        with pytest.raises(ValueError, match="Unknown prefill queue strategy"):
            strategy(name)


def test_strategy_base_is_abstract():
    with pytest.raises(TypeError):
        PrefillQueueStrategy(SimpleNamespace())


def test_cache_srpt_counts_replay_and_breaks_equal_cost_by_prefix_then_id(prefill_model):
    policy = strategy("cache_srpt")
    prefill_model.prefill_replay_window = 128
    warm = req(4, 8193, kv_len=8192)
    cold = req(1, 100)
    high = req(8, 30000, priority=-1)
    same = req(2, 8193, kv_len=8192)
    near = req(3, 4097, kv_len=4096)
    far = req(0, 262144, kv_len=8192)
    assert policy.reorder([far, warm, near, high, same, cold], no_decode=True) == [high, cold, same, warm, near, far]


def test_cache_srpt_guards_first_and_continuation_without_charging_blocked_round():
    policy = strategy("cache_srpt")
    high = req(7, 999, priority=-1)
    first = req(1, 100000)
    ongoing = req(2, 98000, kv_len=8192)
    ongoing.pd_resume_processed_tokens = 0
    assert policy.reorder([first, ongoing], no_decode=True) == [ongoing, first]
    policy.backend.processed_prefill_tokens = 4 * 8192
    small = req(3, 128)
    batch = [small, first, ongoing, high]
    for _ in range(2):
        assert policy.reorder(batch, no_decode=True) == [high, first, small, ongoing]
    first.cur_kv_len = 8192
    first.pd_resume_processed_tokens = policy.backend.processed_prefill_tokens
    assert policy.reorder(batch, no_decode=True)[:2] == [high, small]
    policy.backend.processed_prefill_tokens += 4 * 8192
    assert policy.reorder(batch, no_decode=True)[:2] == [high, ongoing]
