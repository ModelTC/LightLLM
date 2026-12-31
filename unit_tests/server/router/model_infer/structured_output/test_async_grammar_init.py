from concurrent.futures import Future
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import xgrammar as xgr

from lightllm.server.core.objs import FinishStatus
from lightllm.server.pd_io_struct import PDChunckedTransTaskRet
from lightllm.server.router.model_infer.infer_batch import InferReq, InferenceContext, g_infer_context
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.structured_output.state import ConstraintState
from lightllm.server.router.model_infer.structured_output.state_factory import (
    OutputConstraintStateFactory,
    _DigestGrammarCache,
)


def _make_constraint_params(
    has_constraint: bool = True,
    has_grammar: bool = True,
    prev_out_len: int = 0,
):
    return SimpleNamespace(
        has_constraint=lambda: has_constraint,
        has_grammar_constraint=lambda: has_grammar,
        pd_previous_output_len=prev_out_len,
        guided_reasoning_end=SimpleNamespace(to_list=list),
        thinking_token_budget=-1,
    )


def _make_infer_req(
    req_id: int,
    *,
    future: Future = None,
    infer_aborted: bool = False,
    filter_mark: bool = False,
) -> InferReq:
    req = object.__new__(InferReq)
    req.req_id = req_id
    req.req_idx = req_id
    req.cur_output_len = 0
    req.infer_aborted = infer_aborted
    req.filter_mark = filter_mark
    req.pd_task_num = 1
    req.pd_task_success_num = 0
    req.pd_task_failed_num = 0
    req.finish_status = FinishStatus()
    req.output_constraint = None
    req.output_constraint_future = future
    req.pending_first_gen_token = None
    req.cpu_cache_load_task_status = InferReq._CpuCacheTaskStatus.NOT_STARTED
    req.cpu_cache_offload_task_status = InferReq._CpuCacheTaskStatus.NOT_STARTED
    return req


def _make_backend(
    *,
    enable_cpu_cache: bool = False,
    dp_world_size: int = 1,
    is_pd_decode_mode: bool = False,
    req_to_next_token_ids: torch.Tensor = None,
) -> ModeBackend:
    backend = object.__new__(ModeBackend)
    backend.args = SimpleNamespace(enable_cpu_cache=enable_cpu_cache)
    backend.dp_world_size = dp_world_size
    backend._grammar_ready_sync_group = object() if dp_world_size > 1 else None
    backend.is_pd_decode_mode = is_pd_decode_mode
    backend.is_master_in_dp = True
    backend.eos_id = [1]
    if req_to_next_token_ids is not None:
        backend.model = SimpleNamespace(
            req_manager=SimpleNamespace(
                req_sampling_params_manager=SimpleNamespace(req_to_next_token_ids=req_to_next_token_ids)
            )
        )
    return backend


def test_submit_create_state_sync_fast_paths_do_not_spawn_executor():
    factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=32, eos_ids=[1])
    try:
        sp_none = SimpleNamespace(
            shm_param=SimpleNamespace(
                constraint_out_params=_make_constraint_params(has_constraint=False, has_grammar=False)
            )
        )
        assert factory.submit_create_state(shm_req=SimpleNamespace(), sampling_params=sp_none) == (None, None)
        assert factory._executor is None

        budget_state = ConstraintState(matcher=None, in_reasoning=True, error=None)
        factory.create_state = lambda **_kwargs: budget_state
        sp_budget = SimpleNamespace(
            shm_param=SimpleNamespace(
                constraint_out_params=_make_constraint_params(has_constraint=True, has_grammar=False)
            )
        )
        assert factory.submit_create_state(shm_req=SimpleNamespace(), sampling_params=sp_budget) == (budget_state, None)
        assert factory._executor is None
    finally:
        factory.close()


def test_submit_create_state_nonblocking_and_filter_not_ready_reqs():
    release = threading.Event()
    started = threading.Event()
    factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=32, eos_ids=[1])
    expected_state = ConstraintState(matcher=None, in_reasoning=False, error=None)

    def slow_create_state(shm_req, sampling_params):
        started.set()
        release.wait(timeout=5.0)
        return expected_state

    factory.create_state = slow_create_state
    sp = SimpleNamespace(shm_param=SimpleNamespace(constraint_out_params=_make_constraint_params()))
    try:
        t0 = time.perf_counter()
        state, fut = factory.submit_create_state(shm_req=SimpleNamespace(input_len=10), sampling_params=sp)
        submit_ms = (time.perf_counter() - t0) * 1000.0
        assert state is None
        assert fut is not None
        assert submit_ms < 50.0
        assert started.wait(timeout=5.0)

        req_slow = _make_infer_req(req_id=1, future=fut)
        req_fast = _make_infer_req(req_id=2)
        backend = _make_backend()

        with patch.object(g_infer_context, "requests_mapping", {1: req_slow, 2: req_fast}):
            assert backend._filter_not_ready_reqs([1, 2]) == [req_fast]
            assert req_slow.output_constraint is None

            release.set()
            fut.result(timeout=5.0)
            assert backend._filter_not_ready_reqs([1, 2]) == [req_slow, req_fast]
            assert req_slow.output_constraint is expected_state
            assert req_slow.output_constraint_future is None
    finally:
        release.set()
        factory.close()


def test_digest_cache_single_flight_parallel_distinct_eviction_and_error_recovery():
    same_started = threading.Event()
    same_release = threading.Event()
    same_calls = []

    def loader_same(payload: bytes):
        same_calls.append(len(payload))
        same_started.set()
        same_release.wait(timeout=5.0)
        return SimpleNamespace(memory_size_bytes=4096, tag=payload[:4])

    cache = _DigestGrammarCache(loader=loader_same, max_cache_bytes=8192, max_entry_bytes=8192)
    p1 = b"aaaa" + b"x" * 4096
    p2 = b"bbbb" + b"y" * 4096
    p3 = b"cccc" + b"z" * 4096

    results = [None, None]
    t1 = threading.Thread(target=lambda: results.__setitem__(0, cache(p1)))
    t2 = threading.Thread(target=lambda: results.__setitem__(1, cache(bytes(p1))))
    t1.start()
    assert same_started.wait(timeout=5.0)
    t2.start()
    time.sleep(0.02)
    same_release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert len(same_calls) == 1
    assert results[0] is results[1]

    # LRU eviction under max_cache_bytes=8192 (holds 2 entries of 4096 bytes each).
    g2 = cache(p2)
    assert cache(p1) is results[0]
    g3 = cache(p3)
    assert g2 is not g3
    assert len(cache._cache) == 2
    assert cache(p1) is results[0]
    assert len(same_calls) == 3

    # Distinct keys run in parallel outside the cache lock.
    barrier = threading.Barrier(2, timeout=5.0)
    parallel_cache = _DigestGrammarCache(
        loader=lambda payload: (barrier.wait(), SimpleNamespace(memory_size_bytes=4096))[1],
        max_cache_bytes=16384,
        max_entry_bytes=8192,
    )
    pa = b"1111" + b"a" * 4096
    pb = b"2222" + b"b" * 4096
    ta = threading.Thread(target=parallel_cache, args=(pa,))
    tb = threading.Thread(target=parallel_cache, args=(pb,))
    ta.start()
    tb.start()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    assert len(parallel_cache._cache) == 2

    # Failing loader clears _inflight so waiting thread recovers cleanly.
    fail_started = threading.Event()
    fail_release = threading.Event()
    attempts = [0]

    def flaky_loader(_payload: bytes):
        attempts[0] += 1
        if attempts[0] == 1:
            fail_started.set()
            fail_release.wait(timeout=5.0)
            raise RuntimeError("transient deser failure")
        return SimpleNamespace(memory_size_bytes=4096, ok=True)

    flaky_cache = _DigestGrammarCache(loader=flaky_loader, max_cache_bytes=8192, max_entry_bytes=8192)
    err_holder = []
    ok_holder = []

    def run_first():
        try:
            flaky_cache(p1)
        except RuntimeError as exc:
            err_holder.append(exc)

    def run_second():
        ok_holder.append(flaky_cache(p1))

    tf1 = threading.Thread(target=run_first)
    tf2 = threading.Thread(target=run_second)
    tf1.start()
    assert fail_started.wait(timeout=5.0)
    tf2.start()
    time.sleep(0.02)
    fail_release.set()
    tf1.join(timeout=5.0)
    tf2.join(timeout=5.0)
    assert len(err_holder) == 1
    assert len(ok_holder) == 1 and ok_holder[0].ok is True
    assert flaky_cache._inflight == {}


def test_async_exception_converts_to_error_constraint_state():
    fut = Future()
    fut.set_exception(RuntimeError("corrupted grammar payload"))
    req = _make_infer_req(req_id=10, future=fut)
    backend = _make_backend()

    with patch.object(g_infer_context, "requests_mapping", {10: req}):
        ready = backend._filter_not_ready_reqs([10])

    assert ready == [req]
    assert req.output_constraint_future is None
    assert req.output_constraint is not None
    assert req.output_constraint.matcher is None
    assert "corrupted grammar payload" in req.output_constraint.error
    assert req.output_constraint.is_terminated()


def test_aborted_request_cancels_queued_future_and_waits_for_running_future():
    # 1) Queued (unstarted) future cancels immediately when request is aborted.
    queued_fut = Future()
    req_queued = _make_infer_req(req_id=1, future=queued_fut, infer_aborted=True)
    backend = _make_backend()

    with patch.object(g_infer_context, "requests_mapping", {1: req_queued}):
        ready = backend._filter_not_ready_reqs([1])

    assert ready == [req_queued]
    assert queued_fut.cancelled()
    assert req_queued.output_constraint_future is None
    assert req_queued.output_constraint is None

    # 2) Actively running future cannot be cancelled; request stays not-ready until done to protect shm_req.
    running_fut = Future()
    assert running_fut.set_running_or_notify_cancel() is True
    req_running = _make_infer_req(req_id=2, future=running_fut, infer_aborted=True)

    with patch.object(g_infer_context, "requests_mapping", {2: req_running}):
        assert backend._filter_not_ready_reqs([2]) == []
        assert req_running.output_constraint_future is running_fut

        # Attempting to release shm_req while future is still pending must fail fast.
        ctx = InferenceContext(
            req_manager=SimpleNamespace(free=lambda *_args: None),
            att_state_manager=SimpleNamespace(full_att_allocator=SimpleNamespace(free=lambda _x: None)),
            requests_mapping={2: req_running},
            shm_req_manager=SimpleNamespace(put_back_req_obj=lambda _req: None),
        )
        ctx.infer_req_ids = [2]
        ctx.args = SimpleNamespace(diverse_mode=False)
        ctx.backend = SimpleNamespace(is_master_in_dp=False)
        ctx.free_a_req_mem = lambda *_args: None
        req_running.shm_req = SimpleNamespace()
        with pytest.raises(AssertionError, match="async output constraint init is running"):
            ctx._filter([2], modify_shm_finish_state=False)

        expected = ConstraintState(matcher=None, in_reasoning=False, error=None)
        running_fut.set_result(expected)
        assert backend._filter_not_ready_reqs([2]) == [req_running]
        assert req_running.output_constraint_future is None


def test_pd_decode_defers_first_gen_token_until_async_grammar_ready_and_commits():
    committed = []

    class _FakeConstraint:
        error = None

        def commit(self, tok_id: int) -> None:
            committed.append(tok_id)

        def is_terminated(self) -> bool:
            return False

    fut = Future()
    req = _make_infer_req(req_id=42, future=fut)
    req.req_idx = 0
    req_to_next_token_ids = torch.zeros((2, 1), dtype=torch.int64)
    backend = _make_backend(is_pd_decode_mode=True, req_to_next_token_ids=req_to_next_token_ids)
    ret = PDChunckedTransTaskRet(
        request_id=42,
        start_kv_index=0,
        end_kv_index=256,
        has_error=False,
        first_gen_token_id=1234,
        first_gen_token_logprob=-0.5,
    )
    backend.shm_pd_trans_io_buffer = SimpleNamespace(read_obj=lambda: [ret], sub_state=lambda: None)

    published = []

    def fake_handle(self_pack, **kwargs):
        published.append((kwargs["next_token_id"], self_pack.req_obj.output_constraint))
        self_pack.req_obj.output_constraint.commit(kwargs["next_token_id"])

    with (
        patch.object(g_infer_context, "requests_mapping", {42: req}),
        patch(
            "lightllm.server.router.model_infer.mode_backend.base_backend.InferReqUpdatePack.handle",
            new=fake_handle,
        ),
    ):
        backend._read_pd_trans_io_buffer_and_update_req_status()
        assert req.pd_task_success_num == 1
        assert req.cur_output_len == 0
        assert published == []
        assert committed == []
        assert req.pending_first_gen_token == (1234, -0.5)
        assert backend._filter_not_ready_reqs([42]) == []

        constraint = _FakeConstraint()
        fut.set_result(constraint)
        ready = backend._filter_not_ready_reqs([42])
        assert ready == [req]
        assert req.output_constraint is constraint
        assert req.output_constraint_future is None
        assert req.cur_output_len == 1
        assert req.pending_first_gen_token is None
        assert int(req_to_next_token_ids[0, 0].item()) == 1234
        assert published == [(1234, constraint)]
        assert committed == [1234]


def test_pd_decode_drops_deferred_first_gen_token_if_aborted_before_grammar_ready():
    fut = Future()
    req = _make_infer_req(req_id=43, future=fut)
    req.req_idx = 0
    req_to_next_token_ids = torch.zeros((2, 1), dtype=torch.int64)
    backend = _make_backend(is_pd_decode_mode=True, req_to_next_token_ids=req_to_next_token_ids)
    ret = PDChunckedTransTaskRet(
        request_id=43,
        start_kv_index=0,
        end_kv_index=256,
        has_error=False,
        first_gen_token_id=999,
        first_gen_token_logprob=-0.2,
    )
    backend.shm_pd_trans_io_buffer = SimpleNamespace(read_obj=lambda: [ret], sub_state=lambda: None)

    with (
        patch.object(g_infer_context, "requests_mapping", {43: req}),
        patch("lightllm.server.router.model_infer.mode_backend.base_backend.InferReqUpdatePack.handle") as handle_mock,
    ):
        backend._read_pd_trans_io_buffer_and_update_req_status()
        assert req.pending_first_gen_token == (999, -0.2)
        req.infer_aborted = True
        ready = backend._filter_not_ready_reqs([43])
        assert ready == [req]
        assert req.pending_first_gen_token is None
        assert req.cur_output_len == 0
        handle_mock.assert_not_called()


def test_multi_rank_tp_synchronizes_readiness_with_gloo_min_reduce():
    fut = Future()
    constraint = ConstraintState(matcher=None, in_reasoning=False, error=None)
    fut.set_result(constraint)
    req = _make_infer_req(req_id=7, future=fut)
    req.req_idx = 0
    req.pending_first_gen_token = (55, -0.1)
    req_to_next_token_ids = torch.zeros((2, 1), dtype=torch.int64)
    backend = _make_backend(dp_world_size=2, is_pd_decode_mode=True, req_to_next_token_ids=req_to_next_token_ids)

    peer_ready = [0]
    reduce_calls = []

    def fake_all_reduce(tensor: torch.Tensor, op=None, group=None):
        reduce_calls.append((tensor.tolist(), op, group))
        tensor.fill_(min(int(tensor[0].item()), peer_ready[0]))

    with (
        patch.object(g_infer_context, "requests_mapping", {7: req}),
        patch(
            "lightllm.server.router.model_infer.mode_backend.base_backend.dist.all_reduce",
            side_effect=fake_all_reduce,
        ),
        patch("lightllm.server.router.model_infer.mode_backend.base_backend.InferReqUpdatePack.handle") as handle_mock,
    ):
        # Peer rank is NOT ready yet -> local rank must NOT finalize or publish first token.
        assert backend._filter_not_ready_reqs([7]) == []
        assert req.output_constraint_future is fut
        assert req.output_constraint is None
        assert req.pending_first_gen_token == (55, -0.1)
        handle_mock.assert_not_called()
        assert len(reduce_calls) == 1

        # Peer rank becomes ready -> both ranks finalize and publish in lockstep.
        peer_ready[0] = 1
        assert backend._filter_not_ready_reqs([7]) == [req]
        assert req.output_constraint is constraint
        assert req.output_constraint_future is None
        assert req.pending_first_gen_token is None
        assert req.cur_output_len == 1
        handle_mock.assert_called_once()

        # Once no pending grammar futures remain, _filter_not_ready_reqs skips all_reduce completely.
        assert backend._filter_not_ready_reqs([7]) == [req]
        assert len(reduce_calls) == 2


def test_real_xgrammar_async_deserialization_end_to_end():
    tok_info = xgr.TokenizerInfo([bytes([i]) for i in range(256)] + [b"<eos>"], stop_token_ids=[255])
    payload = xgr.GrammarCompiler(tok_info).compile_regex("ab").serialize_json().encode("utf-8")

    factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=257, eos_ids=[255])
    factory.tokenizer_info = tok_info
    factory.get_grammar._min_cache_entry_bytes = 0
    try:
        shm_req = SimpleNamespace(
            input_len=4,
            get_compiled_grammar=lambda: payload,
            shm_prompt_ids=SimpleNamespace(arr=[0, 1, 2, 3]),
        )
        sp = SimpleNamespace(shm_param=SimpleNamespace(constraint_out_params=_make_constraint_params()))
        state, fut = factory.submit_create_state(shm_req=shm_req, sampling_params=sp)
        assert state is None
        assert fut is not None
        res = fut.result(timeout=5.0)
        assert res.error is None
        assert res.matcher is not None
        assert res.matcher.accept_token(ord("a"))
        assert res.matcher.accept_token(ord("b"))
        assert res.matcher.accept_token(255)
        assert res.is_terminated()
        assert len(factory.get_grammar._cache) == 1
    finally:
        factory.close()
