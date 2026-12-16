from types import MethodType, SimpleNamespace

import pytest
import torch

from lightllm.server.router.model_infer.mode_backend import generic_pre_process
from lightllm.common.req_manager import ReqManager
from lightllm.server.router.model_infer import infer_batch
from lightllm.server.router.model_infer.infer_batch import InferReq, InferenceContext
from lightllm.server.router.model_infer.mode_backend import base_backend


class _FakeMemManager:
    page_size = 4

    def __init__(self):
        self.next_index = 0
        self.alloc_sizes = []

    def alloc(self, size):
        self.alloc_sizes.append(size)
        result = torch.arange(self.next_index, self.next_index + size, dtype=torch.int32)
        self.next_index += size
        return result


def test_bind_mem_manager_initializes_hold_request_with_reserved_page():
    req_manager = ReqManager.__new__(ReqManager)
    req_manager.HOLD_REQUEST_ID = 2
    req_manager.req_list = SimpleNamespace(is_all_free=lambda: True)
    req_manager.req_to_token_indexs = torch.full((3, 8), -1, dtype=torch.int32)
    mem_manager = SimpleNamespace(page_size=4, HOLD_TOKEN_MEMINDEXES=(100, 101, 102, 103))

    req_manager.bind_mem_manager(mem_manager)

    assert req_manager.mem_manager is mem_manager
    assert req_manager.req_to_token_indexs[2].tolist() == [100, 101, 102, 103] * 2
    assert req_manager.req_to_token_indexs[:2].eq(-1).all()


def test_hold_request_indexes_require_all_requests_released():
    req_manager = ReqManager.__new__(ReqManager)
    req_manager.req_list = SimpleNamespace(is_all_free=lambda: False)

    with pytest.raises(AssertionError, match="all requests are released"):
        req_manager.init_hold_request_indexs()


def _make_context(monkeypatch):
    mem_manager = _FakeMemManager()
    req_manager = SimpleNamespace(
        mem_manager=mem_manager,
        req_to_token_indexs=torch.full((2, 16), -1, dtype=torch.int32),
    )
    context = SimpleNamespace(
        args=SimpleNamespace(page_size=4),
        req_manager=req_manager,
        radix_cache=None,
        backend=SimpleNamespace(model=SimpleNamespace(token_lookback_depth=0, prefill_replay_window=0)),
    )
    monkeypatch.setattr(generic_pre_process, "g_infer_context", context)
    monkeypatch.setattr(base_backend, "g_infer_context", context)
    backend = base_backend.ModeBackend.__new__(base_backend.ModeBackend)
    backend.args = context.args
    return context, backend


def _make_req(req_idx):
    req = SimpleNamespace(req_idx=req_idx, cur_kv_len=0, hold_kv_len=0)
    req._kv_cache_alloc_need = lambda target_len: InferReq._kv_cache_alloc_need(req, target_len)
    req.get_prefill_input_start = lambda end: req.cur_kv_len
    return req


def test_request_reuses_reserved_page_tail_before_allocating_next_page(monkeypatch):
    context, backend = _make_context(monkeypatch)
    req = _make_req(0)

    mem_indexes = backend._alloc_req_kv_mem(req, alloc_token_num=4)
    assert mem_indexes.tolist() == [0, 1, 2, 3]
    assert req.hold_kv_len == 4
    assert context.req_manager.mem_manager.alloc_sizes == [4]
    assert context.req_manager.req_to_token_indexs[0, :4].tolist() == [0, 1, 2, 3]

    req.cur_kv_len = 3
    assert backend._alloc_req_kv_mem(req, alloc_token_num=0) is None
    assert context.req_manager.mem_manager.alloc_sizes == [4]

    req.cur_kv_len = 4
    backend._alloc_req_kv_mem(req, alloc_token_num=4)
    assert req.hold_kv_len == 8
    assert context.req_manager.mem_manager.alloc_sizes == [4, 4]
    assert context.req_manager.req_to_token_indexs[0, :8].tolist() == list(range(8))


def test_reservation_fills_each_request_table_row(monkeypatch):
    _, backend = _make_context(monkeypatch)
    req0 = _make_req(0)
    req1 = _make_req(1)

    backend._alloc_req_kv_mem(req0, alloc_token_num=4)
    backend._alloc_req_kv_mem(req1, alloc_token_num=4)

    assert generic_pre_process.g_infer_context.req_manager.req_to_token_indexs[0, :4].tolist() == [0, 1, 2, 3]
    assert generic_pre_process.g_infer_context.req_manager.req_to_token_indexs[1, :4].tolist() == [4, 5, 6, 7]
    assert req0.hold_kv_len == req1.hold_kv_len == 4


def test_alloc_req_kv_mem_forwards_non_blocking_copy_option(monkeypatch):
    class _CopyTarget:
        def __init__(self):
            self.non_blocking_values = []

        def copy_(self, source, non_blocking=False):
            self.non_blocking_values.append(non_blocking)

    class _ReqToTokenIndexes:
        def __init__(self, target):
            self.target = target

        def __getitem__(self, key):
            return self.target

    target = _CopyTarget()
    context = SimpleNamespace(
        req_manager=SimpleNamespace(
            mem_manager=_FakeMemManager(),
            req_to_token_indexs=_ReqToTokenIndexes(target),
        ),
        radix_cache=None,
    )
    monkeypatch.setattr(base_backend, "g_infer_context", context)
    backend = base_backend.ModeBackend.__new__(base_backend.ModeBackend)
    backend.args = SimpleNamespace(page_size=4)
    req = _make_req(0)

    backend._alloc_req_kv_mem(req, alloc_token_num=4)
    backend._alloc_req_kv_mem(req, alloc_token_num=4, no_blcoking_copy=True)

    assert target.non_blocking_values == [False, True]


def test_need_token_num_distinguishes_compute_and_page_allocation():
    req = SimpleNamespace(
        args=SimpleNamespace(page_size=4),
        cur_kv_len=3,
        hold_kv_len=4,
        mtp_step=0,
        get_chuncked_input_token_len=lambda: 6,
        get_cur_total_len=lambda: 10,
    )
    req._kv_cache_alloc_need = lambda target_len: InferReq._kv_cache_alloc_need(req, target_len)
    req.get_prefill_input_start = lambda end: req.cur_kv_len

    assert InferReq.prefill_need_token_num(req, is_chuncked_prefill=True) == (3, 4)
    assert InferReq.prefill_need_token_num(req, is_chuncked_prefill=False) == (7, 8)
    assert InferReq.decode_need_token_num(req) == (1, 0)

    req.cur_kv_len = 4
    assert InferReq.decode_need_token_num(req) == (1, 4)

    req.hold_kv_len = 8
    assert InferReq.prefill_need_token_num(req, is_chuncked_prefill=True) == (2, 0)
    assert InferReq.prefill_need_token_num(req, is_chuncked_prefill=False) == (6, 4)

    req.mtp_step = 2
    assert InferReq.decode_need_token_num(req) == (6, 4)
    req.hold_kv_len = 12
    assert InferReq.decode_need_token_num(req) == (6, 0)


@pytest.mark.parametrize(
    "hold_kv_len, can_alloc_token_num, batch_max_tokens, expected_alloc_sizes, second_req_wait_pause",
    [
        (4, 8, 3, [4], False),
        (8, 0, 3, [], False),
        (4, 4, 6, [4], True),
    ],
)
def test_prefill_scheduler_checks_compute_and_kv_budgets_separately(
    monkeypatch, hold_kv_len, can_alloc_token_num, batch_max_tokens, expected_alloc_sizes, second_req_wait_pause
):
    context, backend = _make_context(monkeypatch)
    backend.args.enable_cpu_cache = False
    backend.args.enable_prefill_decode_mixed = False
    backend.support_overlap = False
    backend.disable_chunked_prefill = False
    backend.batch_max_tokens = batch_max_tokens
    backend.is_master_in_dp = True
    backend._timer_merge_radix_tree = lambda: None
    backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda reqs, **kwargs: reqs)
    context.get_can_alloc_token_num = lambda: can_alloc_token_num
    context.cache_placement_controller = SimpleNamespace(set_req_cache_way=lambda reqs: None)
    context.filter_reqs = lambda finished_reqs: None
    context.pause_reqs = lambda reqs, is_master_in_dp: None

    reqs = [_make_req(0), _make_req(1)]
    for req in reqs:
        req.args = context.args
        req.cur_kv_len = 3
        req.hold_kv_len = hold_kv_len
        req.filter_mark = False
        req.wait_pause = False
        req.paused = False
        req.infer_aborted = False
        req.finish_status = infer_batch.FinishStatus()
        req.is_slave_req = lambda: False
        req.get_cur_total_len = lambda: 6
        req.get_chuncked_input_token_len = lambda: 6
        req.prefill_need_token_num = MethodType(InferReq.prefill_need_token_num, req)
        start_index = req.req_idx * hold_kv_len
        context.req_manager.req_to_token_indexs[req.req_idx, :hold_kv_len] = torch.arange(
            start_index, start_index + hold_kv_len, dtype=torch.int32
        )
    context.req_manager.mem_manager.next_index = 2 * hold_kv_len
    backend._filter_not_ready_reqs = lambda req_ids: reqs
    copy_modes = []
    original_alloc_req_kv_mem = backend._alloc_req_kv_mem

    def _record_alloc(req_obj, alloc_token_num, no_blcoking_copy=False):
        copy_modes.append(no_blcoking_copy)
        return original_alloc_req_kv_mem(
            req_obj,
            alloc_token_num,
            no_blcoking_copy=no_blcoking_copy,
        )

    backend._alloc_req_kv_mem = _record_alloc

    prefill_reqs, decode_reqs, prefill_tokens = backend._get_classed_reqs(req_ids=[0, 1])

    assert prefill_reqs == [reqs[0]]
    assert decode_reqs == []
    assert prefill_tokens == 3
    assert context.req_manager.mem_manager.alloc_sizes == expected_alloc_sizes
    assert reqs[0].hold_kv_len == 8
    assert not reqs[0].wait_pause
    assert reqs[1].hold_kv_len == hold_kv_len
    assert reqs[1].wait_pause is second_req_wait_pause
    assert copy_modes == [True]


def _make_pd_prefill_batch(monkeypatch, inputs):
    context, backend = _make_context(monkeypatch)
    monkeypatch.setattr(infer_batch, "g_infer_context", context)
    context.backend.model.prefill_replay_window = 128
    args = backend.args
    args.run_mode = "prefill"
    args.page_size = 256
    args.chunked_prefill_size = 8192
    args.linear_att_hash_page_size = 512
    args.linear_att_page_block_num = 16
    args.enable_cpu_cache = args.enable_prefill_decode_mixed = False
    backend.batch_max_tokens = 8192
    backend.support_overlap = backend.disable_chunked_prefill = False
    backend.is_master_in_dp = True
    backend._timer_merge_radix_tree = lambda: None
    backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda reqs, **kwargs: reqs)
    context.get_can_alloc_token_num = lambda: 8192
    context.cache_placement_controller = SimpleNamespace(set_req_cache_way=lambda reqs: None)
    context.filter_reqs = lambda finished_reqs: None
    context.pause_reqs = lambda reqs, is_master_in_dp: None
    context.req_manager.req_to_token_indexs = torch.full((len(inputs), 24576), -1, dtype=torch.int32)

    reqs = []
    for index, (input_len, cur_len, spans) in enumerate(inputs):
        req = InferReq.__new__(InferReq)
        req.args = args
        req.req_idx = index
        req.cur_kv_len = req.hold_kv_len = cur_len
        req.cur_output_len = 0
        req.hybrid_cache_len = input_len
        req.mm_input_spans = spans
        req.multimodal_params = None
        req.shm_req = SimpleNamespace(input_len=input_len, shm_prompt_ids=SimpleNamespace(arr=list(range(input_len))))
        req.get_chuncked_input_token_len = req.get_chuncked_input_token_len_for_hybrid_att
        req.get_chuncked_input_token_ids = req.get_chuncked_input_token_ids_for_hybrid_att
        req.filter_mark = req.wait_pause = req.paused = req.infer_aborted = False
        req.finish_status = infer_batch.FinishStatus()
        req.is_slave_req = lambda: False
        reqs.append(req)
    backend._filter_not_ready_reqs = lambda req_ids: reqs
    return context, backend, reqs


@pytest.mark.parametrize(
    "image_spans, later_len",
    [
        ([], 6144),
        ([(11264, 15360)], 2048),
    ],
)
def test_pd_prefill_defers_started_chunk_that_does_not_fit(monkeypatch, image_spans, later_len):
    _, backend, reqs = _make_pd_prefill_batch(
        monkeypatch, [(2048, 0, []), (24576, 8192, image_spans), (later_len, 0, [])]
    )
    later_budget_checks = []
    later_need = reqs[2].prefill_need_token_num

    def later_prefill_need_token_num(is_chuncked_prefill):
        later_budget_checks.append(is_chuncked_prefill)
        return later_need(is_chuncked_prefill)

    reqs[2].prefill_need_token_num = later_prefill_need_token_num
    prefill_reqs, decode_reqs, token_num = backend._get_classed_reqs(req_ids=[0, 1, 2], no_decode=True)

    assert prefill_reqs == [reqs[0], reqs[2]] and not decode_reqs
    assert later_budget_checks == [True]
    assert token_num == 2048 + later_len
    model_input, run_reqs = generic_pre_process.prepare_prefill_inputs(prefill_reqs, is_chuncked_mode=True)
    assert model_input.input_ids.numel() == token_num
    backend._pre_post_handle(run_reqs, is_chuncked_mode=True)
    assert reqs[1].cur_kv_len == reqs[1].hold_kv_len == 8192
    assert not reqs[1].wait_pause
    assert reqs[1].get_chuncked_input_token_len() == 16384


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "age, policy, spans, kv_budget, resumed_end",
    [
        (32768, "last_chunk", [], 8192, 15360),
        (32767, "last_chunk", [], 8192, None),
        (None, "last_chunk", [], 8192, None),
        (32768, "early", [], 8192, None),
        (32768, "last_chunk", [], 4096, None),
        (32768, "last_chunk", [(8192, 16384)], 8192, None),
        (32768, "last_chunk", [(14336, 16384)], 8192, 14336),
    ],
)
def test_pd_prefill_fits_overdue_resume_after_high_priority(
    monkeypatch, enabled, age, policy, spans, kv_budget, resumed_end
):
    from lightllm.server.pd_io_struct import PDDecodeAllocationPolicy
    from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy import create_prefill_queue_strategy

    monkeypatch.setenv("LIGHTLLM_P_FIT_OVERDUE_RESUME", "1" if enabled else "0")
    if not enabled:
        resumed_end = None
    context, backend, reqs = _make_pd_prefill_batch(monkeypatch, [(1024, 0, []), (24576, 8192, spans)])
    high, resumed = reqs
    backend.global_rank = 0
    logs = []
    backend.logger = SimpleNamespace(info=lambda *parts: logs.append(parts))
    backend.args.prefill_queue_strategy = "hrrn_resume"
    backend.args.pd_decode_allocation_policy = policy
    backend.processed_prefill_tokens = age if age is not None else 32768
    backend.prefill_queue_strategy = create_prefill_queue_strategy(backend)
    context.get_can_alloc_token_num = lambda: kv_budget
    for i, req in enumerate(reqs):
        req.req_id = i
        req.shm_req.sample_params = SimpleNamespace(
            infer_high_priority=-1 if req is high else 0,
            pd_decode_allocation_policy=PDDecodeAllocationPolicy[policy.upper()],
        )
    resumed.pd_resume_processed_tokens = None if age is None else 0
    prefill, decode, tokens = backend._get_classed_reqs(req_ids=[0, 1], no_decode=True)
    assert not decode
    assert prefill == ([high, resumed] if resumed_end is not None else [high])
    assert tokens == 1024 + (resumed_end - 8192 if resumed_end is not None else 0)
    assert resumed.prefill_chunk_end == resumed_end
    assert backend.prefill_queue_strategy.overdue_resume_fits == int(resumed_end is not None)
    assert len(logs) == int(resumed_end is not None)
    if logs:
        backend.prefill_queue_strategy.record_overdue_resume_fit(resumed, resumed_end, tokens - 1024, 7168)
        assert len(logs) == 1
    model_input, run_reqs = generic_pre_process.prepare_prefill_inputs(prefill, is_chuncked_mode=True)
    assert model_input.input_ids.numel() == tokens
    backend._pre_post_handle(run_reqs, is_chuncked_mode=True)
    assert resumed.cur_kv_len == (8192 if resumed_end is None else resumed_end)
    assert resumed.prefill_chunk_end is None
    if resumed_end is not None:
        assert resumed.get_chuncked_input_token_len() == 16384  # next hybrid checkpoint


def test_overdue_resume_can_create_short_replay_before_a_hybrid_checkpoint(monkeypatch):
    from lightllm.server.pd_io_struct import PDDecodeAllocationPolicy
    from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy import create_prefill_queue_strategy

    monkeypatch.setenv("LIGHTLLM_P_FIT_OVERDUE_RESUME", "1")
    context, backend, reqs = _make_pd_prefill_batch(monkeypatch, [(127, 0, []), (16385, 8192, [])])
    high, resumed = reqs
    backend.global_rank = 0
    backend.logger = SimpleNamespace(info=lambda *parts: None)
    backend._filter_not_ready_reqs = lambda ids: [reqs[i] for i in ids]
    backend.args.prefill_queue_strategy = "hrrn_resume"
    backend.args.pd_decode_allocation_policy = "last_chunk"
    backend.processed_prefill_tokens = 32768
    backend.prefill_queue_strategy = create_prefill_queue_strategy(backend)
    context.get_can_alloc_token_num = lambda: 16384
    for i, req in enumerate(reqs):
        req.req_id = i
        req.shm_req.sample_params = SimpleNamespace(
            infer_high_priority=-1 if req is high else 0,
            pd_decode_allocation_policy=PDDecodeAllocationPolicy.LAST_CHUNK,
        )
    resumed.pd_resume_processed_tokens = 0
    high.pd_resume_processed_tokens = None
    run, _, total = backend._get_classed_reqs(req_ids=[0, 1], no_decode=True)
    assert run == [high, resumed] and total == 8192 and resumed.prefill_chunk_end == 16257
    backend._pre_post_handle(run, is_chuncked_mode=True)
    assert resumed.cur_kv_len == 16257 and resumed.prefill_chunk_end is None
    next_run, _, total = backend._get_classed_reqs(req_ids=[1], no_decode=True)
    assert next_run == [resumed] and total == 255
    model_input, _ = generic_pre_process.prepare_prefill_inputs(next_run, is_chuncked_mode=True)
    assert model_input.b_ready_cache_len.tolist() == [16129]
    assert model_input.b_prefill_commit_start.tolist() == [16257]
    assert model_input.b_seq_len.tolist() == [16384]
    assert model_input.input_ids.tolist() == list(range(16129, 16384))


@pytest.mark.parametrize(
    "image_spans, kv_budget, chunking, selected, first_chunk_end",
    [
        ([], 8192, True, [0, 1], 6144),
        ([(0, 7168)], 8192, True, [0, 2], 6144),
        ([(3072, 7168)], 8192, True, [0, 1, 3], 3072),
        ([], 6144, True, [0, 3], None),
        ([], 8192, False, [0, 3], None),
    ],
)
def test_pd_prefill_fits_one_long_first_chunk_in_queue_order(
    monkeypatch, image_spans, kv_budget, chunking, selected, first_chunk_end
):
    context, backend, reqs = _make_pd_prefill_batch(
        monkeypatch, [(2048, 0, []), (24576, 0, image_spans), (24576, 0, []), (2048, 0, [])]
    )
    context.get_can_alloc_token_num = lambda: kv_budget
    backend.disable_chunked_prefill = not chunking

    prefill_reqs, decode_reqs, token_num = backend._get_classed_reqs(req_ids=list(range(4)), no_decode=True)

    assert [req.req_idx for req in prefill_reqs] == selected and not decode_reqs
    assert token_num == 2048 * (1 + int(3 in selected)) + (first_chunk_end or 0)
    assert all(not req.wait_pause for req in reqs)
    for index in (1, 2):
        expected_end = first_chunk_end if index in selected else None
        assert reqs[index].prefill_chunk_end == expected_end
        assert reqs[index].hold_kv_len == (expected_end or 0)
    if first_chunk_end is not None:
        model_input, run_reqs = generic_pre_process.prepare_prefill_inputs(prefill_reqs, is_chuncked_mode=True)
        assert model_input.input_ids.numel() == token_num
        assert model_input.b_seq_len[1] == first_chunk_end
        updates = backend._pre_post_handle(run_reqs, is_chuncked_mode=True)
        assert run_reqs[1].cur_kv_len == first_chunk_end
        assert run_reqs[1].prefill_chunk_end is None
        assert updates[1].output_len == 0


def test_decode_scheduler_uses_non_blocking_request_table_copy(monkeypatch):
    context, backend = _make_context(monkeypatch)
    backend.args.enable_cpu_cache = False
    backend.args.enable_prefill_decode_mixed = False
    backend.args.run_mode = "normal"
    backend.support_overlap = False
    backend.batch_max_tokens = 8
    backend.is_master_in_dp = True
    backend._timer_merge_radix_tree = lambda: None
    backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda reqs, **kwargs: reqs)
    context.get_can_alloc_token_num = lambda: 12
    context.cache_placement_controller = SimpleNamespace(set_req_cache_way=lambda reqs: None)
    context.filter_reqs = lambda finished_reqs: None
    context.pause_reqs = lambda reqs, is_master_in_dp: None

    req = _make_req(0)
    req.args = context.args
    req.cur_kv_len = 4
    req.hold_kv_len = 4
    req.mtp_step = 0
    req.filter_mark = False
    req.wait_pause = False
    req.paused = False
    req.infer_aborted = False
    req.finish_status = infer_batch.FinishStatus()
    req.get_cur_total_len = lambda: 5
    req.decode_need_token_num = MethodType(InferReq.decode_need_token_num, req)
    context.req_manager.req_to_token_indexs[0, :4] = torch.arange(4, dtype=torch.int32)
    context.req_manager.mem_manager.next_index = 4
    backend._filter_not_ready_reqs = lambda req_ids: [req]

    copy_modes = []
    original_alloc_req_kv_mem = backend._alloc_req_kv_mem

    def _record_alloc(req_obj, alloc_token_num, no_blcoking_copy=False):
        copy_modes.append(no_blcoking_copy)
        return original_alloc_req_kv_mem(
            req_obj,
            alloc_token_num,
            no_blcoking_copy=no_blcoking_copy,
        )

    backend._alloc_req_kv_mem = _record_alloc

    prefill_reqs, decode_reqs, prefill_tokens = backend._get_classed_reqs(req_ids=[0])

    assert prefill_reqs == []
    assert decode_reqs == [req]
    assert prefill_tokens == 0
    assert req.hold_kv_len == 16
    assert context.req_manager.mem_manager.alloc_sizes == [12]
    assert copy_modes == [True]


@pytest.mark.parametrize(
    "page_size, expected_alloc_token_num",
    [(1, 9), (3, 9), (4, 12), (7, 14), (8, 8)],
)
def test_decode_small_page_preallocation_reuses_one_allocation_for_multiple_steps(
    monkeypatch, page_size, expected_alloc_token_num
):
    context, backend = _make_context(monkeypatch)
    context.args.page_size = page_size
    context.req_manager.req_to_token_indexs = torch.full((2, 64), -1, dtype=torch.int32)
    backend.args.enable_cpu_cache = False
    backend.args.enable_prefill_decode_mixed = False
    backend.args.run_mode = "normal"
    backend.support_overlap = False
    backend.batch_max_tokens = 8
    backend.is_master_in_dp = True
    backend._timer_merge_radix_tree = lambda: None
    backend.prefill_queue_strategy = SimpleNamespace(reorder=lambda reqs, **kwargs: reqs)
    context.get_can_alloc_token_num = lambda: 32
    context.cache_placement_controller = SimpleNamespace(set_req_cache_way=lambda reqs: None)
    context.filter_reqs = lambda finished_reqs: None
    context.pause_reqs = lambda reqs, is_master_in_dp: None

    req = _make_req(0)
    req.args = context.args
    req.cur_kv_len = page_size
    req.hold_kv_len = page_size
    req.mtp_step = 0
    req.filter_mark = False
    req.wait_pause = False
    req.paused = False
    req.infer_aborted = False
    req.finish_status = infer_batch.FinishStatus()
    req.get_cur_total_len = lambda: req.cur_kv_len + 1
    req.decode_need_token_num = MethodType(InferReq.decode_need_token_num, req)
    context.req_manager.req_to_token_indexs[0, :page_size] = torch.arange(page_size, dtype=torch.int32)
    context.req_manager.mem_manager.next_index = page_size
    backend._filter_not_ready_reqs = lambda req_ids: [req]

    for _ in range(expected_alloc_token_num):
        _, decode_reqs, _ = backend._get_classed_reqs(req_ids=[0])
        assert decode_reqs == [req]
        req.cur_kv_len += 1

    assert req.hold_kv_len == page_size + expected_alloc_token_num
    assert context.req_manager.mem_manager.alloc_sizes == [expected_alloc_token_num]


def test_decode_reserves_mtp_headroom(monkeypatch):
    context, backend = _make_context(monkeypatch)
    req = _make_req(0)
    req.cur_kv_len = 3
    req.hold_kv_len = 4
    req.mtp_step = 2
    req.multimodal_params = {"images": [], "audios": []}
    req.shared_kv_node = None
    req.get_cur_total_len = lambda: 4
    req.get_radix_cache_shared_len = lambda: 0
    req.args = context.args

    context.req_manager.req_to_token_indexs[0, :4] = torch.arange(4, dtype=torch.int32)
    context.req_manager.mem_manager.next_index = 4
    token_num, alloc_token_num = InferReq.decode_need_token_num(req)
    assert token_num == 6
    assert alloc_token_num == 8
    backend._alloc_req_kv_mem(req, alloc_token_num)

    model_input, run_reqs = generic_pre_process.prepare_decode_inputs([req])

    assert run_reqs == [req, req, req]
    assert model_input.b_seq_len.tolist() == [4, 5, 6]
    assert req.hold_kv_len == 12
    assert context.req_manager.mem_manager.alloc_sizes == [8]
    assert context.req_manager.req_to_token_indexs[0, :12].tolist() == list(range(12))


def test_page_size_one_uses_the_same_scheduler_preallocation(monkeypatch):
    context, backend = _make_context(monkeypatch)
    context.args.page_size = 1
    req = _make_req(0)
    req.cur_kv_len = 3
    req.hold_kv_len = 3
    req.mtp_step = 2
    req.multimodal_params = {"images": [], "audios": []}
    req.shared_kv_node = None
    req.get_cur_total_len = lambda: 4
    req.get_radix_cache_shared_len = lambda: 0
    req.args = context.args
    context.req_manager.req_to_token_indexs[0, :3] = torch.arange(3, dtype=torch.int32)
    context.req_manager.mem_manager.next_index = 3
    token_num, alloc_token_num = InferReq.decode_need_token_num(req)
    assert token_num == alloc_token_num == 6
    backend._alloc_req_kv_mem(req, alloc_token_num)

    model_input, _ = generic_pre_process.prepare_decode_inputs([req])

    assert req.hold_kv_len == 9
    assert context.req_manager.mem_manager.alloc_sizes == [6]
    assert context.req_manager.req_to_token_indexs[0, :9].tolist() == list(range(9))


def test_page_size_one_frees_all_preallocated_indexes():
    infer_context = InferenceContext.__new__(InferenceContext)
    infer_context.args = SimpleNamespace(page_size=1)
    infer_context.radix_cache = None
    infer_context.req_manager = SimpleNamespace(req_to_token_indexs=torch.arange(16, dtype=torch.int32)[None, :])
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=3,
        hold_kv_len=12,
        shm_req=SimpleNamespace(shm_cur_kv_len=3),
    )
    free_token_indexes = []

    infer_context.free_a_req_mem(free_token_indexes, req)

    assert free_token_indexes[0].tolist() == list(range(12))
    assert req.cur_kv_len == req.hold_kv_len == 0


def test_linear_attention_frees_reserved_page_tail(monkeypatch):
    infer_context = InferenceContext.__new__(InferenceContext)
    infer_context.args = SimpleNamespace(linear_att_hash_page_size=4, linear_att_page_block_num=2)
    infer_context.radix_cache = SimpleNamespace()
    infer_context.req_manager = SimpleNamespace(req_to_token_indexs=torch.arange(16, dtype=torch.int32)[None, :])
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=5,
        hold_kv_len=8,
        hybrid_cache_len=0,
        tail_small_page_buffer_id=None,
        hybrid_len_to_big_page_id={},
        shared_kv_node=None,
    )
    free_token_indexes = []
    monkeypatch.setattr(infer_batch.g_infer_context, "is_hybrid_att_model", True)
    monkeypatch.setattr(infer_batch, "get_env_start_args", lambda: infer_context.args)

    infer_context._hybrid_att_free_req(free_token_indexes, req)

    assert free_token_indexes[0].tolist() == list(range(8))


def test_linear_attention_frees_preallocated_pages_before_first_forward(monkeypatch):
    infer_context = InferenceContext.__new__(InferenceContext)
    infer_context.args = SimpleNamespace(linear_att_hash_page_size=4, linear_att_page_block_num=2)
    infer_context.radix_cache = SimpleNamespace()
    infer_context.req_manager = SimpleNamespace(req_to_token_indexs=torch.arange(8, dtype=torch.int32)[None, :])
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=0,
        hold_kv_len=8,
        hybrid_cache_len=0,
        tail_small_page_buffer_id=None,
        hybrid_len_to_big_page_id={},
        shared_kv_node=None,
    )
    free_token_indexes = []
    monkeypatch.setattr(infer_batch.g_infer_context, "is_hybrid_att_model", True)
    monkeypatch.setattr(infer_batch, "get_env_start_args", lambda: infer_context.args)

    infer_context._hybrid_att_free_req(free_token_indexes, req)

    assert free_token_indexes[0].tolist() == list(range(8))


def _make_paused_req(req_idx, target_kv_len, page_size, match_kv_len=0, chunk_kv_len=None):
    if chunk_kv_len is None:
        chunk_kv_len = target_kv_len
    req = SimpleNamespace(
        args=SimpleNamespace(page_size=page_size),
        req_id=req_idx,
        req_idx=req_idx,
        cur_kv_len=0,
        hold_kv_len=0,
        paused=True,
        match_call_count=0,
        shared_kv_node=None,
        shm_req=SimpleNamespace(is_paused=True, shm_cur_kv_len=0),
        get_cur_total_len=lambda: target_kv_len,
        get_chuncked_input_token_len=lambda: chunk_kv_len,
    )

    def match_radix_cache():
        req.match_call_count += 1
        req.cur_kv_len = match_kv_len
        req.hold_kv_len = match_kv_len
        req.shm_req.shm_cur_kv_len = match_kv_len

    req._match_radix_cache = match_radix_cache
    req._kv_cache_alloc_need = lambda target_len: InferReq._kv_cache_alloc_need(req, target_len)
    req.prefill_need_token_num = MethodType(InferReq.prefill_need_token_num, req)
    return req


def test_recover_paused_reqs_uses_page_allocation_need(monkeypatch):
    infer_context = InferenceContext.__new__(InferenceContext)
    infer_context.args = SimpleNamespace(page_size=4)
    infer_context.backend = SimpleNamespace(disable_chunked_prefill=False)
    infer_context.radix_cache = None
    freed_indexes = []
    infer_context.req_manager = SimpleNamespace(
        req_to_token_indexs=torch.arange(16, dtype=torch.int32).reshape(2, 8),
        free_token=lambda indexes: freed_indexes.extend(indexes.tolist()),
    )
    infer_context.get_can_alloc_token_num = lambda: 5
    large_req = _make_paused_req(req_idx=0, target_kv_len=5, page_size=4)
    small_req = _make_paused_req(req_idx=1, target_kv_len=4, page_size=4)
    monkeypatch.setattr(infer_batch.g_infer_context, "is_hybrid_att_model", False)
    monkeypatch.setattr(infer_batch, "custom_cat", lambda tensors: torch.cat(tensors))

    infer_context.recover_paused_reqs([large_req, small_req], is_master_in_dp=True)

    assert large_req.paused is True
    assert large_req.shm_req.is_paused is True
    assert large_req.match_call_count == 0
    assert small_req.paused is True
    assert small_req.shm_req.is_paused is True
    assert small_req.match_call_count == 0
    assert freed_indexes == []


def test_recover_paused_reqs_requires_capacity_for_the_full_sequence(monkeypatch):
    infer_context = InferenceContext.__new__(InferenceContext)
    infer_context.args = SimpleNamespace(page_size=4)
    infer_context.radix_cache = None
    infer_context.req_manager = SimpleNamespace(
        req_to_token_indexs=torch.arange(8, dtype=torch.int32)[None, :],
        free_token=lambda indexes: None,
    )
    infer_context.get_can_alloc_token_num = lambda: 4
    req = _make_paused_req(req_idx=0, target_kv_len=8, page_size=4, chunk_kv_len=4)
    monkeypatch.setattr(infer_batch.g_infer_context, "is_hybrid_att_model", False)
    monkeypatch.setattr(infer_batch, "custom_cat", lambda tensors: torch.cat(tensors))

    infer_context.recover_paused_reqs([req], is_master_in_dp=True)

    assert req.paused is True
    assert req.shm_req.is_paused is True
    assert req.match_call_count == 0


def test_recover_paused_reqs_accounts_for_rematched_prefix(monkeypatch):
    infer_context = InferenceContext.__new__(InferenceContext)
    infer_context.args = SimpleNamespace(page_size=4)
    infer_context.backend = SimpleNamespace(disable_chunked_prefill=False)
    infer_context.get_can_alloc_token_num = lambda: 12
    req = _make_paused_req(req_idx=0, target_kv_len=9, page_size=4, match_kv_len=8)
    monkeypatch.setattr(infer_batch.g_infer_context, "is_hybrid_att_model", False)

    infer_context.recover_paused_reqs([req], is_master_in_dp=True)

    assert req.cur_kv_len == req.hold_kv_len == 8
    assert req.paused is False
    assert req.shm_req.is_paused is False
    assert req.match_call_count == 1


@pytest.mark.parametrize(
    "short_len, length, progress, policy, spans, kv, fitted",
    [
        (1024, 24576, 0, "last_chunk", [], 8192, 7168),
        (127, 24576, 0, "last_chunk", [], 8192, 0),  # 256 + 8192 KV capacity required
        (127, 24576, 0, "last_chunk", [], 8448, 8064),  # preserve the 128-token replay window
        (7168, 24576, 0, "last_chunk", [], 8192, 1024),
        (7169, 24576, 0, "last_chunk", [], 8192, 0),
        (1024, 24576, None, "last_chunk", [], 8192, 0),  # cache hit, no previous step
        (1024, 16384, 0, "last_chunk", [], 8192, 0),  # preserve final block
        (1024, 24576, 0, "early", [], 8192, 0),
        (1024, 24576, 0, "last_chunk", [], 4096, 0),
        (1024, 24576, 0, "last_chunk", [(8704, 16384)], 8192, 0),
        (1024, 24576, 0, "last_chunk", [(14336, 16384)], 8192, 6144),
    ],
)
def test_cache_srpt_packs_only_safe_continuations(monkeypatch, short_len, length, progress, policy, spans, kv, fitted):
    from lightllm.server.pd_io_struct import PDDecodeAllocationPolicy
    from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy import create_prefill_queue_strategy

    context, backend, reqs = _make_pd_prefill_batch(monkeypatch, [(length, 8192, spans), (short_len, 0, [])])
    resumed, short = reqs
    backend.args.prefill_queue_strategy = "cache_srpt"
    backend.args.pd_decode_allocation_policy = policy
    backend.processed_prefill_tokens = 8192
    backend.prefill_queue_strategy = create_prefill_queue_strategy(backend)
    context.get_can_alloc_token_num = lambda: kv
    for i, req in enumerate(reqs):
        req.req_id = i
        req.shm_req.sample_params = SimpleNamespace(
            infer_high_priority=0,
            pd_decode_allocation_policy=PDDecodeAllocationPolicy[policy.upper()],
        )
    resumed.pd_resume_processed_tokens = progress
    run, decode, tokens = backend._get_classed_reqs(req_ids=[0, 1], no_decode=True)
    assert run == ([short, resumed] if fitted else [short])
    assert not decode and tokens == short_len + fitted <= 8192
    assert resumed.prefill_chunk_end == (8192 + fitted if fitted else None)
    model_input, running = generic_pre_process.prepare_prefill_inputs(run, is_chuncked_mode=True)
    assert model_input.input_ids.numel() == tokens
    backend._pre_post_handle(running, is_chuncked_mode=True)
    assert resumed.cur_kv_len == 8192 + fitted and resumed.prefill_chunk_end is None
    assert resumed.get_chuncked_input_token_len() == 16384


@pytest.mark.parametrize("length", [4, 8])
def test_linear_attention_frees_queued_lookahead_after_prompt_checkpoint(monkeypatch, length):
    context = InferenceContext.__new__(InferenceContext)
    args = SimpleNamespace(linear_att_hash_page_size=4, linear_att_page_block_num=2)
    monkeypatch.setattr(infer_batch, "get_env_start_args", lambda: args)
    monkeypatch.setattr(infer_batch.g_infer_context, "is_hybrid_att_model", True)
    context.req_manager = SimpleNamespace(req_to_token_indexs=torch.arange(24, dtype=torch.int32)[None, :])

    def insert(key, value, **kwargs):
        assert key.tolist() == value.tolist() == list(range(length))
        assert kwargs["block_state_idxs"] == ([11] if length == 4 else [None, None])
        assert kwargs["len_to_big_page_id"] == ({} if length == 4 else {8: 12})
        return 0, None

    context.radix_cache = SimpleNamespace(insert=insert)
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=10,
        hold_kv_len=24,
        hybrid_cache_len=length,
        tail_small_page_buffer_id=11 if length == 4 else None,
        hybrid_len_to_big_page_id={} if length == 4 else {8: 12},
        shared_kv_node=None,
        get_input_token_ids=lambda: list(range(10)),
        shm_req=SimpleNamespace(hybrid_token_hash_list=SimpleNamespace(get_all=lambda: [1, 2])),
    )
    released = []
    context._hybrid_att_free_req(released, req)
    assert torch.cat(released).tolist() == list(range(length, 24))
