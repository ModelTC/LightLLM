from types import SimpleNamespace
from collections import deque

import pytest
import torch

from lightllm.server.multi_level_kv_cache import (
    AdaptiveCachePlacementController,
    CacheCapacityConfig,
    CacheTier,
)
from lightllm.server.router.model_infer.mode_backend.multi_level_kv_cache import MultiLevelKvCacheModule
from lightllm.server.router.model_infer.mode_backend import multi_level_kv_cache as multi_level_kv_cache_impl
from lightllm.server.router.model_infer.infer_batch import InferenceContext
from lightllm.utils.envs_utils import get_cpu_cache_min_load_tokens


def test_running_cpu_cache_tasks_are_not_ready(monkeypatch):
    from lightllm.server.router.model_infer.infer_batch import InferReq
    from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
    from lightllm.server.router.model_infer.mode_backend import base_backend as base_backend_impl

    status = InferReq._CpuCacheTaskStatus

    def req(load_status, offload_status):
        return SimpleNamespace(
            cpu_cache_load_task_status=load_status,
            cpu_cache_offload_task_status=offload_status,
        )

    running_load = req(status.RUNNING, status.NOT_STARTED)
    running_offload = req(status.FINISHED, status.RUNNING)
    ready = req(status.NOT_STARTED, status.NOT_STARTED)
    backend = ModeBackend.__new__(ModeBackend)
    backend.args = SimpleNamespace(enable_cpu_cache=True)
    monkeypatch.setattr(
        base_backend_impl,
        "g_infer_context",
        SimpleNamespace(requests_mapping={1: running_load, 2: running_offload, 3: ready}),
    )

    assert backend._filter_not_ready_reqs([1, 2, 3]) == [ready]
    backend.args.enable_cpu_cache = False
    assert backend._filter_not_ready_reqs([1, 2, 3]) == [running_load, running_offload, ready]


def test_cache_tiers_reassignment_is_rejected():
    context = InferenceContext()
    context.cache_placement_controller = AdaptiveCachePlacementController(
        capacity=CacheCapacityConfig(1, 1, 1),
        args=SimpleNamespace(enable_cpu_cache=True, enable_disk_cache=True),
    )
    reqs = [
        SimpleNamespace(
            cache_tiers=(CacheTier.GPU,),
            shm_req=SimpleNamespace(group_req_id=index, request_id=index, input_len=length),
        )
        for index, length in enumerate((100, 200, 300))
    ]

    context.cache_placement_controller.set_req_cache_way(reqs)
    context.cache_placement_controller = AdaptiveCachePlacementController(
        capacity=CacheCapacityConfig(0, 1, 0),
        args=SimpleNamespace(enable_cpu_cache=True, enable_disk_cache=False),
    )

    with pytest.raises(AssertionError):
        context.cache_placement_controller.set_req_cache_way(reqs)


def test_non_gpu_cache_tiers_release_owned_tokens_without_radix_insert():
    released_refs = []
    context = InferenceContext()
    context.is_hybrid_att_model = False
    context.req_manager = SimpleNamespace()
    context.radix_cache = SimpleNamespace(dec_node_ref_counter=released_refs.append)
    shared_node = SimpleNamespace(node_prefix_total_len=2)
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=5,
        hold_kv_len=7,
        shared_kv_node=shared_node,
        token_index=SimpleNamespace(
            get_free_token_indexes=lambda start, end: torch.arange(10 + start, 10 + end),
            get_cpu_token_indexes=lambda start, end: torch.arange(10 + start, 10 + end),
            reset=lambda: None,
        ),
    )
    free_token_index_blocks = []

    context._free_req_mem_without_radix_insert(free_token_index_blocks, req)

    assert free_token_index_blocks[0].tolist() == [12, 13, 14, 15, 16]
    assert released_refs == [shared_node]
    assert req.shared_kv_node is None


def test_legacy_cache_tiers_still_insert_gpu_radix_cache():
    context = InferenceContext()
    context.radix_cache = object()
    context.is_hybrid_att_model = False
    inserted_reqs = []
    context._full_att_free_req = lambda free_token_index, req: inserted_reqs.append(req)
    req = SimpleNamespace(
        cache_tiers=(CacheTier.GPU, CacheTier.CPU, CacheTier.DISK),
        cur_kv_len=3,
        shm_req=SimpleNamespace(shm_cur_kv_len=3),
        token_index=SimpleNamespace(reset=lambda: None),
    )

    context.free_a_req_mem([], req)

    assert inserted_reqs == [req]


def test_finished_batch_routes_cpu_and_disk_offloads_separately(monkeypatch):
    class NotStartedStatus:
        @staticmethod
        def is_finished():
            return False

        @staticmethod
        def is_running():
            return False

        @staticmethod
        def is_not_started():
            return True

    module = MultiLevelKvCacheModule.__new__(MultiLevelKvCacheModule)
    module.args = SimpleNamespace(cpu_cache_token_page_size=64, linear_att_hash_page_size=64)
    module.backend = SimpleNamespace(
        radix_cache=object(),
        model=SimpleNamespace(
            att_state_manager=SimpleNamespace(
                get_cpu_cache_operator=lambda: SimpleNamespace(need_stores_bounded_state=False),
            )
        ),
    )
    module.offload_tasks = deque()
    module.need_sync_compute_stream = lambda: False
    offload_calls = []

    def start_offload(req):
        offload_calls.append((req.shm_req.request_id, CacheTier.DISK in req.cache_tiers))
        return SimpleNamespace(req=req)

    module.write_req_to_cpu = start_offload
    current = torch.cuda.current_stream()
    offload_stream = torch.cuda.Stream()
    waited = []
    offload_stream.wait_stream = lambda stream: waited.append(stream)
    module.get_cpu_offload_stream = lambda: offload_stream
    monkeypatch.setattr(multi_level_kv_cache_impl.g_infer_context, "is_hybrid_att_model", False)
    cache_tiers = (
        (CacheTier.GPU,),
        (CacheTier.CPU,),
        (CacheTier.CPU, CacheTier.DISK),
    )
    reqs = [
        SimpleNamespace(
            cache_tiers=req_cache_tiers,
            cur_kv_len=length,
            cpu_cache_offload_task_status=NotStartedStatus(),
            shm_req=SimpleNamespace(
                group_req_id=index,
                request_id=index,
                input_len=length,
            ),
        )
        for index, (length, req_cache_tiers) in enumerate(zip((100, 200, 300), cache_tiers))
    ]
    offload_reqs = [req for req in reqs if CacheTier.CPU in req.cache_tiers or CacheTier.DISK in req.cache_tiers]

    true_finished_reqs = module.offload_finished_reqs_to_cpu_cache(offload_reqs)

    assert waited == [current]
    assert true_finished_reqs == []
    assert offload_calls == [(1, False), (2, True)]
    assert len(module.offload_tasks) == 2

    overlap = torch.cuda.Stream()
    waited_by_overlap = []
    overlap.wait_stream = lambda stream: waited_by_overlap.append(stream)
    monkeypatch.setattr(multi_level_kv_cache_impl.g_infer_context, "get_overlap_stream", lambda: overlap)
    module.need_sync_compute_stream = lambda: True
    waited.clear()
    assert module.offload_finished_reqs_to_cpu_cache([]) == []
    assert waited == [] and waited_by_overlap == []
    short_req = SimpleNamespace(
        cache_tiers=(CacheTier.CPU,),
        cur_kv_len=1,
        cpu_cache_offload_task_status=NotStartedStatus(),
        shm_req=SimpleNamespace(group_req_id=0, request_id=0, input_len=1),
    )
    assert module.offload_finished_reqs_to_cpu_cache([short_req]) == [short_req]
    assert waited == [current, overlap]
    assert waited_by_overlap == [offload_stream]


def test_non_gpu_linear_cache_tiers_release_pending_state_pages():
    freed_small_pages = []
    freed_big_pages = []
    context = InferenceContext()
    context.is_hybrid_att_model = True
    context.req_manager = SimpleNamespace()
    context.att_state_manager = SimpleNamespace(
        bounded_att_small_page_allocator=SimpleNamespace(free=freed_small_pages.extend),
        bounded_att_big_page_allocator=SimpleNamespace(free=freed_big_pages.extend),
    )
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=3,
        hold_kv_len=3,
        token_index=SimpleNamespace(
            get_free_token_indexes=lambda start, end: torch.arange(10 + start, 10 + end),
            reset=lambda: None,
        ),
        shared_kv_node=None,
        tail_small_page_buffer_id=7,
        hybrid_len_to_big_page_id={128: 8, 256: 9},
    )
    free_token_index_blocks = []

    context._free_req_mem_without_radix_insert(free_token_index_blocks, req)

    assert free_token_index_blocks[0].tolist() == [10, 11, 12]
    assert freed_small_pages == [7]
    assert freed_big_pages == [8, 9]
    assert req.tail_small_page_buffer_id is None
    assert req.hybrid_len_to_big_page_id == {}


def test_cpu_cache_load_uses_exact_aligned_size(monkeypatch):
    table = torch.full((1, 136), -1, dtype=torch.int32)
    table[0, :4] = torch.arange(4, dtype=torch.int32)
    next_index = 4
    alloc_sizes = []
    loaded_indexes = []

    def alloc(need_size):
        nonlocal next_index
        alloc_sizes.append(need_size)
        mem_indexes = torch.arange(next_index, next_index + need_size, dtype=torch.int32)
        next_index += need_size
        return mem_indexes

    def alloc_token_indexes(req, end, allocator, page_size, radix_cache=None):
        alloc_token_num = end - req.hold_kv_len
        mem_indexes = alloc(alloc_token_num)
        new_hold_kv_len = req.hold_kv_len + alloc_token_num
        table[req.req_idx, req.hold_kv_len : new_hold_kv_len] = mem_indexes
        req.hold_kv_len = new_hold_kv_len
        return mem_indexes

    resources = SimpleNamespace(
        get_cpu_cache_operator=lambda: SimpleNamespace(
            need_stores_bounded_state=False,
            get_page_layouts=lambda: {},
            read_req=lambda cpu_page_buffers, cpu_page_indices, token_indices, **kwargs: loaded_indexes.extend(
                token_indices.tolist()
            ),
        ),
        full_att_allocator=None,
    )
    backend = SimpleNamespace(
        is_master_in_dp=False,
        dp_world_size=1,
        is_hybrid_att_model=False,
        radix_cache=None,
        model=SimpleNamespace(
            att_state_manager=resources,
            req_manager=SimpleNamespace(
                req_to_token_indexs=table, alloc_token_indexes=alloc_token_indexes, wait_token_indexes=lambda: None
            ),
        ),
    )
    module = MultiLevelKvCacheModule.__new__(MultiLevelKvCacheModule)
    module.load_tasks = deque()
    module.args = SimpleNamespace(run_mode="normal", page_size=4, cpu_cache_token_page_size=132)
    module.backend = backend
    module.init_sync_group = object()
    module.need_sync_compute_stream = lambda: False
    module.cpu_cache_client = SimpleNamespace(cpu_kv_cache_tensor=None)
    context = SimpleNamespace(
        req_manager=SimpleNamespace(req_to_token_indexs=table, alloc_token_indexes=alloc_token_indexes),
        radix_cache=None,
        get_can_alloc_token_num=lambda: 200,
    )
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=4,
        hold_kv_len=4,
        mm_input_spans=[],
        shm_req=SimpleNamespace(
            input_len=256,
            disk_prompt_cache_len=0,
            cpu_cache_match_page_indexes=SimpleNamespace(get_all=lambda: [7]),
            token_hash_page_len_list=SimpleNamespace(get_all=lambda: [132]),
        ),
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=-1)),
        args=SimpleNamespace(page_size=4),
    )
    req.token_index = SimpleNamespace(get_gpu_token_indexes=lambda start, end: table[req.req_idx, start:end])
    req.kv_cache_alloc_need = lambda target: max(0, (target + 3) // 4 * 4 - req.hold_kv_len)
    req.alloc_kv_mem = lambda alloc_token_num: alloc_token_indexes(req, req.hold_kv_len + alloc_token_num, None, 4)
    monkeypatch.setattr(multi_level_kv_cache_impl, "g_infer_context", context)
    monkeypatch.setattr(multi_level_kv_cache_impl.dist, "barrier", lambda group: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self)

    module.load_cpu_cache_to_reqs([req])

    assert alloc_sizes == [128]
    assert req.cur_kv_len == 132
    assert req.hold_kv_len == 132
    assert loaded_indexes == list(range(132))
    assert table[0, :132].tolist() == list(range(132))


def test_standard_load_releases_unloaded_pages_immediately(monkeypatch):
    module = MultiLevelKvCacheModule.__new__(MultiLevelKvCacheModule)
    module.args = SimpleNamespace(run_mode="normal")
    module.backend = SimpleNamespace(is_master_in_dp=True, dp_world_size=1)
    module.init_sync_group = object()
    module.need_sync_compute_stream = lambda: False
    events = []
    module.cpu_cache_client = SimpleNamespace(
        lock=SimpleNamespace(
            acquire_sleep1ms=lambda: events.append("lock"),
            release=lambda: events.append("unlock"),
        ),
        deref_pages=lambda page_list: events.append(("deref", list(page_list))),
    )
    reqs = [
        SimpleNamespace(
            cur_kv_len=0,
            mm_input_spans=[],
            sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=logprobs)),
            shm_req=SimpleNamespace(
                input_len=64,
                disk_prompt_cache_len=0,
                cpu_cache_match_page_indexes=SimpleNamespace(get_all=lambda page=page: [page]),
                token_hash_page_len_list=SimpleNamespace(get_all=lambda: [64]),
            ),
        )
        for page, logprobs in ((4, 0), (7, -1))
    ]
    monkeypatch.setattr(multi_level_kv_cache_impl.g_infer_context, "get_can_alloc_token_num", lambda: 128)

    def continue_request(req):
        assert req.cpu_cache_load_task_status.is_finished()
        assert req.cpu_cache_load_finished_callback is None
        assert events[:4] == ["lock", ("deref", [4]), ("deref", [7]), "unlock"]
        events.append("callback")

    for req in reqs:
        req.cpu_cache_load_finished_callback = continue_request
    module.load_cpu_cache_to_reqs(reqs)

    assert events == ["lock", ("deref", [4]), ("deref", [7]), "unlock", "callback", "callback"]
    assert not getattr(module, "load_tasks", None)
    assert all(req.cpu_cache_load_task_status.is_finished() for req in reqs)


def _load_module(monkeypatch, *, sync, master=True, world=1):
    events = []

    def alloc_token_indexes(req, end, allocator, page_size, radix_cache=None):
        req.hold_kv_len = end
        return torch.arange(req.cur_kv_len, end, dtype=torch.int32)

    module = MultiLevelKvCacheModule.__new__(MultiLevelKvCacheModule)
    module.args = SimpleNamespace(run_mode="normal", page_size=4, cpu_cache_token_page_size=128)
    module.backend = SimpleNamespace(
        is_master_in_dp=master,
        dp_world_size=world,
        is_hybrid_att_model=False,
        model=SimpleNamespace(
            req_manager=SimpleNamespace(
                req_to_token_indexs=torch.arange(512, dtype=torch.int32).view(1, -1),
                alloc_token_indexes=alloc_token_indexes,
                wait_token_indexes=lambda: None,
            ),
            att_state_manager=SimpleNamespace(
                get_cpu_cache_operator=lambda: SimpleNamespace(
                    need_stores_bounded_state=False,
                    get_page_layouts=lambda: {},
                    read_req=lambda **kwargs: events.append("copy"),
                ),
                full_att_allocator=None,
            ),
        ),
    )
    module.need_sync_compute_stream = lambda: sync
    module.init_sync_group = module.filter_group = object()
    module.load_sync_tensor = object()
    module.load_tasks = deque()
    module.cpu_cache_client = SimpleNamespace(
        cpu_kv_cache_tensor=None,
        lock=SimpleNamespace(acquire_sleep1ms=lambda: events.append("lock"), release=lambda: events.append("unlock")),
        deref_pages=lambda page_list: events.append(("deref", list(page_list))),
    )
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=0,
        hold_kv_len=0,
        mm_input_spans=[],
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=-1)),
        shm_req=SimpleNamespace(
            input_len=257,
            disk_prompt_cache_len=0,
            cpu_prompt_cache_len=0,
            shm_cur_kv_len=0,
            cpu_cache_match_page_indexes=SimpleNamespace(get_all=lambda: [3, 4]),
            token_hash_page_len_list=SimpleNamespace(get_all=lambda: [128, 256]),
        ),
        args=SimpleNamespace(page_size=4),
    )
    token_table = module.backend.model.req_manager.req_to_token_indexs
    req.token_index = SimpleNamespace(get_gpu_token_indexes=lambda start, end: token_table[req.req_idx, start:end])
    req.kv_cache_alloc_need = lambda target: max(0, (target + 3) // 4 * 4 - req.hold_kv_len)
    req.alloc_kv_mem = lambda alloc_token_num: alloc_token_indexes(req, req.hold_kv_len + alloc_token_num, None, 4)
    monkeypatch.setattr(multi_level_kv_cache_impl.g_infer_context, "get_can_alloc_token_num", lambda: 512)
    monkeypatch.setattr(multi_level_kv_cache_impl.g_infer_context, "get_overlap_stream", torch.cuda.Stream)
    monkeypatch.setattr(multi_level_kv_cache_impl.dist, "barrier", lambda group: events.append("barrier"))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self)
    return module, req, events


@pytest.mark.parametrize(
    "run_mode,configured,gpu_prefix,expected_load",
    [
        ("decode", None, 0, False),
        ("decode", "256", 0, True),
        ("decode", "257", 0, False),
        ("decode", "512", 0, False),
        ("decode", "256", 128, False),
        ("decode", "128", 128, True),
        ("decode", "64", 192, True),
        ("decode", "65", 192, False),
        ("normal", "64", 192, False),
        ("normal", "512", 128, True),
        ("prefill", "512", 128, True),
        ("normal", "invalid", 0, True),
        ("prefill", "0", 0, True),
    ],
)
def test_cpu_load_threshold_is_configurable_only_on_decode(
    monkeypatch, run_mode, configured, gpu_prefix, expected_load
):
    module, req, events = _load_module(monkeypatch, sync=False)
    module.args.run_mode = run_mode
    req.cur_kv_len = req.hold_kv_len = gpu_prefix
    if configured is None:
        monkeypatch.delenv("LIGHTLLM_DECODE_CPU_CACHE_MIN_LOAD_TOKENS", raising=False)
    else:
        monkeypatch.setenv("LIGHTLLM_DECODE_CPU_CACHE_MIN_LOAD_TOKENS", configured)
    get_cpu_cache_min_load_tokens.cache_clear()
    callbacks = []
    req.cpu_cache_load_finished_callback = callbacks.append
    try:
        module.load_cpu_cache_to_reqs([req])
        assert ("copy" in events) == expected_load
        assert req.cur_kv_len == (256 if expected_load else gpu_prefix)
        if expected_load:
            assert req.cpu_cache_load_task_status.is_running()
            assert callbacks == []
            assert not any(isinstance(event, tuple) and event[0] == "deref" for event in events)
        else:
            assert req.cpu_cache_load_task_status.is_finished()
            assert callbacks == [req]
            assert ("deref", [3, 4]) in events
            assert not module.load_tasks
    finally:
        get_cpu_cache_min_load_tokens.cache_clear()


@pytest.mark.parametrize("configured", ["0", "-1", "invalid"])
def test_decode_cpu_load_threshold_rejects_invalid_values(monkeypatch, configured):
    monkeypatch.setenv("LIGHTLLM_DECODE_CPU_CACHE_MIN_LOAD_TOKENS", configured)
    get_cpu_cache_min_load_tokens.cache_clear()
    try:
        with pytest.raises(ValueError):
            get_cpu_cache_min_load_tokens("decode")
    finally:
        get_cpu_cache_min_load_tokens.cache_clear()


def test_async_load_defers_deref_until_the_event_is_notified(monkeypatch):
    module, req, events = _load_module(monkeypatch, sync=False)

    def continue_request(loaded_req):
        assert loaded_req is req
        assert req.cpu_cache_load_task_status.is_finished()
        assert req.cpu_cache_load_finished_callback is None
        assert events[-3:] == ["lock", ("deref", [3, 4]), "unlock"]
        events.append("callback")

    req.cpu_cache_load_finished_callback = continue_request
    current = torch.cuda.current_stream()
    overlap = torch.cuda.Stream()
    waited_by_load = []
    overlap.wait_stream = lambda stream: events.append("wait")
    load_stream = module.get_cpu_load_stream()
    load_stream.wait_stream = lambda stream: waited_by_load.append(stream)
    monkeypatch.setattr(multi_level_kv_cache_impl.g_infer_context, "get_overlap_stream", lambda: overlap)
    recorded = []

    class Event:
        def __init__(self):
            self.ready = False

        def record(self):
            recorded.append(self)

        def query(self):
            return self.ready

    monkeypatch.setattr(multi_level_kv_cache_impl.torch.cuda, "Event", Event)
    module.load_cpu_cache_to_reqs([req])
    assert waited_by_load == [current]
    assert events == ["copy"] and len(recorded) == 1 and len(module.load_tasks) == 1
    module.update_cpu_cache_load_task_states()
    assert "deref" not in [item[0] for item in events if isinstance(item, tuple)]
    assert req.cpu_cache_load_finished_callback is continue_request
    recorded[0].ready = True
    module.update_cpu_cache_load_task_states()
    assert events[-4:] == ["lock", ("deref", [3, 4]), "unlock", "callback"] and not module.load_tasks
    module.update_cpu_cache_load_task_states()
    assert events.count("callback") == 1


def test_synchronous_backend_waits_overlap_for_the_load_stream(monkeypatch):
    module, req, events = _load_module(monkeypatch, sync=True)
    current = torch.cuda.current_stream()
    overlap = torch.cuda.Stream()
    waited_by_overlap = []
    waited_by_load = []
    overlap.wait_stream = lambda stream: waited_by_overlap.append(stream)
    load_stream = module.get_cpu_load_stream()
    load_stream.wait_stream = lambda stream: waited_by_load.append(stream)
    monkeypatch.setattr(multi_level_kv_cache_impl.g_infer_context, "get_overlap_stream", lambda: overlap)
    module.load_cpu_cache_to_reqs([req])
    assert waited_by_load == [current, overlap]
    assert waited_by_overlap == [load_stream]
    assert events == ["copy"] and len(module.load_tasks) == 1
    module.load_tasks[0].event.synchronize()
    module.update_cpu_cache_load_task_states()
    assert events[-3:] == ["lock", ("deref", [3, 4]), "unlock"] and not module.load_tasks


@pytest.mark.parametrize("master", [True, False])
def test_async_load_notifies_every_rank_before_deref(monkeypatch, master):
    module, req, events = _load_module(monkeypatch, sync=False, world=2, master=master)
    collectives = []
    req.cpu_cache_load_finished_callback = lambda loaded_req: events.append("callback")

    class Event:
        def __init__(self):
            self.ready = True

        def record(self):
            return None

        def query(self):
            assert master, "slave must use the master's completion notification"
            return self.ready

    monkeypatch.setattr(multi_level_kv_cache_impl.torch.cuda, "Event", Event)
    monkeypatch.setattr(
        multi_level_kv_cache_impl.dist,
        "all_reduce",
        lambda tensor, group, op=None: collectives.append(("all_reduce", op, group)),
    )

    def broadcast(data, group, group_src):
        data[0] = 1
        collectives.append(("broadcast", data[0], group))

    monkeypatch.setattr(multi_level_kv_cache_impl.dist, "broadcast_object_list", broadcast)
    module.load_cpu_cache_to_reqs([req])
    assert (
        collectives
        == [
            ("all_reduce", multi_level_kv_cache_impl.dist.ReduceOp.MIN, module.init_sync_group),
            ("all_reduce", None, module.init_sync_group),
        ]
        and not any(isinstance(item, tuple) and item[0] == "deref" for item in events)
    )
    module.update_cpu_cache_load_task_states()
    assert collectives[2][0] == "broadcast" and collectives[2][1] == 1
    assert (("deref", [3, 4]) in events) == master
    assert events[-1] == "callback"
    assert req.cpu_cache_load_finished_callback is None


def test_load_cpu_cache_synchronizes_idle_tokens_across_ranks(monkeypatch):
    class FakeStream:
        def wait_stream(self, stream):
            return None

    class FakeStreamCtx:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    monkeypatch.setattr(multi_level_kv_cache_impl.torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(
        multi_level_kv_cache_impl.torch.cuda, "current_stream", lambda _device=None: FakeStream()
    )
    monkeypatch.setattr(multi_level_kv_cache_impl.torch.cuda, "stream", lambda stream: FakeStreamCtx())
    monkeypatch.setattr(
        multi_level_kv_cache_impl.torch.cuda,
        "Event",
        lambda **_kwargs: SimpleNamespace(record=lambda: None, query=lambda: True),
    )

    def make_rank_state(master, idle_tokens):
        module, req, events = _load_module(monkeypatch, sync=False, world=2, master=master)
        module.get_cpu_load_stream = lambda: FakeStream()
        req.shm_req.cpu_cache_match_page_indexes = SimpleNamespace(get_all=lambda: [10, 11])
        return module, req, events, idle_tokens

    r0_mod, r0_req, r0_events, r0_idle = make_rank_state(master=True, idle_tokens=512)
    r1_mod, r1_req, r1_events, r1_idle = make_rank_state(master=False, idle_tokens=64)

    all_reduce_calls = []

    def fake_all_reduce(tensor, group, op=None):
        all_reduce_calls.append((op, int(tensor.item())))
        if op == multi_level_kv_cache_impl.dist.ReduceOp.MIN:
            tensor.fill_(min(r0_idle, r1_idle))

    broadcast_calls = []
    monkeypatch.setattr(multi_level_kv_cache_impl.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        multi_level_kv_cache_impl.dist,
        "broadcast_object_list",
        lambda data, group, group_src: broadcast_calls.append(data),
    )

    monkeypatch.setattr(multi_level_kv_cache_impl.g_infer_context, "get_can_alloc_token_num", lambda: r0_idle)
    r0_mod.load_cpu_cache_to_reqs([r0_req])
    monkeypatch.setattr(multi_level_kv_cache_impl.g_infer_context, "get_can_alloc_token_num", lambda: r1_idle)
    r1_mod.load_cpu_cache_to_reqs([r1_req])

    assert all_reduce_calls == [
        (multi_level_kv_cache_impl.dist.ReduceOp.MIN, 512),
        (multi_level_kv_cache_impl.dist.ReduceOp.MIN, 64),
    ]
    assert not r0_mod.load_tasks and not r1_mod.load_tasks
    assert ("deref", [10, 11]) in r0_events
    assert r0_req.cpu_cache_load_task_status.is_finished()
    assert r1_req.cpu_cache_load_task_status.is_finished()
    r0_mod.update_cpu_cache_load_task_states()
    r1_mod.update_cpu_cache_load_task_states()
    assert broadcast_calls == []


def test_load_cpu_cache_releases_uncopied_and_remaining_pages_on_exception(monkeypatch):
    class FakeStream:
        def wait_stream(self, stream):
            return None

    class FakeStreamCtx:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    monkeypatch.setattr(multi_level_kv_cache_impl.torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(
        multi_level_kv_cache_impl.torch.cuda, "current_stream", lambda _device=None: FakeStream()
    )
    monkeypatch.setattr(multi_level_kv_cache_impl.torch.cuda, "stream", lambda stream: FakeStreamCtx())
    monkeypatch.setattr(
        multi_level_kv_cache_impl.torch.cuda,
        "Event",
        lambda **_kwargs: SimpleNamespace(record=lambda: None, query=lambda: True),
    )

    module, committed_req, events = _load_module(monkeypatch, sync=False, world=1, master=True)
    module.get_cpu_load_stream = lambda: FakeStream()
    committed_req.shm_req.cpu_cache_match_page_indexes = SimpleNamespace(get_all=lambda: [1, 2])

    skipped_req = SimpleNamespace(
        cur_kv_len=0,
        hold_kv_len=0,
        mm_input_spans=[],
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=0)),
        shm_req=SimpleNamespace(
            input_len=257,
            disk_prompt_cache_len=0,
            cpu_prompt_cache_len=0,
            cpu_cache_match_page_indexes=SimpleNamespace(get_all=lambda: [3]),
            token_hash_page_len_list=SimpleNamespace(get_all=lambda: [128]),
        ),
    )
    failing_req = SimpleNamespace(
        req_idx=1,
        cur_kv_len=0,
        hold_kv_len=0,
        mm_input_spans=[],
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=-1)),
        shm_req=SimpleNamespace(
            input_len=257,
            disk_prompt_cache_len=0,
            cpu_prompt_cache_len=0,
            shm_cur_kv_len=0,
            cpu_cache_match_page_indexes=SimpleNamespace(get_all=lambda: [4, 5]),
            token_hash_page_len_list=SimpleNamespace(get_all=lambda: [128, 256]),
        ),
        args=SimpleNamespace(page_size=4),
    )
    remaining_req = SimpleNamespace(
        req_idx=2,
        cur_kv_len=0,
        hold_kv_len=0,
        mm_input_spans=[],
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=-1)),
        shm_req=SimpleNamespace(
            input_len=257,
            disk_prompt_cache_len=0,
            cpu_prompt_cache_len=0,
            shm_cur_kv_len=0,
            cpu_cache_match_page_indexes=SimpleNamespace(get_all=lambda: [6, 7]),
            token_hash_page_len_list=SimpleNamespace(get_all=lambda: [128, 256]),
        ),
        args=SimpleNamespace(page_size=4),
    )

    read_calls = []

    def fail_on_second_load(*, req, **kwargs):
        read_calls.append(req)
        if req is failing_req:
            raise RuntimeError("simulated copy failure")

    module.read_req_from_cpu = fail_on_second_load

    with pytest.raises(RuntimeError, match="simulated copy failure"):
        module.load_cpu_cache_to_reqs([committed_req, skipped_req, failing_req, remaining_req])

    assert [task.req_obj for task in module.load_tasks] == [committed_req]
    assert [task.pages for task in module.load_tasks] == [[1, 2]]
    derefs = [item[1] for item in events if isinstance(item, tuple) and item[0] == "deref"]
    assert derefs == [[3], [4, 5], [6, 7]]
    assert skipped_req.cpu_cache_load_task_status.is_finished()
    assert failing_req.cpu_cache_load_task_status.is_finished()
    assert remaining_req.cpu_cache_load_task_status.is_finished()


def test_fa3_cpu_cache_sync_defaults_off():
    from lightllm.common.attention.backend.backend import AttentionBackend
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant.fa3_decode import FA3GQADecodeBackend
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant.fa3_prefill import FA3GQAPrefillBackend
    from lightllm.common.attention.backend.backends.mla.fa3_decode import FA3MLADecodeBackend
    from lightllm.common.attention.backend.backends.mla.fa3_prefill import FA3MLAPrefillBackend

    assert AttentionBackend.requires_cpu_cache_sync.fget(None) is False
    assert not any(
        backend.requires_cpu_cache_sync.fget(None)
        for backend in (FA3GQAPrefillBackend, FA3GQADecodeBackend, FA3MLAPrefillBackend, FA3MLADecodeBackend)
    )


@pytest.mark.parametrize("requires_sync", [None, False, True])
def test_cpu_cache_io_waits_on_compute_when_an_attention_group_requires_it(requires_sync):
    module = MultiLevelKvCacheModule.__new__(MultiLevelKvCacheModule)
    manager = SimpleNamespace(requires_cpu_cache_sync=bool(requires_sync))
    module.backend = SimpleNamespace(model=SimpleNamespace(attention_backend_manager=manager))
    assert MultiLevelKvCacheModule.need_sync_compute_stream.__wrapped__(module) is bool(requires_sync)
