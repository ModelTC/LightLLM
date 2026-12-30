from unit_tests.common.att_resources.model_helpers import build_hybrid_resources
from unit_tests.common.req_token_index_test_utils import attach_req_token_index
import dataclasses
import json
import time
from collections import deque
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightllm.common.attention.state.allocators import FullAttKVAllocator

from lightllm.common.attention.state.full_att import (
    GQAFullAttentionState,
    GQAAttentionConfig,
)
from lightllm.common.req_manager import ReqManager
from lightllm.server.router.model_infer.mode_backend.multi_level_kv_cache import MultiLevelKvCacheModule
from lightllm.server.multi_level_kv_cache import CacheTier
from lightllm.server.multi_level_kv_cache.manager import MultiLevelKVCacheManager
from lightllm.server.core.objs.io_objs import GroupReqIndexes
from lightllm.server.router.model_infer.infer_batch import InferReq
from lightllm.models.qwen3next.config import Qwen3NextResourceConfig
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name
from lightllm.utils.kv_cache_utils import CpuKVCacheMeta


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.usefixtures("kv_allocator_environment"),
]


@pytest.mark.parametrize("prefill_first", [False, True])
@pytest.mark.parametrize("gpu_prefix", [0, 128])
def test_decode_cpu_pages_restore_main_and_draft_kv_without_bounded_snapshots(
    monkeypatch, linear_cache, cpu_cache_factory, local_req_memory, prefill_first, gpu_prefix
):
    from lightllm.server.router.model_infer.mode_backend import multi_level_kv_cache as common
    from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl.decode_impl import PDDecodeNode

    full, original_resources, requests, config = linear_cache
    args = get_env_start_args()
    args.run_mode = "decode"
    args.enable_cpu_cache = True
    # Exercise the actual KV copy with the fixture's small CPU pages.
    monkeypatch.setattr(common, "get_cpu_cache_min_load_tokens", lambda _: args.cpu_cache_token_page_size)
    monkeypatch.setattr("lightllm.server.core.objs.req.is_hybrid_att_model", lambda _: True)
    draft = GQAFullAttentionState(
        dataclasses.replace(full.config, logical_layer_groups=((3,),)), page_size=4, device="cuda"
    )
    draft.allocate_storage(384)
    resources = build_hybrid_resources(
        config=config,
        request_capacity=3,
        mtp_step=0,
        full_state=full,
        draft_full_state=draft,
        full_allocator=original_resources.full_att_allocator,
        big_page_capacity=5,
        small_page_capacity=2,
    )
    monkeypatch.setattr(g_infer_context, "att_state_manager", resources)
    operator = resources.get_cpu_cache_operator()
    assert set(operator.get_page_layouts()) == {full.state_name, draft.state_name}
    assert not operator.need_stores_bounded_state
    bounded = resources.get_bounded_attention_states()[0]
    bounded.conv_state.normal_()
    bounded.ssm_state.normal_()
    runtime = [bounded.conv_state.clone(), bounded.ssm_state.clone()]

    def reject_snapshots(*args, **kwargs):
        pytest.fail("Decode CPU cache must not allocate or restore bounded snapshots")

    monkeypatch.setattr(resources.bounded_att_big_page_allocator, "alloc", reject_snapshots)
    monkeypatch.setattr(resources, "restore_bounded_att_runtime_from_pages", reject_snapshots)
    expected = []
    for state in (full, draft):
        state.k_storage.normal_()
        state.v_storage.normal_()
        expected.append((state.k_storage[:, :256].clone(), state.v_storage[:, :256].clone()))
    client = cpu_cache_factory(CpuKVCacheMeta(2, operator.get_page_bytes()))
    # 较长源请求可写出两页；目标请求恰到 N-1，在初始化末尾退成一页。
    source_shm_req = local_req_memory()
    source_shm_req.init(1, np.arange(258, dtype=np.int64), {"max_new_tokens": 1}, None)
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=256,
        hold_kv_len=256,
        shared_kv_node=None,
        cache_tiers=(CacheTier.CPU,),
        cpu_cache_offload_task_status=InferReq._CpuCacheTaskStatus.NOT_STARTED,
        mm_input_spans=[],
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=-1, pd_prefill_first=prefill_first)),
        shm_req=source_shm_req,
    )
    attach_req_token_index(req, requests, torch.arange(256, dtype=torch.int32))
    backend = PDDecodeNode.__new__(PDDecodeNode)
    backend.is_master_in_dp = True
    backend.dp_world_size = 1
    backend.model = SimpleNamespace(att_state_manager=resources)
    module = MultiLevelKvCacheModule.__new__(MultiLevelKvCacheModule)
    module.args, module.backend, module.cpu_cache_client = args, backend, client
    module.load_tasks = deque()
    module.gloo_group = None
    module.need_sync_compute_stream = lambda: False
    monkeypatch.setattr(common.dist, "broadcast_object_list", lambda *args, **kwargs: None)
    task = module.write_req_to_cpu(req)
    task.sync_event.synchronize()
    original_pages = task.page_indexes.tolist()
    assert len(original_pages) == 2
    client.update_pages_status_to_ready(original_pages, deref=True)
    req.shm_req = local_req_memory()
    req.shm_req.init(1, np.arange(257, dtype=np.int64), {"max_new_tokens": 1}, None)
    req.shm_req.sample_params.pd_prefill_first = prefill_first
    matcher = MultiLevelKVCacheManager.__new__(MultiLevelKVCacheManager)
    matcher.args = SimpleNamespace(diverse_mode=False)
    matcher.only_cpu_cache_enable = True
    matcher.cpu_cache_time_out = 1
    matcher.cpu_cache_client = client
    matcher.shm_req_manager = SimpleNamespace(
        get_req_obj_by_index=lambda _: req.shm_req, put_back_req_obj=lambda _: None
    )
    matcher.send_to_router_queue = Queue()
    matcher._handle_group_req_multi_cache_match(GroupReqIndexes(1, None, [0], time.time()), time.time())
    assert req.shm_req.cpu_cache_match_page_indexes.get_all() == original_pages[:1]

    req.cur_kv_len = req.hold_kv_len = gpu_prefix
    req.token_index.reset()
    for state, (k, v) in zip((full, draft), expected):
        state.k_storage.zero_()
        state.v_storage.zero_()
        state.k_storage[:, :gpu_prefix].copy_(k[:, :gpu_prefix])
        state.v_storage[:, :gpu_prefix].copy_(v[:, :gpu_prefix])
    prefix_indices = resources.full_att_allocator.alloc(gpu_prefix)
    req.token_index.append_token_indexes(prefix_indices)
    monkeypatch.setattr(common.g_infer_context, "get_can_alloc_token_num", lambda: 384 - gpu_prefix)
    continued = []

    def continue_request(loaded_req):
        assert loaded_req is req
        assert req.cpu_cache_load_task_status.is_finished()
        assert req.cpu_cache_load_finished_callback is None
        assert all(client.page_items.linked_items[page].ref_count == 0 for page in original_pages)
        indices = req.token_index.get_gpu_token_indexes(0, 128)
        for state, (k, v) in zip((full, draft), expected):
            torch.testing.assert_close(state.k_storage[:, indices], k[:, :128])
            torch.testing.assert_close(state.v_storage[:, indices], v[:, :128])
        continued.append(req.cur_kv_len)

    req.cpu_cache_load_finished_callback = continue_request
    module.load_cpu_cache_to_reqs([req])
    assert continued == ([] if gpu_prefix == 0 else [128])
    torch.cuda.synchronize()
    module.update_cpu_cache_load_task_states()
    assert continued == [128]
    selected = 128
    assert req.cur_kv_len == req.hold_kv_len == selected
    indices = req.token_index.get_gpu_token_indexes(0, selected)
    for state, (k, v) in zip((full, draft), expected):
        torch.testing.assert_close(state.k_storage[:, indices], k[:, :selected])
        torch.testing.assert_close(state.v_storage[:, indices], v[:, :selected])
    torch.testing.assert_close(bounded.conv_state, runtime[0])
    torch.testing.assert_close(bounded.ssm_state, runtime[1])
    assert req.shm_req.cpu_prompt_cache_len == (128 if gpu_prefix == 0 else 0)
    assert req.shm_req.disk_prompt_cache_len == 0
    assert req.cpu_cache_load_task_status.is_finished()
    assert not module.load_tasks
    assert all(client.page_items.linked_items[page].ref_count == 0 for page in original_pages)


@pytest.fixture(params=[False, True], ids=["default_chunks", "whole_mm_blocks"])
def linear_cache(monkeypatch, tmp_path, request):
    args = StartArgs(
        tp=1,
        page_size=4,
        max_req_total_len=512,
        linear_att_hash_page_size=64,
        linear_att_page_block_num=2,
        cpu_cache_token_page_size=128,
        disable_chunked_mm_input=request.param,
    )
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(dataclasses.asdict(args)))
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_NODE", "0")
    monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
    monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", "0")
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", tmp_path.name)
    monkeypatch.setattr("lightllm.common.req_manager.req_sampling_params.get_vocab_size", lambda _: 128)
    get_env_start_args.cache_clear()
    get_unique_server_name.cache_clear()
    config = Qwen3NextResourceConfig(
        tp_world_size=1,
        full_att_all_num_kv_heads=1,
        full_att_head_dim=8,
        global_linear_k_heads=1,
        global_linear_v_heads=1,
        head_linear_k_dim=8,
        head_linear_v_dim=8,
        conv_kernel_size=3,
        conv_state_dtype=torch.bfloat16,
        ssm_state_dtype=torch.float32,
        full_attention_interval=2,
        all_layer_num=2,
        layer_types=("linear_attention", "full_attention"),
    )
    full = GQAFullAttentionState(
        GQAAttentionConfig(
            logical_layer_groups=tuple((layer,) for layer in config.get_full_att_layer_indices()),
            global_head_num=1,
            head_dim=8,
            dtype=torch.bfloat16,
        ),
        page_size=args.page_size,
        device="cuda",
    )
    full.allocate_storage(384)
    requests = ReqManager(2, 512)
    resources = build_hybrid_resources(
        config=config,
        request_capacity=3,
        mtp_step=0,
        full_state=full,
        full_allocator=FullAttKVAllocator(full.capacity, full.page_size),
        big_page_capacity=5,
        small_page_capacity=2,
    )
    monkeypatch.setattr(g_infer_context, "att_state_manager", resources)
    monkeypatch.setattr(g_infer_context, "is_hybrid_att_model", True)
    monkeypatch.setattr(g_infer_context, "req_manager", requests)
    monkeypatch.setattr(
        g_infer_context,
        "radix_cache",
        SimpleNamespace(
            get_big_page_ids_by_node=lambda node: [],
            free_one_small_page_buffer=lambda: None,
            free_radix_cache_to_get_enough_token=lambda need: None,
        ),
    )
    yield full, resources, requests, config
    get_env_start_args.cache_clear()
    get_unique_server_name.cache_clear()


@pytest.mark.parametrize("token_num", [320, 384])
@pytest.mark.parametrize("token_index_mode", ["pin_mem_cache", "pin_mem_page_cache", "pure_gpu"])
def test_cpu_roundtrip_requires_all_linear_pages_and_restores_final_state(
    monkeypatch,
    linear_cache,
    cpu_cache_factory,
    token_num,
    token_index_mode,
):
    from lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache import HybridAttPagedRadixCache
    from lightllm.server.router.model_infer.mode_backend import multi_level_kv_cache as common
    from lightllm.server.router.model_infer.mode_backend.multi_level_kv_cache import MultiLevelKvCacheModule

    full, resources, requests, config = linear_cache
    disable_chunked_mm_input = get_env_start_args().disable_chunked_mm_input
    first_page_has_state = not disable_chunked_mm_input
    linear = resources.main_gdn_conv_bf16_ssm_fp32_state
    big = linear.big_pages_pool
    small = linear.small_pages_pool
    big_states = {}
    for end in range(128, token_num + 1, 128):
        slot = resources.bounded_att_big_page_allocator.alloc(1)[0]
        big_states[end] = slot
        for tensor in (big.conv_state[slot], big.ssm_state[slot]):
            tensor.normal_()
    tail_slot = None
    if token_num % 128:
        tail_slot = resources.bounded_att_small_page_allocator.alloc(1)[0]
        for tensor in (small.conv_state[tail_slot], small.ssm_state[tail_slot]):
            tensor.normal_()
        final_states = (small.conv_state[tail_slot], small.ssm_state[tail_slot])
    else:
        final_states = (big.conv_state[big_states[token_num]], big.ssm_state[big_states[token_num]])
    expected_states = [tensor.clone() for tensor in final_states]
    expected_big_states = {
        end: [t.clone() for t in (big.conv_state[slot], big.ssm_state[slot])] for end, slot in big_states.items()
    }
    full.k_storage.normal_()
    full.v_storage.normal_()
    expected_k = full.k_storage[:, :token_num].clone()
    expected_v = full.v_storage[:, :token_num].clone()
    client = cpu_cache_factory(
        CpuKVCacheMeta(3, resources.get_cpu_cache_operator().get_page_bytes()),
    )
    indexes = torch.arange(token_num, dtype=torch.int32, device="cuda")
    req = SimpleNamespace(
        req_idx=0,
        cache_tiers=(CacheTier.CPU,),
        cpu_cache_offload_task_status=InferReq._CpuCacheTaskStatus.NOT_STARTED,
        cur_kv_len=token_num,
        hold_kv_len=token_num,
        hybrid_cache_len=token_num,
        hybrid_len_to_big_page_id=big_states,
        tail_small_page_buffer_id=tail_slot,
        shared_kv_node=None,
        mm_input_spans=[(96, 160)] if disable_chunked_mm_input else [],
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=-1)),
        shm_req=SimpleNamespace(
            input_len=token_num + 1,
            disk_prompt_cache_len=0,
            cpu_cache_match_page_indexes=SimpleNamespace(get_all=lambda: pages),
            token_hash_list=SimpleNamespace(get_all=lambda: [11, 22, 33]),
            token_hash_page_len_list=SimpleNamespace(get_all=lambda: [128, 256, token_num]),
        ),
    )

    # 通过接收 InferReq 的生产入口完成页来源查询、CPU 分配与快照写出。
    attach_req_token_index(req, requests, indexes.cpu(), mode=token_index_mode)
    module = MultiLevelKvCacheModule.__new__(MultiLevelKvCacheModule)
    module.load_tasks = deque()
    module.args = get_env_start_args()
    module.cpu_cache_client = client
    module.gloo_group = None
    module.backend = SimpleNamespace(
        is_master_in_dp=True,
        is_hybrid_att_model=True,
        dp_world_size=1,
        model=SimpleNamespace(req_manager=requests, att_state_manager=resources),
    )
    monkeypatch.setattr(common.dist, "broadcast_object_list", lambda *args, **kwargs: None)
    module.get_cpu_offload_stream().wait_stream(torch.cuda.current_stream())
    task = module.write_req_to_cpu(req)
    assert task is not None
    task.sync_event.synchronize()
    pages = task.page_indexes.tolist()
    client.update_pages_status_to_ready(pages, deref=False)
    resources.bounded_att_big_page_allocator.free(list(big_states.values()))
    if tail_slot is not None:
        resources.bounded_att_small_page_allocator.free([tail_slot])
    req.hybrid_len_to_big_page_id = {}
    req.tail_small_page_buffer_id = None
    req.cur_kv_len = req.hold_kv_len = 0
    req.token_index.reset()
    full.k_storage.zero_()
    full.v_storage.zero_()
    big.conv_state.zero_()
    big.ssm_state.zero_()

    module.args = get_env_start_args()
    module.backend = SimpleNamespace(
        is_master_in_dp=True,
        dp_world_size=1,
        model=SimpleNamespace(req_manager=requests, att_state_manager=resources),
        is_hybrid_att_model=True,
    )
    module.init_sync_group = None
    module.need_sync_compute_stream = lambda: False
    monkeypatch.setattr(common.g_infer_context, "get_can_alloc_token_num", lambda: 384)
    monkeypatch.setattr(common.dist, "barrier", lambda **kwargs: None)
    module.load_cpu_cache_to_reqs([req])
    torch.cuda.synchronize()

    assert req.cur_kv_len == req.hold_kv_len == token_num
    restored_indices = requests.req_to_token_indexs[req.req_idx, :token_num]
    assert torch.equal(full.k_storage[:, restored_indices], expected_k)
    assert torch.equal(full.v_storage[:, restored_indices], expected_v)
    assert sorted(req.hybrid_len_to_big_page_id) == list(range(128, token_num + 1, 128))
    # Every published CPU page has a complete, length-checked linear state.
    for end, slot in req.hybrid_len_to_big_page_id.items():
        for actual, expected in zip((big.conv_state[slot], big.ssm_state[slot]), expected_big_states[end]):
            torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(linear.conv_state[:, 0].cpu(), expected_states[0])
    torch.testing.assert_close(linear.ssm_state[:, 0].cpu(), expected_states[1])

    # Model data validity and multimodal resume boundaries are separate checks.
    tree = HybridAttPagedRadixCache(
        total_token_num=384,
        rank_in_node=103,
        hash_page_size=64,
        big_page_num=2,
        att_state_manager=resources,
    )
    cache_len = max(req.hybrid_len_to_big_page_id)
    tree.insert(
        key=torch.arange(cache_len),
        value=restored_indices[:cache_len].cpu(),
        block_hashs=list(range(1, cache_len // 64 + 1)),
        block_state_idxs=[None] * (cache_len // 64),
        len_to_big_page_id=req.hybrid_len_to_big_page_id,
    )
    for length, expected in [(128, 128 if first_page_has_state else 0), (256, 256)]:
        node, matched, _ = tree.match_prefix(
            key=torch.arange(length),
            block_hashs=list(range(1, length // 64 + 1)),
            update_refs=True,
            mm_input_spans=req.mm_input_spans,
        )
        assert matched == expected
        tree.dec_node_ref_counter(node)
    req.shared_kv_node, _, _ = tree.match_prefix(
        key=torch.arange(cache_len),
        block_hashs=list(range(1, cache_len // 64 + 1)),
        update_refs=True,
        mm_input_spans=req.mm_input_spans,
    )
    tree.dec_node_ref_counter(req.shared_kv_node)


@pytest.mark.parametrize("shared_prefix", [False, True])
@pytest.mark.parametrize("allocated_pages", [0, 1, 2])
def test_offload_resolves_only_allocated_pages_and_requires_big_slots(
    monkeypatch,
    linear_cache,
    shared_prefix,
    allocated_pages,
):
    from lightllm.server.router.model_infer.mode_backend import multi_level_kv_cache as common

    full, resources, requests, config = linear_cache
    slots = resources.bounded_att_big_page_allocator.alloc(allocated_pages) if allocated_pages else []
    shared_slots = [slots[0]] if shared_prefix and slots else []
    monkeypatch.setattr(
        g_infer_context, "radix_cache", SimpleNamespace(get_big_page_ids_by_node=lambda node: shared_slots)
    )
    big_slots = {128 * (i + 1): slot for i, slot in enumerate(slots) if not shared_prefix or i > 0}
    req = SimpleNamespace(
        req_idx=0,
        shared_kv_node=None,
        hybrid_len_to_big_page_id=big_slots,
        tail_small_page_buffer_id=None,
        cur_kv_len=256,
        hold_kv_len=256,
        cache_tiers=(CacheTier.CPU,),
        shm_req=SimpleNamespace(
            input_len=257,
            token_hash_list=SimpleNamespace(get_all=lambda: [11, 22]),
            token_hash_page_len_list=SimpleNamespace(get_all=lambda: [128, 256]),
        ),
    )
    attach_req_token_index(req, requests, torch.arange(256, dtype=torch.int32))
    requested_hashes = []
    writes = []

    def allocate_pages(hashes, disk_offload_enable):
        requested_hashes.append(list(hashes))
        return list(range(allocated_pages)) + [-1] * (len(hashes) - allocated_pages), [False] * len(hashes)

    def write_to_cpu(
        token_indices,
        cpu_page_buffers,
        cpu_page_indices,
        **kwargs,
    ):
        writes.append(
            (token_indices.numel(), cpu_page_indices, kwargs["big_page_slot_ids"], kwargs["small_page_slot_ids"])
        )

    module = MultiLevelKvCacheModule.__new__(MultiLevelKvCacheModule)
    module.args = get_env_start_args()
    module.gloo_group = None
    module.backend = SimpleNamespace(
        is_master_in_dp=True,
        is_hybrid_att_model=True,
        dp_world_size=1,
        model=SimpleNamespace(att_state_manager=resources, req_manager=requests),
    )
    module.cpu_cache_client = SimpleNamespace(
        lock=SimpleNamespace(acquire_sleep1ms=lambda: None, release=lambda: None),
        allocate_pages=allocate_pages,
        cpu_kv_cache_tensor=torch.empty((2, 1), dtype=torch.uint8),
    )
    monkeypatch.setattr(resources.get_cpu_cache_operator(), "write_req", write_to_cpu)
    broadcasts = []
    monkeypatch.setattr(common.dist, "broadcast_object_list", lambda data, **kwargs: broadcasts.append(data))
    task = module.write_req_to_cpu(req)
    if allocated_pages == 0:
        assert task is None
        assert req.cpu_cache_offload_task_status == InferReq._CpuCacheTaskStatus.FINISHED
        assert requested_hashes == [[11, 22]]
        assert broadcasts == [[0]]
        assert writes == []
        return
    task.sync_event.synchronize()
    assert broadcasts == [
        [
            {
                "item_size": allocated_pages,
                "page_list": list(range(allocated_pages)),
                "ready_list": [False] * allocated_pages,
            }
        ]
    ]
    # 即使 CPU 只分配一页，也申请完整可缓存范围；未选中的 256 位置不要求提供槽位。
    assert requested_hashes == [[11, 22]]
    assert writes == [(allocated_pages * 128, list(range(allocated_pages)), slots, [])]

    # 实际选中页缺失时直接暴露错误，不缩短写出范围，也不提交部分搬运。
    missing_length = allocated_pages * 128
    if shared_prefix and allocated_pages == 1:
        shared_slots.clear()
    else:
        del req.hybrid_len_to_big_page_id[missing_length]
    with pytest.raises(KeyError) as error:
        module.write_req_to_cpu(req)
    assert error.value.args == (missing_length,)
    assert requested_hashes == [[11, 22], [11, 22]]
    assert len(writes) == 1
