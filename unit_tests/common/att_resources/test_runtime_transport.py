from __future__ import annotations

from unit_tests.common.att_resources.model_helpers import window_states, linear_states

from unit_tests.common.att_resources.model_helpers import full_state_test_fields

from unit_tests.common.att_resources.model_helpers import full_state_test_buffers

from unit_tests.common.att_resources.model_helpers import read_kv_storage

from typing import TYPE_CHECKING
from unit_tests.common.att_resources.model_helpers import main_linear_state
from types import SimpleNamespace
from contextlib import nullcontext
import pickle
import traceback
import uuid

import pytest
import torch
import torch.multiprocessing as mp

from lightllm.common.attention.state import AttentionStateManager
from lightllm.common.attention.state.allocators import FullAttKVAllocator
from lightllm.common.attention.state.bounded_att.copy_kernel import copy_bounded_att_tensors
from lightllm.server.router.model_infer import shared_att_resources_utils
from lightllm.server.router.model_infer.mode_backend.pd.resource_io import allocate_transfer_buffer, copy_page
from unit_tests.common.att_resources.test_model_resources import make_resources
from unit_tests.common.att_resources.test_quantized_full_state import KINDS, make_quant_state, assert_token_fields_equal

if TYPE_CHECKING:
    from easydict import EasyDict
    from multiprocessing.connection import Connection


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cpu_pd_and_dp_model_layouts_cover_quantized_fields(
    kind: str,
    device: str,
    pd_args: EasyDict,
    monkeypatch: pytest.MonkeyPatch,
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    pd_args.cpu_cache_token_page_size = pd_args.pd_kv_page_size = 4
    src, dst = make_quant_state(kind, device), make_quant_state(kind, device)
    managers = []
    for state in (src, dst):
        manager = AttentionStateManager(request_capacity=2)
        manager.register_state("main", state)
        manager.full_att_allocator = FullAttKVAllocator(8, 4, pin_memory=False)
        manager.finish_state_registration()
        managers.append(manager)
    src, dst = [manager.get_full_attention_states("main")[0] for manager in managers]
    for i, field in enumerate(full_state_test_fields(src, full_state_test_buffers(src)).values()):
        if "token" in field.axes:
            field.tensor.fill_(i + 3)
    source_indices = torch.tensor([1, 3], dtype=torch.int32, device=device)
    pd_indices = torch.tensor([4, 6], dtype=torch.int64, device=device)
    cpu_indices = torch.tensor([5, 7], dtype=torch.int64, device=device)
    dp_indices = torch.tensor([0, 2], dtype=torch.int64, device=device)

    def reject_host_list(tensor: torch.Tensor) -> list[int]:
        pytest.fail("transfer paths must not convert Tensor indices to Python lists")

    monkeypatch.setattr(torch.Tensor, "tolist", reject_host_list)
    page = allocate_transfer_buffer(managers[0], 1, device=device)
    if device == "cpu":
        with pytest.raises(AssertionError, match=r"^pd_page_buffers must be on \w+, got cpu$"):
            copy_page(
                node_att_managers=[managers[0]],
                pd_page_buffers=page,
                pd_page_index=0,
                dp_rank_in_node=0,
                tp_world_size=1,
                token_indices=source_indices,
                write_to_pd_page=True,
            )
    else:
        copy_page(
            node_att_managers=[managers[0]],
            pd_page_buffers=page,
            pd_page_index=0,
            dp_rank_in_node=0,
            tp_world_size=1,
            token_indices=source_indices,
            write_to_pd_page=True,
        )
        copy_page(
            node_att_managers=[managers[1]],
            pd_page_buffers=page,
            pd_page_index=0,
            dp_rank_in_node=0,
            tp_world_size=1,
            token_indices=pd_indices,
            write_to_pd_page=False,
        )
        assert_token_fields_equal(
            source=src,
            source_ids=[1, 3],
            target=dst,
            target_ids=[4, 6],
        )

    cpu_pages = torch.empty(
        (1, managers[0].get_cpu_cache_operator().get_page_bytes()), dtype=torch.uint8, pin_memory=device == "cuda"
    )
    if device == "cpu":
        with pytest.raises(AssertionError, match=r"^kv?_storage must be on \w+, got cpu$"):
            managers[0].get_cpu_cache_operator().write_req(
                token_indices=source_indices,
                cpu_page_buffers=cpu_pages,
                cpu_page_indices=[0],
                layouts=managers[0].get_cpu_cache_operator().get_page_layouts(),
            )
    else:
        managers[0].get_cpu_cache_operator().write_req(
            token_indices=source_indices,
            cpu_page_buffers=cpu_pages,
            cpu_page_indices=[0],
            layouts=managers[0].get_cpu_cache_operator().get_page_layouts(),
        )
        if device == "cuda":
            torch.cuda.synchronize()
        managers[1].get_cpu_cache_operator().read_req(
            cpu_page_buffers=cpu_pages,
            cpu_page_indices=[0],
            token_indices=cpu_indices,
            layouts=managers[1].get_cpu_cache_operator().get_page_layouts(),
        )
        assert_token_fields_equal(
            source=src,
            source_ids=[1, 3],
            target=dst,
            target_ids=[5, 7],
        )

    if device == "cpu":
        with pytest.raises(AssertionError, match=r"^src_token_indices must be on \w+, got cpu$"):
            managers[1].get_dp_shared_operator().copy_from_dp(
                remote_att_manager=managers[0],
                src_token_indices=source_indices,
                dst_token_indices=dp_indices,
                src_big_page_ids=[],
                dst_big_page_ids=[],
                src_req_indices=[0],
                dst_req_indices=[0],
            )
        return
    managers[1].get_dp_shared_operator().copy_from_dp(
        remote_att_manager=managers[0],
        src_token_indices=source_indices,
        dst_token_indices=dp_indices,
        src_big_page_ids=[],
        dst_big_page_ids=[],
        src_req_indices=[0],
        dst_req_indices=[0],
    )
    assert_token_fields_equal(
        source=src,
        source_ids=[1, 3],
        target=dst,
        target_ids=[0, 2],
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("glm", [False, True])
@pytest.mark.parametrize("source_device", [0, 1])
@pytest.mark.parametrize("copy_big_pages", [False, True])
def test_dp_fetch_restores_baseline_runtime_and_full_token_fields(
    monkeypatch: pytest.MonkeyPatch,
    glm: bool,
    source_device: int,
    copy_big_pages: bool,
):
    if source_device >= torch.cuda.device_count():
        pytest.skip("two CUDA devices required")
    from lightllm.server.router.model_infer.mode_backend.dp_backend import dp_shared_kv_trans as module

    with torch.cuda.device(source_device):
        source, source_full = make_resources(
            glm=glm,
            tp=1,
            rank=0,
            mtp=2,
        )
    with torch.cuda.device(0):
        target, target_full = make_resources(
            glm=glm,
            tp=1,
            rank=0,
            mtp=2,
        )
    if source_device != 0:
        # 此测试直接传入另一张卡的 Tensor，未走 IPC 导入；装配阶段先建立 peer 映射。
        # 生产拷贝入口只使用已映射的资源，不负责打开设备间访问。
        from cuda.bindings import runtime

        (error,) = runtime.cudaDeviceEnablePeerAccess(source_device, 0)
        assert error in (runtime.cudaError_t.cudaSuccess, runtime.cudaError_t.cudaErrorPeerAccessAlreadyEnabled)
    for i, field in enumerate(full_state_test_fields(source_full, full_state_test_buffers(source_full)).values()):
        if "token" in field.axes:
            field.tensor.fill_(i + 5)
    main_linear_state(source).conv_state.fill_(-1)
    main_linear_state(source).conv_state[:, 1, ..., :2].fill_(13)
    main_linear_state(source).ssm_state[:, 3].fill_(17)
    if glm:
        source.main_compressor_indexer_w4_s4_bf16_state.buffer[:, 1].fill_(23)
        target.main_compressor_indexer_w4_s4_bf16_state.buffer[:, 2].fill_(29)
    torch.cuda.synchronize(source_device)
    # 同时验证运行态与指定大页复制，保留其他页及小页快照。
    for pool in (main_linear_state(target).big_pages_pool, main_linear_state(target).small_pages_pool):
        pool.conv_state.fill_(41)
        pool.ssm_state.fill_(43)
    src_big_page_ids, dst_big_page_ids = [], []
    if copy_big_pages:
        src_big_page_ids = source.bounded_att_big_page_allocator.alloc(1)
        dst_big_page_ids = target.bounded_att_big_page_allocator.alloc(1)
        source_pool = main_linear_state(source).big_pages_pool
        source_pool.conv_state[src_big_page_ids[0]].fill_(51)
        source_pool.ssm_state[src_big_page_ids[0]].fill_(53)
    req = SimpleNamespace(
        req_idx=2,
        cur_kv_len=4,
        hold_kv_len=8,
        hybrid_len_to_big_page_id={},
    )
    task = module.TransTask(
        dst_req=req,
        src_dp_rank=1,
        src_req_idx=1,
        src_token_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=f"cuda:{source_device}"),
        dst_token_indices=torch.tensor([8, 9, 10, 11]),
        src_big_page_ids=src_big_page_ids,
        dst_big_page_ids=dst_big_page_ids,
    )
    syncs = []

    def barrier(group: str):
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(source_device)
        assert req.cur_kv_len == 4
        assert not req.hybrid_len_to_big_page_id
        syncs.append(group)

    monkeypatch.setattr(module.dist, "barrier", barrier)
    worker = module.DPKVSharedMoudle.__new__(module.DPKVSharedMoudle)
    worker.backend = SimpleNamespace(
        model=SimpleNamespace(att_state_manager=target),
        dp_att_state_managers={1: source},
        is_hybrid_att_model=True,
        is_master_in_dp=False,
        node_nccl_group="node",
    )
    worker.big_page_tokens = 4
    worker.kv_trans([task])
    assert syncs == ["node"] and req.cur_kv_len == 8
    assert_token_fields_equal(
        source=source_full,
        source_ids=[0, 1, 2, 3],
        target=target_full,
        target_ids=[8, 9, 10, 11],
    )
    assert (main_linear_state(target).conv_state[:, 2, ..., :2] == 13).all()
    assert (main_linear_state(target).ssm_state[:, 6] == 17).all()
    assert main_linear_state(target).mtp_state_index[2] == 0
    assert not main_linear_state(target).conv_state[:, :2].any()
    big_pool = main_linear_state(target).big_pages_pool
    if copy_big_pages:
        page_id = dst_big_page_ids[0]
        assert (big_pool.conv_state[page_id] == 51).all()
        assert (big_pool.ssm_state[page_id] == 53).all()
        assert req.hybrid_len_to_big_page_id == {8: page_id}
    else:
        assert not req.hybrid_len_to_big_page_id
    untouched = [page for page in range(big_pool.size) if page not in dst_big_page_ids]
    assert (big_pool.conv_state[untouched] == 41).all()
    assert (big_pool.ssm_state[untouched] == 43).all()
    assert (main_linear_state(target).small_pages_pool.conv_state == 41).all()
    assert (main_linear_state(target).small_pages_pool.ssm_state == 43).all()
    if glm:
        assert torch.equal(
            target.main_compressor_indexer_w4_s4_bf16_state.buffer[:, 2].cpu(),
            source.main_compressor_indexer_w4_s4_bf16_state.buffer[:, 1].cpu(),
        )
        assert (source.main_compressor_indexer_w4_s4_bf16_state.buffer[:, 1] == 23).all()
        assert not target.main_compressor_indexer_w4_s4_bf16_state.buffer[:, :2].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("p2p", [False, True])
@pytest.mark.parametrize(
    "share_pools,ipc_kinds",
    [
        (False, ("pd",)),
        (True, ("pd", "dp")),
        (True, ("dp", "pd")),
    ],
)
def test_actual_rank_storage_ipc_separates_pd_and_dp_exports(
    monkeypatch: pytest.MonkeyPatch,
    p2p: bool,
    share_pools: bool,
    ipc_kinds: tuple[str, ...],
    cpu_args: EasyDict,
):
    cpu_args.enable_dp_prompt_cache_fetch = share_pools
    from lightllm.utils.envs_utils import get_unique_server_name
    from lightllm.utils.shm_utils import create_or_link_shm

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "att-ipc-" + uuid.uuid4().hex)
    get_unique_server_name.cache_clear()
    monkeypatch.setattr(shared_att_resources_utils, "get_current_rank_in_node", lambda: 0)
    if p2p and torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices required for IPC peer mapping")
    monkeypatch.setattr(shared_att_resources_utils, "kv_trans_use_p2p", lambda: p2p)
    monkeypatch.setattr(mp.reductions.reduce_tensor, "__code__", mp.reductions.reduce_tensor.__code__)
    source_device = int(p2p)
    with torch.cuda.device(source_device):
        resources, full = make_resources(
            glm=True,
            tp=1,
            rank=0,
            mtp=2,
        )
    for storage_buffer in full_state_test_buffers(full).values():
        storage_buffer.fill_(9)
    for storage_buffer in full_state_test_buffers(full).values():
        storage_buffer[:, 4].zero_()
    main_linear_state(resources).conv_state.fill_(11)
    resources.main_compressor_indexer_w4_s4_bf16_state.buffer.fill_(7)
    for state in linear_states(resources):
        for pool in (state.big_pages_pool, state.small_pages_pool):
            if pool is not None:
                pool.conv_state.zero_()
                pool.ssm_state.zero_()
    slot = resources.bounded_att_big_page_allocator.alloc(1)
    with torch.cuda.device(source_device):
        resources.save_bounded_att_runtime_to_pages(
            req_indices=[0],
            state_token_lens=[8],
            page_kind="big",
            page_slot_ids=slot,
        )
    mapping = torch.zeros((3, 16), dtype=torch.int32, device=f"cuda:{source_device}")
    mapping[1, 0] = 7
    torch.cuda.synchronize(source_device)
    for kind in ipc_kinds:
        shared_att_resources_utils.publish_att_resources(
            resources=resources,
            request_mapping=mapping,
            kind=kind,
            reader_count=1,
        )
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_ipc_worker, args=(child, ipc_kinds))
    process.start()
    child.close()
    try:
        assert parent.poll(45), "CUDA IPC child did not finish"
        error = parent.recv()
        assert error is None, error
        assert (read_kv_storage(full)[:, 4] == 9).all()
        window = resources.main_compressor_indexer_w4_s4_bf16_state
        assert not window.buffer[:, 1, :, : window.config.gate_offset].any()
        assert torch.isneginf(window.buffer[:, 1, :, window.config.gate_offset :]).all()
        assert (main_linear_state(resources).conv_state == 11).all()
        assert (main_linear_state(resources).big_pages_pool.conv_state[slot[0]] == 11).all()
        assert not main_linear_state(resources).big_pages_pool.ssm_state[slot[0]].any()
        if share_pools:
            assert main_linear_state(resources).small_pages_pool.conv_state.flatten()[0].item() == 37
        assert resources.bounded_att_big_page_allocator.free_count == 1
        parent.send(None)
        process.join(10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)
        parent.close()
        for kind in ipc_kinds:
            shm = create_or_link_shm(f"rank_storage_{kind}_0", expected_size=-1, force_mode="link")
            shm.close()
            shm.unlink()
        get_unique_server_name.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("source_tp,target_tp", [(1, 4), (4, 1), (2, 8), (8, 2)])
def test_qwen_pd_reshards_full_and_linear_replicated_heads(source_tp: int, target_tp: int, pd_args: EasyDict):
    pd_args.pd_kv_page_size = 128
    source = [
        make_resources(
            glm=False,
            tp=source_tp,
            rank=rank,
            mtp=2,
        )
        for rank in range(source_tp)
    ]
    target = [
        make_resources(
            glm=False,
            tp=target_tp,
            rank=rank,
            mtp=2,
        )
        for rank in range(target_tp)
    ]
    for rank, (manager, full) in enumerate(source):
        for field_index, field in enumerate(full_state_test_fields(full, full_state_test_buffers(full)).values()):
            for local_head in range(full.config.head_num):
                head = rank * full.config.head_num // max(1, source_tp // 2) + local_head
                field.tensor[:, :, local_head].fill_(100 * field_index + head)
        cfg = main_linear_state(manager).config
        offset = 0
        for group, (local_heads, global_heads) in enumerate(
            ((cfg.num_k_heads, 2), (cfg.num_k_heads, 2), (cfg.num_v_heads, 4))
        ):
            start = rank * local_heads // max(1, source_tp // global_heads)
            for head in range(local_heads):
                main_linear_state(manager).conv_state[:, 1, offset + head * 8 : offset + (head + 1) * 8, :2].fill_(
                    10 * group + start + head
                )
            offset += local_heads * 8
        start = rank * cfg.num_v_heads // max(1, source_tp // 4)
        for head in range(cfg.num_v_heads):
            main_linear_state(manager).ssm_state[:, 3, head].fill_(30 + start + head)
    page = allocate_transfer_buffer(source[0][0], 1, device="cuda")
    for kind in ("kv", "att_state"):
        copy_page(
            node_att_managers=[m for m, _ in source],
            pd_page_buffers=page,
            pd_page_index=0,
            dp_rank_in_node=0,
            tp_world_size=source_tp,
            token_indices=torch.tensor([0, 3], dtype=torch.long, device="cuda"),
            task_kind=kind,
            req_idx=1,
            state_token_len=8,
            write_to_pd_page=True,
        )
        copy_page(
            node_att_managers=[m for m, _ in target],
            pd_page_buffers=page,
            pd_page_index=0,
            dp_rank_in_node=0,
            tp_world_size=target_tp,
            token_indices=torch.tensor([4, 7], dtype=torch.long, device="cuda"),
            task_kind=kind,
            req_idx=2,
            state_token_len=8,
            write_to_pd_page=False,
        )
    for rank, (manager, full) in enumerate(target):
        for field_index, field in enumerate(full_state_test_fields(full, full_state_test_buffers(full)).values()):
            for local_head in range(full.config.head_num):
                head = rank * full.config.head_num // max(1, target_tp // 2) + local_head
                assert (field.tensor[:, [4, 7], local_head] == 100 * field_index + head).all()
        cfg = main_linear_state(manager).config
        offset = 0
        for group, (local_heads, global_heads) in enumerate(
            ((cfg.num_k_heads, 2), (cfg.num_k_heads, 2), (cfg.num_v_heads, 4))
        ):
            start = rank * local_heads // max(1, target_tp // global_heads)
            for head in range(local_heads):
                actual = main_linear_state(manager).conv_state[:, 2, offset + head * 8 : offset + (head + 1) * 8, :2]
                assert (actual == 10 * group + start + head).all()
            offset += local_heads * 8
        start = rank * cfg.num_v_heads // max(1, target_tp // 4)
        for head in range(cfg.num_v_heads):
            assert (main_linear_state(manager).ssm_state[:, 6, head] == 30 + start + head).all()
        assert main_linear_state(manager).mtp_state_index[2] == 0


@pytest.mark.parametrize("kind", ["pd", "dp"])
def test_ipc_readers_accept_different_pickle_lengths(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """各读者独立导出；模拟 IPC 计数变化引起的长度差异，并验证补齐后仍可逐份读取。"""
    resources = SimpleNamespace(
        get_pd_operator=lambda: SimpleNamespace(create_ipc_copy=lambda: {"kind": "pd"}),
        get_dp_shared_operator=lambda: SimpleNamespace(create_ipc_copy=lambda: {"kind": "dp"}),
    )
    mapping = [[0, 1, 2]]
    payloads = []
    storage = {}

    def serialize(value: tuple[object, object]) -> memoryview:
        payload = pickle.dumps(value) + b"\0" * (3 * len(payloads))
        payloads.append(payload)
        return memoryview(payload)

    def shared_memory(name: str, expected_size: int, force_mode: str) -> SimpleNamespace:
        if force_mode == "create":
            storage[name] = SimpleNamespace(buf=bytearray(expected_size), close=lambda: None)
        return storage[name]

    monkeypatch.setattr(shared_att_resources_utils, "kv_trans_use_p2p", lambda: False)
    monkeypatch.setattr(shared_att_resources_utils, "get_current_rank_in_node", lambda: 0)
    monkeypatch.setattr(shared_att_resources_utils, "get_service_shm_name", lambda name: name)
    monkeypatch.setattr(shared_att_resources_utils, "FileLock", lambda path: nullcontext())
    monkeypatch.setattr(shared_att_resources_utils, "create_or_link_shm", shared_memory)
    monkeypatch.setattr(shared_att_resources_utils.ForkingPickler, "dumps", serialize)

    shared_att_resources_utils.publish_att_resources(
        resources=resources,
        request_mapping=mapping,
        kind=kind,
        reader_count=3,
    )
    assert len(payloads) == 3 and len({len(payload) for payload in payloads}) == 3
    buffer = storage[f"rank_storage_{kind}_0"].buf
    slot_bytes = int.from_bytes(buffer[4:8], "little")
    assert slot_bytes == max(len(payload) for payload in payloads)
    for index, payload in enumerate(payloads):
        assert buffer[8 + index * slot_bytes : 8 + (index + 1) * slot_bytes] == payload.ljust(slot_bytes, b"\0")
    for _ in payloads:
        imported_resources, imported_mapping = shared_att_resources_utils.load_att_resources(rank_in_node=0, kind=kind)
        assert imported_resources == {"kind": kind}
        assert imported_mapping == mapping
    with pytest.raises(RuntimeError, match="exhausted"):
        shared_att_resources_utils.load_att_resources(rank_in_node=0, kind=kind)


def _ipc_worker(connection: Connection, ipc_kinds: tuple[str, ...]) -> None:
    try:
        torch.cuda.set_device(0)
        for kind in ipc_kinds:
            resources, mapping = shared_att_resources_utils.load_att_resources(0, kind=kind)
            assert resources._state_registration_finished
            assert resources.full_att_allocator is None
            assert resources.bounded_att_big_page_allocator is None
            assert resources.bounded_att_small_page_allocator is None
            if kind == "dp":
                for state in linear_states(resources):
                    assert state.big_pages_pool.conv_state.is_shared()
                    assert not state.big_pages_pool.conv_state.is_pinned()
                resources.get_dp_shared_operator().register_page_pools_pin_memory()
                resources.get_dp_shared_operator().register_page_pools_pin_memory()
            for state in linear_states(resources):
                for pool in (state.big_pages_pool, state.small_pages_pool):
                    if kind == "dp":
                        assert pool is not None
                        assert pool.conv_state.is_pinned() and pool.ssm_state.is_pinned()
                        copied = torch.empty_like(pool.conv_state, device="cuda")
                        copy_bounded_att_tensors([(pool.conv_state, copied)])
                        torch.cuda.synchronize()
                        assert torch.equal(copied.cpu(), pool.conv_state)
                    else:
                        assert pool is None
            if kind == "dp":
                main_linear_state(resources).small_pages_pool.conv_state.flatten()[0] = 37
            assert not hasattr(resources, "req_to_token_indexs")
            assert mapping[1, 0].item() == 7
            resources.copy_full_att_tokens(
                torch.tensor([0], dtype=torch.long, device="cuda"), torch.tensor([4], dtype=torch.long, device="cuda")
            )
            for window in window_states(resources):
                window.reset_bounded_att_state([1])
            torch.cuda.synchronize()
            # 一类通道耗尽不会影响另一类通道的读取计数。
            with pytest.raises(RuntimeError, match="exhausted"):
                shared_att_resources_utils.load_att_resources(0, kind=kind)
        connection.send(None)
        # Keep imported tensors alive until the parent has checked the writes.
        connection.recv()
    except BaseException:
        connection.send(traceback.format_exc())
    finally:
        AttentionStateManager._get_states.cache_clear()
        connection.close()
