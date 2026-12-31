from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import lightllm.platform as platform_pkg
from lightllm.common.attention.state.allocators import FullAttKVAllocator
from lightllm.common.req_manager import ReqManager
from lightllm.common.req_manager.base import _ReqIndexPool
from lightllm.server.io_struct import FlushCacheReq, UpdateWeightsFromIPCReq
from lightllm.server.router.model_infer.mode_backend.rl_backend_ops import RlBackendOps
from lightllm.utils import dist_utils
from lightllm.utils.kv_cache_utils import CpuKVCacheMeta
from lightllm.utils.rl import bucketed_weight_transfer, torch_cuda_ipc
from lightllm.utils.torch_memory_saver_utils import MemoryTag


@pytest.mark.parametrize("handle,use_shm", [(None, True), ("auto", False)])
def test_musa_weight_ipc_uses_device_uuid_across_visible_device_orders(
    monkeypatch: pytest.MonkeyPatch, handle: str | None, use_shm: bool
) -> None:
    monkeypatch.setattr(target=torch.cuda, name="is_available", value=lambda: False)
    uuids = ["card-a", "card-b"]
    runtime = SimpleNamespace(
        device_type="musa",
        is_available=lambda: True,
        current_device=lambda: 0,
        device_count=lambda: len(uuids),
        get_device_properties=lambda device: SimpleNamespace(uuid=uuids[device]),
        target_device=lambda device=0: SimpleNamespace(type="musa", index=device),
    )
    monkeypatch.setattr(
        target=platform_pkg, name="get_hardware_backend", value=lambda: SimpleNamespace(runtime=runtime)
    )
    assert torch_cuda_ipc.get_current_device_name() == "musa"
    address = bucketed_weight_transfer.get_zmq_handle()
    assert address == "ipc:///tmp/rl-colocate-zmq-card-a.sock"

    # 接收端的同一张物理卡编号为 1，当前线程默认卡仍为 0。
    uuids.reverse()
    assert torch_cuda_ipc.cuda_device_from_maybe_uuid(device_maybe_uuid="card-a") == 1
    receiver = Mock()
    monkeypatch.setattr(target=bucketed_weight_transfer, name="BucketedWeightReceiver", value=receiver)
    ops = RlBackendOps(backend=SimpleNamespace(current_device_id=1, logger=Mock(), model=Mock()))
    success, message = ops.update_weights_from_ipc(request=UpdateWeightsFromIPCReq(ipc_handle=handle, use_shm=use_shm))
    assert success, message
    receiver.assert_called_once_with(zmq_handle=address, device=runtime.target_device(device=1), use_shm=use_shm)


def test_musa_weight_sender_allocates_on_runtime_device(monkeypatch: pytest.MonkeyPatch) -> None:
    device = SimpleNamespace(type="musa", index=2)
    runtime = SimpleNamespace(target_device=lambda: device)
    monkeypatch.setattr(target=bucketed_weight_transfer, name="get_runtime", value=lambda: runtime)
    allocate = Mock()
    monkeypatch.setattr(
        target=bucketed_weight_transfer, name="torch", value=SimpleNamespace(empty=allocate, uint8=torch.uint8)
    )
    monkeypatch.setattr(target=bucketed_weight_transfer, name="reduce_tensor", value=Mock())
    sender = bucketed_weight_transfer.BucketedWeightSender(zmq_handle="ipc:///tmp/unused.sock", bucket_size_mb=1)
    sender.socket = Mock()
    sender._init_buffer()
    allocate.assert_called_once_with(sender.bucket_size, dtype=torch.uint8, device=device)


@pytest.mark.parametrize(
    ("tags", "should_init_hold_indexes"),
    [
        ([MemoryTag.WEIGHT], False),
        ([MemoryTag.GRAPH], False),
        ([], False),
        ([MemoryTag.KV_CACHE], True),
        (None, True),
    ],
)
def test_resume_memory_initializes_hold_indexes_only_for_kv_cache(
    tags, should_init_hold_indexes, kv_allocator_environment
):
    allocator = FullAttKVAllocator(16, page_size=4, pin_memory=False)
    req_manager = ReqManager.__new__(ReqManager)
    req_manager.req_list = _ReqIndexPool(2)
    req_manager.HOLD_REQUEST_ID = 2
    req_manager.page_size = allocator.page_size
    req_manager._cpu_token_index_blocks = np.empty((3, 2), dtype=np.int32)
    req_manager.req_to_token_indexs = torch.full((3, 8), -1, dtype=torch.int32)
    resumed = []

    def resume(tag):
        assert req_manager.req_to_token_indexs.eq(-1).all()
        resumed.append(tag)

    model = SimpleNamespace(
        torch_memory_saver=SimpleNamespace(resume=resume),
        req_manager=req_manager,
        att_state_manager=SimpleNamespace(full_att_allocator=allocator),
    )
    backend = SimpleNamespace(model=model, logger=Mock())
    ops = RlBackendOps(backend)
    ops._clear_cuda_cache = lambda: None

    success, message = ops.resume_memory_occupation(tags)

    assert success, message
    assert resumed == list(RlBackendOps.MEMORY_TAG_ORDER if tags is None else tags)
    expected = list(allocator.hold_token_indices) * 2 if should_init_hold_indexes else [-1] * 8
    assert req_manager.req_to_token_indexs[req_manager.HOLD_REQUEST_ID].tolist() == expected
    assert req_manager.req_to_token_indexs[:2].eq(-1).all()
    backend.logger.error.assert_not_called()


def test_flush_cache_drops_unreferenced_cpu_cache_pages(cpu_cache_factory):
    client = cpu_cache_factory(CpuKVCacheMeta(4, 16))
    # 更新权重前结束的请求已把两页 prompt KV 写回 CPU cache，其中一页仍被一次加载引用。
    pages, _ = client.allocate_pages(hash_keys=[11, 22], disk_offload_enable=False)
    client.update_pages_status_to_ready(page_list=pages, deref=True)
    busy_page, _ = client.query_one_page(hash_key=22)
    backend = SimpleNamespace(
        radix_cache=None,
        args=SimpleNamespace(enable_cpu_cache=True),
        is_master_in_dp=True,
        multi_level_cache_module=SimpleNamespace(cpu_cache_client=client),
        logger=Mock(),
    )

    success, message = RlBackendOps(backend).flush_cache(FlushCacheReq())

    assert success, message
    # 更新权重后的请求不能再命中旧权重的页面；仍被引用的页面保留，由日志提示。
    assert client.query_one_page(hash_key=11) == (None, False)
    assert client.page_items.linked_items[busy_page].ref_count == 1
    backend.logger.warning.assert_called_once()
    # 清空的页面可以重新分配给新的 hash。
    new_pages, ready = client.allocate_pages(hash_keys=[11, 33, 44], disk_offload_enable=False)
    assert busy_page not in new_pages and -1 not in new_pages and ready == [False, False, False]


def test_init_custom_process_group_pg_options_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch.distributed.distributed_c10d as c10d

    monkeypatch.setattr(target=c10d, name="Backend", value=lambda name: f"backend:{name}")

    fake_pg = object()
    recorded_calls: list[tuple[tuple, dict]] = []

    def helper_with_backend_options(
        group_size,
        group_rank,
        global_ranks_in_group,
        backend,
        store,
        group_name,
        backend_options=None,
        timeout=None,
        device_id=None,
    ):
        recorded_calls.append(((group_size, group_rank, backend), {"backend_options": backend_options}))
        return fake_pg, None

    def helper_with_pg_options(
        group_size,
        group_rank,
        global_ranks_in_group,
        backend,
        store,
        group_name,
        pg_options=None,
        timeout=None,
        device_id=None,
    ):
        recorded_calls.append(((group_size, group_rank, backend), {"pg_options": pg_options}))
        return fake_pg, None

    def helper_rejecting_pg_options(
        group_size,
        group_rank,
        global_ranks_in_group,
        backend,
        store,
        group_name,
        timeout=None,
        device_id=None,
    ):
        recorded_calls.append(((group_size, group_rank, backend), {}))
        return fake_pg, None

    fake_store = SimpleNamespace(set_timeout=Mock())

    # 1. pg_options=None 时不得传递 pg_options 或 backend_options
    monkeypatch.setattr(target=c10d, name="_new_process_group_helper", value=helper_rejecting_pg_options)
    try:
        pg = dist_utils.init_custom_process_group(
            backend="nccl",
            store=fake_store,
            world_size=2,
            rank=0,
            group_name="g_none",
            pg_options=None,
        )
        assert pg is fake_pg
        assert recorded_calls[-1] == ((2, 0, "backend:nccl"), {})

        # 2. PyTorch 2.6+ 签名（backend_options）
        sentinel_opts = object()
        monkeypatch.setattr(target=c10d, name="_new_process_group_helper", value=helper_with_backend_options)
        dist_utils.init_custom_process_group(
            backend="gloo",
            store=fake_store,
            world_size=2,
            rank=1,
            group_name="g_new",
            pg_options=sentinel_opts,
        )
        assert recorded_calls[-1] == ((2, 1, "backend:gloo"), {"backend_options": sentinel_opts})

        # 3. PyTorch < 2.6 签名（pg_options）
        monkeypatch.setattr(target=c10d, name="_new_process_group_helper", value=helper_with_pg_options)
        dist_utils.init_custom_process_group(
            backend="nccl",
            store=fake_store,
            world_size=2,
            rank=0,
            group_name="g_old",
            pg_options=sentinel_opts,
        )
        assert recorded_calls[-1] == ((2, 0, "backend:nccl"), {"pg_options": sentinel_opts})
    finally:
        c10d._world.pg_group_ranks.pop(fake_pg, None)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires at least 2 CUDA GPUs")
def test_init_custom_process_group_real_two_rank_broadcast_and_destroy() -> None:
    import socket
    import torch.multiprocessing as mp

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_rl_update_group_worker, args=(r, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    try:
        results = [q.get(timeout=60) for _ in range(2)]
    finally:
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
                p.join()
    assert all(p.exitcode == 0 for p in procs)
    by_rank = {r: (ok, val) for r, ok, val in results}
    assert by_rank[0] == (True, [1.25, -2.5, 3.75, 4.0])
    assert by_rank[1] == (True, [1.25, -2.5, 3.75, 4.0])


def _rl_update_group_worker(rank: int, port: int, result_queue) -> None:
    import torch.distributed as dist

    try:
        torch.cuda.set_device(rank)
        pg = dist_utils.init_custom_process_group(
            backend="nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            world_size=2,
            rank=rank,
            group_name="test_rl_update_group_2gpu",
        )
        try:
            if rank == 0:
                tensor = torch.tensor([1.25, -2.5, 3.75, 4.0], dtype=torch.float32, device=f"cuda:{rank}")
            else:
                tensor = torch.zeros(4, dtype=torch.float32, device=f"cuda:{rank}")
            dist.broadcast(tensor=tensor, src=0, group=pg)
            torch.cuda.synchronize(rank)
            result_queue.put((rank, True, tensor.cpu().tolist()))
        finally:
            dist.destroy_process_group(pg)
    except Exception as exc:
        result_queue.put((rank, False, repr(exc)))
