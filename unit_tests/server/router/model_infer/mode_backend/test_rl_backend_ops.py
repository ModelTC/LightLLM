from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import lightllm.platform as platform_pkg
from lightllm.common.attention.state.allocators import FullAttKVAllocator
from lightllm.common.req_manager import ReqManager
from lightllm.common.req_manager.base import _ReqIndexPool
from lightllm.server.io_struct import UpdateWeightsFromIPCReq
from lightllm.server.router.model_infer.mode_backend.rl_backend_ops import RlBackendOps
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
        target_device=lambda device_id=0: SimpleNamespace(type="musa", index=device_id),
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
    receiver.assert_called_once_with(zmq_handle=address, device=runtime.target_device(device_id=1), use_shm=use_shm)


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
