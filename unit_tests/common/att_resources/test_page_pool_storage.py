from __future__ import annotations

import gc
import mmap
from typing import TYPE_CHECKING

import pytest
import torch
import torch.multiprocessing as mp

from lightllm.common.attention.state.bounded_att import ConvSSMStateConfig, GDNPagesPool, KDAPagesPool
from lightllm.common.attention.state.bounded_att import utils
from lightllm.common.attention.state.bounded_att.copy_kernel import copy_bounded_att_tensors
from lightllm.utils import cuda_host_memory

if TYPE_CHECKING:
    from easydict import EasyDict
    from multiprocessing.queues import Queue


@pytest.mark.parametrize("pool_cls", [KDAPagesPool, GDNPagesPool])
@pytest.mark.parametrize("dp_fetch", [False, True])
@pytest.mark.parametrize("pin_memory", [False, True])
def test_page_pool_allocation_strategy(
    cpu_args: EasyDict,
    pool_cls: type[KDAPagesPool] | type[GDNPagesPool],
    dp_fetch: bool,
    pin_memory: bool,
) -> None:
    if pin_memory and not torch.cuda.is_available():
        pytest.skip("CUDA required for pinned memory")
    cpu_args.enable_dp_prompt_cache_fetch = dp_fetch
    config = ConvSSMStateConfig(
        logical_layer_ids=(0, 2),
        global_k_heads=1,
        global_v_heads=1,
        key_dim=4,
        value_dim=4,
        conv_width=3,
        conv_dtype=torch.bfloat16,
        ssm_dtype=torch.float32,
    )
    pool = pool_cls(size=2, config=config, pin_memory=pin_memory)
    assert pool.conv_state.shape == (2, 2, 12, 3)
    assert pool.ssm_state.shape == (2, 2, 1, 4, 4)
    assert pool.conv_state.dtype == torch.bfloat16
    assert pool.ssm_state.dtype == torch.float32
    for tensor in (pool.conv_state, pool.ssm_state):
        assert tensor.is_shared() == dp_fetch
        assert tensor.is_pinned() == pin_memory
        tensor.fill_(7)
        assert torch.all(tensor == 7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shared", [False, True])
def test_registration_lives_until_last_view(
    cpu_args: EasyDict,
    monkeypatch: pytest.MonkeyPatch,
    shared: bool,
) -> None:
    cpu_args.enable_dp_prompt_cache_fetch = shared
    page = mmap.PAGESIZE
    monkeypatch.setattr(cuda_host_memory, "HOST_REGISTER_CHUNK_BYTES", page)
    tensor = utils.create_page_pool_tensor(size=(2 * page + 13,), dtype=torch.uint8)
    ptr = tensor.data_ptr()
    end = ptr + tensor.nbytes
    unregistered = []
    unregister = cuda_host_memory.unregister_host_memory

    def record_unregister(address: int) -> None:
        # gc.collect() 也会回收其他测试遗留的存储，只统计当前页池的注销操作。
        if ptr <= address < end:
            unregistered.append(address)
        unregister(address)

    monkeypatch.setattr(cuda_host_memory, "unregister_host_memory", record_unregister)
    assert tensor.is_shared() == shared
    view = tensor[page - 1 :]
    cuda_host_memory.register_cpu_tensor_storage(view, chunked=True)
    values = torch.full_like(view, 13, device="cuda")
    copy_bounded_att_tensors([(values, view)])
    result = torch.empty_like(values)
    copy_bounded_att_tensors([(view, result)])
    assert torch.equal(values, result)
    del tensor
    gc.collect()
    assert not unregistered
    assert view.is_pinned()
    del view
    gc.collect()
    assert unregistered == [ptr + 2 * page, ptr + page, ptr]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_page_pool_keeps_device_allocation(cpu_args: EasyDict) -> None:
    cpu_args.enable_dp_prompt_cache_fetch = True
    tensor = utils.create_page_pool_tensor(size=(8,), dtype=torch.float32, device="cuda")
    assert tensor.device.type == "cuda"
    assert not tensor.is_pinned()


@pytest.mark.parametrize("shared", [False, True])
def test_empty_pool_skips_cuda_registration(
    cpu_args: EasyDict,
    monkeypatch: pytest.MonkeyPatch,
    shared: bool,
) -> None:
    cpu_args.enable_dp_prompt_cache_fetch = shared

    def unexpected_cuda_init() -> None:
        pytest.fail("empty storage must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "current_device", unexpected_cuda_init)
    tensor = utils.create_page_pool_tensor(size=(0, 4), dtype=torch.float32)
    assert tensor.shape == (0, 4)
    assert tensor.is_shared() == shared


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
@pytest.mark.parametrize("pool_cls", [KDAPagesPool, GDNPagesPool])
def test_pinned_page_pool_survives_queue_on_another_gpu(
    cpu_args: EasyDict,
    pool_cls: type[KDAPagesPool] | type[GDNPagesPool],
) -> None:
    cpu_args.enable_dp_prompt_cache_fetch = True
    torch.cuda.set_device(0)
    config = ConvSSMStateConfig(
        logical_layer_ids=(0, 2),
        global_k_heads=1,
        global_v_heads=1,
        key_dim=4,
        value_dim=4,
        conv_width=3,
        conv_dtype=torch.float32,
        ssm_dtype=torch.float32,
    )
    pool = pool_cls(size=2, config=config)
    tensors = (pool.conv_state, pool.ssm_state)
    pointers = [tensor.data_ptr() for tensor in tensors]
    for tensor in tensors:
        values = torch.arange(tensor.numel(), device="cuda", dtype=tensor.dtype).reshape(tensor.shape)
        copy_bounded_att_tensors([(values, tensor)])
    torch.cuda.synchronize()
    # 创建端也允许重复调用，不得重复注册或复制存储。
    pool.register_pin_memory()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    result = ctx.Queue()
    worker = ctx.Process(target=_read_page_pool_on_other_gpu, args=(queue, result))
    worker.start()
    try:
        queue.put(pool)
        assert result.get(timeout=45) == [(True, False, True), (True, False, True)]
        worker.join(timeout=15)
        assert worker.exitcode == 0
        for tensor, ptr in zip(tensors, pointers):
            assert tensor.data_ptr() == ptr
            assert tensor.is_shared() and tensor.is_pinned()
            assert tensor.flatten()[0].item() == 1234
    finally:
        if worker.is_alive():
            worker.terminate()
        worker.join(timeout=5)
        queue.close()
        result.close()


def _read_page_pool_on_other_gpu(queue: Queue, result: Queue) -> None:
    torch.cuda.set_device(1)
    pool = queue.get(timeout=30)
    tensors = (pool.conv_state, pool.ssm_state)
    was_pinned = [tensor.is_pinned() for tensor in tensors]
    pointers = [tensor.data_ptr() for tensor in tensors]
    pool.register_pin_memory()
    pool.register_pin_memory()
    states = []
    for tensor, ptr, before in zip(tensors, pointers, was_pinned):
        assert tensor.data_ptr() == ptr
        values = torch.empty_like(tensor, device="cuda")
        copy_bounded_att_tensors([(tensor, values)])
        torch.cuda.synchronize()
        expected = torch.arange(tensor.numel(), device="cuda", dtype=tensor.dtype).reshape(tensor.shape)
        assert torch.equal(values, expected)
        tensor.flatten()[0] = 1234
        states.append((tensor.is_shared(), before, tensor.is_pinned()))
    result.put(states)
