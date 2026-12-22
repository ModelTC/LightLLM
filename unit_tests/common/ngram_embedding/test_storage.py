import errno
import mmap
import os
from uuid import uuid4

import pytest
import torch

from lightllm.common.basemodel.layer_weights.meta_weights.engram import storage
from lightllm.models.qwen4_moe.layer_weights.engram_weight import Qwen4EngramWeight
from lightllm.utils import cuda_host_memory
from lightllm.utils.envs_utils import get_unique_server_name

SHARDS = [f"table.shard_{index}.weight" for index in range(4)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("offload,dtype", [(False, torch.float16), (True, torch.bfloat16)])
def test_streamed_tp_shards_and_gather_replay(monkeypatch, runtime_start_args, offload, dtype):
    # Exercise a lookup across two registrations (row 12 on a 4 KiB host).
    monkeypatch.setattr(cuda_host_memory, "HOST_REGISTER_CHUNK_BYTES", mmap.PAGESIZE)
    monkeypatch.setenv("LIGHTLLM_DP_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_DP_WORLD_SIZE", "3")
    table = (torch.arange(1024 * 160).view(1024, 160) % 127 - 64).to(dtype)
    ids = torch.tensor([[0, 12, 341], [511, 682, 1023]], device="cuda")
    weights = []
    for rank in range(3):
        monkeypatch.setenv("LIGHTLLM_CURRENT_RANK_IN_DP", str(rank))
        shard = Qwen4EngramWeight(SHARDS, 1024, 160, dtype, offload=offload)
        for index in (2, 0, 3, 1):
            shard.load_hf_weights({SHARDS[index]: table[index * 256 : (index + 1) * 256]})
        assert shard.verify_load()
        assert shard.weight.is_pinned() == offload
        weights.append(shard)

    def gather():
        return torch.stack([shard._lookup_shard(ids) for shard in weights]).sum(0)

    expected = table.cuda()
    torch.testing.assert_close(gather(), expected[ids].flatten(1), atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = gather()
    ids.copy_(torch.tensor([[1023, 681, 512], [340, 256, 17]], device="cuda"))
    graph.replay()
    torch.testing.assert_close(actual, expected[ids].flatten(1), atol=0, rtol=0)
    graph.reset()


def test_engram_capacity_checked_only_on_creation(monkeypatch, runtime_start_args):
    name = "engram_capacity_" + uuid4().hex
    monkeypatch.setattr("lightllm.utils.shm_utils.get_unique_server_name", lambda: "capacity_test")
    layout = ((16, torch.uint8),)
    with monkeypatch.context() as context:
        context.setattr(os, "fstatvfs", lambda descriptor: os.statvfs_result((4096, 4096, 1, 0, 0, 0, 0, 0, 0, 255)))
        with pytest.raises(OSError) as error:
            storage.EngramHostStorage(1, layout, 1, name)
        assert error.value.errno == errno.ENOSPC
    with pytest.raises(FileNotFoundError):
        storage.create_or_link_shm(name, 17, force_mode="link")
    owner = storage.EngramHostStorage(1, layout, 1, name)
    peer = None
    try:
        owner.buffer.fill_(7)
        monkeypatch.setattr(os, "fstatvfs", lambda descriptor: pytest.fail("charged an existing segment"))
        peer = storage.EngramHostStorage(1, layout, 1, name)
        assert peer.buffer.tolist() == [7] * 16
    finally:
        if peer is not None:
            peer.buffer.untyped_storage()._shared_memory_owner.close()
        owner_shm = owner.buffer.untyped_storage()._shared_memory_owner
        owner_shm.close()
        owner_shm.unlink()


def test_engram_capacity_exact_fit_and_statvfs_error_cleanup(monkeypatch, runtime_start_args):
    name = "engram_capacity_edge_" + uuid4().hex
    monkeypatch.setattr("lightllm.utils.shm_utils.get_unique_server_name", lambda: "capacity_test")
    layout = ((16, torch.uint8),)

    def fail_fstatvfs(descriptor):
        raise OSError(errno.EBADF, "bad fd")

    with monkeypatch.context() as context:
        context.setattr(os, "fstatvfs", fail_fstatvfs)
        with pytest.raises(OSError) as error:
            storage.EngramHostStorage(1, layout, 1, name)
        assert error.value.errno == errno.EBADF
    with pytest.raises(FileNotFoundError):
        storage.create_or_link_shm(name, 17, force_mode="link")

    monkeypatch.setattr(os, "fstatvfs", lambda descriptor: os.statvfs_result((1, 1, 17, 17, 17, 0, 0, 0, 0, 255)))
    owner = storage.EngramHostStorage(1, layout, 1, name)
    try:
        assert owner.buffer.numel() == 16
    finally:
        owner_shm = owner.buffer.untyped_storage()._shared_memory_owner
        owner_shm.close()
        owner_shm.unlink()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_dp_peers_share_storage_and_checkpoint_progress(monkeypatch, runtime_start_args):
    monkeypatch.setenv("LIGHTLLM_DP_SIZE", "2")
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "engram_test_" + uuid4().hex)
    get_unique_server_name.cache_clear()
    mappings = []
    create_mapping = storage.create_or_link_shm

    def track_mapping(name, size, **kwargs):
        mapping = create_mapping(name, size, **kwargs)
        mappings.append(mapping)
        return mapping

    monkeypatch.setattr(storage, "create_or_link_shm", track_mapping)
    try:
        first, peer = [Qwen4EngramWeight(SHARDS, 32, 32, torch.bfloat16, offload=True) for _ in range(2)]
        table = torch.arange(32 * 32).view(32, 32).bfloat16()
        for index, part in enumerate(table.chunk(4)):
            owner = first if index % 2 == 0 else peer
            owner.load_hf_weights({SHARDS[index]: part})
        assert mappings[0].name == mappings[1].name
        assert first.verify_load()
        torch.testing.assert_close(peer.weight, table, atol=0, rtol=0)
        ids = torch.tensor([0, 15, 16, 31], device="cuda")
        torch.testing.assert_close(first.lookup(ids, tp_group=None), table.cuda()[ids], atol=0, rtol=0)
    finally:
        if mappings:
            mappings[0].unlink()
        get_unique_server_name.cache_clear()
