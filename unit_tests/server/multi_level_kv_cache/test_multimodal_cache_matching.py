import time
from typing import Callable, List
from types import SimpleNamespace

import pytest
import torch

from lightllm.server.multi_level_kv_cache.manager import MultiLevelKVCacheManager
from lightllm.utils.kv_cache_utils import CpuKVCacheMeta


def test_disk_load_uses_block_aligned_suffix_after_full_query():
    light_mem = pytest.importorskip("light_mem")
    from lightllm.server.multi_level_kv_cache.disk_cache_worker import DiskCacheWorker

    hashes = list(range(100, 111))
    page_indexes = list(range(11))
    worker = DiskCacheWorker.__new__(DiskCacheWorker)

    def query(hash_128s):
        assert hash_128s == hashes
        # A disk miss before the CPU hit boundary does not limit the loadable suffix.
        return [False, True, True, False]

    def create(hash_128s, kv_page_indexer, mode):
        assert hash_128s == hashes[3:9]
        assert kv_page_indexer.tolist() == page_indexes[3:9]
        assert mode == "r"
        return SimpleNamespace(ready=lambda: True, state=lambda: [light_mem.PyState.Finished] * 2)

    worker.service = SimpleNamespace(_n=3, query=query, create=create)
    assert worker.query_loadable_pages(hashes, start_pos=4) == 5
    assert worker.load_pages(hashes[:9], page_indexes[:9], start_pos=4)


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("hits,capacity", [(1, 7), (5, 8), (3, 6), (2, 3), (2, 4)])
def test_disk_match_preserves_cpu_hits(cpu_cache_factory: Callable, hits: int, capacity: int, success: bool) -> None:
    client = cpu_cache_factory(CpuKVCacheMeta(page_num=capacity, page_bytes=16))
    hashes = list(range(100, 106))
    prefix, _ = client.allocate_pages(hash_keys=hashes[:hits], disk_offload_enable=False)
    client.update_pages_status_to_ready(page_list=prefix, deref=False)
    client.cpu_kv_cache_tensor[prefix] = 42
    destinations = []

    def load_pages(hashs: List[int], page_indexes: List[int], start_pos: int) -> bool:
        assert hashs[start_pos:] == hashes[hits // 3 * 3 :]
        destinations.extend(page_indexes[start_pos:])
        for index in destinations[: hits % 3]:
            page = client.page_items.linked_items[index]
            assert page.is_empty() and page.ref_count == 1
        # 模拟读失败前已经写入部分数据的情况。
        client.cpu_kv_cache_tensor[destinations] = 99
        return success

    manager = MultiLevelKVCacheManager.__new__(MultiLevelKVCacheManager)
    manager.args = SimpleNamespace(enable_disk_cache=True)
    manager.cpu_cache_client = client
    manager.disk_cache_worker = SimpleNamespace(
        service=SimpleNamespace(_n=3),
        query_loadable_pages=lambda hashs, start_pos: len(hashs) - start_pos,
        load_pages=load_pages,
    )
    result, count = manager._disk_cache_match(token_hash_list=hashes, all_pages=prefix.copy())
    assert not set(prefix).intersection(destinations)
    assert all(client.page_items.linked_items[i].ref_count == 0 for i in destinations[: hits % 3])
    assert torch.all(client.cpu_kv_cache_tensor[prefix] == 42)
    assert result[:hits] == prefix
    expected = min(len(hashes) - hits, max(0, capacity - hits - hits % 3))
    assert count == (expected if success else 0)
    assert len(result) == hits + count
    if count:
        assert torch.all(client.cpu_kv_cache_tensor[result[hits:]] == 99)
    client.recycle_pages(page_list=result)
    # 临时页和请求页均可再次分配。
    pages, _ = client.allocate_pages(hash_keys=list(range(capacity)), disk_offload_enable=False)
    assert sorted(pages) == list(range(capacity))


def test_disk_match_skips_page_claimed_during_query(cpu_cache_factory: Callable) -> None:
    client = cpu_cache_factory(CpuKVCacheMeta(page_num=4, page_bytes=16))
    manager = MultiLevelKVCacheManager.__new__(MultiLevelKVCacheManager)
    manager.args = SimpleNamespace(enable_disk_cache=True)
    manager.cpu_cache_client = client

    def query_loadable_pages(hashs: List[int], start_pos: int) -> int:
        pages, _ = client.allocate_pages(hash_keys=hashs, disk_offload_enable=False)
        client.update_pages_status_to_ready(page_list=pages, deref=False)
        return len(hashs) - start_pos

    manager.disk_cache_worker = SimpleNamespace(
        service=SimpleNamespace(_n=3), query_loadable_pages=query_loadable_pages
    )
    assert manager._disk_cache_match(token_hash_list=[11, 22], all_pages=[]) == ([], 0)
    assert client.page_items.linked_items[client.page_hash_dict.get(11)].ref_count == 1


def test_disk_roundtrip_preserves_raw_pages_before_mm_boundary_trim(cpu_cache_factory, tmp_path, monkeypatch):
    light_mem = pytest.importorskip("light_mem")
    from lightllm.server.multi_level_kv_cache.disk_cache_worker import DiskCacheWorker

    client = cpu_cache_factory(CpuKVCacheMeta(3, 4096))
    pages, _ = client.allocate_pages([11, 22, 33], False)
    for index in pages:
        client.cpu_kv_cache_tensor[index].fill_(index + 1)
    client.update_pages_status_to_ready(pages, disk_offload_enable=True, token_num_in_page_list=768)
    expected = client.cpu_kv_cache_tensor.clone()
    worker = DiskCacheWorker.__new__(DiskCacheWorker)
    worker.cpu_cache_client = client
    worker.max_concurrent_write_tasks = 8
    worker.service = light_mem.PyLocalCacheService(
        worker._prepare_tensor(client.cpu_kv_cache_tensor),
        str(tmp_path / "cache"),
        storage_size=16 * 1024 * 1024,
        num_shard=1,
        num_worker=2,
    )
    for payloads in worker._gather_offload_payloads():
        worker._persist_pages_to_disk(payloads)
    deadline = time.monotonic() + 10
    while not all(worker.service.query([11, 22, 33])):
        assert time.monotonic() < deadline, "Disk write did not finish"
        time.sleep(0.01)

    # Evict CPU copies and overwrite their bytes before restoring from disk.
    replaced, _ = client.allocate_pages([44, 55, 66], False)
    client.recycle_pages(replaced)
    client.cpu_kv_cache_tensor.fill_(165)
    manager = MultiLevelKVCacheManager.__new__(MultiLevelKVCacheManager)
    manager.args = SimpleNamespace(enable_disk_cache=True)
    manager.cpu_cache_client = client
    manager.disk_cache_worker = worker
    loaded, disk_pages = manager._disk_cache_match([11, 22, 33], [])
    assert len(loaded) == disk_pages == 3
    assert torch.equal(client.cpu_kv_cache_tensor[loaded], expected)

    from lightllm.server.router.model_infer.mode_backend import multi_level_kv_cache as common

    copied_pages = []
    req = SimpleNamespace(
        req_idx=0,
        cur_kv_len=0,
        hold_kv_len=0,
        mm_input_spans=[(600, 800)],
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(prompt_logprobs=-1)),
        shm_req=SimpleNamespace(
            input_len=1024,
            disk_prompt_cache_len=768,
            cpu_cache_match_page_indexes=SimpleNamespace(get_all=lambda: loaded),
            token_hash_page_len_list=SimpleNamespace(get_all=lambda: [256, 512, 768]),
        ),
    )

    def allocate(alloc_token_num):
        if alloc_token_num == 0:
            return None
        start = req.cur_kv_len
        req.hold_kv_len += alloc_token_num
        return torch.arange(start, start + alloc_token_num, dtype=torch.int32)

    req.args = SimpleNamespace(page_size=1)
    req.token_index = SimpleNamespace(
        get_gpu_token_indexes=lambda start, end: torch.empty(end - start, dtype=torch.int32)
    )
    req.kv_cache_alloc_need = lambda target: max(0, target - req.hold_kv_len)
    req.alloc_kv_mem = allocate

    from collections import deque

    module = common.MultiLevelKvCacheModule.__new__(common.MultiLevelKvCacheModule)
    module.load_tasks = deque()
    module.args = SimpleNamespace(run_mode="normal", page_size=1, cpu_cache_token_page_size=256)
    module.cpu_cache_client = client
    module.init_sync_group = None
    module.need_sync_compute_stream = lambda: False
    module.backend = SimpleNamespace(
        is_master_in_dp=True,
        dp_world_size=1,
        is_hybrid_att_model=False,
        model=SimpleNamespace(
            req_manager=SimpleNamespace(
                req_to_token_indexs=torch.arange(1024).view(1, -1),
                alloc_token_indexes=allocate,
                wait_token_indexes=lambda: None,
            ),
            att_state_manager=SimpleNamespace(
                get_cpu_cache_operator=lambda: SimpleNamespace(
                    need_stores_bounded_state=False,
                    get_page_layouts=lambda: {},
                    read_req=lambda cpu_page_buffers, cpu_page_indices, token_indices, **kwargs: copied_pages.extend(
                        cpu_page_indices
                    ),
                ),
                full_att_allocator=None,
            ),
        ),
    )
    monkeypatch.setattr(common.g_infer_context, "get_can_alloc_token_num", lambda: 1024)
    monkeypatch.setattr(common.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self)
    module.load_cpu_cache_to_reqs([req])
    for task in module.load_tasks:
        task.event.synchronize()
    module.update_cpu_cache_load_task_states()
    assert copied_pages == loaded[:2]
    assert req.cur_kv_len == req.hold_kv_len == req.shm_req.disk_prompt_cache_len == 512
    assert req.shm_req.cpu_prompt_cache_len == 0
    assert all(client.page_items.linked_items[page].ref_count == 0 for page in loaded)
