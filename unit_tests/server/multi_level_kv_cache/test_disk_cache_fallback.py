import time
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lightllm.server.multi_level_kv_cache.manager import MultiLevelKVCacheManager
from lightllm.utils.kv_cache_utils import CpuKVCacheMeta


@pytest.mark.parametrize("outcome", ["query_error", "load_error", "miss", "hit"])
def test_disk_read_fallback_keeps_cpu_hits_and_forwards_group(cpu_cache_factory, outcome):
    client = cpu_cache_factory(CpuKVCacheMeta(3, 4096))
    prefix, _ = client.allocate_pages([11], False)
    client.update_pages_status_to_ready(prefix)
    # A concurrent request already owns a reference to the first missing page.
    shared, _ = client.allocate_pages([22], False)

    worker = SimpleNamespace(
        service=SimpleNamespace(_n=1),
        query_loadable_pages=Mock(return_value=2),
        load_pages=Mock(return_value=outcome == "hit"),
    )
    if outcome == "query_error":
        worker.query_loadable_pages.side_effect = OSError("disk query failed")
    if outcome == "load_error":
        worker.load_pages.side_effect = OSError("disk read failed")

    req = SimpleNamespace(
        is_aborted=False,
        sample_params=SimpleNamespace(prompt_logprobs=-1),
        token_hash_list=SimpleNamespace(get_all=lambda: [11, 22, 33]),
        token_hash_page_len_list=SimpleNamespace(get_all=lambda: [256, 512, 768]),
        cpu_cache_match_page_indexes=Mock(),
    )
    manager = MultiLevelKVCacheManager.__new__(MultiLevelKVCacheManager)
    manager.args = SimpleNamespace(enable_disk_cache=True, diverse_mode=False)
    manager.cpu_cache_client = client
    manager.only_cpu_cache_enable = False
    manager.cpu_cache_time_out = 10
    manager.disk_cache_worker = worker
    manager.shm_req_manager = Mock()
    manager.shm_req_manager.get_req_obj_by_index.return_value = req
    manager.send_to_router_queue = Queue()
    group = SimpleNamespace(shm_req_indexes=[0])

    manager._handle_group_req_multi_cache_match(group, time.time())

    manager.shm_req_manager.put_back_req_obj.assert_called_once_with(req)
    assert manager.send_to_router_queue.get_nowait() is group
    matched = req.cpu_cache_match_page_indexes.fill.call_args.args[0]
    if outcome == "hit":
        assert matched == prefix + shared + [client.page_hash_dict.get(33)]
        assert req.disk_prompt_cache_len == 512
    else:
        assert matched == prefix
        assert req.disk_prompt_cache_len == 0
        assert client.page_hash_dict.get(33) is None
        assert client.page_hash_dict.get(22) == shared[0]
    client.deref_pages(matched)
    assert client.page_items.linked_items[shared[0]].ref_count == 1
    client.recycle_pages(shared)
    assert all(item.ref_count == 0 for item in client.page_items.linked_items[:3])


def test_wait_error_aborts_outstanding_disk_read():
    pytest.importorskip("light_mem")
    from lightllm.server.multi_level_kv_cache.disk_cache_worker import DiskCacheWorker

    worker = DiskCacheWorker.__new__(DiskCacheWorker)
    task = Mock()
    task.ready.side_effect = OSError("poll failed")
    worker.service = Mock(_n=1)
    worker.service.create.return_value = task

    assert worker.load_pages([11], [0]) is False
    worker.service.abort.assert_called_once_with(task)


@pytest.mark.parametrize("timeout", [False, True])
def test_failed_abort_keeps_aligned_read_pinned_until_ready(cpu_cache_factory, monkeypatch, timeout):
    from collections import deque

    pytest.importorskip("light_mem")
    from lightllm.server.multi_level_kv_cache.disk_cache_worker import DiskCacheWorker

    client = cpu_cache_factory(CpuKVCacheMeta(4, 4096))
    prefix, _ = client.allocate_pages([11, 22, 33], False)
    client.update_pages_status_to_ready(prefix, deref=False)
    task = Mock()
    if timeout:
        monkeypatch.setattr("lightllm.server.multi_level_kv_cache.disk_cache_worker.TASK_WAIT_TIMEOUT_S", 0)
        task.ready.return_value = False
    else:
        task.ready.side_effect = OSError("poll failed")
    task.data_safe.side_effect = [False, True]
    worker = DiskCacheWorker.__new__(DiskCacheWorker)
    worker.cpu_cache_client = client
    worker._pending_reads = deque()
    worker.service = Mock(_n=2)
    worker.service.query.return_value = [True, True]
    worker.service.create.return_value = task
    worker.service.abort.side_effect = OSError("abort failed")
    manager = MultiLevelKVCacheManager.__new__(MultiLevelKVCacheManager)
    manager.args = SimpleNamespace(enable_disk_cache=True)
    manager.cpu_cache_client = client
    manager.disk_cache_worker = worker

    matched, disk_count = manager._disk_cache_match([11, 22, 33, 44], prefix.copy())
    assert (matched, disk_count) == (prefix[:2], 0)
    worker.service.abort.assert_called_once_with(task)
    client.deref_pages(matched)

    # Drive two iterations without a running disk write thread.
    class StopLoop(BaseException):
        pass

    manager.send_to_router_queue = Queue()
    manager._recv_groups = Mock(side_effect=StopLoop)
    with pytest.raises(StopLoop):
        manager.task_loop()
    assert client.page_items.linked_items[prefix[2]].ref_count == 1
    assert client.page_hash_dict.get(44) is not None
    with pytest.raises(StopLoop):
        manager.task_loop()
    assert client.page_hash_dict.get(44) is None
    assert all(item.ref_count == 0 for item in client.page_items.linked_items[:4])
