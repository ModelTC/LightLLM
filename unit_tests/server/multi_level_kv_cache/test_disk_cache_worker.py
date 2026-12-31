import importlib
import sys
from types import SimpleNamespace

import pytest

from lightllm.utils.kv_cache_utils import CpuKVCacheMeta


def _load_disk_cache_worker_cls(monkeypatch):
    if "light_mem" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "light_mem",
            SimpleNamespace(PyLocalCacheService=object, PyState=SimpleNamespace(Finished=1)),
        )
    module = importlib.import_module("lightllm.server.multi_level_kv_cache.disk_cache_worker")
    return module.DiskCacheWorker


class _TrackingLock:
    def __init__(self):
        self.depth = 0
        self.acquires = 0

    def acquire_sleep1ms(self):
        self.depth += 1
        self.acquires += 1

    def release(self):
        assert self.depth > 0, "lock released without matching acquire"
        self.depth -= 1


def _build_worker(client, service, DiskCacheWorker):
    worker = object.__new__(DiskCacheWorker)
    worker.cpu_cache_client = client
    worker.max_concurrent_write_tasks = 8
    worker.service = service
    return worker


def _enqueue_offload_group(client, hashes):
    client.lock.acquire_sleep1ms()
    try:
        pages, _ = client.allocate_pages(hashes, disk_offload_enable=True)
        assert all(p != -1 for p in pages)
        client.update_pages_status_to_ready(
            pages,
            deref=True,
            disk_offload_enable=True,
            token_num_in_page_list=len(pages) * 16,
        )
    finally:
        client.lock.release()
    return pages


def _page_refs(client, pages):
    return [int(client.page_items.linked_items[p].ref_count) for p in pages]


def test_persist_pages_releases_refs_on_query_and_create_exceptions(monkeypatch, cpu_cache_factory):
    DiskCacheWorker = _load_disk_cache_worker_cls(monkeypatch)
    client = cpu_cache_factory(CpuKVCacheMeta(4, 256))
    lock = _TrackingLock()
    client.lock = lock

    # 1. query() raises -> all drained pages must return to ref_count == 0
    pages1 = _enqueue_offload_group(client, [101, 102])
    assert _page_refs(client, pages1) == [1, 1]
    query_fail_service = SimpleNamespace(
        query=lambda _h: (_ for _ in ()).throw(RuntimeError("query failed")),
        active_threads=lambda _m: 0,
        abort=lambda _t: None,
    )
    worker1 = _build_worker(client, query_fail_service, DiskCacheWorker)
    groups1 = worker1._gather_offload_payloads()
    assert len(groups1) == 1
    with pytest.raises(RuntimeError, match="query failed"):
        worker1._persist_pages_to_disk(groups1[0])
    assert _page_refs(client, pages1) == [0, 0]
    assert lock.depth == 0

    # 2. create() raises -> all drained pages must return to ref_count == 0
    pages2 = _enqueue_offload_group(client, [201, 202])
    assert _page_refs(client, pages2) == [1, 1]
    create_fail_service = SimpleNamespace(
        query=lambda hashs: [False] * len(hashs),
        active_threads=lambda _m: 0,
        create=lambda **_: (_ for _ in ()).throw(RuntimeError("create I/O error")),
        abort=lambda _t: None,
    )
    worker2 = _build_worker(client, create_fail_service, DiskCacheWorker)
    groups2 = worker2._gather_offload_payloads()
    with pytest.raises(RuntimeError, match="create I/O error"):
        worker2._persist_pages_to_disk(groups2[0])
    assert _page_refs(client, pages2) == [0, 0]
    assert lock.depth == 0


def test_persist_pages_aborts_and_releases_remaining_refs_when_wait_raises(monkeypatch, cpu_cache_factory):
    DiskCacheWorker = _load_disk_cache_worker_cls(monkeypatch)
    client = cpu_cache_factory(CpuKVCacheMeta(4, 256))
    lock = _TrackingLock()
    client.lock = lock

    pages = _enqueue_offload_group(client, [301, 302])
    assert _page_refs(client, pages) == [1, 1]
    aborted = []

    def create_partial(hash_128s, kv_page_indexer, mode):
        first_page = int(kv_page_indexer[0].item())
        return SimpleNamespace(
            page_already_list=[first_page],
            data_safe=lambda: (_ for _ in ()).throw(RuntimeError("data_safe poll error")),
        )

    service = SimpleNamespace(
        query=lambda hashs: [False] * len(hashs),
        active_threads=lambda _m: 0,
        create=create_partial,
        abort=lambda task: aborted.append(task),
    )
    worker = _build_worker(client, service, DiskCacheWorker)
    groups = worker._gather_offload_payloads()
    with pytest.raises(RuntimeError, match="data_safe poll error"):
        worker._persist_pages_to_disk(groups[0])

    assert len(aborted) == 1
    assert _page_refs(client, pages) == [0, 0]
    assert lock.depth == 0

    # Pages are now evictable again from LRU (ref_count == 0)
    reused, _ = client.allocate_pages([401, 402, 403, 404], disk_offload_enable=False)
    assert all(p != -1 for p in reused)


def test_worker_run_continues_to_remaining_groups_after_group_failure(monkeypatch, cpu_cache_factory):
    DiskCacheWorker = _load_disk_cache_worker_cls(monkeypatch)
    client = cpu_cache_factory(CpuKVCacheMeta(4, 256))
    lock = _TrackingLock()
    client.lock = lock

    pages_g1 = _enqueue_offload_group(client, [501, 502])
    pages_g2 = _enqueue_offload_group(client, [601, 602])
    assert _page_refs(client, pages_g1 + pages_g2) == [1, 1, 1, 1]

    calls = {"n": 0}

    def create_fn(hash_128s, kv_page_indexer, mode):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient group 1 error")
        return SimpleNamespace(page_already_list=[], data_safe=lambda: True)

    service = SimpleNamespace(
        query=lambda hashs: [False] * len(hashs),
        active_threads=lambda _m: 0,
        create=create_fn,
        abort=lambda _t: None,
    )
    worker = _build_worker(client, service, DiskCacheWorker)

    ticks = {"n": 0}

    def stop_after_first_cycle(_dt):
        ticks["n"] += 1
        if ticks["n"] > 1:
            raise StopIteration("stop loop")

    monkeypatch.setattr("lightllm.server.multi_level_kv_cache.disk_cache_worker.time.sleep", stop_after_first_cycle)
    with pytest.raises(StopIteration):
        worker.run()

    assert calls["n"] == 2
    assert _page_refs(client, pages_g1 + pages_g2) == [0, 0, 0, 0]
    assert lock.depth == 0
