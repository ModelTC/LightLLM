"""An exception inside a CPU cache critical section must not leave the shm lock held."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lightllm.server.multi_level_kv_cache.disk_cache_worker import DiskCacheWorker
from lightllm.server.multi_level_kv_cache.manager import MultiLevelKVCacheManager
from lightllm.server.router.req_queue.base_queue import BaseQueue


def test_aborted_req_page_free_releases_lock_on_error():
    client = Mock()
    client.deref_pages.side_effect = ValueError("boom")
    queue = SimpleNamespace(
        args=SimpleNamespace(enable_cpu_cache=True), router=SimpleNamespace(cpu_cache_client=client)
    )

    with pytest.raises(ValueError):
        BaseQueue.free_aborted_req_cpu_cache_pages(queue, Mock())

    client.lock.release.assert_called_once()


def test_cpu_cache_match_releases_lock_on_error():
    client = Mock()
    client.query_one_page.side_effect = ValueError("boom")

    with pytest.raises(ValueError):
        MultiLevelKVCacheManager._cpu_cache_match(SimpleNamespace(cpu_cache_client=client), [1])

    client.lock.release.assert_called_once()


def test_gather_offload_payloads_releases_lock_on_error():
    client = Mock()
    client.get_pages_to_offloading.side_effect = ValueError("boom")

    with pytest.raises(ValueError):
        DiskCacheWorker._gather_offload_payloads(SimpleNamespace(cpu_cache_client=client))

    client.lock.release.assert_called_once()
