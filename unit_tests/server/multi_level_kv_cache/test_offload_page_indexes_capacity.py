from uuid import uuid4

import pytest

from lightllm.server.multi_level_kv_cache.shm_objs import IntList
from lightllm.utils import shm_utils
from lightllm.utils.kv_cache_utils import CpuKVCacheMeta


@pytest.fixture
def int_list(monkeypatch):
    service_name = "test_int_list_" + uuid4().hex
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: service_name)
    int_list = IntList(name="offload_page_indexes", capacity=4, init_shm_data=True)
    yield int_list
    int_list.shm.unlink()


def test_add_item_refuses_write_past_capacity(int_list):
    int_list.add_items(values=[1, 2, 3, 4])
    with pytest.raises(AssertionError):
        int_list.add_item(value=5)
    assert int_list.size() == 4
    assert int_list.arr.tolist() == [1, 2, 3, 4, 4]


# [3, 4, 5] ends exactly on the size slot, [3, 4, 5, 6] runs past the array.
@pytest.mark.parametrize("values", [[3, 4, 5], [3, 4, 5, 6]])
def test_add_items_refuses_write_past_capacity(int_list, values):
    int_list.add_items(values=[1, 2])
    with pytest.raises(AssertionError):
        int_list.add_items(values=values)
    assert int_list.size() == 2
    assert int_list.arr.tolist() == [1, 2, 0, 0, 2]


def test_add_items_can_fill_capacity(int_list):
    int_list.add_item(value=3)
    int_list.add_items(values=[7, 8, 9])
    assert int_list.pop_all_item() == [3, 7, 8, 9]
    assert int_list.size() == 0


def test_offload_is_enqueued_while_page_indexes_have_room(cpu_cache_factory):
    client = cpu_cache_factory(meta=CpuKVCacheMeta(page_num=4, page_bytes=256))
    # Each group takes 1 + 3 slots, so two groups exactly fill the capacity of 8.
    for _ in range(2):
        pages, _ = client.allocate_pages(hash_keys=[101, 102, 103], disk_offload_enable=True)
        client.update_pages_status_to_ready(page_list=pages, disk_offload_enable=True, token_num_in_page_list=768)

    assert client.offload_page_indexes.size() == 8
    assert [client.page_items.linked_items[index].ref_count for index in pages] == [2, 2, 2]
    assert client.get_pages_to_offloading() == [pages, pages]


def test_offload_is_skipped_when_page_indexes_are_full(cpu_cache_factory):
    client = cpu_cache_factory(meta=CpuKVCacheMeta(page_num=4, page_bytes=256))
    pages, _ = client.allocate_pages(hash_keys=[101, 102, 103, 104], disk_offload_enable=True)
    client.update_pages_status_to_ready(page_list=pages, disk_offload_enable=True, token_num_in_page_list=768)
    assert client.offload_page_indexes.size() == 5

    # The disk worker has not drained the first group, and 5 + 1 + 4 > 8.
    pages, _ = client.allocate_pages(hash_keys=[101, 102, 103, 104], disk_offload_enable=True)
    client.update_pages_status_to_ready(page_list=pages, disk_offload_enable=True, token_num_in_page_list=768)

    assert client.offload_page_indexes.size() == 5
    assert [client.page_items.linked_items[index].ref_count for index in pages] == [1, 1, 1, 1]
    assert client.get_pages_to_offloading() == [pages]

    # Once the first group is written, every page can be reused for new hashes.
    client.deref_pages(page_list=pages)
    new_pages, _ = client.allocate_pages(hash_keys=[201, 202, 203, 204], disk_offload_enable=True)
    assert sorted(new_pages) == sorted(pages)
