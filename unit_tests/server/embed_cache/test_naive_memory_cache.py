import importlib.util
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Dict, List, Optional, Tuple

import pytest

from lightllm.server.embed_cache.allocator import MemoryBlock, MemoryManager
from lightllm.server.embed_cache.impl import naive_memory_cache
from lightllm.server.embed_cache.manager import CacheServer


class _FakeCpuEmbedCacheClient:
    def __init__(self, token_num: int) -> None:
        self.token_num = token_num
        self._manager = MemoryManager(total_size=token_num)

    def alloc_indexes(self, token_num: int) -> Optional[MemoryBlock]:
        return self._manager.alloc(need_size=token_num)

    def release_indexes(self, block: MemoryBlock) -> None:
        self._manager.release(block=block)


def _make_cache(
    monkeypatch: pytest.MonkeyPatch,
    cache_capacity: int,
    token_num: int = 10000,
) -> Tuple[naive_memory_cache.InMemoryCache, List[str]]:
    freed_shm_names: List[str] = []

    def _create_fake_client(
        create_meta_data: bool = True,
        init_shm_data: bool = True,
        pin_shm: bool = False,
    ) -> _FakeCpuEmbedCacheClient:
        return _FakeCpuEmbedCacheClient(token_num=token_num)

    monkeypatch.setattr(target=naive_memory_cache, name="CpuEmbedCacheClient", value=_create_fake_client)
    monkeypatch.setattr(target=naive_memory_cache, name="free_shm", value=freed_shm_names.append)

    args = SimpleNamespace(
        cache_capacity=cache_capacity,
        config_server_host=None,
        config_server_port=None,
        pd_node_id=0,
        run_mode="normal",
    )
    cache = naive_memory_cache.InMemoryCache(args=args)
    return cache, freed_shm_names


def _assert_cache_invariants(cache: naive_memory_cache.InMemoryCache, held_tokens: int = 0) -> None:
    assert cache.occupied == len(cache._sorted_records)
    assert cache.occupied == len(cache._id_to_records)
    assert cache.occupied == len(cache._md5_to_record)
    assert cache.occupied <= cache.capacity

    manager = cache.cpu_embed_cache_client._manager
    assert len(manager.mem_set_by_start) == len(manager.mem_set_by_size)
    free_tokens = sum(block.size() for block in manager.mem_set_by_start)
    cached_tokens = sum(rec.mem_block.size() for rec in cache._sorted_records)
    assert free_tokens + cached_tokens + held_tokens == cache.cpu_embed_cache_client.token_num


@pytest.mark.parametrize("cache_capacity", [0, 1])
def test_alloc_evicts_final_unreferenced_entry_at_capacity_one(
    monkeypatch: pytest.MonkeyPatch,
    cache_capacity: int,
) -> None:
    cache, freed_shm_names = _make_cache(monkeypatch=monkeypatch, cache_capacity=cache_capacity, token_num=100)
    assert cache.capacity == 1

    first = cache.alloc(md5sum_list=["img_1"], token_num_list=[10])
    assert first is not None and len(first) == 1
    first_id = first[0]["id"]
    cache.set_items_data(ids=[first_id])
    cache.release(ids=[first_id])

    second = cache.alloc(md5sum_list=["img_2"], token_num_list=[10])
    assert second is not None and len(second) == 1
    assert second[0]["id"] != first_id
    assert freed_shm_names == [naive_memory_cache.get_shm_name_data(uid=first_id)]
    assert cache.get_items_data(ids=[first_id, second[0]["id"]]) == [False, False]
    _assert_cache_invariants(cache=cache)


@pytest.mark.parametrize("cache_capacity, initial_cached", [(2, 1), (200, 5)])
def test_alloc_evicts_all_unreferenced_entries_when_request_uses_full_capacity(
    monkeypatch: pytest.MonkeyPatch,
    cache_capacity: int,
    initial_cached: int,
) -> None:
    cache, freed_shm_names = _make_cache(
        monkeypatch=monkeypatch,
        cache_capacity=cache_capacity,
        token_num=cache_capacity * 10,
    )

    old_ids: List[int] = []
    for index in range(initial_cached):
        allocated = cache.alloc(md5sum_list=[f"old_{index}"], token_num_list=[1])
        assert allocated is not None
        old_id = allocated[0]["id"]
        old_ids.append(old_id)
        cache.set_items_data(ids=[old_id])
        cache.release(ids=[old_id])

    new_md5s = [f"new_{index}" for index in range(cache_capacity)]
    new_records = cache.alloc(md5sum_list=new_md5s, token_num_list=[1] * cache_capacity)

    assert new_records is not None
    assert len(new_records) == cache_capacity
    assert len(freed_shm_names) == initial_cached
    assert set(freed_shm_names) == {naive_memory_cache.get_shm_name_data(uid=old_id) for old_id in old_ids}
    assert cache.occupied == cache_capacity
    _assert_cache_invariants(cache=cache)


def test_alloc_does_not_evict_referenced_final_entry_until_released(monkeypatch: pytest.MonkeyPatch) -> None:
    cache, freed_shm_names = _make_cache(monkeypatch=monkeypatch, cache_capacity=1, token_num=100)

    first = cache.alloc(md5sum_list=["in_use"], token_num_list=[10])
    assert first is not None
    first_id = first[0]["id"]

    # While first_id is still referenced (ref == 1), it must not be evicted.
    blocked = cache.alloc(md5sum_list=["waiting"], token_num_list=[10])
    assert blocked is None
    assert freed_shm_names == []
    assert first_id in cache._id_to_records
    _assert_cache_invariants(cache=cache)

    # Once released (ref == 0), the next alloc must evict it without calling free_shm (data=False).
    cache.release(ids=[first_id])
    second = cache.alloc(md5sum_list=["waiting"], token_num_list=[10])
    assert second is not None and len(second) == 1
    assert first_id not in cache._id_to_records
    assert freed_shm_names == []
    _assert_cache_invariants(cache=cache)


def test_alloc_duplicate_md5_and_multi_ref_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    cache, freed_shm_names = _make_cache(monkeypatch=monkeypatch, cache_capacity=1, token_num=100)

    # Duplicate md5 in one request allocates a single cache record with ref == 2.
    dup_records = cache.alloc(md5sum_list=["dup_img", "dup_img"], token_num_list=[10, 10])
    assert dup_records is not None and len(dup_records) == 2
    assert dup_records[0]["id"] == dup_records[1]["id"]
    dup_id = dup_records[0]["id"]
    assert cache.occupied == 1
    assert cache._id_to_records[dup_id].ref == 2

    # Overlapping hit from another request raises ref to 3.
    hit_record = cache.alloc(md5sum_list=["dup_img"], token_num_list=[10])
    assert hit_record is not None and hit_record[0]["id"] == dup_id
    assert cache._id_to_records[dup_id].ref == 3

    # Releasing twice still leaves ref == 1, so eviction must stay blocked.
    cache.release(ids=[dup_id, dup_id])
    assert cache._id_to_records[dup_id].ref == 1
    assert cache.alloc(md5sum_list=["other_img"], token_num_list=[10]) is None

    # Final release drops ref to 0 and allows evicting the sole entry.
    cache.release(ids=[dup_id])
    replacement = cache.alloc(md5sum_list=["other_img"], token_num_list=[10])
    assert replacement is not None and len(replacement) == 1
    assert dup_id not in cache._id_to_records
    assert freed_shm_names == []
    _assert_cache_invariants(cache=cache)


def test_alloc_empty_and_over_capacity_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    cache, freed_shm_names = _make_cache(monkeypatch=monkeypatch, cache_capacity=2, token_num=100)

    assert cache.alloc(md5sum_list=[], token_num_list=[]) == []
    _assert_cache_invariants(cache=cache)

    first = cache.alloc(md5sum_list=["cached_a"], token_num_list=[5])
    assert first is not None
    first_id = first[0]["id"]
    cache.set_items_data(ids=[first_id])
    cache.release(ids=[first_id])

    # Direct over-capacity call (new_needed=3 > capacity=2) returns None without churning existing cache.
    over_cap = cache.alloc(md5sum_list=["n1", "n2", "n3"], token_num_list=[5, 5, 5])
    assert over_cap is None
    assert first_id in cache._id_to_records
    assert freed_shm_names == []
    _assert_cache_invariants(cache=cache)


def test_retry_after_in_flight_release_evicts_final_entry_without_deadlock(monkeypatch: pytest.MonkeyPatch) -> None:
    cache, _ = _make_cache(monkeypatch=monkeypatch, cache_capacity=2, token_num=100)

    idle = cache.alloc(md5sum_list=["idle_img"], token_num_list=[10])
    active = cache.alloc(md5sum_list=["active_img"], token_num_list=[10])
    assert idle is not None and active is not None
    cache.release(ids=[idle[0]["id"]])

    # Request needs full capacity (2): active_img still has ref == 1, so first attempt returns None.
    first_try = cache.alloc(md5sum_list=["req_a", "req_b"], token_num_list=[10, 10])
    assert first_try is None
    assert cache.occupied == 1
    assert active[0]["id"] in cache._id_to_records

    # After active_img is released (leaving a single ref == 0 entry), retry must evict it and succeed.
    cache.release(ids=[active[0]["id"]])
    retry = cache.alloc(md5sum_list=["req_a", "req_b"], token_num_list=[10, 10])
    assert retry is not None and len(retry) == 2
    assert active[0]["id"] not in cache._id_to_records
    _assert_cache_invariants(cache=cache)


def test_alloc_evicts_final_entry_when_token_allocator_requires_free_space(monkeypatch: pytest.MonkeyPatch) -> None:
    cache, _ = _make_cache(monkeypatch=monkeypatch, cache_capacity=10, token_num=100)

    first = cache.alloc(md5sum_list=["cached_img"], token_num_list=[10])
    assert first is not None
    first_id = first[0]["id"]
    cache.release(ids=[first_id])

    # Simulate fragmented token pool where remaining free blocks cannot satisfy alloc until the sole
    # unreferenced entry is evicted and coalesced.
    held_block = cache.cpu_embed_cache_client.alloc_indexes(token_num=85)
    assert held_block is not None

    second = cache.alloc(md5sum_list=["new_img"], token_num_list=[10])
    assert second is not None and len(second) == 1
    assert first_id not in cache._id_to_records
    _assert_cache_invariants(cache=cache, held_tokens=85)

    cache.cpu_embed_cache_client.release_indexes(block=held_block)
    _assert_cache_invariants(cache=cache)


def test_set_items_embed_ignores_evicted_id_and_updates_live_ids(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache, _ = _make_cache(monkeypatch=monkeypatch, cache_capacity=1, token_num=100)

    first = cache.alloc(md5sum_list=["evicted_audio"], token_num_list=[10])
    assert first is not None
    evicted_id = first[0]["id"]
    cache.release(ids=[evicted_id])

    second = cache.alloc(md5sum_list=["live_audio"], token_num_list=[10])
    assert second is not None
    live_id = second[0]["id"]
    assert evicted_id not in cache._id_to_records

    cache.set_items_embed(ids=[evicted_id, live_id])

    assert cache.get_items_embed(ids=[evicted_id, live_id]) == [False, True]
    assert f"id={evicted_id}" in caplog.text
    _assert_cache_invariants(cache=cache)


def test_cache_server_rpyc_exposed_methods_delegate_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    cache, _ = _make_cache(monkeypatch=monkeypatch, cache_capacity=1, token_num=100)
    server = CacheServer(manager_impl=cache)

    first = server.exposed_alloc(md5sum_list=["rpyc_1"], token_num_list=[10])
    assert first is not None and len(first) == 1
    first_id = first[0]["id"]

    server.exposed_set_items_data(ids=[first_id])
    server.exposed_set_items_embed(ids=[first_id])
    assert server.exposed_get_items_data(ids=[first_id, 999999]) == [True, False]
    assert server.exposed_get_items_embed(ids=[first_id, 999999]) == [True, False]

    server.exposed_release(ids=[first_id])
    second = server.exposed_alloc(md5sum_list=["rpyc_2"], token_num_list=[10])
    assert second is not None and second[0]["id"] != first_id
    _assert_cache_invariants(cache=cache)


def test_items_data_and_embed_getters_and_setters_acquire_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    cache, _ = _make_cache(monkeypatch=monkeypatch, cache_capacity=4, token_num=100)
    allocated = cache.alloc(md5sum_list=["img_a"], token_num_list=[10])
    assert allocated is not None
    item_id = allocated[0]["id"]

    assert cache.get_items_data(ids=[item_id, 999999]) == [False, False]
    assert cache.get_items_embed(ids=[item_id, 999999]) == [False, False]

    operations = [
        ("set_items_data", lambda: cache.set_items_data(ids=[item_id]), None),
        ("get_items_data", lambda: cache.get_items_data(ids=[item_id, 999999]), [True, False]),
        ("set_items_embed", lambda: cache.set_items_embed(ids=[item_id]), None),
        ("get_items_embed", lambda: cache.get_items_embed(ids=[item_id, 999999]), [True, False]),
    ]

    for op_name, op_fn, expected_value in operations:
        started = threading.Event()
        finished = threading.Event()
        result_box: Dict[str, object] = {}

        def _worker() -> None:
            started.set()
            result_box["value"] = op_fn()
            finished.set()

        with cache.lock:
            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()
            assert started.wait(timeout=2.0)
            assert not finished.wait(timeout=0.05), f"{op_name} did not synchronize on cache.lock"

        thread.join(timeout=2.0)
        assert not thread.is_alive(), f"{op_name} worker thread did not exit"
        assert finished.is_set(), f"{op_name} did not complete after releasing cache.lock"
        assert result_box["value"] == expected_value

    assert cache.get_items_data(ids=[item_id, 999999]) == [True, False]
    assert cache.get_items_embed(ids=[item_id, 999999]) == [True, False]


def test_concurrent_eviction_and_item_status_reads_never_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    cache, _ = _make_cache(monkeypatch=monkeypatch, cache_capacity=1, token_num=200)
    reader_count = 3
    start_barrier = threading.Barrier(parties=reader_count + 1)
    readers_enough = threading.Event()
    stop_event = threading.Event()
    errors: List[BaseException] = []
    observed_ids: List[int] = []
    observed_lock = threading.Lock()
    read_iterations = [0]

    # Seed one record so readers can observe real IDs immediately upon crossing the barrier.
    seed = cache.alloc(md5sum_list=["seed"], token_num_list=[5])
    assert seed is not None
    seed_id = seed[0]["id"]
    observed_ids.append(seed_id)
    cache.release(ids=[seed_id])

    def _mutator() -> None:
        try:
            start_barrier.wait(timeout=5.0)
            deadline = time.monotonic() + 5.0
            step = 0
            while (step < 300 or not readers_enough.is_set()) and time.monotonic() < deadline:
                records = cache.alloc(md5sum_list=[f"m_{step}"], token_num_list=[5])
                assert records is not None
                rec_id = records[0]["id"]
                with observed_lock:
                    observed_ids.append(rec_id)
                cache.set_items_data(ids=[rec_id])
                cache.set_items_embed(ids=[rec_id])
                cache.release(ids=[rec_id])
                step += 1
                if step % 20 == 0:
                    time.sleep(0.001)
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop_event.set()

    def _reader() -> None:
        try:
            start_barrier.wait(timeout=5.0)
            while not stop_event.is_set():
                with observed_lock:
                    sample = observed_ids[-8:]
                data_flags = cache.get_items_data(ids=sample)
                embed_flags = cache.get_items_embed(ids=sample)
                assert all(isinstance(flag, bool) for flag in data_flags)
                assert all(isinstance(flag, bool) for flag in embed_flags)
                with observed_lock:
                    read_iterations[0] += 1
                    if read_iterations[0] >= 50:
                        readers_enough.set()
        except BaseException as exc:
            errors.append(exc)

    mutator = threading.Thread(target=_mutator, daemon=True)
    readers = [threading.Thread(target=_reader, daemon=True) for _ in range(reader_count)]
    for reader in readers:
        reader.start()
    mutator.start()

    mutator.join(timeout=10.0)
    assert not mutator.is_alive(), "mutator thread timed out"
    for reader in readers:
        reader.join(timeout=10.0)
        assert not reader.is_alive(), "reader thread timed out"

    assert not errors, f"Unexpected thread errors: {errors}"
    assert read_iterations[0] >= 50, f"expected >= 50 concurrent status checks, got {read_iterations[0]}"
    _assert_cache_invariants(cache=cache)


def test_audio_commit_sets_items_embed_before_waking_event(monkeypatch: pytest.MonkeyPatch) -> None:
    whisper_mod = ModuleType(name="lightllm.models.whisper.whisper_audio")
    whisper_mod.WhisperAudioModel = object
    qwen_audio_mod = ModuleType(name="lightllm.models.qwen3_omni_moe_thinker.qwen3_omni_audio")
    qwen_audio_mod.Qwen3OmniMoeAudioEncoder = object
    mm_mod = ModuleType(name="lightllm.server.multimodal_params")
    mm_mod.AudioItem = object

    monkeypatch.setitem(dic=sys.modules, name="lightllm.models.whisper.whisper_audio", value=whisper_mod)
    monkeypatch.setitem(
        dic=sys.modules,
        name="lightllm.models.qwen3_omni_moe_thinker.qwen3_omni_audio",
        value=qwen_audio_mod,
    )
    monkeypatch.setitem(dic=sys.modules, name="lightllm.server.multimodal_params", value=mm_mod)

    model_rpc_path = (
        Path(__file__).resolve().parents[3] / "lightllm" / "server" / "audioserver" / "model_infer" / "model_rpc.py"
    )
    spec = importlib.util.spec_from_file_location(name="_test_audio_model_rpc", location=model_rpc_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec=spec)
    spec.loader.exec_module(module)
    audio_rpc_cls = module.AudioModelRpcServer

    call_order: List[str] = []

    def _make_audio(uid: int) -> SimpleNamespace:
        return SimpleNamespace(
            uuid=uid,
            cuda_event=SimpleNamespace(synchronize=lambda: call_order.append(f"sync:{uid}")),
            event=SimpleNamespace(set=lambda: call_order.append(f"event_set:{uid}")),
        )

    rpc_server = audio_rpc_cls.__new__(audio_rpc_cls)
    rpc_server.tp_rank_id = 0
    rpc_server.cache_client = SimpleNamespace(
        root=SimpleNamespace(set_items_embed=lambda ids: call_order.append(f"set_items_embed:{ids}"))
    )
    rpc_server._log_latency = lambda item, stage: None

    rpc_server._commit_to_cpu_cache(audios=[_make_audio(uid=101), _make_audio(uid=102)])

    assert call_order == [
        "sync:101",
        "sync:102",
        "set_items_embed:[101, 102]",
        "event_set:101",
        "event_set:102",
    ]
