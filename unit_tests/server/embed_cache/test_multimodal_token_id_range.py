from types import SimpleNamespace

from lightllm.server.embed_cache.impl import naive_memory_cache
from lightllm.utils import envs_utils


def test_multimodal_token_id_range_selection_uses_time_seed(monkeypatch):
    seed_values = []
    selected_index = 1234

    monkeypatch.setattr(naive_memory_cache.time, "time", lambda: 123.5)
    monkeypatch.setattr(naive_memory_cache.random, "seed", seed_values.append)
    monkeypatch.setattr(naive_memory_cache.random, "randint", lambda start, end: selected_index)

    cache = naive_memory_cache.InMemoryCache.__new__(naive_memory_cache.InMemoryCache)
    range_index = cache._set_prefill_node_random_token_id_range()
    range_size = ((2 ** 63 - 1) - 100000000) // 10000

    assert seed_values == [123.5]
    assert range_index == selected_index
    assert cache.token_id_range_start == 100000000 + selected_index * range_size
    assert cache.token_id_range_end == cache.token_id_range_start + range_size


def test_cache_manager_selects_and_logs_probabilistic_range(monkeypatch):
    node_uuid = 0x12345678123456781234567812345678
    expected_index = 4321
    range_size = ((2 ** 63 - 1) - 100000000) // 10000
    expected_start = 100000000 + expected_index * range_size
    expected_end = expected_start + range_size
    warning_messages = []

    def set_expected_range(cache):
        cache.token_id_range_start = expected_start
        cache.token_id_range_end = expected_end
        return expected_index

    monkeypatch.setattr(naive_memory_cache, "CpuEmbedCacheClient", lambda **kwargs: object())
    monkeypatch.setattr(
        naive_memory_cache.InMemoryCache,
        "_set_prefill_node_random_token_id_range",
        set_expected_range,
    )
    monkeypatch.setattr(naive_memory_cache.logger, "warning", warning_messages.append)

    cache = naive_memory_cache.InMemoryCache(
        SimpleNamespace(
            cache_capacity=200,
            config_server_host=None,
            config_server_port=None,
            pd_node_id=node_uuid,
            run_mode="prefill",
        )
    )
    cache._check_and_set_new_id_range(1)

    assert cache.token_id_range_start == expected_start
    assert cache.token_id_range_end == expected_end
    assert len(warning_messages) == 1
    assert f"slot={expected_index}/9999" in warning_messages[0]
    assert "does not guarantee global uniqueness" in warning_messages[0]
    assert "0.0100% probability" in warning_messages[0]


class _DummyEmbedCacheClient:
    def __init__(self, token_num: int = 10000) -> None:
        self.token_num = token_num
        self._next_start = 0

    def alloc_indexes(self, token_num: int):
        block = SimpleNamespace(start=self._next_start, length=token_num)
        self._next_start += token_num
        return block

    def release_indexes(self, block) -> None:
        return None


def _make_cache(monkeypatch, *, capacity: int = 2):
    envs_utils.enable_env_vars.cache_clear()
    monkeypatch.setattr(naive_memory_cache, "CpuEmbedCacheClient", lambda **kwargs: _DummyEmbedCacheClient())
    return naive_memory_cache.InMemoryCache(
        SimpleNamespace(
            cache_capacity=capacity,
            config_server_host=None,
            config_server_port=None,
            pd_node_id=1,
            run_mode="normal",
        )
    )


def test_stable_token_id_disabled_by_default_advances_after_eviction(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_MM_STABLE_TOKEN_ID", raising=False)
    cache = _make_cache(monkeypatch, capacity=2)

    res_a1 = cache.alloc(["md5_a"], [64])
    cache.release([res_a1[0]["id"]])
    res_b = cache.alloc(["md5_b"], [64])
    cache.release([res_b[0]["id"]])
    res_c = cache.alloc(["md5_c"], [64])
    cache.release([res_c[0]["id"]])
    # md5_a was evicted by md5_c; re-allocating it allocates a fresh token_id when disabled.
    res_a2 = cache.alloc(["md5_a"], [64])

    assert res_a2[0]["token_id"] != res_a1[0]["token_id"]
    assert res_a2[0]["token_id"] == res_c[0]["token_id"] + 64


def test_stable_token_id_reuses_same_md5_and_token_num_across_eviction(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_MM_STABLE_TOKEN_ID", "1")
    monkeypatch.setenv("LIGHTLLM_MM_STABLE_TOKEN_ID_MAX", "100")
    cache = _make_cache(monkeypatch, capacity=2)

    res_a1 = cache.alloc(["md5_a"], [64])
    cache.release([res_a1[0]["id"]])
    res_b = cache.alloc(["md5_b"], [64])
    cache.release([res_b[0]["id"]])
    res_c = cache.alloc(["md5_c"], [64])
    cache.release([res_c[0]["id"]])
    # md5_a was evicted by md5_c, then re-inserted with the same token_num -> reuses token_id.
    res_a2 = cache.alloc(["md5_a"], [64])
    cache.release([res_a2[0]["id"]])
    # Evict md5_a again via md5_d and md5_e, then allocate md5_a with a different token_num.
    res_d = cache.alloc(["md5_d"], [64])
    cache.release([res_d[0]["id"]])
    res_e = cache.alloc(["md5_e"], [64])
    cache.release([res_e[0]["id"]])
    res_a_resized = cache.alloc(["md5_a"], [128])

    assert res_a2[0]["token_id"] == res_a1[0]["token_id"]
    assert res_b[0]["token_id"] != res_a1[0]["token_id"]
    assert res_a_resized[0]["token_id"] != res_a1[0]["token_id"]


def test_stable_token_id_lru_evicts_least_recently_used(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_MM_STABLE_TOKEN_ID", "1")
    monkeypatch.setenv("LIGHTLLM_MM_STABLE_TOKEN_ID_MAX", "3")
    cache = _make_cache(monkeypatch, capacity=2)

    res_a1 = cache.alloc(["md5_a"], [32])
    cache.release([res_a1[0]["id"]])
    res_b1 = cache.alloc(["md5_b"], [32])
    cache.release([res_b1[0]["id"]])
    res_c1 = cache.alloc(["md5_c"], [32])
    cache.release([res_c1[0]["id"]])
    # md5_a was evicted from _md5_to_record; re-allocating it reuses token_id and moves md5_a to MRU
    # so stable map LRU order becomes [md5_b, md5_c, md5_a].
    res_a2 = cache.alloc(["md5_a"], [32])
    cache.release([res_a2[0]["id"]])
    assert res_a2[0]["token_id"] == res_a1[0]["token_id"]

    # Inserting md5_d evicts md5_c from _md5_to_record and evicts md5_b (LRU) from the 3-entry stable map.
    res_d = cache.alloc(["md5_d"], [32])
    cache.release([res_d[0]["id"]])
    # md5_c is not in _md5_to_record, but is still in stable map -> reuses token_id.
    res_c2 = cache.alloc(["md5_c"], [32])
    cache.release([res_c2[0]["id"]])
    # md5_b was evicted from both _md5_to_record and stable map -> allocates a fresh token_id.
    res_b2 = cache.alloc(["md5_b"], [32])

    assert res_c2[0]["token_id"] == res_c1[0]["token_id"]
    assert res_b2[0]["token_id"] != res_b1[0]["token_id"]
