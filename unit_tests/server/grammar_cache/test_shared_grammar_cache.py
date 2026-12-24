import asyncio
import hashlib
from pathlib import Path
import pickle
from threading import Event, Thread
from unittest.mock import patch
import uuid

import pytest
import xgrammar as xgr

from lightllm.server.grammar_cache import (
    GrammarCacheEntry,
    GrammarMetadataClient,
    GrammarMetadataService,
    ShmPageManager,
)
from lightllm.server.httpserver.grammar import OutputGrammarCompiler
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.net_utils import get_abstract_unix_socket_address
from unit_tests.server.grammar_helpers import remote_grammar_compiler


def _byte_tokenizer_info():
    return xgr.TokenizerInfo([bytes([i]) for i in range(256)] + [b"<eos>"], stop_token_ids=[256])


@pytest.fixture
def meta_env(monkeypatch):
    service_name = "test_gmeta_" + uuid.uuid4().hex
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", service_name)
    get_unique_server_name.cache_clear()
    yield service_name
    for entry in Path("/dev/shm").iterdir():
        if entry.name.startswith(f"{service_name}_"):
            entry.unlink(missing_ok=True)
    get_unique_server_name.cache_clear()


def _make_compiler(info, backend, validate_only=False):
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        return OutputGrammarCompiler(object(), 257, [256], validate_only=validate_only, metadata_backend=backend)


def _start_server_in_background(server) -> None:
    Thread(target=server.start, name="test-grammar-meta-rpyc", daemon=True).start()


def test_single_paged_arena_shares_entries_with_alloc_mark_id_across_workers(meta_env):
    service_name = meta_env
    sock_addr = get_abstract_unix_socket_address("grammar_cache", service_name)
    info = _byte_tokenizer_info()
    store = GrammarMetadataService(
        max_entry_bytes=512 * 1024,
        max_total_shm_bytes=1024 * 1024,
    )
    server = store.create_server(socket_address=sock_addr)
    _start_server_in_background(server)
    clients = [GrammarMetadataClient(socket_address=sock_addr) for _ in range(3)]
    compilers = [_make_compiler(info, client) for client in clients]
    try:
        shm_files = [e.name for e in Path("/dev/shm").iterdir() if e.name.startswith(f"{service_name}_")]
        assert shm_files == [store.pool_shm_name]

        async def run():
            p0 = await compilers[0].compile("regex", "ab")
            key = compilers[1]._make_key("regex", "ab")
            entry = clients[1].query(key)
            assert isinstance(entry, GrammarCacheEntry)
            assert entry.exists is True
            assert entry.key == key == ("regex", hashlib.sha256(b"ab").hexdigest())
            assert entry.total_bytes == len(p0)
            assert len(entry.page_indexes) == 1
            assert entry.alloc_mark_id == 1

            with (
                patch.object(compilers[1], "_compile", side_effect=AssertionError("worker 1 must hit cache")),
                patch.object(compilers[2], "_compile", side_effect=AssertionError("worker 2 must hit cache")),
            ):
                p1, p2 = await asyncio.gather(
                    compilers[1].compile("regex", "ab"),
                    compilers[2].compile("regex", "ab"),
                )
            assert p0 == p1 == p2
            assert len(store._resident) == 1
            assert store._page_manager.free_count == store._page_manager.num_pages - 1

        asyncio.run(run())
    finally:
        for comp in compilers:
            comp.shutdown()
        server.close()


def test_fragmented_multi_page_round_trip(meta_env):
    page = 4096
    store = GrammarMetadataService(
        max_entry_bytes=2 * page,
        max_total_shm_bytes=4 * page,
    )
    for i in range(4):
        status, packed_pages, alloc_mark_id = store.alloc_pages(kind="regex", value_sha256=f"p{i}", total_bytes=page)
        assert status == "ok"
        payload = bytes([65 + i]) * page
        store.pool.write(pickle.loads(packed_pages), payload)
        assert store.publish("regex", f"p{i}", packed_pages, page, alloc_mark_id)

    # Touch p1 and p3 so LRU order becomes [p0, p2, p1, p3].
    for i in (1, 3):
        assert store.query("regex", f"p{i}")[0] is True

    # 2-page non-full payload spans evicted non-contiguous pages (0, 2).
    big_payload = bytes(range(256)) * 25  # 6400 bytes -> 2 pages (4096 + 2304)
    status, packed_pages, alloc_mark_id = store.alloc_pages(
        kind="regex", value_sha256="big", total_bytes=len(big_payload)
    )
    assert status == "ok"
    page_indexes = pickle.loads(packed_pages)
    assert set(page_indexes) == {0, 2}
    assert alloc_mark_id == 5
    store.pool.write(page_indexes, big_payload)
    assert store.publish("regex", "big", packed_pages, len(big_payload), alloc_mark_id)

    exists, queried_packed, total_bytes, queried_id = store.query("regex", "big")
    queried_pages = pickle.loads(queried_packed)
    assert exists is True
    assert set(queried_pages) == {0, 2}
    assert queried_id == alloc_mark_id
    assert store.verify_alloc_mark_id("regex", "big", queried_id) is True
    assert store.pool.read(queried_pages, total_bytes) == big_payload


def test_page_manager_alloc_and_release_semantics():
    mgr = ShmPageManager(4)
    pages1 = mgr.alloc(2)
    pages2 = mgr.alloc(2)
    assert pages1 == (0, 1)
    assert pages2 == (2, 3)
    assert mgr.free_count == 0
    assert mgr.alloc(1) == ()

    mgr.release(pages2)
    assert mgr.free_count == 2
    mgr.release(pages1)
    assert mgr.free_count == 4


def test_alloc_mark_id_mismatch_raises_on_read_and_compiler_recompiles_softly(meta_env, monkeypatch):
    page = 4096
    info = _byte_tokenizer_info()
    with remote_grammar_compiler(
        object(),
        257,
        [256],
        tokenizer_info=info,
        max_entry_bytes=2 * page,
        max_total_shm_bytes=4 * page,
    ) as (compiler, store, client):

        async def run():
            key = compiler._make_key("regex", "ab")
            payload = await compiler.compile("regex", "ab")
            stale_entry = client.query(key)
            assert stale_entry.exists is True

            # Evict the entry and reinsert it to simulate concurrent eviction + reinsertion with a new alloc_mark_id.
            for i in range(4):
                assert client.write(("regex", f"evict_a_{i}"), b"A" * page) is True
            assert client.write(key, payload) is True
            newer_entry = client.query(key)
            assert newer_entry.alloc_mark_id > stale_entry.alloc_mark_id

            with pytest.raises(ValueError, match="alloc_mark_id changed"):
                client.read(stale_entry)

            # Evicting the entry completely also fails post-read alloc_mark_id verification and triggers recompilation.
            for i in range(4):
                assert client.write(("regex", f"evict_{i}"), b"E" * page) is True
            assert store.verify_alloc_mark_id(*key, newer_entry.alloc_mark_id) is False
            with pytest.raises(ValueError, match="alloc_mark_id changed"):
                client.read(newer_entry)

            compile_calls = []
            orig_compile = compiler._compile

            def tracking_compile(kind, value, cancelled):
                compile_calls.append((kind, value))
                return orig_compile(kind, value, cancelled)

            monkeypatch.setattr(compiler, "_compile", tracking_compile)
            orig_query = client.query
            query_once = {"done": False}

            def stale_first_query(query_key):
                if query_key == key and not query_once["done"]:
                    query_once["done"] = True
                    return stale_entry
                return orig_query(query_key)

            monkeypatch.setattr(client, "query", stale_first_query)
            recovered = await compiler.compile("regex", "ab")
            assert recovered == payload
            assert compile_calls == [("regex", "ab")]

            # Re-compiled entry was republished and passes alloc_mark_id verification again.
            entry2 = client.query(key)
            assert entry2.alloc_mark_id > newer_entry.alloc_mark_id
            assert client.read(entry2) == payload

        asyncio.run(run())


def test_pool_full_returns_fail_and_write_degrades_gracefully(meta_env):
    page = 4096
    store = GrammarMetadataService(
        max_entry_bytes=page,
        max_total_shm_bytes=page,
    )
    status, packed_pages, alloc_mark_id = store.alloc_pages(kind="regex", value_sha256="k0", total_bytes=page)
    assert status == "ok"
    page_indexes = pickle.loads(packed_pages)
    assert len(page_indexes) == 1
    assert alloc_mark_id == 1
    assert store.alloc_pages(kind="regex", value_sha256="k1", total_bytes=page) == ("fail", b"", 0)
    store._page_manager.release(page_indexes)
    assert store._page_manager.free_count == 1
    assert store.alloc_pages(kind="regex", value_sha256="k2", total_bytes=2 * page) == ("fail", b"", 0)

    info = _byte_tokenizer_info()
    with remote_grammar_compiler(
        object(),
        257,
        [256],
        tokenizer_info=info,
        max_entry_bytes=page,
        max_total_shm_bytes=page,
    ) as (compiler, compiler_store, _):

        async def run():
            status, held_packed, _ = compiler_store.alloc_pages(kind="regex", value_sha256="held", total_bytes=page)
            assert status == "ok"
            held = pickle.loads(held_packed)
            assert len(held) == 1
            payload = await compiler.compile("regex", "ab")
            assert payload
            assert len(compiler_store._resident) == 0
            compiler_store._page_manager.release(held)

        asyncio.run(run())


def test_client_exits_on_rpc_base_exception(meta_env, monkeypatch):
    from lightllm.server.grammar_cache import client as client_module

    assert client_module.RPC_TIMEOUT_SECONDS >= 150
    sock_addr = get_abstract_unix_socket_address("grammar_cache", meta_env)
    store = GrammarMetadataService(max_entry_bytes=4096, max_total_shm_bytes=4096)
    server = store.create_server(socket_address=sock_addr)
    _start_server_in_background(server)
    client = GrammarMetadataClient(socket_address=sock_addr)
    exit_codes = []

    class _ExitCalled(BaseException):
        pass

    def fake_exit(code):
        exit_codes.append(code)
        raise _ExitCalled()

    try:
        assert client.query(("regex", "x")).exists is False

        def fail_obtain(*args, **kwargs):
            raise EOFError("connection closed by peer")

        monkeypatch.setattr(client_module, "obtain", fail_obtain)
        monkeypatch.setattr(client_module.os, "_exit", fake_exit)
        with pytest.raises(_ExitCalled):
            client.query(("regex", "x"))
        assert exit_codes == [1]
    finally:
        client.close()
        server.close()


def test_pd_master_uses_local_key_lru_without_shm_or_cache_server(meta_env, monkeypatch):
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(object(), 257, [256], cache_size=2, validate_only=True)
    try:
        assert compiler._cache_client is None
        assert not [e for e in Path("/dev/shm").iterdir() if e.name.startswith(f"{meta_env}_")]

        calls = []

        def fake_compile_grammar(kind, value):
            calls.append((kind, value))
            return type("FakeGrammar", (), {"memory_size_bytes": 64})()

        monkeypatch.setattr(compiler, "_compile_grammar", fake_compile_grammar)
        asyncio.run(compiler.validate("regex", "a"))
        asyncio.run(compiler.validate("regex", "a"))
        asyncio.run(compiler.validate("regex", "b"))
        asyncio.run(compiler.validate("regex", "c"))
        assert len(compiler._validated_keys) == 2
        assert compiler._make_key("regex", "a") not in compiler._validated_keys
        assert calls == [("regex", "a"), ("regex", "b"), ("regex", "c")]
    finally:
        compiler.shutdown()


def test_shm_io_executor_is_isolated_from_saturated_compile_pool(meta_env, monkeypatch):
    info = _byte_tokenizer_info()
    release = Event()
    with remote_grammar_compiler(
        object(),
        257,
        [256],
        tokenizer_info=info,
        max_entry_bytes=4 * 1024 * 1024,
        max_total_shm_bytes=4 * 1024 * 1024,
    ) as (compiler, _, client):
        large_payload = b"z" * (1024 * 1024 + 16)
        try:

            def block_compile(kind, value, cancelled):
                assert release.wait(5)
                return b"small"

            async def run():
                assert client.write(compiler._make_key("regex", "cached_big"), large_payload)
                monkeypatch.setattr(compiler, "_compile", block_compile)
                blockers = [asyncio.create_task(compiler.compile("regex", f"cold_{i}")) for i in range(4)]
                await asyncio.sleep(0.05)
                got = await asyncio.wait_for(compiler.compile("regex", "cached_big"), timeout=1.0)
                assert got == large_payload
                release.set()
                await asyncio.gather(*blockers)

            asyncio.run(run())
        finally:
            release.set()


@pytest.mark.parametrize(
    "cache_kwargs",
    [
        {"max_total_shm_bytes": 0},
        {"max_total_shm_bytes": 4095},
        {"max_total_shm_bytes": 64 * 1024, "max_entry_bytes": 0},
    ],
)
def test_store_rejects_invalid_cache_limits(meta_env, cache_kwargs):
    with pytest.raises(AssertionError):
        GrammarMetadataService(**cache_kwargs)


def test_alloc_pages_preserves_resident_entries_when_reclaimable_pages_insufficient(meta_env):
    page = 4096
    store = GrammarMetadataService(
        max_entry_bytes=6 * page,
        max_total_shm_bytes=10 * page,
    )
    for i in range(5):
        status, packed_pages, alloc_mark_id = store.alloc_pages(kind="regex", value_sha256=f"hot_{i}", total_bytes=page)
        assert status == "ok"
        assert (
            store.publish(
                kind="regex",
                value_sha256=f"hot_{i}",
                packed_pages=packed_pages,
                total_bytes=page,
                alloc_mark_id=alloc_mark_id,
            )
            is True
        )
    assert len(store._resident) == 5
    assert store._resident_pages == 5
    assert store._page_manager.free_count == 5

    # 模拟在途并发写占用剩余 5 页；此时 free(0) + resident(5) = 5 < 6，分配必败且不应清空常驻缓存
    status, inflight_packed, _ = store.alloc_pages(kind="regex", value_sha256="inflight", total_bytes=5 * page)
    assert status == "ok"
    assert store._page_manager.free_count == 0
    assert store.alloc_pages(kind="regex", value_sha256="too_big", total_bytes=6 * page) == ("fail", b"", 0)
    assert len(store._resident) == 5
    assert store._resident_pages == 5
    assert store._page_manager.free_count == 0

    store._page_manager.release(pickle.loads(inflight_packed))
    assert store._page_manager.free_count == 5


def test_duplicate_write_short_circuits_in_alloc_pages_without_eviction_or_shm_write(meta_env, monkeypatch):
    page = 4096
    info = _byte_tokenizer_info()
    with remote_grammar_compiler(
        object(),
        257,
        [256],
        tokenizer_info=info,
        max_entry_bytes=page,
        max_total_shm_bytes=2 * page,
    ) as (_, store, client):
        key_a = ("regex", "dup_key")
        key_b = ("regex", "other_key")
        payload_a = b"A" * page
        payload_b = b"B" * page

        assert client.write(key_a, payload_a) is True
        assert client.write(key_b, payload_b) is True
        first_entry = client.query(key_a)
        assert first_entry.exists is True
        # 池已满（free=0）且 key_a 位于 LRU 队头 [key_a, key_b]；
        # 重复写 key_a 应在 alloc_pages 直接返回 fail 跳过写入，不驱逐 key_a/key_b，也不触发 SHM 写入
        assert client.query(key_b).exists is True
        assert list(store._resident.keys()) == [key_a, key_b]
        assert store._page_manager.free_count == 0

        monkeypatch.setattr(client._pool, "write", lambda *args, **kwargs: pytest.fail("must skip SHM write"))
        assert client.write(key_a, payload_a) is False
        assert list(store._resident.keys()) == [key_b, key_a]
        after_entry = client.query(key_a)
        assert after_entry.alloc_mark_id == first_entry.alloc_mark_id
        assert after_entry.page_indexes == first_entry.page_indexes
        assert client.read(first_entry) == payload_a
        assert store._resident_pages == 2
        assert store._page_manager.free_count == 0


def test_concurrent_duplicate_publish_preserves_existing_alloc_mark_id_and_releases_pages(meta_env):
    page = 4096
    store = GrammarMetadataService(
        max_entry_bytes=page,
        max_total_shm_bytes=4 * page,
    )
    # 模拟两个并发写者在首次 publish 前均已完成 alloc_pages
    status1, packed1, mark1 = store.alloc_pages(kind="regex", value_sha256="dup_key", total_bytes=page)
    status2, packed2, mark2 = store.alloc_pages(kind="regex", value_sha256="dup_key", total_bytes=page)
    status_other, packed_other, mark_other = store.alloc_pages(kind="regex", value_sha256="other_key", total_bytes=page)
    assert (status1, status2, status_other) == ("ok", "ok", "ok")
    assert store._page_manager.free_count == 1

    assert (
        store.publish(
            kind="regex",
            value_sha256="dup_key",
            packed_pages=packed1,
            total_bytes=page,
            alloc_mark_id=mark1,
        )
        is True
    )
    assert (
        store.publish(
            kind="regex",
            value_sha256="other_key",
            packed_pages=packed_other,
            total_bytes=page,
            alloc_mark_id=mark_other,
        )
        is True
    )
    assert list(store._resident.keys()) == [("regex", "dup_key"), ("regex", "other_key")]

    # 后到的同 key publish 应保留既有条目与 mark1、释放 packed2 并移至 MRU 端
    assert (
        store.publish(
            kind="regex",
            value_sha256="dup_key",
            packed_pages=packed2,
            total_bytes=page,
            alloc_mark_id=mark2,
        )
        is True
    )
    assert list(store._resident.keys()) == [("regex", "other_key"), ("regex", "dup_key")]
    assert store.verify_alloc_mark_id(kind="regex", value_sha256="dup_key", alloc_mark_id=mark1) is True
    assert store.verify_alloc_mark_id(kind="regex", value_sha256="dup_key", alloc_mark_id=mark2) is False
    assert store._resident_pages == 2
    assert store._page_manager.free_count == 2


def test_unaligned_max_entry_bytes_rejects_oversized_entry_without_evicting_resident(meta_env):
    page = 4096
    info = _byte_tokenizer_info()
    with remote_grammar_compiler(
        object(),
        257,
        [256],
        tokenizer_info=info,
        max_entry_bytes=5000,
        max_total_shm_bytes=2 * page,
    ) as (_, store, client):
        assert client.write(("regex", "hot_1"), b"1" * page) is True
        assert client.write(("regex", "hot_2"), b"2" * page) is True
        assert len(store._resident) == 2
        assert store._resident_pages == 2
        assert store._page_manager.free_count == 0

        # 6000 > 5000（同属 2 页），应在 alloc_pages 阶段直接拒绝，不驱逐既有常驻条目
        assert client.write(("regex", "oversized_2pages"), b"X" * 6000) is False
        assert len(store._resident) == 2
        assert store._resident_pages == 2
        assert store._page_manager.free_count == 0
        assert client.query(("regex", "hot_1")).exists is True
        assert client.query(("regex", "hot_2")).exists is True
