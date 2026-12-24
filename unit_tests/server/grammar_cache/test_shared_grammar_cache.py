import asyncio
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch
import uuid

import pytest
import xgrammar as xgr

from lightllm.server.grammar_cache import (
    GrammarCacheEntry,
    GrammarMetadataClient,
    GrammarMetadataServer,
    GrammarMetadataStore,
    ShmPageManager,
    iter_pages,
)
from lightllm.server.httpserver.grammar import OutputGrammarCompiler
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.net_utils import get_abstract_unix_socket_address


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


def _start_server_in_background(server: GrammarMetadataServer) -> None:
    server._build_server()
    Thread(target=server._server.start, name="test-grammar-meta-rpyc", daemon=True).start()


def test_single_paged_arena_shares_entries_with_generation_across_workers(meta_env):
    service_name = meta_env
    sock_addr = get_abstract_unix_socket_address("grammar_cache", service_name)
    info = _byte_tokenizer_info()
    store = GrammarMetadataStore(
        max_items=8,
        max_cache_bytes=1024 * 1024,
        max_entry_bytes=512 * 1024,
        max_total_shm_bytes=1024 * 1024,
        shm_reserve_bytes=0,
    )
    server = GrammarMetadataServer(store, socket_address=sock_addr)
    _start_server_in_background(server)
    clients = [GrammarMetadataClient(socket_address=sock_addr) for _ in range(3)]
    compilers = [_make_compiler(info, client) for client in clients]
    try:
        shm_files = [e.name for e in Path("/dev/shm").iterdir() if e.name.startswith(f"{service_name}_")]
        assert shm_files == [store.pool_shm_name]

        async def run():
            p0 = await compilers[0].compile("regex", "ab")
            key = compilers[1]._make_key("regex", "ab")
            entry = await clients[1].query(key)
            assert isinstance(entry, GrammarCacheEntry)
            assert entry.exists is True
            assert entry.key == key
            assert entry.total_bytes == len(p0)
            assert sum(count for _, count in entry.page_runs) == 1
            assert entry.generation == 1

            with (
                patch.object(compilers[1], "_compile", side_effect=AssertionError("worker 1 must hit cache")),
                patch.object(compilers[2], "_compile", side_effect=AssertionError("worker 2 must hit cache")),
            ):
                p1, p2 = await asyncio.gather(
                    compilers[1].compile("regex", "ab"),
                    compilers[2].compile("regex", "ab"),
                )
            assert p0 == p1 == p2
            st = store.stats()
            assert st["resident_items"] == 1
            assert st["uncommitted_pages"] == 0
            assert st["free_pages"] == st["total_pages"] - 1

        asyncio.run(run())
    finally:
        for comp in compilers:
            comp.shutdown()
        server.close()
    assert not [e for e in Path("/dev/shm").iterdir() if e.name.startswith(f"{service_name}_")]


def test_fragmented_multi_page_runs_round_trip(meta_env):
    page = 4096
    store = GrammarMetadataStore(
        max_items=8,
        max_cache_bytes=4 * page,
        max_entry_bytes=2 * page,
        max_total_shm_bytes=4 * page,
        shm_reserve_bytes=0,
    )
    try:
        for i in range(4):
            page_runs, generation = store.alloc_pages(1)
            payload = bytes([65 + i]) * page
            store.pool.write(page_runs, payload)
            assert store.publish(
                key=("v14", "regex", f"p{i}"),
                page_runs=page_runs,
                total_bytes=page,
                generation=generation,
            )

        # Touch p1 and p3 so LRU order becomes [p0, p2, p1, p3].
        for i in (1, 3):
            assert store.query(("v14", "regex", f"p{i}"))[0] is True

        # 2-page non-full payload spans evicted non-contiguous pages (0, 2) -> ((0, 1), (2, 1)).
        big_payload = bytes(range(256)) * 25  # 6400 bytes -> 2 pages (4096 + 2304)
        page_runs, generation = store.alloc_pages(2)
        assert page_runs == ((0, 1), (2, 1))
        assert set(iter_pages(page_runs)) == {0, 2}
        assert generation == 5
        store.pool.write(page_runs, big_payload)
        # Wrong generation must be rejected without touching the uncommitted allocation.
        assert (
            store.publish(
                key=("v14", "regex", "big"),
                page_runs=page_runs,
                total_bytes=len(big_payload),
                generation=generation + 1,
            )
            is False
        )
        assert store.publish(
            key=("v14", "regex", "big"),
            page_runs=page_runs,
            total_bytes=len(big_payload),
            generation=generation,
        )

        exists, queried_runs, total_bytes, queried_gen = store.query(("v14", "regex", "big"))
        assert exists is True
        assert queried_runs == ((0, 1), (2, 1))
        assert queried_gen == generation
        assert store.verify_generation(("v14", "regex", "big"), queried_gen) is True
        assert store.pool.read(queried_runs, total_bytes) == big_payload
    finally:
        store.shutdown()


def test_page_manager_alloc_publish_and_release_semantics():
    mgr = ShmPageManager(4)
    runs1, gen1 = mgr.alloc(2)
    runs2, gen2 = mgr.alloc(2)
    assert runs1 == ((0, 2),) and gen1 == 1
    assert runs2 == ((2, 2),) and gen2 == 2
    assert mgr.free_count == 0
    assert mgr.uncommitted_count == 4
    assert mgr.alloc(1) == ((), 0)

    # publish rejects mismatched generation or page runs without losing uncommitted tracking.
    assert mgr.publish(runs1, gen2) is False
    assert mgr.publish(((0, 1),), gen1) is False
    assert mgr.uncommitted_count == 4
    assert mgr.publish(runs1, gen1) is True
    assert mgr.publish(runs1, gen1) is False
    assert mgr.uncommitted_count == 2

    # release takes only page_runs and returns both uncommitted and committed pages cleanly.
    mgr.release(runs2)
    assert mgr.uncommitted_count == 0
    assert mgr.free_count == 2
    mgr.release(runs1)
    assert mgr.free_count == 4

    # Partial release invalidates the original allocation's publish generation.
    runs3, gen3 = mgr.alloc(2)
    mgr.release(((runs3[0][0], 1),))
    assert mgr.publish(runs3, gen3) is False
    assert mgr.uncommitted_count == 1
    mgr.release(((runs3[0][0] + 1, 1),))
    assert mgr.uncommitted_count == 0
    assert mgr.free_count == 4


def test_generation_mismatch_raises_on_read_and_compiler_recompiles_softly(meta_env, monkeypatch):
    page = 4096
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(
            object(),
            257,
            [256],
            max_cache_bytes=4 * page,
            max_entry_bytes=2 * page,
            max_total_shm_bytes=4 * page,
            shm_reserve_bytes=0,
        )
    try:

        async def run():
            key = compiler._make_key("regex", "ab")
            payload = await compiler.compile("regex", "ab")
            stale_entry = await compiler._meta.query(key)
            assert stale_entry.exists is True

            # Republish same key to simulate concurrent eviction + reinsertion with a new monotonic generation.
            assert await compiler._meta.write(key, payload) is True
            newer_entry = await compiler._meta.query(key)
            assert newer_entry.generation > stale_entry.generation

            with pytest.raises(ValueError, match="generation changed"):
                await compiler._meta.read(stale_entry)

            # Evicting the entry completely also fails post-read generation verification and triggers recompilation.
            for i in range(4):
                assert await compiler._meta.write(("v14", "regex", f"evict_{i}"), b"E" * page) is True
            assert compiler.metadata_store.verify_generation(key, newer_entry.generation) is False
            with pytest.raises(ValueError, match="generation changed"):
                await compiler._meta.read(newer_entry)

            compile_calls = []
            orig_compile = compiler._compile

            def tracking_compile(kind, value):
                compile_calls.append((kind, value))
                return orig_compile(kind, value)

            monkeypatch.setattr(compiler, "_compile", tracking_compile)
            orig_query = compiler._meta.query
            query_once = {"done": False}

            async def stale_first_query(query_key):
                if query_key == key and not query_once["done"]:
                    query_once["done"] = True
                    return stale_entry
                return await orig_query(query_key)

            monkeypatch.setattr(compiler._meta, "query", stale_first_query)
            recovered = await compiler.compile("regex", "ab")
            assert recovered == payload
            assert compile_calls == [("regex", "ab")]

            # Re-compiled entry was republished and passes generation verification again.
            entry2 = await compiler._meta.query(key)
            assert entry2.generation > newer_entry.generation
            assert await compiler._meta.read(entry2) == payload

        asyncio.run(run())
    finally:
        compiler.shutdown()


def test_disconnect_reclaims_uncommitted_pages_immediately(meta_env):
    service_name = meta_env
    sock_addr = get_abstract_unix_socket_address("grammar_cache", service_name)
    page = 4096
    store = GrammarMetadataStore(
        max_items=2,
        max_cache_bytes=2 * page,
        max_entry_bytes=2 * page,
        max_total_shm_bytes=2 * page,
        shm_reserve_bytes=0,
    )
    server = GrammarMetadataServer(store, socket_address=sock_addr)
    _start_server_in_background(server)
    crashed_client = GrammarMetadataClient(socket_address=sock_addr)
    healthy_client = GrammarMetadataClient(socket_address=sock_addr)
    try:

        async def run():
            status, result = await asyncio.to_thread(crashed_client._call, "alloc_pages", 2)
            assert status == "ok"
            page_runs, _ = result
            assert sum(count for _, count in page_runs) == 2
            assert store.stats()["free_pages"] == 0
            assert store.stats()["uncommitted_pages"] == 2

            crashed_client.close()
            for _ in range(50):
                if store.stats()["uncommitted_pages"] == 0:
                    break
                await asyncio.sleep(0.02)
            st = store.stats()
            assert st["uncommitted_pages"] == 0
            assert st["free_pages"] == 2

            assert await healthy_client.write(("v14", "regex", "ok"), b"X" * page) is True
            entry = await healthy_client.query(("v14", "regex", "ok"))
            assert entry.exists is True
            assert await healthy_client.read(entry) == b"X" * page

        asyncio.run(run())
    finally:
        crashed_client.close()
        healthy_client.close()
        server.close()


def test_pool_full_raises_503_and_write_degrades_gracefully(meta_env):
    page = 4096
    store = GrammarMetadataStore(
        max_items=4,
        max_cache_bytes=2 * page,
        max_entry_bytes=page,
        max_total_shm_bytes=page,
        shm_reserve_bytes=0,
    )
    try:
        page_runs, generation = store.alloc_pages(1)
        assert sum(count for _, count in page_runs) == 1
        assert generation == 1
        with pytest.raises(ServerBusyError) as exc_info:
            store.alloc_pages(1)
        assert exc_info.value.status_code == 503
        assert store.stats()["shm_rejects"] == 1
        store.release_pages(page_runs)
        assert store.stats()["free_pages"] == 1
        assert store.alloc_pages(2) == ((), 0)
    finally:
        store.shutdown()

    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(
            object(),
            257,
            [256],
            max_cache_bytes=page,
            max_entry_bytes=page,
            max_total_shm_bytes=page,
            shm_reserve_bytes=0,
        )
    try:

        async def run():
            held, _ = compiler.metadata_store.alloc_pages(1)
            assert sum(count for _, count in held) == 1
            payload = await compiler.compile("regex", "ab")
            assert payload
            assert compiler.metadata_store.stats()["resident_items"] == 0
            compiler.metadata_store.release_pages(held)

        asyncio.run(run())
    finally:
        compiler.shutdown()


def test_client_exits_on_rpc_base_exception(meta_env, monkeypatch):
    from lightllm.server.grammar_cache import client as client_module

    assert client_module.RPC_TIMEOUT_SECONDS >= 150
    sock_addr = get_abstract_unix_socket_address("grammar_cache", meta_env)
    store = GrammarMetadataStore(
        max_items=4, max_cache_bytes=4096, max_entry_bytes=4096, max_total_shm_bytes=4096, shm_reserve_bytes=0
    )
    server = GrammarMetadataServer(store, socket_address=sock_addr)
    _start_server_in_background(server)
    client = GrammarMetadataClient(socket_address=sock_addr)
    exit_codes = []

    class _ExitCalled(BaseException):
        pass

    def fake_exit(code):
        exit_codes.append(code)
        raise _ExitCalled()

    try:

        async def run():
            assert (await client.query(("v14", "regex", "x"))).exists is False

            def fail_obtain(*args, **kwargs):
                raise EOFError("connection closed by peer")

            monkeypatch.setattr(client_module, "obtain", fail_obtain)
            monkeypatch.setattr(client_module.os, "_exit", fake_exit)
            with pytest.raises(_ExitCalled):
                await client.query(("v14", "regex", "x"))
            assert exit_codes == [1]

        asyncio.run(run())
    finally:
        client.close()
        server.close()


def test_pd_master_uses_local_key_lru_without_shm_or_cache_server(meta_env, monkeypatch):
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(object(), 257, [256], cache_size=2, validate_only=True)
    try:
        assert compiler.metadata_store is None
        assert compiler._meta is None
        assert compiler._cache is None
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
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(
            object(),
            257,
            [256],
            max_cache_bytes=4 * 1024 * 1024,
            max_entry_bytes=4 * 1024 * 1024,
            max_total_shm_bytes=4 * 1024 * 1024,
            shm_reserve_bytes=0,
        )
    release = Event()
    large_payload = b"z" * (compiler._cache._async_shm_io_threshold_bytes + 16)
    try:

        def block_compile(kind, value):
            assert release.wait(5)
            return b"small"

        async def run():
            assert await compiler._meta.write(
                compiler._make_key("regex", "cached_big"),
                large_payload,
                shm_executor=compiler._cache._shm_executor,
                async_threshold_bytes=compiler._cache._async_shm_io_threshold_bytes,
            )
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
        compiler.shutdown()


@pytest.mark.parametrize("cache_kwargs", [{"max_cache_bytes": 0}, {"max_cache_bytes": 64 * 1024, "max_entry_bytes": 0}])
def test_compile_skips_query_when_cache_disabled(meta_env, monkeypatch, cache_kwargs):
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        disabled = OutputGrammarCompiler(
            object(), 257, [256], max_total_shm_bytes=64 * 1024, shm_reserve_bytes=0, **cache_kwargs
        )
    try:

        async def forbid_query(key):
            raise AssertionError("query must be skipped when shared caching is disabled")

        monkeypatch.setattr(disabled._meta, "query", forbid_query)
        assert asyncio.run(disabled.compile("regex", "ab"))
    finally:
        disabled.shutdown()


def test_local_singleflight_and_cancel_cleanup(meta_env, monkeypatch):
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(object(), 257, [256], max_total_shm_bytes=64 * 1024, shm_reserve_bytes=0)
    release = Event()
    calls = []
    orig_compile = compiler._compile

    def slow_compile(kind, value):
        calls.append((kind, value))
        assert release.wait(5)
        return orig_compile(kind, value)

    monkeypatch.setattr(compiler, "_compile", slow_compile)
    try:

        async def run():
            t1 = asyncio.create_task(compiler.compile("regex", "ab"))
            t2 = asyncio.create_task(compiler.compile("regex", "ab"))
            await asyncio.sleep(0.03)
            release.set()
            p1, p2 = await asyncio.gather(t1, t2)
            assert p1 == p2
            assert calls == [("regex", "ab")]

            started = Event()
            block = Event()
            loop = asyncio.get_running_loop()
            key = compiler._make_key("regex", "cancel_me")
            fut = loop.create_future()
            from lightllm.server.grammar_cache.client import _LocalJob

            job = _LocalJob(loop=loop, future=fut)
            compiler._cache._inflight[key] = job
            task = loop.create_task(
                compiler._cache._run_local_job(
                    key=key,
                    kind="regex",
                    value="cancel_me",
                    job=job,
                    compile_fn=lambda k, v: (started.set(), block.wait(5), b"ok")[2],
                    cache_enabled=False,
                    max_entry_bytes=0,
                )
            )
            while not started.is_set():
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            block.set()
            assert key not in compiler._cache._inflight
            assert fut.cancelled()

        asyncio.run(run())
    finally:
        release.set()
        compiler.shutdown()
