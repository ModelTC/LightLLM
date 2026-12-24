import asyncio
import hashlib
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
    read_pages_with_md5,
    write_pages_with_md5,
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


def test_single_paged_arena_shares_entries_with_per_page_md5_across_workers(meta_env):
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
            entry = await clients[1].query(compilers[1]._make_key("regex", "ab"))
            assert isinstance(entry, GrammarCacheEntry)
            assert entry.exists is True
            assert entry.total_bytes == len(p0)
            assert len(entry.page_indexes) == len(entry.page_digests) == 1
            assert entry.page_digests[0] == hashlib.md5(p0).digest()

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


def test_fragmented_multi_page_md5_round_trip(meta_env):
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
            pages = store.alloc_pages(1)
            payload = bytes([65 + i]) * page
            digests = write_pages_with_md5(shm_buf=store.pool_buf, page_indexes=pages, payload=payload, page_size=page)
            assert store.publish(
                key=("v14", "regex", f"p{i}"),
                page_indexes=pages,
                total_bytes=page,
                page_digests=digests,
            )

        # Touch p1 and p3 so LRU order becomes [p0, p2, p1, p3].
        for i in (1, 3):
            assert store.query(("v14", "regex", f"p{i}"))[0] is True

        # 2-page non-full payload spans evicted non-contiguous pages (0, 2); last page MD5 covers valid bytes only.
        big_payload = bytes(range(256)) * 25  # 6400 bytes -> 2 pages (4096 + 2304)
        pages = store.alloc_pages(2)
        assert set(pages) == {0, 2}
        digests = write_pages_with_md5(shm_buf=store.pool_buf, page_indexes=pages, payload=big_payload, page_size=page)
        assert len(digests) == 2
        assert digests[0] == hashlib.md5(big_payload[:page]).digest()
        assert digests[1] == hashlib.md5(big_payload[page:]).digest()
        assert store.publish(
            key=("v14", "regex", "big"),
            page_indexes=pages,
            total_bytes=len(big_payload),
            page_digests=digests,
        )

        exists, page_indexes, total_bytes, page_digests = store.query(("v14", "regex", "big"))
        assert exists is True
        got = read_pages_with_md5(
            shm_buf=store.pool_buf,
            page_indexes=page_indexes,
            total_bytes=total_bytes,
            page_digests=page_digests,
            page_size=page,
        )
        assert got == big_payload
    finally:
        store.shutdown()


def test_md5_mismatch_raises_on_read_and_compiler_recompiles_softly(meta_env, monkeypatch):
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
            entry = await compiler._meta.query(key)
            assert entry.exists is True

            # Corrupt a byte in the mapped SHM page to simulate concurrent eviction + overwrite.
            offset = entry.page_indexes[0] * compiler.metadata_store.page_size
            compiler.metadata_store.pool_buf[offset] ^= 0xFF

            with pytest.raises(ValueError, match="MD5 mismatch"):
                await compiler._meta.read(entry)

            compile_calls = []
            orig_compile = compiler._compile

            def tracking_compile(kind, value):
                compile_calls.append((kind, value))
                return orig_compile(kind, value)

            monkeypatch.setattr(compiler, "_compile", tracking_compile)
            recovered = await compiler.compile("regex", "ab")
            assert recovered == payload
            assert compile_calls == [("regex", "ab")]

            # Re-compiled entry was republished and passes MD5 verification again.
            entry2 = await compiler._meta.query(key)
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
            status, pages = await asyncio.to_thread(crashed_client._call, "alloc_pages", 2)
            assert status == "ok" and len(pages) == 2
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
        pages = store.alloc_pages(1)
        assert len(pages) == 1
        with pytest.raises(ServerBusyError) as exc_info:
            store.alloc_pages(1)
        assert exc_info.value.status_code == 503
        assert store.stats()["shm_rejects"] == 1
        store.release_pages(pages)
        assert store.stats()["free_pages"] == 1
        assert store.alloc_pages(2) == ()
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
            held = compiler.metadata_store.alloc_pages(1)
            assert len(held) == 1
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
    from lightllm.server.core.objs.req import Req
    from lightllm.utils.shm_utils import create_or_link_shm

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

    req = Req()
    req.index_in_shm_mem = 7
    req.sample_params.init(None, regular_constraint="ab")
    req.set_compiled_grammar(b"payload")
    req.unlink_compiled_grammar()
    with pytest.raises(FileNotFoundError):
        create_or_link_shm("shm_grammar_7", -1, force_mode="link")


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
