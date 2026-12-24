import asyncio
import errno
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch
import uuid

import pytest
import xgrammar as xgr

from lightllm.server.grammar_cache import (
    GrammarMetadataClient,
    GrammarMetadataServer,
    GrammarMetadataStore,
    read_artifact_bytes,
    write_artifact_bytes,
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
    server._start_reaper()
    Thread(target=server._server.start, name="test-grammar-meta-rpyc", daemon=True).start()


def test_rpyc_metadata_server_shares_cached_bytes_across_workers(meta_env):
    sock_addr = get_abstract_unix_socket_address("grammar_cache", meta_env)
    info = _byte_tokenizer_info()
    store = GrammarMetadataStore(
        max_items=8,
        max_cache_bytes=1024 * 1024,
        max_entry_bytes=512 * 1024,
        max_total_shm_bytes=2 * 1024 * 1024,
        shm_reserve_bytes=0,
    )
    server = GrammarMetadataServer(store, socket_address=sock_addr)
    _start_server_in_background(server)
    compilers = [
        _make_compiler(info, GrammarMetadataClient(socket_address=sock_addr, worker_id=f"w{i}")) for i in range(3)
    ]
    try:

        async def run():
            p0 = await compilers[0].compile("regex", "ab")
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
            assert st["writing_items"] == 0

        asyncio.run(run())
    finally:
        for comp in compilers:
            comp.shutdown()
        server.close()


def test_write_timeout_reclaims_stalled_shm_automatically(meta_env):
    service_name = meta_env
    sock_addr = get_abstract_unix_socket_address("grammar_cache", service_name)
    store = GrammarMetadataStore(
        max_items=4,
        max_cache_bytes=1024,
        max_entry_bytes=512,
        max_total_shm_bytes=2048,
        shm_reserve_bytes=0,
        write_timeout_s=0.15,
    )
    server = GrammarMetadataServer(store, socket_address=sock_addr, reap_interval_s=0.04)
    _start_server_in_background(server)
    client = GrammarMetadataClient(socket_address=sock_addr, worker_id="stalled-writer")
    try:

        async def run():
            key = ("v14", "regex", "slow")
            status, (entry_id, token) = await client.register_write(key, 64)
            assert status == "write"
            assert store.stats()["writing_items"] == 1
            assert store.stats()["writing_bytes"] == 64

            dup_status, _ = await client.register_write(key, 64)
            assert dup_status == "writing"

            for _ in range(50):
                if store.stats()["writing_items"] == 0:
                    break
                await asyncio.sleep(0.03)
            st = store.stats()
            assert st["writing_items"] == 0
            assert st["writing_bytes"] == 0
            assert st["write_timeouts"] == 1
            assert not [e for e in Path("/dev/shm").iterdir() if e.name.startswith(f"{service_name}_")]

            assert (await client.commit_write(entry_id, token))[0] == "expired"

        asyncio.run(run())
    finally:
        client.close()
        server.close()


def test_abort_write_immediately_unlinks_shm_and_allows_retry(meta_env):
    service_name = meta_env
    store = GrammarMetadataStore(
        max_items=4, max_cache_bytes=128, max_entry_bytes=128, max_total_shm_bytes=128, shm_reserve_bytes=0
    )
    try:
        key = ("v14", "regex", "flaky")
        status, (entry_id, token) = store.register_write("w1", key, 32)
        assert status == "write"
        assert store.abort_write("w1", entry_id, token) is True
        st = store.stats()
        assert st["writing_bytes"] == 0
        assert st["write_aborts"] == 1
        assert not [e for e in Path("/dev/shm").iterdir() if e.name.startswith(f"{service_name}_")]

        status2, (entry_id2, token2) = store.register_write("w1", key, 32)
        assert status2 == "write" and entry_id2 > entry_id
        write_artifact_bytes(entry_id2, b"x" * 32)
        assert store.commit_write("w1", entry_id2, token2)[0] == "ready"
        assert read_artifact_bytes(entry_id2, 32) == b"x" * 32
    finally:
        store.shutdown()


def test_evicted_during_read_retries_cleanly(meta_env, monkeypatch):
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(
            object(), 257, [256], max_cache_bytes=64 * 1024, max_entry_bytes=64 * 1024, shm_reserve_bytes=0
        )
    try:
        calls = []
        orig_read = compiler._read_payload

        async def flaky_read(entry_id, payload_len):
            calls.append(entry_id)
            if len(calls) == 1:
                raise FileNotFoundError("evicted right before shm_open")
            return await orig_read(entry_id, payload_len)

        monkeypatch.setattr(compiler, "_read_payload", flaky_read)

        async def run():
            first = await compiler.compile("regex", "ab")
            assert compiler.metadata_store.stats()["resident_items"] == 1
            second = await compiler.compile("regex", "ab")
            assert second == first
            assert len(calls) == 2

        asyncio.run(run())
    finally:
        compiler.shutdown()


def test_enospc_guard_and_total_shm_ceiling_gracefully_skip_cache(meta_env, monkeypatch):
    from lightllm.server.grammar_cache import metadata_store as ms_module

    service_name = meta_env
    store = GrammarMetadataStore(
        max_items=4, max_cache_bytes=64, max_entry_bytes=32, max_total_shm_bytes=32, shm_reserve_bytes=16
    )
    try:
        status, (e1, t1) = store.register_write("w1", ("v14", "regex", "k1"), 20)
        assert status == "write"
        # k1 is still writing (20 bytes) + incoming 20 bytes > max_total_shm_bytes (32) -> 503.
        with pytest.raises(ServerBusyError) as exc_info:
            store.register_write("w1", ("v14", "regex", "k2"), 20)
        assert exc_info.value.status_code == 503
        store.abort_write("w1", e1, t1)

        monkeypatch.setattr(
            ms_module,
            "check_shm_capacity",
            lambda shm, reserve_bytes=0: (
                shm.close(),
                shm.unlink(),
                (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")),
            ),
        )
        with pytest.raises(ServerBusyError) as exc_info:
            store.register_write("w1", ("v14", "regex", "k3"), 20)
        assert exc_info.value.status_code == 503
        assert store.stats()["shm_rejects"] == 2
        assert not [e for e in Path("/dev/shm").iterdir() if e.name.startswith(f"{service_name}_")]
    finally:
        store.shutdown()


def test_pd_master_shares_validated_keys_and_req_unlinks_shm_grammar(meta_env):
    from lightllm.server.core.objs.req import Req
    from lightllm.utils.shm_utils import create_or_link_shm

    val_addr = get_abstract_unix_socket_address("grammar_cache_val", meta_env)
    info = _byte_tokenizer_info()
    val_store = GrammarMetadataStore(max_items=4, validate_only=True)
    val_server = GrammarMetadataServer(val_store, socket_address=val_addr)
    _start_server_in_background(val_server)
    p_comps = [
        _make_compiler(info, GrammarMetadataClient(socket_address=val_addr, worker_id=f"pdm-{i}"), validate_only=True)
        for i in range(2)
    ]
    try:

        async def run_val():
            await p_comps[0].validate("regex", "xy")
            with patch.object(p_comps[1], "_compile_grammar", side_effect=AssertionError("must hit shared LRU")):
                await p_comps[1].validate("regex", "xy")
            assert val_store.stats()["validated_keys"] == 1
            assert val_store.stats()["resident_bytes"] == 0

        asyncio.run(run_val())
    finally:
        for comp in p_comps:
            comp.shutdown()
        val_server.close()

    # Verify Req.unlink_compiled_grammar reclaims shm_grammar_{idx} on slot release.
    req = Req()
    req.index_in_shm_mem = 7
    req.sample_params.init(None, regular_constraint="ab")
    req.set_compiled_grammar(b"payload")
    req.unlink_compiled_grammar()
    with pytest.raises(FileNotFoundError):
        create_or_link_shm("shm_grammar_7", -1, force_mode="link")


def test_local_singleflight_compiles_once(meta_env, monkeypatch):
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(object(), 257, [256], shm_reserve_bytes=0)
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

        asyncio.run(run())
    finally:
        release.set()
        compiler.shutdown()


def test_client_resets_connection_on_rpc_error(meta_env, monkeypatch):
    from lightllm.server.grammar_cache import client as client_module

    sock_addr = get_abstract_unix_socket_address("grammar_cache", meta_env)
    store = GrammarMetadataStore(max_items=4, validate_only=True)
    server = GrammarMetadataServer(store, socket_address=sock_addr)
    _start_server_in_background(server)
    client = GrammarMetadataClient(socket_address=sock_addr, worker_id="reconnect-test")
    try:

        async def run():
            assert await client.lookup_validated(("v14", "regex", "x")) is False
            broken_conn = client._connection
            orig_close = broken_conn.close
            closed_flags = []
            broken_conn.close = lambda: (closed_flags.append(True), orig_close())

            def fail_once(*args, **kwargs):
                raise TimeoutError("simulated rpc timeout")

            orig_obtain = client_module.obtain
            monkeypatch.setattr(client_module, "obtain", fail_once)
            with pytest.raises(TimeoutError):
                await client.lookup_validated(("v14", "regex", "x"))
            assert closed_flags == [True]
            assert client._connection is None

            monkeypatch.setattr(client_module, "obtain", orig_obtain)
            await client.record_validated(("v14", "regex", "x"))
            assert await client.lookup_validated(("v14", "regex", "x")) is True
            assert client._connection is not None

        asyncio.run(run())
    finally:
        client.close()
        server.close()


def test_create_shm_enospc_evicts_resident_and_raises_503(meta_env, monkeypatch):
    from lightllm.server.grammar_cache import metadata_store as ms_module

    store = GrammarMetadataStore(
        max_items=4, max_cache_bytes=128, max_entry_bytes=64, max_total_shm_bytes=128, shm_reserve_bytes=0
    )
    try:
        status, (e1, t1) = store.register_write("w1", ("v14", "regex", "r1"), 16)
        assert status == "write"
        write_artifact_bytes(e1, b"a" * 16)
        assert store.commit_write("w1", e1, t1)[0] == "ready"
        assert store.stats()["resident_items"] == 1

        orig_shm = ms_module.ServiceSharedMemory
        attempts = []

        def flaky_shm(*, name, create=False, size=0):
            if create:
                attempts.append(name)
                raise OSError(errno.ENOSPC, "no space left on device")
            return orig_shm(name=name, create=create, size=size)

        monkeypatch.setattr(ms_module, "ServiceSharedMemory", flaky_shm)
        with pytest.raises(ServerBusyError) as exc_info:
            store.register_write("w1", ("v14", "regex", "r2"), 16)
        assert exc_info.value.status_code == 503
        assert len(attempts) == 2
        assert store.stats()["resident_items"] == 0
        assert store.stats()["shm_rejects"] == 1
    finally:
        store.shutdown()


def test_disconnect_reclaims_uncommitted_write_immediately(meta_env):
    service_name = meta_env
    sock_addr = get_abstract_unix_socket_address("grammar_cache", service_name)
    store = GrammarMetadataStore(
        max_items=4,
        max_cache_bytes=1024,
        max_entry_bytes=512,
        max_total_shm_bytes=1024,
        shm_reserve_bytes=0,
        write_timeout_s=60.0,
    )
    server = GrammarMetadataServer(store, socket_address=sock_addr, reap_interval_s=10.0)
    _start_server_in_background(server)
    crashed_client = GrammarMetadataClient(socket_address=sock_addr, worker_id="crashed-worker")
    healthy_client = GrammarMetadataClient(socket_address=sock_addr, worker_id="healthy-worker")
    try:

        async def run():
            key = ("v14", "regex", "crash")
            status, (entry_id, token) = await crashed_client.register_write(key, 64)
            assert status == "write"
            assert store.stats()["writing_items"] == 1
            assert (await healthy_client.lookup(key))[0] == "writing"

            crashed_client.close()
            for _ in range(50):
                if store.stats()["writing_items"] == 0:
                    break
                await asyncio.sleep(0.02)
            st = store.stats()
            assert st["writing_items"] == 0
            assert st["writing_bytes"] == 0
            assert st["write_aborts"] == 1
            assert not [e for e in Path("/dev/shm").iterdir() if e.name.startswith(f"{service_name}_")]
            assert (await healthy_client.lookup(key))[0] == "miss"
            assert (await healthy_client.commit_write(entry_id, token))[0] == "expired"

        asyncio.run(run())
    finally:
        crashed_client.close()
        healthy_client.close()
        server.close()


@pytest.mark.parametrize(
    "publish_error",
    [EOFError("connection closed by peer"), ValueError("size mismatch"), RuntimeError("executor shutdown")],
)
def test_try_publish_payload_degrades_gracefully_on_rpc_or_io_errors(meta_env, monkeypatch, publish_error):
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(
            object(), 257, [256], max_cache_bytes=64 * 1024, max_entry_bytes=64 * 1024, shm_reserve_bytes=0
        )
    try:

        async def fail_register(key, payload_len):
            raise publish_error

        monkeypatch.setattr(compiler._meta, "register_write", fail_register)

        async def run():
            payload = await compiler.compile("regex", "ab")
            assert payload
            assert compiler.metadata_store.stats()["resident_items"] == 0

        asyncio.run(run())
    finally:
        compiler.shutdown()


def test_shm_io_executor_is_isolated_from_saturated_compile_pool(meta_env, monkeypatch):
    from lightllm.server.httpserver import grammar as grammar_module

    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(
            object(), 257, [256], max_cache_bytes=4 * 1024 * 1024, max_entry_bytes=4 * 1024 * 1024, shm_reserve_bytes=0
        )
    release = Event()
    large_payload = b"z" * (grammar_module._ASYNC_SHM_IO_THRESHOLD_BYTES + 16)
    try:
        key = compiler._make_key("regex", "cached_big")
        status, (entry_id, token) = compiler.metadata_store.register_write("local", key, len(large_payload))
        assert status == "write"
        write_artifact_bytes(entry_id, large_payload)
        assert compiler.metadata_store.commit_write("local", entry_id, token)[0] == "ready"

        def block_compile(kind, value):
            assert release.wait(5)
            return b"small"

        monkeypatch.setattr(compiler, "_compile", block_compile)

        async def run():
            blockers = [asyncio.create_task(compiler.compile("regex", f"cold_{i}")) for i in range(4)]
            await asyncio.sleep(0.05)
            # All 4 compile threads are blocked, yet a >= 1 MiB cached SHM read must complete promptly.
            got = await asyncio.wait_for(compiler.compile("regex", "cached_big"), timeout=1.0)
            assert got == large_payload
            release.set()
            await asyncio.gather(*blockers)

        asyncio.run(run())
    finally:
        release.set()
        compiler.shutdown()


def test_compile_skips_lookup_when_disabled_and_bounds_lookup_timeout(meta_env, monkeypatch):
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        disabled = OutputGrammarCompiler(object(), 257, [256], max_cache_bytes=0)
    try:

        async def forbid_lookup(key):
            raise AssertionError("lookup must be skipped when max_cache_bytes == 0")

        monkeypatch.setattr(disabled._meta, "lookup", forbid_lookup)
        assert asyncio.run(disabled.compile("regex", "ab"))
    finally:
        disabled.shutdown()

    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        bounded = OutputGrammarCompiler(object(), 257, [256], timeout=0.05, max_cache_bytes=64 * 1024)
    try:

        async def slow_lookup(key):
            await asyncio.sleep(1.0)
            return ("miss", None)

        monkeypatch.setattr(bounded._meta, "lookup", slow_lookup)
        with pytest.raises(ValueError, match="timed out"):
            asyncio.run(bounded.compile("regex", "ab"))
    finally:
        bounded.shutdown()


def test_run_local_job_cleans_inflight_and_cancels_future_on_cancel(meta_env, monkeypatch):
    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(object(), 257, [256], validate_only=True)
    started = Event()
    release = Event()

    def slow_validate(kind, value):
        started.set()
        release.wait(5)

    monkeypatch.setattr(compiler, "_compile_for_validation", slow_validate)
    try:

        async def run():
            loop = asyncio.get_running_loop()
            key = compiler._make_key("regex", "cancel_me")
            fut = loop.create_future()
            from lightllm.server.httpserver.grammar import _LocalJob

            job = _LocalJob(is_validation=True, loop=loop, future=fut)
            compiler._inflight[key] = job
            task = loop.create_task(compiler._run_local_job(key=key, kind="regex", value="cancel_me", job=job))
            while not started.is_set():
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert key not in compiler._inflight
            assert fut.cancelled()

        asyncio.run(run())
    finally:
        release.set()
        compiler.shutdown()


def test_store_clamps_entry_bytes_to_total_shm_ceiling_and_record_validated_degrades(meta_env, monkeypatch):
    store = GrammarMetadataStore(
        max_items=4, max_cache_bytes=128, max_entry_bytes=64, max_total_shm_bytes=16, shm_reserve_bytes=0
    )
    try:
        assert store.register_write("w1", ("v14", "regex", "too_big"), 32) == ("skip", None)
        assert store.stats()["shm_rejects"] == 0
    finally:
        store.shutdown()

    info = _byte_tokenizer_info()
    with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
        compiler = OutputGrammarCompiler(object(), 257, [256], validate_only=True)
    try:

        async def fail_record(key):
            raise EOFError("metadata connection lost")

        monkeypatch.setattr(compiler._meta, "record_validated", fail_record)
        asyncio.run(compiler.validate("regex", "ab"))
    finally:
        compiler.shutdown()
