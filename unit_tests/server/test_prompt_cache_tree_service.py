"""Prompt cache tree local and RPyC component behavior."""

import asyncio
import gc
import os
import signal
import socket
import threading
import time
import tracemalloc
import uuid
from unittest.mock import Mock, patch

import pytest
from rpyc.utils.server import ThreadedServer

from lightllm.server.httpserver_for_pd_master.pd_selector import prompt_cache_tree_client
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_node_stats_server import PDNodeStatsState
from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import (
    CacheAwareConfig,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import (
    PromptCacheMatchResult,
    PromptCacheTree,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_client import (
    LocalPromptCacheTreeClient,
    RemotePromptCacheTreeClient,
    create_prompt_cache_tree_client,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_server import PromptCacheTreeState
from lightllm.utils.net_utils import get_abstract_unix_socket_address

SAMPLE_STRIDE = CacheAwareConfig().sample_stride


def _key(prompt):
    return prompt[::SAMPLE_STRIDE]


def _remote_tree(ipc_name):
    with patch.object(
        prompt_cache_tree_client,
        "get_pd_master_unix_socket_address",
        return_value=get_abstract_unix_socket_address("prompt_cache_tree", ipc_name),
    ):
        return RemotePromptCacheTreeClient()


def test_local_client_owns_an_independent_tree(monkeypatch):
    monkeypatch.setattr(
        prompt_cache_tree_client,
        "get_env_start_args",
        lambda: Mock(httpserver_workers=1),
    )
    config = CacheAwareConfig()
    first = create_prompt_cache_tree_client(config)
    second = create_prompt_cache_tree_client(config)
    assert isinstance(first, LocalPromptCacheTreeClient)
    assert isinstance(second, LocalPromptCacheTreeClient)
    prompt = "shared prefix" * 200

    async def run():
        await first.insert_sampled(_key(prompt), "prefill", SAMPLE_STRIDE)
        match = await first.prefix_match_sampled(_key(prompt), len(prompt), SAMPLE_STRIDE)
        missing = await second.prefix_match_sampled(_key(prompt), len(prompt), SAMPLE_STRIDE)
        assert match.prefill_node == "prefill"
        assert missing.prefill_node is None

    asyncio.run(run())


def test_remote_client_uses_symmetric_sampled_operations(monkeypatch):
    monkeypatch.setattr(prompt_cache_tree_client, "unix_connect", Mock())
    tree = _remote_tree("test-prompt-cache")
    prompt = "0123456789abcdef" * 128
    result = PromptCacheMatchResult(None, 0, len(prompt), None)
    tree._prefix_match_sampled = Mock(return_value=result)
    tree._insert_sampled = Mock()

    async def run():
        assert await tree.prefix_match_sampled(_key(prompt), len(prompt), SAMPLE_STRIDE) is result
        await tree.insert_sampled(_key(prompt), "prefill", SAMPLE_STRIDE)

    asyncio.run(run())
    tree._prefix_match_sampled.assert_called_once_with(_key(prompt), len(prompt), SAMPLE_STRIDE)
    tree._insert_sampled.assert_called_once_with(_key(prompt), "prefill", SAMPLE_STRIDE)


def test_cancelled_tree_operation_waits_for_the_client_lock_and_still_executes(monkeypatch):
    monkeypatch.setattr(prompt_cache_tree_client, "unix_connect", Mock())
    tree = _remote_tree("test-prompt-cache-cancellation")
    tree._insert_sampled = Mock()

    async def run():
        await tree.async_lock.acquire()
        task = asyncio.create_task(tree.insert_sampled("key", "prefill", SAMPLE_STRIDE))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        tree.async_lock.release()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    tree._insert_sampled.assert_called_once_with("key", "prefill", SAMPLE_STRIDE)


def test_tree_rpc_failure_falls_back_gracefully_without_terminating_worker(monkeypatch):
    conn = Mock()
    monkeypatch.setattr(prompt_cache_tree_client, "unix_connect", Mock(return_value=conn))
    terminate = Mock()
    monkeypatch.setattr(os, "kill", terminate)
    warn = Mock()
    monkeypatch.setattr(prompt_cache_tree_client.logger, "warning", warn)
    tree = _remote_tree("test-prompt-cache-failure")
    tree._insert_sampled = Mock(side_effect=TimeoutError("result expired"))
    tree._prefix_match_sampled = Mock(side_effect=ConnectionError("connection lost"))

    async def run():
        assert await tree.insert_sampled("key", "prefill", SAMPLE_STRIDE) is None
        match = await tree.prefix_match_sampled("key", 4096, SAMPLE_STRIDE)
        assert match == PromptCacheMatchResult(
            prefill_node=None,
            matched_char_count=0,
            input_char_count=4096,
            last_insert_time=None,
        )

    asyncio.run(run())
    terminate.assert_not_called()
    conn.close.assert_called_once()
    assert tree.connection is None
    # Rate-limited warning: second failure within ERROR_LOG_INTERVAL_SECONDS is suppressed.
    assert warn.call_count == 1
    assert tree._suppressed_error_count == 1


def test_remote_client_reconnects_after_timeout_and_backoff_does_not_slide(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(prompt_cache_tree_client.time, "monotonic", lambda: now[0])
    conn1 = Mock()
    conn1.root.insert_sampled.side_effect = TimeoutError("result expired")
    conn2 = Mock()
    connect_calls = [0]

    def fake_connect(*args, **kwargs):
        connect_calls[0] += 1
        if connect_calls[0] == 1:
            return conn1
        if connect_calls[0] == 2:
            raise ConnectionRefusedError("server briefly down")
        return conn2

    monkeypatch.setattr(prompt_cache_tree_client, "unix_connect", fake_connect)
    tree = _remote_tree("test-prompt-cache-reconnect")

    async def run():
        # First failure on established connection resets socket without starting backoff.
        assert await tree.insert_sampled("k1", "prefill", SAMPLE_STRIDE) is None
        assert tree.connection is None
        assert connect_calls[0] == 1

        # Next call immediately tries to reconnect (call #2 fails -> starts 1s cooldown until t=101.0).
        assert await tree.insert_sampled("k2", "prefill", SAMPLE_STRIDE) is None
        assert connect_calls[0] == 2

        # Repeated calls during cooldown must NOT hammer unix_connect or slide the cooldown window.
        now[0] = 100.5
        assert await tree.insert_sampled("k3", "prefill", SAMPLE_STRIDE) is None
        now[0] = 100.9
        assert await tree.insert_sampled("k4", "prefill", SAMPLE_STRIDE) is None
        assert connect_calls[0] == 2

        # Once t >= 101.0, client reconnects cleanly and succeeds.
        now[0] = 101.05
        assert await tree.insert_sampled("k5", "prefill", SAMPLE_STRIDE) is None
        assert connect_calls[0] == 3
        assert tree.connection is conn2
        conn2.root.insert_sampled.assert_called_once_with("k5", "prefill", SAMPLE_STRIDE)

    asyncio.run(run())


def test_concurrent_timeout_reset_does_not_clobber_next_waiter_reconnect(monkeypatch):
    conn1 = Mock()
    started = threading.Event()
    release = threading.Event()

    def slow_timeout(*args, **kwargs):
        started.set()
        release.wait(timeout=5)
        raise TimeoutError("result expired")

    conn1.root.insert_sampled.side_effect = slow_timeout
    conn2 = Mock()
    connect_calls = [0]

    def fake_connect(*args, **kwargs):
        connect_calls[0] += 1
        return conn1 if connect_calls[0] == 1 else conn2

    monkeypatch.setattr(prompt_cache_tree_client, "unix_connect", fake_connect)
    tree = _remote_tree("test-prompt-cache-concurrent-reset")

    async def run():
        t1 = asyncio.create_task(tree.insert_sampled("k1", "p0", SAMPLE_STRIDE))
        while not started.is_set():
            await asyncio.sleep(0.001)
        # Queue t2 on async_lock while t1 is blocked in RPC.
        t2 = asyncio.create_task(tree.insert_sampled("k2", "p1", SAMPLE_STRIDE))
        await asyncio.sleep(0.01)
        release.set()
        await asyncio.gather(t1, t2)
        # t1 reset conn1 BEFORE releasing async_lock; t2 reconnected conn2 and t1 did NOT clobber it.
        conn1.close.assert_called_once()
        assert tree.connection is conn2
        conn2.root.insert_sampled.assert_called_once_with("k2", "p1", SAMPLE_STRIDE)

    asyncio.run(run())


def test_real_rpc_client_recovers_after_connection_drop(rpc_tree_cluster):
    _, clients = rpc_tree_cluster
    client = clients[0]
    prompt = "recover prefix " * 200

    async def run():
        await client.insert_sampled(_key(prompt), "prefill-1", SAMPLE_STRIDE)
        # Simulate broken/stale connection on worker side.
        client.connection.close()
        # First call after broken socket falls back gracefully instead of crashing.
        miss = await client.prefix_match_sampled(_key(prompt), len(prompt), SAMPLE_STRIDE)
        assert miss.prefill_node is None
        assert client.connection is None
        # Immediate next call reconnects to the live server and hits the shared tree.
        hit = await client.prefix_match_sampled(_key(prompt), len(prompt), SAMPLE_STRIDE)
        assert hit.prefill_node == "prefill-1"
        assert hit.matched_char_count > len(prompt) // 2

    asyncio.run(run())


def test_bounded_incremental_eviction_drains_across_inserts():
    tree = PromptCacheTree(sample_stride=1, max_node_count=10, evict_node_batch=6, max_evict_per_insert=3)
    # Insert 12 unique single-char keys -> exceeds max_node_count=10, target=4.
    for i in range(11):
        tree.insert_sampled(chr(65 + i), "p0", sample_stride=1)
    # Crossing 10->11 triggered bounded eviction of at most 3 nodes: 11 - 3 = 8 (still draining toward 4).
    assert tree._node_count == 8
    assert tree._pending_evict_target == 4

    # Subsequent inserts add 1 node and evict 3 (net -2 per insert) until reaching target=4.
    tree.insert_sampled(chr(65 + 11), "p0", sample_stride=1)
    assert tree._node_count == 6
    tree.insert_sampled(chr(65 + 12), "p0", sample_stride=1)
    assert tree._node_count == 4
    assert tree._pending_evict_target is None


def test_eviction_and_clear_reclaim_nodes_via_refcount_with_gc_disabled():
    gc_was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        tree = PromptCacheTree(sample_stride=1, max_node_count=200, evict_node_batch=50, max_evict_per_insert=64)
        # Warm up steady state.
        for i in range(50):
            tree.insert_sampled(f"{i:04d}" + "a" * 16, "p0", sample_stride=1)
        tracemalloc.start()
        try:
            base_cur, _ = tracemalloc.get_traced_memory()
            for i in range(50, 550):
                tree.insert_sampled(f"{i:04d}" + "a" * 16, "p0", sample_stride=1)
            after_cur, _ = tracemalloc.get_traced_memory()
            # 500 inserts (~10,000 evicted nodes) with GC disabled must stay bounded (no cyclic leak).
            assert after_cur - base_cur < 256 * 1024
            # Verify evicted node parent links are broken and clear() releases memory without GC.
            old_root = tree.root
            some_child = next(iter(old_root.children.values()))
            tree.clear()
            assert tree._node_count == 0
            assert some_child.parent is None
            assert not old_root.children
        finally:
            tracemalloc.stop()
    finally:
        if gc_was_enabled:
            gc.enable()


def test_tree_state_does_not_create_node_statistics():
    tree_state = PromptCacheTreeState()
    stats_state = PDNodeStatsState()
    prompt = "prefix" * 200
    tree_state.insert_sampled(_key(prompt), "prefill", SAMPLE_STRIDE)
    match = tree_state.prefix_match_sampled(_key(prompt), len(prompt), SAMPLE_STRIDE)
    assert match[0] == "prefill"
    assert not stats_state.stats


@pytest.fixture
def rpc_tree_cluster():
    state = PromptCacheTreeState()
    ipc_name = uuid.uuid4().hex
    server = ThreadedServer(
        state,
        socket_path=get_abstract_unix_socket_address("prompt_cache_tree", ipc_name),
        protocol_config={"allow_pickle": True},
    )
    thread = threading.Thread(target=server.start, daemon=True)
    thread.start()
    clients = [_remote_tree(ipc_name) for _ in range(4)]
    try:
        yield state, clients
    finally:
        for client in clients:
            connection = client.connection
            if connection is not None:
                connection.close()
        server.close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_real_rpc_clients_share_prompt_cache(rpc_tree_cluster):
    _, clients = rpc_tree_cluster
    prompt = "shared prefix" * 200

    async def run():
        await clients[0].insert_sampled(_key(prompt), "prefill", SAMPLE_STRIDE)
        match = await clients[1].prefix_match_sampled(_key(prompt), len(prompt), SAMPLE_STRIDE)
        assert match.prefill_node == "prefill"
        assert match.matched_char_count > len(prompt) // 2
        transport = clients[0].connection._channel.stream.sock
        assert transport.family == socket.AF_UNIX

    asyncio.run(run())


def test_concurrent_prompts_remain_separate(rpc_tree_cluster):
    _, clients = rpc_tree_cluster
    prompts = ["a" * 2048, "b" * 2048]

    async def run():
        await asyncio.gather(
            *(
                clients[index].insert_sampled(_key(prompt), f"prefill-{index}", SAMPLE_STRIDE)
                for index, prompt in enumerate(prompts)
            )
        )
        matches = await asyncio.gather(
            *(
                clients[index + 2].prefix_match_sampled(_key(prompt), len(prompt), SAMPLE_STRIDE)
                for index, prompt in enumerate(prompts)
            )
        )
        assert [match.prefill_node for match in matches] == [
            "prefill-0",
            "prefill-1",
        ]

    asyncio.run(run())


def test_tree_and_statistics_servers_use_independent_sockets_and_state():
    ipc_name = uuid.uuid4().hex
    tree_address = get_abstract_unix_socket_address("prompt_cache_tree", ipc_name)
    stats_address = get_abstract_unix_socket_address("pd_node_stats", ipc_name)
    tree_state, stats_state = PromptCacheTreeState(), PDNodeStatsState()
    tree_server = ThreadedServer(
        tree_state,
        socket_path=tree_address,
        protocol_config={"allow_pickle": True},
    )
    stats_server = ThreadedServer(
        stats_state,
        socket_path=stats_address,
        protocol_config={"allow_pickle": True},
    )
    tree_thread = threading.Thread(target=tree_server.start, daemon=True)
    stats_thread = threading.Thread(target=stats_server.start, daemon=True)
    tree_thread.start()
    stats_thread.start()
    tree = _remote_tree(ipc_name)
    try:
        prompt = "prefix" * 200
        asyncio.run(tree.insert_sampled(_key(prompt), "prefill", SAMPLE_STRIDE))
        assert not stats_state.stats
        tree_server.close()
        tree_thread.join(timeout=5)
        assert not tree_thread.is_alive()
        assert stats_thread.is_alive()
        assert stats_state.get_dispatched_info(("prefill",)) == ((0, 0),)
    finally:
        if tree.connection is not None:
            tree.connection.close()
        tree_server.close()
        stats_server.close()
        tree_thread.join(timeout=5)
        stats_thread.join(timeout=5)


def test_remote_client_micro_batches_concurrent_reads_and_isolates_cancellations(rpc_tree_cluster):
    _, clients = rpc_tree_cluster
    client = clients[0]
    prompts = [f"{chr(65 + i)}" + ("x" * 2048) for i in range(12)]

    async def run():
        for i, p in enumerate(prompts):
            await client.insert_sampled(_key(p), f"prefill-{i % 3}", SAMPLE_STRIDE)

        batch_sizes = []
        orig_batch = client._prefix_match_sampled_batch

        def spy_batch(items):
            batch_sizes.append(len(items))
            return orig_batch(items)

        client._prefix_match_sampled_batch = spy_batch
        # Fire 12 concurrent reads; the first batch coalesces concurrent waiters into >1 item per RPC.
        results = await asyncio.gather(
            *(client.prefix_match_sampled(_key(p), len(p), SAMPLE_STRIDE) for p in prompts)
        )
        assert [r.prefill_node for r in results] == [f"prefill-{i % 3}" for i in range(12)]
        assert sum(batch_sizes) == 12
        assert max(batch_sizes) > 1

        # Cancelling one waiter while others are queued must not break siblings or drop connection.
        await client.async_lock.acquire()
        t_cancel = asyncio.create_task(client.prefix_match_sampled(_key(prompts[0]), len(prompts[0]), SAMPLE_STRIDE))
        t_keep = asyncio.create_task(client.prefix_match_sampled(_key(prompts[1]), len(prompts[1]), SAMPLE_STRIDE))
        await asyncio.sleep(0)
        t_cancel.cancel()
        await asyncio.sleep(0)
        client.async_lock.release()
        with pytest.raises(asyncio.CancelledError):
            await t_cancel
        kept = await t_keep
        assert kept.prefill_node == "prefill-1"
        assert client.connection is not None

        # Legacy server fallback: when _prefix_match_batch_rpc is None, concurrent reads still succeed.
        client._prefix_match_batch_rpc = None
        fallback_results = await asyncio.gather(
            *(client.prefix_match_sampled(_key(p), len(p), SAMPLE_STRIDE) for p in prompts[:4])
        )
        assert [r.prefill_node for r in fallback_results] == [f"prefill-{i % 3}" for i in range(4)]

    asyncio.run(run())


def test_remote_client_batched_read_recovers_after_connection_drop(rpc_tree_cluster):
    _, clients = rpc_tree_cluster
    client = clients[0]
    p0 = "drop-batch-0-" + ("y" * 2048)
    p1 = "drop-batch-1-" + ("z" * 2048)

    async def run():
        await client.insert_sampled(_key(p0), "prefill-0", SAMPLE_STRIDE)
        await client.insert_sampled(_key(p1), "prefill-1", SAMPLE_STRIDE)
        client.connection.close()
        misses = await asyncio.gather(
            client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE),
            client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE),
        )
        assert [m.prefill_node for m in misses] == [None, None]
        assert client.connection is None
        hits = await asyncio.gather(
            client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE),
            client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE),
        )
        assert [h.prefill_node for h in hits] == ["prefill-0", "prefill-1"]

    asyncio.run(run())


def test_remote_client_batch_flusher_cancellation_settles_all_waiters(rpc_tree_cluster):
    _, clients = rpc_tree_cluster
    client = clients[0]
    p0 = "cancel-flush-0-" + ("a" * 2048)
    p1 = "cancel-flush-1-" + ("b" * 2048)

    async def run():
        await client.insert_sampled(_key(p0), "prefill-0", SAMPLE_STRIDE)
        await client.insert_sampled(_key(p1), "prefill-1", SAMPLE_STRIDE)

        # Case A: Cancel flusher before its first coroutine step executes (done_callback cleanup).
        await client.async_lock.acquire()
        t0 = asyncio.create_task(client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE))
        t1 = asyncio.create_task(client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE))
        await asyncio.sleep(0)
        loop = asyncio.get_running_loop()
        state = client._read_batch_states[loop]
        flushers = [
            t for t in asyncio.all_tasks() if getattr(t.get_coro(), "__name__", None) == "_flush_read_batch_loop"
        ]
        assert len(flushers) == 1
        flushers[0].cancel()
        await asyncio.sleep(0)
        client.async_lock.release()

        for task in (t0, t1):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2.0)
        assert not state.pending
        assert state.flusher_task is None

        # Case B: Cancel flusher while suspended mid-batch on async_lock (in-flight batch_futs + queued).
        await client.async_lock.acquire()
        t2 = asyncio.create_task(client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE))
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # Let flusher pop t2 and block on async_lock.
        t3 = asyncio.create_task(client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE))
        await asyncio.sleep(0)  # Queue t3 behind the blocked flusher.
        flushers = [
            t
            for t in asyncio.all_tasks()
            if not t.done() and getattr(t.get_coro(), "__name__", None) == "_flush_read_batch_loop"
        ]
        assert len(flushers) == 1
        flushers[0].cancel()
        await asyncio.sleep(0)
        client.async_lock.release()

        for task in (t2, t3):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2.0)
        assert not state.pending
        assert state.flusher_task is None

        # Case C: Old flusher cancelled, new request immediately enqueued before done_callback runs
        # must NOT be cancelled by the old flusher's done_callback.
        await client.async_lock.acquire()
        old_req = asyncio.create_task(client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE))
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # Old flusher is blocked on async_lock.
        old_flusher = state.flusher_task
        assert old_flusher is not None
        old_flusher.cancel()
        new_req = asyncio.create_task(client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        client.async_lock.release()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(old_req, timeout=2.0)
        new_res = await asyncio.wait_for(new_req, timeout=2.0)
        assert new_res.prefill_node == "prefill-1"
        assert not state.pending
        assert state.flusher_task is None
        remaining_flushers = [
            t
            for t in asyncio.all_tasks()
            if not t.done() and getattr(t.get_coro(), "__name__", None) == "_flush_read_batch_loop"
        ]
        assert not remaining_flushers

        # Subsequent call recovers cleanly and creates a fresh flusher.
        after = await client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE)
        assert after.prefill_node == "prefill-0"

    asyncio.run(run())


def test_remote_client_batch_cardinality_mismatch_resets_connection(rpc_tree_cluster):
    _, clients = rpc_tree_cluster
    client = clients[0]
    p0 = "short-reply-0-" + ("m" * 2048)
    p1 = "short-reply-1-" + ("n" * 2048)

    async def run():
        await client.insert_sampled(_key(p0), "prefill-0", SAMPLE_STRIDE)
        await client.insert_sampled(_key(p1), "prefill-1", SAMPLE_STRIDE)
        # Ensure read connection is established, then simulate a malformed short batch reply.
        hit = await client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE)
        assert hit.prefill_node == "prefill-0"
        assert client.connection is not None

        client._prefix_match_batch_rpc = lambda items: ((0, 0, None, (), None),)
        r0, r1 = await asyncio.gather(
            client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE),
            client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE),
        )
        assert r0.prefill_node is None and r1.prefill_node is None
        assert client.connection is None

        # Next call reconnects cleanly to the real server and succeeds.
        rec = await client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE)
        assert rec.prefill_node == "prefill-1"

    asyncio.run(run())


def test_remote_client_legacy_server_independent_delivery_on_partial_failure(rpc_tree_cluster):
    _, clients = rpc_tree_cluster
    client = clients[0]
    p0 = "legacy-0-" + ("q" * 2048)
    p1 = "legacy-1-" + ("r" * 2048)

    async def run():
        await client.insert_sampled(_key(p0), "prefill-0", SAMPLE_STRIDE)
        await client.insert_sampled(_key(p1), "prefill-1", SAMPLE_STRIDE)
        first = await client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE)
        assert first.prefill_node == "prefill-0"

        # Simulate legacy server without batch endpoint (keep _prefix_match_sampled unpatched so
        # the self._prefix_match_batch_rpc is None guard itself routes through _run_rpc).
        assert "_prefix_match_sampled" not in client.__dict__
        client._prefix_match_batch_rpc = None
        orig_rpc = client._prefix_match_rpc
        calls = {"n": 0}

        def flaky_rpc(key, prompt_len, sample_stride):
            calls["n"] += 1
            if calls["n"] == 2:
                raise EOFError("simulated disconnect on second legacy read")
            return orig_rpc(key, prompt_len, sample_stride)

        client._prefix_match_rpc = flaky_rpc
        r0, r1 = await asyncio.gather(
            client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE),
            client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE),
        )
        assert r0.prefill_node == "prefill-0"
        assert r1.prefill_node is None

        # Also verify disconnected cold reconnect into a legacy server (two reads enter batch path
        # before connection is known to be legacy; first hit must still be delivered if second fails).
        with client.lock:
            client._reset_connection_locked()
        assert client.connection is None
        orig_ensure = client._ensure_connected_locked
        calls_cold = {"n": 0}

        def legacy_ensure():
            orig_ensure()
            client._prefix_match_batch_rpc = None
            real_rpc = client._prefix_match_rpc

            def flaky_cold_rpc(key, prompt_len, sample_stride):
                calls_cold["n"] += 1
                if calls_cold["n"] == 2:
                    raise EOFError("simulated disconnect during legacy batch fallback")
                return real_rpc(key, prompt_len, sample_stride)

            client._prefix_match_rpc = flaky_cold_rpc

        client._ensure_connected_locked = legacy_ensure
        c0, c1 = await asyncio.gather(
            client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE),
            client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE),
        )
        assert c0.prefill_node == "prefill-0"
        assert c1.prefill_node is None
        assert client.connection is None

    asyncio.run(run())


def test_remote_client_batch_backlog_larger_than_max_batch_with_cancellations(rpc_tree_cluster):
    _, clients = rpc_tree_cluster
    client = clients[0]
    prompts = [f"{chr(65 + i)}" + ("w" * 2048) for i in range(10)]

    async def run():
        for i, p in enumerate(prompts):
            await client.insert_sampled(_key(p), f"prefill-{i % 2}", SAMPLE_STRIDE)

        client._read_batch_size = 4
        batch_sizes = []
        orig_batch = client._prefix_match_sampled_batch

        def spy_batch(items):
            batch_sizes.append(len(items))
            return orig_batch(items)

        client._prefix_match_sampled_batch = spy_batch
        await client.async_lock.acquire()
        tasks = [
            asyncio.create_task(client.prefix_match_sampled(_key(p), len(p), SAMPLE_STRIDE))
            for p in prompts
        ]
        await asyncio.sleep(0)
        tasks[2].cancel()
        tasks[7].cancel()
        await asyncio.sleep(0)
        client.async_lock.release()

        for idx in (2, 7):
            with pytest.raises(asyncio.CancelledError):
                await tasks[idx]
        kept = [await tasks[i] for i in range(len(prompts)) if i not in (2, 7)]
        expected = [f"prefill-{i % 2}" for i in range(len(prompts)) if i not in (2, 7)]
        assert [r.prefill_node for r in kept] == expected
        assert sum(batch_sizes) == 8
        assert max(batch_sizes) <= 4
        assert len(batch_sizes) >= 2

    asyncio.run(run())


def test_remote_client_batch_isolates_malformed_item_and_releases_lock_per_item(rpc_tree_cluster):
    state, clients = rpc_tree_cluster
    client = clients[0]
    p0 = "A" + ("k" * 2048)
    p1 = "B" + ("k" * 2048)

    async def run():
        await client.insert_sampled(_key(p0), "prefill-0", SAMPLE_STRIDE)
        await client.insert_sampled(_key(p1), "prefill-1", SAMPLE_STRIDE)
        # Establish read connection first so we can verify it is NOT dropped on a malformed batch peer.
        warm = await client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE)
        assert warm.prefill_node == "prefill-0"
        conn_before = client.connection
        assert conn_before is not None

        # Wrap tree._lock to verify prefix_match_sampled_batch never holds tree._lock across items
        # (depth must be 0 when entering each tree.prefix_match_sampled call).
        class TrackingLock:
            def __init__(self, inner):
                self._inner = inner
                self.depth = 0

            def __enter__(self):
                self._inner.acquire()
                self.depth += 1
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                self.depth -= 1
                self._inner.release()

        orig_lock = state.prompt_cache_tree._lock
        tracking_lock = TrackingLock(orig_lock)
        lock_acquires = {"count": 0}
        orig_tree_match = state.prompt_cache_tree.prefix_match_sampled

        def spy_match(key, input_char_count, sample_stride):
            assert tracking_lock.depth == 0
            lock_acquires["count"] += 1
            return orig_tree_match(key, input_char_count, sample_stride)

        state.prompt_cache_tree._lock = tracking_lock
        state.prompt_cache_tree.prefix_match_sampled = spy_match
        try:
            r0, r_bad_stride, r_bad_key, r1 = await asyncio.gather(
                client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE),
                client.prefix_match_sampled(_key(p0), len(p0), SAMPLE_STRIDE + 1),  # mismatched stride -> AssertionError
                client.prefix_match_sampled(None, len(p0), SAMPLE_STRIDE),  # bad key type -> TypeError
                client.prefix_match_sampled(_key(p1), len(p1), SAMPLE_STRIDE),
            )
        finally:
            state.prompt_cache_tree.prefix_match_sampled = orig_tree_match
            state.prompt_cache_tree._lock = orig_lock

        assert r0.prefill_node == "prefill-0"
        assert r_bad_stride.prefill_node is None
        assert r_bad_stride.input_char_count == len(p0)
        assert r_bad_key.prefill_node is None
        assert r_bad_key.input_char_count == len(p0)
        assert r1.prefill_node == "prefill-1"
        assert client.connection is conn_before
        assert lock_acquires["count"] == 4

    asyncio.run(run())
