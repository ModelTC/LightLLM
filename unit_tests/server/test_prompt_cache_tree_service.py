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
