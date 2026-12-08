import asyncio
import time
import unittest
from types import SimpleNamespace

from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import (
    CacheAwareConfig,
    CacheAwarePolicy,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_selector import LoadBalancedCacheAwareSelector
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import PromptCacheMatchResult
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_server import (
    DEFAULT_MAX_EVICT_PER_INSERT,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.tiered_dualpath import (
    LengthTieredCacheAwareConfig,
    LengthTieredCacheAwarePolicy,
    TieredDualPathSelector,
)


class _FakeStats:
    async def update_dispatched_info(self, p_nodes=None):
        return None


class _FakeNode:
    def __init__(self, key: str, node_id: int):
        self.connection_key = key
        self.client_ip_port = key
        self.node_id = node_id
        self.dispatched_req_num = 0
        self.dispatched_prompt_chars = 0
        self.dispatched_long_req_num = 0
        self.run_status = SimpleNamespace(
            total_token_usage_rate=0.1,
            running_req_num=0,
            available_kv_tokens=100000,
        )


class TestPDSelectionLockConcurrency(unittest.TestCase):
    def test_prefetch_runs_concurrently_outside_selection_lock(self):
        in_flight = 0
        max_in_flight = 0
        rpc_calls = 0
        lock_held_during_rpc = False

        class _SlowFakeTree:
            async def prefix_match_sampled(self, sampled_text, total_len, stride):
                nonlocal in_flight, max_in_flight, rpc_calls, lock_held_during_rpc
                rpc_calls += 1
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                if selector.selection_lock.locked():
                    lock_held_during_rpc = True
                await asyncio.sleep(0.04)
                in_flight -= 1
                return PromptCacheMatchResult(
                    prefill_node="10.120.0.20:8129",
                    matched_char_count=total_len,
                    input_char_count=total_len,
                    last_insert_time=100.0,
                )

        p0 = _FakeNode("10.120.0.20:8129", 1)
        p1 = _FakeNode("10.120.0.28:8129", 2)
        d0 = _FakeNode("10.120.0.33:8129", 3)

        selector = object.__new__(TieredDualPathSelector)
        selector.selection_lock = asyncio.Lock()
        selector.pd_node_stats = _FakeStats()
        selector.prefill_nodes = [p0, p1]
        selector.decode_nodes = [d0]
        selector.policy = LengthTieredCacheAwarePolicy(
            prompt_cache_tree=_SlowFakeTree(),
            config=LengthTieredCacheAwareConfig(),
        )
        selector.decode_balancer = SimpleNamespace(select_decode_node=lambda nodes, req_kv_tokens: nodes[0])

        async def _select_one(prompt_text: str):
            prefetched = await selector.prefetch_prompt_cache(prompt_text)
            async with selector.selection_lock:
                return await selector.select_p_d_node(
                    prompt_text,
                    sampling_params=None,
                    multimodal_params=None,
                    input_token_num=100,
                    prefetched_cache=prefetched,
                )

        async def _run_batch():
            t0 = time.perf_counter()
            results = await asyncio.gather(*[_select_one(f"hello prompt {i} " * 20) for i in range(4)])
            return results, (time.perf_counter() - t0) * 1000.0

        results, elapsed_ms = asyncio.run(_run_batch())
        self.assertEqual(len(results), 4)
        self.assertEqual(rpc_calls, 4, "prefix_match_sampled must not be called twice when prefetched")
        self.assertGreaterEqual(max_in_flight, 4, "concurrent prefetches must overlap outside selection_lock")
        self.assertFalse(lock_held_during_rpc, "selection_lock must not be held during prefix_match_sampled")
        self.assertLess(elapsed_ms, 130.0, f"expected parallel prefetch (<130ms), got {elapsed_ms:.1f}ms")
        for p_node, d_node, extra in results:
            self.assertIs(p_node, p0)
            self.assertIs(d_node, d0)
            self.assertGreaterEqual(extra.cache_rpc_ms, 30.0)

    def test_load_balanced_cache_aware_selector_uses_prefetched_cache(self):
        rpc_calls = 0

        class _FakeTree:
            async def prefix_match_sampled(self, sampled_text, total_len, stride):
                nonlocal rpc_calls
                rpc_calls += 1
                return PromptCacheMatchResult(
                    prefill_node="10.120.0.20:8129",
                    matched_char_count=total_len,
                    input_char_count=total_len,
                    last_insert_time=200.0,
                )

        p0 = _FakeNode("10.120.0.20:8129", 1)
        d0 = _FakeNode("10.120.0.33:8129", 3)

        selector = object.__new__(LoadBalancedCacheAwareSelector)
        selector.selection_lock = asyncio.Lock()
        selector.pd_node_stats = _FakeStats()
        selector.prefill_nodes = [p0]
        selector.decode_nodes = [d0]
        selector.decode_balancer = None
        selector.policy = CacheAwarePolicy(prompt_cache_tree=_FakeTree(), config=CacheAwareConfig())

        async def _run():
            prefetched = await selector.prefetch_prompt_cache("hello world " * 20)
            async with selector.selection_lock:
                return await selector.select_p_d_node(
                    "hello world " * 20,
                    sampling_params=None,
                    multimodal_params=None,
                    prefetched_cache=prefetched,
                )

        p_node, d_node, extra = asyncio.run(_run())
        self.assertIs(p_node, p0)
        self.assertIs(d_node, d0)
        self.assertEqual(rpc_calls, 1)
        self.assertAlmostEqual(extra.estimated_cache_hit_rate, 1.0)

    def test_default_max_evict_per_insert_bounded(self):
        self.assertEqual(DEFAULT_MAX_EVICT_PER_INSERT, 256)

    def test_remote_cache_tree_client_reads_do_not_block_behind_writes(self):
        import threading
        from unittest.mock import patch
        from lightllm.server.httpserver_for_pd_master.pd_selector import prompt_cache_tree_client

        write_started = threading.Event()
        release_write = threading.Event()
        read_completed_while_write_blocked = False

        class _FakeConn:
            def __init__(self, idx: int):
                self.idx = idx
                self.closed = False
                self.root = self

            def prefix_match_sampled(self, key, input_char_count, sample_stride):
                return ("10.120.0.20:8129", input_char_count, input_char_count, 123.0)

            def insert_sampled(self, key, prefill_node, sample_stride):
                write_started.set()
                release_write.wait(timeout=2.0)

            def reserve_sampled(self, key, prefill_node, sample_stride, ttl_s):
                return 123.0

            def cancel_inflight_sampled(self, key, prefill_node, sample_stride, reserve_ts):
                return 1

            def close(self):
                self.closed = True

        conns = []

        def _fake_connect(socket_path, config=None):
            c = _FakeConn(len(conns))
            conns.append(c)
            return c

        with patch.object(prompt_cache_tree_client, "get_pd_master_unix_socket_address", return_value="/tmp/fake.sock"), patch.object(
            prompt_cache_tree_client, "unix_connect", side_effect=_fake_connect
        ), patch.object(prompt_cache_tree_client, "obtain", side_effect=lambda x: x):
            client = prompt_cache_tree_client.RemotePromptCacheTreeClient()
            self.assertEqual(len(conns), 1, "read channel connects in __init__; write channel connects lazily")

            async def _run():
                nonlocal read_completed_while_write_blocked
                write_task = asyncio.create_task(client.insert_sampled("abc", "10.120.0.20:8129", 16))
                await asyncio.to_thread(write_started.wait, 1.0)
                self.assertTrue(write_started.is_set())
                res = await client.prefix_match_sampled("abc", 48, 16)
                self.assertEqual(res.prefill_node, "10.120.0.20:8129")
                self.assertFalse(write_task.done(), "read must finish while write is still blocked")
                read_completed_while_write_blocked = True
                release_write.set()
                await write_task

            asyncio.run(_run())
            self.assertTrue(read_completed_while_write_blocked)
            self.assertEqual(len(conns), 2, "separate read and write RPyC connections must be used")
            self.assertIs(client.connection, conns[0])
            self.assertIs(client._write_connection, conns[1])


if __name__ == "__main__":
    unittest.main()
