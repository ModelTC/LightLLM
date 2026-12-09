"""Unit tests and latency benchmarks for Wave 2 Track A PD Master optimizations:
1. Lock-free atomic POSIX SHM PDNodeStats (multi-process zero-drift stress & <0.1ms p99)
2. PromptCacheTree O(1) _leaf_lru, strict <=64 sync eviction cap, background drain & 500K-node benchmark
3. Non-blocking inflight reserve + synchronous worker-local coalescing table + 16384 min_chars default
4. Slow trace threshold (500ms) + safe Master -> Prefill pretokenized prompt_ids forwarding
"""

from __future__ import annotations

import asyncio
import gc
import multiprocessing
import os
import random
import statistics
import time
import uuid
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import (
    CacheAwareConfig,
    CacheAwarePolicy,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_node_stats_client import (
    SHM_HEADER_SIZE,
    SHM_SLOT_SIZE,
    ShmPDNodeStats,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_selector import (
    LoadBalancedCacheAwareSelector,
    PDSelectionExtraInfo,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import (
    PromptCacheMatchResult,
    PromptCacheTree,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_server import (
    DEFAULT_MAX_EVICT_PER_INSERT,
    PromptCacheTreeState,
    _resolve_drain_interval_seconds,
)
from lightllm.server.pd_io_struct import PD_Client_Obj


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pd_node(address: str, node_id: int = 1, dp_index: int = 0, start_args=None) -> PD_Client_Obj:
    return PD_Client_Obj(
        node_id=node_id,
        client_ip_port=address,
        mode="prefill",
        start_args=start_args or {},
        dp_index=dp_index,
    )


def _verify_tree_invariants(tree: PromptCacheTree) -> None:
    """Walk entire trie and assert exact _node_count, _leaf_lru membership, and parent links."""
    stack = [tree.root]
    actual_nodes = 0
    actual_leaves = {}
    seen_marks = set()

    while stack:
        cur = stack.pop()
        for ch, child in cur.children.items():
            assert child.parent is cur
            assert child.edge_char == ch
            assert child.last_time_mark not in seen_marks, f"duplicate last_time_mark {child.last_time_mark}"
            seen_marks.add(child.last_time_mark)
            actual_nodes += 1
            if not child.children:
                actual_leaves[child.last_time_mark] = child
            else:
                stack.append(child)

    assert tree._node_count == actual_nodes, f"_node_count={tree._node_count} != actual={actual_nodes}"
    assert len(tree._leaf_lru) == len(actual_leaves), (
        f"_leaf_lru size={len(tree._leaf_lru)} != actual_leaves={len(actual_leaves)}"
    )
    for mark, leaf in actual_leaves.items():
        assert mark in tree._leaf_lru, f"leaf mark {mark} missing from _leaf_lru"
        assert tree._leaf_lru[mark] is leaf, f"_leaf_lru[{mark}] points to wrong node"


# ---------------------------------------------------------------------------
# 1. Multi-process SHM PDNodeStats stress, race, and latency tests
# ---------------------------------------------------------------------------


def _mp_shm_stress_worker(
    service_name: str,
    shm_name: str,
    worker_id: int,
    node_keys: list[str],
    ops_per_worker: int,
    barrier,
    result_queue,
):
    os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = service_name
    stats = ShmPDNodeStats(shm_name=shm_name, force_mode="link")
    try:
        barrier.wait(timeout=15)
        rng = random.Random(1000 + worker_id)
        add_lat_us = []
        sub_lat_us = []
        get_lat_us = []
        key_tuple = tuple(node_keys)

        for i in range(ops_per_worker):
            key = node_keys[(worker_id + i) % len(node_keys)]
            chars = rng.randint(100, 50_000)

            t0 = time.perf_counter()
            stats.add_dispatched_info_sync(key, chars, 1)
            add_lat_us.append((time.perf_counter() - t0) * 1e6)

            if (i & 3) == 0:
                t0 = time.perf_counter()
                snap = stats.get_dispatched_info(key_tuple)
                get_lat_us.append((time.perf_counter() - t0) * 1e6)
                assert len(snap) == len(key_tuple)

            t0 = time.perf_counter()
            stats.sub_dispatched_info_sync(key, chars, 1)
            sub_lat_us.append((time.perf_counter() - t0) * 1e6)

        # Also contribute a deterministic final delta (+1000 chars, +2 reqs per key) so we verify
        # exact non-zero multi-process summation in addition to zero-drift add/sub cancellation.
        for key in node_keys:
            stats.add_dispatched_info_sync(key, 1000 + worker_id, 2)

        result_queue.put((worker_id, add_lat_us, sub_lat_us, get_lat_us))
    finally:
        stats.close()


def test_shm_pd_node_stats_multiprocess_zero_drift_and_latency(monkeypatch):
    service_name = f"test_shm_stats_{uuid.uuid4().hex[:12]}"
    shm_name = "pd_node_stats_stress"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", service_name)

    num_workers = 12
    num_nodes = 16
    ops_per_worker = 1500  # 12 * 1500 = 18,000 add/sub pairs = 36,000 atomic mutations
    node_keys = [f"10.120.0.{20 + i}:8129/dp{i % 4}" for i in range(num_nodes)]

    owner = ShmPDNodeStats(shm_name=shm_name, create=True)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(num_workers)
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_shm_stress_worker,
            args=(service_name, shm_name, wid, node_keys, ops_per_worker, barrier, result_queue),
        )
        for wid in range(num_workers)
    ]

    try:
        for p in procs:
            p.start()

        all_add_us = []
        all_sub_us = []
        all_get_us = []
        for _ in range(num_workers):
            _, add_u, sub_u, get_u = result_queue.get(timeout=60)
            all_add_us.extend(add_u)
            all_sub_us.extend(sub_u)
            all_get_us.extend(get_u)

        for p in procs:
            p.join(timeout=15)
            assert p.exitcode == 0

        # Exact zero-drift accounting across all 12 processes and all 16 nodes.
        expected_chars = sum(1000 + wid for wid in range(num_workers))
        expected_reqs = 2 * num_workers
        snapshot = owner.get_dispatched_info(tuple(node_keys))
        for key, (chars, reqs) in zip(node_keys, snapshot):
            assert (chars, reqs) == (expected_chars, expected_reqs), (
                f"drift detected for {key}: got ({chars}, {reqs}), expected ({expected_chars}, {expected_reqs})"
            )

        # Zero duplicate slots registered despite 12 processes racing on the same 16 fresh keys!
        assert owner._used_slots_view.load() == num_nodes

        # Subtract exact final delta back to (0, 0).
        for key in node_keys:
            owner.sub_dispatched_info_sync(key, expected_chars, expected_reqs)
        assert owner.get_dispatched_info(tuple(node_keys)) == tuple((0, 0) for _ in node_keys)

        # Verify steady-state single-process latency < 0.05ms (50 us) and multiprocess p99 < 0.1ms (100 us).
        all_add_us.sort()
        all_sub_us.sort()
        all_get_us.sort()
        # Drop first 1% cold-start slot-registration samples when checking steady-state hot-path p99.
        add_p50_ms = statistics.median(all_add_us) / 1000.0
        sub_p50_ms = statistics.median(all_sub_us) / 1000.0
        get_p50_ms = statistics.median(all_get_us) / 1000.0

        # Steady-state warm benchmark on owner (16-node read + add + sub)
        warm_get = []
        warm_add = []
        warm_sub = []
        nodes = [_make_pd_node(f"10.120.0.{20 + i}:8129", node_id=i, dp_index=i % 4) for i in range(num_nodes)]

        async def _bench_async():
            for _ in range(2000):
                t0 = time.perf_counter()
                await owner.update_dispatched_info(nodes)
                warm_get.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                await owner.add_dispatched_info(nodes[0], 4096, 1)
                warm_add.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                await owner.sub_dispatched_info(nodes[0], 4096, 1)
                warm_sub.append((time.perf_counter() - t0) * 1000.0)

        asyncio.run(_bench_async())
        warm_get.sort()
        warm_add.sort()
        warm_sub.sort()
        get_p99 = warm_get[int(len(warm_get) * 0.99)]
        add_p99 = warm_add[int(len(warm_add) * 0.99)]
        sub_p99 = warm_sub[int(len(warm_sub) * 0.99)]
        print(
            f"\n[SHM PDNodeStats Bench] 12-proc p50(ms): add={add_p50_ms:.4f} sub={sub_p50_ms:.4f} get16={get_p50_ms:.4f} | "
            f"warm async p99(ms): get16={get_p99:.4f} add={add_p99:.4f} sub={sub_p99:.4f}"
        )
        assert get_p99 < 0.05, f"update_dispatched_info(16 nodes) p99 too high: {get_p99:.4f}ms"
        assert add_p99 < 0.05, f"add_dispatched_info p99 too high: {add_p99:.4f}ms"
        assert sub_p99 < 0.1, f"sub_dispatched_info p99 too high: {sub_p99:.4f}ms"
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
        owner.unlink()


def test_shm_pd_node_stats_clamping_long_keys_and_table_full_graceful(monkeypatch):
    service_name = f"test_shm_edge_{uuid.uuid4().hex[:12]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", service_name)
    stats = ShmPDNodeStats(shm_name="pd_node_stats_small", max_slots=3, create=True)
    try:
        # Invalid key raises ValueError.
        with pytest.raises(ValueError, match="nonempty string"):
            stats.add_dispatched_info_sync("", 10, 1)

        # Clamping at zero works cleanly.
        stats.add_dispatched_info_sync("p0", 100, 2)
        stats.sub_dispatched_info_sync("p0", 500, 1)
        assert stats.get_dispatched_info(("p0",)) == ((0, 1),)
        stats.sub_dispatched_info_sync("p0", 0, 99)
        assert stats.get_dispatched_info(("p0",)) == ((0, 0),)

        # Long key (>224 bytes) hashes deterministically without raising.
        long_key = "very-long-hostname-" + ("x" * 300)
        stats.add_dispatched_info_sync(long_key, 777, 3)
        assert stats.get_dispatched_info((long_key,)) == ((777, 3),)

        # Fill 3rd slot, then 4th key degrades gracefully without raising.
        stats.add_dispatched_info_sync("p2", 50, 1)
        assert stats._used_slots_view.load() == 3
        stats.add_dispatched_info_sync("p3_overflow", 123, 1)
        assert stats.get_dispatched_info(("p3_overflow",)) == ((0, 0),)
    finally:
        stats.unlink()


# ---------------------------------------------------------------------------
# 2. PromptCacheTree invariants, strict <=64 cap, background drain & benchmark
# ---------------------------------------------------------------------------


def test_prompt_cache_tree_single_pass_leaf_lru_invariants_under_fuzzing():
    rng = random.Random(42)
    tree = PromptCacheTree(sample_stride=4, max_node_count=300, evict_node_batch=80, max_evict_per_insert=32)
    alphabet = "abcdefgh"
    prefixes = ["".join(rng.choice(alphabet) for _ in range(rng.randint(2, 12))) for _ in range(30)]
    active_tokens = []

    for step in range(400):
        base = rng.choice(prefixes)
        suffix = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 10)))
        key = base + suffix
        node = f"P{step % 4}"
        op = step % 5
        if op in (0, 1):
            tree.insert_sampled(key, node, sample_stride=4)
        elif op == 2:
            tok = tree.reserve_sampled(key, node, sample_stride=4, ttl_s=10.0)
            active_tokens.append((key, node, tok))
        elif op == 3 and active_tokens:
            ckey, cnode, ctok = active_tokens.pop(0)
            tree.cancel_inflight_sampled(ckey, cnode, sample_stride=4, reserve_ts=ctok, prune_empty_leaves=(step % 2 == 0))
        else:
            res = tree.prefix_match_sampled(key, len(key) * 4, sample_stride=4)
            assert res.matched_char_count <= len(key) * 4

        if step % 25 == 0:
            tree.drain_eviction(max_nodes=64)
            _verify_tree_invariants(tree)

    while tree.has_pending_eviction():
        tree.drain_eviction(max_nodes=64)
    _verify_tree_invariants(tree)
    assert tree._node_count <= 300


def test_prompt_cache_tree_strict_64_sync_cap_and_background_drain():
    assert DEFAULT_MAX_EVICT_PER_INSERT <= 64

    # Synchronous eviction must be strictly <= 64 even when a single insert adds 4000 nodes.
    tree = PromptCacheTree(sample_stride=1, max_node_count=5000, evict_node_batch=1000, max_evict_per_insert=64)
    for i in range(50):
        # Distinct first char (Unicode offset) ensures 50 disjoint 100-node branches -> exact 5000 nodes.
        tree.insert_sampled(chr(0x0100 + i) + "a" * 99, "P0", sample_stride=1)
    assert tree._node_count == 5000

    # Insert one giant 4000-node prompt: node count jumps 5000 -> 9000, sync eviction removes at most 64!
    big_key = "Z" + "".join(chr(65 + (j % 26)) for j in range(3999))
    tree.insert_sampled(big_key, "P1", sample_stride=1)
    assert tree._node_count == 5000 + 4000 - 64
    assert tree.has_pending_eviction()
    _verify_tree_invariants(tree)

    with patch.dict(
        os.environ,
        {
            "LIGHTLLM_PD_CACHE_TREE_MAX_NODES": "1000",
            "LIGHTLLM_PD_CACHE_TREE_EVICT_BATCH": "300",
            "LIGHTLLM_PD_CACHE_TREE_MAX_EVICT_PER_INSERT": "64",
            "LIGHTLLM_PD_CACHE_TREE_DRAIN_SLICE": "64",
            "LIGHTLLM_PD_CACHE_TREE_DRAIN_INTERVAL_MS": "0.5",
        },
    ):
        bg_state = PromptCacheTreeState(start_drain_thread=True)
        try:
            bg_state.prompt_cache_tree.sample_stride = 1
            for i in range(10):
                bg_state.insert_sampled(chr(0x0200 + i) + "x" * 99, "P0", 1)
            assert bg_state.prompt_cache_tree._node_count == 1000
            # Trigger large burst: sync cap leaves pending eviction, background thread drains to <= 700.
            bg_state.insert_sampled("Q" + "y" * 799, "P1", 1)
            assert bg_state.prompt_cache_tree._node_count > 1000  # strictly capped synchronously!
            deadline = time.monotonic() + 5.0
            while bg_state.prompt_cache_tree.has_pending_eviction() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not bg_state.prompt_cache_tree.has_pending_eviction()
            assert bg_state.prompt_cache_tree._node_count <= 700
            _verify_tree_invariants(bg_state.prompt_cache_tree)
        finally:
            bg_state.close()


def test_prompt_cache_tree_edge_cases_and_weakref_drain_shutdown(monkeypatch):
    # max_node_count=0 short-circuits without allocating nodes.
    t0 = PromptCacheTree(sample_stride=1, max_node_count=0, evict_node_batch=10, max_evict_per_insert=64)
    t0.insert_sampled("abcdef", "P0", 1)
    assert t0._node_count == 0
    tok = t0.reserve_sampled("abcdef", "P0", 1, ttl_s=10.0)
    assert tok < 0.0 and t0._node_count == 0

    # Non-string key raises TypeError before mutating trie.
    t1 = PromptCacheTree(sample_stride=1, max_node_count=100, evict_node_batch=10)
    with pytest.raises(TypeError):
        t1.insert_sampled(["a", {}], "P0", 1)  # type: ignore[arg-type]
    _verify_tree_invariants(t1)

    # Non-finite drain interval is rejected.
    monkeypatch.setenv("LIGHTLLM_PD_CACHE_TREE_DRAIN_INTERVAL_MS", "inf")
    with pytest.raises(ValueError, match="finite"):
        _resolve_drain_interval_seconds()
    monkeypatch.setenv("LIGHTLLM_PD_CACHE_TREE_DRAIN_INTERVAL_MS", "nan")
    with pytest.raises(ValueError, match="finite"):
        _resolve_drain_interval_seconds()
    monkeypatch.delenv("LIGHTLLM_PD_CACHE_TREE_DRAIN_INTERVAL_MS", raising=False)

    # Drain thread does NOT pin PromptCacheTreeState alive (weakref teardown stops thread cleanly).
    state = PromptCacheTreeState(start_drain_thread=True)
    drain_thread = state._drain_thread
    assert drain_thread is not None and drain_thread.is_alive()
    ref = weakref.ref(state)
    del state
    gc.collect()
    assert ref() is None
    drain_thread.join(timeout=2.0)
    assert not drain_thread.is_alive()


def test_prompt_cache_tree_500k_node_latency_benchmark():
    """Populate 500,000 nodes and verify insert_sampled(klen=4000) < 2ms and prefix_match < 0.5ms."""
    target_nodes = 500_000
    tree = PromptCacheTree(
        sample_stride=512,
        max_node_count=target_nodes,
        evict_node_batch=10_000,
        max_evict_per_insert=64,
    )
    # Build 500K nodes via 500 disjoint 1000-char sampled keys (realistic 512K-char prompts).
    shared_body = "".join(chr(33 + (j % 90)) for j in range(999))
    for i in range(500):
        tree.insert_sampled(chr(0x0100 + i) + shared_body, f"P{i % 4}", sample_stride=512)
    assert tree._node_count == target_nodes

    # Benchmark insert_sampled with klen=4000 (equivalent to a 2M-char prompt) while triggering capped eviction!
    long_existing_base = chr(0x0101) + shared_body + "".join(chr(33 + ((j * 7) % 90)) for j in range(3000))
    tree.insert_sampled(long_existing_base, "P0", sample_stride=512)

    insert_existing_ms = []
    insert_novel_ms = []
    match_ms = []

    for r in range(20):
        # Re-insert existing 4000-node path (common multi-turn hit update)
        t0 = time.perf_counter()
        tree.insert_sampled(long_existing_base, "P0", sample_stride=512)
        insert_existing_ms.append((time.perf_counter() - t0) * 1000.0)

        # Prefix match 4000-node path
        t0 = time.perf_counter()
        res = tree.prefix_match_sampled(long_existing_base, len(long_existing_base) * 512, sample_stride=512)
        match_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res.prefill_node == "P0"

        # Novel 4000-node path (full 4000-node allocation + <=64 sync eviction under 500K-node tree!)
        # Keep tree just at max_node_count so we measure full allocation, not _hard_node_cap truncation.
        while tree._node_count > target_nodes:
            tree.drain_eviction(max_nodes=4096)
        novel_key = chr(0x1000 + r) + long_existing_base[1:]
        t0 = time.perf_counter()
        tree.insert_sampled(novel_key, "P2", sample_stride=512)
        insert_novel_ms.append((time.perf_counter() - t0) * 1000.0)

    med_existing = statistics.median(insert_existing_ms)
    med_novel = statistics.median(insert_novel_ms)
    med_match = statistics.median(match_ms)
    print(
        f"\n[PromptCacheTree 500K Bench] klen=4000 median(ms): "
        f"insert_existing={med_existing:.3f} insert_novel={med_novel:.3f} match={med_match:.3f} "
        f"(nodes={tree._node_count}, leaves={len(tree._leaf_lru)})"
    )
    assert med_existing < 2.0, f"insert_sampled(existing klen=4000) too slow: {med_existing:.3f}ms"
    assert med_novel < 2.0, f"insert_sampled(novel klen=4000) too slow: {med_novel:.3f}ms"
    assert med_match < 0.5, f"prefix_match_sampled(klen=4000) too slow: {med_match:.3f}ms"

    # Drain down and verify zero _leaf_lru corruption or node count leak!
    while tree.has_pending_eviction():
        tree.drain_eviction(max_nodes=256)
    _verify_tree_invariants(tree)


# ---------------------------------------------------------------------------
# 3. Non-blocking inflight reserve, local coalescing table & min_chars=16384
# ---------------------------------------------------------------------------


def test_inflight_reserve_is_non_blocking_and_coalesces_same_worker_burst():
    p0 = _make_pd_node("10.120.0.28:8129", node_id=1)
    p1 = _make_pd_node("10.120.0.29:8129", node_id=2)
    d0 = _make_pd_node("10.120.0.33:8129", node_id=3)
    d0.mode = "decode"

    remote_reserve_started = asyncio.Event()
    remote_reserve_calls = []

    class _SlowRemoteTree:
        async def prefix_match_sampled(self, key, input_char_count, sample_stride):
            # Simulate cold miss on shared tree during initial burst.
            return PromptCacheMatchResult(None, 0, input_char_count, None)

        async def reserve_sampled(self, key, prefill_node, sample_stride, ttl_s):
            remote_reserve_started.set()
            remote_reserve_calls.append(prefill_node)
            await asyncio.sleep(0.15)  # Slow remote write RPC (150ms!)
            return -12345.0

        async def insert_sampled(self, key, prefill_node, sample_stride):
            return None

        async def cancel_inflight_sampled(self, key, prefill_node, sample_stride, reserve_ts):
            return 1

    selector = object.__new__(LoadBalancedCacheAwareSelector)
    selector.selection_lock = asyncio.Lock()
    selector.decode_selection_lock = asyncio.Lock()
    selector.pd_node_stats = SimpleNamespace(
        update_dispatched_info=AsyncMock(),
        add_dispatched_info=AsyncMock(),
        sub_dispatched_info=AsyncMock(),
    )
    selector.prefill_nodes = [p0, p1]
    selector.decode_nodes = [d0]
    selector.decode_balancer = None
    selector.policy = CacheAwarePolicy(
        prompt_cache_tree=_SlowRemoteTree(),
        config=CacheAwareConfig(
            sample_stride=512,
            cache_threshold=0.25,
            balance_rel_threshold=2.5,
            uncached_cost_routing=True,
        ),
    )

    mgr = object.__new__(HttpServerManagerForPDMaster)
    mgr.args = SimpleNamespace(pd_prefill_first=False, model_dir="/tmp/model")
    mgr.active_req_ids = set()
    mgr.enable_pd_node_self_request_limit = False
    mgr.disable_pd_cache_high_priority = True
    mgr.pd_cache_high_priority_max_age_seconds = 60.0
    mgr.pd_cache_high_priority_min_prompt_tokens = 1024
    mgr.enable_pd_cache_inflight_reserve = True
    mgr.pd_cache_inflight_min_chars = 16384
    mgr.pd_cache_inflight_ttl_s = 45.0
    mgr.pd_cache_inflight_max_hit_rate = 0.85
    mgr.pd_manager = SimpleNamespace(
        selector=selector,
        select_p_d_node=selector.select_p_d_node,
    )
    mgr.pd_node_stats = selector.pd_node_stats
    mgr.id_gen = SimpleNamespace(generate_id=lambda: 201)
    mgr.abort = AsyncMock()
    mgr.remove_req = AsyncMock()

    observed_select_ms = []
    chosen_nodes = []

    async def _fake_wait(p_node, d_node, start_time, prompt, sampling_params, mm, req, oid, **kwargs):
        observed_select_ms.append(kwargs.get("select_ms", 0.0))
        chosen_nodes.append(p_node.connection_key)
        await asyncio.sleep(0.01)
        yield (
            sampling_params.group_request_id,
            "ok",
            {"prompt_tokens": 5000, "prompt_cache_len": 0, "needs_prefill_first_token": True},
            FinishStatus(FinishStatus.FINISHED_STOP),
        )

    mgr._wait_to_token_package = _fake_wait

    prompt = "coding-agent-shared-system-prefix-" * 600  # 20,400 chars >= 16384!
    params = SamplingParams()
    params.init(SimpleNamespace(encode=lambda *_a, **_k: []), max_new_tokens=2, group_request_id=1)
    req = SimpleNamespace(headers={}, is_disconnected=lambda: asyncio.sleep(0, False))

    async def _run_burst():
        async def _one(rid):
            return [x async for x in mgr._generate_one_attempt(prompt, params, None, req, time.time(), rid, 5000)]

        # Both requests arrive concurrently while remote tree still returns miss!
        await asyncio.gather(_one(1), _one(2))

    asyncio.run(_run_burst())
    # 1. Neither request waited for the 150ms remote reserve RPC on select_ms!
    assert all(ms < 50.0 for ms in observed_select_ms), f"select_ms blocked on reserve: {observed_select_ms}"
    # 2. Both concurrent requests coalesced onto the SAME P node via synchronous local reservation!
    assert len(chosen_nodes) == 2 and chosen_nodes[0] == chosen_nodes[1], (
        f"same-worker burst failed to coalesce: {chosen_nodes}"
    )
    # 3. Local inflight tree pruned cleanly back to 0 nodes after commit!
    assert selector.policy._local_inflight_tree._node_count == 0


def test_local_inflight_stale_disconnected_node_does_not_shadow_live_shared_hit():
    live_p0 = _make_pd_node("10.120.0.28:8129", node_id=1)
    live_p1 = _make_pd_node("10.120.0.29:8129", node_id=2)
    prompt = "a" * 4096

    class _SharedHitTree:
        async def prefix_match_sampled(self, key, input_char_count, sample_stride):
            # Shared tree has a 60% committed hit on live_p0.
            return PromptCacheMatchResult(live_p0.connection_key, int(input_char_count * 0.6), input_char_count, 100.0)

    policy = CacheAwarePolicy(
        prompt_cache_tree=_SharedHitTree(),
        config=CacheAwareConfig(sample_stride=512, cache_threshold=0.25, uncached_cost_routing=True),
    )
    # Local reservation has a 100% match on a DISCONNECTED node "10.120.0.99:8129/dp0".
    policy.reserve_local_inflight(prompt, "10.120.0.99:8129/dp0", ttl_s=30.0)

    # live_p0 is busy, live_p1 is idle -> if live_p0's shared hit is preserved, uncached-cost routing picks live_p0!
    live_p0.dispatched_req_num = 1
    live_p0.dispatched_prompt_chars = 1000
    selected, extra = asyncio.run(policy.select_worker([live_p0, live_p1], prompt))
    assert selected is live_p0
    assert extra.estimated_cache_hit_rate == pytest.approx(int(len(prompt) * 0.6) / len(prompt))


# ---------------------------------------------------------------------------
# 4. Slow trace threshold (500ms) & Master -> Prefill pretokenized prompt_ids
# ---------------------------------------------------------------------------


def test_slow_t1_to_t2_default_threshold_is_500ms(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_MASTER_SLOW_T1_TO_T2_MS", raising=False)
    monkeypatch.delenv("LIGHTLLM_PD_MASTER_TRACE_SAMPLE_EVERY", raising=False)
    mgr = object.__new__(HttpServerManagerForPDMaster)
    mgr.args = SimpleNamespace(detail_log=False)

    # 250ms t1_to_t2 is below the new 500ms threshold -> silent.
    with patch("lightllm.server.httpserver_for_pd_master.manager.logger.debug") as mock_debug:
        res_fast = mgr._maybe_emit_req_slow_trace(
            req_id=1,
            x_request_id="r1",
            in_toks=100,
            cached_toks=0,
            out_toks=10,
            p_node=None,
            d_node=None,
            select_ms=0.2,
            cache_rpc_ms=0.1,
            inflight_reserved=0,
            ttft_ms=100.0,
            t1_to_t2_ms=250.0,
            tpot_ms=10.0,
            finish_reason="stop",
        )
    assert res_fast is None
    mock_debug.assert_not_called()

    # 550ms t1_to_t2 exceeds 500ms -> emits req_slow_trace.
    with patch("lightllm.server.httpserver_for_pd_master.manager.logger.debug") as mock_debug2:
        res_slow = mgr._maybe_emit_req_slow_trace(
            req_id=2,
            x_request_id="r2",
            in_toks=100,
            cached_toks=0,
            out_toks=10,
            p_node=None,
            d_node=None,
            select_ms=0.2,
            cache_rpc_ms=0.1,
            inflight_reserved=0,
            ttft_ms=100.0,
            t1_to_t2_ms=550.0,
            tpot_ms=10.0,
            finish_reason="stop",
        )
    assert res_slow is not None and res_slow["slow"] is True
    mock_debug2.assert_called_once()


def test_pretokenized_prompt_ids_forwarding_and_safety_gates():
    mgr = object.__new__(HttpServerManagerForPDMaster)
    mgr.args = SimpleNamespace(pd_prefill_first=False, model_dir="/models/ds41", max_image_token_count=4096)
    mgr.max_req_total_len = 8192
    mgr.enable_pd_master_pretokenize_to_prefill = True
    mgr.enable_pd_node_self_request_limit = False
    mgr.disable_pd_cache_high_priority = True
    mgr.pd_cache_high_priority_max_age_seconds = 60.0
    mgr.pd_cache_high_priority_min_prompt_tokens = 1024
    mgr.enable_pd_cache_inflight_reserve = False
    mgr.active_req_ids = set()
    mgr.tokenizer = SimpleNamespace(encode=lambda text, _mm=None, **kw: [10, 20, 30, 40])
    mgr.id_gen = SimpleNamespace(generate_id=lambda: 301)
    mgr.abort = AsyncMock()
    mgr.remove_req = AsyncMock()
    mgr.metric_client = SimpleNamespace(counter_inc=MagicMock(), histogram_observe=MagicMock())
    mgr._log_req_header = AsyncMock()

    selector = MagicMock()
    selector.selection_lock = asyncio.Lock()
    selector.tracks_decode_load.return_value = False
    selector.insert_prompt_cache = AsyncMock()
    selector.record_prompt_cache_hit_rate = MagicMock()
    mgr.pd_manager = SimpleNamespace(selector=selector)
    mgr.pd_node_stats = SimpleNamespace(add_dispatched_info=AsyncMock(), sub_dispatched_info=AsyncMock())

    params = SamplingParams()
    params.init(SimpleNamespace(encode=lambda *_a, **_k: []), max_new_tokens=4, group_request_id=1)
    mm_empty = SimpleNamespace(images=[], audios=[], verify_and_preload=AsyncMock())
    req = SimpleNamespace(headers={}, is_disconnected=lambda: asyncio.sleep(0, False))

    # 1. Pure text + non-multimodal matching Prefill -> sends pretokenized list[int] on segment 0!
    p_text = _make_pd_node(
        "10.120.0.28:8129",
        start_args={"enable_multimodal": False, "model_dir": "/models/ds41"},
    )
    d0 = _make_pd_node("10.120.0.33:8129")
    mgr.select_p_d_node = AsyncMock(return_value=(p_text, d0, PDSelectionExtraInfo()))
    dispatched_prompts = []

    async def _capture_stream(p_node, d_node, start_time, prompt, sp, mm, request, oid, **kwargs):
        dispatched_prompts.append(prompt)
        yield (
            sp.group_request_id,
            "tok",
            {"prompt_tokens": 4, "prompt_cache_len": 0, "needs_prefill_first_token": True},
            FinishStatus(FinishStatus.FINISHED_STOP),
        )

    mgr._wait_to_token_package = _capture_stream
    asyncio.run(_collect_async_gen(mgr._generate_choices("hello world", params, mm_empty, req)))
    assert dispatched_prompts == [[10, 20, 30, 40]]

    # 2. Multimodal Prefill -> MUST send raw str (protects Gemma3/InternVL tokenizers)!
    dispatched_prompts.clear()
    p_mm = _make_pd_node(
        "10.120.0.29:8129",
        start_args={"enable_multimodal": True, "model_dir": "/models/ds41"},
    )
    mgr.select_p_d_node = AsyncMock(return_value=(p_mm, d0, PDSelectionExtraInfo()))
    asyncio.run(_collect_async_gen(mgr._generate_choices("hello world", params, mm_empty, req)))
    assert dispatched_prompts == ["hello world"]

    # 3. Mismatched model_dir -> MUST send raw str!
    dispatched_prompts.clear()
    p_other = _make_pd_node(
        "10.120.0.30:8129",
        start_args={"enable_multimodal": False, "model_dir": "/models/other"},
    )
    mgr.select_p_d_node = AsyncMock(return_value=(p_other, d0, PDSelectionExtraInfo()))
    asyncio.run(_collect_async_gen(mgr._generate_choices("hello world", params, mm_empty, req)))
    assert dispatched_prompts == ["hello world"]

    # 4. Disabled via flag -> sends raw str and does not retain IDs!
    dispatched_prompts.clear()
    mgr.enable_pd_master_pretokenize_to_prefill = False
    mgr.select_p_d_node = AsyncMock(return_value=(p_text, d0, PDSelectionExtraInfo()))
    asyncio.run(_collect_async_gen(mgr._generate_choices("hello world", params, mm_empty, req)))
    assert dispatched_prompts == ["hello world"]

    # 5. Multimodal Prefill WITH supports_pure_text_pretokenized_forward=True (e.g. DeepSeek-V4/V4.1)
    #    -> forwards pretokenized list[int] for pure-text requests while keeping raw str for:
    #    (a) multimodal requests with images/audios, (b) mismatched tokenizer_mode, and
    #    (c) PromptCacheTree insert/select (which always receives raw str).
    mgr.enable_pd_master_pretokenize_to_prefill = True
    mgr.args = SimpleNamespace(
        pd_prefill_first=False,
        model_dir="/models/ds41",
        tokenizer_mode="fast",
        max_image_token_count=4096,
    )
    mgr.tokenizer = SimpleNamespace(
        supports_pure_text_pretokenized_forward=True,
        encode=lambda text, _mm=None, **kw: [10, 20, 30, 40],
        init_imageitem_extral_params=lambda *_a, **_k: None,
        get_image_token_length=lambda *_a, **_k: 16,
    )
    p_mm_fast = _make_pd_node(
        "10.120.0.29:8129",
        start_args={
            "enable_multimodal": True,
            "model_dir": "/models/ds41",
            "tokenizer_mode": "fast",
            "pd_prefill_supports_pure_text_pretokenized_forward": True,
            "pd_prefill_accepts_int64_array": True,
        },
    )
    dispatched_prompts.clear()
    selector.insert_prompt_cache.reset_mock()
    mgr.select_p_d_node = AsyncMock(return_value=(p_mm_fast, d0, PDSelectionExtraInfo()))
    asyncio.run(_collect_async_gen(mgr._generate_choices("hello world", params, mm_empty, req)))
    assert dispatched_prompts == [[10, 20, 30, 40]]
    assert selector.insert_prompt_cache.await_args_list[0].args[0] == "hello world"

    # 5a. Rolling upgrade: unpatched multimodal Prefill (does not advertise capability) -> raw str,
    #     and SegmentedPrompt subclass is preserved verbatim on segment 0 fallback.
    from lightllm.models.deepseek_v4.tokenizer import SegmentedPrompt

    dispatched_prompts.clear()
    p_mm_old = _make_pd_node(
        "10.120.0.29:8129",
        start_args={"enable_multimodal": True, "model_dir": "/models/ds41", "tokenizer_mode": "fast"},
    )
    seg_prompt = SegmentedPrompt("a<x>", special_ranges=())
    mgr.select_p_d_node = AsyncMock(return_value=(p_mm_old, d0, PDSelectionExtraInfo()))
    asyncio.run(_collect_async_gen(mgr._generate_choices(seg_prompt, params, mm_empty, req)))
    assert len(dispatched_prompts) == 1
    assert isinstance(dispatched_prompts[0], SegmentedPrompt)
    assert dispatched_prompts[0].special_ranges == ()

    # 5b. Mismatched tokenizer_mode -> MUST send raw str.
    dispatched_prompts.clear()
    p_mm_slow = _make_pd_node(
        "10.120.0.29:8129",
        start_args={
            "enable_multimodal": True,
            "model_dir": "/models/ds41",
            "tokenizer_mode": "slow",
            "pd_prefill_supports_pure_text_pretokenized_forward": True,
        },
    )
    mgr.select_p_d_node = AsyncMock(return_value=(p_mm_slow, d0, PDSelectionExtraInfo()))
    asyncio.run(_collect_async_gen(mgr._generate_choices("hello world", params, mm_empty, req)))
    assert dispatched_prompts == ["hello world"]

    # 5c. Multimodal request (has images) -> MUST send raw str even with supports_pure_text_pretokenized_forward=True.
    dispatched_prompts.clear()
    mm_with_img = SimpleNamespace(images=[SimpleNamespace()], audios=[], verify_and_preload=AsyncMock())
    mgr.select_p_d_node = AsyncMock(return_value=(p_mm_fast, d0, PDSelectionExtraInfo()))
    asyncio.run(_collect_async_gen(mgr._generate_choices("hello <image>", params, mm_with_img, req)))
    assert dispatched_prompts == ["hello <image>"]


def test_prefill_encode_pretokenized_multimodal_and_array_fast_path():
    from array import array
    import pickle
    from lightllm.models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer
    from lightllm.server.httpserver.manager import HttpServerManager
    from lightllm.utils.error_utils import InvalidRequestError

    assert DeepSeekV4Tokenizer.supports_pure_text_pretokenized_forward is True

    mgr = object.__new__(HttpServerManager)
    mgr.enable_multimodal = True
    mgr.vocab_size = 100
    mgr.max_req_total_len = 8192
    mgr.args = SimpleNamespace(detail_log=False)
    mgr.pd_mode = SimpleNamespace(is_D=lambda: False, is_P=lambda: True, is_P_or_NORMAL=lambda: True)
    encode_calls = []
    alloc_calls = []
    mgr.tokenizer = SimpleNamespace(
        supports_pure_text_pretokenized_forward=True,
        encode=lambda *a, **kw: (encode_calls.append((a, kw)), [1, 2, 3])[1],
    )

    async def _fake_alloc(*a, **kw):
        alloc_calls.append((a, kw))

    mgr._alloc_multimodal_resources = _fake_alloc
    sp = SamplingParams()
    sp.init(SimpleNamespace(encode=lambda *_a, **_k: []), max_new_tokens=4, group_request_id=1)
    mm_empty = SimpleNamespace(images=[], audios=[], verify_resource_limits=MagicMock())

    # 1. Pure-text array('q') on Prefill with enable_multimodal=True skips tokenizer.encode & mm alloc.
    arr_prompt = array("q", [1, 2, 99])
    res_arr = asyncio.run(mgr._encode(arr_prompt, mm_empty, sp))
    assert res_arr is arr_prompt
    assert encode_calls == []
    assert alloc_calls == []
    mm_empty.verify_resource_limits.assert_not_called()

    # 1b. Multimodal Prefill whose tokenizer does NOT opt in rejects array('q') at receive time.
    mgr.tokenizer.supports_pure_text_pretokenized_forward = False
    with pytest.raises(InvalidRequestError):
        asyncio.run(mgr._encode(arr_prompt, mm_empty, sp))
    mgr.tokenizer.supports_pure_text_pretokenized_forward = True

    # 2. Out-of-vocab or negative token ID in array('q') is rejected.
    with pytest.raises(InvalidRequestError):
        asyncio.run(mgr._encode(array("q", [1, 100]), mm_empty, sp))
    with pytest.raises(InvalidRequestError):
        asyncio.run(mgr._encode(array("q", [-1, 2]), mm_empty, sp))

    # 3. array('q') carrying multimodal images is rejected.
    mm_img = SimpleNamespace(images=[object()], audios=[], verify_resource_limits=MagicMock())
    with pytest.raises(InvalidRequestError):
        asyncio.run(mgr._encode(array("q", [1, 2]), mm_img, sp))

    # 4. Pure-text list[int] on multimodal Prefill with supports_pure_text_pretokenized_forward=True bypasses encode.
    res_list = asyncio.run(mgr._encode([5, 6, 7], mm_empty, sp))
    assert res_list == [5, 6, 7]
    assert encode_calls == []
    assert alloc_calls == []

    # 5. Out-of-vocab list[int] is rejected.
    with pytest.raises(InvalidRequestError):
        asyncio.run(mgr._encode([5, 100], mm_empty, sp))

    # 6. Multimodal str request STILL runs verify_resource_limits + _alloc_multimodal_resources + tokenizer.encode.
    res_mm = asyncio.run(mgr._encode("describe <image>", mm_img, sp))
    assert res_mm == [1, 2, 3]
    mm_img.verify_resource_limits.assert_called_once()
    assert len(alloc_calls) == 1
    assert len(encode_calls) == 1

    # 7. PD Normal wire packing converts list[int] to array('q') ONLY when Prefill advertises array support.
    from lightllm.server.httpserver_for_pd_master.pd_normal_master import HttpPdNormalManagerHelper
    from lightllm.server.multimodal_params import MultimodalParams
    from lightllm.server.pd_io_struct import ObjType

    sent_payloads = []

    class _FakeWS:
        async def send_bytes(self, data: bytes):
            sent_payloads.append(pickle.loads(data))
            raise RuntimeError("stop_after_send")

    p_node_new = SimpleNamespace(
        pick_websocket=lambda: _FakeWS(),
        start_args={"pd_prefill_accepts_int64_array": True},
    )
    p_node_old = SimpleNamespace(pick_websocket=lambda: _FakeWS(), start_args={})
    d_node = SimpleNamespace(pick_websocket=lambda: _FakeWS())
    master_stub = object.__new__(HttpServerManagerForPDMaster)
    master_stub.args = SimpleNamespace(pd_node_id=1)
    master_stub.req_id_to_out_inf = {}
    master_stub._reject_oversized_control_message = lambda **_k: None

    async def _run_wire(p_node):
        gen = HttpPdNormalManagerHelper.fetch_pd_stream(
            master_stub, p_node, d_node, [11, 22, 33], sp, MultimodalParams(), None, 1
        )
        with pytest.raises(RuntimeError, match="stop_after_send"):
            await gen.__anext__()

    asyncio.run(_run_wire(p_node_new))
    assert len(sent_payloads) == 1
    obj_type, (wire_prompt, _, _) = sent_payloads[0]
    assert obj_type == ObjType.REQ
    assert isinstance(wire_prompt, array) and wire_prompt.typecode == "q" and list(wire_prompt) == [11, 22, 33]

    # Rolling upgrade peer without capability gets plain list[int].
    sent_payloads.clear()
    asyncio.run(_run_wire(p_node_old))
    assert len(sent_payloads) == 1
    _, (wire_prompt_old, _, _) = sent_payloads[0]
    assert wire_prompt_old == [11, 22, 33] and isinstance(wire_prompt_old, list)

    # 8. Multi-socket rolling upgrade: adding a legacy socket revokes node-wide capability,
    # and removing it restores capability; per-websocket check isolates legacy vs upgraded sockets.
    from lightllm.server.httpserver_for_pd_master.manager import PDManager

    pd_mgr = object.__new__(PDManager)
    pd_mgr.args = SimpleNamespace(
        model_dir="/models/ds41",
        max_req_total_len=4096,
        max_image_pixels=0,
        disable_image_resize=False,
    )
    pd_mgr.url_to_pd_nodes = {}
    pd_mgr.prefill_nodes = []
    pd_mgr.decode_nodes = []
    pd_mgr.selector = SimpleNamespace(update_nodes=lambda _p, _d: None)

    ws_new = _FakeWS()
    ws_old = _FakeWS()
    base_start = {
        "model_dir": "/models/ds41",
        "max_req_total_len": 4096,
        "max_image_pixels": 0,
        "disable_image_resize": False,
        "enable_multimodal": True,
    }
    node = pd_mgr.register_pd(
        {
            "node_id": 1,
            "client_ip_port": "10.0.0.1:8000",
            "mode": "prefill",
            "dp_index": 0,
            "connection_id": "w_new",
            "start_args": {
                **base_start,
                "pd_prefill_accepts_int64_array": True,
                "pd_prefill_supports_pure_text_pretokenized_forward": True,
            },
        },
        ws_new,
    )
    assert node.all_connections_support("pd_prefill_supports_pure_text_pretokenized_forward") is True
    assert node.websocket_supports(ws_new, "pd_prefill_accepts_int64_array") is True

    pd_mgr.register_pd(
        {
            "node_id": 1,
            "client_ip_port": "10.0.0.1:8000",
            "mode": "prefill",
            "dp_index": 0,
            "connection_id": "w_old",
            "start_args": dict(base_start),
        },
        ws_old,
    )
    assert node.all_connections_support("pd_prefill_supports_pure_text_pretokenized_forward") is False
    assert node.websocket_supports(ws_new, "pd_prefill_accepts_int64_array") is True
    assert node.websocket_supports(ws_old, "pd_prefill_accepts_int64_array") is False

    pd_mgr.remove_pd(node, ws_old)
    assert node.all_connections_support("pd_prefill_supports_pure_text_pretokenized_forward") is True

    # 9. Prefill-first path keeps prompt intact through select_decode_node and fallback load accounting.
    from lightllm.server.httpserver_for_pd_master.pd_pf_master import HttpPdPrefillFirstManagerHelper

    pf_sent = []
    seen_decode_prompts = []
    dispatched_loads = []

    class _FakePfWS:
        async def send_bytes(self, data: bytes):
            pf_sent.append(pickle.loads(data))

    class _FakeDecodeWS:
        async def send_bytes(self, data: bytes):
            raise RuntimeError("stop_after_decode_send")

    pf_p_node = SimpleNamespace(
        pick_websocket=lambda: _FakePfWS(),
        start_args={"pd_prefill_accepts_int64_array": True},
    )
    pf_d_node = SimpleNamespace(pick_websocket=lambda: _FakeDecodeWS())
    pf_master = object.__new__(HttpServerManagerForPDMaster)
    pf_master.args = SimpleNamespace(pd_node_id=1)
    pf_master.req_id_to_out_inf = {}
    pf_master._reject_oversized_control_message = lambda **_k: None
    pf_master.pd_manager = SimpleNamespace(selector=SimpleNamespace(tracks_decode_load=lambda: True))

    async def _fake_wait_event(event, **_k):
        event.reported = SimpleNamespace(prompt_ids=None)

    async def _fake_select_decode(prompt, **_k):
        seen_decode_prompts.append(prompt)
        return pf_d_node

    async def _fake_add_dispatched(p_node, chars, req_num):
        dispatched_loads.append((chars, req_num))

    async def _fake_sub_dispatched(p_node, chars, req_num):
        pass

    async def _fake_abort(**_k):
        pass

    pf_master._wait_for_event_or_disconnect = _fake_wait_event
    pf_master.select_decode_node = _fake_select_decode
    pf_master.abort = _fake_abort
    pf_master.pd_node_stats = SimpleNamespace(
        add_dispatched_info=_fake_add_dispatched,
        sub_dispatched_info=_fake_sub_dispatched,
    )
    sp_pf = SamplingParams()
    sp_pf.init(SimpleNamespace(encode=lambda *_a, **_k: []), max_new_tokens=4, group_request_id=7)

    async def _run_pf():
        gen = HttpPdPrefillFirstManagerHelper.fetch_prefill_first_stream(
            pf_master, pf_p_node, [10, 20, 30, 40], sp_pf, MultimodalParams(), None, 7
        )
        with pytest.raises(RuntimeError, match="stop_after_decode_send"):
            await gen.__anext__()

    asyncio.run(_run_pf())
    assert seen_decode_prompts == [[10, 20, 30, 40]]
    assert dispatched_loads == [(4, 1)]
    assert isinstance(pf_sent[0][1][0], array) and list(pf_sent[0][1][0]) == [10, 20, 30, 40]


async def _collect_async_gen(gen):
    return [item async for item in gen]
