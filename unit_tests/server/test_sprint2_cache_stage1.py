import asyncio
import os
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from sortedcontainers import SortedDict

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, ReqStatus
from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import (
    CacheAwareConfig,
    CacheAwarePolicy,
    build_cache_aware_config_from_env,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_selector import (
    LoadBalancedCacheAwareSelector,
    PDSelectionExtraInfo,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import (
    PromptCacheMatchResult,
    PromptCacheTree,
    sample_prompt_key,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_client import (
    RemotePromptCacheTreeClient,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_server import (
    PromptCacheTreeState,
)
from lightllm.server.pd_io_struct import ObjType
from lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache import HybridAttPagedRadixCache
from lightllm.server.router.model_infer import infer_batch
from lightllm.server.router.model_infer.infer_batch import InferReq, InferenceContext, g_infer_context
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy import (
    create_prefill_queue_strategy,
)
from lightllm.utils import shm_utils


def _worker(address: str, chars: int = 0, reqs: int = 0):
    return SimpleNamespace(
        client_ip_port=address,
        connection_key=address,
        node_id=None,
        dispatched_prompt_chars=chars,
        dispatched_req_num=reqs,
        dispatched_long_req_num=0,
        run_status=SimpleNamespace(total_token_usage_rate=0.0, transfer_available=True),
    )


class _AsyncLocalTree:
    def __init__(self, tree: PromptCacheTree):
        self._tree = tree

    async def insert_sampled(self, key: str, prefill_node: str, sample_stride: int):
        self._tree.insert_sampled(key, prefill_node, sample_stride)

    async def prefix_match_sampled(self, key: str, input_char_count: int, sample_stride: int):
        return self._tree.prefix_match_sampled(key, input_char_count, sample_stride)


# ---------------------------------------------------------------------------
# 1. Multi-Owner PromptCacheTree + Lower Threshold / Min Matched Tokens + RPyC
# ---------------------------------------------------------------------------


def test_multi_owner_preserves_prior_owners_and_picks_least_loaded_within_95pct():
    now = [1000.0]
    with patch(
        "lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree.time.monotonic",
        side_effect=lambda: now[0],
    ):
        tree = PromptCacheTree(sample_stride=4, max_node_count=100_000, evict_node_batch=1000)
        # P0 owns full 100-char sampled key (400 raw chars).
        key_p0 = "".join(chr(65 + (i % 26)) for i in range(100))
        # P1 owns first 96 chars (96/100 -> 381/397 = 95.97% >= 95%!) and diverges at 96.
        key_p1 = key_p0[:96] + "0123"
        # P2 owns only 80 chars (80% < 95%).
        key_p2 = key_p0[:80] + "9" * 20

        tree.insert_sampled(key_p0, "P0", sample_stride=4)
        now[0] = 1500.0
        tree.insert_sampled(key_p1, "P1", sample_stride=4)
        now[0] = 1600.0
        tree.insert_sampled(key_p2, "P2", sample_stride=4)

        res = tree.prefix_match_sampled(key_p0, input_char_count=400, sample_stride=4)
        assert res.prefill_node == "P0"
        assert res.matched_char_count == 397
        cand_map = {owner: (chars, ts) for owner, chars, ts in res.candidate_matches}
        assert set(cand_map.keys()) == {"P0", "P1"}
        assert "P2" not in cand_map
        assert cand_map["P0"] == (397, 1000.0)
        # Finding #7: P1 did NOT write node 96's latest timestamp? Wait: at node 96, P1 was the
        # latest writer of segment 96 (P2 diverged at 80), so P1 owns ts=1500.0 at segment 96.
        assert cand_map["P1"] == (381, 1500.0)

        # Now insert shared prefix on P3 at t=2000.0: P0 and P1 remain owners; co-owner P0 must NOT
        # inherit P3's fresh timestamp!
        now[0] = 2000.0
        tree.insert_sampled(key_p0, "P3", sample_stride=4)
        res2 = tree.prefix_match_sampled(key_p0, input_char_count=400, sample_stride=4)
        cand_map2 = {owner: (chars, ts) for owner, chars, ts in res2.candidate_matches}
        assert set(cand_map2.keys()) == {"P0", "P1", "P3"}
        assert cand_map2["P3"] == (397, 2000.0)
        assert cand_map2["P0"][1] is None  # Co-owner does not inherit P3's freshness!

        # Policy picks least-loaded owner among {P0, P1, P3}: insert block-hashed prompts matching policy.select_worker.
        raw_prompt = "".join(ch + "xxx" for ch in key_p0)
        raw_p1 = "".join(ch + "xxx" for ch in key_p1)
        tree_bh = PromptCacheTree(sample_stride=4, max_node_count=100_000, evict_node_batch=1000)
        now[0] = 1000.0
        tree_bh.insert_sampled(sample_prompt_key(raw_prompt, 4), "P0", sample_stride=4)
        now[0] = 1500.0
        tree_bh.insert_sampled(sample_prompt_key(raw_p1, 4), "P1", sample_stride=4)
        now[0] = 2000.0
        tree_bh.insert_sampled(sample_prompt_key(raw_prompt, 4), "P3", sample_stride=4)

        cfg = CacheAwareConfig(sample_stride=4, cache_threshold=0.05, uncached_cost_routing=True)
        policy = CacheAwarePolicy(_AsyncLocalTree(tree_bh), cfg)
        w0 = _worker("P0", chars=500_000, reqs=5)
        w1 = _worker("P1", chars=0, reqs=0)
        w3 = _worker("P3", chars=400_000, reqs=4)
        w_cold = _worker("P9", chars=0, reqs=0)
        sel, extra = asyncio.run(policy.select_worker([w0, w1, w3, w_cold], raw_prompt))
        assert sel is w1
        assert extra.estimated_cache_hit_rate == pytest.approx(384 / len(raw_prompt))
        # P3 later overwrote node 96's timestamp at t=2000.0, so P1 reports unknown freshness (None) rather than inheriting P3's timestamp.
        assert extra.cache_last_insert_time is None

        # If primary owner P3 disconnects, policy still hits remaining online owner P0 (when P0 isn't overloaded)!
        w0_warm = _worker("P0", chars=100, reqs=1)
        sel2, extra2 = asyncio.run(policy.select_worker([w0_warm, w_cold], raw_prompt))
        assert sel2 is w0_warm
        assert extra2.estimated_cache_hit_rate == pytest.approx(400 / len(raw_prompt))
        assert extra2.cache_last_insert_time is None  # No fabricated freshness from P3!


def test_min_matched_tokens_recovers_long_shared_prefix_and_fallback_metadata_matches_selected_owner():
    with patch.dict(
        os.environ,
        {
            "LIGHTLLM_PD_CACHE_AWARE_UNCACHED_COST": "1",
            "LIGHTLLM_PD_CACHE_AWARE_THRESHOLD": "0.25",
            "LIGHTLLM_CACHE_AWARE_MIN_MATCHED_TOKENS": "4096",
        },
        clear=False,
    ):
        cfg = build_cache_aware_config_from_env()
    assert cfg.cache_threshold == pytest.approx(0.25)
    assert cfg.min_matched_tokens == 4096

    tree = PromptCacheTree(sample_stride=cfg.sample_stride, max_node_count=100_000, evict_node_batch=1000)
    policy = CacheAwarePolicy(_AsyncLocalTree(tree), cfg)
    # 200K-token / 600K-char prompt with 45K-token / 135K-char shared prefix (22.5% < 25% threshold!)
    prefix = "A" * 135_000
    prompt = prefix + ("B" * 465_000)
    tree.insert_sampled(sample_prompt_key(prefix, cfg.sample_stride), "P0", cfg.sample_stride)

    w0 = _worker("P0", chars=10_000, reqs=1)
    w1 = _worker("P1", chars=0, reqs=0)
    sel, extra = asyncio.run(policy.select_worker([w0, w1], prompt, input_token_num=200_000))
    assert sel is w0
    assert extra.estimated_cache_hit_rate > 0.22

    # Finding #9: when neither candidate meets threshold and load balancing picks B,
    # metadata must report B's own match (95 chars, ts=None), NOT A's (100 chars, ts=500.0).
    cfg_strict = CacheAwareConfig(cache_threshold=0.99, min_matched_tokens=0, uncached_cost_routing=False)
    mock_tree = SimpleNamespace(
        prefix_match_sampled=AsyncMock(
            return_value=PromptCacheMatchResult(
                prefill_node="PA",
                matched_char_count=100,
                input_char_count=1000,
                last_insert_time=500.0,
                candidate_matches=(("PA", 100, 500.0), ("PB", 95, None)),
            )
        )
    )
    policy2 = CacheAwarePolicy(mock_tree, cfg_strict)
    wa = _worker("PA", chars=5000, reqs=2)
    wb = _worker("PB", chars=100, reqs=1)
    sel_fb, extra_fb = asyncio.run(policy2.select_worker([wa, wb], "z" * 1000))
    assert sel_fb is wb
    assert extra_fb.estimated_cache_hit_rate == pytest.approx(95 / 1000)
    assert extra_fb.cache_last_insert_time is None


def test_rpyc_versioned_multi_owner_preserves_legacy_4tuple_endpoint(monkeypatch):
    from rpyc.utils.server import ThreadedServer

    with tempfile.TemporaryDirectory() as tmpdir:
        sock_path = os.path.join(tmpdir, "pct_multi.sock")
        monkeypatch.setattr(
            "lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_client.get_pd_master_unix_socket_address",
            lambda _name: sock_path,
        )
        state = PromptCacheTreeState(start_drain_thread=False)
        state.prompt_cache_tree = PromptCacheTree(sample_stride=4, max_node_count=1000, evict_node_batch=100)
        server = ThreadedServer(state, socket_path=sock_path, protocol_config={"allow_pickle": True})
        t = threading.Thread(target=server.start, daemon=True)
        t.start()
        for _ in range(100):
            if os.path.exists(sock_path):
                break
            time.sleep(0.01)

        try:
            state.insert_sampled("abcdef", "P0", 4)
            state.insert_sampled("abcdef", "P1", 4)
            # Legacy 4-tuple endpoint stays 4-tuple even with multiple owners (Finding #6).
            legacy_res = state.prefix_match_sampled("abcdef", 24, 4)
            assert len(legacy_res) == 4
            assert legacy_res[0] == "P1"

            # New client automatically uses prefix_match_sampled_multi and gets both owners!
            client = RemotePromptCacheTreeClient()
            multi_res = asyncio.run(client.prefix_match_sampled("abcdef", 24, 4))
            assert multi_res.prefill_node == "P1"
            assert {o for o, _, _ in multi_res.candidate_matches} == {"P0", "P1"}
        finally:
            server.close()


# ---------------------------------------------------------------------------
# 2. Deferred Post-Token-1 Ops + Skip 1D Decode Stats + TOKEN_PACKS Grouping
# ---------------------------------------------------------------------------


def test_defer_insert_and_sub_dispatched_past_token1_yield_and_skip_1d_stats():
    async def _run():
        release_gate = asyncio.Event()
        insert_started = asyncio.Event()
        sub_started = asyncio.Event()
        events_order = []

        async def _slow_insert(prompt, p_node):
            insert_started.set()
            await release_gate.wait()
            events_order.append("insert_done")

        async def _slow_sub(p_node, chars, req_num):
            sub_started.set()
            await release_gate.wait()
            events_order.append("sub_done")

        mgr = object.__new__(HttpServerManagerForPDMaster)
        mgr.active_req_ids = set()
        mgr.enable_pd_node_self_request_limit = False
        mgr.disable_pd_cache_high_priority = True
        mgr.pd_cache_high_priority_max_age_seconds = 60.0
        mgr.pd_cache_high_priority_min_prompt_tokens = 1024
        mgr.enable_pd_cache_inflight_reserve = True
        mgr.pd_cache_inflight_min_chars = 100
        mgr.pd_cache_inflight_ttl_s = 30.0
        mgr.pd_cache_inflight_max_hit_rate = 0.95
        mgr.args = SimpleNamespace(pd_prefill_first=False, model_dir="/tmp/m")

        p_node = _worker("P0")
        d_node = _worker("D0")
        selector = MagicMock()
        selector.selection_lock = asyncio.Lock()
        selector.tracks_decode_load.return_value = True
        selector.accepts_input_token_num = True
        selector.reserve_prompt_cache = AsyncMock(return_value=-9999.0)
        selector.insert_prompt_cache = AsyncMock(side_effect=_slow_insert)
        selector.cancel_inflight_prompt_cache = AsyncMock()
        selector.record_prompt_cache_hit_rate = MagicMock()

        mgr.pd_manager = SimpleNamespace(selector=selector, decode_nodes=[d_node])
        add_mock = AsyncMock()
        mgr.pd_node_stats = SimpleNamespace(
            add_dispatched_info=add_mock,
            sub_dispatched_info=AsyncMock(side_effect=_slow_sub),
        )
        seen_input_tokens = []

        async def _fake_select(prompt, sp, mm, input_token_num=None, prefetched_cache=None):
            seen_input_tokens.append(input_token_num)
            return p_node, d_node, PDSelectionExtraInfo(estimated_cache_hit_rate=0.0)

        mgr.select_p_d_node = _fake_select
        mgr.id_gen = SimpleNamespace(generate_id=lambda: 101)
        mgr.abort = AsyncMock()
        mgr.remove_req = AsyncMock()

        async def _fake_stream(*_args, **_kwargs):
            yield (101, "tok1", {"prompt_tokens": 500, "prompt_cache_len": 0, "needs_prefill_first_token": True}, FinishStatus())
            yield (101, "tok2", {"prompt_tokens": 500, "prompt_cache_len": 0}, FinishStatus(FinishStatus.FINISHED_STOP))

        mgr._wait_to_token_package = _fake_stream

        params = SamplingParams()
        params.init(SimpleNamespace(encode=lambda *_a, **_k: []), max_new_tokens=4, group_request_id=1)
        req = SimpleNamespace(headers={}, is_disconnected=lambda: asyncio.sleep(0, False))

        gen = mgr._generate_one_attempt("a" * 200, params, None, req, time.time(), 1, 500)
        first = await asyncio.wait_for(gen.__anext__(), timeout=0.5)
        events_order.append("t1_yielded")
        assert first[1] == "tok1"
        # Token 1 yielded BEFORE slow insert_prompt_cache & sub_dispatched_info completed!
        assert events_order == ["t1_yielded"]
        # Finding #8: exact input_token_num forwarded even under 1D skip!
        assert seen_input_tokens == [500]
        # Skip 1D decode stats: add_dispatched_info called ONLY for p_node (never d_node)!
        assert add_mock.await_count == 1
        assert add_mock.await_args_list[0].kwargs["p_node"] is p_node

        # Release background tasks and consume token 2.
        release_gate.set()
        second = await asyncio.wait_for(gen.__anext__(), timeout=0.5)
        assert second[1] == "tok2"
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()
        assert "insert_done" in events_order and "sub_done" in events_order
        selector.cancel_inflight_prompt_cache.assert_not_awaited()

    asyncio.run(_run())


def test_failed_deferred_insert_cancels_remote_inflight_reservation():
    async def _run():
        mgr = object.__new__(HttpServerManagerForPDMaster)
        mgr.active_req_ids = set()
        mgr.enable_pd_node_self_request_limit = False
        mgr.disable_pd_cache_high_priority = True
        mgr.pd_cache_high_priority_max_age_seconds = 60.0
        mgr.pd_cache_high_priority_min_prompt_tokens = 1024
        mgr.enable_pd_cache_inflight_reserve = True
        mgr.pd_cache_inflight_min_chars = 100
        mgr.pd_cache_inflight_ttl_s = 30.0
        mgr.pd_cache_inflight_max_hit_rate = 0.95
        mgr.args = SimpleNamespace(pd_prefill_first=False, model_dir="/tmp/m")

        p_node = _worker("P0")
        d_node = _worker("D0")
        selector = MagicMock()
        selector.selection_lock = asyncio.Lock()
        selector.tracks_decode_load.return_value = False
        selector.reserve_prompt_cache = AsyncMock(return_value=-7777.0)
        selector.insert_prompt_cache = AsyncMock(side_effect=RuntimeError("rpyc write boom"))
        selector.cancel_inflight_prompt_cache = AsyncMock()
        selector.record_prompt_cache_hit_rate = MagicMock()

        mgr.pd_manager = SimpleNamespace(selector=selector, decode_nodes=[d_node])
        mgr.pd_node_stats = SimpleNamespace(add_dispatched_info=AsyncMock(), sub_dispatched_info=AsyncMock())
        mgr.select_p_d_node = AsyncMock(return_value=(p_node, d_node, PDSelectionExtraInfo()))
        mgr.id_gen = SimpleNamespace(generate_id=lambda: 101)
        mgr.abort = AsyncMock()
        mgr.remove_req = AsyncMock()

        async def _fake_stream(*_args, **_kwargs):
            yield (
                101,
                "tok1",
                {"prompt_tokens": 200, "prompt_cache_len": 0, "needs_prefill_first_token": True},
                FinishStatus(FinishStatus.FINISHED_STOP),
            )

        mgr._wait_to_token_package = _fake_stream
        params = SamplingParams()
        params.init(SimpleNamespace(encode=lambda *_a, **_k: []), max_new_tokens=1, group_request_id=1)
        req = SimpleNamespace(headers={}, is_disconnected=lambda: asyncio.sleep(0, False))

        out = [x async for x in mgr._generate_one_attempt("a" * 200, params, None, req, time.time(), 1, 200)]
        assert len(out) == 1
        # Finding #10: failed insert must NOT suppress remote inflight cancellation!
        selector.cancel_inflight_prompt_cache.assert_awaited_once_with("a" * 200, p_node, reserve_token=-7777.0)

    asyncio.run(_run())


def test_1d_selector_skips_decode_stats_rpc(single_http_worker_start_args):
    selector = LoadBalancedCacheAwareSelector(pd_manager=None)
    selector.decode_balancer = MagicMock()
    selector.pd_node_stats = SimpleNamespace(update_dispatched_info=AsyncMock())
    p0 = _worker("P0")
    d0 = _worker("D0")
    selector.update_nodes([p0], [d0])

    p_sel, d_sel, _ = asyncio.run(selector.select_p_d_node("hello world", None, None, input_token_num=3))
    assert p_sel is p0 and d_sel is d0
    # Only p0 was queried in update_dispatched_info (d0 skipped for 1D).
    selector.pd_node_stats.update_dispatched_info.assert_awaited_once_with(p_nodes=[p0])

    selector.pd_node_stats.update_dispatched_info.reset_mock()
    d_only = asyncio.run(selector.select_decode_node("hello world", None, None, input_token_num=3))
    assert d_only is d0
    selector.pd_node_stats.update_dispatched_info.assert_not_awaited()


# ---------------------------------------------------------------------------
# 3. Unified-Pool Hot-Pin Radix Eviction + Small-Page Lease Pinning
# ---------------------------------------------------------------------------


def _hybrid_resources(*, freed_big=None, freed_small=None):
    return SimpleNamespace(
        bounded_att_big_page_allocator=SimpleNamespace(
            free=lambda slots: freed_big.extend(slots) if freed_big is not None else None
        ),
        bounded_att_small_page_allocator=SimpleNamespace(
            free_count=0,
            free=lambda slots: freed_small.extend(slots) if freed_small is not None else None,
        ),
    )


def test_hot_pin_protects_hot_prefix_within_cap_and_remains_evictable_under_pressure(monkeypatch):
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: "test_sprint2_hot_pin_0")
    freed_big = []
    # 5 big pages capacity (total=40 tokens), hot-pin cap = 20% = 8 tokens (1 big page).
    tree = HybridAttPagedRadixCache(
        total_token_num=40,
        rank_in_node=201,
        hash_page_size=4,
        big_page_num=2,
        att_state_manager=_hybrid_resources(freed_big=freed_big),
        hot_pin_min_hits=3,
        hot_pin_max_fraction=0.20,
    )

    def _ins(tag, slot):
        key = torch.arange(tag * 100, tag * 100 + 8, dtype=torch.int64)
        vals = torch.arange(tag * 1000, tag * 1000 + 8, dtype=torch.int64)
        tree.insert(key, vals, block_hashs=[tag * 10 + 1, tag * 10 + 2], block_state_idxs=[None, None], len_to_big_page_id=SortedDict({8: slot}))
        return key, [tag * 10 + 1, tag * 10 + 2]

    k1, h1 = _ins(1, 101)
    k2, h2 = _ins(2, 102)
    k3, h3 = _ins(3, 103)

    # Read-only probes (update_refs=False) must NOT promote k2.
    for _ in range(5):
        tree.match_prefix(k2, block_hashs=h2, update_refs=False, return_mem_indexes=False)
    assert tree.root_node.children[h2[1]].hit_count == 0
    assert not tree.root_node.children[h2[1]].is_hot_pinned

    # 3 real matches promote oldest node k1 to hot-pinned!
    for _ in range(3):
        n, mlen, _ = tree.match_prefix(k1, block_hashs=h1, update_refs=True)
        assert mlen == 8
        tree.dec_node_ref_counter(n)
    n1 = tree.root_node.children[h1[1]]
    assert n1.hit_count == 3 and n1.is_hot_pinned is True
    assert tree._hot_pinned_tokens == 8

    # Make k2 and k3 newer than k1 by touching them once (still < 3 hits).
    for k, h in ((k2, h2), (k3, h3)):
        n, _, _ = tree.match_prefix(k, block_hashs=h, update_refs=True)
        tree.dec_node_ref_counter(n)

    # Evict 8 tokens: k1 is older than k2/k3 in time_id? Wait: k2/k3 were touched AFTER k1, so k1
    # has the OLDEST time_id! Pure LRU would evict k1, but Unified Hot-Pin evicts cold k2 instead!
    evicted = []
    tree._evict(8, lambda mems, _: evicted.extend(mems.tolist()))
    assert sorted(evicted) == list(range(2000, 2008))
    assert h1[1] in tree.root_node.children

    # Promote k3 too: cap is 8 tokens (20%), so k1 demotes cleanly and k3 becomes the hot-pinned node.
    for _ in range(2):
        n, _, _ = tree.match_prefix(k3, block_hashs=h3, update_refs=True)
        tree.dec_node_ref_counter(n)
    assert tree.root_node.children[h3[1]].is_hot_pinned is True
    assert n1.is_hot_pinned is False
    assert tree._hot_pinned_tokens == 8

    # Unified pool: full eviction / flush still evicts hot-pinned nodes cleanly and resets hit_count!
    tree._evict(16, lambda *_: None)
    assert tree.get_tree_total_tokens_num() == 0
    assert tree._hot_pinned_tokens == 0
    assert n1.hit_count == 0


def test_small_page_lease_pins_checkpoint_and_accounts_in_refed_tokens(monkeypatch):
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: "test_sprint2_lease_0")
    freed_small = []
    freed_big = []
    tree = HybridAttPagedRadixCache(
        total_token_num=40,
        rank_in_node=202,
        hash_page_size=4,
        big_page_num=2,
        att_state_manager=_hybrid_resources(freed_big=freed_big, freed_small=freed_small),
        hot_pin_min_hits=2,
        hot_pin_max_fraction=0.50,
    )
    key = torch.arange(12, dtype=torch.int64)
    vals = torch.arange(100, 112, dtype=torch.int64)
    tree.insert(key, vals, block_hashs=[11, 22, 33], block_state_idxs=[None, None, 7], len_to_big_page_id=SortedDict({8: 5}))
    tail = tree.root_node.children[22].children[33]

    # Pin small-page lease: must protect against state-only eviction AND account in refed_tokens_num (Finding #11).
    # Also verify double-unpin isolation across two independent lease holders (#54 #2).
    tok_a = tree.pin_small_page_lease(tail)
    tok_b = tree.pin_small_page_lease(tail)
    assert tok_a is not None and tok_b is not None and tok_a != tok_b
    assert tail.small_page_lease_count == 2
    assert tree.get_refed_tokens_num() == 12
    tree.free_one_small_page_buffer()
    assert freed_small == []
    assert tail.small_page_buffer_idx == 7
    with pytest.raises(AssertionError, match="can not free"):
        tree._evict(4, lambda *_: None)

    # Holder A releases twice: second release is a safe no-op and MUST NOT release Holder B!
    assert tree.unpin_small_page_lease(tail, lease_token=tok_a) is True
    assert tree.unpin_small_page_lease(tail, lease_token=tok_a) is False
    assert tail.small_page_lease_count == 1
    assert tree.get_refed_tokens_num() == 12
    tree.free_one_small_page_buffer()
    assert freed_small == []

    # Holder B releases -> restores both state-only eviction (resetting hit_count per Finding #12) and full eviction.
    assert tree.unpin_small_page_lease(tail, lease_token=tok_b) is True
    assert tree.get_refed_tokens_num() == 0
    tail.hit_count = 5
    tree.free_one_small_page_buffer()
    assert freed_small == [7]
    assert tail.small_page_buffer_idx is None
    assert tail.hit_count == 0
    tree._evict(12, lambda *_: None)
    assert tree.get_tree_total_tokens_num() == 0


def test_hybrid_radix_clones_oversized_slice_storage(monkeypatch):
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: "test_sprint2_compact_0")
    tree = HybridAttPagedRadixCache(
        total_token_num=200,
        rank_in_node=203,
        hash_page_size=4,
        big_page_num=2,
        att_state_manager=_hybrid_resources(),
    )
    big_key = torch.arange(64, dtype=torch.int64)
    big_val = torch.arange(1000, 1064, dtype=torch.int64)
    tree.insert(
        big_key[:16],
        big_val[:16],
        block_hashs=[1, 2, 3, 4],
        block_state_idxs=[None, None, None, None],
        len_to_big_page_id=SortedDict({8: 1, 16: 2}),
    )
    n1 = tree.root_node.children[2]
    n2 = n1.children[4]
    # Finding #3: each 8-token node owns compact 8-element storage (64 bytes), NOT 512 bytes!
    assert n1.token_id_key.untyped_storage().nbytes() == 8 * 8
    assert n2.token_id_key.untyped_storage().nbytes() == 8 * 8
    assert n2.token_mem_index_value.untyped_storage().nbytes() == 8 * 8


# ---------------------------------------------------------------------------
# 4. S1 Progressive 16K Publish + Leader Wait Fix + Cross-DP Rematch Safety
# ---------------------------------------------------------------------------


def test_progressive_publish_mid_prefill_refcounts_finish_abort_and_collision(monkeypatch):
    monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: "test_sprint2_prog_pub_0")
    freed_big = []
    tree = HybridAttPagedRadixCache(
        total_token_num=1024,
        rank_in_node=204,
        hash_page_size=4,
        big_page_num=2,
        att_state_manager=_hybrid_resources(freed_big=freed_big),
    )
    ctx = InferenceContext()
    ctx.is_hybrid_att_model = True
    ctx.args = SimpleNamespace(linear_att_hash_page_size=4, linear_att_page_block_num=2)
    ctx.radix_cache = tree
    ctx.att_state_manager = tree.att_state_manager
    ctx.radix_cache_insert_epoch = 0
    monkeypatch.setattr(infer_batch.g_infer_context, "is_hybrid_att_model", True)
    monkeypatch.setattr(infer_batch, "get_env_start_args", lambda: ctx.args)

    def _make_req(req_id, mem_base, block_hashs):
        table = torch.arange(mem_base, mem_base + 48, dtype=torch.int64)
        req = InferReq.__new__(InferReq)
        req.req_id = req_id
        req.req_idx = req_id
        req.dp_rank_in_node = 0
        req.cur_output_len = 0
        req.filter_mark = False
        req.infer_aborted = False
        req.finish_status = FinishStatus()
        req.wait_pause = False
        req.paused = False
        req.related_master_req = None
        req.skip_radix_cache = False
        req.mm_input_spans = []
        req.tail_small_page_buffer_id = None
        req.shared_kv_node = None
        req.sampling_param = SimpleNamespace(disable_prompt_cache=False)
        req.cpu_cache_load_task_status = InferReq._CpuCacheTaskStatus.NOT_STARTED
        req.cpu_cache_offload_task_status = InferReq._CpuCacheTaskStatus.NOT_STARTED
        req.cur_kv_len = 16
        req.hold_kv_len = 32
        req.hybrid_cache_len = 32
        req.hybrid_len_to_big_page_id = SortedDict({8: req_id * 10 + 1, 16: req_id * 10 + 2})
        req.token_index = SimpleNamespace(
            get_cpu_token_indexes=lambda start, end: table[start:end].clone(),
            get_free_token_indexes=lambda start, end: table[start:end].clone(),
            reset=lambda: None,
        )
        req.shm_req = SimpleNamespace(
            input_len=33,
            shm_cur_kv_len=16,
            shm_prompt_ids=SimpleNamespace(arr=list(range(33))),
            hybrid_token_hash_list=SimpleNamespace(get_all=lambda: block_hashs),
        )
        return req

    hashes = list(range(1, 9))  # 32 tokens = 4 big pages of 8 tokens
    leader = _make_req(1, 1000, hashes)

    # Mid-prefill at 16 tokens (interval=16 = 2 big pages): publishes [0, 16) and pins refcount!
    pub_toks = ctx.progressive_publish_hybrid_prefix(leader, publish_interval_tokens=16)
    assert pub_toks == 16
    assert ctx.radix_cache_insert_epoch == 1
    assert leader.shared_kv_node is not None and leader.shared_kv_node.node_prefix_total_len == 16
    assert len(leader.hybrid_len_to_big_page_id) == 0
    assert tree.get_tree_total_tokens_num() == 16
    assert tree.get_refed_tokens_num() == 16

    # Concurrent second leader with same prefix collides cleanly -> skipped without touching mems!
    leader2 = _make_req(2, 2000, hashes)
    assert ctx.progressive_publish_hybrid_prefix(leader2, publish_interval_tokens=16) == 0
    assert leader2._progressive_publish_blocked is True
    assert list(leader2.hybrid_len_to_big_page_id.keys()) == [8, 16]

    # Leader 1 advances to 32 tokens and finishes normally via _hybrid_att_free_req!
    leader.cur_kv_len = 32
    leader.hybrid_len_to_big_page_id[24] = 13
    leader.hybrid_len_to_big_page_id[32] = 14
    released1 = []
    ctx._hybrid_att_free_req(released1, leader)
    assert leader.shared_kv_node is None
    assert len(leader.hybrid_len_to_big_page_id) == 0
    assert [i for t in released1 for i in t.tolist()] == []
    assert tree.get_tree_total_tokens_num() == 32
    assert tree.get_refed_tokens_num() == 0

    # Leader 2 aborts early at 16 -> releases all private tokens & big pages cleanly!
    released2 = []
    ctx._free_req_mem_without_radix_insert(released2, leader2)
    assert len(leader2.hybrid_len_to_big_page_id) == 0
    assert sorted(i for t in released2 for i in t.tolist()) == list(range(2000, 2032))
    assert sorted(freed_big) == [21, 22]

    # Full eviction releases leader 1's 4 big pages with zero leaks!
    tree._evict(32, lambda *_: None)
    assert sorted(freed_big) == [11, 12, 13, 14, 21, 22]


def test_progressive_leader_wait_defers_shorter_follower_only_for_publishable_boundary():
    backend = object.__new__(ModeBackend)
    backend.args = SimpleNamespace(linear_att_hash_page_size=512, linear_att_page_block_num=16)
    backend.enable_prefill_inflight_coalesce = True
    backend.enable_prefill_progressive_radix_publish = True
    backend.prefill_progressive_publish_tokens = 16384
    backend.prefill_coalesce_min_tokens = 4096
    backend.prefill_coalesce_max_wait_s = 15.0
    backend.disable_chunked_prefill = False

    def _req(req_id, input_len, hashes, cur_kv_len=0, started=False):
        return SimpleNamespace(
            req_id=req_id,
            cur_kv_len=cur_kv_len,
            _prefill_started=started,
            _coalesce_start_time=None,
            _progressive_publish_blocked=False,
            filter_mark=False,
            infer_aborted=False,
            finish_status=FinishStatus(),
            wait_pause=False,
            paused=False,
            is_slave_req=lambda: False,
            shm_req=SimpleNamespace(
                input_len=input_len,
                hybrid_token_hash_list=SimpleNamespace(get_all=lambda: hashes),
            ),
        )

    shared_400k = [10_000 + i for i in range(800)]  # 409,600 tokens
    # 400K started leader at 8K (leader_rem = 401K) vs 40K follower sharing 32K!
    leader = _req(1, 409_600, shared_400k, cur_kv_len=8192, started=True)
    follower_32k = _req(2, 40_960, shared_400k[:64] + [99_000 + i for i in range(16)], cur_kv_len=0, started=False)
    # 40K follower sharing ONLY 4K (diverges before 16K publish boundary! Finding #4)
    follower_4k = _req(3, 40_960, shared_400k[:8] + [88_000 + i for i in range(72)], cur_kv_len=0, started=False)

    with patch.object(g_infer_context, "is_hybrid_att_model", True):
        idx = backend._build_inflight_leader_index([leader, follower_32k, follower_4k])
        # Follower sharing 32K waits only 32K - 8K = 24K < 40K -> MUST defer!
        assert backend._should_defer_coalesced_follower(follower_32k, idx, now=100.0) is True
        # Follower sharing only 4K cannot get a mid-prefill 16K publish -> falls back to leader_rem (401K > 40K) -> MUST NOT defer!
        assert backend._should_defer_coalesced_follower(follower_4k, idx, now=100.0) is False

        # #54 item 5: leader starting from 8K shared_kv_node with 16K stride publishes next at 8K + 16K = 24K (NOT 16K!).
        leader_from_8k = _req(10, 409_600, shared_400k, cur_kv_len=16384, started=True)
        leader_from_8k.shared_kv_node = SimpleNamespace(node_prefix_total_len=8192)
        # Follower shares 16K (40K total): leader's next publish is 24K > 16K, so 16K isn't published until finish -> must NOT defer!
        follower_16k = _req(11, 40_960, shared_400k[:32] + [77_000 + i for i in range(48)], cur_kv_len=0, started=False)
        # Follower shares 32K (40K total): 8K + ((32K-8K)//16K)*16K = 24K > 16K -> waits only 24K - 16K = 8K < 40K -> MUST defer!
        follower_32k_b = _req(12, 40_960, shared_400k[:64] + [66_000 + i for i in range(16)], cur_kv_len=0, started=False)
        idx2 = backend._build_inflight_leader_index([leader_from_8k, follower_16k, follower_32k_b])
        assert backend._should_defer_coalesced_follower(follower_16k, idx2, now=100.0) is False
        assert backend._should_defer_coalesced_follower(follower_32k_b, idx2, now=100.0) is True


def test_cross_dp_candidate_filters_logprobs_and_rotates_cursor(monkeypatch):
    backend = object.__new__(ModeBackend)
    backend.dp_rank_in_node = 0
    backend.args = SimpleNamespace(enable_return_routed_experts=False)
    backend._cross_dp_global_epoch = 1
    backend._cross_dp_scan_cursor = 0

    def _cand_req(req_id, prompt_logprobs=-1):
        return SimpleNamespace(
            req_id=req_id,
            shm_index=req_id,
            _prefill_started=False,
            filter_mark=False,
            infer_aborted=False,
            finish_status=FinishStatus(),
            wait_pause=False,
            paused=False,
            is_slave_req=lambda: False,
            sampling_param=SimpleNamespace(
                disable_prompt_cache=False,
                shm_param=SimpleNamespace(prompt_logprobs=prompt_logprobs, return_routed_experts=False),
            ),
            skip_radix_cache=False,
            mm_input_spans=[],
            tail_small_page_buffer_id=None,
            hold_kv_len=0,
            cur_kv_len=0,
            shared_kv_node=None,
            cpu_cache_load_task_status=InferReq._CpuCacheTaskStatus.NOT_STARTED,
            cpu_cache_offload_task_status=InferReq._CpuCacheTaskStatus.NOT_STARTED,
            shm_req=SimpleNamespace(input_len=16384),
            _cross_dp_rematch_epoch=0,
        )

    reqs = [_cand_req(i, prompt_logprobs=(5 if i == 2 else -1)) for i in range(1, 13)]
    monkeypatch.setattr(g_infer_context, "is_hybrid_att_model", True, raising=False)
    monkeypatch.setattr(g_infer_context, "infer_req_ids", [r.req_id for r in reqs], raising=False)
    monkeypatch.setattr(g_infer_context, "requests_mapping", {r.req_id: r for r in reqs}, raising=False)

    # First batch takes 8 eligible reqs (skipping req 2 which wants prompt_logprobs!).
    batch1 = backend._collect_unstarted_cross_dp_candidates(max_candidates=8)
    ids1 = [c[0] for c in batch1]
    assert 2 not in ids1
    assert len(ids1) == 8
    assert ids1 == [1, 3, 4, 5, 6, 7, 8, 9]

    # Finding #5: second batch rotates cursor and covers remaining reqs 10, 11, 12!
    batch2 = backend._collect_unstarted_cross_dp_candidates(max_candidates=8)
    ids2 = [c[0] for c in batch2]
    assert ids2[:3] == [10, 11, 12]


def test_foreign_req_cleanup_does_not_clobber_owner_shm_cur_kv_len(monkeypatch):
    # Finding #1: foreign DP rank calling free_a_req_mem / _init_without_prefix_cache must NOT write to owner's shm_req!
    ctx = InferenceContext()
    ctx.backend = SimpleNamespace(dp_rank_in_node=1)
    ctx.radix_cache = None
    ctx.is_hybrid_att_model = False

    shm_req = SimpleNamespace(shm_cur_kv_len=32768, prompt_cache_len=32768)
    req = InferReq.__new__(InferReq)
    req.dp_rank_in_node = 0  # Owned by DP 0, NOT DP 1!
    req.cur_kv_len = 16384
    req.hold_kv_len = 16384
    req.shm_req = shm_req
    req.token_index = SimpleNamespace(
        get_free_token_indexes=lambda start, end: torch.empty(0, dtype=torch.int64),
        reset=lambda: None,
    )
    ctx.free_a_req_mem([], req)
    assert shm_req.shm_cur_kv_len == 32768

    monkeypatch.setattr(g_infer_context, "backend", ctx.backend, raising=False)
    monkeypatch.setattr(g_infer_context, "is_hybrid_att_model", False, raising=False)
    req._init_without_prefix_cache()
    assert shm_req.shm_cur_kv_len == 32768
    assert shm_req.prompt_cache_len == 32768


def test_handle_loop_groups_token_packs_per_request_with_single_lock():
    async def _run():
        mgr = object.__new__(HttpServerManagerForPDMaster)
        mgr.pd_manager = SimpleNamespace(update_node_load_info=MagicMock())
        rs1 = ReqStatus(req_id=10, p_node=None, d_node=None, p_websocket=None, d_websocket=None)
        rs2 = ReqStatus(req_id=20, p_node=None, d_node=None, p_websocket=None, d_websocket=None)
        lock_acquires = {10: 0, 20: 0}

        class _CountingLock:
            def __init__(self, rid):
                self._rid = rid
                self._lock = asyncio.Lock()

            async def __aenter__(self):
                lock_acquires[self._rid] += 1
                return await self._lock.__aenter__()

            async def __aexit__(self, *args):
                return await self._lock.__aexit__(*args)

        rs1.lock = _CountingLock(10)
        rs2.lock = _CountingLock(20)
        mgr.req_id_to_out_inf = {10: rs1, 20: rs2}

        # Feed one TOKEN_PACKS batch containing 4 MTP tokens for req 10 and 2 for req 20.
        token_list = [
            (10, "a", {}, FinishStatus()),
            (20, "x", {}, FinishStatus()),
            (10, "b", {}, FinishStatus()),
            (10, "c", {}, FinishStatus()),
            (20, "y", {}, FinishStatus()),
            (10, "d", {}, FinishStatus()),
        ]
        # Run the grouping logic directly via a one-shot queue.
        class _OneShotQueue:
            def __init__(self):
                self.sent = False

            async def wait_to_get_all_data(self):
                if not self.sent:
                    self.sent = True
                    return [(ObjType.TOKEN_PACKS, token_list, None)]
                raise asyncio.CancelledError()

        mgr.args = SimpleNamespace(config_server_host=None, config_server_port=None)
        mgr.timer_log = AsyncMock()

        async def _run_loop():
            mgr.infos_queues = _OneShotQueue()
            with patch(
                "lightllm.server.httpserver_for_pd_master.manager.AsyncQueue",
                return_value=mgr.infos_queues,
            ), patch(
                "lightllm.server.httpserver_for_pd_master.manager.convert_sub_id_to_group_id",
                side_effect=lambda x: x,
            ):
                with pytest.raises(asyncio.CancelledError):
                    await mgr.handle_loop()

        await _run_loop()
        assert lock_acquires == {10: 1, 20: 1}
        assert [t[1] for t in rs1.out_token_info_list] == ["a", "b", "c", "d"]
        assert [t[1] for t in rs2.out_token_info_list] == ["x", "y"]

    asyncio.run(_run())


def test_verifier54_insert_false_cancels_reserve_and_owner_overflow_guard(monkeypatch):
    # #54 item 3: insert_prompt_cache returning False (RPyC fallback) must still cancel remote reservation.
    async def _run():
        mgr = object.__new__(HttpServerManagerForPDMaster)
        mgr.active_req_ids = set()
        mgr.enable_pd_node_self_request_limit = False
        mgr.disable_pd_cache_high_priority = True
        mgr.pd_cache_high_priority_max_age_seconds = 60.0
        mgr.pd_cache_high_priority_min_prompt_tokens = 1024
        mgr.enable_pd_cache_inflight_reserve = True
        mgr.pd_cache_inflight_min_chars = 100
        mgr.pd_cache_inflight_ttl_s = 30.0
        mgr.pd_cache_inflight_max_hit_rate = 0.95
        mgr.args = SimpleNamespace(pd_prefill_first=False, model_dir="/tmp/m")
        p_node = _worker("P0")
        d_node = _worker("D0")
        selector = MagicMock()
        selector.selection_lock = asyncio.Lock()
        selector.tracks_decode_load.return_value = False
        selector.reserve_prompt_cache = AsyncMock(return_value=-8888.0)
        selector.insert_prompt_cache = AsyncMock(return_value=False)
        selector.cancel_inflight_prompt_cache = AsyncMock()
        selector.record_prompt_cache_hit_rate = MagicMock()
        mgr.pd_manager = SimpleNamespace(selector=selector, decode_nodes=[d_node])
        mgr.pd_node_stats = SimpleNamespace(add_dispatched_info=AsyncMock(), sub_dispatched_info=AsyncMock())
        mgr.select_p_d_node = AsyncMock(return_value=(p_node, d_node, PDSelectionExtraInfo()))
        mgr.id_gen = SimpleNamespace(generate_id=lambda: 101)
        mgr.abort = AsyncMock()
        mgr.remove_req = AsyncMock()

        async def _fake_stream(*_args, **_kwargs):
            yield (
                101,
                "tok1",
                {"prompt_tokens": 200, "prompt_cache_len": 0, "needs_prefill_first_token": True},
                FinishStatus(FinishStatus.FINISHED_STOP),
            )

        mgr._wait_to_token_package = _fake_stream
        params = SamplingParams()
        params.init(SimpleNamespace(encode=lambda *_a, **_k: []), max_new_tokens=1, group_request_id=1)
        req = SimpleNamespace(headers={}, is_disconnected=lambda: asyncio.sleep(0, False))
        out = [x async for x in mgr._generate_one_attempt("a" * 200, params, None, req, time.time(), 1, 200)]
        assert len(out) == 1
        selector.cancel_inflight_prompt_cache.assert_awaited_once_with("a" * 200, p_node, reserve_token=-8888.0)

    asyncio.run(_run())

    # #54 item 4: owner index overflow guard raises cleanly instead of corrupting owner_mask.
    from lightllm.server.httpserver_for_pd_master.pd_selector import prompt_cache_tree as pct_mod

    tree = PromptCacheTree(sample_stride=4, max_node_count=100, evict_node_batch=10)
    monkeypatch.setattr(pct_mod, "_MAX_OWNER_COUNT", 2)
    tree.insert_sampled("ab", "P0", 4)
    tree.insert_sampled("ab", "P1", 4)
    with pytest.raises(OverflowError, match="maximum distinct prefill_node count"):
        tree.insert_sampled("ab", "P2", 4)


def test_verifier54_cross_dp_rematch_guards_big_page_capacity_and_cleans_up_partial_add_reqs(monkeypatch):
    import torch.distributed as dist

    backend = object.__new__(ModeBackend)
    backend.dp_rank_in_node = 0
    backend.is_master_in_dp = True
    backend.node_world_size = 2
    backend.node_gloo_group = object()
    backend.node_nccl_group = object()
    backend.support_overlap = False
    backend.args = SimpleNamespace(linear_att_hash_page_size=512, linear_att_page_block_num=16)
    backend._cross_dp_global_epoch = 1
    backend.dp_kv_shared_module = MagicMock()
    backend.shm_req_manager = SimpleNamespace(
        get_req_obj_by_index=lambda idx: SimpleNamespace(
            input_len=32768,
            link_prompt_ids_shm_array=lambda: None,
        ),
        put_back_req_obj=lambda _req: None,
    )

    # Case 1: destination DP 1 has 0 free big pages -> winner (needing 2 big pages) must be skipped!
    calls = {"gather": 0}

    def _fake_gather_no_big(out_list, obj, group=None):
        calls["gather"] += 1
        if calls["gather"] == 1:
            # DP 0 has 10 free big pages; DP 1 owns req 100 & has 0 free big pages.
            out_list[0] = ([], 4, 0, 10)
            out_list[1] = ([(100, 10, 1, 0)], 4, 1, 0)
        else:
            out_list[0] = (0, [16384])
            out_list[1] = (1, [0])

    monkeypatch.setattr(dist, "all_gather_object", _fake_gather_no_big)
    monkeypatch.setattr(g_infer_context, "probe_hybrid_prefix_len", lambda *_a, **_k: 16384)
    monkeypatch.setattr(g_infer_context, "req_manager", SimpleNamespace(req_list=SimpleNamespace(can_alloc_size=4)), raising=False)
    monkeypatch.setattr(
        g_infer_context,
        "att_state_manager",
        SimpleNamespace(bounded_att_big_page_allocator=SimpleNamespace(free_count=10)),
        raising=False,
    )
    monkeypatch.setattr(g_infer_context, "requests_mapping", {}, raising=False)
    monkeypatch.setattr(g_infer_context, "infer_req_ids", [], raising=False)

    assert backend._run_cross_dp_rematch() == 0
    backend.dp_kv_shared_module.fill_reqs_info.assert_not_called()

    # Case 2: 2 foreign winners; 2nd add_reqs fails -> 1st foreign req_id MUST be cleaned up in finally!
    calls2 = {"gather": 0, "add": 0}
    filtered_calls = []

    def _fake_gather_two_winners(out_list, obj, group=None):
        calls2["gather"] += 1
        if calls2["gather"] == 1:
            out_list[0] = ([], 4, 0, 10)
            out_list[1] = ([(101, 11, 1, 0), (102, 12, 1, 0)], 4, 1, 10)
        else:
            out_list[0] = (0, [16384, 16384])
            out_list[1] = (1, [0, 0])

    def _fake_add_reqs(reqs, init_prefix_cache=True):
        calls2["add"] += 1
        if calls2["add"] == 2:
            raise RuntimeError("boom on second foreign req")
        return [SimpleNamespace(req_id=reqs[0][0])]

    monkeypatch.setattr(dist, "all_gather_object", _fake_gather_two_winners)
    monkeypatch.setattr(g_infer_context, "add_reqs", _fake_add_reqs)
    monkeypatch.setattr(
        g_infer_context,
        "_filter",
        lambda finished_request_ids, modify_shm_finish_state=True: filtered_calls.append(
            (list(finished_request_ids), modify_shm_finish_state)
        ),
    )

    assert backend._run_cross_dp_rematch() == 0
    assert filtered_calls == [([101], False)]
