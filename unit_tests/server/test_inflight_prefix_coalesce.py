import asyncio
import os
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.server.httpserver_for_pd_master.pd_selector.cache_aware import CacheAwareConfig
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_selector import (
    LoadBalancedCacheAwareSelector,
    PDSelectionExtraInfo,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree import PromptCacheTree
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_client import (
    LocalPromptCacheTreeClient,
    RemotePromptCacheTreeClient,
)
from lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_server import PromptCacheTreeState
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy import create_prefill_queue_strategy


# ---------------------------------------------------------------------------
# Layer 1: PromptCacheTree speculative reservation, fallback, cancel, RPyC
# ---------------------------------------------------------------------------


def test_reserve_sampled_active_exposes_node_with_none_insert_time():
    tree = PromptCacheTree(sample_stride=4, max_node_count=1000, evict_node_batch=100)
    tok = tree.reserve_sampled("abcdef", "P0", sample_stride=4, ttl_s=30.0)
    assert tok < 0.0

    res = tree.prefix_match_sampled("abcdef", input_char_count=24, sample_stride=4)
    assert res.prefill_node == "P0"
    assert res.matched_char_count == 21
    # Active speculative reservation MUST return last_insert_time=None so
    # PD Master's has_fresh_high_cache_hit stays False for followers.
    assert res.last_insert_time is None


def test_reserve_sampled_never_overwrites_committed_or_active():
    tree = PromptCacheTree(sample_stride=4, max_node_count=1000, evict_node_batch=100)
    tree.insert_sampled("abc", "P0", sample_stride=4)
    committed = tree.prefix_match_sampled("abc", input_char_count=12, sample_stride=4)
    assert committed.prefill_node == "P0"
    assert committed.last_insert_time is not None and committed.last_insert_time > 0.0

    # Reserve a longer extension on P1: must preserve P0 on "abc", reserve "def" on P1.
    tok1 = tree.reserve_sampled("abcdef", "P1", sample_stride=4, ttl_s=30.0)
    assert tok1 < 0.0

    res_prefix = tree.prefix_match_sampled("abc", input_char_count=12, sample_stride=4)
    assert res_prefix.prefill_node == "P0"
    assert res_prefix.last_insert_time == committed.last_insert_time

    res_full = tree.prefix_match_sampled("abcdef", input_char_count=24, sample_stride=4)
    assert res_full.prefill_node == "P1"
    assert res_full.last_insert_time is None

    # A second active reservation on P2 must NOT overwrite P1's active reservation.
    tree.reserve_sampled("abcdef", "P2", sample_stride=4, ttl_s=30.0)
    res_after_p2 = tree.prefix_match_sampled("abcdef", input_char_count=24, sample_stride=4)
    assert res_after_p2.prefill_node == "P1"


def test_expired_speculative_falls_back_to_deepest_committed_ancestor(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(
        "lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree.time.monotonic",
        lambda: now[0],
    )
    tree = PromptCacheTree(sample_stride=4, max_node_count=1000, evict_node_batch=100)
    tree.insert_sampled("abc", "P0", sample_stride=4)
    now[0] = 1005.0
    tree.reserve_sampled("abcdef", "P1", sample_stride=4, ttl_s=10.0)

    # Still active at t=1014.9
    now[0] = 1014.9
    active = tree.prefix_match_sampled("abcdef", input_char_count=24, sample_stride=4)
    assert active.prefill_node == "P1"
    assert active.matched_char_count == 21
    assert active.last_insert_time is None

    # Expired at t=1015.1 -> must fall back to committed ancestor "abc" on P0!
    now[0] = 1015.1
    expired = tree.prefix_match_sampled("abcdef", input_char_count=24, sample_stride=4)
    assert expired.prefill_node == "P0"
    assert expired.matched_char_count == 9  # (3 - 1) * 4 + 1
    assert expired.last_insert_time == 1000.0

    # Pure speculative path with no committed ancestor falls back to miss.
    tree.reserve_sampled("xyz", "P2", sample_stride=4, ttl_s=5.0)
    now[0] = 1025.0
    miss = tree.prefix_match_sampled("xyz", input_char_count=12, sample_stride=4)
    assert miss.prefill_node is None
    assert miss.matched_char_count == 0
    assert miss.last_insert_time is None


def test_cancel_requires_exact_reserve_token_and_falls_back_to_committed(monkeypatch):
    now = [2000.0]
    monkeypatch.setattr(
        "lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree.time.monotonic",
        lambda: now[0],
    )
    tree = PromptCacheTree(sample_stride=4, max_node_count=1000, evict_node_batch=100)
    tree.insert_sampled("ab", "P0", sample_stride=4)

    # Leader A1 reserves "abcdef" on P1, then expires; Leader A2 reserves on P1 with a newer token.
    tok1 = tree.reserve_sampled("abcdef", "P1", sample_stride=4, ttl_s=5.0)
    now[0] = 2010.0
    tok2 = tree.reserve_sampled("abcdef", "P1", sample_stride=4, ttl_s=20.0)
    assert tok1 != tok2

    # Late cancel from A1 MUST NOT wipe A2's live reservation!
    cleared_stale = tree.cancel_inflight_sampled("abcdef", "P1", sample_stride=4, reserve_ts=tok1)
    assert cleared_stale == 0
    res_still_live = tree.prefix_match_sampled("abcdef", input_char_count=24, sample_stride=4)
    assert res_still_live.prefill_node == "P1"

    # Exact cancel from A2 clears only the 4 speculative suffix nodes ("cdef") and falls back to P0 ("ab").
    cleared_live = tree.cancel_inflight_sampled("abcdef", "P1", sample_stride=4, reserve_ts=tok2)
    assert cleared_live == 4
    res_fallback = tree.prefix_match_sampled("abcdef", input_char_count=24, sample_stride=4)
    assert res_fallback.prefill_node == "P0"
    assert res_fallback.matched_char_count == 5  # (2 - 1) * 4 + 1
    assert res_fallback.last_insert_time == 2000.0


def test_commit_promotes_speculative_and_blocks_late_cancel():
    tree = PromptCacheTree(sample_stride=4, max_node_count=1000, evict_node_batch=100)
    tok = tree.reserve_sampled("abcdef", "P0", sample_stride=4, ttl_s=30.0)
    tree.insert_sampled("abcdef", "P0", sample_stride=4)

    res = tree.prefix_match_sampled("abcdef", input_char_count=24, sample_stride=4)
    assert res.prefill_node == "P0"
    assert res.last_insert_time is not None and res.last_insert_time > 0.0

    # Late cancel with old negative token must not touch promoted committed nodes.
    assert tree.cancel_inflight_sampled("abcdef", "P0", sample_stride=4, reserve_ts=tok) == 0
    assert tree.prefix_match_sampled("abcdef", input_char_count=24, sample_stride=4).prefill_node == "P0"


def test_remote_rpyc_reserve_cancel_and_graceful_fallback(monkeypatch):
    from rpyc.utils.server import ThreadedServer

    with tempfile.TemporaryDirectory() as tmpdir:
        sock_path = os.path.join(tmpdir, "pct_inflight.sock")
        monkeypatch.setattr(
            "lightllm.server.httpserver_for_pd_master.pd_selector.prompt_cache_tree_client.get_pd_master_unix_socket_address",
            lambda _name: sock_path,
        )
        state = PromptCacheTreeState()
        state.prompt_cache_tree = PromptCacheTree(sample_stride=4, max_node_count=1000, evict_node_batch=100)
        server = ThreadedServer(state, socket_path=sock_path, protocol_config={"allow_pickle": True})
        t = threading.Thread(target=server.start, daemon=True)
        t.start()
        for _ in range(100):
            if os.path.exists(sock_path):
                break
            time.sleep(0.01)

        try:
            client = RemotePromptCacheTreeClient()
            tok = asyncio.run(client.reserve_sampled("abcdef", "P0", 4, 30.0))
            assert tok is not None and tok < 0.0

            match = asyncio.run(client.prefix_match_sampled("abcdef", 24, 4))
            assert match.prefill_node == "P0"
            assert match.matched_char_count == 21
            assert match.last_insert_time is None

            cleared = asyncio.run(client.cancel_inflight_sampled("abcdef", "P0", 4, tok))
            assert cleared == 6
            after = asyncio.run(client.prefix_match_sampled("abcdef", 24, 4))
            assert after.prefill_node is None
        finally:
            server.close()

        # After server shutdown, RPCs must fall back gracefully without raising.
        client._reset_connection_locked()
        client._next_reconnect_time = 0.0
        assert asyncio.run(client.reserve_sampled("abcdef", "P0", 4, 30.0)) is None
        assert asyncio.run(client.cancel_inflight_sampled("abcdef", "P0", 4, tok)) == 0


def test_manager_inflight_reserve_lifecycle_commit_abort_and_filters():
    def _build_manager(hit_rate: float, prompt_len: int, fail_before_first_token: bool):
        mgr = object.__new__(HttpServerManagerForPDMaster)
        mgr.active_req_ids = set()
        mgr.enable_pd_node_self_request_limit = False
        mgr.disable_pd_cache_high_priority = True
        mgr.pd_cache_high_priority_max_age_seconds = 60.0
        mgr.pd_cache_high_priority_min_prompt_tokens = 1024
        mgr.enable_pd_cache_inflight_reserve = True
        mgr.pd_cache_inflight_min_chars = 100
        mgr.pd_cache_inflight_ttl_s = 30.0
        mgr.pd_cache_inflight_max_hit_rate = 0.85

        selector = MagicMock()
        selector.selection_lock = asyncio.Lock()
        selector.tracks_decode_load.return_value = False
        selector.reserve_prompt_cache = AsyncMock(return_value=-9999.0)
        selector.insert_prompt_cache = AsyncMock()
        selector.cancel_inflight_prompt_cache = AsyncMock()
        selector.record_prompt_cache_hit_rate = MagicMock()

        mgr.pd_manager = SimpleNamespace(selector=selector)
        mgr.pd_node_stats = SimpleNamespace(
            add_dispatched_info=AsyncMock(),
            sub_dispatched_info=AsyncMock(),
        )
        p_node = SimpleNamespace(connection_key="P0", dispatched_long_req_num=0)
        d_node = SimpleNamespace(connection_key="D0")
        mgr.select_p_d_node = AsyncMock(
            return_value=(
                p_node,
                d_node,
                PDSelectionExtraInfo(estimated_cache_hit_rate=hit_rate),
            )
        )
        mgr.id_gen = SimpleNamespace(generate_id=lambda: 101)
        mgr.abort = AsyncMock()
        mgr.remove_req = AsyncMock()

        async def _fake_stream(*_args, **_kwargs):
            if fail_before_first_token:
                raise RuntimeError("prefill failed before first token")
            yield (
                101,
                "tok",
                {"prompt_tokens": prompt_len, "prompt_cache_len": 0, "needs_prefill_first_token": True},
                FinishStatus(FinishStatus.FINISHED_STOP),
            )

        mgr._wait_to_token_package = _fake_stream
        return mgr, selector, p_node

    params = SamplingParams()
    params.init(SimpleNamespace(encode=lambda *_a, **_k: []), max_new_tokens=4, group_request_id=1)
    req = SimpleNamespace(headers={}, is_disconnected=lambda: asyncio.sleep(0, False))

    # 1. Happy path: reserves at dispatch, commits on first token, does NOT cancel in finally.
    mgr, sel, p_node = _build_manager(hit_rate=0.0, prompt_len=200, fail_before_first_token=False)
    async def _run_happy():
        return [x async for x in mgr._generate_one_attempt("a" * 200, params, None, req, time.time(), 1, 50)]
    out = asyncio.run(_run_happy())
    assert len(out) == 1
    sel.reserve_prompt_cache.assert_awaited_once()
    sel.insert_prompt_cache.assert_awaited_once_with("a" * 200, p_node)
    sel.cancel_inflight_prompt_cache.assert_not_awaited()

    # 2. Failure before first token: reserves at dispatch, cancels with exact token in finally.
    mgr2, sel2, p_node2 = _build_manager(hit_rate=0.0, prompt_len=200, fail_before_first_token=True)
    async def _run_fail():
        with pytest.raises(RuntimeError, match="prefill failed"):
            async for _ in mgr2._generate_one_attempt("b" * 200, params, None, req, time.time(), 2, 50):
                pass
    asyncio.run(_run_fail())
    sel2.reserve_prompt_cache.assert_awaited_once()
    sel2.insert_prompt_cache.assert_not_awaited()
    sel2.cancel_inflight_prompt_cache.assert_awaited_once_with("b" * 200, p_node2, reserve_token=-9999.0)

    # 3. Short prompt (< min_chars) skips reserve_prompt_cache.
    mgr3, sel3, _ = _build_manager(hit_rate=0.0, prompt_len=50, fail_before_first_token=False)
    async def _run_short():
        return [x async for x in mgr3._generate_one_attempt("c" * 50, params, None, req, time.time(), 3, 10)]
    asyncio.run(_run_short())
    sel3.reserve_prompt_cache.assert_not_awaited()

    # 4. High-hit prompt (>= max_hit_rate) skips reserve_prompt_cache.
    mgr4, sel4, _ = _build_manager(hit_rate=0.90, prompt_len=200, fail_before_first_token=False)
    async def _run_high_hit():
        return [x async for x in mgr4._generate_one_attempt("d" * 200, params, None, req, time.time(), 4, 50)]
    asyncio.run(_run_high_hit())
    sel4.reserve_prompt_cache.assert_not_awaited()


# ---------------------------------------------------------------------------
# Layer 2: P-node Lazy Pre-First-Chunk Re-Match + Same-DP In-Flight Coalescing
# ---------------------------------------------------------------------------


class _FakeCpuStatus:
    def __init__(self, not_started: bool = True):
        self._not_started = not_started

    def is_not_started(self) -> bool:
        return self._not_started


class _FakeBlockHashList:
    def __init__(self, hashes):
        self._hashes = list(hashes)

    def get_all(self):
        return self._hashes


class _FakeHybridRadixCache:
    def __init__(self):
        self.prefix_len_by_first_hash = {}
        self.dec_ref_calls = []
        self.small_page_buffers = SimpleNamespace(free_state_cache=MagicMock())
        self.big_page_buffers = SimpleNamespace(free_state_cache=MagicMock())

    def match_prefix(self, key, block_hashs, update_refs=False, return_mem_indexes=False, pin_checkpoint=False, mm_input_spans=None):
        assert update_refs is False
        assert pin_checkpoint is False
        if not block_hashs:
            return None, 0, None
        mlen = self.prefix_len_by_first_hash.get(block_hashs[0], 0)
        mlen = min(mlen, len(block_hashs) * 512)
        if mlen <= 0:
            return None, 0, None
        return SimpleNamespace(node_prefix_total_len=mlen), mlen, None

    def dec_node_ref_counter(self, node):
        self.dec_ref_calls.append(node)


class _FakeHybridReq:
    def __init__(
        self,
        req_id: int,
        input_len: int,
        block_hashs,
        cur_kv_len: int = 0,
        shared_node_len: int = 0,
        tail_small_id=None,
        cpu_not_started: bool = True,
    ):
        self.req_id = req_id
        self.req_idx = req_id
        self.cur_kv_len = cur_kv_len
        self.hold_kv_len = cur_kv_len
        self.shared_kv_node = (
            SimpleNamespace(node_prefix_total_len=shared_node_len) if shared_node_len > 0 else None
        )
        self.tail_small_page_buffer_id = tail_small_id
        self.hybrid_len_to_big_page_id = {}
        self.filter_mark = False
        self.infer_aborted = False
        self.finish_status = FinishStatus()
        self.wait_pause = False
        self.paused = False
        self.cpu_cache_load_task_status = _FakeCpuStatus(cpu_not_started)
        self.cpu_cache_offload_task_status = _FakeCpuStatus(True)
        self.token_lookback_taken = False
        self.token_index = SimpleNamespace(
            get_free_token_indexes=lambda start, end: torch.arange(start, end, dtype=torch.int64),
            reset=MagicMock(),
        )
        self.sampling_param = SimpleNamespace(disable_prompt_cache=False)
        self.mm_input_spans = []
        self.prefill_chunk_end = None
        self.pd_resume_processed_tokens = None
        self._prefill_started = False
        self._coalesce_start_time = None
        self._radix_match_epoch = 0
        self.rematch_calls = 0
        self.shm_req = SimpleNamespace(
            input_len=input_len,
            shm_cur_kv_len=cur_kv_len,
            prompt_cache_len=cur_kv_len,
            sample_params=SimpleNamespace(disable_prompt_cache=False, infer_high_priority=0),
            hybrid_token_hash_list=_FakeBlockHashList(block_hashs),
            shm_prompt_ids=SimpleNamespace(arr=torch.arange(input_len, dtype=torch.int64)),
        )

    def is_slave_req(self):
        return False

    def alloc_kv_mem(self, alloc_token_num):
        return None

    def get_cur_total_len(self):
        return self.shm_req.input_len

    def get_prefill_input_start(self, prompt_len):
        return self.cur_kv_len

    def get_chuncked_input_token_len(self):
        return min(self.shm_req.input_len, self.cur_kv_len + 8192)

    def prefill_need_token_num(self, is_chuncked_prefill=True):
        rem = max(0, self.shm_req.input_len - self.cur_kv_len)
        tok = min(8192, rem) if is_chuncked_prefill else rem
        return tok, tok

    def _hybrid_match_radix_cache(self):
        self.rematch_calls += 1
        mlen = g_infer_context.probe_hybrid_prefix_len(
            self.shm_req, self.get_cur_total_len(), self.mm_input_spans
        )
        self.cur_kv_len = mlen
        self.hold_kv_len = mlen
        self.shm_req.shm_cur_kv_len = mlen
        self.shm_req.prompt_cache_len = mlen
        self.shared_kv_node = SimpleNamespace(node_prefix_total_len=mlen) if mlen > 0 else None


def _make_fake_backend(monkeypatch, reqs, radix_cache, *, enable_coalesce=True, max_wait_s=15.0, min_tokens=32768):
    backend = object.__new__(ModeBackend)
    backend.args = SimpleNamespace(
        linear_att_hash_page_size=512,
        page_size=256,
        chunked_prefill_size=8192,
        batch_max_tokens=8192,
        prefill_queue_strategy="hrrn_resume",
        run_mode="prefill",
        enable_cpu_cache=False,
        enable_prefill_decode_mixed=False,
    )
    backend.support_overlap = False
    backend.disable_chunked_prefill = False
    backend.batch_max_tokens = 8192
    backend.processed_prefill_tokens = 0
    backend.enable_prefill_inflight_coalesce = enable_coalesce
    backend.prefill_coalesce_min_tokens = min_tokens
    backend.prefill_coalesce_max_wait_s = max_wait_s
    backend.prefill_queue_strategy = create_prefill_queue_strategy(backend)
    backend._filter_not_ready_reqs = lambda ids: [g_infer_context.requests_mapping[i] for i in ids]
    backend._copy_req_token_indexes_to_gpu = lambda _reqs: None
    backend._report_prefill_first_last_chunk = lambda req_obj: None
    backend._timer_merge_radix_tree = lambda: None
    backend.is_master_in_dp = True

    # Wire g_infer_context via monkeypatch so global state is restored after every test.
    req_to_tok = torch.arange(16 * 16384, dtype=torch.int64).view(16, 16384)
    monkeypatch.setattr(g_infer_context, "args", backend.args, raising=False)
    monkeypatch.setattr(g_infer_context, "is_hybrid_att_model", True, raising=False)
    monkeypatch.setattr(g_infer_context, "radix_cache", radix_cache, raising=False)
    monkeypatch.setattr(g_infer_context, "radix_cache_insert_epoch", 0, raising=False)
    monkeypatch.setattr(
        g_infer_context,
        "att_state_manager",
        SimpleNamespace(
            full_att_allocator=SimpleNamespace(free=MagicMock()),
            bounded_att_small_page_allocator=SimpleNamespace(free=MagicMock()),
            bounded_att_big_page_allocator=SimpleNamespace(free=MagicMock()),
        ),
        raising=False,
    )
    monkeypatch.setattr(
        g_infer_context,
        "req_manager",
        SimpleNamespace(req_to_token_indexs=req_to_tok),
        raising=False,
    )
    monkeypatch.setattr(g_infer_context, "requests_mapping", {r.req_id: r for r in reqs}, raising=False)
    monkeypatch.setattr(g_infer_context, "infer_req_ids", [r.req_id for r in reqs], raising=False)
    monkeypatch.setattr(
        g_infer_context,
        "cache_placement_controller",
        SimpleNamespace(set_req_cache_way=lambda _reqs: None),
        raising=False,
    )
    return backend


def test_layer2a_prepass_rematches_l0_zero_and_l0_gt_zero_before_hrrn_and_budget(monkeypatch):
    radix = _FakeHybridRadixCache()
    # Shared 64-block (32K) system prefix, 128-block (64K) full prompt
    hashes_a = [1000 + i for i in range(128)]
    hashes_b = [2000 + i for i in range(128)]

    # Req 1: L0=0 cold follower; Req 2: L0=4096 small-page hit (shared_node=0, tail=4096, small_buf=7)
    r1 = _FakeHybridReq(req_id=1, input_len=65536, block_hashs=hashes_a, cur_kv_len=0)
    r2 = _FakeHybridReq(
        req_id=2, input_len=65536, block_hashs=hashes_b, cur_kv_len=4096, shared_node_len=0, tail_small_id=7
    )
    r2.uncached_prefill_tokens = 61440  # Stale HRRN snapshot from previous step!
    old_r2_node = SimpleNamespace(node_prefix_total_len=2048)
    r2.shared_kv_node = old_r2_node

    backend = _make_fake_backend(monkeypatch, [r1, r2], radix, enable_coalesce=True)

    # Track exact execution order: pre-pass rematch MUST precede reorder() AND get_can_alloc_token_num()!
    call_order = []
    orig_try = g_infer_context.try_rematch_unstarted_req
    orig_reorder = backend.prefill_queue_strategy.reorder

    def _spy_try(req):
        call_order.append(("rematch", req.req_id))
        return orig_try(req)

    def _spy_reorder(*a, **kw):
        call_order.append(("reorder",))
        return orig_reorder(*a, **kw)

    def _spy_can_alloc():
        call_order.append(("can_alloc",))
        return 1_000_000

    monkeypatch.setattr(g_infer_context, "try_rematch_unstarted_req", _spy_try)
    monkeypatch.setattr(backend.prefill_queue_strategy, "reorder", _spy_reorder)
    monkeypatch.setattr(g_infer_context, "get_can_alloc_token_num", _spy_can_alloc)

    # Simulate leader completing and publishing 64K for hashes_a and 62K for hashes_b
    radix.prefix_len_by_first_hash[1000] = 65024
    radix.prefix_len_by_first_hash[2000] = 63488
    g_infer_context.radix_cache_insert_epoch = 1

    # Mock filter_reqs/recover_paused_reqs/pause_reqs so _get_classed_reqs finishes cleanly
    monkeypatch.setattr(g_infer_context, "filter_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "pause_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "recover_paused_reqs", MagicMock())

    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[1, 2], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )

    # 1. Order check: both rematches ran BEFORE reorder AND BEFORE get_can_alloc_token_num!
    assert call_order[:4] == [("rematch", 1), ("rematch", 2), ("reorder",), ("can_alloc",)]

    # 2. Both followers upgraded cleanly!
    assert r1.cur_kv_len == 65024
    assert r2.cur_kv_len == 63488
    # 3. L0 > 0 cleanup released old tail GPU pages [2048:4096], small_page_buffer 7, and old shared_kv_node!
    g_infer_context.att_state_manager.bounded_att_small_page_allocator.free.assert_called_once_with([7])
    assert old_r2_node in radix.dec_ref_calls
    g_infer_context.att_state_manager.full_att_allocator.free.assert_called_once()
    freed_tensor = g_infer_context.att_state_manager.full_att_allocator.free.call_args[0][0]
    assert freed_tensor.numel() == 2048
    r2.token_index.reset.assert_called_once()
    # 4. Stale HRRN uncached_prefill_tokens was refreshed to 2048 (not 61440)!
    assert r2.uncached_prefill_tokens == 2048
    # 5. Both tiny remainders fit into a single 8192-token step!
    assert {r.req_id for r in prefill_reqs} == {1, 2}


def test_layer2a_skips_started_leased_cpu_active_and_no_improvement(monkeypatch):
    radix = _FakeHybridRadixCache()
    hashes = [3000 + i for i in range(128)]
    radix.prefix_len_by_first_hash[3000] = 4096  # Equal to r_noimp's cur_kv_len -> no improvement

    r_started = _FakeHybridReq(req_id=1, input_len=65536, block_hashs=hashes, cur_kv_len=0)
    r_started._prefill_started = True
    r_leased = _FakeHybridReq(req_id=2, input_len=65536, block_hashs=hashes, cur_kv_len=0)
    r_cpu = _FakeHybridReq(req_id=3, input_len=65536, block_hashs=hashes, cur_kv_len=0, cpu_not_started=False)
    r_noimp = _FakeHybridReq(req_id=4, input_len=65536, block_hashs=hashes, cur_kv_len=4096, shared_node_len=4096)

    backend = _make_fake_backend(monkeypatch, [r_started, r_leased, r_cpu, r_noimp], radix, enable_coalesce=True)
    g_infer_context.radix_cache_insert_epoch = 1

    backend._rematch_unstarted_prefill_reqs([r_started, r_leased, r_cpu, r_noimp], leased_req_indices={2})

    assert r_started.rematch_calls == 0
    assert r_leased.rematch_calls == 0
    assert r_cpu.rematch_calls == 0
    assert r_noimp.rematch_calls == 0
    assert len(radix.dec_ref_calls) == 0
    assert r_noimp._radix_match_epoch == 1


def test_layer2b_coalesce_defers_follower_respects_invariants_and_completes_on_rematch(monkeypatch):
    now = [5000.0]
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.base_backend.time.monotonic",
        lambda: now[0],
    )
    radix = _FakeHybridRadixCache()
    shared_hashes = [7000 + i for i in range(128)]  # 64K identical prefix
    other_hashes = [9000 + i for i in range(128)]

    leader = _FakeHybridReq(req_id=1, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)
    follower = _FakeHybridReq(req_id=2, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)
    unrelated = _FakeHybridReq(req_id=3, input_len=2048, block_hashs=other_hashes[:4], cur_kv_len=0)

    backend = _make_fake_backend(monkeypatch, [leader, follower, unrelated], radix, enable_coalesce=True, max_wait_s=10.0)
    backend.batch_max_tokens = 16384  # Enough budget for both leader and follower if not coalesced!
    monkeypatch.setattr(g_infer_context, "get_can_alloc_token_num", lambda: 1_000_000)
    monkeypatch.setattr(g_infer_context, "filter_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "pause_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "recover_paused_reqs", MagicMock())

    # Step 1 (t=5000): Leader starts chunk 0, Follower defers, Unrelated still runs (no idle stall!).
    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[1, 2, 3], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs] == [3, 1] or set(r.req_id for r in prefill_reqs) == {1, 3}
    assert leader._prefill_started is True
    assert follower._prefill_started is False
    assert follower._coalesce_start_time == 5000.0

    # Advance leader by 1 chunk (cur_kv_len = 8192 -> leader_rem = 57344 < follower_unc = 65536).
    leader.cur_kv_len = 8192
    now[0] = 5005.0
    prefill_reqs2, _, _ = backend._get_classed_reqs(
        req_ids=[1, 2], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs2] == [1]
    assert follower._prefill_started is False

    # Test strict TTFT invariant: if leader has MORE remaining work than follower, follower must NOT defer!
    short_follower = _FakeHybridReq(req_id=4, input_len=40960, block_hashs=shared_hashes[:80], cur_kv_len=0)
    g_infer_context.requests_mapping[4] = short_follower
    # leader_rem = 57344 > short_follower_unc = 40960 -> short_follower runs immediately!
    prefill_reqs3, _, _ = backend._get_classed_reqs(
        req_ids=[1, 4], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert {r.req_id for r in prefill_reqs3} == {1, 4}

    # Test anti-starvation hard cap: at t=5010.1 (waited 10.1s >= max_wait_s=10.0s), follower unblocks!
    now[0] = 5010.1
    prefill_reqs4, _, _ = backend._get_classed_reqs(
        req_ids=[1, 2], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert {r.req_id for r in prefill_reqs4} == {1, 2}

    # Test leader pause immediately unblocks a fresh follower even at t=0 wait!
    follower2 = _FakeHybridReq(req_id=5, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)
    g_infer_context.requests_mapping[5] = follower2
    leader.paused = True
    prefill_reqs5, _, _ = backend._get_classed_reqs(
        req_ids=[1, 5], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs5] == [5]

    # End-to-end: Leader finishes and publishes 65024 tokens -> Layer 2A upgrades fresh follower3 to 1-chunk finish!
    follower3 = _FakeHybridReq(req_id=6, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)
    g_infer_context.requests_mapping[6] = follower3
    radix.prefix_len_by_first_hash[7000] = 65024
    g_infer_context.radix_cache_insert_epoch += 1
    prefill_reqs6, _, _ = backend._get_classed_reqs(
        req_ids=[6], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs6] == [6]
    assert follower3.cur_kv_len == 65024


def test_coalesce_unstarted_burst_defers_timer_uses_queue_pos_and_renews_on_progress(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.base_backend.time.monotonic",
        lambda: now[0],
    )
    radix = _FakeHybridRadixCache()
    shared_hashes = [8000 + i for i in range(128)]  # 64K shared prefix
    blocker_hashes = [12000 + i for i in range(16)]  # 8K blocker

    # Leader has LARGER req_id (20 > 10) but scheduler promotes it to queue_pos=0 ahead of follower (10).
    blocker = _FakeHybridReq(req_id=1, input_len=8192, block_hashs=blocker_hashes, cur_kv_len=0)
    leader = _FakeHybridReq(req_id=20, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)
    follower = _FakeHybridReq(req_id=10, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)
    follower_hard = _FakeHybridReq(req_id=11, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)

    backend = _make_fake_backend(
        monkeypatch, [blocker, leader, follower, follower_hard], radix, enable_coalesce=True, max_wait_s=10.0
    )
    backend.prefill_coalesce_hard_max_wait_s = 25.0
    backend.batch_max_tokens = 8192  # Blocker fills entire budget while queued!
    backend.prefill_queue_strategy = SimpleNamespace(
        use_adaptive_chunk_budget=False,
        reorder=lambda rs, **kw: sorted(rs, key=lambda r: {1: 0, 20: 1, 10: 2, 11: 3}[r.req_id]),
    )
    monkeypatch.setattr(g_infer_context, "get_can_alloc_token_num", lambda: 1_000_000)
    monkeypatch.setattr(g_infer_context, "filter_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "pause_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "recover_paused_reqs", MagicMock())

    # Ticks 0..80s: blocker consumes the 8K budget; leader stays unstarted, so followers MUST NOT burn max_wait_s.
    for t in (1000.0, 1030.0, 1080.0):
        now[0] = t
        prefill_reqs, _, _ = backend._get_classed_reqs(
            req_ids=[1, 10, 11, 20], no_decode=True, strict_prefill=True, leased_req_indices=set()
        )
        assert [r.req_id for r in prefill_reqs] == [1]
        assert leader._prefill_started is False
        assert follower._coalesce_start_time is None
        assert follower_hard._coalesce_start_time is None

    # t=1100s: blocker gone, budget=16384 -> leader (queue_pos=0, req_id=20) admitted, followers defer & start timer now!
    backend.batch_max_tokens = 16384
    now[0] = 1100.0
    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[10, 11, 20], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs] == [20]
    assert leader._prefill_started is True
    assert follower._prefill_started is False
    assert follower._coalesce_start_time == 1100.0
    assert follower_hard._coalesce_start_time == 1100.0

    # t=1109s: leader advances and publishes 16K -> rematch upgrades followers, renewing stall timer!
    leader.cur_kv_len = 24576
    radix.prefix_len_by_first_hash[8000] = 16384
    g_infer_context.radix_cache_insert_epoch += 1
    now[0] = 1109.0
    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[10, 11, 20], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs] == [20]
    assert follower.cur_kv_len == 16384
    assert follower._coalesce_start_time == 1109.0

    # t=1118s (< 1109 + 10s, < 1100 + 25s): still coalesced!
    now[0] = 1118.0
    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[10, 11, 20], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs] == [20]

    # t=1119.5s: no further rematch progress (>10s stall) -> follower unblocks & latches expired leader!
    now[0] = 1119.5
    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[10, 20], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert {r.req_id for r in prefill_reqs} == {20, 10}
    assert follower._coalesce_expired_leader_id == 20

    # Continuous rematch progress on follower_hard still obeys hard_max_wait_s=25s at t=1125.5!
    leader.cur_kv_len = 49152
    radix.prefix_len_by_first_hash[8000] = 32768
    g_infer_context.radix_cache_insert_epoch += 1
    now[0] = 1125.5
    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[11, 20], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert {r.req_id for r in prefill_reqs} == {20, 11}
    assert follower_hard._coalesce_expired_leader_id == 20


def test_partial_first_min_tokens_guard_prevents_tiny_tail_latching_started(monkeypatch):
    radix = _FakeHybridRadixCache()
    short_req = _FakeHybridReq(req_id=1, input_len=8192, block_hashs=[100 + i for i in range(16)], cur_kv_len=0)
    long_req = _FakeHybridReq(req_id=2, input_len=65536, block_hashs=[200 + i for i in range(128)], cur_kv_len=0)
    long_req.fit_prefill_chunk = lambda rem, can_alloc: (
        long_req.cur_kv_len + min(rem, long_req.shm_req.input_len - long_req.cur_kv_len),
        min(rem, long_req.shm_req.input_len - long_req.cur_kv_len),
        min(rem, long_req.shm_req.input_len - long_req.cur_kv_len),
    )

    backend = _make_fake_backend(monkeypatch, [short_req, long_req], radix, enable_coalesce=True, max_wait_s=15.0)
    backend.prefill_partial_first_min_tokens = 2048
    monkeypatch.setattr(g_infer_context, "get_can_alloc_token_num", lambda: 1_000_000)
    monkeypatch.setattr(g_infer_context, "filter_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "pause_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "recover_paused_reqs", MagicMock())

    # Only 512 tokens left after short_req (< 2048): long_req MUST NOT start a tiny 512-tok chunk.
    backend.batch_max_tokens = 8192 + 512
    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[1, 2], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs] == [1]
    assert long_req._prefill_started is False

    # With >= 2048 tokens remaining, long_req IS admitted cleanly.
    short_req2 = _FakeHybridReq(req_id=0, input_len=8192, block_hashs=[300 + i for i in range(16)], cur_kv_len=0)
    g_infer_context.requests_mapping[0] = short_req2
    backend.batch_max_tokens = 8192 + 2048
    prefill_reqs2, _, _ = backend._get_classed_reqs(
        req_ids=[0, 2], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert {r.req_id for r in prefill_reqs2} == {0, 2}
    assert long_req._prefill_started is True


def test_coalesce_queued_replacement_leader_cannot_bypass_hard_max_wait(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mode_backend.base_backend.time.monotonic",
        lambda: now[0],
    )
    radix = _FakeHybridRadixCache()
    shared_hashes = [8500 + i for i in range(128)]
    leader1 = _FakeHybridReq(req_id=1, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)
    leader2 = _FakeHybridReq(req_id=2, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)
    follower = _FakeHybridReq(req_id=3, input_len=65536, block_hashs=shared_hashes, cur_kv_len=0)

    backend = _make_fake_backend(
        monkeypatch, [leader1, leader2, follower], radix, enable_coalesce=True, max_wait_s=10.0
    )
    backend.prefill_coalesce_hard_max_wait_s = 25.0
    backend.batch_max_tokens = 16384
    monkeypatch.setattr(g_infer_context, "get_can_alloc_token_num", lambda: 1_000_000)
    monkeypatch.setattr(g_infer_context, "filter_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "pause_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "recover_paused_reqs", MagicMock())

    # t=1000: leader1 admitted, follower starts waiting (_coalesce_first_start_time=1000.0).
    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[1, 3], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs] == [1]
    assert follower._coalesce_first_start_time == 1000.0

    # t=1026: leader1 gone, queued unstarted leader2 appears ahead of follower.
    # Follower already exceeded hard_max_wait_s=25s -> MUST NOT defer behind queued leader2!
    now[0] = 1026.0
    idx = backend._build_inflight_leader_index([leader2, follower])
    assert backend._should_defer_coalesced_follower(follower, idx, now=1026.0) is False
    assert follower._coalesce_expired_leader_id == 2


def test_partial_first_min_tokens_enforced_after_fit_prefill_chunk_shrink(monkeypatch):
    radix = _FakeHybridRadixCache()
    short_req = _FakeHybridReq(req_id=1, input_len=8192, block_hashs=[400 + i for i in range(16)], cur_kv_len=0)
    long_req = _FakeHybridReq(req_id=2, input_len=65536, block_hashs=[500 + i for i in range(128)], cur_kv_len=0)
    # Simulate fit_prefill_chunk shrinking below min_partial_first (e.g. indivisible media span at tok 512).
    long_req.fit_prefill_chunk = lambda rem, can_alloc: (512, 512, 512)

    backend = _make_fake_backend(monkeypatch, [short_req, long_req], radix, enable_coalesce=True, max_wait_s=15.0)
    backend.prefill_partial_first_min_tokens = 2048
    monkeypatch.setattr(g_infer_context, "get_can_alloc_token_num", lambda: 1_000_000)
    monkeypatch.setattr(g_infer_context, "filter_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "pause_reqs", MagicMock())
    monkeypatch.setattr(g_infer_context, "recover_paused_reqs", MagicMock())

    # remaining=4096 >= 2048, but fit_prefill_chunk shrinks to 512 < 2048 -> skipped when batch non-empty.
    backend.batch_max_tokens = 8192 + 4096
    prefill_reqs, _, _ = backend._get_classed_reqs(
        req_ids=[1, 2], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs] == [1]
    assert long_req._prefill_started is False

    # Empty batch (len(prefill_reqs) == 0) is exempt so progress is guaranteed.
    prefill_reqs_empty, _, _ = backend._get_classed_reqs(
        req_ids=[2], no_decode=True, strict_prefill=True, leased_req_indices=set()
    )
    assert [r.req_id for r in prefill_reqs_empty] == [2]
    assert long_req._prefill_started is True
