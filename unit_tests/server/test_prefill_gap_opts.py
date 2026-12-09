"""Unit tests for Prefill inter-step gap optimizations (two-phase cross-DP fetch, hash caching, SHM timelog, penalty skip)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from lightllm.common.attention_state.allocators import StatePageAllocator
from lightllm.common.req_manager.req_sampling_params import ReqSamplingParamsManager
from lightllm.server.core.objs.token_chunck_hash_list import TokenHashList
from lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache import HybridAttPagedRadixCache
from lightllm.server.router.model_infer import infer_batch
from lightllm.server.router.model_infer.infer_batch import InferReq, get_req_hybrid_block_hashs
from lightllm.server.router.model_infer.mode_backend.dp_backend import dp_shared_kv_trans, impl as dp_impl
from lightllm.utils.profiler import PrefillTimeLog


def _make_hybrid_radix_cache(monkeypatch, hash_page_size=4, big_page_num=2, total_tokens=64):
    monkeypatch.setattr(
        "lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache.SharedArray",
        lambda name, shape, dtype: SimpleNamespace(arr=np.zeros(shape, dtype=dtype)),
    )
    big_alloc = StatePageAllocator(16)
    small_alloc = StatePageAllocator(16)
    full_alloc = SimpleNamespace(can_use_mem_size=total_tokens, free=lambda x: None)
    att_mgr = SimpleNamespace(
        bounded_att_big_page_allocator=big_alloc,
        bounded_att_small_page_allocator=small_alloc,
        full_att_allocator=full_alloc,
    )
    cache = HybridAttPagedRadixCache(
        total_token_num=total_tokens,
        rank_in_node=0,
        hash_page_size=hash_page_size,
        big_page_num=big_page_num,
        att_state_manager=att_mgr,
        hot_pin_min_hits=0,
        hot_pin_max_fraction=0.0,
    )
    return cache, big_alloc, small_alloc, full_alloc


def test_token_hash_list_get_all_exact_parity():
    hl = TokenHashList()
    assert hl.get_all() == []

    for count in (1, 17, 256):
        expected = [
            ((0xFFFFFFFFFFFFFFFF if i == 0 else (i * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) << 64)
            | (0xFFFFFFFFFFFFFFFF if i == count - 1 else (i * 0xBF58476D1CE4E5B9 + 1) & 0xFFFFFFFFFFFFFFFF)
            for i in range(count)
        ]
        hl.clear()
        hl.fill(expected)
        assert hl.get_all() == expected


def test_get_req_hybrid_block_hashs_caches_and_supports_duck_typed_mocks():
    calls = 0

    class _FakeHashList:
        def __init__(self, vals):
            self._vals = list(vals)
            self.size = len(vals)

        def get_all(self):
            nonlocal calls
            calls += 1
            return list(self._vals)

    # Real InferReq caches across repeat calls and invalidates on size change.
    req = InferReq.__new__(InferReq)
    hl = _FakeHashList([11, 22, 33])
    req.shm_req = SimpleNamespace(hybrid_token_hash_list=hl)
    assert get_req_hybrid_block_hashs(req) == [11, 22, 33]
    assert get_req_hybrid_block_hashs(req) == [11, 22, 33]
    assert calls == 1

    hl._vals.append(44)
    hl.size = 4
    assert get_req_hybrid_block_hashs(req) == [11, 22, 33, 44]
    assert calls == 2

    # Duck-typed SimpleNamespace mock (as used in coalescing tests) still works.
    mock_req = SimpleNamespace(shm_req=SimpleNamespace(hybrid_token_hash_list=_FakeHashList([99])))
    assert get_req_hybrid_block_hashs(mock_req) == [99]
    assert calls == 3


def test_hybrid_radix_insert_clones_shm_backed_as_tensor_key(monkeypatch):
    cache, big_alloc, small_alloc, _ = _make_hybrid_radix_cache(monkeypatch, hash_page_size=4, big_page_num=2)
    backing = np.arange(12, dtype=np.int64)
    key = torch.as_tensor(backing, dtype=torch.int64, device="cpu")
    val = torch.arange(12, dtype=torch.int64)
    from sortedcontainers import SortedDict

    bp = big_alloc.alloc(1)[0]
    sp = small_alloc.alloc(1)[0]
    _, leaf = cache.insert(
        key,
        val,
        block_hashs=[10, 20, 30],
        block_state_idxs=[None, None, sp],
        len_to_big_page_id=SortedDict({8: bp}),
    )
    assert leaf is not None
    # Mutating backing SHM buffer after insert must not corrupt stored tree node keys.
    backing[:] = 999
    assert leaf.parent.token_id_key.tolist() == list(range(8))
    assert leaf.token_id_key.tolist() == list(range(8, 12))


def test_probe_prefix_len_by_hashes_read_only_and_small_page_budget(monkeypatch):
    cache, big_alloc, small_alloc, _ = _make_hybrid_radix_cache(monkeypatch, hash_page_size=4, big_page_num=2)
    from sortedcontainers import SortedDict

    bp = big_alloc.alloc(1)[0]
    sp = small_alloc.alloc(1)[0]
    key = torch.arange(12, dtype=torch.int64)
    val = torch.arange(12, dtype=torch.int64)
    _, leaf = cache.insert(
        key,
        val,
        block_hashs=[101, 202, 303],
        block_state_idxs=[None, None, sp],
        len_to_big_page_id=SortedDict({8: bp}),
    )
    big_node = leaf.parent
    t_big_before = big_node.time_id
    t_leaf_before = leaf.time_id

    # Path has 12 unreferenced tokens (big=8 + small=4), need_tokens=4 for small-page copy.
    # Materializing pins 12 tokens -> effective_can_alloc = can_alloc - 12.
    # At threshold can_alloc == 16 -> effective == 4 <= need_tokens(4) -> falls back to big page (8).
    assert (
        cache.probe_prefix_len_by_hashes([101, 202, 303], big_page_is_disable=False, can_alloc_token_num=16)
        == 8
    )
    # Above threshold can_alloc == 17 -> effective == 5 > 4 -> uses small page (12).
    assert (
        cache.probe_prefix_len_by_hashes([101, 202, 303], big_page_is_disable=False, can_alloc_token_num=17)
        == 12
    )
    # Verify read-only: no refcount or LRU timestamp mutation.
    assert big_node.time_id == t_big_before
    assert leaf.time_id == t_leaf_before
    assert big_node.ref_counter == 0 and leaf.ref_counter == 0

    # Once already pinned (ref_counter > 0), pinning adds 0 newly pinned tokens -> can_alloc=5 > 4 suffices.
    cache.add_node_ref_counter(leaf)
    assert (
        cache.probe_prefix_len_by_hashes([101, 202, 303], big_page_is_disable=False, can_alloc_token_num=5)
        == 12
    )
    assert (
        cache.probe_prefix_len_by_hashes([101, 202, 303], big_page_is_disable=False, can_alloc_token_num=4)
        == 8
    )

    # Multimodal span clamping: (6, 14) puts both 12 and 8 strictly inside the media span -> clamps to 0.
    assert (
        cache.probe_prefix_len_by_hashes(
            [101, 202, 303],
            mm_input_spans=[(6, 14)],
            big_page_is_disable=False,
            can_alloc_token_num=100,
        )
        == 0
    )
    # Multimodal span (6, 12): 12 is outside (valid when small-page fits), but fallback big page 8 is inside -> 0.
    assert (
        cache.probe_prefix_len_by_hashes(
            [101, 202, 303],
            mm_input_spans=[(6, 12)],
            big_page_is_disable=False,
            can_alloc_token_num=100,
        )
        == 12
    )
    assert (
        cache.probe_prefix_len_by_hashes(
            [101, 202, 303],
            mm_input_spans=[(6, 12)],
            big_page_is_disable=False,
            can_alloc_token_num=4,
        )
        == 0
    )


def _make_shared_dp_harness(num_ranks: int, dp_size: int, max_req_num: int = 8, big_page_tokens: int = 8, max_big_pages: int = 4):
    """Build in-memory shared arrays and a threading.Barrier simulating multi-rank SHM."""
    shared_req_infos = SimpleNamespace(arr=np.zeros((max_req_num, dp_size, 2), dtype=np.int64))
    shared_req_big_page_ids = SimpleNamespace(arr=np.full((max_req_num, dp_size, max_big_pages), -1, dtype=np.int64))
    shared_probe_kv_lens = SimpleNamespace(arr=np.zeros((max_req_num, dp_size), dtype=np.int64))
    shared_probe_status = SimpleNamespace(arr=np.zeros((num_ranks, 5), dtype=np.int64))
    shared_probe_status.arr[:, 4] = 1 << 30
    shared_phase2_status = SimpleNamespace(arr=np.zeros((num_ranks,), dtype=np.int64))
    shared_phase2_accept = SimpleNamespace(arr=np.zeros((max_req_num, num_ranks), dtype=np.int64))
    barrier = threading.Barrier(num_ranks)
    return {
        "shared_req_infos": shared_req_infos,
        "shared_req_big_page_ids": shared_req_big_page_ids,
        "shared_probe_kv_lens": shared_probe_kv_lens,
        "shared_probe_status": shared_probe_status,
        "shared_phase2_status": shared_phase2_status,
        "shared_phase2_accept": shared_phase2_accept,
        "barrier": barrier,
    }


def _make_dp_mod(harness, backend, dp_rank: int, dp_size: int, node_world_size: int, max_req_num: int = 8, big_page_tokens: int = 8):
    mod = dp_shared_kv_trans.DPKVSharedMoudle.__new__(dp_shared_kv_trans.DPKVSharedMoudle)
    mod.backend = backend
    mod.max_req_num = max_req_num
    mod.dp_size_in_node = dp_size
    mod.node_world_size = node_world_size
    mod.dp_rank_in_node = dp_rank
    mod.big_page_tokens = big_page_tokens
    mod.shared_req_infos = harness["shared_req_infos"]
    mod.shared_req_big_page_ids = harness["shared_req_big_page_ids"]
    mod.shared_probe_kv_lens = harness["shared_probe_kv_lens"]
    mod.shared_probe_status = harness["shared_probe_status"]
    mod.shared_phase2_status = harness["shared_phase2_status"]
    mod.shared_phase2_accept = harness["shared_phase2_accept"]
    mod.sync_node_barrier = lambda: harness["barrier"].wait()
    return mod


def test_two_phase_init_reqs_fast_path_skips_foreign_add_reqs_and_loads_cpu_cache(monkeypatch):
    harness = _make_shared_dp_harness(num_ranks=2, dp_size=2)
    added_by_rank = {0: [], 1: []}
    cpu_loaded_by_rank = {0: [], 1: []}
    filtered_by_rank = {0: [], 1: []}
    kv_trans_calls = []

    reqs = [(101, 0, None, 0), (102, 1, None, 1)]
    errors = []

    def _run_rank(rank: int):
        try:
            backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
            backend.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True, enable_cpu_cache=True)
            backend.dp_rank_in_node = rank
            backend.rank_in_node = rank
            backend.is_master_in_dp = True
            backend.is_hybrid_att_model = True
            backend.support_overlap = False
            backend.node_nccl_group = "nccl"
            backend.prefill_timelog = None
            backend.logger = MagicMock()
            backend._load_cpu_cache_to_reqs = lambda req_ids: cpu_loaded_by_rank[rank].extend(req_ids)
            dp_mod = _make_dp_mod(harness, backend, dp_rank=rank, dp_size=2, node_world_size=2)
            dp_mod.kv_trans = lambda trans_tasks: kv_trans_calls.append((rank, trans_tasks))
            backend.dp_kv_shared_module = dp_mod

            # Local owner has kv_len=16, foreign probe returns 8 (shorter) -> zero candidates!
            local_ctx = SimpleNamespace(
                is_hybrid_att_model=True,
                radix_cache=object(),
                shm_req_manager=object(),
                req_manager=SimpleNamespace(req_list=SimpleNamespace(can_alloc_size=10)),
                att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=StatePageAllocator(8)),
                is_shm_req_cross_dp_fetch_eligible=lambda shm_req: True,
                probe_hybrid_prefix_len_fast=lambda shm_idx, mm: (8, True),
                add_reqs=lambda rs, init_prefix_cache=True: [
                    (
                        added_by_rank[rank].append(r[0]),
                        SimpleNamespace(
                            req_id=r[0],
                            req_idx=rank,
                            cur_kv_len=16,
                            hold_kv_len=16,
                            shm_req=SimpleNamespace(sample_params=SimpleNamespace(disable_prompt_cache=False)),
                        ),
                    )[1]
                    for r in rs
                ],
                _filter=lambda finished_request_ids, modify_shm_finish_state=False: filtered_by_rank[rank].extend(
                    finished_request_ids
                ),
            )
            with patch.object(dp_impl, "g_infer_context", local_ctx):
                # Thread-local patch won't race because we run single-threaded lockstep helper below?
                pass
        except BaseException as exc:
            errors.append(exc)

    # Drive both ranks deterministically via phase methods (no global monkeypatch race across threads).
    b0 = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
    b1 = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
    for r, b in ((0, b0), (1, b1)):
        b.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True, enable_cpu_cache=True)
        b.dp_rank_in_node = r
        b.rank_in_node = r
        b.is_master_in_dp = True
        b.is_hybrid_att_model = True
        b.support_overlap = False
        b.node_nccl_group = "nccl"
        b.prefill_timelog = None
        b.logger = MagicMock()
        b._load_cpu_cache_to_reqs = lambda req_ids, _r=r: cpu_loaded_by_rank[_r].extend(req_ids)
        b.dp_kv_shared_module = _make_dp_mod(harness, b, dp_rank=r, dp_size=2, node_world_size=2)
        b.dp_kv_shared_module.kv_trans = lambda trans_tasks, _r=r: kv_trans_calls.append((_r, trans_tasks))

    # Simulate per-thread g_infer_context dispatch by thread name.
    tls = threading.local()

    class _DispatchCtx:
        def __getattr__(self, name):
            return getattr(tls.ctx, name)

    monkeypatch.setattr(dp_impl, "g_infer_context", _DispatchCtx())
    monkeypatch.setattr(dp_shared_kv_trans, "g_infer_context", _DispatchCtx())

    def _worker(rank: int, backend):
        try:
            tls.ctx = SimpleNamespace(
                is_hybrid_att_model=True,
                radix_cache=object(),
                shm_req_manager=object(),
                req_manager=SimpleNamespace(req_list=SimpleNamespace(can_alloc_size=10)),
                att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=StatePageAllocator(8)),
                is_shm_req_cross_dp_fetch_eligible=lambda shm_req: True,
                probe_hybrid_prefix_len_fast=lambda shm_idx, mm: (8, True),
                add_reqs=lambda rs, init_prefix_cache=True: [
                    (
                        added_by_rank[rank].append(r[0]),
                        SimpleNamespace(
                            req_id=r[0],
                            req_idx=rank,
                            cur_kv_len=16,
                            hold_kv_len=16,
                            shm_req=SimpleNamespace(sample_params=SimpleNamespace(disable_prompt_cache=False)),
                        ),
                    )[1]
                    for r in rs
                ],
                _filter=lambda finished_request_ids, modify_shm_finish_state=False: filtered_by_rank[rank].extend(
                    finished_request_ids
                ),
            )
            res = backend._init_reqs(reqs)
            assert res == [101 if rank == 0 else 102]
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=_worker, args=(0, b0))
    t1 = threading.Thread(target=_worker, args=(1, b1))
    t0.start()
    t1.start()
    t0.join(timeout=5)
    t1.join(timeout=5)
    assert not errors
    # Only local owned requests were materialized; zero foreign add_reqs, zero _filter, zero kv_trans.
    assert added_by_rank == {0: [101], 1: [102]}
    assert filtered_by_rank == {0: [], 1: []}
    assert kv_trans_calls == []
    # Shared epilogue still executed CPU cache load for local requests (Astra F4).
    assert cpu_loaded_by_rank == {0: [101], 1: [102]}


def test_two_phase_phase2_preserves_phase1_matrix_f1_and_transfers(monkeypatch):
    harness = _make_shared_dp_harness(num_ranks=2, dp_size=2, big_page_tokens=8, max_big_pages=4)
    tls = threading.local()

    class _DispatchCtx:
        def __getattr__(self, name):
            return getattr(tls.ctx, name)

    monkeypatch.setattr(dp_impl, "g_infer_context", _DispatchCtx())
    monkeypatch.setattr(dp_shared_kv_trans, "g_infer_context", _DispatchCtx())
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: harness["barrier"].wait())

    reqs = [(201, 0, None, 0)]  # owned by DP 0, longer prefix on DP 1 (16 vs 0)
    kv_trans_seen = {}
    filtered = {0: [], 1: []}
    probe_snapshot_on_delayed_reader = []
    phase2_published_evt = threading.Event()
    errors = []

    def _make_backend(rank: int):
        b = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
        b.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True, enable_cpu_cache=False)
        b.dp_rank_in_node = rank
        b.rank_in_node = rank
        b.is_master_in_dp = True
        b.is_hybrid_att_model = True
        b.support_overlap = False
        b.node_nccl_group = "nccl"
        b.prefill_timelog = None
        b.logger = MagicMock()
        b._copy_req_token_indexes_to_gpu = lambda rs: None
        b.dp_req_to_token_indices = {
            0: torch.arange(64, dtype=torch.int32).view(2, 32),
            1: torch.arange(64, dtype=torch.int32).view(2, 32),
        }
        b.model = SimpleNamespace(
            att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=StatePageAllocator(8))
        )
        dp_mod = _make_dp_mod(harness, b, dp_rank=rank, dp_size=2, node_world_size=2, big_page_tokens=8)

        orig_fill_cand = dp_mod.fill_candidate_reqs_info

        def _wrapped_fill_cand(cand_reqs):
            orig_fill_cand(cand_reqs)
            if rank == 1:
                phase2_published_evt.set()

        dp_mod.fill_candidate_reqs_info = _wrapped_fill_cand
        orig_select = dp_mod.select_phase1_candidates

        def _delayed_select(rs):
            if rank == 0:
                # Delay rank 0 until rank 1 has ALREADY written Phase-2 shared_req_infos!
                phase2_published_evt.wait(timeout=2.0)
                probe_snapshot_on_delayed_reader.append(harness["shared_probe_kv_lens"].arr[0].tolist())
            return orig_select(rs)

        dp_mod.select_phase1_candidates = _delayed_select
        dp_mod.kv_trans = lambda trans_tasks, _r=rank: kv_trans_seen.setdefault(_r, trans_tasks)
        b.dp_kv_shared_module = dp_mod
        return b

    b0, b1 = _make_backend(0), _make_backend(1)

    def _worker(rank: int, backend):
        try:
            def _add_reqs(rs, init_prefix_cache=True):
                out = []
                for r in rs:
                    kv_len = 0 if rank == 0 else 16
                    req = SimpleNamespace(
                        req_id=r[0],
                        req_idx=1 if rank == 1 else 0,
                        cur_kv_len=kv_len,
                        hold_kv_len=kv_len,
                        shared_kv_node=object() if rank == 1 else None,
                        hybrid_len_to_big_page_id={},
                        get_cur_total_len=lambda: 32,
                        kv_cache_alloc_need=lambda target: target,
                        alloc_kv_mem=lambda n: torch.arange(n, dtype=torch.int32),
                        shm_req=SimpleNamespace(sample_params=SimpleNamespace(disable_prompt_cache=False)),
                    )
                    out.append(req)
                return out

            tls.ctx = SimpleNamespace(
                is_hybrid_att_model=True,
                radix_cache=SimpleNamespace(get_big_page_ids_by_node=lambda node: [3, 4]),
                shm_req_manager=object(),
                req_manager=SimpleNamespace(req_list=SimpleNamespace(can_alloc_size=10)),
                att_state_manager=backend.model.att_state_manager,
                get_can_alloc_token_num=lambda: 64,
                is_shm_req_cross_dp_fetch_eligible=lambda shm_req: True,
                probe_hybrid_prefix_len_fast=lambda shm_idx, mm: (16, True),
                add_reqs=_add_reqs,
                _filter=lambda finished_request_ids, modify_shm_finish_state=False: filtered[rank].extend(
                    finished_request_ids
                ),
            )
            backend._init_reqs(reqs)
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=_worker, args=(0, b0))
    t1 = threading.Thread(target=_worker, args=(1, b1))
    t0.start()
    t1.start()
    t0.join(timeout=5)
    t1.join(timeout=5)
    assert not errors
    # Delayed reader still observed exact Phase-1 probe matrix [0, 16] even after Phase 2 wrote shared_req_infos!
    assert probe_snapshot_on_delayed_reader == [[0, 16]]
    assert len(kv_trans_seen[0]) == 1
    assert kv_trans_seen[0][0].src_dp_rank == 1
    assert kv_trans_seen[0][0].src_big_page_ids == [3, 4]
    assert kv_trans_seen[1] == []
    # Temporary source InferReq on DP 1 was cleaned up; owner DP 0 never filtered.
    assert filtered == {0: [], 1: [201]}


def test_two_phase_multishard_disagreement_prevents_partial_owner_mutation_f3():
    # 2 DP replicas x 2 TP shards = 4 ranks (ranks 0,1 -> DP 0; ranks 2,3 -> DP 1).
    harness = _make_shared_dp_harness(num_ranks=4, dp_size=2, big_page_tokens=8, max_big_pages=4)
    # Candidate 0: owner DP 0 (cur_kv_len=0), src DP 1 (actual_src_len=16, big pages [5, 6]).
    harness["shared_req_infos"].arr[0, 1] = [16, 1]
    harness["shared_req_big_page_ids"].arr[0, 1, :2] = [5, 6]

    candidates = [(0, (301, 0, None, 0), 0, 1)]
    agreed_by_rank = {}
    errors = []

    tls = threading.local()

    class _DispatchCtx:
        def __getattr__(self, name):
            return getattr(tls.ctx, name)

    with patch.object(dp_shared_kv_trans, "g_infer_context", _DispatchCtx()):
        def _worker(rank: int):
            try:
                dp_rank = rank // 2
                # Shard 0 of DP 0 has plenty of tokens (64), shard 1 of DP 0 has only 8 (< 16 needed)!
                can_alloc = 8 if rank == 1 else 64
                big_alloc = StatePageAllocator(8)
                backend = SimpleNamespace(
                    is_hybrid_att_model=True,
                    is_master_in_dp=(rank % 2 == 0),
                    model=SimpleNamespace(att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=big_alloc)),
                )
                dp_mod = _make_dp_mod(harness, backend, dp_rank=dp_rank, dp_size=2, node_world_size=4, big_page_tokens=8)
                tls.ctx = SimpleNamespace(get_can_alloc_token_num=lambda: can_alloc)
                owner_req = SimpleNamespace(
                    cur_kv_len=0,
                    hold_kv_len=0,
                    get_cur_total_len=lambda: 32,
                    kv_cache_alloc_need=lambda target: target,
                )
                src_req = SimpleNamespace(
                    req_idx=1,
                    cur_kv_len=16,
                    shared_kv_node=None,
                    hybrid_len_to_big_page_id={8: 5, 16: 6},
                )
                cand_reqs = [owner_req if dp_rank == 0 else src_req]
                agreed_by_rank[rank] = dp_mod.vote_phase2_candidate_acceptance(
                    cand_reqs, candidates, rank_in_node=rank
                )
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

    assert not errors
    # Every shard across both DP replicas agrees to reject candidate 0 because shard 1 lacked capacity.
    assert agreed_by_rank == {0: [False], 1: [False], 2: [False], 3: [False]}


def test_two_phase_excludes_capture_requests_f7():
    ctx_normal = infer_batch.InferenceContext()
    ctx_normal.args = SimpleNamespace(enable_return_routed_experts=False)
    ctx_routed_global = infer_batch.InferenceContext()
    ctx_routed_global.args = SimpleNamespace(enable_return_routed_experts=True)

    eligible_shm = SimpleNamespace(
        sample_params=SimpleNamespace(disable_prompt_cache=False, prompt_logprobs=-1, return_routed_experts=False)
    )
    logprob_shm = SimpleNamespace(
        sample_params=SimpleNamespace(disable_prompt_cache=False, prompt_logprobs=5, return_routed_experts=False)
    )
    routed_shm = SimpleNamespace(
        sample_params=SimpleNamespace(disable_prompt_cache=False, prompt_logprobs=-1, return_routed_experts=True)
    )
    disabled_shm = SimpleNamespace(
        sample_params=SimpleNamespace(disable_prompt_cache=True, prompt_logprobs=-1, return_routed_experts=False)
    )
    assert ctx_normal.is_shm_req_cross_dp_fetch_eligible(eligible_shm) is True
    assert ctx_normal.is_shm_req_cross_dp_fetch_eligible(logprob_shm) is False
    assert ctx_normal.is_shm_req_cross_dp_fetch_eligible(routed_shm) is False
    assert ctx_normal.is_shm_req_cross_dp_fetch_eligible(disabled_shm) is False
    # Global --enable_return_routed_experts must exclude ordinary SamplingParams too (Astra F5).
    assert ctx_routed_global.is_shm_req_cross_dp_fetch_eligible(eligible_shm) is False


def test_prefill_timelog_begin_uses_shm_collective():
    gather_calls = []

    class _FakeShm:
        world_size = 4

        def all_gather_int64(self, local_np, out):
            gather_calls.append(int(local_np[0]))
            out[:, 0] = [int(local_np[0]), 4096, 8192, 0]
            return out

    tl = PrefillTimeLog(every=1, rank=0, dp_size=4)
    with patch("torch.distributed.all_gather", side_effect=AssertionError("must not call Gloo when SHM is present")):
        ctx = tl.begin(local_tokens=8192, dp_control_group="gloo", shm_collective=_FakeShm())
    assert gather_calls == [8192]
    assert ctx["dp_toks"] == [8192, 4096, 8192, 0]
    assert ctx["dp_gathered"] is True


def test_try_read_new_reqs_progressive_publish_gating_f6():
    publish_calls = []
    read_calls = []

    def _make_backend(reqs_ready: bool, peer_fetch: bool):
        b = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
        b.args = SimpleNamespace(enable_dp_prompt_cache_fetch=peer_fetch)
        b.is_master_in_node = True
        b.is_master_in_dp = True
        b.is_pd_mode = False
        b.prefill_timelog = None
        b.enable_prefill_progressive_radix_publish = True
        b.enable_prefill_cross_dp_rematch = False
        b._cross_dp_epoch_shm = None
        b.shm_reqs_io_buffer = SimpleNamespace(is_ready=lambda: reqs_ready)
        b._shm_node_io = SimpleNamespace(broadcast_int64=lambda buf, src=0, out=None: out)
        b._progressive_publish_ready_reqs = lambda: publish_calls.append("publish")
        b._read_reqs_buffer_and_init_reqs = lambda: read_calls.append("read")
        return b

    # 1) No arrivals, cross_dp_rematch off -> skips redundant early scan.
    _make_backend(reqs_ready=False, peer_fetch=True)._try_read_new_reqs_normal()
    assert publish_calls == [] and read_calls == []

    # 2) Arrival batch with peer fetch enabled -> publishes BEFORE _read_reqs_buffer_and_init_reqs.
    events = []
    b2 = _make_backend(reqs_ready=True, peer_fetch=True)
    b2._progressive_publish_ready_reqs = lambda: events.append("publish")
    b2._read_reqs_buffer_and_init_reqs = lambda: events.append("read")
    b2._try_read_new_reqs_normal()
    assert events == ["publish", "read"]

    # 3) Arrival batch with peer fetch DISABLED -> still publishes BEFORE _read_reqs_buffer_and_init_reqs
    # so local followers see newly completed big pages immediately (Astra F6).
    events_local = []
    b3 = _make_backend(reqs_ready=True, peer_fetch=False)
    b3._progressive_publish_ready_reqs = lambda: events_local.append("publish")
    b3._read_reqs_buffer_and_init_reqs = lambda: events_local.append("read")
    b3._try_read_new_reqs_normal()
    assert events_local == ["publish", "read"]


def test_add_reqs_unwinds_slot_when_constructor_fails_f2():
    freed = []
    ctx = infer_batch.InferenceContext()
    ctx.requests_mapping = {}
    ctx.infer_req_ids = []
    ctx.vocab_size = 128
    ctx.req_manager = SimpleNamespace(alloc=lambda: 7, free=lambda idxs: freed.extend(idxs))
    with patch.object(infer_batch, "InferReq", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            ctx.add_reqs([(999, 0, None, 0)])
    assert freed == [7]
    assert 999 not in ctx.requests_mapping

    # Exhausted allocator raises cleanly before constructing InferReq.
    ctx.req_manager = SimpleNamespace(alloc=lambda: None, free=lambda idxs: freed.extend(idxs))
    with pytest.raises(RuntimeError, match="exhausted"):
        ctx.add_reqs([(1000, 0, None, 0)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_penalty_counter_skip_neutral_and_clear_non_neutral_gpu():
    from lightllm.common.basemodel.triton_kernel.post_process.apply_penalty_gpu_cache import apply_penalty_gpu_cache

    vocab_size = 4096
    with patch(
        "lightllm.common.req_manager.req_sampling_params.get_env_start_args",
        return_value=SimpleNamespace(
            penalty_counter_mode="gpu_counter",
            mtp_step=0,
            mtp_dynamic_verify=False,
            output_constraint_mode="none",
            model_dir="dummy",
        ),
    ), patch("lightllm.common.req_manager.req_sampling_params.get_vocab_size", return_value=vocab_size), patch(
        "lightllm.common.req_manager.req_sampling_params.enable_thinking_budget", return_value=False
    ):
        mgr = ReqSamplingParamsManager(max_request_num=4)

    # Dirty row 0 simulating prior request output counts.
    mgr.req_to_out_token_id_counter[0].fill_(42)

    # Neutral request (presence=0, freq=0, rep=1) skips zeroing row 0, and kernel leaves logits exact.
    neutral_req = SimpleNamespace(
        req_idx=0,
        get_last_gen_token=lambda: 1,
        sampling_param=SimpleNamespace(
            shm_param=SimpleNamespace(
                presence_penalty=0.0,
                frequency_penalty=0.0,
                repetition_penalty=1.0,
                exponential_decay_length_penalty=SimpleNamespace(to_tuple=lambda: (0, 1.0)),
                input_penalty=False,
            )
        ),
    )
    mgr.init_req_sampling_params(neutral_req)
    assert int(mgr.req_to_out_token_id_counter[0, 0].item()) == 42

    logits = torch.randn((1, vocab_size), dtype=torch.float32, device="cuda")
    logits_ref = logits.clone()
    b_req_idx = torch.tensor([0], dtype=torch.int32, device="cuda")
    b_len_pen = torch.tensor([0], dtype=torch.int32, device="cuda")
    b_mask_eos = torch.tensor([0], dtype=torch.int32, device="cuda")
    eos_ids = torch.tensor([2], dtype=torch.int64, device="cuda")
    apply_penalty_gpu_cache(logits, b_req_idx, b_len_pen, b_mask_eos, eos_ids, mgr)
    torch.testing.assert_close(logits, logits_ref, rtol=0.0, atol=0.0)

    # Subsequent non-neutral request reusing slot 0 MUST zero row 0 and apply penalties cleanly.
    pen_req = SimpleNamespace(
        req_idx=0,
        get_last_gen_token=lambda: 1,
        sampling_param=SimpleNamespace(
            shm_param=SimpleNamespace(
                presence_penalty=0.5,
                frequency_penalty=0.25,
                repetition_penalty=1.0,
                exponential_decay_length_penalty=SimpleNamespace(to_tuple=lambda: (0, 1.0)),
                input_penalty=False,
            )
        ),
    )
    mgr.init_req_sampling_params(pen_req)
    assert int(mgr.req_to_out_token_id_counter[0].sum().item()) == 0
    mgr.req_to_out_token_id_counter[0, 10] = 2
    logits2 = torch.ones((1, vocab_size), dtype=torch.float32, device="cuda") * 5.0
    apply_penalty_gpu_cache(logits2, b_req_idx, b_len_pen, b_mask_eos, eos_ids, mgr)
    assert abs(float(logits2[0, 10].item()) - (5.0 - 2 * 0.25 - 0.5)) < 1e-5
    assert abs(float(logits2[0, 11].item()) - 5.0) < 1e-5


def test_two_phase_source_shard_mismatch_rejects_candidate_astra_f1():
    # 2 DP replicas x 2 shards = 4 ranks (ranks 0,1 -> DP 0 owner; ranks 2,3 -> DP 1 source).
    # Source master (rank 2) restored small-page tail (cur_kv_len=20), sibling (rank 3) fell back to big page (16).
    harness = _make_shared_dp_harness(num_ranks=4, dp_size=2, big_page_tokens=8, max_big_pages=4)
    harness["shared_req_infos"].arr[0, 1] = [20, 3]
    harness["shared_req_big_page_ids"].arr[0, 1, :2] = [5, 6]
    candidates = [(0, (401, 0, None, 0), 0, 1)]
    agreed_by_rank = {}
    errors = []
    tls = threading.local()

    class _DispatchCtx:
        def __getattr__(self, name):
            return getattr(tls.ctx, name)

    with patch.object(dp_shared_kv_trans, "g_infer_context", _DispatchCtx()):
        def _worker(rank: int):
            try:
                dp_rank = rank // 2
                big_alloc = StatePageAllocator(8)
                backend = SimpleNamespace(
                    is_hybrid_att_model=True,
                    is_master_in_dp=(rank % 2 == 0),
                    model=SimpleNamespace(att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=big_alloc)),
                )
                dp_mod = _make_dp_mod(harness, backend, dp_rank=dp_rank, dp_size=2, node_world_size=4, big_page_tokens=8)
                tls.ctx = SimpleNamespace(get_can_alloc_token_num=lambda: 64)
                if dp_rank == 0:
                    req = SimpleNamespace(
                        cur_kv_len=0,
                        hold_kv_len=0,
                        get_cur_total_len=lambda: 32,
                        kv_cache_alloc_need=lambda target: target,
                    )
                else:
                    # Rank 2 (source master) has 20; Rank 3 (source sibling) fell back to 16!
                    req = SimpleNamespace(
                        req_idx=3,
                        cur_kv_len=20 if rank == 2 else 16,
                        shared_kv_node=None,
                        hybrid_len_to_big_page_id={8: 5, 16: 6},
                    )
                agreed_by_rank[rank] = dp_mod.vote_phase2_candidate_acceptance(
                    [req], candidates, rank_in_node=rank
                )
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

    assert not errors
    assert agreed_by_rank == {0: [False], 1: [False], 2: [False], 3: [False]}


def test_two_phase_stage_failure_rolls_back_owner_allocations_astra_f2():
    harness = _make_shared_dp_harness(num_ranks=2, dp_size=2, big_page_tokens=8, max_big_pages=4)
    harness["shared_req_infos"].arr[0, 1] = [16, 2]
    harness["shared_req_big_page_ids"].arr[0, 1, :2] = [3, 4]
    candidates = [(0, (501, 0, None, 0), 0, 1)]

    freed_tokens = []
    big_alloc = StatePageAllocator(4)
    init_big_free = big_alloc.free_count
    backend = SimpleNamespace(
        is_hybrid_att_model=True,
        is_master_in_dp=True,
        dp_req_to_token_indices={1: torch.arange(64, dtype=torch.int32).view(2, 32)},
        model=SimpleNamespace(att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=big_alloc)),
    )
    dp_mod = _make_dp_mod(harness, backend, dp_rank=0, dp_size=2, node_world_size=2, big_page_tokens=8)

    tok_idx = SimpleNamespace(token_index_len=0, gpu_index_submitted_len=0)

    def _alloc_kv(n):
        tok_idx.token_index_len += n
        owner_req.hold_kv_len += n
        return torch.arange(100, 100 + n, dtype=torch.int32)

    owner_req = SimpleNamespace(
        req_id=501,
        cur_kv_len=0,
        hold_kv_len=0,
        token_index=tok_idx,
        get_cur_total_len=lambda: 32,
        kv_cache_alloc_need=lambda target: target,
        alloc_kv_mem=_alloc_kv,
    )
    fake_ctx = SimpleNamespace(
        att_state_manager=SimpleNamespace(
            full_att_allocator=SimpleNamespace(free=lambda t: freed_tokens.extend(t.tolist()))
        )
    )
    staged = []
    # Force big-page allocation failure AFTER token allocation succeeded.
    with patch.object(dp_shared_kv_trans, "g_infer_context", fake_ctx), patch.object(
        big_alloc, "alloc", return_value=None
    ):
        with pytest.raises(RuntimeError, match="big page allocation failed"):
            dp_mod.build_accepted_kv_trans_tasks([owner_req], candidates, [True], staged_allocs=staged)
        assert owner_req.hold_kv_len == 16
        dp_mod.rollback_staged_kv_trans_allocs(staged)

    assert owner_req.hold_kv_len == 0
    assert tok_idx.token_index_len == 0
    assert tok_idx.gpu_index_submitted_len == 0
    assert freed_tokens == list(range(100, 116))
    assert big_alloc.free_count == init_big_free


def test_add_reqs_partial_failure_rolls_back_earlier_admitted_reqs_astra_f3():
    free_slots = [0, 1]
    returned_shm = []
    ctx = infer_batch.InferenceContext()
    ctx.requests_mapping = {}
    ctx.infer_req_ids = []
    ctx.vocab_size = 128
    ctx.is_hybrid_att_model = False
    ctx.req_manager = SimpleNamespace(
        alloc=lambda: free_slots.pop(0) if free_slots else None,
        free=lambda idxs: free_slots.extend(idxs),
    )
    ctx.shm_req_manager = SimpleNamespace(put_back_req_obj=lambda s: returned_shm.append(s))
    ctx.att_state_manager = SimpleNamespace(full_att_allocator=SimpleNamespace(free=lambda t: None))

    call_n = {"count": 0}

    def _fake_infer_req(req_id, req_idx, shm_index, **kwargs):
        call_n["count"] += 1
        if call_n["count"] == 2:
            raise RuntimeError("second req boom")
        return SimpleNamespace(
            req_id=req_id,
            req_idx=req_idx,
            shm_req=SimpleNamespace(shm_index=shm_index, finish_status="untouched"),
            shared_kv_node=None,
            hold_kv_len=0,
            token_index=SimpleNamespace(get_free_token_indexes=lambda a, b: torch.empty(0, dtype=torch.int32)),
        )

    with patch.object(infer_batch, "InferReq", side_effect=_fake_infer_req):
        with pytest.raises(RuntimeError, match="second req boom"):
            ctx.add_reqs([(10, 0, None, 0), (11, 1, None, 0)])

    assert ctx.requests_mapping == {}
    assert ctx.infer_req_ids == []
    assert sorted(free_slots) == [0, 1]
    assert len(returned_shm) == 1
    assert returned_shm[0].shm_index == 0
    assert returned_shm[0].finish_status == "untouched"


def test_hybrid_match_small_page_restore_failure_releases_tail_and_ref_astra_f4(monkeypatch):
    from sortedcontainers import SortedDict

    radix, big_alloc, small_alloc, _ = _make_hybrid_radix_cache(
        monkeypatch, hash_page_size=4, big_page_num=2, total_tokens=64
    )

    class _TrackFullAlloc:
        def __init__(self, cap):
            self._free = list(range(cap))

        @property
        def can_alloc_size(self):
            return len(self._free)

        @property
        def can_use_mem_size(self):
            return len(self._free)

        def alloc(self, n):
            out = self._free[:n]
            del self._free[:n]
            return torch.tensor(out, dtype=torch.int32)

        def free(self, t):
            self._free.extend(t.tolist())

    full_alloc = _TrackFullAlloc(64)
    radix.att_state_manager.full_att_allocator = full_alloc

    hashes = [11, 22, 33]
    val = full_alloc.alloc(12)
    radix.insert(
        torch.arange(12, dtype=torch.int64),
        val,
        block_hashs=hashes,
        block_state_idxs=[None, None, small_alloc.alloc(1)[0]],
        len_to_big_page_id=SortedDict({8: big_alloc.alloc(1)[0]}),
    )
    free_before = full_alloc.can_alloc_size
    small_leaf = radix.root_node.children[22].children[33]
    assert small_leaf.ref_counter == 0

    req = object.__new__(infer_batch.InferReq)
    req.args = SimpleNamespace(
        linear_att_hash_page_size=4,
        linear_att_page_block_num=2,
        max_req_total_len=64,
        page_size=4,
    )
    req.req_idx = 0
    req.dp_rank_in_node = 0
    req.cur_kv_len = 0
    req.hold_kv_len = 0
    req.shared_kv_node = None
    req.tail_small_page_buffer_id = None
    req.mm_input_spans = ()
    req.sampling_param = SimpleNamespace(
        disable_prompt_cache=False, shm_param=SimpleNamespace(disable_prompt_cache=False)
    )
    thl = TokenHashList()
    thl.fill(hashes)
    req.shm_req = SimpleNamespace(
        hybrid_token_hash_list=thl,
        shm_prompt_ids=SimpleNamespace(arr=np.arange(16, dtype=np.int64)),
        input_len=16,
        shm_cur_kv_len=0,
        prompt_cache_len=0,
    )
    req._hybrid_block_hashs_cache = None
    req._hybrid_block_hashs_size = -1
    req.get_cur_total_len = lambda: 16
    req.token_index = SimpleNamespace(reset=lambda: None, append_token_indexes=lambda t: None)
    req.prompt_selected_logprobs = SimpleNamespace(copy_capture_slots_if_needed=lambda **kw: None)
    req._restore_attention_page = lambda node, kind: (_ for _ in ()).throw(RuntimeError("restore boom"))

    fake_ctx = SimpleNamespace(
        backend=None,
        is_hybrid_att_model=True,
        radix_cache=radix,
        att_state_manager=SimpleNamespace(
            full_att_allocator=full_alloc,
            copy_full_att_tokens=lambda src, dst: None,
        ),
        get_can_alloc_token_num=lambda: full_alloc.can_alloc_size,
    )
    with patch.object(infer_batch, "g_infer_context", fake_ctx), patch.object(
        torch.Tensor, "to", lambda self, *a, **kw: self
    ):
        with pytest.raises(RuntimeError, match="restore boom"):
            req._hybrid_match_radix_cache()

    assert full_alloc.can_alloc_size == free_before
    assert small_leaf.ref_counter == 0
    assert req.shared_kv_node is None
    assert req.hold_kv_len == 0


def test_phase1_selects_longest_feasible_peer_when_top_peer_exhausted_astra_f7():
    harness = _make_shared_dp_harness(num_ranks=3, dp_size=3, big_page_tokens=8, max_big_pages=8)
    backend = SimpleNamespace(is_hybrid_att_model=True, is_master_in_dp=True)
    dp_mod = _make_dp_mod(harness, backend, dp_rank=0, dp_size=3, node_world_size=3, big_page_tokens=8)

    # Request owned by DP 0 (probed 0); DP 1 and DP 2 both probed 16.
    harness["shared_probe_kv_lens"].arr[0, :] = [0, 16, 16]
    # DP 1 has 0 free slots, DP 2 has 1 free slot; DP 0 has 4 free big pages.
    harness["shared_probe_status"].arr[0] = [0, 4, 4, 0, 1024]
    harness["shared_probe_status"].arr[1] = [1, 0, 4, 0, 1024]
    harness["shared_probe_status"].arr[2] = [2, 1, 4, 0, 1024]

    max_err, cands = dp_mod.select_phase1_candidates([(701, 0, None, 0)])
    assert max_err == 0
    assert len(cands) == 1
    assert cands[0][2] == 0  # owner_dp
    assert cands[0][3] == 2  # fell back to feasible peer DP 2 instead of skipping


def test_service_shm_concurrent_ordinary_shm_still_tracks_resource_astra_f8(monkeypatch):
    from multiprocessing import resource_tracker, shared_memory
    from lightllm.utils.shm_utils import ServiceSharedMemory

    service_entered = threading.Event()
    release_service = threading.Event()
    registered = []
    orig_register = resource_tracker.register

    def _spy_register(name, rtype):
        registered.append((name, rtype))

    monkeypatch.setattr(resource_tracker, "register", _spy_register)

    def _fake_shm_init(self, name=None, create=False, size=0):
        service_entered.set()
        # Service thread calling register must be suppressed.
        resource_tracker.register("/service_block", "shared_memory")
        assert release_service.wait(5)

    monkeypatch.setattr(shared_memory.SharedMemory, "__init__", _fake_shm_init)

    t_svc = threading.Thread(target=lambda: ServiceSharedMemory(name="svc", create=True, size=16))
    t_svc.start()
    try:
        assert service_entered.wait(5)
        # Ordinary caller on ANOTHER thread during ServiceSharedMemory's window MUST still register!
        resource_tracker.register("/ordinary_block", "shared_memory")
    finally:
        release_service.set()
        t_svc.join(timeout=5)

    assert registered == [("/ordinary_block", "shared_memory")]
    assert resource_tracker.register is _spy_register


def test_phase2_vote_exception_on_source_still_reaches_barrier_astra_r1():
    harness = _make_shared_dp_harness(num_ranks=2, dp_size=2, big_page_tokens=8, max_big_pages=4)
    harness["shared_req_infos"].arr[0, 1] = [16, 1]
    harness["shared_req_big_page_ids"].arr[0, 1, :2] = [3, 4]
    candidates = [(0, (801, 0, None, 0), 0, 1)]
    agreed_by_rank = {}
    errors = []
    tls = threading.local()

    class _DispatchCtx:
        def __getattr__(self, name):
            return getattr(tls.ctx, name)

    with patch.object(dp_shared_kv_trans, "g_infer_context", _DispatchCtx()):
        def _worker(rank: int):
            try:
                big_alloc = StatePageAllocator(8)
                backend = SimpleNamespace(
                    is_hybrid_att_model=True,
                    is_master_in_dp=True,
                    model=SimpleNamespace(att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=big_alloc)),
                )
                dp_mod = _make_dp_mod(harness, backend, dp_rank=rank, dp_size=2, node_world_size=2, big_page_tokens=8)
                if rank == 0:
                    tls.ctx = SimpleNamespace(get_can_alloc_token_num=lambda: 64)
                    req = SimpleNamespace(
                        cur_kv_len=0,
                        hold_kv_len=0,
                        get_cur_total_len=lambda: 32,
                        kv_cache_alloc_need=lambda target: target,
                    )
                else:
                    # Source raises MemoryError during radix page lookup — must NOT strand owner at barrier!
                    tls.ctx = SimpleNamespace(
                        get_can_alloc_token_num=lambda: 64,
                        radix_cache=SimpleNamespace(
                            get_big_page_ids_by_node=lambda node: (_ for _ in ()).throw(MemoryError("oom"))
                        ),
                    )
                    req = SimpleNamespace(
                        req_idx=1,
                        cur_kv_len=16,
                        shared_kv_node=object(),
                        hybrid_len_to_big_page_id={},
                    )
                agreed_by_rank[rank] = dp_mod.vote_phase2_candidate_acceptance(
                    [req], candidates, rank_in_node=rank
                )
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

    assert not errors
    assert agreed_by_rank == {0: [False], 1: [False]}


def test_alloc_kv_mem_append_failure_frees_tokens_and_restores_lengths_astra_r2():
    freed = []

    class _FakeAlloc:
        def alloc(self, n):
            return torch.arange(50, 50 + n, dtype=torch.int32)

        def free(self, t):
            freed.extend(t.tolist())

    class _FailingTokenIndex:
        def __init__(self):
            self.token_index_len = 8
            self.gpu_index_submitted_len = 8

        def append_token_indexes(self, mem_indexes):
            self.token_index_len += mem_indexes.numel()
            raise RuntimeError("pin/copy failed")

    req = object.__new__(infer_batch.InferReq)
    req.args = SimpleNamespace(page_size=4)
    req.hold_kv_len = 8
    req.token_index = _FailingTokenIndex()

    fake_ctx = SimpleNamespace(
        radix_cache=None,
        att_state_manager=SimpleNamespace(full_att_allocator=_FakeAlloc()),
    )
    with patch.object(infer_batch, "g_infer_context", fake_ctx):
        with pytest.raises(RuntimeError, match="pin/copy failed"):
            req.alloc_kv_mem(16)

    assert req.hold_kv_len == 8
    assert req.token_index.token_index_len == 8
    assert req.token_index.gpu_index_submitted_len == 8
    assert freed == list(range(50, 66))


def test_fallback_build_shared_kv_trans_tasks_respects_capture_eligibility_astra_r3():
    harness = _make_shared_dp_harness(num_ranks=2, dp_size=2, big_page_tokens=0, max_big_pages=0)
    # Two requests owned by DP 0 (cur_kv_len=0), peer DP 1 has 16 tokens for both.
    harness["shared_req_infos"].arr[0, 0] = [0, 0]
    harness["shared_req_infos"].arr[0, 1] = [16, 10]
    harness["shared_req_infos"].arr[1, 0] = [0, 1]
    harness["shared_req_infos"].arr[1, 1] = [16, 11]

    backend = SimpleNamespace(
        args=SimpleNamespace(enable_return_routed_experts=False),
        is_hybrid_att_model=True,
        is_master_in_dp=True,
        _shm_dp_kv_trans=SimpleNamespace(barrier=lambda: None),
        dp_req_to_token_indices={1: torch.arange(32 * 32, dtype=torch.int32).view(32, 32)},
    )
    dp_mod = _make_dp_mod(harness, backend, dp_rank=0, dp_size=2, node_world_size=2, big_page_tokens=0)
    dp_mod.shared_req_big_page_ids = None

    ctx = infer_batch.InferenceContext()
    ctx.args = SimpleNamespace(enable_return_routed_experts=False)
    ctx.get_can_alloc_token_num = lambda: 64

    ordinary_req = SimpleNamespace(
        req_id=901,
        cur_kv_len=0,
        hold_kv_len=0,
        shm_req=SimpleNamespace(
            sample_params=SimpleNamespace(disable_prompt_cache=False, prompt_logprobs=-1, return_routed_experts=False)
        ),
        get_cur_total_len=lambda: 32,
        kv_cache_alloc_need=lambda target: target,
        alloc_kv_mem=lambda n: torch.arange(n, dtype=torch.int32),
    )
    capture_req = SimpleNamespace(
        req_id=902,
        cur_kv_len=0,
        hold_kv_len=0,
        shm_req=SimpleNamespace(
            sample_params=SimpleNamespace(disable_prompt_cache=False, prompt_logprobs=3, return_routed_experts=False)
        ),
        get_cur_total_len=lambda: 32,
        kv_cache_alloc_need=lambda target: target,
        alloc_kv_mem=lambda n: torch.arange(n, dtype=torch.int32),
    )

    with patch.object(dp_shared_kv_trans, "g_infer_context", ctx):
        tasks = dp_mod.build_shared_kv_trans_tasks([ordinary_req, capture_req], [0, 0])
    assert [t.dst_req.req_id for t in tasks] == [901]


def test_match_prefix_concat_failure_releases_refs_and_refed_tokens_astra_r4(monkeypatch):
    from sortedcontainers import SortedDict

    radix, big_alloc, small_alloc, _ = _make_hybrid_radix_cache(
        monkeypatch, hash_page_size=4, big_page_num=2, total_tokens=64
    )
    hashes = [101, 102]
    radix.insert(
        torch.arange(8, dtype=torch.int64),
        torch.arange(8, dtype=torch.int64),
        block_hashs=hashes,
        block_state_idxs=[None, None],
        len_to_big_page_id=SortedDict({8: big_alloc.alloc(1)[0]}),
    )
    node = radix.root_node.children[102]
    assert node.ref_counter == 0
    assert int(radix.refed_tokens_num.arr[0]) == 0

    with patch("torch.concat", side_effect=RuntimeError("concat oom")):
        with pytest.raises(RuntimeError, match="concat oom"):
            radix.match_prefix(
                torch.arange(8, dtype=torch.int64),
                block_hashs=hashes,
                update_refs=True,
                return_mem_indexes=True,
            )

    assert node.ref_counter == 0
    assert radix.root_node.ref_counter == 1
    assert int(radix.refed_tokens_num.arr[0]) == 0


def test_phase1_selects_peer_fitting_owner_token_budget_astra_r5():
    harness = _make_shared_dp_harness(num_ranks=3, dp_size=3, big_page_tokens=8, max_big_pages=8)
    backend = SimpleNamespace(
        args=SimpleNamespace(page_size=8),
        is_hybrid_att_model=True,
        is_master_in_dp=True,
    )
    dp_mod = _make_dp_mod(harness, backend, dp_rank=0, dp_size=3, node_world_size=3, big_page_tokens=8)

    # Owner DP 0 has 0 prefix and only 16 allocatable tokens; DP 1 has 32 tokens, DP 2 has 16 tokens.
    harness["shared_probe_kv_lens"].arr[0, :] = [0, 32, 16]
    harness["shared_probe_status"].arr[0] = [0, 4, 8, 0, 16]
    harness["shared_probe_status"].arr[1] = [1, 4, 8, 0, 64]
    harness["shared_probe_status"].arr[2] = [2, 4, 8, 0, 64]

    max_err, cands = dp_mod.select_phase1_candidates([(951, 0, None, 0)])
    assert max_err == 0
    assert len(cands) == 1
    assert cands[0][3] == 2  # picked feasible 16-token peer DP 2 instead of infeasible 32-token DP 1


def test_token_hash_list_bounds_check_astra_r6():
    hl = TokenHashList()
    cap = len(hl.items) // 2
    vals = [i + 1 for i in range(cap)]
    hl.fill(vals)
    assert hl.size == cap
    assert hl.get_all() == vals

    hl.size = cap + 1
    with pytest.raises(ValueError, match="exceeds capacity"):
        hl.get_all()


def test_big_page_restore_failure_with_real_page_cache_index_no_negative_dim_v2_issue1(monkeypatch):
    from sortedcontainers import SortedDict
    from lightllm.server.router.model_infer.req_token_index import PinMemPageCacheReqTokenIndex

    radix, big_alloc, small_alloc, full_alloc = _make_hybrid_radix_cache(
        monkeypatch, hash_page_size=4, big_page_num=2, total_tokens=64
    )
    hashes = [201, 202]
    radix.insert(
        torch.arange(8, dtype=torch.int64),
        torch.arange(8, dtype=torch.int64),
        block_hashs=hashes,
        block_state_idxs=[None, None],
        len_to_big_page_id=SortedDict({8: big_alloc.alloc(1)[0]}),
    )
    big_node = radix.root_node.children[202]
    assert big_node.ref_counter == 0

    req = object.__new__(infer_batch.InferReq)
    req.args = SimpleNamespace(
        linear_att_hash_page_size=4,
        linear_att_page_block_num=2,
        max_req_total_len=64,
        page_size=4,
    )
    req.req_idx = 0
    req.dp_rank_in_node = 0
    req.cur_kv_len = 0
    req.hold_kv_len = 0
    req.shared_kv_node = None
    req.tail_small_page_buffer_id = None
    req.hybrid_len_to_big_page_id = {}
    req.mm_input_spans = ()
    req.sampling_param = SimpleNamespace(
        disable_prompt_cache=False, shm_param=SimpleNamespace(disable_prompt_cache=False)
    )
    thl = TokenHashList()
    thl.fill(hashes)
    req.shm_req = SimpleNamespace(
        hybrid_token_hash_list=thl,
        shm_prompt_ids=SimpleNamespace(arr=np.arange(16, dtype=np.int64)),
        input_len=16,
        shm_cur_kv_len=0,
        prompt_cache_len=0,
    )
    req._hybrid_block_hashs_cache = None
    req._hybrid_block_hashs_size = -1
    req.get_cur_total_len = lambda: 16
    req.req_manager = SimpleNamespace(
        req_to_token_indexs=torch.zeros((2, 64), dtype=torch.int32),
        page_size=4,
    )
    req.token_index = PinMemPageCacheReqTokenIndex(req, index_stream=None)
    if not torch.cuda.is_available():
        orig_empty = torch.empty
        monkeypatch.setattr(
            torch,
            "empty",
            lambda *a, pin_memory=False, **kw: orig_empty(*a, pin_memory=False, **kw),
        )
    req._restore_attention_page = lambda node, kind: (_ for _ in ()).throw(RuntimeError("big restore boom"))

    ctx = infer_batch.InferenceContext()
    ctx.backend = None
    ctx.is_hybrid_att_model = True
    ctx.radix_cache = radix
    ctx.att_state_manager = radix.att_state_manager

    with patch.object(infer_batch, "g_infer_context", ctx):
        with pytest.raises(RuntimeError, match="big restore boom"):
            req._hybrid_match_radix_cache()
        # Simulate InferReq.__init__ cleanup calling _free_req_mem_without_radix_insert:
        # must NOT raise negative-dimension error and radix refcount must already be 0!
        free_list = []
        ctx._free_req_mem_without_radix_insert(free_token_index=free_list, req=req)

    assert big_node.ref_counter == 0
    assert req.shared_kv_node is None
    assert req.cur_kv_len == 0
    assert req.hold_kv_len == 0
    assert req.token_index.token_index_len == 0
    assert len(free_list) == 1 and free_list[0].numel() == 0


def test_cross_dp_eligibility_blocks_server_wide_prompt_logprobs_v2_issue2():
    from lightllm.common.basemodel.logprobs_manager import PromptLogprobsCaptureManager

    ordinary_shm = SimpleNamespace(
        sample_params=SimpleNamespace(disable_prompt_cache=False, prompt_logprobs=-1, return_routed_experts=False)
    )
    ctx_flag = infer_batch.InferenceContext()
    ctx_flag.args = SimpleNamespace(enable_return_routed_experts=False, enable_prompt_logprobs=True)
    assert ctx_flag.is_shm_req_cross_dp_fetch_eligible(ordinary_shm) is False

    ctx_mgr = infer_batch.InferenceContext()
    ctx_mgr.args = SimpleNamespace(enable_return_routed_experts=False, enable_prompt_logprobs=False)
    fake_mgr = SimpleNamespace(is_buffer_initialized=lambda: True)
    with patch.object(PromptLogprobsCaptureManager, "get_instance", return_value=fake_mgr):
        assert ctx_mgr.is_shm_req_cross_dp_fetch_eligible(ordinary_shm) is False

        # Fallback build_shared_kv_trans_tasks also skips ordinary requests when capture buffer is active.
        harness = _make_shared_dp_harness(num_ranks=2, dp_size=2, big_page_tokens=0, max_big_pages=0)
        harness["shared_req_infos"].arr[0, 0] = [0, 0]
        harness["shared_req_infos"].arr[0, 1] = [16, 10]
        backend = SimpleNamespace(
            args=SimpleNamespace(enable_return_routed_experts=False, enable_prompt_logprobs=False),
            is_hybrid_att_model=True,
            is_master_in_dp=True,
            _shm_dp_kv_trans=SimpleNamespace(barrier=lambda: None),
            dp_req_to_token_indices={1: torch.arange(32 * 32, dtype=torch.int32).view(32, 32)},
        )
        dp_mod = _make_dp_mod(harness, backend, dp_rank=0, dp_size=2, node_world_size=2, big_page_tokens=0)
        dp_mod.shared_req_big_page_ids = None
        ctx_mgr.get_can_alloc_token_num = lambda: 64
        req = SimpleNamespace(
            req_id=911,
            cur_kv_len=0,
            hold_kv_len=0,
            shm_req=ordinary_shm,
            get_cur_total_len=lambda: 32,
            kv_cache_alloc_need=lambda target: target,
            alloc_kv_mem=lambda n: torch.arange(n, dtype=torch.int32),
        )
        with patch.object(dp_shared_kv_trans, "g_infer_context", ctx_mgr):
            assert dp_mod.build_shared_kv_trans_tasks([req], [0]) == []


def test_two_phase_prepare_and_copy_failure_rollback_and_lockstep_v2_issue3():
    # Part A: Failure in prepare_kv_trans_batches on owner rank 0 coordinates rollback across both ranks before NCCL barrier.
    harness = _make_shared_dp_harness(num_ranks=2, dp_size=2, big_page_tokens=8, max_big_pages=4)
    errors = []
    nccl_calls = []
    freed_tokens = {0: [], 1: []}
    big_allocs = {0: StatePageAllocator(4), 1: StatePageAllocator(4)}
    reqs = [(921, 0, None, 0)]
    tls = threading.local()

    class _DispatchCtx:
        def __getattr__(self, name):
            return getattr(tls.ctx, name)

    owner_holder = {}
    with patch.object(dp_impl, "g_infer_context", _DispatchCtx()), patch.object(
        dp_shared_kv_trans, "g_infer_context", _DispatchCtx()
    ), patch("torch.distributed.barrier", side_effect=lambda **kw: nccl_calls.append(1)):
        def _worker(rank: int):
            try:
                backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
                backend.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True, enable_cpu_cache=False, page_size=4)
                backend.dp_rank_in_node = rank
                backend.rank_in_node = rank
                backend.is_master_in_dp = True
                backend.is_hybrid_att_model = True
                backend.support_overlap = False
                backend.node_nccl_group = "nccl"
                backend.prefill_timelog = None
                backend.logger = MagicMock()
                backend._copy_req_token_indexes_to_gpu = lambda rs: None
                backend.dp_req_to_token_indices = {
                    0: torch.zeros((4, 32), dtype=torch.int32),
                    1: torch.arange(4 * 32, dtype=torch.int32).view(4, 32),
                }
                backend.model = SimpleNamespace(
                    att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=big_allocs[rank])
                )
                dp_mod = _make_dp_mod(harness, backend, dp_rank=rank, dp_size=2, node_world_size=2, big_page_tokens=8)
                if rank == 0:
                    dp_mod.prepare_kv_trans_batches = lambda tasks: (_ for _ in ()).throw(RuntimeError("prep boom"))
                backend.dp_kv_shared_module = dp_mod

                def _make_req(r_id, cur_len):
                    ti = SimpleNamespace(token_index_len=cur_len, gpu_index_submitted_len=cur_len)
                    r = SimpleNamespace(
                        req_id=r_id,
                        req_idx=rank,
                        cur_kv_len=cur_len,
                        hold_kv_len=cur_len,
                        shared_kv_node=None,
                        hybrid_len_to_big_page_id={8: 2, 16: 3} if cur_len == 16 else {},
                        shm_req=SimpleNamespace(shm_cur_kv_len=cur_len),
                        token_index=ti,
                        get_cur_total_len=lambda: 32,
                        kv_cache_alloc_need=lambda target: target - cur_len,
                    )

                    def _alloc(n):
                        ti.token_index_len += n
                        r.hold_kv_len += n
                        return torch.arange(200, 200 + n, dtype=torch.int32)

                    r.alloc_kv_mem = _alloc
                    if rank == 0:
                        owner_holder[0] = r
                    return r

                tls.ctx = SimpleNamespace(
                    is_hybrid_att_model=True,
                    radix_cache=object(),
                    shm_req_manager=object(),
                    req_manager=SimpleNamespace(req_list=SimpleNamespace(can_alloc_size=4)),
                    att_state_manager=SimpleNamespace(
                        bounded_att_big_page_allocator=big_allocs[rank],
                        full_att_allocator=SimpleNamespace(free=lambda t: freed_tokens[rank].extend(t.tolist())),
                    ),
                    get_can_alloc_token_num=lambda: 64,
                    is_shm_req_cross_dp_fetch_eligible=lambda shm_req: True,
                    probe_hybrid_prefix_len_fast=lambda shm_idx, mm: (16 if rank == 1 else 0, True),
                    add_reqs=lambda rs, init_prefix_cache=True: [_make_req(r[0], 16 if rank == 1 else 0) for r in rs],
                    _filter=lambda finished_request_ids, modify_shm_finish_state=True: None,
                )
                backend._init_reqs(reqs)
            except BaseException as exc:
                errors.append(exc)

        t0 = threading.Thread(target=_worker, args=(0,))
        t1 = threading.Thread(target=_worker, args=(1,))
        t0.start()
        t1.start()
        t0.join(timeout=5)
        t1.join(timeout=5)

    assert not errors
    assert nccl_calls == []
    assert owner_holder[0].hold_kv_len == 0
    assert freed_tokens[0] == list(range(200, 216))
    assert big_allocs[0].free_count == 4

    # Part B: Failure in copy_from_dp still enters post-copy dist.barrier so peers never hang, and re-raises.
    barrier_calls = []
    fake_op = SimpleNamespace(copy_from_dp=lambda **kw: (_ for _ in ()).throw(RuntimeError("copy_from_dp boom")))
    backend_b = SimpleNamespace(
        is_master_in_dp=True,
        node_nccl_group="nccl",
        dp_att_state_managers={1: object()},
        model=SimpleNamespace(att_state_manager=SimpleNamespace(get_dp_shared_operator=lambda: fake_op)),
    )
    dp_mod_b = _make_dp_mod(harness, backend_b, dp_rank=0, dp_size=2, node_world_size=2, big_page_tokens=8)
    task = dp_shared_kv_trans.TransTask(
        dst_req=SimpleNamespace(req_idx=0, cur_kv_len=0, hold_kv_len=16, hybrid_len_to_big_page_id={}),
        src_dp_rank=1,
        src_req_idx=1,
        src_token_indices=torch.arange(16, dtype=torch.int32),
        dst_token_indices=torch.arange(16, dtype=torch.int32),
        src_big_page_ids=[2, 3],
        dst_big_page_ids=[0, 1],
    )
    with patch("torch.distributed.barrier", side_effect=lambda group=None: barrier_calls.append(group)):
        with pytest.raises(RuntimeError, match="copy_from_dp boom"):
            dp_mod_b.kv_trans([task], prepared_batches=[(1, [task], task.src_token_indices, task.dst_token_indices)])
    assert barrier_calls == ["nccl"]
    assert task.dst_req.cur_kv_len == 0
    assert task.dst_req.hybrid_len_to_big_page_id == {}


def test_asymmetric_rollback_preserves_state_page_allocator_order_v2_issue4():
    shard0_alloc = StatePageAllocator(6)
    shard1_alloc = StatePageAllocator(6)

    # Shard 0 allocated [0, 1] before shard 1 failed (shard 1 never allocated).
    s0_pages = shard0_alloc.alloc(2)
    assert s0_pages == [0, 1]

    harness = _make_shared_dp_harness(num_ranks=2, dp_size=2, big_page_tokens=8, max_big_pages=4)
    backend = SimpleNamespace(
        model=SimpleNamespace(att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=shard0_alloc))
    )
    dp_mod = _make_dp_mod(harness, backend, dp_rank=0, dp_size=2, node_world_size=2, big_page_tokens=8)
    req = SimpleNamespace(hold_kv_len=16, token_index=SimpleNamespace(token_index_len=16, gpu_index_submitted_len=16))
    dp_mod.rollback_staged_kv_trans_allocs([(req, 0, None, s0_pages)])

    # Next allocation on BOTH shards must return identical page IDs [0, 1] without queue rotation!
    assert shard0_alloc.alloc(2) == [0, 1]
    assert shard1_alloc.alloc(2) == [0, 1]


def test_init_reqs_chunks_batches_exceeding_max_req_num_v2_issue5():
    # max_req_num = 2, batch has 3 requests (max_req_num + 1): must chunk in lockstep without overflowing SHM.
    harness = _make_shared_dp_harness(num_ranks=2, dp_size=2, max_req_num=2, big_page_tokens=8, max_big_pages=4)
    reqs = [(1001, 0, None, 0), (1002, 1, None, 1), (1003, 2, None, 0)]
    admitted = {0: [], 1: []}
    errors = []
    tls = threading.local()

    class _DispatchCtx:
        def __getattr__(self, name):
            return getattr(tls.ctx, name)

    with patch.object(dp_impl, "g_infer_context", _DispatchCtx()), patch.object(
        dp_shared_kv_trans, "g_infer_context", _DispatchCtx()
    ):
        def _worker(rank: int):
            try:
                backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
                backend.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True, enable_cpu_cache=False, page_size=4)
                backend.dp_rank_in_node = rank
                backend.rank_in_node = rank
                backend.is_master_in_dp = True
                backend.is_hybrid_att_model = True
                backend.support_overlap = False
                backend.node_nccl_group = "nccl"
                backend.prefill_timelog = None
                backend.logger = MagicMock()
                dp_mod = _make_dp_mod(
                    harness, backend, dp_rank=rank, dp_size=2, node_world_size=2, max_req_num=2, big_page_tokens=8
                )
                backend.dp_kv_shared_module = dp_mod
                tls.ctx = SimpleNamespace(
                    is_hybrid_att_model=True,
                    radix_cache=object(),
                    shm_req_manager=object(),
                    req_manager=SimpleNamespace(req_list=SimpleNamespace(can_alloc_size=8)),
                    att_state_manager=SimpleNamespace(bounded_att_big_page_allocator=StatePageAllocator(8)),
                    get_can_alloc_token_num=lambda: 64,
                    is_shm_req_cross_dp_fetch_eligible=lambda shm_req: True,
                    probe_hybrid_prefix_len_fast=lambda shm_idx, mm: (0, True),
                    add_reqs=lambda rs, init_prefix_cache=True: [
                        (admitted[rank].append(r[0]), SimpleNamespace(req_id=r[0], cur_kv_len=0, shm_req=object()))[1]
                        for r in rs
                    ],
                )
                ret = backend._init_reqs(reqs)
                assert ret == [r[0] for r in reqs if r[3] == rank]
            except BaseException as exc:
                errors.append(exc)

        t0 = threading.Thread(target=_worker, args=(0,))
        t1 = threading.Thread(target=_worker, args=(1,))
        t0.start()
        t1.start()
        t0.join(timeout=5)
        t1.join(timeout=5)

    assert not errors
    assert admitted == {0: [1001, 1003], 1: [1002]}
