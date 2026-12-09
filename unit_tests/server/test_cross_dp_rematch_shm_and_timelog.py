"""Unit tests for decoupled cross-DP rematch default, SHM collectives, cadence gating, and PrefillTimeLog split."""

from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from lightllm.distributed.shm_collectives import ShmNodeCollective
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.dp_backend import impl as dp_impl
from lightllm.utils.profiler import PrefillTimeLog


def test_cross_dp_rematch_decoupled_default_off_from_progressive_publish(monkeypatch):
    from lightllm.server.router.model_infer.mode_backend import base_backend as bb_mod

    monkeypatch.setattr(bb_mod, "ShmReqManager", lambda: SimpleNamespace())
    monkeypatch.setattr(
        bb_mod,
        "get_env_start_args",
        lambda: SimpleNamespace(enable_decode_microbatch_overlap=False, enable_prefill_microbatch_overlap=False),
    )
    monkeypatch.setenv("LIGHTLLM_PREFILL_PROGRESSIVE_RADIX_PUBLISH", "1")
    monkeypatch.delenv("LIGHTLLM_PREFILL_CROSS_DP_REMATCH", raising=False)
    monkeypatch.delenv("LIGHTLLM_PREFILL_CROSS_DP_REMATCH_MIN_STEPS", raising=False)
    monkeypatch.delenv("LIGHTLLM_PREFILL_CROSS_DP_REMATCH_MIN_EPOCH_DELTA", raising=False)

    backend = ModeBackend()
    assert backend.enable_prefill_progressive_radix_publish is True
    assert backend.enable_prefill_cross_dp_rematch is False
    assert backend.prefill_cross_dp_rematch_min_steps == 8
    assert backend.prefill_cross_dp_rematch_min_epoch_delta == 1

    monkeypatch.setenv("LIGHTLLM_PREFILL_CROSS_DP_REMATCH", "1")
    monkeypatch.setenv("LIGHTLLM_PREFILL_CROSS_DP_REMATCH_MIN_STEPS", "4")
    monkeypatch.setenv("LIGHTLLM_PREFILL_CROSS_DP_REMATCH_MIN_EPOCH_DELTA", "3")
    backend_opt_in = ModeBackend()
    assert backend_opt_in.enable_prefill_cross_dp_rematch is True
    assert backend_opt_in.prefill_cross_dp_rematch_min_steps == 4
    assert backend_opt_in.prefill_cross_dp_rematch_min_epoch_delta == 3


def test_cross_dp_rematch_cadence_and_epoch_delta_gating():
    backend = object.__new__(ModeBackend)
    backend.prefill_cross_dp_rematch_min_steps = 4
    backend.prefill_cross_dp_rematch_min_epoch_delta = 2
    backend._last_cross_dp_epoch_sum = 0
    backend._cross_dp_rematch_step_counter = 0
    backend._cross_dp_last_rematch_step = -4

    shm = SimpleNamespace(arr=np.zeros((2, 2), dtype=np.int64))

    # Step 1: no epoch advance -> False.
    shm.arr[:, 1] = 1
    assert backend._should_trigger_cross_dp_rematch(shm) is False

    # Step 2: epoch_delta=1 < min_epoch_delta=2 -> False (and _last_cross_dp_epoch_sum stays 0).
    shm.arr[0, 0] = 1
    assert backend._should_trigger_cross_dp_rematch(shm) is False
    assert backend._last_cross_dp_epoch_sum == 0

    # Step 3: epoch_delta=2 >= 2, unstarted_sum=0 -> False.
    shm.arr[0, 0] = 2
    shm.arr[:, 1] = 0
    assert backend._should_trigger_cross_dp_rematch(shm) is False
    assert backend._last_cross_dp_epoch_sum == 0

    # Step 4: epoch_delta=2, unstarted_sum>0 -> True! Last step becomes 4, last epoch becomes 2.
    shm.arr[1, 1] = 3
    assert backend._should_trigger_cross_dp_rematch(shm) is True
    assert backend._last_cross_dp_epoch_sum == 2
    assert backend._cross_dp_last_rematch_step == 4

    # Steps 5, 6, 7: even with large epoch advances, gated by min_steps=4; advances accumulate.
    for step_epoch in (5, 8, 12):
        shm.arr[0, 0] = step_epoch
        assert backend._should_trigger_cross_dp_rematch(shm) is False
        assert backend._last_cross_dp_epoch_sum == 2

    # Step 8 (4 steps since step 4): fires and consumes accumulated epoch_sum=12!
    assert backend._should_trigger_cross_dp_rematch(shm) is True
    assert backend._last_cross_dp_epoch_sum == 12
    assert backend._cross_dp_last_rematch_step == 8


def test_run_cross_dp_rematch_shm_threaded_uneven_queues_and_zero_gloo(tmp_path, monkeypatch):
    """4-rank DP2xTP2 lockstep test using real ShmNodeCollective with uneven queues and zero Gloo calls."""
    import torch.distributed as dist

    world_size = 4
    dp_size = 2
    max_cands = ModeBackend._CROSS_DP_MAX_CANDIDATES_PER_DP
    max_elems = max(64, 4 + 4 * max_cands, 2 + dp_size * max_cands)

    # Create rank 0 collective first, then attach ranks 1..3 (timeout < join deadline).
    colls = [None] * world_size
    colls[0] = ShmNodeCollective(
        name="test_xrem_dp2tp2",
        rank=0,
        world_size=world_size,
        max_elems=max_elems,
        shm_dir=str(tmp_path),
        create=True,
        default_timeout_sec=3.0,
    )
    for r in range(1, world_size):
        colls[r] = ShmNodeCollective(
            name="test_xrem_dp2tp2",
            rank=r,
            world_size=world_size,
            max_elems=max_elems,
            shm_dir=str(tmp_path),
            create=False,
            default_timeout_sec=3.0,
        )

    # Disallow any Gloo calls on the SHM path.
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Gloo all_gather_object must not be called")),
    )
    monkeypatch.setattr(
        dist,
        "all_reduce",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Gloo all_reduce must not be called")),
    )
    monkeypatch.setattr(dist, "barrier", lambda *_a, **_k: None)

    # DP0 (ranks 0,1) has 0 unstarted candidates and holds a 32768-token prefix for req 101 and req 102.
    # DP1 (ranks 2,3) has 2 unstarted candidates: req 101 (cur_kv_len=0) and req 102 (cur_kv_len=0).
    # DP1 rank 2 has 4 free big pages, rank 3 has ONLY 2 free big pages -> DP1 min free big pages = 2,
    # so req 101 (needs 2 big pages = 32768/16384) wins and req 102 is skipped cleanly without deadlock!
    req101 = SimpleNamespace(
        req_id=101,
        shm_index=11,
        cur_kv_len=0,
        shm_req=SimpleNamespace(prompt_cache_len=0),
    )
    req102 = SimpleNamespace(
        req_id=102,
        shm_index=12,
        cur_kv_len=0,
        shm_req=SimpleNamespace(prompt_cache_len=0),
    )
    probe_calls_per_rank = {r: 0 for r in range(world_size)}
    results = [None] * world_size
    errors = []

    def _run_rank(r: int):
        try:
            dp_rank = r // 2
            is_master_in_dp = (r % 2) == 0
            backend = object.__new__(ModeBackend)
            backend.dp_rank_in_node = dp_rank
            backend.is_master_in_dp = is_master_in_dp
            backend.node_world_size = world_size
            backend.node_gloo_group = None
            backend.node_nccl_group = object()
            backend.support_overlap = False
            backend._shm_cross_dp_rematch = colls[r]
            backend._shm_dp_kv_trans = None
            backend._cross_dp_global_epoch = 7
            backend.args = SimpleNamespace(linear_att_hash_page_size=512, linear_att_page_block_num=16)

            if dp_rank == 1 and is_master_in_dp:
                cands = [(101, 11, 1, 0), (102, 12, 1, 0)]
            else:
                cands = []
            backend._collect_unstarted_cross_dp_candidates = lambda max_candidates=8, _c=cands: list(_c)

            # Uneven free_big_pages across ranks in DP1 (8 vs 4 -> min=4 -> fits 1 winner of 32768/8192=4 big pages).
            big_free_by_rank = {0: 10, 1: 10, 2: 8, 3: 4}
            local_req_map = {101: req101, 102: req102} if dp_rank == 1 else {}

            def _get_shm_req(idx, _r=r):
                probe_calls_per_rank[_r] += 1
                return SimpleNamespace(input_len=65536, link_prompt_ids_shm_array=lambda: None)

            backend.shm_req_manager = SimpleNamespace(
                get_req_obj_by_index=_get_shm_req,
                put_back_req_obj=lambda _req: None,
            )

            # Use a per-rank fake infer context via thread-local attributes on a shared proxy.
            kv_tasks_seen = []

            def _build_tasks(reqs, req_dp_ranks):
                if dp_rank == 1:
                    task = SimpleNamespace(dst_req=reqs[0])
                    kv_tasks_seen.append(task)
                    return [task]
                return []

            def _kv_trans(trans_tasks):
                for t in trans_tasks:
                    t.dst_req.cur_kv_len = 32768

            backend.dp_kv_shared_module = SimpleNamespace(
                fill_reqs_info=lambda reqs: None,
                build_shared_kv_trans_tasks=_build_tasks,
                kv_trans=_kv_trans,
            )
            backend._copy_req_token_indexes_to_gpu = lambda reqs: None

            # Bind rank-specific state into thread-local storage read by the patched g_infer_context.
            tl_state.dp_rank = dp_rank
            tl_state.free_slots = 4
            tl_state.free_big_pages = big_free_by_rank[r]
            tl_state.req_map = local_req_map

            results[r] = backend._run_cross_dp_rematch()
        except BaseException as exc:
            errors.append((r, exc))

    tl_state = threading.local()

    class _TLReqList:
        @property
        def can_alloc_size(self):
            return tl_state.free_slots

    class _TLBigAlloc:
        @property
        def free_count(self):
            return tl_state.free_big_pages

    class _TLReqMap:
        def get(self, k, default=None):
            return tl_state.req_map.get(k, default)

        def __getitem__(self, k):
            return tl_state.req_map[k]

    monkeypatch.setattr(g_infer_context, "req_manager", SimpleNamespace(req_list=_TLReqList()), raising=False)
    monkeypatch.setattr(
        g_infer_context,
        "att_state_manager",
        SimpleNamespace(bounded_att_big_page_allocator=_TLBigAlloc()),
        raising=False,
    )
    monkeypatch.setattr(g_infer_context, "requests_mapping", _TLReqMap(), raising=False)
    monkeypatch.setattr(
        g_infer_context,
        "probe_hybrid_prefix_len",
        lambda *_a, **_k: 32768 if tl_state.dp_rank == 0 else 0,
    )
    monkeypatch.setattr(
        g_infer_context,
        "add_reqs",
        lambda reqs, init_prefix_cache=True: [SimpleNamespace(req_id=reqs[0][0])],
    )
    monkeypatch.setattr(g_infer_context, "_filter", lambda **_k: None)

    threads = [threading.Thread(target=_run_rank, args=(r,), daemon=True) for r in range(world_size)]
    all_joined = False
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        all_joined = all(not t.is_alive() for t in threads)
        assert all_joined, "SHM cross-DP rematch deadlocked under uneven queues"
    finally:
        if all_joined:
            for r in range(world_size - 1, -1, -1):
                colls[r].close(unlink=(r == 0))

    assert errors == []
    # DP0 ranks had 0 local transfer tasks; DP1 ranks upgraded req 101 (1 winner; req 102 skipped by big_page cap).
    assert results == [0, 0, 1, 1]
    assert req101.cur_kv_len == 32768
    assert req101.shm_req.prompt_cache_len == 32768
    assert req102.cur_kv_len == 0
    # Both TP ranks in DP0 probed the 2 foreign candidates to preserve identical radix LRU order.
    assert probe_calls_per_rank == {0: 2, 1: 2, 2: 0, 3: 0}


def test_prefill_timelog_splits_cross_dp_rematch_ms_from_router_wait_ms(monkeypatch):
    """Verify cross_dp_rematch_ms is recorded separately and excluded from router_wait_ms on SHM and Gloo paths."""

    class _FakeBroadcast:
        def broadcast_int64(self, send, src=0, out=None):
            if out is None:
                return np.array(send, dtype=np.int64, copy=True)
            out[:] = send
            return out

    monkeypatch.setattr(dp_impl.g_infer_context, "is_hybrid_att_model", True, raising=False)
    monkeypatch.setattr(dp_impl.g_infer_context, "radix_cache", object(), raising=False)
    monkeypatch.setattr(dp_impl.g_infer_context, "radix_cache_insert_epoch", 5, raising=False)

    # 1. SHM path (DPChunkedPrefillBackend._try_read_new_reqs_normal)
    tl = PrefillTimeLog(every=1, rank=0, dp_size=2)
    backend = object.__new__(dp_impl.DPChunkedPrefillBackend)
    backend.prefill_timelog = tl
    backend._shm_node_io = _FakeBroadcast()
    backend.is_master_in_node = True
    backend.is_master_in_dp = True
    backend.is_pd_mode = False
    backend.dp_size_in_node = 2
    backend.dp_rank_in_node = 0
    backend.dp_kv_shared_module = object()
    backend.enable_prefill_progressive_radix_publish = False
    backend.enable_prefill_cross_dp_rematch = True
    backend._cross_dp_epoch_shm = SimpleNamespace(arr=np.zeros((2, 2), dtype=np.int64))
    backend._last_cross_dp_epoch_sum = 0
    backend._cross_dp_global_epoch = 0
    backend.node_broadcast_tensor = torch.zeros(1, dtype=torch.int32)
    backend.shm_reqs_io_buffer = SimpleNamespace(is_ready=lambda: False)
    backend._count_unstarted_cross_dp_candidates = lambda: 1
    backend._run_cross_dp_rematch = lambda: (time.sleep(0.025) or 0)

    backend._try_read_new_reqs_normal()
    ctx = tl.begin(local_tokens=8192)
    with patch("lightllm.utils.profiler.logger.info") as mock_log:
        report = tl.finish(requests=1, ctx=ctx)

    assert report is not None
    assert "cross_dp_rematch_ms" in PrefillTimeLog.PHASE_KEYS
    assert report["cross_dp_rematch_ms"] >= 20.0
    assert report["cross_dp_rematch_ms_max"] >= 20.0
    assert report["router_wait_ms"] < 10.0
    payload = json.loads(mock_log.call_args[0][1])
    assert payload["cross_dp_rematch_ms"] == report["cross_dp_rematch_ms"]

    # 2. Gloo fallback path (ModeBackend._try_read_new_reqs_normal)
    tl2 = PrefillTimeLog(every=1, rank=0, dp_size=2)
    backend2 = object.__new__(ModeBackend)
    backend2.prefill_timelog = tl2
    backend2.is_master_in_node = True
    backend2.is_master_in_dp = True
    backend2.is_pd_mode = False
    backend2.dp_size_in_node = 2
    backend2.dp_rank_in_node = 0
    backend2.node_world_size = 2
    backend2.args = SimpleNamespace(node_rank=0)
    backend2.node_gloo_group = object()
    backend2.dp_kv_shared_module = object()
    backend2.enable_prefill_progressive_radix_publish = False
    backend2.enable_prefill_cross_dp_rematch = True
    backend2._cross_dp_epoch_shm = SimpleNamespace(arr=np.zeros((2, 2), dtype=np.int64))
    backend2._last_cross_dp_epoch_sum = 0
    backend2._cross_dp_global_epoch = 0
    backend2.node_broadcast_tensor = torch.zeros(1, dtype=torch.int32)
    backend2.shm_reqs_io_buffer = SimpleNamespace(is_ready=lambda: False)
    backend2._count_unstarted_cross_dp_candidates = lambda: 1
    backend2._run_cross_dp_rematch = lambda: (time.sleep(0.025) or 0)

    with patch("lightllm.server.router.model_infer.mode_backend.base_backend.broadcast", lambda *_a, **_k: None):
        backend2._try_read_new_reqs_normal()
    ctx2 = tl2.begin(local_tokens=8192)
    with patch("lightllm.utils.profiler.logger.info"):
        report2 = tl2.finish(requests=1, ctx=ctx2)

    assert report2 is not None
    assert report2["cross_dp_rematch_ms"] >= 20.0
    assert report2["router_wait_ms"] < 10.0


def test_dp_backend_ensure_and_close_shm_collectives_cross_dp_rematch(monkeypatch):
    created_names = []
    closed_names = []

    class _FakeShm:
        def __init__(self, name, max_elems):
            self.name = name
            self.max_elems = max_elems
            self._is_creator = True

        def close(self, unlink=False):
            closed_names.append((self.name, unlink))

    def _fake_create(name, max_elems, **_kwargs):
        created_names.append((name, max_elems))
        return _FakeShm(name, max_elems)

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "svc_test_xrem")
    monkeypatch.setattr(dp_impl, "is_shm_node_collectives_enabled", lambda: True)
    monkeypatch.setattr(dp_impl, "create_service_shm_collective", _fake_create)
    monkeypatch.setattr(dp_impl.DPChunkedPrefillBackend, "_agree_shm_startup", staticmethod(lambda **_k: (True, "gen1")))

    def _make_backend(enable_xrem: bool):
        b = object.__new__(dp_impl.DPChunkedPrefillBackend)
        b._shm_collectives_initialized = False
        b._shm_init_lock = threading.Lock()
        b.nnodes = 1
        b.dp_size_in_node = 8
        b.node_world_size = 8
        b.dp_world_size = 1
        b.rank_in_node = 0
        b.run_mode = "prefill"
        b.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True)
        b.enable_prefill_cross_dp_rematch = enable_xrem
        b.yoco_phase_batcher = None
        b.model = None
        b.spec_engine = None
        b.logger = None
        return b

    # Default OFF: no cross_dp_rematch SHM collective created.
    b_off = _make_backend(enable_xrem=False)
    b_off._ensure_shm_collectives()
    assert b_off._shm_cross_dp_rematch is None
    assert all(name != "cross_dp_rematch" for name, _ in created_names)
    b_off.close_shm_collectives()

    # Opt-in ON: cross_dp_rematch SHM collective created with max_elems >= 66 and closed/unlinked cleanly.
    created_names.clear()
    closed_names.clear()
    b_on = _make_backend(enable_xrem=True)
    b_on._ensure_shm_collectives()
    assert b_on._shm_cross_dp_rematch is not None
    assert b_on._shm_cross_dp_rematch.max_elems >= 66
    assert any(name == "cross_dp_rematch" and elems >= 66 for name, elems in created_names)
    b_on.close_shm_collectives()
    assert b_on._shm_cross_dp_rematch is None
    assert ("cross_dp_rematch", True) in closed_names


def test_cross_dp_rematch_mismatched_env_and_partial_shm_attach_fallback(monkeypatch):
    """P1 #1 & #2: mismatched enablement settles to False; partial SHM attach failure rolls back to Gloo."""
    import torch.distributed as dist
    from lightllm.distributed import dist_group_manager

    # Simulated 2-rank synchronous MIN/broadcast over a fake sync_group (bounded timeout).
    class _FakeSyncGroup:
        def __init__(self):
            self.bar = threading.Barrier(2)
            self.vals = [None, None]

        def all_reduce_min(self, rank, tensor):
            self.vals[rank] = tensor.clone()
            self.bar.wait(timeout=10.0)
            res = torch.minimum(self.vals[0], self.vals[1])
            self.bar.wait(timeout=10.0)
            tensor.copy_(res)

        def broadcast_src0(self, rank, tensor):
            if rank == 0:
                self.vals[0] = tensor.clone()
            self.bar.wait(timeout=10.0)
            if rank != 0:
                tensor.copy_(self.vals[0])
            self.bar.wait(timeout=10.0)

    tl_rank = threading.local()

    def _run_two_rank(enable_by_rank, fail_attach_rank=None):
        sg = _FakeSyncGroup()
        monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "svc_test_xrem_2r")
        monkeypatch.setattr(dp_impl, "is_shm_node_collectives_enabled", lambda: True)
        monkeypatch.setattr(
            dp_impl.DPChunkedPrefillBackend, "_agree_shm_startup", staticmethod(lambda **_k: (True, "gen2"))
        )
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: sg.all_reduce_min(tl_rank.r, t))
        monkeypatch.setattr(dist, "broadcast", lambda t, src=0, group=None: sg.broadcast_src0(tl_rank.r, t))
        monkeypatch.setattr(dist_group_manager, "dp_control_group", sg)

        closed = {0: [], 1: []}

        class _FakeShm:
            def __init__(self, name, rank, max_elems):
                self.name = name
                self.max_elems = max_elems
                self._is_creator = rank == 0
                self._r = rank

            def close(self, unlink=False):
                closed[self._r].append((self.name, unlink))

        def _fake_create(name, rank, max_elems, **_k):
            if name == "cross_dp_rematch" and rank == fail_attach_rank:
                raise OSError("simulated attach failure")
            return _FakeShm(name, rank, max_elems)

        monkeypatch.setattr(dp_impl, "create_service_shm_collective", _fake_create)

        backends = [None, None]
        errs = []

        def _worker(r):
            try:
                tl_rank.r = r
                b = object.__new__(dp_impl.DPChunkedPrefillBackend)
                b._shm_collectives_initialized = False
                b._shm_init_lock = threading.Lock()
                b.nnodes = 1
                b.dp_size_in_node = 2
                b.node_world_size = 2
                b.dp_world_size = 1
                b.rank_in_node = r
                b.run_mode = "prefill"
                b.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True)
                b.enable_prefill_cross_dp_rematch = enable_by_rank[r]
                b.yoco_phase_batcher = None
                b.model = None
                b.spec_engine = None
                b.logger = None
                b.node_gloo_group = sg
                b._ensure_shm_collectives()
                backends[r] = b
            except BaseException as exc:
                errs.append((r, exc))

        threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()
        assert errs == []
        return backends, closed

    # Case 1: opposite enablement (True vs False) -> both settle to False, no cross_dp_rematch SHM.
    backends, _ = _run_two_rank([True, False])
    assert [b.enable_prefill_cross_dp_rematch for b in backends] == [False, False]
    assert [b._shm_cross_dp_rematch for b in backends] == [None, None]

    # Case 2: rank 1 fails to attach cross_dp_rematch SHM -> rank 0 closes & unlinks, both fall back to Gloo.
    backends2, closed2 = _run_two_rank([True, True], fail_attach_rank=1)
    assert [b._shm_cross_dp_rematch for b in backends2] == [None, None]
    assert ("cross_dp_rematch", True) in closed2[0]
    # Core SHM collectives remain active on both ranks.
    assert all(b._shm_node_io is not None for b in backends2)


def test_cross_dp_rematch_error_coordination_probe_and_add_reqs(tmp_path, monkeypatch):
    """P1 #3 & verifier #144: single-rank probe or add_reqs failure logs warning, cleans partial regs, returns 0."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "barrier", lambda *_a, **_k: None)

    for fail_stage in ("probe", "add_reqs"):
        world_size = 2
        max_elems = 64
        colls = [
            ShmNodeCollective(
                name=f"test_xrem_err_{fail_stage}",
                rank=0,
                world_size=world_size,
                max_elems=max_elems,
                shm_dir=str(tmp_path),
                create=True,
                default_timeout_sec=3.0,
            ),
            ShmNodeCollective(
                name=f"test_xrem_err_{fail_stage}",
                rank=1,
                world_size=world_size,
                max_elems=max_elems,
                shm_dir=str(tmp_path),
                create=False,
                default_timeout_sec=3.0,
            ),
        ]
        tl = threading.local()
        filtered_by_rank = {0: [], 1: []}
        build_tasks_called = []
        warnings_by_rank = {0: [], 1: []}
        results = {}
        errs = {}

        class _TLReqList:
            can_alloc_size = 4

        class _TLBigAlloc:
            free_count = 10

        class _TLReqMap:
            def get(self, k, default=None):
                return tl.req_map.get(k, default)

            def __getitem__(self, k):
                return tl.req_map[k]

        monkeypatch.setattr(g_infer_context, "req_manager", SimpleNamespace(req_list=_TLReqList()), raising=False)
        monkeypatch.setattr(
            g_infer_context,
            "att_state_manager",
            SimpleNamespace(bounded_att_big_page_allocator=_TLBigAlloc()),
            raising=False,
        )
        monkeypatch.setattr(g_infer_context, "requests_mapping", _TLReqMap(), raising=False)

        def _probe(*_a, **_k):
            if fail_stage == "probe" and tl.rank == 0:
                raise RuntimeError("rank0 probe boom")
            return 16384 if tl.rank == 0 else 0

        def _add_reqs(reqs, init_prefix_cache=True):
            rid = reqs[0][0]
            if fail_stage == "add_reqs" and tl.rank == 0 and rid == 202:
                # Simulate add_reqs registering req 202 in requests_mapping BEFORE failing.
                tl.req_map[rid] = SimpleNamespace(req_id=rid)
                raise RuntimeError("rank0 add_reqs boom")
            obj = SimpleNamespace(req_id=rid)
            tl.req_map[rid] = obj
            return [obj]

        monkeypatch.setattr(g_infer_context, "probe_hybrid_prefix_len", _probe)
        monkeypatch.setattr(g_infer_context, "add_reqs", _add_reqs)
        monkeypatch.setattr(
            g_infer_context,
            "_filter",
            lambda finished_request_ids, modify_shm_finish_state=True: filtered_by_rank[tl.rank].append(
                (list(finished_request_ids), modify_shm_finish_state)
            ),
        )

        def _worker(r):
            tl.rank = r
            req201 = SimpleNamespace(req_id=201, shm_index=1, cur_kv_len=0, shm_req=SimpleNamespace(prompt_cache_len=0))
            req202 = SimpleNamespace(req_id=202, shm_index=2, cur_kv_len=0, shm_req=SimpleNamespace(prompt_cache_len=0))
            tl.req_map = {201: req201, 202: req202} if r == 1 else {}
            b = object.__new__(ModeBackend)
            b.dp_rank_in_node = r
            b.is_master_in_dp = True
            b.node_world_size = world_size
            b.node_gloo_group = None
            b.node_nccl_group = object()
            b.support_overlap = False
            b._shm_cross_dp_rematch = colls[r]
            b._shm_dp_kv_trans = None
            b._cross_dp_global_epoch = 1
            b.logger = SimpleNamespace(warning=lambda msg, *a: warnings_by_rank[r].append(msg % a if a else msg))
            b.args = SimpleNamespace(linear_att_hash_page_size=512, linear_att_page_block_num=16)
            b._collect_unstarted_cross_dp_candidates = lambda max_candidates=8, _r=r: (
                [(201, 1, 1, 0), (202, 2, 1, 0)] if _r == 1 else []
            )
            b.shm_req_manager = SimpleNamespace(
                get_req_obj_by_index=lambda idx: SimpleNamespace(input_len=32768, link_prompt_ids_shm_array=lambda: None),
                put_back_req_obj=lambda _req: None,
            )
            b.dp_kv_shared_module = SimpleNamespace(
                fill_reqs_info=lambda reqs: build_tasks_called.append(("fill", r)),
                build_shared_kv_trans_tasks=lambda reqs, req_dp_ranks: build_tasks_called.append(("build", r)) or [],
                kv_trans=lambda trans_tasks: None,
            )
            try:
                results[r] = b._run_cross_dp_rematch()
            except Exception as exc:
                errs[r] = exc

        threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(world_size)]
        all_joined = False
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=8.0)
            all_joined = all(not t.is_alive() for t in threads)
            assert all_joined, f"Deadlock on {fail_stage} failure"
        finally:
            if all_joined:
                for r in range(world_size - 1, -1, -1):
                    colls[r].close(unlink=(r == 0))

        assert errs == {}
        assert results == {0: 0, 1: 0}
        assert len(warnings_by_rank[0]) == 1 and f"rank0 {fail_stage} boom" in warnings_by_rank[0][0]
        assert len(warnings_by_rank[1]) == 1
        assert build_tasks_called == []
        if fail_stage == "add_reqs":
            # Both previously added req 201 AND partially registered req 202 are freed cleanly.
            assert filtered_by_rank[0] == [([201, 202], False)]


def test_cross_dp_rematch_retries_after_temporary_zero_free_slots(monkeypatch):
    """P2 #4: min_free_slots == 0 must not permanently consume pending epoch; retries after min_steps."""
    import torch.distributed as dist

    backend = object.__new__(ModeBackend)
    backend.is_master_in_node = True
    backend.is_master_in_dp = True
    backend.dp_rank_in_node = 0
    backend.node_world_size = 2
    backend.node_gloo_group = object()
    backend.dp_kv_shared_module = object()
    backend.prefill_cross_dp_rematch_min_steps = 3
    backend.prefill_cross_dp_rematch_min_epoch_delta = 1
    backend._last_cross_dp_epoch_sum = 0
    backend._cross_dp_rematch_step_counter = 0
    backend._cross_dp_last_rematch_step = -3
    backend._cross_dp_global_epoch = 0

    shm = SimpleNamespace(arr=np.array([[1, 1], [0, 0]], dtype=np.int64))
    assert backend._should_trigger_cross_dp_rematch(shm) is True
    assert backend._last_cross_dp_epoch_sum == 1

    # Pass 1 returns min_free_slots == 0 -> epoch watermark must roll back to 0!
    def _fake_gather_full(out_list, obj, group=None):
        out_list[0] = ([(10, 1, 0, 0)], 0, 0, 10)
        out_list[1] = ([], 4, 1, 10)

    monkeypatch.setattr(dist, "all_gather_object", _fake_gather_full)
    monkeypatch.setattr(g_infer_context, "req_manager", SimpleNamespace(req_list=SimpleNamespace(can_alloc_size=0)), raising=False)
    monkeypatch.setattr(
        g_infer_context,
        "att_state_manager",
        SimpleNamespace(bounded_att_big_page_allocator=SimpleNamespace(free_count=10)),
        raising=False,
    )
    backend._collect_unstarted_cross_dp_candidates = lambda max_candidates=8: [(10, 1, 0, 0)]

    assert backend._run_cross_dp_rematch() == 0
    assert backend._last_cross_dp_epoch_sum == 0

    # Steps 2 & 3 gated by cadence min_steps=3; Step 4 retries WITHOUT any new publish (epoch still 1)!
    assert backend._should_trigger_cross_dp_rematch(shm) is False
    assert backend._should_trigger_cross_dp_rematch(shm) is False
    assert backend._should_trigger_cross_dp_rematch(shm) is True
    assert backend._last_cross_dp_epoch_sum == 1


def test_prefill_timelog_charges_scan_on_cadence_skipped_step(monkeypatch):
    """P2 #5: controlled-clock test ensuring scan + gate overhead lands in cross_dp_rematch_ms, not router_wait_ms."""

    class _FakeClock:
        def __init__(self):
            self.now = 100.0

        def __call__(self):
            return self.now

        def advance_ms(self, ms: float):
            self.now += ms / 1000.0

    clock = _FakeClock()

    class _FakeBroadcast:
        def broadcast_int64(self, send, src=0, out=None):
            clock.advance_ms(2.0)  # true router/SHM sync wait = 2ms
            if out is None:
                return np.array(send, dtype=np.int64, copy=True)
            out[:] = send
            return out

    monkeypatch.setattr(dp_impl.time, "perf_counter", clock)
    monkeypatch.setattr(dp_impl.g_infer_context, "is_hybrid_att_model", True, raising=False)
    monkeypatch.setattr(dp_impl.g_infer_context, "radix_cache", object(), raising=False)
    monkeypatch.setattr(dp_impl.g_infer_context, "radix_cache_insert_epoch", 2, raising=False)

    tl = PrefillTimeLog(every=1, rank=0, dp_size=2)
    b = object.__new__(dp_impl.DPChunkedPrefillBackend)
    b.prefill_timelog = tl
    b._shm_node_io = _FakeBroadcast()
    b.is_master_in_node = True
    b.is_master_in_dp = True
    b.is_pd_mode = False
    b.dp_size_in_node = 2
    b.dp_rank_in_node = 0
    b.dp_kv_shared_module = object()
    b.enable_prefill_progressive_radix_publish = False
    b.enable_prefill_cross_dp_rematch = True
    b.prefill_cross_dp_rematch_min_steps = 8
    b.prefill_cross_dp_rematch_min_epoch_delta = 1
    b._cross_dp_epoch_shm = SimpleNamespace(arr=np.zeros((2, 2), dtype=np.int64))
    b._last_cross_dp_epoch_sum = 0
    b._cross_dp_rematch_step_counter = 1
    b._cross_dp_last_rematch_step = 1  # forces cadence skip on next step
    b._cross_dp_global_epoch = 0
    b.node_broadcast_tensor = torch.zeros(1, dtype=torch.int32)
    b.shm_reqs_io_buffer = SimpleNamespace(is_ready=lambda: False)

    def _slow_scan():
        clock.advance_ms(7.0)
        return 3

    b._count_unstarted_cross_dp_candidates = _slow_scan
    b._run_cross_dp_rematch = lambda: (_ for _ in ()).throw(AssertionError("should be cadence-skipped"))

    b._try_read_new_reqs_normal()
    ctx = tl.begin(local_tokens=8192)
    with patch("lightllm.utils.profiler.logger.info"):
        report = tl.finish(requests=1, ctx=ctx)

    assert report is not None
    assert report["cross_dp_rematch_ms"] == pytest.approx(7.0, abs=0.05)
    assert report["router_wait_ms"] == pytest.approx(2.0, abs=0.05)
