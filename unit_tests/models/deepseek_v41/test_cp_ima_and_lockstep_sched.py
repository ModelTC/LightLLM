"""Regression tests for DeepSeek-V4.1 Prefill CP intra-DP scheduling lockstep & H200 CUDA safety.

Covers the P0 root causes diagnosed from live DP2xCP4 (tp=8, dp=2, cp=4, chunk=32768) faults:
1. HRRNPrefillStrategy / HRRNResumePrefillStrategy unsynchronized time.monotonic() under LIGHTLLM_HRRN_MAX_WAIT_S > 0.
2. ModeBackend._should_defer_coalesced_follower unsynchronized time.monotonic() under LIGHTLLM_PREFILL_INFLIGHT_COALESCE=1.
3. Async XGrammar InferReq.is_output_constraint_ready() race & LRU cache-hit/miss asymmetry across CP ranks.
4. Defense-in-depth CP batch lockstep guard (_assert_cp_batch_lockstep) failing fast before NCCL/DeepEP.
5. Lock-free per-DP ShmNodeCollective (_shm_tp_sched) lifecycle under DP2xCP4 and SLASRPTPrefillStrategy.
6. Real multi-GPU H200 CUDA/NCCL CP4 tests for multimodal_emb (int64 virtual IDs), T_global=32768/65536,
   tail_cp_plan with 0-real-token ranks, and M2 1L SWA scratch indexing.
"""

from __future__ import annotations

from concurrent.futures import Future
import os
import threading
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lightllm.distributed.shm_collectives import (
    LIGHTLLM_SHM_NODE_COLLECTIVES_ENV,
    ShmNodeCollective,
    create_service_shm_collective,
)
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy.strategies import (
    HRRNResumePrefillStrategy,
    SLASRPTPrefillStrategy,
)
from lightllm.server.router.model_infer.mode_backend.yoco_phase_batcher import YoCoPhaseBatcher


def _make_hrrn_req(
    req_id: int,
    input_len: int,
    *,
    cur_kv_len: int = 0,
    router_arrival_time: float = 0.0,
    pd_resume: int | None = None,
    chunk_size: int = 32768,
):
    shm_req = SimpleNamespace(
        input_len=input_len,
        router_arrival_time=router_arrival_time,
        sample_params=SimpleNamespace(infer_high_priority=0),
    )

    def _get_prefill_input_start(end: int) -> int:
        return cur_kv_len

    def _get_chuncked_input_token_len() -> int:
        return min(input_len, cur_kv_len + chunk_size)

    return SimpleNamespace(
        req_id=req_id,
        shm_req=shm_req,
        cur_kv_len=cur_kv_len,
        pd_resume_processed_tokens=pd_resume,
        filter_mark=False,
        infer_aborted=False,
        wait_pause=False,
        paused=False,
        finish_status=SimpleNamespace(is_finished=lambda: False),
        is_slave_req=lambda: False,
        get_prefill_input_start=_get_prefill_input_start,
        get_chuncked_input_token_len=_get_chuncked_input_token_len,
        get_cur_total_len=lambda: input_len,
        prefill_chunk_end=None,
    )


def _make_shm_group(tmp_path, name: str, world_size: int) -> list[ShmNodeCollective]:
    svc = f"testcp_{uuid.uuid4().hex[:8]}"
    colls = [
        ShmNodeCollective(
            name=name,
            rank=r,
            world_size=world_size,
            max_elems=32,
            create=(r == 0),
            shm_dir=str(tmp_path),
            service_name=svc,
        )
        for r in range(world_size)
    ]
    return colls


def _make_stub_backend(rank_in_dp: int, dp_world_size: int, shm_tp: ShmNodeCollective, *, dp_rank_in_node: int = 0):
    b = object.__new__(ModeBackend)
    b.dp_world_size = dp_world_size
    b.rank_in_dp = rank_in_dp
    b.dp_rank_in_node = dp_rank_in_node
    b.is_master_in_dp = rank_in_dp == 0
    b.nnodes = 1
    b.dp_size_in_node = 2
    b.processed_prefill_tokens = 2000
    b.batch_max_tokens = 32768
    b.disable_chunked_prefill = False
    b.args = SimpleNamespace(
        run_mode="prefill",
        enable_prefill_cp=True,
        chunked_prefill_size=32768,
        batch_max_tokens=32768,
        linear_att_hash_page_size=512,
        linear_att_page_block_num=16,
        enable_cpu_cache=False,
    )
    b.tp_sched_gloo_group = None
    b._shm_tp_sched = shm_tp
    b._shm_tp_sched_ts_buf = np.zeros(1, dtype=np.int64)
    b._shm_tp_sched_cp_guard_buf = np.zeros(8, dtype=np.int64)
    b.enable_prefill_inflight_coalesce = True
    b.prefill_coalesce_min_tokens = 4096
    b.prefill_coalesce_max_wait_s = 15.0
    b.enable_prefill_progressive_radix_publish = True
    b.prefill_progressive_publish_tokens = 16384
    b.is_pd_decode_mode = False
    return b


def test_hrrn_max_wait_s_lockstep_across_cp4_skewed_clocks(tmp_path, monkeypatch):
    """CP4 ranks with skewed wall clocks straddling LIGHTLLM_HRRN_MAX_WAIT_S=6 must produce identical order."""
    monkeypatch.setenv("LIGHTLLM_HRRN_MAX_WAIT_S", "6.0")
    monkeypatch.setenv("LIGHTLLM_HRRN_MAX_WAIT_INTERVAL_BATCHES", "1.5")
    monkeypatch.setenv("LIGHTLLM_HRRN_BASE_CREDIT_TOKENS", "16384")

    colls = _make_shm_group(tmp_path, "hrrn_cp4", world_size=4)
    try:
        # Skewed clocks: ranks 0 & 3 are >= 106.0 (overdue), ranks 1 & 2 are < 106.0 (not overdue).
        rank_clocks = [106.002, 105.998, 105.997, 106.003]
        results = [None] * 4
        errors = []

        tls_clock = threading.local()

        def _run_rank(r: int):
            try:
                tls_clock.val = rank_clocks[r]
                backend = _make_stub_backend(r, 4, colls[r])
                policy = HRRNResumePrefillStrategy(backend)
                long_req = _make_hrrn_req(10, 355_000, router_arrival_time=100.0)
                short_req = _make_hrrn_req(11, 1024, router_arrival_time=105.5)
                ordered = policy.reorder_prefill([short_req, long_req])
                results[r] = (
                    [req.req_id for req in ordered],
                    policy._promoted_max_wait_this_step,
                    policy.next_max_wait_priority_tokens,
                    long_req.arrival_monotonic_time,
                )
            except BaseException as exc:
                errors.append(exc)

        with patch(
            "lightllm.server.router.model_infer.mode_backend.prefill_queue_strategy.strategies.time.monotonic",
            side_effect=lambda: tls_clock.val,
        ):
            threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

        assert not errors, f"Worker error: {errors}"
        # Rank 0 saw 106.002 >= 100.0 + 6.0 -> ALL 4 ranks must promote req 10 identically!
        assert all(res == results[0] for res in results), f"CP4 HRRN diverged: {results}"
        assert results[0][0] == [10, 11]
        assert results[0][1] is True
        assert results[0][3] == 100.0
    finally:
        for c in colls:
            c.close(unlink=c._is_creator)


def test_coalesce_defer_lockstep_across_cp4_skewed_clocks(tmp_path):
    """CP4 ranks straddling prefill_coalesce_max_wait_s=15.0 must agree on follower deferral."""
    colls = _make_shm_group(tmp_path, "coalesce_cp4", world_size=4)
    try:
        # Step 1: initial defer stamps _coalesce_start_time identically from rank 0's synced clock.
        # Step 2: ranks 0 & 3 are at +14.999s (<15s -> defer), ranks 1 & 2 are at +15.002s (>=15s -> schedule).
        step1_clocks = [200.000, 200.004, 199.997, 200.002]
        step2_clocks = [214.999, 215.002, 215.003, 214.998]
        step3_clocks = [215.001, 214.998, 214.997, 215.002]
        decisions = [None] * 4
        errors = []

        def _make_coalesce_req(req_id: int, started: bool, cur_kv_len: int = 0):
            hashes = list(range(1, 33))
            shm_req = SimpleNamespace(
                input_len=16384,
                hybrid_token_hash_list=SimpleNamespace(get_all=lambda: hashes),
            )
            r = SimpleNamespace(
                req_id=req_id,
                shm_req=shm_req,
                cur_kv_len=cur_kv_len,
                filter_mark=False,
                infer_aborted=False,
                wait_pause=False,
                paused=False,
                finish_status=SimpleNamespace(is_finished=lambda: False),
                is_slave_req=lambda: False,
                _prefill_started=started,
                shared_kv_node=None,
            )
            return r

        def _run_rank(r: int):
            try:
                backend = _make_stub_backend(r, 4, colls[r])
                leader = _make_coalesce_req(1, started=True, cur_kv_len=4096)
                follower = _make_coalesce_req(2, started=False, cur_kv_len=0)
                leader_idx = backend._build_inflight_leader_index([leader, follower])

                now1 = backend._sync_tp_monotonic_now(step1_clocks[r])
                d1 = backend._should_defer_coalesced_follower(follower, leader_idx, now1)
                now2 = backend._sync_tp_monotonic_now(step2_clocks[r])
                d2 = backend._should_defer_coalesced_follower(follower, leader_idx, now2)
                now3 = backend._sync_tp_monotonic_now(step3_clocks[r])
                d3 = backend._should_defer_coalesced_follower(follower, leader_idx, now3)
                decisions[r] = (d1, d2, d3, follower._coalesce_start_time)
            except BaseException as exc:
                errors.append(exc)

        fake_ctx = SimpleNamespace(is_hybrid_att_model=True)
        with patch("lightllm.server.router.model_infer.mode_backend.base_backend.g_infer_context", fake_ctx):
            threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

        assert not errors, f"Worker error: {errors}"
        assert all(d == decisions[0] for d in decisions), f"CP4 coalesce diverged: {decisions}"
        assert decisions[0][:3] == (True, True, False)
        assert decisions[0][3] == 200.0
    finally:
        for c in colls:
            c.close(unlink=c._is_creator)


def test_async_grammar_readiness_lockstep_across_cp4_and_yoco(tmp_path):
    """Async XGrammar readiness (including cache-hit vs async-future asymmetry) must release in CP4 lockstep."""
    colls = _make_shm_group(tmp_path, "grammar_cp4", world_size=4)
    try:
        # Rank 0: cache hit (future=None, already ready); Ranks 1,2: future done on tick 1;
        # Rank 3: future still pending on tick 1, completes before tick 2.
        fut_r1 = Future()
        fut_r1.set_result("grammar_state_r1")
        fut_r2 = Future()
        fut_r2.set_result("grammar_state_r2")
        fut_r3 = Future()
        futs = [None, fut_r1, fut_r2, fut_r3]

        barrier = threading.Barrier(4)
        tick1_ready = [None] * 4
        tick1_yoco = [None] * 4
        tick2_ready = [None] * 4
        errors = []

        class _FakeGrammarReq:
            def __init__(self, req_id: int, fut):
                self.req_id = req_id
                self._output_constraint_future = fut
                self.output_constraint = "cached_state" if fut is None else None
                self._grammar_sync_pending = True
                self.filter_mark = False
                self.infer_aborted = False
                self.wait_pause = False
                self.paused = False
                self.finish_status = SimpleNamespace(is_finished=lambda: False)
                self.is_slave_req = lambda: False
                self.cur_kv_len = 0
                self.shm_req = SimpleNamespace(input_len=4096)
                self.get_chuncked_input_token_len = lambda: 4096
                self.get_cur_total_len = lambda: 4096

            def is_output_constraint_ready(self) -> bool:
                fut = self._output_constraint_future
                if fut is None:
                    return True
                if not fut.done():
                    return False
                self._output_constraint_future = None
                self.output_constraint = fut.result()
                return True

        tls = threading.local()

        class _ThreadLocalInferContext:
            @property
            def requests_mapping(self):
                return tls.requests_mapping

        def _run_rank(r: int):
            try:
                backend = _make_stub_backend(r, 4, colls[r])
                req = _FakeGrammarReq(77, futs[r])
                tls.requests_mapping = {77: req}
                yoco = YoCoPhaseBatcher(dp_size=2, batch_max_tokens=32768)

                # Tick 1: YoCo must respect _grammar_sync_pending and NOT prematurely include req on rank 0/1/2.
                stats = yoco.summarize_local_ready_reqs(
                    tls.requests_mapping, [77], no_decode=True, strict_prefill=True, now_s=100.0
                )
                tick1_yoco[r] = (stats.has_final, stats.final_runnable_toks)

                ready1 = backend._filter_not_ready_reqs([77])
                tick1_ready[r] = ([x.req_id for x in ready1], req._grammar_sync_pending)

                barrier.wait(timeout=10.0)
                if r == 3:
                    fut_r3.set_result("grammar_state_r3")
                barrier.wait(timeout=10.0)

                ready2 = backend._filter_not_ready_reqs([77])
                tick2_ready[r] = ([x.req_id for x in ready2], req._grammar_sync_pending, req.output_constraint is not None)
            except BaseException as exc:
                errors.append(exc)

        with patch(
            "lightllm.server.router.model_infer.mode_backend.base_backend.g_infer_context",
            _ThreadLocalInferContext(),
        ):
            threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

        assert not errors, f"Worker error: {errors}"
        # Tick 1: ALL 4 ranks skip req 77 in lockstep (even rank 0 with cache hit!).
        assert tick1_yoco == [(False, 0)] * 4
        assert tick1_ready == [([], True)] * 4
        # Tick 2: ALL 4 ranks admit req 77 in lockstep and clear _grammar_sync_pending!
        assert tick2_ready == [([77], False, True)] * 4
    finally:
        for c in colls:
            c.close(unlink=c._is_creator)


def test_cp_batch_lockstep_guard_passes_and_catches_divergence(tmp_path):
    """_assert_cp_batch_lockstep passes on identical CP4 batches and fails fast on any divergence."""
    colls = _make_shm_group(tmp_path, "cp_guard", world_size=4)
    try:
        # 1) Identical batches -> pass cleanly.
        errors = []

        def _run_matching(r: int):
            try:
                b = _make_stub_backend(r, 4, colls[r])
                reqs = [_make_hrrn_req(101, 40000, cur_kv_len=0), _make_hrrn_req(102, 512, cur_kv_len=0)]
                b._assert_cp_batch_lockstep(reqs, 32768)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_run_matching, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert not errors

        # 2) Divergent batch on ranks 0 & 3 vs 1 & 2 -> all 4 ranks immediately raise RuntimeError.
        caught = [None] * 4

        def _run_divergent(r: int):
            b = _make_stub_backend(r, 4, colls[r])
            if r in (0, 3):
                reqs = [_make_hrrn_req(101, 40000, cur_kv_len=0)]
                toks = 32768
            else:
                reqs = [_make_hrrn_req(102, 2048, cur_kv_len=0)]
                toks = 2048
            try:
                b._assert_cp_batch_lockstep(reqs, toks)
            except RuntimeError as exc:
                caught[r] = str(exc)

        threads = [threading.Thread(target=_run_divergent, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        assert all(msg is not None and "scheduling divergence detected before forward" in msg for msg in caught), caught
    finally:
        for c in colls:
            c.close(unlink=c._is_creator)


def test_slasrpt_and_dp2cp4_shm_tp_sched_lifecycle(tmp_path, monkeypatch):
    """SLASRPTPrefillStrategy uses lock-free _shm_tp_sched and DP2xCP4 creates independent per-DP SHM groups."""
    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "1")
    svc = f"dp2cp4_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", svc)

    # Verify require_dp=False allows single-DP CP8 while default require_dp=True preserves DP>1 gate.
    assert (
        create_service_shm_collective(
            "tp_sched_dp0", rank=0, world_size=4, nnodes=1, dp_size_in_node=1, shm_dir=str(tmp_path)
        )
        is None
    )
    cp8_coll = create_service_shm_collective(
        "tp_sched_dp0",
        rank=0,
        world_size=4,
        nnodes=1,
        dp_size_in_node=1,
        shm_dir=str(tmp_path),
        require_dp=False,
    )
    assert cp8_coll is not None
    cp8_coll.close(unlink=True)

    # Verify DP2xCP4 creates two independent per-DP SHM scheduling groups (dp0 and dp1)
    # that do not collide and route SLASRPTPrefillStrategy._sync_tp_now with zero CUDA sync.
    dp0_colls = _make_shm_group(tmp_path, "tp_sched_dp0", world_size=4)
    dp1_colls = _make_shm_group(tmp_path, "tp_sched_dp1", world_size=4)
    try:
        synced_dp0 = [None] * 4
        synced_dp1 = [None] * 4
        errors = []

        def _run_dp(dp_idx: int, r: int, coll, out_list, base_ts: float):
            try:
                b = _make_stub_backend(r, 4, coll)
                b.dp_rank_in_node = dp_idx
                strat = SLASRPTPrefillStrategy(b)
                out_list[r] = strat._sync_tp_now(base_ts + r * 0.01)
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_run_dp, args=(0, r, dp0_colls[r], synced_dp0, 500.0)) for r in range(4)
        ] + [
            threading.Thread(target=_run_dp, args=(1, r, dp1_colls[r], synced_dp1, 700.0)) for r in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert not errors
        assert synced_dp0 == [500.0] * 4
        assert synced_dp1 == [700.0] * 4
    finally:
        for c in dp0_colls + dp1_colls:
            c.close(unlink=c._is_creator)


def test_hrrn_decode_only_empty_normal_reqs_skips_tp_sync(monkeypatch):
    """HRRN must not run a synchronous TP collective on decode-only or high-priority-only steps."""
    monkeypatch.setenv("LIGHTLLM_HRRN_MAX_WAIT_S", "6")
    backend = _make_stub_backend(0, 8, None)
    sync_calls = []

    def _boom_sync(now: float) -> float:
        sync_calls.append(now)
        raise AssertionError("Decode-only HRRN reorder must not invoke _sync_tp_now")

    strat = HRRNResumePrefillStrategy(backend)
    strat._sync_tp_now = _boom_sync

    # 1) Empty prefill_reqs (decode-only iteration) -> zero sync calls.
    assert strat.reorder_prefill([]) == []
    assert sync_calls == []

    # 2) Only high-priority prefill requests (normal_reqs empty) -> zero sync calls.
    hp_req = _make_hrrn_req(10, 4096)
    hp_req.shm_req.sample_params.infer_high_priority = -1
    assert strat.reorder_prefill([hp_req]) == [hp_req]
    assert sync_calls == []


def test_single_dp_tp_sched_shm_coherent_vote_and_cleanup(tmp_path, monkeypatch):
    """_init_single_dp_tp_sched_shm shares (generation, shm_dir), rolls back on partial failure, and cleans up."""
    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "1")
    svc = f"cp8coh_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", svc)

    class _FakeDistGroup:
        def __init__(self, world_size: int):
            self.world_size = world_size
            self.barrier = threading.Barrier(world_size)
            self.lock = threading.Lock()
            self.reduce_vals: list[int] = []
            self.bcast_val = None

        def is_available(self) -> bool:
            return True

        def is_initialized(self) -> bool:
            return True

        class ReduceOp:
            MIN = "min"

        def all_reduce(self, tensor, op=None, group=None):
            with self.lock:
                self.reduce_vals.append(int(tensor.item()))
            self.barrier.wait(timeout=10.0)
            res = min(self.reduce_vals)
            self.barrier.wait(timeout=10.0)
            with self.lock:
                self.reduce_vals.clear()
            self.barrier.wait(timeout=10.0)
            tensor.fill_(res)

        def broadcast_object_list(self, obj_list, src=0, group=None):
            if obj_list[0] is not None:
                self.bcast_val = obj_list[0]
            self.barrier.wait(timeout=10.0)
            obj_list[0] = self.bcast_val
            self.barrier.wait(timeout=10.0)
            self.bcast_val = None
            self.barrier.wait(timeout=10.0)

    def _run_scenario(fail_rank: int | None):
        fake_dist = _FakeDistGroup(4)
        backends = []
        for r in range(4):
            b = _make_stub_backend(r, 4, None, dp_rank_in_node=0)
            b.dp_size_in_node = 1
            b.global_rank = r
            b.tp_sched_gloo_group = object()
            b.node_gloo_group = None
            backends.append(b)

        orig_create = create_service_shm_collective
        seen_shm_dirs = [None] * 4
        errors = []

        def _wrapped_create(*args, **kwargs):
            rank = kwargs["rank"]
            seen_shm_dirs[rank] = kwargs.get("shm_dir")
            if fail_rank is not None and rank == fail_rank:
                raise OSError(f"injected shm failure on rank {rank}")
            return orig_create(*args, **kwargs)

        def _worker(r: int):
            try:
                backends[r]._init_single_dp_tp_sched_shm()
            except BaseException as exc:
                errors.append(exc)

        with (
            patch("lightllm.server.router.model_infer.mode_backend.base_backend.dist", fake_dist),
            patch("lightllm.distributed.shm_collectives._resolve_shm_dir", return_value=str(tmp_path)),
            patch("lightllm.distributed.shm_collectives.create_service_shm_collective", side_effect=_wrapped_create),
        ):
            threads = [threading.Thread(target=_worker, args=(r,)) for r in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

        assert not errors, errors
        return backends, seen_shm_dirs

    # 1) Happy path: all 4 ranks attach with rank-0's shm_dir and close_shm_collectives unlinks backing file.
    backends, shm_dirs = _run_scenario(fail_rank=None)
    assert shm_dirs == [str(tmp_path)] * 4
    assert all(b._shm_tp_sched is not None for b in backends)
    backing_path = backends[0]._shm_tp_sched._path
    assert os.path.exists(backing_path)
    for b in backends:
        b.close_shm_collectives()
        assert b._shm_tp_sched is None
    assert not os.path.exists(backing_path)

    # 2) Non-zero rank attach failure: rank 0 rolls back + unlinks and ALL ranks fall back coherently.
    backends_fail2, _ = _run_scenario(fail_rank=2)
    assert all(b._shm_tp_sched is None for b in backends_fail2)
    assert [f for f in os.listdir(tmp_path) if svc in f] == []

    # 3) Rank-0 create failure: peers skip attach immediately (no 120s timeout) and ALL ranks stay None.
    backends_fail0, shm_dirs_fail0 = _run_scenario(fail_rank=0)
    assert all(b._shm_tp_sched is None for b in backends_fail0)
    assert shm_dirs_fail0[1:] == [None, None, None]


def test_async_grammar_single_rank_failure_propagates_uniformly(tmp_path):
    """If one rank's async grammar init fails, all TP/CP ranks must observe constraint.error uniformly."""
    from lightllm.server.router.model_infer.structured_output.state import ConstraintState

    colls = _make_shm_group(tmp_path, "grammar_err_cp4", world_size=4)
    try:
        results = [None] * 4
        errors = []

        class _ErrGrammarReq:
            def __init__(self, req_id: int, rank: int):
                self.req_id = req_id
                self._grammar_sync_pending = True
                self.output_constraint = (
                    ConstraintState(matcher=None, in_reasoning=False, error="rank3 xgrammar decode failure")
                    if rank == 3
                    else (None if rank == 2 else ConstraintState(matcher=object(), in_reasoning=False, error=None))
                )

            def is_output_constraint_ready(self) -> bool:
                return True

        tls = threading.local()

        class _ThreadLocalCtx:
            @property
            def requests_mapping(self):
                return tls.requests_mapping

        def _run(r: int):
            try:
                b = _make_stub_backend(r, 4, colls[r])
                req = _ErrGrammarReq(88, r)
                tls.requests_mapping = {88: req}
                ready = b._filter_not_ready_reqs([88])
                results[r] = (
                    [x.req_id for x in ready],
                    req._grammar_sync_pending,
                    req.output_constraint is not None and req.output_constraint.error is not None,
                    req.output_constraint.matcher is None if req.output_constraint is not None else None,
                )
            except BaseException as exc:
                errors.append(exc)

        with patch("lightllm.server.router.model_infer.mode_backend.base_backend.g_infer_context", _ThreadLocalCtx()):
            threads = [threading.Thread(target=_run, args=(r,)) for r in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

        assert not errors, errors
        assert results == [([88], False, True, True)] * 4, results
    finally:
        for c in colls:
            c.close(unlink=c._is_creator)


def test_cp_lockstep_guard_env_flag_and_final_chunk_signature(tmp_path, monkeypatch):
    """LIGHTLLM_PREFILL_CP_LOCKSTEP_GUARD=0 disables guard; swapped per-req final-chunk bit is caught."""
    # 1) Env var toggle check.
    monkeypatch.setenv("LIGHTLLM_PREFILL_CP_LOCKSTEP_GUARD", "0")
    b_off = _make_stub_backend(0, 4, None)
    assert b_off._is_prefill_cp_lockstep_guard_enabled() is False

    monkeypatch.setenv("LIGHTLLM_PREFILL_CP_LOCKSTEP_GUARD", "1")
    b_on = _make_stub_backend(0, 4, None)
    assert b_on._is_prefill_cp_lockstep_guard_enabled() is True

    # 2) Swapped per-request final-chunk layout with identical req_ids, cur_kv_len, chunk_end=None,
    #    num_reqs=2, prefill_tokens=8192, and batch-level has_decoder=1 must still trip the guard!
    colls = _make_shm_group(tmp_path, "cp_guard_finalbit", world_size=4)
    try:
        caught = [None] * 4

        def _run(r: int):
            b = _make_stub_backend(r, 4, colls[r])
            if r in (0, 3):
                r1 = _make_hrrn_req(10, 4096, cur_kv_len=0, chunk_size=4096)  # is_final=1
                r2 = _make_hrrn_req(20, 8192, cur_kv_len=0, chunk_size=4096)  # is_final=0
            else:
                r1 = _make_hrrn_req(10, 8192, cur_kv_len=0, chunk_size=4096)  # is_final=0
                r2 = _make_hrrn_req(20, 4096, cur_kv_len=0, chunk_size=4096)  # is_final=1
            try:
                b._assert_cp_batch_lockstep([r1, r2], 8192)
            except RuntimeError as exc:
                caught[r] = str(exc)

        threads = [threading.Thread(target=_run, args=(r,)) for r in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        assert all(msg is not None and "scheduling divergence detected before forward" in msg for msg in caught), caught
    finally:
        for c in colls:
            c.close(unlink=c._is_creator)


def _cp4_cuda_multimodal_and_tail_worker(rank: int, world_size: int, port: int, result_queue):
    """4-GPU H200 NCCL worker validating multimodal_emb + CP4 T_global=32768/65536 + sparse tail + M2 SWA."""
    from lightllm.common.basemodel.triton_kernel.multimodal_emb import multimodal_emb
    from lightllm.models.deepseek_v41.prefill_cp import PrefillCPPlan

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        device = torch.device(f"cuda:{rank}")
        hidden = 5120
        vocab_per_rank = 1024
        tp_start = rank * vocab_per_rank
        tp_end = tp_start + vocab_per_rank

        # 1) Multimodal embedding + TP4 all_reduce + CP4 slice + gather_to_global at T_global=32768
        #    with large int64 virtual image token IDs (~7.3e18, matching naive_memory_cache.py:60).
        T_global = 32768
        img_virtual_start = 7312289350839181656
        img_len = 512
        torch.manual_seed(1234)
        full_wte = torch.randn((world_size * vocab_per_rank, hidden), dtype=torch.bfloat16, device="cpu")
        local_wte = full_wte[tp_start:tp_end].to(device)
        embed_cache = torch.randn((1024, 1, hidden), dtype=torch.bfloat16, device=device)
        torch.manual_seed(5678)
        prompt_ids = torch.randint(0, world_size * vocab_per_rank, (T_global,), dtype=torch.int64, device=device)
        prompt_ids[1000 : 1000 + img_len] = torch.arange(
            img_virtual_start, img_virtual_start + img_len, dtype=torch.int64, device=device
        )
        out = torch.zeros((T_global, hidden), dtype=torch.bfloat16, device=device)
        multimodal_emb(
            out=out,
            prompt_ids=prompt_ids,
            text_weight_embs=local_wte,
            embed_cache=embed_cache,
            img_token_lens=torch.tensor([img_len], dtype=torch.int64, device=device),
            img_start_token_ids=torch.tensor([img_virtual_start], dtype=torch.int64, device=device),
            img_start_locs_in_cache=torch.tensor([128], dtype=torch.int64, device=device),
            tp_text_start_token_id=tp_start,
            tp_text_end_token_id=tp_end,
            tp_world_size=world_size,
        )
        dist.all_reduce(out, op=dist.ReduceOp.SUM)

        cp_plan = PrefillCPPlan.create_interleave(T_global, cp_rank=rank, cp_size=world_size, device=device)
        local_emb = cp_plan.slice_global_tensor(out, pad_value=0)
        assert local_emb.shape == (T_global // world_size, hidden)
        gathered = cp_plan.gather_to_global(local_emb, dist_group=dist.group.WORLD)
        assert gathered.shape == (T_global, hidden)
        assert torch.equal(gathered, out), "CP4 gather_to_global mismatch at T_global=32768"

        # 2) T_global=65536 + sparse tail_cp_plan where rank 3 has local_real_tokens==0, padded_local_tokens==1,
        #    plus M2 1L SWA index slicing with HOLD slot protection.
        T_large = 65536
        plan_64k = PrefillCPPlan.create_interleave(T_large, cp_rank=rank, cp_size=world_size, device=device)
        tail_idx = torch.tensor([T_large - 4, T_large - 3, T_large - 2], dtype=torch.long, device=device)
        tail_plan = PrefillCPPlan.create_tail_plan(plan_64k, tail_idx)
        assert tail_plan.padded_local_tokens == 1
        assert tail_plan.local_real_tokens == (0 if rank == 3 else 1)

        hold_swa_slot = 0
        global_swa = torch.full((3, 128), -1, dtype=torch.int32, device=device)
        global_swa[:, 0] = torch.tensor([10, 11, 12], dtype=torch.int32, device=device)
        local_swa = tail_plan.slice_swa_indices(global_swa, hold_swa_slot=hold_swa_slot)
        assert local_swa.shape == (1, 128)
        if rank == 3:
            assert int(local_swa[0, 0].item()) == hold_swa_slot
            assert int((local_swa[0, 1:] == -1).all().item()) == 1
        else:
            assert int(local_swa[0, 0].item()) == 10 + rank

        local_tail_vals = torch.full((tail_plan.padded_local_tokens, 64), float(rank + 1), dtype=torch.bfloat16, device=device)
        gathered_tail = tail_plan.gather_to_global(local_tail_vals, dist_group=dist.group.WORLD)
        expected_tail = torch.stack(
            [torch.full((64,), float(r + 1), dtype=torch.bfloat16, device=device) for r in range(3)], dim=0
        )
        assert torch.equal(gathered_tail, expected_tail)
        torch.cuda.synchronize()
        result_queue.put((rank, "ok"))
    except BaseException as exc:
        result_queue.put((rank, f"ERR: {type(exc).__name__}: {exc}"))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="Requires >= 4 CUDA GPUs")
def test_h200_cp4_multimodal_64k_and_sparse_tail_cuda():
    """Real 4-GPU H200 NCCL test: multimodal_emb (virtual int64 IDs), T_global=32K/64K, sparse tail, M2 SWA."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29620 + (os.getpid() % 200)
    mp.spawn(_cp4_cuda_multimodal_and_tail_worker, args=(4, port, q), nprocs=4, join=True)
    outcomes = [q.get(timeout=30.0) for _ in range(4)]
    assert sorted(outcomes) == [(0, "ok"), (1, "ok"), (2, "ok"), (3, "ok")], outcomes
