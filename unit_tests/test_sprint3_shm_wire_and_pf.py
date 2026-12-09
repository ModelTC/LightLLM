"""Sprint 3 tests: single-node ShmNodeCollective wiring/fusions & --pd-prefill-first event wakeup."""

from __future__ import annotations

import asyncio
import errno
import gc
import logging
import multiprocessing as mp
import os
import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
import uuid

import numpy as np
import pytest
import torch
import torch.distributed as dist

from lightllm.distributed.shm_collectives import (
    LIGHTLLM_SHM_NODE_COLLECTIVES_ENV,
    ShmNodeCollective,
    create_service_shm_collective,
    is_shm_node_collectives_enabled,
)
from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel
from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.httpserver import pd_pf_prefill_node
from lightllm.server.httpserver.pd_pf_prefill_node import (
    _ObservableReqDict,
    run_pd_pf_prefill_request,
    write_prefill_first_decode_node_info,
)
from lightllm.server.httpserver_for_pd_master import pd_pf_master
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.router.model_infer.mode_backend.yoco_phase_batcher import (
    LocalYoCoPhaseStats,
    YoCoPhaseBatcher,
)


def _import_dp_impl():
    import importlib.machinery
    import sys
    import types

    if "librosa" not in sys.modules:
        mod = types.ModuleType("librosa")
        mod.__spec__ = importlib.machinery.ModuleSpec("librosa", None)
        sys.modules["librosa"] = mod
    from lightllm.server.router.model_infer.mode_backend.dp_backend import impl

    return impl


def test_shm_env_gating_and_service_scoped_naming(monkeypatch, tmp_path):
    monkeypatch.delenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, raising=False)
    assert is_shm_node_collectives_enabled() is True

    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "0")
    assert is_shm_node_collectives_enabled() is False

    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "false")
    assert is_shm_node_collectives_enabled() is False

    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "1")
    assert is_shm_node_collectives_enabled() is True

    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "maybe")
    with pytest.raises(ValueError):
        is_shm_node_collectives_enabled()

    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "1")
    monkeypatch.delenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", raising=False)
    # Missing LIGHTLLM_UNIQUE_SERVICE_NAME_ID -> returns None cleanly (falls back to Gloo).
    assert (
        create_service_shm_collective(
            "dp_control",
            rank=0,
            world_size=8,
            nnodes=1,
            dp_size_in_node=8,
            shm_dir=str(tmp_path),
        )
        is None
    )

    svc = f"svc_{uuid.uuid4().hex[:10]}_0"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", svc)
    # Multi-node or single-DP -> returns None cleanly (falls back to Gloo).
    assert (
        create_service_shm_collective(
            "dp_control", rank=0, world_size=8, nnodes=2, dp_size_in_node=4, shm_dir=str(tmp_path)
        )
        is None
    )
    assert (
        create_service_shm_collective(
            "dp_control", rank=0, world_size=8, nnodes=1, dp_size_in_node=1, shm_dir=str(tmp_path)
        )
        is None
    )
    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "0")
    assert (
        create_service_shm_collective(
            "dp_control", rank=0, world_size=8, nnodes=1, dp_size_in_node=8, shm_dir=str(tmp_path)
        )
        is None
    )

    # Single-node DP>1 with service ID -> creates {service_name}_lightllm_shm_coll_{name}.
    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "1")
    coll = create_service_shm_collective(
        "dp_control",
        rank=0,
        world_size=2,
        nnodes=1,
        dp_size_in_node=2,
        max_elems=8,
        shm_dir=str(tmp_path),
    )
    assert coll is not None
    expected_file = tmp_path / f"{svc}_lightllm_shm_coll_dp_control"
    assert expected_file.exists()
    # Must match ServiceShmCleanup.cleanup_posix_shm prefix rule (`entry.name.startswith(f"{service_name}_")`).
    assert expected_file.name.startswith(f"{svc}_")
    coll.close(unlink=True)
    assert not expected_file.exists()


def test_backend_ensure_shm_fallback_on_multinode_or_disabled(monkeypatch):
    impl = _import_dp_impl()

    def _make_backend(nnodes, dp_size_in_node, node_world_size):
        b = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
        b._shm_init_lock = threading.Lock()
        b._shm_collectives_initialized = False
        b._shm_node_io = None
        b._shm_dp_kv_trans = None
        b._shm_yoco_phase = None
        b._shm_dp_control = None
        b._shm_decoder_sync = None
        b._shm_dspark_plan = None
        b.nnodes = nnodes
        b.dp_size_in_node = dp_size_in_node
        b.node_world_size = node_world_size
        b.rank_in_node = 0
        b.args = SimpleNamespace(enable_dp_prompt_cache_fetch=True, enable_ep_moe=True)
        b.yoco_phase_batcher = None
        b.model = None
        b.spec_engine = None
        return b

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"fb_{uuid.uuid4().hex[:8]}_0")
    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "1")

    b_multi = _make_backend(nnodes=2, dp_size_in_node=4, node_world_size=8)
    b_multi._ensure_shm_collectives()
    assert b_multi._shm_node_io is None
    assert b_multi._shm_dp_control is None

    b_tp = _make_backend(nnodes=1, dp_size_in_node=1, node_world_size=8)
    b_tp._ensure_shm_collectives()
    assert b_tp._shm_node_io is None
    assert b_tp._shm_dp_control is None

    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "0")
    b_off = _make_backend(nnodes=1, dp_size_in_node=8, node_world_size=8)
    b_off._ensure_shm_collectives()
    assert b_off._shm_node_io is None
    assert b_off._shm_dp_control is None


class _MockReq:
    def __init__(self, chunk_end: int, total_len: int):
        self._chunk_end = chunk_end
        self._total_len = total_len

    def get_chuncked_input_token_len(self) -> int:
        return self._chunk_end

    def get_cur_total_len(self) -> int:
        return self._total_len


def _worker_8rank_shm_integration(service_name: str, rank: int, world_size: int, shm_dir: str, result_queue):
    # Stagger rank 0 slightly behind followers to prove spawn-order attach retry safety.
    if rank == 0:
        time.sleep(0.05)

    os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = service_name
    os.environ[LIGHTLLM_SHM_NODE_COLLECTIVES_ENV] = "1"
    os.environ["LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER"] = "1"

    impl = _import_dp_impl()

    # Create service-scoped collectives directly through the production factory.
    shm_io = create_service_shm_collective(
        "node_io",
        rank=rank,
        world_size=world_size,
        nnodes=1,
        dp_size_in_node=world_size,
        max_elems=4,
        attach_timeout_sec=15.0,
        default_timeout_sec=30.0,
        shm_dir=shm_dir,
    )
    shm_ctrl = create_service_shm_collective(
        "dp_control",
        rank=rank,
        world_size=world_size,
        nnodes=1,
        dp_size_in_node=world_size,
        max_elems=8,
        attach_timeout_sec=15.0,
        default_timeout_sec=30.0,
        shm_dir=shm_dir,
    )
    shm_yoco = create_service_shm_collective(
        "yoco_phase",
        rank=rank,
        world_size=world_size,
        nnodes=1,
        dp_size_in_node=world_size,
        max_elems=8,
        attach_timeout_sec=15.0,
        default_timeout_sec=30.0,
        shm_dir=shm_dir,
    )
    shm_dec = create_service_shm_collective(
        "decoder_sync",
        rank=rank,
        world_size=world_size,
        nnodes=1,
        dp_size_in_node=world_size,
        max_elems=4,
        attach_timeout_sec=15.0,
        default_timeout_sec=30.0,
        shm_dir=shm_dir,
    )
    shm_kv = create_service_shm_collective(
        "dp_kv_trans",
        rank=rank,
        world_size=world_size,
        nnodes=1,
        dp_size_in_node=world_size,
        max_elems=4,
        attach_timeout_sec=15.0,
        default_timeout_sec=30.0,
        shm_dir=shm_dir,
    )
    shm_dspark = create_service_shm_collective(
        "dspark_plan",
        rank=rank,
        world_size=world_size,
        nnodes=1,
        dp_size_in_node=world_size,
        max_elems=8,
        attach_timeout_sec=15.0,
        default_timeout_sec=30.0,
        shm_dir=shm_dir,
    )

    try:
        assert all(c is not None for c in (shm_io, shm_ctrl, shm_yoco, shm_dec, shm_kv, shm_dspark))

        # 1. YoCoPhaseBatcher over 8-rank SHM (no Gloo group needed -> dp_control_group=None!).
        batcher = YoCoPhaseBatcher(
            dp_size=world_size,
            max_encoder_streak=2,
            min_encoder_ranks=world_size,
            batch_max_tokens=8192,
            max_final_wait_ms=400.0,
            min_inter_fill_ratio=0.75,
        )
        batcher._shm_collective = shm_yoco

        # Round 1: all 8 ranks have full 8192 intermediate chunks + rank 3 has a 1024-tok final waiting 150ms -> True.
        s1 = LocalYoCoPhaseStats(
            inter_runnable_toks=8192,
            final_runnable_toks=1024 if rank == 3 else 0,
            has_intermediate=True,
            has_final=(rank == 3),
            oldest_final_wait_ms=150.0 if rank == 3 else 0.0,
        )
        d1 = batcher.select_encoder_only_weighted(local_stats=s1, dp_control_group=None, is_master_in_dp=True)
        assert d1 is True

        # Round 2: rank 3 final exceeds 400ms wait -> all 8 ranks lockstep-switch to False!
        s2 = LocalYoCoPhaseStats(
            inter_runnable_toks=8192,
            final_runnable_toks=1024 if rank == 3 else 0,
            has_intermediate=True,
            has_final=(rank == 3),
            oldest_final_wait_ms=450.0 if rank == 3 else 0.0,
        )
        d2 = batcher.select_encoder_only_weighted(local_stats=s2, dp_control_group=None, is_master_in_dp=True)
        assert d2 is False

        # Round 3: rank 6 has urgent final -> all 8 ranks lockstep-switch to False!
        s3 = LocalYoCoPhaseStats(
            inter_runnable_toks=8192,
            final_runnable_toks=512 if rank == 6 else 0,
            has_intermediate=True,
            has_final=(rank == 6),
            oldest_final_wait_ms=20.0 if rank == 6 else 0.0,
            has_urgent_final=(rank == 6),
        )
        d3 = batcher.select_encoder_only_weighted(local_stats=s3, dp_control_group=None, is_master_in_dp=True)
        assert d3 is False

        # Simple unweighted select_encoder_only over SHM.
        d4 = batcher.select_encoder_only(
            local_has_intermediate=True,
            local_has_final=(rank == 2),
            dp_control_group=None,
            is_master_in_dp=True,
        )
        assert d4 is True

        # 2. DeepseekV41TpPartModel._sync_prefill_has_decoder direct SHM path.
        model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
        model.args = SimpleNamespace(dp=world_size, enable_ep_moe=True)
        model.is_mtp_draft_model = False
        model.return_all_prompt_logics = False
        model._shm_dp_control = shm_dec
        model._prefetched_prefill_global_has_decoder = None

        assert model._sync_prefill_has_decoder(False) is False
        assert model._sync_prefill_has_decoder(rank == world_size - 1) is True
        assert model._sync_prefill_has_decoder(rank == 0) is True

        # 3. Fused _dp_all_reduce_req_presence (including local_has_decoder) -> _create_inferstate without extra sync.
        backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
        backend._shm_dp_control = shm_ctrl
        backend._shm_dp_control_buf = np.zeros(5, dtype=np.int64)
        backend._shm_node_io = shm_io
        backend._shm_node_io_buf = np.zeros(2, dtype=np.int64)
        backend._shm_dp_kv_trans = shm_kv
        backend._shm_kv_trans_vote_buf = np.zeros(1, dtype=np.int64)
        backend.dp_control_tensor = torch.zeros(4, dtype=torch.int32, device="cpu")
        backend.node_broadcast_tensor = torch.zeros(1, dtype=torch.int32, device="cpu")
        backend.shutdown_requested = threading.Event()
        backend.disable_chunked_prefill = False
        backend.model = model
        backend.is_master_in_node = rank == 0
        backend.is_pd_mode = True
        backend.prefill_timelog = None

        # Case 3a: all ranks have intermediate-only chunks -> global_has_decoder=False -> skip_decoder=True!
        inter_reqs = [_MockReq(chunk_end=8192, total_len=32768)]
        has_p, has_d, allow_early = backend._dp_all_reduce_req_presence(
            prefill_reqs=inter_reqs, decode_reqs=[], allow_early_target=True
        )
        assert (has_p, has_d, allow_early) == (True, False, True)
        assert backend._last_prefill_global_has_decoder is False
        assert backend.dp_control_tensor.tolist() == [1, 0, 0, 0]

        # Feed prefetched flag into _create_inferstate; verify _sync_prefill_has_decoder is NOT called.
        sync_called = []
        orig_sync = model._sync_prefill_has_decoder
        model._sync_prefill_has_decoder = lambda local: (sync_called.append(local) or orig_sync(local))
        from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel

        orig_super_create = DeepseekV4TpPartModel._create_inferstate
        DeepseekV4TpPartModel._create_inferstate = lambda self_m, mi, mb=0: SimpleNamespace(
            is_prefill=True, b_prefill_has_output_cpu=None, skip_decoder=False, decoder_is_dummy=False
        )
        try:
            model._prefetched_prefill_global_has_decoder = backend._last_prefill_global_has_decoder
            st_skip = model._create_inferstate(SimpleNamespace(b_prefill_has_output_cpu=[False]))
            assert st_skip.skip_decoder is True
            assert st_skip.decoder_is_dummy is False
            assert model._prefetched_prefill_global_has_decoder is None
            assert sync_called == []

            # Case 3b: only rank 5 has a final chunk; rank 2 vetoes allow_early_target; rank 7 requests shutdown.
            reqs_3b = [_MockReq(chunk_end=4096, total_len=4096)] if rank == 5 else inter_reqs
            if rank == 7:
                backend.shutdown_requested.set()
            has_p, has_d, allow_early = backend._dp_all_reduce_req_presence(
                prefill_reqs=reqs_3b,
                decode_reqs=[object()] if rank == 1 else [],
                allow_early_target=(rank != 2),
            )
            assert (has_p, has_d, allow_early) == (True, True, False)
            assert bool(backend.dp_control_tensor[2]) is True
            assert backend._last_prefill_global_has_decoder is True

            model._prefetched_prefill_global_has_decoder = backend._last_prefill_global_has_decoder
            st_dec = model._create_inferstate(
                SimpleNamespace(b_prefill_has_output_cpu=[True] if rank == 5 else [False])
            )
            assert st_dec.skip_decoder is False
            assert st_dec.decoder_is_dummy is (rank != 5)
            assert sync_called == []
        finally:
            DeepseekV4TpPartModel._create_inferstate = orig_super_create
            model._sync_prefill_has_decoder = orig_sync

        # 4. Fused _try_read_new_reqs_normal broadcast (1 SHM broadcast carries reqs_ready + pd_trans_ready).
        read_events = []
        backend._read_reqs_buffer_and_init_reqs = lambda: read_events.append("reqs")
        backend._read_pd_trans_io_buffer_and_update_req_status = lambda: read_events.append("pd")
        for req_rdy, pd_rdy in ((False, False), (True, False), (False, True), (True, True)):
            backend.shm_reqs_io_buffer = SimpleNamespace(is_ready=lambda v=req_rdy: v)
            backend.shm_pd_trans_io_buffer = SimpleNamespace(claim_ready=lambda v=pd_rdy: v)
            read_events.clear()
            backend._try_read_new_reqs_normal()
            expected_ev = (["reqs"] if req_rdy else []) + (["pd"] if pd_rdy else [])
            assert read_events == expected_ev

        # 5. dp_shared_kv_trans SHM barrier + KV vote all_reduce.
        shm_kv.barrier()
        v0 = shm_kv.all_reduce_int64([0], op="max")
        assert int(v0[0]) == 0
        shm_kv.barrier()
        v1 = shm_kv.all_reduce_int64([1 if rank == 4 else 0], op="max")
        assert int(v1[0]) == 1

        # 6. DSparkPlanner SHM binding: _dp_sync_max_free_fill + _dp_sync_simple.
        fake_planner = SimpleNamespace()
        impl.DPChunkedPrefillBackend._bind_dspark_planner_shm(fake_planner, shm_dspark)
        q_max = fake_planner._dp_sync_max_free_fill(group=object(), local_bucket=(rank + 1) * 16)
        assert q_max == world_size * 16

        curve = [16, 32, 48, 64, 96, 128]
        # local_best_q across ranks 0..7 = [16, 32, 32, 48, 64, 64, 96, 128]; upper_median (idx 4) = 64; max_req=40 -> 64.
        local_qs = [16, 32, 32, 48, 64, 64, 96, 128]
        q_simple = fake_planner._dp_sync_simple(
            group=object(),
            curve=curve,
            local_best_q=local_qs[rank],
            req_num=40 if rank == 7 else 8,
        )
        assert q_simple == 64

        # Sync before rank 0 unlinks.
        shm_ctrl.barrier()
        result_queue.put((rank, "ok"))
    finally:
        for coll in (shm_io, shm_ctrl, shm_yoco, shm_dec, shm_kv, shm_dspark):
            if coll is not None:
                coll.close(unlink=coll._is_creator)


def test_8rank_shm_integration_yoco_decoder_skip_kv_trans_and_dspark(tmp_path):
    world_size = 8
    service_name = f"s3int_{uuid.uuid4().hex[:10]}_0"
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_8rank_shm_integration,
            args=(service_name, r, world_size, str(tmp_path), q),
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"rank worker {p.name} exited with {p.exitcode}"

    results = sorted(q.get(timeout=5) for _ in range(world_size))
    assert results == [(r, "ok") for r in range(world_size)]
    # All backing files unlinked cleanly by rank 0.
    leftovers = list(tmp_path.glob(f"{service_name}_*"))
    assert leftovers == []


def test_pd_pf_prefill_node_event_driven_wakeup_latency_and_cleanup():
    async def run():
        group_id = 4242
        params = SamplingParams()
        params.init(None, max_new_tokens=1)
        params.group_request_id = group_id

        req_map = {group_id: SimpleNamespace(group_req_objs=SimpleNamespace(shm_req_objs=[SimpleNamespace()]))}
        decode_ready = asyncio.Event()
        decode_ready.decode_node_info = SimpleNamespace(ready_kv_len=0)
        decode_ready.set()

        async def generate(**kwargs):
            yield (group_id, "tok", {"id": 1, "count_output_tokens": 1}, FinishStatus(FinishStatus.FINISHED_LENGTH))

        manager = SimpleNamespace(
            args=SimpleNamespace(run_mode="prefill"),
            req_id_to_out_inf=req_map,
            generate=generate,
        )
        ws = SimpleNamespace(send=AsyncMock())

        task = asyncio.create_task(
            run_pd_pf_prefill_request(
                manager, "prompt", params, MultimodalParams(), asyncio.Queue(), ws, decode_ready
            )
        )
        # Let task finish generate() and enter _wait_for_request_removal().
        await asyncio.sleep(0.01)
        assert not task.done()
        assert isinstance(manager.req_id_to_out_inf, _ObservableReqDict)
        assert isinstance(manager.req_id_to_out_inf, dict)

        # Pop the request (as recycle_resource_loop does) and measure wakeup latency.
        t_pop = time.perf_counter()
        manager.req_id_to_out_inf.pop(group_id, None)
        await asyncio.wait_for(task, timeout=1.0)
        wake_ms = (time.perf_counter() - t_pop) * 1000.0
        # Event-driven wake must be dramatically faster than the legacy 100ms sleep!
        assert wake_ms < 15.0, f"Expected <15ms event-driven wake, got {wake_ms:.2f}ms"
        assert manager.req_id_to_out_inf._removal_waiters == {}
        ws.send.assert_not_awaited()

        # Also verify del, clear(), and cancellation clean up waiters without leaking.
        for mode in ("del", "clear", "cancel"):
            gid = group_id + 10
            params.group_request_id = gid
            manager.req_id_to_out_inf[gid] = SimpleNamespace()
            t2 = asyncio.create_task(
                run_pd_pf_prefill_request(
                    manager, "prompt", params, MultimodalParams(), asyncio.Queue(), ws, decode_ready
                )
            )
            await asyncio.sleep(0.005)
            assert not t2.done()
            t0 = time.perf_counter()
            if mode == "del":
                del manager.req_id_to_out_inf[gid]
                await asyncio.wait_for(t2, timeout=1.0)
                assert (time.perf_counter() - t0) * 1000.0 < 15.0
            elif mode == "clear":
                manager.req_id_to_out_inf.clear()
                await asyncio.wait_for(t2, timeout=1.0)
                assert (time.perf_counter() - t0) * 1000.0 < 15.0
            else:
                t2.cancel()
                await asyncio.wait_for(t2, timeout=1.0)
                manager.req_id_to_out_inf.pop(gid, None)
            assert manager.req_id_to_out_inf._removal_waiters == {}

    asyncio.run(asyncio.wait_for(run(), timeout=5.0))


def test_pd_pf_per_request_logs_demoted_to_debug(caplog):
    async def run():
        group_id = 777
        params = SamplingParams()
        params.init(None, max_new_tokens=1)
        params.group_request_id = group_id

        set_calls = []
        req_status = SimpleNamespace(
            group_req_objs=SimpleNamespace(
                shm_req_objs=[
                    SimpleNamespace(
                        sample_params=SimpleNamespace(
                            pd_kv_trans_params=SimpleNamespace(set=lambda b: set_calls.append(b))
                        )
                    )
                ]
            )
        )
        manager = SimpleNamespace(
            args=SimpleNamespace(run_mode="prefill"),
            req_id_to_out_inf={group_id: req_status},
        )

        async def generate(**kwargs):
            yield (group_id, "tok", {"id": 1, "count_output_tokens": 1}, FinishStatus(FinishStatus.FINISHED_LENGTH))
            manager.req_id_to_out_inf.pop(group_id, None)

        manager.generate = generate
        decode_ready = asyncio.Event()
        decode_ready.decode_node_info = SimpleNamespace(ready_kv_len=0)
        decode_ready.set()

        with caplog.at_level(logging.INFO):
            assert write_prefill_first_decode_node_info(manager, group_id, SimpleNamespace(ready_kv_len=0)) is True
            await run_pd_pf_prefill_request(
                manager, "prompt", params, MultimodalParams(), asyncio.Queue(), SimpleNamespace(send=AsyncMock()), decode_ready
            )

        info_records = [
            rec for rec in caplog.records if rec.levelno == logging.INFO and "prefill-first" in rec.getMessage()
        ]
        assert info_records == [], f"Unexpected INFO logs: {[r.getMessage() for r in info_records]}"

    asyncio.run(asyncio.wait_for(run(), timeout=3.0))
    # Source-level guard: neither pd_pf_prefill_node nor pd_pf_master should emit logger.info on hot paths.
    import inspect

    assert "logger.info(" not in inspect.getsource(pd_pf_prefill_node)
    assert "logger.info(" not in inspect.getsource(pd_pf_master)


def test_codex_regression_stamped_decoder_vote_and_close_restores_planner(tmp_path):
    impl = _import_dp_impl()

    # 1. Stamped decoder vote: Thread A's finally never clears a newer stamped entry on model.
    b = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
    newer_entry = (object(), True)

    def fake_forward(mi):
        # Simulate another entry replacing the slot before finally runs.
        b.model._prefetched_prefill_global_has_decoder = newer_entry
        return SimpleNamespace(logits=None)

    b.model = SimpleNamespace(forward=fake_forward, _prefetched_prefill_global_has_decoder=None)
    b._forward_prefill_with_fused_decoder_vote(SimpleNamespace(), False)
    assert b.model._prefetched_prefill_global_has_decoder is newer_entry

    # Normal case: unconsumed stamped entry is cleaned up in finally (e.g. if forward raises).
    def failing_forward(mi):
        raise RuntimeError("boom")

    b.model = SimpleNamespace(forward=failing_forward, _prefetched_prefill_global_has_decoder=None)
    with pytest.raises(RuntimeError, match="boom"):
        b._forward_prefill_with_fused_decoder_vote(SimpleNamespace(), True)
    assert b.model._prefetched_prefill_global_has_decoder is None

    # 2. close_shm_collectives() restores DSparkPlanner._dp_sync_max_free_fill & _dp_sync_simple cleanly.
    from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import DSparkPlanner

    planner = DSparkPlanner.__new__(DSparkPlanner)
    orig_max_fill = planner._dp_sync_max_free_fill
    orig_simple = planner._dp_sync_simple

    coll = ShmNodeCollective(
        name=f"restore_{uuid.uuid4().hex[:8]}",
        rank=0,
        world_size=1,
        max_elems=8,
        shm_dir=str(tmp_path),
    )
    b._bind_dspark_planner_shm(planner, coll)
    assert planner._dp_sync_max_free_fill is not orig_max_fill
    assert planner._dp_sync_simple is not orig_simple

    b._shm_dspark_plan = coll
    b._shm_node_io = None
    b._shm_dp_kv_trans = None
    b._shm_yoco_phase = None
    b._shm_dp_control = None
    b._shm_decoder_sync = None
    b.spec_engine = SimpleNamespace(planner=planner)
    b.yoco_phase_batcher = None
    b.model = None
    b.close_shm_collectives()

    assert planner._dp_sync_max_free_fill == orig_max_fill
    assert planner._dp_sync_simple == orig_simple
    assert not hasattr(planner, "_orig_shm_dp_sync_methods")


def test_codex_regression_init_model_validates_env_and_non_observable_req_map(monkeypatch):
    impl = _import_dp_impl()

    # 1. Invalid LIGHTLLM_SHM_NODE_COLLECTIVES raises synchronously in init_model().
    b = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
    b._shm_init_gate = threading.Event()
    b._shm_init_gate.set()
    b.inference_stopped = threading.Event()
    monkeypatch.setenv(LIGHTLLM_SHM_NODE_COLLECTIVES_ENV, "not_a_bool")
    with pytest.raises(ValueError, match=LIGHTLLM_SHM_NODE_COLLECTIVES_ENV):
        b.init_model({})

    # 2. Non-observable custom mapping works cleanly without AttributeError in _wait_for_request_removal.
    class _CustomMap:
        def __init__(self, keys):
            self._keys = set(keys)

        def __contains__(self, key):
            return key in self._keys

        def remove_key(self, key):
            self._keys.discard(key)

    async def run():
        cmap = _CustomMap([99])
        mgr = SimpleNamespace(req_id_to_out_inf=cmap)
        waiter = asyncio.create_task(
            pd_pf_prefill_node._wait_for_request_removal(mgr, 99, poll_fallback_sec=0.005)
        )
        await asyncio.sleep(0.01)
        assert not waiter.done()
        cmap.remove_key(99)
        await asyncio.wait_for(waiter, timeout=1.0)

    asyncio.run(asyncio.wait_for(run(), timeout=3.0))

def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_gloo_startup_agreement(rank: int, world_size: int, port: int, local_enabled: bool, out_q):
    impl = _import_dp_impl()
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        agreed, nonce = impl.DPChunkedPrefillBackend._agree_shm_startup(
            sync_group=group,
            rank=rank,
            local_enabled=local_enabled,
        )
        out_q.put((rank, agreed, nonce))
    finally:
        dist.destroy_process_group()


def test_verifier_gloo_startup_agreement_and_generation_nonce(tmp_path):
    ctx = mp.get_context("spawn")

    # Case 1: Both ranks enabled -> both agree True and receive identical rank-0 generation nonce.
    port1 = _find_free_port()
    q1 = ctx.Queue()
    procs1 = [
        ctx.Process(target=_worker_gloo_startup_agreement, args=(r, 2, port1, True, q1))
        for r in range(2)
    ]
    for p in procs1:
        p.start()
    for p in procs1:
        p.join(timeout=30)
        assert p.exitcode == 0
    res1 = sorted(q1.get(timeout=5) for _ in range(2))
    assert res1[0][1] is True and res1[1][1] is True
    assert res1[0][2] is not None and res1[0][2] == res1[1][2]
    nonce = res1[0][2]

    # Verify generation nonce isolates SHM file from any stale prior-run file under the same service ID.
    svc = f"gen_{uuid.uuid4().hex[:8]}_0"
    stale_path = tmp_path / f"{svc}_lightllm_shm_coll_dp_control"
    stale_path.write_bytes(b"stale")
    coll = create_service_shm_collective(
        "dp_control",
        rank=0,
        world_size=2,
        nnodes=1,
        dp_size_in_node=2,
        max_elems=8,
        service_name=svc,
        generation=nonce,
        shm_dir=str(tmp_path),
    )
    assert coll is not None
    gen_path = tmp_path / f"{svc}_lightllm_shm_coll_dp_control_{nonce}"
    assert gen_path.exists()
    assert gen_path.name.startswith(f"{svc}_")
    coll.close(unlink=True)
    assert not gen_path.exists()

    # Case 2: Rank 0 enabled, Rank 1 disabled -> all_reduce(MIN) makes BOTH ranks agree False!
    port2 = _find_free_port()
    q2 = ctx.Queue()
    procs2 = [
        ctx.Process(target=_worker_gloo_startup_agreement, args=(r, 2, port2, r == 0, q2))
        for r in range(2)
    ]
    for p in procs2:
        p.start()
    for p in procs2:
        p.join(timeout=30)
        assert p.exitcode == 0
    res2 = sorted(q2.get(timeout=5) for _ in range(2))
    assert res2 == [(0, False, None), (1, False, None)]


def test_verifier_shm_collective_gc_closes_fd_and_unlinks_without_explicit_close(tmp_path):
    name = f"gcfinal_{uuid.uuid4().hex[:8]}"
    coll = ShmNodeCollective(
        name=name,
        rank=0,
        world_size=2,
        max_elems=8,
        create=True,
        shm_dir=str(tmp_path),
    )
    fd = coll._fd
    path = coll._path
    assert fd is not None
    assert os.path.exists(path)

    # Drop reference without calling close() -> weakref.finalize must close raw fd and unlink creator file.
    del coll
    gc.collect()

    with pytest.raises(OSError) as exc_info:
        os.fstat(fd)
    assert exc_info.value.errno == errno.EBADF
    assert not os.path.exists(path)


def test_verifier_wait_for_request_removal_handles_external_map_replacement():
    async def run():
        mgr = SimpleNamespace(req_id_to_out_inf={99: SimpleNamespace()})
        waiter = asyncio.create_task(
            pd_pf_prefill_node._wait_for_request_removal(
                mgr, 99, poll_fallback_sec=0.005, observable_recheck_sec=0.02
            )
        )
        await asyncio.sleep(0.01)
        assert not waiter.done()
        assert isinstance(mgr.req_id_to_out_inf, _ObservableReqDict)
        old_map = mgr.req_id_to_out_inf

        # Replace req_id_to_out_inf externally without calling pop() on old_map.
        mgr.req_id_to_out_inf = {}
        await asyncio.wait_for(waiter, timeout=0.5)
        assert old_map._removal_waiters == {}

    asyncio.run(asyncio.wait_for(run(), timeout=3.0))


def test_shm_node_io_preserves_progressive_publish_and_cross_dp_rematch(monkeypatch):
    impl = _import_dp_impl()

    class _FakeBroadcast:
        def __init__(self):
            self.calls = 0

        def broadcast_int64(self, send, src=0, out=None):
            self.calls += 1
            if out is None:
                return np.array(send, dtype=np.int64, copy=True)
            out[:] = send
            return out

    monkeypatch.setattr(impl.g_infer_context, "is_hybrid_att_model", True, raising=False)
    monkeypatch.setattr(impl.g_infer_context, "radix_cache", object(), raising=False)
    monkeypatch.setattr(impl.g_infer_context, "radix_cache_insert_epoch", 3, raising=False)

    events = []
    backend = object.__new__(impl.DPChunkedPrefillBackend)
    backend._shm_node_io = _FakeBroadcast()
    backend.is_master_in_node = True
    backend.is_master_in_dp = True
    backend.is_pd_mode = True
    backend.dp_size_in_node = 2
    backend.dp_rank_in_node = 0
    backend.dp_kv_shared_module = object()
    backend.enable_prefill_progressive_radix_publish = True
    backend.enable_prefill_cross_dp_rematch = True
    backend._cross_dp_epoch_shm = SimpleNamespace(arr=np.zeros((2, 2), dtype=np.int64))
    backend._last_cross_dp_epoch_sum = 0
    backend._cross_dp_global_epoch = 0
    backend.node_broadcast_tensor = torch.zeros(1, dtype=torch.int32)
    backend.shm_reqs_io_buffer = SimpleNamespace(is_ready=lambda: True)
    backend.shm_pd_trans_io_buffer = SimpleNamespace(claim_ready=lambda: True)
    backend._progressive_publish_ready_reqs = lambda: events.append("progressive_publish")
    backend._count_unstarted_cross_dp_candidates = lambda: 2
    backend._read_reqs_buffer_and_init_reqs = lambda: events.append("init_reqs")
    backend._run_cross_dp_rematch = lambda: events.append("cross_dp_rematch")
    backend._read_pd_trans_io_buffer_and_update_req_status = lambda: events.append("pd_trans")

    backend._try_read_new_reqs_normal()

    assert events == ["progressive_publish", "init_reqs", "cross_dp_rematch", "pd_trans"]
    assert backend._shm_node_io.calls == 1
    assert backend._last_cross_dp_epoch_sum == 3
    assert backend._cross_dp_global_epoch == 1
    assert int(backend.node_broadcast_tensor.item()) == 1
