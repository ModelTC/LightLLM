"""Unit & multi-process tests for Wave 2 multi-node EP16/EP32 hierarchical dp_sync, ZOS safety, and EPLB tool."""

from __future__ import annotations

from contextlib import nullcontext
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
from types import SimpleNamespace
import uuid
from unittest import mock

import numpy as np
import pytest
import torch
import torch.distributed as dist

from lightllm.distributed.shm_collectives import (
    HierarchicalDpCollective,
    LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV,
    ShmNodeCollective,
    create_service_shm_collective,
    get_multinode_dp_sync_backend,
)
from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import DSparkPlanner


def _import_dp_impl():
    import importlib.machinery
    import types

    if "librosa" not in sys.modules:
        mod = types.ModuleType("librosa")
        mod.__spec__ = importlib.machinery.ModuleSpec("librosa", None)
        sys.modules["librosa"] = mod
    from lightllm.server.router.model_infer.mode_backend.dp_backend import impl

    return impl


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_multinode_dp_sync_backend_env_parsing(monkeypatch):
    monkeypatch.setenv(LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV, "nccl")
    assert get_multinode_dp_sync_backend() == "nccl"
    monkeypatch.setenv(LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV, "rdma")
    assert get_multinode_dp_sync_backend() == "nccl"
    monkeypatch.setenv(LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV, "gloo")
    assert get_multinode_dp_sync_backend() == "gloo"
    for off in ("disable", "off", "0", "false", "none"):
        monkeypatch.setenv(LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV, off)
        assert get_multinode_dp_sync_backend() == "disable"
    monkeypatch.setenv(LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV, "invalid_transport")
    with pytest.raises(ValueError, match=LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV):
        get_multinode_dp_sync_backend()


def test_create_service_shm_collective_multinode_gate(monkeypatch, tmp_path):
    monkeypatch.setenv("LIGHTLLM_SHM_NODE_COLLECTIVES", "1")
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"svc_{uuid.uuid4().hex[:8]}")

    # Default allow_multinode_local=False preserves legacy behavior (returns None for nnodes > 1).
    assert (
        create_service_shm_collective(
            name="legacy_gate",
            rank=0,
            world_size=2,
            nnodes=2,
            dp_size_in_node=2,
            shm_dir=str(tmp_path),
        )
        is None
    )

    # allow_multinode_local=True allows node-local SHM creation on multi-node.
    c0 = create_service_shm_collective(
        name="mn_local",
        rank=0,
        world_size=2,
        nnodes=2,
        dp_size_in_node=2,
        shm_dir=str(tmp_path),
        allow_multinode_local=True,
    )
    assert isinstance(c0, ShmNodeCollective)
    c0.close(unlink=True)


def test_shm_all_reduce_float64_world_size_1_and_validation(tmp_path):
    name = f"f64_{uuid.uuid4().hex[:8]}"
    with ShmNodeCollective(name=name, rank=0, world_size=1, max_elems=4, shm_dir=str(tmp_path)) as coll:
        np.testing.assert_allclose(coll.all_reduce_float64([1.5, -2.25], op="sum"), [1.5, -2.25])
        out = np.zeros(2, dtype=np.float64)
        coll.all_reduce_float64([3.0, 4.0], op="max", out=out)
        np.testing.assert_allclose(out, [3.0, 4.0])
        epoch_before = coll.epoch
        with pytest.raises(ValueError, match="Unsupported float64 op"):
            coll.all_reduce_float64([1.0], op="bor")
        with pytest.raises(ValueError, match="exceeds max_elems"):
            coll.all_reduce_float64([1.0] * 5, op="sum")
        assert coll.epoch == epoch_before


def _hierarchical_2node_worker(
    global_rank: int,
    nnodes: int,
    node_world_size: int,
    port: int,
    shm_dir: str,
    tag: str,
    result_queue,
):
    global_world_size = nnodes * node_world_size
    node_rank = global_rank // node_world_size
    rank_in_node = global_rank % node_world_size
    os.environ["LIGHTLLM_SHM_NODE_COLLECTIVES"] = "1"
    os.environ["LIGHTLLM_MULTINODE_DP_SYNC_BACKEND"] = "gloo"
    os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = f"svc_{tag}_n{node_rank}"

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=global_rank,
        world_size=global_world_size,
    )
    try:
        leader_ranks = [i * node_world_size for i in range(nnodes)]
        leader_pg = dist.new_group(ranks=leader_ranks, backend="gloo")
        inter_group = leader_pg if rank_in_node == 0 else None

        # Isolate /dev/shm directories per simulated physical node so nodes CANNOT share SHM!
        node_shm_dir = os.path.join(shm_dir, f"node_{node_rank}")
        os.makedirs(node_shm_dir, exist_ok=True)
        dist.barrier()

        local_shm = ShmNodeCollective(
            name=f"hier_{tag}",
            rank=rank_in_node,
            world_size=node_world_size,
            max_elems=64,
            create=(rank_in_node == 0),
            attach_timeout_sec=15.0,
            default_timeout_sec=30.0,
            shm_dir=node_shm_dir,
        )
        hier = HierarchicalDpCollective(
            local_shm,
            nnodes=nnodes,
            node_rank=node_rank,
            inter_node_group=inter_group,
            inter_node_backend="gloo",
            leader_ranks=leader_ranks,
        )
        try:
            assert hier.rank == global_rank
            assert hier.world_size == global_world_size

            # 1. Barrier across all simulated nodes.
            hier.barrier()

            # 2. Int64 all_reduce: sum, max, min, bor, band across 2 nodes x 4 ranks.
            expected_sum = global_world_size * (global_world_size - 1) // 2
            res_sum = hier.all_reduce_int64([global_rank, -(global_rank + 1)], op="sum")
            assert res_sum.tolist() == [expected_sum, -(expected_sum + global_world_size)]

            res_max = hier.all_reduce_int64([global_rank * 3, -global_rank], op="max")
            assert res_max.tolist() == [(global_world_size - 1) * 3, 0]

            res_min = hier.all_reduce_int64([global_rank + 10, -global_rank], op="min")
            assert res_min.tolist() == [10, -(global_world_size - 1)]

            res_bor = hier.all_reduce_int64([1 << global_rank], op="bor")
            assert int(res_bor[0]) == (1 << global_world_size) - 1

            res_band = hier.all_reduce_int64([0xFF & ~(1 << global_rank)], op="band")
            assert int(res_band[0]) == (0xFF & ~((1 << global_world_size) - 1))

            # 3. Float64 all_reduce (sum, max, min).
            f_sum = hier.all_reduce_float64([float(global_rank) + 0.25, -float(global_rank)], op="sum")
            np.testing.assert_allclose(f_sum, [expected_sum + 0.25 * global_world_size, -expected_sum])
            f_max = hier.all_reduce_float64([float(global_rank) * 1.5, -float(global_rank)], op="max")
            np.testing.assert_allclose(f_max, [(global_world_size - 1) * 1.5, 0.0])

            # 4. All-gather int64 preserving exact global rank ordering across both nodes.
            gathered = hier.all_gather_int64([global_rank, node_rank * 100 + rank_in_node])
            assert gathered.shape == (global_world_size, 2)
            for r in range(global_world_size):
                assert gathered[r, 0] == r
                assert gathered[r, 1] == (r // node_world_size) * 100 + (r % node_world_size)

            # 5. Broadcast from node 1 leader (global rank 4) and node 1 non-leader (global rank 6).
            b_leader = hier.broadcast_int64(
                [777, 888] if global_rank == node_world_size else [-1, -1],
                src=node_world_size,
            )
            assert b_leader.tolist() == [777, 888]

            non_leader_src = node_world_size + 2
            b_non_leader = hier.broadcast_int64(
                [1234, -5678] if global_rank == non_leader_src else [0, 0],
                src=non_leader_src,
            )
            assert b_non_leader.tolist() == [1234, -5678]

            # 6. Tensor wrappers (int32, int64, float64).
            t_i32 = torch.tensor([global_rank, global_rank + 5], dtype=torch.int32)
            hier.all_reduce_tensor(t_i32, op="max")
            assert t_i32.tolist() == [global_world_size - 1, global_world_size + 4]

            t_f64 = torch.tensor([float(global_rank)], dtype=torch.float64)
            hier.all_reduce_tensor(t_f64, op="sum")
            assert abs(float(t_f64.item()) - float(expected_sum)) < 1e-9

            g_tensors = [torch.zeros(2, dtype=torch.int32) for _ in range(global_world_size)]
            hier.all_gather_tensor(g_tensors, torch.tensor([global_rank, global_rank * 2], dtype=torch.int32))
            for r in range(global_world_size):
                assert g_tensors[r].tolist() == [r, r * 2]

            # 7. DPChunkedPrefillBackend._dp_all_reduce_req_presence + ZOS multi-node veto & shutdown propagation.
            impl = _import_dp_impl()
            backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
            backend._shm_dp_control = hier
            backend._shm_dp_control_buf = np.zeros(5, dtype=np.int64)
            backend.dp_control_tensor = torch.zeros(4, dtype=torch.int32, device="cpu")
            backend.shutdown_requested = SimpleNamespace(is_set=lambda: False)
            backend.model = None
            backend.disable_chunked_prefill = True

            # Case A: All 8 ranks allow early target, only rank 7 on node 1 has a decode req.
            has_p, has_d, allow_early = backend._dp_all_reduce_req_presence(
                prefill_reqs=[],
                decode_reqs=[object()] if global_rank == global_world_size - 1 else [],
                allow_early_target=True,
            )
            assert (has_p, has_d, allow_early) == (False, True, True)
            assert backend.dp_control_tensor.tolist() == [0, 1, 0, 0]

            # Case B: Single rank on node 1 (rank 6) vetoes early target -> ALL 8 ranks must disable early target!
            has_p, has_d, allow_early = backend._dp_all_reduce_req_presence(
                prefill_reqs=[],
                decode_reqs=[object()],
                allow_early_target=(global_rank != node_world_size + 2),
            )
            assert (has_p, has_d, allow_early) == (False, True, False)
            assert backend.dp_control_tensor.tolist() == [0, 1, 0, 1]

            # Case C: Shutdown requested on node 1 rank 5 -> propagates dp_control_tensor[2] == 1 to all ranks!
            backend.shutdown_requested = SimpleNamespace(is_set=lambda: global_rank == node_world_size + 1)
            has_p, has_d, allow_early = backend._dp_all_reduce_req_presence(
                prefill_reqs=[],
                decode_reqs=[object()],
                allow_early_target=True,
            )
            assert bool(backend.dp_control_tensor[2]) is True

            # 8. DSparkPlanner bound to HierarchicalDpCollective (_dp_sync_max_free_fill, simple, complex).
            planner = DSparkPlanner.__new__(DSparkPlanner)
            impl.DPChunkedPrefillBackend._bind_dspark_planner_shm(planner, hier)

            q_max = planner._dp_sync_max_free_fill(group=hier, local_bucket=(global_rank + 1) * 8)
            assert q_max == global_world_size * 8

            curve = [8, 16, 24, 32, 40, 48, 56, 64]
            q_simple = planner._dp_sync_simple(
                group=hier,
                curve=curve,
                local_best_q=8 + (global_rank % 4) * 8,  # [8, 16, 24, 32, 8, 16, 24, 32] -> upper median 24
                req_num=10 if global_rank == global_world_size - 1 else 4,
            )
            assert q_simple == 24

            q_complex = planner._dp_sync_complex(
                group=hier,
                curve=curve,
                local_best_q=16 if node_rank == 0 else 48,
                req_num=8,
                expected=[float(i + 1) * (1.0 + 0.1 * global_rank) for i in range(len(curve))],
                times=[10.0 + float(i) * 5.0 for i in range(len(curve))],
            )
            assert q_complex in curve

            # Verify close_shm_collectives restores original planner methods cleanly.
            backend.spec_engine = SimpleNamespace(planner=planner)
            backend._shm_dspark_plan = None
            backend._shm_node_io = None
            backend._shm_dp_control = None
            backend.close_shm_collectives()
            assert planner._dp_sync_collective is None
            assert "_dp_sync_max_free_fill" not in planner.__dict__
            assert "_dp_sync_simple" not in planner.__dict__
            assert "_dp_sync_complex" not in planner.__dict__

            hier.barrier()
            result_queue.put((global_rank, "ok"))
        finally:
            hier.close(unlink=hier._is_creator)
    finally:
        dist.destroy_process_group()


def test_hierarchical_dp_collective_2node_8proc_e2e(tmp_path):
    nnodes = 2
    node_world_size = 4
    global_world_size = nnodes * node_world_size
    port = _find_free_port()
    tag = uuid.uuid4().hex[:8]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_hierarchical_2node_worker,
            args=(r, nnodes, node_world_size, port, str(tmp_path), tag, q),
        )
        for r in range(global_world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"Worker {p.pid} failed with exitcode={p.exitcode}"

    results = sorted(q.get(timeout=5) for _ in range(global_world_size))
    assert results == [(r, "ok") for r in range(global_world_size)]


def test_hierarchical_nccl_backend_stream_isolation_and_bitwise_gather(tmp_path):
    """Verify NCCL leader path uses ONLY the dedicated stream (never global sync) and supports all ops."""

    class _FakeStream:
        def __init__(self):
            self.sync_calls = 0

        def synchronize(self):
            self.sync_calls += 1

    fake_stream = _FakeStream()
    fake_pg = object()
    nccl_ops = []

    def _fake_all_reduce(tensor, op=None, group=None):
        assert group is fake_pg
        nccl_ops.append(("all_reduce", tensor.dtype, op, tensor.tolist()))
        if op == dist.ReduceOp.MAX:
            tensor.copy_(torch.maximum(tensor, torch.full_like(tensor, 42)))
        elif op == dist.ReduceOp.SUM:
            tensor.mul_(2)

    def _fake_all_gather_into_tensor(out_t, in_t, group=None):
        assert group is fake_pg
        nccl_ops.append(("all_gather_into_tensor", in_t.dtype, in_t.tolist()))
        n = in_t.numel()
        out_t[:n].copy_(in_t)
        out_t[n : 2 * n].copy_(in_t ^ 0b1010 if in_t.dtype == torch.int64 else in_t)

    def _fake_broadcast(tensor, src=0, group=None):
        assert group is fake_pg
        nccl_ops.append(("broadcast", src, tensor.tolist()))
        tensor.fill_(999)

    name = f"nccl_mock_{uuid.uuid4().hex[:8]}"
    # Single-rank local SHM lets us test leader behavior synchronously on CPU without CUDA hardware.
    local_shm = ShmNodeCollective(name=name, rank=0, world_size=1, max_elems=16, shm_dir=str(tmp_path))
    hier = HierarchicalDpCollective(
        local_shm,
        nnodes=2,
        node_rank=0,
        inter_node_group=fake_pg,
        inter_node_backend="nccl",
        nccl_stream=fake_stream,
        leader_ranks=[0, 1],
        device="cpu",
    )
    try:
        with mock.patch.object(torch.cuda, "stream", lambda s: nullcontext()), mock.patch.object(
            dist, "all_reduce", side_effect=_fake_all_reduce
        ), mock.patch.object(
            dist, "all_gather_into_tensor", side_effect=_fake_all_gather_into_tensor
        ), mock.patch.object(
            dist, "broadcast", side_effect=_fake_broadcast
        ):
            res_max = hier.all_reduce_int64([10, 50], op="max")
            assert res_max.tolist() == [42, 50]

            res_f64 = hier.all_reduce_float64([1.5, -2.0], op="sum")
            np.testing.assert_allclose(res_f64, [3.0, -4.0])

            # Bitwise BOR over NCCL must route through all_gather_into_tensor + local numpy bitwise_or.
            res_bor = hier.all_reduce_int64([0b0101], op="bor")
            assert res_bor.tolist() == [0b0101 | (0b0101 ^ 0b1010)]

            res_bcast = hier.broadcast_int64([1, 2], src=1)
            assert res_bcast.tolist() == [999, 999]

        assert fake_stream.sync_calls == 4
        assert any(op[0] == "all_gather_into_tensor" for op in nccl_ops)
        assert any(op[0] == "broadcast" and op[1] == 1 for op in nccl_ops)
    finally:
        hier.close(unlink=True)


def test_ensure_multinode_shm_collectives_fallback_when_disabled(monkeypatch):
    impl = _import_dp_impl()
    monkeypatch.setenv("LIGHTLLM_SHM_NODE_COLLECTIVES", "1")
    monkeypatch.setenv(LIGHTLLM_MULTINODE_DP_SYNC_BACKEND_ENV, "disable")
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "test_svc_disabled")

    backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
    backend._shm_collectives_initialized = False
    backend._shm_init_lock = __import__("threading").Lock()
    backend.nnodes = 2
    backend.node_world_size = 8
    backend.rank_in_node = 0
    backend.dp_size = 16
    backend.dp_size_in_node = 8
    backend.global_world_size = 16
    backend.global_rank = 0
    backend.args = SimpleNamespace(node_rank=0, enable_dp_prompt_cache_fetch=False)
    backend._shm_node_io = None
    backend._shm_dp_control = None
    backend._shm_dspark_plan = None

    with mock.patch("lightllm.distributed.dist_group_manager") as mock_mgr, mock.patch.object(
        impl.DPChunkedPrefillBackend,
        "_agree_multinode_shm_startup",
        return_value=(False, 0, None),
    ):
        mock_mgr.dp_control_group = object()
        mock_mgr.inter_node_dp_control_nccl_group = None
        mock_mgr.inter_node_dp_control_gloo_group = object()
        mock_mgr.inter_node_dp_control_stream = None
        mock_mgr.inter_node_dp_control_leader_ranks = [0, 8]
        backend._ensure_shm_collectives()

    assert backend._shm_collectives_initialized is True
    assert backend._shm_node_io is None
    assert backend._shm_dp_control is None
    assert backend._shm_dspark_plan is None


def test_generate_ep_static_eplb_script_ep16_and_ep32(tmp_path):
    """Smoke-test tools/generate_ep_static_eplb.py for 40x16x0 and 40x32x0 full_permutation placements."""
    rng = np.random.default_rng(42)
    # Skewed Zipf-like counts across 40 layers x 384 logical experts.
    base = np.arange(1, 385, dtype=np.float64) ** -1.1
    counts = []
    for _ in range(40):
        perm = rng.permutation(base) * 10000.0
        counts.append([int(round(v)) + 1 for v in perm])
    counts_path = tmp_path / "counts.json"
    counts_path.write_text(
        json.dumps(
            {
                "format": "lightllm_decode_expert_counts_v1",
                "steps": 1000,
                "world_size": 8,
                "node_world_size": 8,
                "num_logical_experts": 384,
                "layer_ids": list(range(40)),
                "counts": counts,
            }
        ),
        encoding="utf-8",
    )

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    script_path = os.path.join(repo_root, "tools", "generate_ep_static_eplb.py")

    for ep_world in (16, 32):
        out_path = tmp_path / f"eplb_40x{ep_world}x0.json"
        proc = subprocess.run(
            [
                sys.executable,
                script_path,
                "--counts",
                str(counts_path),
                "--output",
                str(out_path),
                "--world-size",
                str(ep_world),
                "--node-world-size",
                "8",
                "--redundant-per-rank",
                "0",
                "--placement-mode",
                "full_permutation",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Validated static Decode EPLB JSON" in proc.stdout
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert data["world_size"] == ep_world
        assert data["node_world_size"] == 8
        assert data["num_redundant_experts_per_rank"] == 0
        assert len(data["layers"]) == 40
        assert len(data["layers"]["0"]) == ep_world
        assert len(data["layers"]["0"][0]) == 384 // ep_world
        assert data["metrics"]["planned_imbalance_ratio"] < data["metrics"]["baseline_imbalance_ratio"]
