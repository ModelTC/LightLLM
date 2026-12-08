from __future__ import annotations

import os
import random
import threading
import time
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pytest
import torch
import torch.distributed as dist

from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput
from lightllm.common.basemodel.mtp_manager import MtpManager
from lightllm.common.basemodel.triton_kernel import dynamic_mtp_utils
from lightllm.models.deepseek_v4_dspark.runtime_utils import (
    DecodePerfCache,
    _sync_debug_arbiter,
    allow_cuda_sync,
    forbid_cuda_sync,
)
from lightllm.server.router.model_infer.mode_backend.dp_backend import impl as dp_impl
from lightllm.server.router.model_infer.mtp_speculative.planner import DSparkPlanner, SpecDecodePlan
from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import (
    _ForwardSlopeEstimator,
    _SlidingMedianEstimator,
)
from lightllm.server.router.model_infer.mtp_speculative.proposers.proposal_type import DSparkSpecProposal
from lightllm.server.router.model_infer.pin_mem_manager import AsyncPinnedCpuTensor
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.torch_memory_saver_utils import TorchMemorySaverWrapper


# ---------------------------------------------------------------------------
# A. CUDA Sync Guard Tests (_SyncDebugArbiter / forbid_cuda_sync / allow_cuda_sync)
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_sync_mode(monkeypatch: pytest.MonkeyPatch):
    assert not _sync_debug_arbiter._stacks, "stale sync arbiter state before test"
    state = {"mode": "default"}
    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", lambda m: state.__setitem__("mode", m))
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: state["mode"])
    yield state
    assert not _sync_debug_arbiter._stacks, "leaked sync arbiter state after test"


def test_sync_guard_env_gate_and_nesting(fake_sync_mode, monkeypatch):
    monkeypatch.delenv("LIGHTLLM_DSPARK_SYNC_GUARD", raising=False)
    with forbid_cuda_sync():
        assert fake_sync_mode["mode"] == "default"

    monkeypatch.setenv("LIGHTLLM_DSPARK_SYNC_GUARD", "1")
    fake_sync_mode["mode"] = "warn"
    with forbid_cuda_sync():
        assert fake_sync_mode["mode"] == "error"
        with allow_cuda_sync():
            assert fake_sync_mode["mode"] == "default"
            with forbid_cuda_sync():
                assert fake_sync_mode["mode"] == "error"
            assert fake_sync_mode["mode"] == "default"
        assert fake_sync_mode["mode"] == "error"
    assert fake_sync_mode["mode"] == "warn"


def test_sync_guard_interleaved_threads_no_leak(fake_sync_mode):
    steps = [threading.Event() for _ in range(3)]
    observed = {}

    def thread_a():
        with forbid_cuda_sync(force=True):
            steps[0].set()
            steps[1].wait(10)
        steps[2].set()

    def thread_b():
        steps[0].wait(10)
        with allow_cuda_sync():
            steps[1].set()
            observed["inside_overlap"] = fake_sync_mode["mode"]
            steps[2].wait(10)
            observed["after_a_exit"] = fake_sync_mode["mode"]

    ta, tb = threading.Thread(target=thread_a), threading.Thread(target=thread_b)
    ta.start()
    tb.start()
    ta.join(10)
    tb.join(10)
    assert not ta.is_alive() and not tb.is_alive()
    assert observed == {"inside_overlap": "default", "after_a_exit": "default"}
    assert fake_sync_mode["mode"] == "default"


def test_sync_guard_stress_allow_never_sees_error(fake_sync_mode):
    deadline = time.monotonic() + 0.5
    violations: List[str] = []
    barrier = threading.Barrier(6)

    def allow_worker(seed: int):
        rng = random.Random(seed)
        barrier.wait(10)
        while time.monotonic() < deadline:
            with allow_cuda_sync():
                for _ in range(rng.randrange(1, 10)):
                    if fake_sync_mode["mode"] == "error":
                        violations.append(f"allow_worker{seed} saw error")
                        return
                if rng.random() < 0.3:
                    with forbid_cuda_sync(force=True):
                        pass

    def forbid_worker(seed: int):
        rng = random.Random(seed)
        barrier.wait(10)
        while time.monotonic() < deadline:
            with forbid_cuda_sync(force=True):
                if fake_sync_mode["mode"] not in ("error", "default"):
                    violations.append(f"forbid_worker{seed} saw {fake_sync_mode['mode']}")
                    return
                if rng.random() < 0.3:
                    with allow_cuda_sync():
                        if fake_sync_mode["mode"] == "error":
                            violations.append(f"forbid_worker{seed} inner allow saw error")
                            return

    threads = [threading.Thread(target=allow_worker, args=(i,)) for i in range(3)]
    threads += [threading.Thread(target=forbid_worker, args=(100 + i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
        assert not t.is_alive()
    assert not violations
    assert fake_sync_mode["mode"] == "default"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sync_guard_gpu_catches_sync_and_allows_event():
    x = torch.ones(8, device="cuda")
    evt = torch.cuda.Event()
    with forbid_cuda_sync(force=True):
        y = x + 1
        evt.record()
        evt.synchronize()  # Intentional event wait is allowed.
        with pytest.raises(RuntimeError, match="synchroniz"):
            _ = y.sum().item()
        with allow_cuda_sync():
            assert y.sum().item() == 16.0
    assert x.sum().item() == 8.0


# ---------------------------------------------------------------------------
# B. DecodePerfCache Tests
# ---------------------------------------------------------------------------


def test_decode_perf_cache_roundtrip_and_key_isolation(tmp_path):
    cache = DecodePerfCache(
        cache_kind="dspark_kv_commit_graph",
        model_id="/models/dsv41",
        batch_sizes=[8, 16, 32],
        parallel_config={"dp": 8, "tp": 8, "enable_ep_moe": True, "mtp_step": 5},
        gpu_name="NVIDIA H200",
        cache_dir=str(tmp_path),
        ttl_s=3600,
    )
    assert cache.load() is None

    costs = {8: 0.04, 16: 0.05, 32: 0.07}
    cache.save(costs)
    files = os.listdir(tmp_path)
    assert len(files) == 1
    assert not files[0].endswith(".tmp")
    assert cache.load() == pytest.approx(costs)

    # Different batch_sizes or parallel_config misses cache.
    other = DecodePerfCache(
        cache_kind="dspark_kv_commit_graph",
        model_id="/models/dsv41",
        batch_sizes=[8, 16, 64],
        parallel_config={"dp": 8, "tp": 8, "enable_ep_moe": True, "mtp_step": 5},
        gpu_name="NVIDIA H200",
        cache_dir=str(tmp_path),
        ttl_s=3600,
    )
    assert other.load() is None


def test_decode_perf_cache_ttl_and_cleanup(tmp_path):
    cache = DecodePerfCache(
        cache_kind="dspark_kv_commit_graph",
        model_id="/models/dsv41",
        batch_sizes=[8, 16],
        parallel_config={"dp": 8},
        gpu_name="NVIDIA H200",
        cache_dir=str(tmp_path),
        ttl_s=100,
    )
    now_s = int(time.time())
    # Create an expired-and-stale file (> ttl + 2h) and a dirty file.
    stale_name = f"{cache.hash_key}.{'a' * 32}.{now_s - 10000}"
    dirty_name = "not_a_valid_cache_file.json"
    with open(tmp_path / stale_name, "w", encoding="utf-8") as fh:
        fh.write("[[8,0.1],[16,0.2]]")
    with open(tmp_path / dirty_name, "w", encoding="utf-8") as fh:
        fh.write("garbage")

    assert cache.load() is None
    assert not (tmp_path / stale_name).exists()
    assert not (tmp_path / dirty_name).exists()


def test_decode_perf_cache_rank0_broadcast(tmp_path, monkeypatch):
    broadcasted = []
    cache_rank0 = DecodePerfCache(
        cache_kind="dspark_kv_commit_graph",
        model_id="/models/dsv41",
        batch_sizes=[8, 16],
        parallel_config={"dp": 2},
        gpu_name="NVIDIA H200",
        cache_dir=str(tmp_path),
    )
    cache_rank0.save({8: 0.03, 16: 0.04})

    # Simulate rank 1: must NOT read disk directly, receives broadcast from rank 0.
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)

    def fake_broadcast(obj_list, src=0, group=None):
        broadcasted.append((src, obj_list[0]))
        obj_list[0] = {8: 0.03, 16: 0.04}

    monkeypatch.setattr(dist, "broadcast_object_list", fake_broadcast)
    cache_rank1 = DecodePerfCache(
        cache_kind="dspark_kv_commit_graph",
        model_id="/models/dsv41",
        batch_sizes=[8, 16],
        parallel_config={"dp": 2},
        gpu_name="NVIDIA H200",
        cache_dir=str(tmp_path),
    )
    loaded = cache_rank1.load()
    assert loaded == {8: 0.03, 16: 0.04}
    assert broadcasted == [(0, None)]


# ---------------------------------------------------------------------------
# C. DSparkPlanner DP Sync, Adaptive Cost Estimator & Queued Planning Tests
# ---------------------------------------------------------------------------


def _make_dspark_planner(
    *,
    target_costs: Dict[int, float],
    draft_costs: Dict[int, float],
    kv_costs: Dict[int, float],
    max_draft_step: int = 5,
    dp_size: int = 1,
    dp_sync_algo: str = "disable",
    dp_control_group=None,
    with_graph: bool = True,
    monkeypatch=None,
):
    if monkeypatch is not None:
        monkeypatch.setenv("LIGHTLLM_DSPARK_DP_SYNC_ALGO", dp_sync_algo)
    target_graph = SimpleNamespace(infer_cost_ms_by_batch_size=dict(target_costs)) if with_graph else None
    draft_graph = SimpleNamespace(infer_cost_ms_by_batch_size=dict(draft_costs)) if with_graph else None
    backend = SimpleNamespace(
        dp_size=dp_size,
        dp_control_group=dp_control_group,
        max_draft_step=max_draft_step,
        model=SimpleNamespace(graph=target_graph),
        draft_models=[
            SimpleNamespace(
                block_size=max_draft_step,
                graph=draft_graph,
                get_mtp_kv_commit_infer_costs=lambda: dict(kv_costs),
            )
        ],
    )
    return DSparkPlanner(backend=backend)


def _run_multi_rank_dp_plan(planners: List[DSparkPlanner], req_nums: List[int], width: int, monkeypatch):
    """Run multiple DSparkPlanner instances concurrently with simulated Gloo collectives."""
    world_size = len(planners)
    barrier = threading.Barrier(world_size)
    lock = threading.Lock()
    state: Dict[str, object] = {}
    collective_seq = [0]

    def fake_get_world_size(group=None):
        return world_size

    def fake_all_gather(output_list, input_tensor, group=None):
        with lock:
            seq = collective_seq[0]
            slot = state.setdefault(f"gather_{seq}", [])
            slot.append(input_tensor.clone())
        barrier.wait(5)
        with lock:
            vals = list(state[f"gather_{seq}"])
        for dst, src in zip(output_list, vals):
            dst.copy_(src)
        barrier.wait(5)
        with lock:
            if collective_seq[0] == seq:
                collective_seq[0] += 1
        barrier.wait(5)

    def fake_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None):
        with lock:
            seq = collective_seq[0]
            slot = state.setdefault(f"reduce_{seq}", [])
            slot.append(tensor.clone())
        barrier.wait(5)
        with lock:
            stacked = torch.stack(state[f"reduce_{seq}"], dim=0)
            reduced = stacked.sum(dim=0) if op == dist.ReduceOp.SUM else stacked.max(dim=0).values
        tensor.copy_(reduced)
        barrier.wait(5)
        with lock:
            if collective_seq[0] == seq:
                collective_seq[0] += 1
        barrier.wait(5)

    monkeypatch.setattr(dist, "get_world_size", fake_get_world_size)
    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    plans: List[SpecDecodePlan | None] = [None] * world_size
    errors: List[BaseException] = []

    def worker(rank: int):
        try:
            reqs = [SimpleNamespace(cur_output_len=2)] * req_nums[rank]
            plans[rank] = planners[rank].plan(decode_reqs=reqs, origin_batch_size=req_nums[rank] * width)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
        assert not t.is_alive()
    assert not errors, errors
    return plans, collective_seq[0]


def test_dspark_planner_dp_sync_complex_prevents_low_conf_rank_starvation(monkeypatch):
    """When rank 1 needs Q=96 (high confidence), rank 0 (low confidence) should not shrink to Q=16 and waste tokens."""
    target_costs = {16: 10.0, 32: 10.5, 48: 11.0, 64: 11.5, 96: 13.0, 128: 25.0}
    draft_costs = {80: 1.0, 128: 1.5}
    kv_costs = {16: 0.05, 32: 0.06, 48: 0.07, 64: 0.08, 96: 0.10, 128: 0.12}
    fake_group = object()

    planners = [
        _make_dspark_planner(
            target_costs=target_costs,
            draft_costs=draft_costs,
            kv_costs=kv_costs,
            max_draft_step=5,
            dp_size=2,
            dp_sync_algo="complex",
            dp_control_group=fake_group,
            monkeypatch=monkeypatch,
        )
        for _ in range(2)
    ]
    # Rank 0: low confidence (locally prefers Q=16); Rank 1: high confidence (locally prefers Q=96).
    rank0_probs = np.full((16, 5), 0.04, dtype=np.float64)
    rank1_probs = np.full((16, 5), 0.95, dtype=np.float64)
    for _ in range(2):
        planners[0]._update_confidence_probs(rank0_probs, req_num=16)
        planners[1]._update_confidence_probs(rank1_probs, req_num=16)

    # Confirm rank 0 locally prefers 16, while rank 1 locally prefers 96.
    local0 = planners[0]._select_dynamic_batch_size_from_survival_scores(16, np.cumprod(rank0_probs, axis=1))
    local1 = planners[1]._select_dynamic_batch_size_from_survival_scores(16, np.cumprod(rank1_probs, axis=1))
    assert local0 == 16
    assert local1 == 96

    plans, num_collectives = _run_multi_rank_dp_plan(planners, req_nums=[16, 16], width=6, monkeypatch=monkeypatch)
    # Both ranks agree on the globally optimal Q=96 (rank 0 keeps draft tokens while waiting on rank 1).
    assert plans[0].dynamic_batch_size == 96
    assert plans[1].dynamic_batch_size == 96
    assert num_collectives == 3  # bounds MAX, expected SUM, times MAX


def test_dspark_planner_dp_sync_complex_handles_empty_rank_without_deadlock(monkeypatch):
    target_costs = {8: 5.0, 16: 6.0, 32: 7.0, 48: 15.0}
    draft_costs = {40: 1.0}
    kv_costs = {8: 0.05, 16: 0.06, 32: 0.07, 48: 0.10}
    fake_group = object()

    planners = [
        _make_dspark_planner(
            target_costs=target_costs,
            draft_costs=draft_costs,
            kv_costs=kv_costs,
            max_draft_step=5,
            dp_size=2,
            dp_sync_algo="complex",
            dp_control_group=fake_group,
            monkeypatch=monkeypatch,
        )
        for _ in range(2)
    ]
    high_probs = np.full((8, 5), 0.9, dtype=np.float64)
    for _ in range(2):
        planners[0]._update_confidence_probs(high_probs, req_num=8)
    # Rank 1 is completely empty (0 requests, never updated confidence).
    plans, _ = _run_multi_rank_dp_plan(planners, req_nums=[8, 0], width=6, monkeypatch=monkeypatch)
    assert plans[0].dynamic_batch_size == 32
    assert plans[1].dynamic_batch_size == 0


def test_dspark_planner_dp_sync_complex_skips_extra_collectives_when_ranks_agree(monkeypatch):
    target_costs = {8: 5.0, 16: 6.0, 32: 7.0, 48: 15.0}
    draft_costs = {40: 1.0}
    kv_costs = {8: 0.05, 16: 0.06, 32: 0.07, 48: 0.10}
    fake_group = object()

    planners = [
        _make_dspark_planner(
            target_costs=target_costs,
            draft_costs=draft_costs,
            kv_costs=kv_costs,
            max_draft_step=5,
            dp_size=2,
            dp_sync_algo="complex",
            dp_control_group=fake_group,
            monkeypatch=monkeypatch,
        )
        for _ in range(2)
    ]
    probs = np.full((8, 5), 0.9, dtype=np.float64)
    for _ in range(2):
        for p in planners:
            p._update_confidence_probs(probs, req_num=8)

    plans, num_collectives = _run_multi_rank_dp_plan(planners, req_nums=[8, 8], width=6, monkeypatch=monkeypatch)
    assert plans[0].dynamic_batch_size == 32
    assert plans[1].dynamic_batch_size == 32
    assert num_collectives == 1  # Fast path: single bounds all_reduce!


def test_dspark_planner_dp_sync_simple_upper_median_and_floor(monkeypatch):
    target_costs = {8: 5.0, 16: 6.0, 32: 7.0, 48: 8.0, 64: 20.0}
    draft_costs = {40: 1.0}
    kv_costs = {8: 0.05, 16: 0.05, 32: 0.05, 48: 0.05, 64: 0.05}
    fake_group = object()

    planners = [
        _make_dspark_planner(
            target_costs=target_costs,
            draft_costs=draft_costs,
            kv_costs=kv_costs,
            max_draft_step=5,
            dp_size=4,
            dp_sync_algo="simple",
            dp_control_group=fake_group,
            monkeypatch=monkeypatch,
        )
        for _ in range(4)
    ]
    # Rank 0,1: low confidence -> local_best=8; Rank 2,3: high confidence -> local_best=48.
    # Sorted choices = [8, 8, 48, 48], upper median = choices[2] = 48.
    for _ in range(2):
        planners[0]._update_confidence_probs(np.full((8, 5), 0.05), req_num=8)
        planners[1]._update_confidence_probs(np.full((8, 5), 0.05), req_num=8)
        planners[2]._update_confidence_probs(np.full((8, 5), 0.95), req_num=8)
        planners[3]._update_confidence_probs(np.full((8, 5), 0.95), req_num=8)

    plans, num_collectives = _run_multi_rank_dp_plan(planners, req_nums=[8, 8, 8, 8], width=6, monkeypatch=monkeypatch)
    assert [p.dynamic_batch_size for p in plans] == [48, 48, 48, 48]
    assert num_collectives == 1


def test_dspark_planner_graph_cliff_protection_and_plan_next_queued(monkeypatch):
    target_costs = {32: 10.0, 64: 11.0, 128: 13.0}
    draft_costs = {160: 2.0}
    kv_costs = {32: 0.05, 64: 0.06, 128: 0.08}
    planner = _make_dspark_planner(
        target_costs=target_costs,
        draft_costs=draft_costs,
        kv_costs=kv_costs,
        max_draft_step=5,
        dp_size=1,
        dp_sync_algo="disable",
        with_graph=True,
        monkeypatch=monkeypatch,
    )
    reqs = [SimpleNamespace(cur_output_len=2)] * 32
    # Cold start: origin_batch_size=192 exceeds graph_max=128, but req_num=32 <= 128 -> stay inside CUDA graph!
    cold_plan = planner.plan(decode_reqs=reqs, origin_batch_size=192)
    assert cold_plan.dynamic_batch_size == 128

    # After 1 confidence update: plan_next_queued (1 step ahead) already uses latest scores without popping 2-step queue.
    planner._update_confidence_probs(np.full((32, 5), 0.05), req_num=32)
    assert len(planner._pending_survival_scores) == 1
    queued_plan = planner.plan_next_queued(decode_reqs=reqs, origin_batch_size=192)
    assert queued_plan.dynamic_batch_size == 32
    assert len(planner._pending_survival_scores) == 1  # Unmutated!


def test_dspark_adaptive_runtime_estimators(monkeypatch):
    med = _SlidingMedianEstimator(window_size=5, min_samples=3)
    assert med.get() is None
    for v in (10.0, 2.0, 4.0):
        med.update(v)
    assert med.get() == pytest.approx(4.0)
    for v in (100.0, 100.0, 100.0):
        med.update(v)
    assert med.get() == pytest.approx(100.0)

    slope = _ForwardSlopeEstimator(window_size=30, min_samples=5)
    assert slope.get() == 0.0
    for _ in range(5):
        slope.update(32, 0.2)
    assert slope.get() == pytest.approx(0.2)
    for _ in range(5):
        slope.update(64, 0.6)
    assert slope.get() == pytest.approx(0.4)

    # Verify safe defaults (opt-in): DP sync disabled and adaptive cost off when env vars are unset.
    monkeypatch.delenv("LIGHTLLM_DSPARK_DP_SYNC_ALGO", raising=False)
    monkeypatch.delenv("LIGHTLLM_DSPARK_ADAPTIVE_COST", raising=False)
    default_planner = _make_dspark_planner(
        target_costs={16: 5.0, 32: 5.5, 64: 6.5},
        draft_costs={80: 0.5},
        kv_costs={16: 0.05, 32: 0.06, 64: 0.07},
        max_draft_step=5,
        dp_size=8,
        dp_sync_algo=None,
        monkeypatch=None,
    )
    assert default_planner.dp_sync_algorithm == "disable"
    assert default_planner.enable_adaptive_cost is False

    # Verify high context-length slope shifts planner toward smaller Q when opt-in adaptive cost is enabled,
    # while ignoring tiny graph_size < 16 (e.g. C=1 prompts where constant KV-read latency distorts slope).
    monkeypatch.setenv("LIGHTLLM_DSPARK_ADAPTIVE_COST", "1")
    planner = _make_dspark_planner(
        target_costs={6: 4.0, 16: 5.0, 32: 5.5, 64: 6.5},
        draft_costs={80: 0.5},
        kv_costs={6: 0.04, 16: 0.05, 32: 0.06, 64: 0.07},
        max_draft_step=5,
        dp_size=1,
        dp_sync_algo="disable",
        monkeypatch=monkeypatch,
    )
    assert planner.enable_adaptive_cost is True
    for _ in range(15):
        planner.update_runtime(req_num=1, verify_batch_size=6, target_ms=10.0, overhead_ms=0.0)
    assert planner._get_forward_slope_ms() == 0.0

    probs = np.full((16, 5), 0.65, dtype=np.float64)
    before_q = planner._select_dynamic_batch_size_from_survival_scores(16, np.cumprod(probs, axis=1))
    assert before_q == 64

    # Simulate long-context attention adding +0.5 ms per verify token.
    for _ in range(12):
        planner.update_runtime(req_num=16, verify_batch_size=64, target_ms=6.5 + 0.5 * 64, overhead_ms=0.0)
    after_q = planner._select_dynamic_batch_size_from_survival_scores(16, np.cumprod(probs, axis=1))
    assert after_q < before_q


def test_dspark_planner_resets_stale_scores_when_rank_becomes_idle(monkeypatch):
    planner = _make_dspark_planner(
        target_costs={1: 4.0, 2: 4.5, 6: 6.0},
        draft_costs={5: 0.5},
        kv_costs={1: 0.04, 2: 0.04, 6: 0.05},
        max_draft_step=5,
        dp_size=1,
        dp_sync_algo="disable",
        monkeypatch=monkeypatch,
    )
    for _ in range(2):
        planner._update_confidence_probs(np.full((1, 5), 0.01), req_num=1)
    assert planner._latest_survival_scores is not None

    # Rank becomes idle (req_num=0): clears stale confidence from prior finished request.
    idle_plan = planner.plan_next_queued(decode_reqs=[], origin_batch_size=0)
    assert idle_plan.dynamic_batch_size == 0
    assert planner._latest_survival_scores is None
    assert len(planner._pending_survival_scores) == 0

    # Next fresh request starts deterministically at full width (6).
    fresh_plan = planner.plan_next_queued(decode_reqs=[SimpleNamespace(cur_output_len=1)], origin_batch_size=6)
    assert fresh_plan.dynamic_batch_size == 6


# ---------------------------------------------------------------------------
# D. Triton Kernels: HOLD-safe cumprod, dynamic stage_next_dspark_target_rows,
#    and copy_and_pad_kv_commit_meta (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cumprod_hold_req_id_no_race_and_loses_to_live_drafts():
    hold_id = 5
    max_draft_step = 3
    scores = torch.zeros((8, 16), dtype=torch.float32, device="cuda")
    # Req 0: live with very low confidence (0.01); Req 1, 2: both HOLD_REQUEST_ID!
    scores[0, :4] = torch.tensor([1.0, 0.02, 0.02, 0.02], device="cuda")
    scores[hold_id, :4] = torch.tensor([1.0, 0.99, 0.99, 0.99], device="cuda")
    hold_before = scores[hold_id].clone()

    b_req_idx = torch.tensor(
        [0, 0, 0, 0, hold_id, hold_id, hold_id, hold_id, hold_id, hold_id, hold_id, hold_id],
        dtype=torch.int32,
        device="cuda",
    )
    with forbid_cuda_sync(force=True):
        mask = dynamic_mtp_utils.sample_dynamic_mtp_row_mask(
            dynamic_batch_size=6,  # 3 base rows + 3 draft rows -> ALL 3 draft rows must go to live Req 0!
            b_req_idx=b_req_idx,
            req_to_next_token_scores=scores,
            max_draft_step=max_draft_step,
            hold_req_id=hold_id,
        )
    torch.cuda.synchronize()
    # Req 0 gets all 4 rows; HOLD slots get only their base row (offset 0).
    assert mask.cpu().tolist() == [1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0]
    # HOLD row in req_to_next_token_scores was never overwritten (no multi-CTA race).
    assert torch.equal(scores[hold_id], hold_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stage_next_dspark_target_rows_dynamic_compacted_sampled():
    width = 4
    hold_id = 99
    # Previous step had 3 requests compacted to variable widths [2, 4, 1] -> starts [0, 2, 6].
    source_start_loc = torch.tensor([0, 2, 6], dtype=torch.int32, device="cuda")
    accepted = torch.tensor([2, 3, 1], dtype=torch.int32, device="cuda")
    # Compacted sampled tokens (length 7):
    # src 0 (rows 0..1): [10, 11] -> no EOS, accepted 2
    # src 1 (rows 2..5): [20, 2, 22, 23] -> EOS=2 at pos 1 (< accepted 3)!
    # src 2 (row 6):     [30] -> accepted 1 (hits remaining=1!)
    sampled = torch.tensor([10, 11, 20, 2, 22, 23, 30], dtype=torch.int64, device="cuda")
    eos_ids = torch.tensor([2, 9], dtype=torch.int64, device="cuda")

    # Next step has 4 requests: src 0 (continuing), src 1 (EOS stop), src 2 (max_tokens stop), new req (-1).
    req_ids_list = [10, 11, 12, 13]
    source_groups = torch.tensor([0, 1, 2, -1], dtype=torch.int32, device="cuda")
    remaining = torch.tensor([5, 5, 1, 10], dtype=torch.int32, device="cuda")
    eos_enabled = torch.tensor([1, 1, 1, 1], dtype=torch.int32, device="cuda")

    row_req = torch.tensor(req_ids_list, dtype=torch.int32, device="cuda").repeat_interleave(width)
    row_seq = torch.tensor(
        [10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 42, 43], dtype=torch.int32, device="cuda"
    )
    row_mtp = torch.arange(width, dtype=torch.int32, device="cuda").repeat(4)
    row_delta = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda").repeat_interleave(width)
    row_shared = torch.tensor([5, 6, 7, 8], dtype=torch.int32, device="cuda").repeat_interleave(width)
    row_radix = torch.tensor([100, 101, 102, 103], dtype=torch.int64, device="cuda").repeat_interleave(width)

    token_table = torch.arange(20 * width, dtype=torch.int64, device="cuda").view(20, width) + 1000

    with forbid_cuda_sync(force=True):
        out_req, out_seq, out_mtp, out_delta, out_shared, out_radix, out_ids = (
            dynamic_mtp_utils.stage_next_dspark_target_rows_dynamic(
                (row_req, row_seq, row_mtp, row_delta, row_shared, row_radix),
                accepted=accepted,
                sampled=sampled,
                remaining=remaining,
                eos_enabled=eos_enabled,
                eos_ids=eos_ids,
                token_table=token_table,
                width=width,
                hold_req_id=hold_id,
                source_groups=source_groups,
                source_start_loc=source_start_loc,
            )
        )
    torch.cuda.synchronize()

    # Group 0 (continuing, accepted=2): kept, seq += 2
    assert out_req[:4].cpu().tolist() == [10, 10, 10, 10]
    assert out_seq[:4].cpu().tolist() == [12, 13, 14, 15]
    assert out_ids[:4].cpu().tolist() == token_table[10].cpu().tolist()
    # Group 1 (EOS in accepted prefix): finished -> HOLD
    assert out_req[4:8].cpu().tolist() == [hold_id] * 4
    assert out_seq[4:8].cpu().tolist() == [2] * 4
    assert out_ids[4:8].cpu().tolist() == [1] * 4
    # Group 2 (accepted >= remaining): finished -> HOLD
    assert out_req[8:12].cpu().tolist() == [hold_id] * 4
    assert out_seq[8:12].cpu().tolist() == [2] * 4
    # Group 3 (newly admitted source=-1): kept, seq unchanged (+0)
    assert out_req[12:16].cpu().tolist() == [13, 13, 13, 13]
    assert out_seq[12:16].cpu().tolist() == [40, 41, 42, 43]
    assert out_ids[12:16].cpu().tolist() == token_table[13].cpu().tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("live_rows,padded_rows", [(1, 8), (8, 8), (13, 16), (130, 256)])
def test_copy_and_pad_kv_commit_meta(live_rows: int, padded_rows: int):
    hold_id = 777
    src_req = torch.arange(live_rows, dtype=torch.int32, device="cuda") + 10
    src_seq = torch.arange(live_rows, dtype=torch.int32, device="cuda") + 100
    dst_req = torch.full((padded_rows,), -1, dtype=torch.int32, device="cuda")
    dst_seq = torch.full((padded_rows,), -1, dtype=torch.int32, device="cuda")

    with forbid_cuda_sync(force=True):
        dynamic_mtp_utils.copy_and_pad_kv_commit_meta(
            src_req, src_seq, dst_req, dst_seq, live_rows, padded_rows, hold_id
        )
    torch.cuda.synchronize()
    assert dst_req[:live_rows].cpu().tolist() == src_req.cpu().tolist()
    assert dst_seq[:live_rows].cpu().tolist() == src_seq.cpu().tolist()
    assert dst_req[live_rows:].cpu().tolist() == [hold_id] * (padded_rows - live_rows)
    assert dst_seq[live_rows:].cpu().tolist() == [2] * (padded_rows - live_rows)


# ---------------------------------------------------------------------------
# E. DSpark _commit_kv CUDA Graph Capture & Replay Tests (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dspark_commit_kv_cudagraph_capture_replay_and_prefill_safety():
    """Verify decode _commit_kv CUDA graph matches eager bit-for-bit, honors HOLD padding, and keeps prefill eager."""
    # Import DeepseekV4DSparkModel methods cleanly without requiring vllm.
    import importlib.util
    import sys

    # Minimal mock model exercising the exact _capture_kv_commit_cudagraphs / _commit_kv / _replay_kv_commit_graph logic.
    from lightllm.models.deepseek_v4_dspark.infer_struct import DeepseekV4DSparkInferStateInfo

    # Check if full model module can be imported; if vllm is missing on m39, test via extracted methods or module stub.
    try:
        from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel
    except ModuleNotFoundError:
        # Stub vllm.v1.attention.ops.flashmla only if absent in CPU/local venv.
        stub_mod = SimpleNamespace(flashmla=SimpleNamespace())
        sys.modules.setdefault("vllm", SimpleNamespace(v1=SimpleNamespace(attention=SimpleNamespace(ops=stub_mod))))
        sys.modules.setdefault("vllm.v1", sys.modules["vllm"].v1)
        sys.modules.setdefault("vllm.v1.attention", sys.modules["vllm"].v1.attention)
        sys.modules.setdefault("vllm.v1.attention.ops", stub_mod)
        from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel

    hold_req_id = 31
    hold_swa_slot = 63
    swa_capacity = 8
    in_dim = 16
    out_dim = 8

    proj_w = torch.randn((out_dim, in_dim), dtype=torch.float32, device="cuda") * 0.1
    swa_buf_graph = torch.zeros((64, out_dim), dtype=torch.float32, device="cuda")
    swa_buf_eager = torch.zeros((64, out_dim), dtype=torch.float32, device="cuda")

    class _FakeInferState:
        def init_kv_commit_state(self, model):
            is_hold = self.b_req_idx == model.req_manager.HOLD_REQUEST_ID
            slots = (self.b_req_idx * swa_capacity + (self.b_seq_len - 1) % swa_capacity).to(torch.int64)
            self.dsv4_swa_write_slots = torch.where(is_hold, torch.full_like(slots, hold_swa_slot), slots)

    class _FakePreInfer:
        def context_forward(self, _ids, infer_state, _weight):
            out = infer_state.mtp_draft_input_hiddens @ proj_w.t()
            infer_state.mtp_draft_input_hiddens = None
            return out

    class _FakeLayer:
        def __init__(self, target_buf):
            self.target_buf = target_buf

        def context_forward(self, hidden, infer_state, _weight):
            self.target_buf.index_copy_(0, infer_state.dsv4_swa_write_slots, hidden)
            return hidden

    def _build_fake_model(target_buf):
        m = DeepseekV4DSparkModel.__new__(DeepseekV4DSparkModel)
        m.infer_state_class = _FakeInferState
        m.is_mtp_draft_model = True
        m.data_type = torch.float32
        m.req_manager = SimpleNamespace(HOLD_REQUEST_ID=hold_req_id, HOLD_SWA_SLOT=hold_swa_slot)
        m.mem_manager = SimpleNamespace()
        m.decode_att_backend = SimpleNamespace(create_att_decode_state=lambda infer_state: None)
        m.pre_post_weight = SimpleNamespace(main_proj_weight_=SimpleNamespace(in_dim=in_dim))
        m.pre_infer = _FakePreInfer()
        m.layers_infer = [_FakeLayer(target_buf)]
        m.trans_layers_weight = [None]
        m.graph = SimpleNamespace(
            mempool=torch.cuda.graph_pool_handle(),
            torch_memory_saver=TorchMemorySaverWrapper(False),
        )
        m._kv_commit_graphs = {}
        m._kv_commit_graph_batch_sizes = []
        m._kv_commit_static_inputs = None
        return m

    graph_model = _build_fake_model(swa_buf_graph)
    eager_model = _build_fake_model(swa_buf_eager)

    # Capture buckets [4, 8, 16].
    graph_model._capture_kv_commit_cudagraphs([4, 8, 16])
    assert graph_model._kv_commit_graph_batch_sizes == [4, 8, 16]
    assert set(graph_model._kv_commit_graphs) == {4, 8, 16}

    # Test decode replay for partial (3->4, 5->8) and exact (16->16) batches under forbid_cuda_sync!
    for batch_size in (3, 5, 16):
        swa_buf_graph.zero_()
        swa_buf_eager.zero_()
        b_req_idx = torch.arange(batch_size, dtype=torch.int32, device="cuda") % 6
        b_seq_len = torch.arange(batch_size, dtype=torch.int32, device="cuda") + 2
        hiddens = torch.randn((batch_size, in_dim), dtype=torch.float32, device="cuda")
        model_input = SimpleNamespace(
            is_prefill=False,
            batch_size=batch_size,
            input_ids=torch.ones(batch_size, dtype=torch.int64, device="cuda"),
            b_req_idx=b_req_idx,
            b_seq_len=b_seq_len,
            mtp_draft_input_hiddens=hiddens,
        )
        with forbid_cuda_sync(force=True):
            out_g = graph_model._commit_kv(model_input)
        out_e = eager_model._commit_kv(model_input)
        torch.cuda.synchronize()
        assert out_g.logits.shape == (batch_size, 1)
        assert out_e.logits.shape == (batch_size, 1)
        # All live slots match bit-for-bit; only HOLD_SWA_SLOT may differ due to padding rows.
        torch.testing.assert_close(swa_buf_graph[:hold_swa_slot], swa_buf_eager[:hold_swa_slot], rtol=0, atol=0)

    # Empty decode batch returns early without launching a graph.
    empty_in = SimpleNamespace(
        is_prefill=False,
        batch_size=0,
        input_ids=torch.empty((0,), dtype=torch.int64, device="cuda"),
        mtp_draft_input_hiddens=torch.empty((0, in_dim), dtype=torch.float32, device="cuda"),
    )
    assert graph_model._commit_kv(empty_in).logits.shape == (0, 1)

    # Batch exceeding max captured bucket (20 > 16) falls back cleanly to eager.
    large_in = SimpleNamespace(
        is_prefill=False,
        batch_size=20,
        input_ids=torch.ones(20, dtype=torch.int64, device="cuda"),
        b_req_idx=torch.arange(20, dtype=torch.int32, device="cuda") % 6,
        b_seq_len=torch.arange(20, dtype=torch.int32, device="cuda") + 2,
        mtp_draft_input_hiddens=torch.randn((20, in_dim), dtype=torch.float32, device="cuda"),
    )
    swa_buf_graph.zero_()
    swa_buf_eager.zero_()
    graph_model._commit_kv(large_in)
    eager_model._commit_kv(large_in)
    torch.cuda.synchronize()
    torch.testing.assert_close(swa_buf_graph[:hold_swa_slot], swa_buf_eager[:hold_swa_slot], rtol=0, atol=0)

    # Prefill MUST bypass decode CUDA graphs and call _commit_kv_eager!
    prefill_called = []
    graph_model._commit_kv_eager = lambda mi: prefill_called.append(mi) or ModelOutput(
        logits=mi.mtp_draft_input_hiddens.new_empty((mi.batch_size, 1))
    )
    prefill_in = SimpleNamespace(
        is_prefill=True,
        batch_size=4,
        input_ids=torch.ones(4, dtype=torch.int64, device="cuda"),
        mtp_draft_input_hiddens=torch.randn((4, in_dim), dtype=torch.float32, device="cuda"),
    )
    graph_model._commit_kv(prefill_in)
    assert prefill_called == [prefill_in]


# ---------------------------------------------------------------------------
# F. Queued Dynamic-Verify Backend Integration Tests
# ---------------------------------------------------------------------------


def test_plan_next_dspark_kv_uses_dynamic_planned_rows(monkeypatch):
    backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=5)
    backend.extra_post_req_handle_func = None
    backend.draft_models = [SimpleNamespace(block_size=5)]
    backend.model = SimpleNamespace(
        graph=SimpleNamespace(
            can_run=lambda rows, seq_len: rows <= 128 and seq_len <= 1024,
            need_capture=lambda rows: False,
        ),
        _align_decode_batch_size=lambda rows: rows,
        req_manager=SimpleNamespace(req_to_token_indexs=SimpleNamespace(shape=(256, 1024))),
    )
    reqs = [
        SimpleNamespace(
            mtp_step=5,
            stop_sequences=[],
            cur_kv_len=100,
            _kv_cache_alloc_need=lambda kv_end: 0,
        )
        for _ in range(32)
    ]
    monkeypatch.setattr(dp_impl.g_infer_context, "get_can_alloc_token_num", lambda: 1000)

    # Fixed width 32*6=192 > 128 -> vetoed with graph_limits!
    assert backend._plan_next_dspark_kv(reqs) == (None, "graph_limits")
    # Dynamic planned_rows=128 <= 128 -> succeeds!
    allocs, veto = backend._plan_next_dspark_kv(reqs, planned_rows=128)
    assert veto is None
    assert allocs == [0] * 32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compact_queued_dspark_target_handles_dynamic_varlen_rows():
    backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=3)  # width = 4

    def _make_req(idx: int, finished: bool = False, aborted: bool = False):
        return SimpleNamespace(
            req_idx=idx,
            infer_aborted=aborted,
            finish_status=SimpleNamespace(is_finished=lambda: finished),
            multimodal_params={"images": [{"req": idx}], "audios": []},
        )

    # Case 1: fast path (all live) still aligns multimodal_params with dynamic compacted rows.
    r0_live, r1_live, r2_live = _make_req(0), _make_req(1), _make_req(2)
    mask_cpu = torch.tensor([1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0], dtype=torch.int32)
    evt = torch.cuda.Event()
    evt.record()
    async_mask_fast = AsyncPinnedCpuTensor(tensor=mask_cpu, ready_event=evt)
    queued_fast = dp_impl.QueuedDSparkTarget(
        requests=[r0_live, r1_live, r2_live],
        model_input=SimpleNamespace(batch_size=7, multimodal_params=[{"images": [], "audios": []}] * 12),
        model_output=SimpleNamespace(),
        timing_events=None,
        timing_start=None,
        selected_row_mask_cpu=async_mask_fast,
    )
    assert backend._compact_queued_dspark_target(queued_fast) == [r0_live, r1_live, r2_live]
    assert queued_fast.run_reqs == [r0_live, r0_live, r0_live, r1_live, r2_live, r2_live, r2_live]
    assert queued_fast.model_input.multimodal_params == [req.multimodal_params for req in queued_fast.run_reqs]

    # Case 2: r1 finished -> compacts GPU tensors, logits_token_ids, and per-request multimodal_params.
    r0, r1, r2 = _make_req(0), _make_req(1, finished=True), _make_req(2)
    async_mask = AsyncPinnedCpuTensor(tensor=mask_cpu, ready_event=evt)

    model_input = ModelInput(
        batch_size=7,
        total_token_num=70,
        max_q_seq_len=1,
        max_kv_seq_len=20,
        input_ids=torch.tensor([10, 11, 12, 99, 20, 21, 22], dtype=torch.int64, device="cuda"),
        b_req_idx=torch.tensor([0, 0, 0, 99, 2, 2, 2], dtype=torch.int32, device="cuda"),
        b_mtp_index=torch.tensor([0, 1, 2, 0, 0, 1, 2], dtype=torch.int32, device="cuda"),
        b_seq_len=torch.tensor([5, 6, 7, 2, 8, 9, 10], dtype=torch.int32, device="cuda"),
        b_position_delta=torch.zeros(7, dtype=torch.int32, device="cuda"),
        b_shared_seq_len=torch.zeros(7, dtype=torch.int32, device="cuda"),
        b_shared_radix_node_id=torch.full((7,), -1, dtype=torch.int64, device="cuda"),
        is_prefill=False,
        multimodal_params=[{"images": [], "audios": []}] * 7,
    )
    logits_token_ids = torch.arange(7 * 4, dtype=torch.int64, device="cuda").view(7, 4) + 100
    model_output = ModelOutput(
        logits=torch.arange(7 * 4, dtype=torch.float32, device="cuda").view(7, 4),
        logits_token_ids=logits_token_ids,
        mtp_collector=SimpleNamespace(
            spec_hidden=torch.arange(7 * 2, dtype=torch.float32, device="cuda").view(7, 2),
        ),
    )
    queued = dp_impl.QueuedDSparkTarget(
        requests=[r0, r1, r2],
        model_input=model_input,
        model_output=model_output,
        timing_events=None,
        timing_start=None,
        selected_row_mask_cpu=async_mask,
    )

    # Ensure overlap stream exists.
    dp_impl.g_infer_context.overlap_stream = torch.cuda.current_stream()
    live = backend._compact_queued_dspark_target(queued)
    torch.cuda.synchronize()

    assert live == [r0, r2]
    assert queued.run_reqs == [r0, r0, r0, r2, r2, r2]
    assert queued.model_input.batch_size == 6
    assert queued.model_input.multimodal_params == [req.multimodal_params for req in queued.run_reqs]
    assert queued.model_input.input_ids.cpu().tolist() == [10, 11, 12, 20, 21, 22]
    assert queued.model_input.b_req_idx.cpu().tolist() == [0, 0, 0, 2, 2, 2]
    assert queued.model_output.logits.shape == (6, 4)
    assert queued.model_output.logits_token_ids.shape == (6, 4)
    assert queued.model_output.mtp_collector.spec_hidden.shape == (6, 2)
    # Row 3 (r1's HOLD row) was dropped cleanly.
    expected_rows = [0, 1, 2, 4, 5, 6]
    assert torch.equal(queued.model_output.logits.cpu(), torch.arange(7 * 4, dtype=torch.float32).view(7, 4)[expected_rows])
    assert torch.equal(
        queued.model_output.logits_token_ids.cpu(),
        (torch.arange(7 * 4, dtype=torch.int64).view(7, 4) + 100)[expected_rows],
    )


def test_compact_queued_dspark_target_cpu_multimodal_and_logits_token_ids(monkeypatch):
    """CPU-runnable check for multimodal_params alignment and logits_token_ids compaction."""
    from contextlib import nullcontext

    backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=3)  # width = 4

    def _make_req(idx: int, finished: bool = False):
        return SimpleNamespace(
            req_idx=idx,
            infer_aborted=False,
            finish_status=SimpleNamespace(is_finished=lambda: finished),
            multimodal_params={"images": [{"req": idx}], "audios": []},
        )

    mask_cpu = torch.tensor([1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0], dtype=torch.int32)
    async_mask = SimpleNamespace(tensor=mask_cpu, wait=lambda: None)

    # Fast path (all live): multimodal_params realigned from stale length-12 list to exact 6 compacted rows.
    r0, r1, r2 = _make_req(0), _make_req(1), _make_req(2)
    queued_fast = dp_impl.QueuedDSparkTarget(
        requests=[r0, r1, r2],
        model_input=SimpleNamespace(batch_size=6, multimodal_params=[{"images": [], "audios": []}] * 12),
        model_output=SimpleNamespace(),
        timing_events=None,
        timing_start=None,
        selected_row_mask_cpu=async_mask,
    )
    assert backend._compact_queued_dspark_target(queued_fast) == [r0, r1, r2]
    assert queued_fast.run_reqs == [r0, r0, r1, r2, r2, r2]
    assert queued_fast.model_input.multimodal_params == [req.multimodal_params for req in queued_fast.run_reqs]

    # Compaction path (r1 finished): compacts logits, logits_token_ids, spec_hidden, and multimodal_params.
    r1_done = _make_req(1, finished=True)
    monkeypatch.setattr(dp_impl.torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(dp_impl.g_infer_context, "get_overlap_stream", lambda: None)
    monkeypatch.setattr(
        dp_impl.g_pin_mem_manager,
        "gen_from_list",
        lambda *, data, dtype, **_: SimpleNamespace(cuda=lambda non_blocking=True: torch.tensor(data, dtype=dtype)),
    )
    model_input = SimpleNamespace(
        batch_size=6,
        input_ids=torch.tensor([10, 11, 99, 20, 21, 22], dtype=torch.int64),
        b_req_idx=torch.tensor([0, 0, 99, 2, 2, 2], dtype=torch.int32),
        b_mtp_index=torch.tensor([0, 1, 0, 0, 1, 2], dtype=torch.int32),
        b_seq_len=torch.tensor([5, 6, 2, 8, 9, 10], dtype=torch.int32),
        b_position_delta=torch.zeros(6, dtype=torch.int32),
        b_shared_seq_len=torch.zeros(6, dtype=torch.int32),
        b_shared_radix_node_id=torch.full((6,), -1, dtype=torch.int64),
        multimodal_params=[{"images": [], "audios": []}] * 12,
    )
    model_output = ModelOutput(
        logits=torch.arange(6 * 3, dtype=torch.float32).view(6, 3),
        logits_token_ids=torch.arange(6 * 3, dtype=torch.int64).view(6, 3) + 50,
        mtp_collector=SimpleNamespace(spec_hidden=torch.arange(6 * 2, dtype=torch.float32).view(6, 2)),
    )
    queued = dp_impl.QueuedDSparkTarget(
        requests=[r0, r1_done, r2],
        model_input=model_input,
        model_output=model_output,
        timing_events=None,
        timing_start=None,
        selected_row_mask_cpu=async_mask,
    )
    assert backend._compact_queued_dspark_target(queued) == [r0, r2]
    assert queued.run_reqs == [r0, r0, r2, r2, r2]
    assert queued.model_input.batch_size == 5
    assert queued.model_input.multimodal_params == [req.multimodal_params for req in queued.run_reqs]
    expected_rows = [0, 1, 3, 4, 5]
    assert torch.equal(queued.model_output.logits, torch.arange(6 * 3, dtype=torch.float32).view(6, 3)[expected_rows])
    assert torch.equal(
        queued.model_output.logits_token_ids,
        (torch.arange(6 * 3, dtype=torch.int64).view(6, 3) + 50)[expected_rows],
    )


def test_queued_dynamic_decode_drains_cleanly_for_prefill_in_normal_mode(monkeypatch):
    """In normal mode with queue_dspark_target + dynamic verify, arriving prefill drains queued target first."""
    import logging
    from lightllm.server.router.model_infer.mode_backend.dp_backend.control_state import DPControlState
    from lightllm.server.router.model_infer.mode_backend.overlap_events import OverlapEventManager

    backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=3, mtp_dynamic_verify=True)
    backend.model = SimpleNamespace(eplb_manager=None)
    backend.logger = logging.getLogger(__name__)
    backend.overlap_event_manager = OverlapEventManager()
    backend.inference_stopped = threading.Event()
    backend.classed_req_no_decode = backend.classed_req_strict_prefill = False
    backend.queue_dspark_target = backend.support_overlap = True
    backend.queued_dspark_target = None
    backend.decode_timelog = None
    backend.processed_prefill_tokens = 0
    backend.dp_control_tensor = [False, False, False, False]
    backend.control_state_machine = DPControlState.__new__(DPControlState)
    backend.control_state_machine.is_aggressive_schedule = True
    backend.control_state_machine.step_count = 0
    backend.spec_engine = SimpleNamespace(
        planner=SimpleNamespace(
            plan_next_queued=lambda decode_reqs, origin_batch_size: SpecDecodePlan(
                origin_batch_size=origin_batch_size,
                dynamic_batch_size=max(len(decode_reqs), origin_batch_size // 2),
                draft_step=3,
                pre_draft_step=3,
            )
        )
    )
    req0 = SimpleNamespace(req_idx=0)
    req1 = SimpleNamespace(req_idx=1)
    # Round 0: decode [req0] -> queues next; Round 1: prefill [req1] arrives -> drains queued [req0] without queueing;
    # Round 2: runs prefill [req1]; Round 3: shutdown.
    steps_data = [
        ([], [req0], 0),
        ([req1], [req0], 16),
        ([req1], [req0], 16),
        ([], [], 0),
    ]
    step_idx = [0]
    events = []
    failures = []

    backend._try_read_new_reqs = lambda: None
    backend._plan_next_dspark_kv = lambda reqs, planned_rows=None: ([0] * len(reqs), None)
    backend._compact_queued_dspark_target = lambda queued: queued.requests

    def classify(leased_req_indices, **_kwargs):
        idx = step_idx[0]
        step_idx[0] += 1
        return steps_data[idx]

    def presence(prefill_reqs, decode_reqs, allow_early_target):
        backend.dp_control_tensor[2] = step_idx[0] >= 4
        return bool(prefill_reqs), bool(decode_reqs), allow_early_target

    def decode(event_pack, decode_reqs, queued_target=None, next_reqs=None, next_spec_plan=None):
        events.append(("decode", queued_target is not None, next_reqs is not None, next_spec_plan is not None))
        backend.queued_dspark_target = None if next_reqs is None else SimpleNamespace(requests=next_reqs)
        event_pack.notify_forward_and_wait_post_handle()
        event_pack.notify_pre_post_handle()

    def prefill(event_pack, prefill_reqs):
        events.append(("prefill", len(prefill_reqs)))
        event_pack.notify_post_handle_and_wait_pre_post_handle()  # idempotent check!
        event_pack.notify_forward_and_wait_post_handle()
        event_pack.notify_pre_post_handle()

    backend._get_classed_reqs = classify
    backend._dp_all_reduce_req_presence = presence
    backend.decode_mtp = decode
    backend.decode = decode
    backend.prefill = prefill
    monkeypatch.setattr(dp_impl, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(dp_impl.torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(dp_impl.torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(dp_impl.g_infer_context, "get_overlap_stream", lambda: SimpleNamespace(wait_stream=lambda _: None))

    def worker():
        try:
            backend.infer_loop()
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)

    workers = [threading.Thread(target=worker, daemon=True) for _ in range(2)]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=4)
    assert not any(t.is_alive() for t in workers), failures
    assert not failures
    assert events == [
        ("decode", False, True, True),   # Round 0: decode & queue next dynamic target
        ("decode", True, False, False),  # Round 1: prefill arrived -> drain queued target, don't queue successor
        ("prefill", 1),                  # Round 2: run prefill cleanly (idempotent event_pack handoff)
    ]
    assert backend.queued_dspark_target is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_queue_next_dspark_target_dynamic_verify_runs_sync_free(monkeypatch):
    import json

    MtpManager._instance = None
    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(
            {
                "diverse_mode": False,
                "llm_kv_type": "fp16",
                "mtp_mode": "dspark",
                "mtp_dynamic_verify": True,
                "mtp_step": 3,
                "llm_decode_att_backend": "triton",
            }
        ),
    )
    get_env_start_args.cache_clear()

    width = 4
    hold_id = 15
    req_to_next_token_ids = torch.arange(16 * width, dtype=torch.int64, device="cuda").view(16, width) + 100
    req_to_next_token_scores = torch.zeros((16, width), dtype=torch.float32, device="cuda")
    req_to_next_token_scores[0] = torch.tensor([1.0, 0.95, 0.90, 0.85], device="cuda")
    req_to_next_token_scores[1] = torch.tensor([1.0, 0.20, 0.10, 0.10], device="cuda")
    req_to_next_token_scores[2] = torch.tensor([1.0, 0.99, 0.99, 0.99], device="cuda")

    forwarded = []

    def fake_forward(mi):
        forwarded.append(mi)
        return ModelOutput(
            logits=torch.zeros((mi.batch_size, 8), device="cuda"),
            mtp_collector=SimpleNamespace(spec_hidden=torch.zeros((mi.batch_size, 4), device="cuda")),
        )

    backend = dp_impl.DPChunkedPrefillBackend.__new__(dp_impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=3, mtp_dynamic_verify=True)
    backend.dspark_eos_ids = torch.tensor([2], dtype=torch.int64, device="cuda")
    backend.decode_timelog = None
    backend.profiler = None
    backend.control_state_machine = SimpleNamespace(step_count=1)
    backend.spec_engine = SimpleNamespace(planner=SimpleNamespace(enable_adaptive_cost=False))
    backend.model = SimpleNamespace(
        forward=fake_forward,
        req_manager=SimpleNamespace(
            HOLD_REQUEST_ID=hold_id,
            req_sampling_params_manager=SimpleNamespace(
                req_to_next_token_ids=req_to_next_token_ids,
                req_to_next_token_scores=req_to_next_token_scores,
            ),
        ),
    )

    next_reqs = [
        SimpleNamespace(
            req_idx=i,
            cur_output_len=2,
            sampling_param=SimpleNamespace(shm_param=SimpleNamespace(max_new_tokens=50, ignore_eos=False)),
        )
        for i in range(3)
    ]
    next_input = ModelInput(
        batch_size=12,
        total_token_num=120,
        max_q_seq_len=1,
        max_kv_seq_len=15,
        input_ids=None,
        b_req_idx=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.int32, device="cpu"),
        b_mtp_index=torch.tensor([0, 1, 2, 3] * 3, dtype=torch.int32, device="cpu"),
        b_seq_len=torch.tensor([5, 6, 7, 8] * 3, dtype=torch.int32, device="cpu"),
        b_position_delta=torch.zeros(12, dtype=torch.int32, device="cpu"),
        b_shared_seq_len=torch.zeros(12, dtype=torch.int32, device="cpu"),
        b_shared_radix_node_id=torch.full((12,), -1, dtype=torch.int64, device="cpu"),
        is_prefill=False,
        multimodal_params=[{"images": [], "audios": []} for _ in range(12)],
    )
    next_spec_plan = SpecDecodePlan(origin_batch_size=12, dynamic_batch_size=8, draft_step=3, pre_draft_step=3)
    # Previous step was compacted to [3, 1, 4] -> starts [0, 3, 4].
    source_start_loc = torch.tensor([0, 3, 4], dtype=torch.int32, device="cuda")
    accept_len = torch.tensor([2, 1, 3], dtype=torch.int32, device="cuda")
    sampled = torch.tensor([50, 51, 52, 60, 70, 71, 72, 73], dtype=torch.int64, device="cuda")

    with forbid_cuda_sync(force=True):
        queued = backend._queue_next_dspark_target(
            next_input=next_input,
            next_reqs=next_reqs,
            source_groups=[0, 1, 2],
            accept_len=accept_len,
            sampled=sampled,
            source_start_loc=source_start_loc,
            next_spec_plan=next_spec_plan,
        )
    torch.cuda.synchronize()

    assert len(forwarded) == 1
    assert queued.model_input.batch_size == 8
    assert queued.spec_plan == next_spec_plan
    assert queued.selected_row_mask_cpu is not None
    queued.selected_row_mask_cpu.wait()
    # Req 0: 3 rows, Req 1: 1 row (low confidence), Req 2: 4 rows (high confidence) -> total 8.
    assert queued.selected_row_mask_cpu.tensor.tolist() == [1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1]
    assert queued.model_input.b_req_idx.cpu().tolist() == [0, 0, 0, 1, 2, 2, 2, 2]
    assert queued.model_input.b_seq_len.cpu().tolist() == [7, 8, 9, 6, 8, 9, 10, 11]
    MtpManager._instance = None


def test_prepare_decode_model_input_resolves_hold_req_id_and_guards_none(monkeypatch):
    """Regression test: omitted hold_req_id=None must resolve HOLD_REQUEST_ID and never int(None)."""
    import lightllm.common.basemodel.triton_kernel.dynamic_mtp_utils as dyn_utils
    from lightllm.server.router.model_infer.mtp_speculative.engine import SpecEngine

    captured = []

    def fake_prepare(
        *,
        model_input,
        req_num,
        dynamic_batch_size,
        req_to_next_token_scores,
        pre_draft_step,
        hold_req_id,
    ):
        captured.append(hold_req_id)
        return model_input, torch.ones((dynamic_batch_size,), dtype=torch.int32)

    monkeypatch.setattr(dyn_utils, "prepare_dynamic_mtp_model_input", fake_prepare)
    monkeypatch.setattr(
        "lightllm.server.router.model_infer.mtp_speculative.engine.g_pin_mem_manager.async_copy_from_gpu_tensor_with_event",
        lambda key, gpu_tensor: gpu_tensor,
    )

    scores = torch.ones((4, 6), dtype=torch.float32)
    req_manager = SimpleNamespace(
        HOLD_REQUEST_ID=999,
        req_sampling_params_manager=SimpleNamespace(req_to_next_token_scores=scores),
    )
    backend = SimpleNamespace(model=SimpleNamespace(req_manager=req_manager))
    engine = SpecEngine.__new__(SpecEngine)
    engine.backend = backend
    plan = SpecDecodePlan(origin_batch_size=12, dynamic_batch_size=8, draft_step=5, pre_draft_step=5)
    model_input = SimpleNamespace(batch_size=12)

    # Default omitted hold_req_id resolves backend req_manager.HOLD_REQUEST_ID.
    engine.prepare_decode_model_input(model_input=model_input, req_num=2, plan=plan)
    assert captured == [999]

    # Explicit hold_req_id is preserved.
    engine.prepare_decode_model_input(model_input=model_input, req_num=2, plan=plan, hold_req_id=42)
    assert captured == [999, 42]

    # Fallback to -1 when req_manager has no HOLD_REQUEST_ID attribute.
    backend_no_hold = SimpleNamespace(
        model=SimpleNamespace(
            req_manager=SimpleNamespace(req_sampling_params_manager=SimpleNamespace(req_to_next_token_scores=scores))
        )
    )
    engine_no_hold = SpecEngine.__new__(SpecEngine)
    engine_no_hold.backend = backend_no_hold
    engine_no_hold.prepare_decode_model_input(model_input=model_input, req_num=2, plan=plan)
    assert captured == [999, 42, -1]

    # Direct call to sample_dynamic_mtp_row_mask with hold_req_id=None must coerce to -1 (not TypeError).
    captured_hold_ids = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(**kwargs):
                captured_hold_ids.append(kwargs["HOLD_REQ_ID"])

            return _launch

    monkeypatch.setattr(dyn_utils, "_fwd_kernel_cumprod_scores", _FakeKernel())
    fake_scores = SimpleNamespace(is_cuda=True, dtype=torch.float32, stride=lambda d: 6)
    b_req_idx = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.int32)
    mask = dyn_utils.sample_dynamic_mtp_row_mask(
        dynamic_batch_size=8,
        b_req_idx=b_req_idx,
        req_to_next_token_scores=fake_scores,
        max_draft_step=5,
        pre_draft_step=5,
        hold_req_id=None,
    )
    assert captured_hold_ids == [-1]
    assert int(mask.sum().item()) == 8
