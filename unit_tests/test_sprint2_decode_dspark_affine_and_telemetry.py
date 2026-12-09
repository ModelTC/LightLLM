import importlib.machinery
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from lightllm.server.router.model_infer.mtp_speculative.planner.base import SpecDecodePlan
from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import (
    DSparkPlanner,
    _ForwardAffineEstimator,
)


def _import_dp_impl():
    if "librosa" not in sys.modules:
        mod = types.ModuleType("librosa")
        mod.__spec__ = importlib.machinery.ModuleSpec("librosa", None)
        sys.modules["librosa"] = mod
    from lightllm.server.router.model_infer.mode_backend.dp_backend import impl

    return impl


def _make_planner(monkeypatch, bucket_costs, *, affine=False, adaptive=False, dp_free_fill=False, dp_group=None):
    monkeypatch.setenv("LIGHTLLM_DSPARK_AFFINE_COST", "1" if affine else "0")
    monkeypatch.setenv("LIGHTLLM_DSPARK_ADAPTIVE_COST", "1" if adaptive else "0")
    monkeypatch.setenv("LIGHTLLM_DSPARK_DP_MAX_FREE_FILL", "1" if dp_free_fill else "0")
    monkeypatch.setenv("LIGHTLLM_DSPARK_DP_SYNC_ALGO", "disable")

    target_graph = SimpleNamespace(infer_cost_ms_by_batch_size=dict(bucket_costs))
    draft_model = SimpleNamespace(
        block_size=5,
        get_mtp_kv_commit_infer_costs=lambda: {b: 0.1 for b in bucket_costs},
        graph=SimpleNamespace(infer_cost_ms_by_batch_size={500: 4.3}),
    )
    backend = SimpleNamespace(
        max_draft_step=5,
        draft_models=[draft_model],
        model=SimpleNamespace(graph=target_graph),
        dp_size=8 if dp_group is not None else 1,
        dp_control_group=dp_group,
    )
    return DSparkPlanner(backend)


def test_forward_affine_estimator_single_bucket_and_multibucket_robustness():
    est = _ForwardAffineEstimator(window_size=256, min_samples=5, min_bucket_span=16)
    assert est.get() == (0.0, 0.0)

    # Single bucket: attributes entire residual to A_0 with s == 0.0 (no phantom slope!).
    for _ in range(10):
        est.update(248, 20.0)
    a0, s = est.get()
    assert a0 == pytest.approx(20.0, abs=1e-6)
    assert s == pytest.approx(0.0, abs=1e-6)

    # Multi-bucket with true residual r(B) = 18.0 + 0.025 * B plus outlier spikes.
    est2 = _ForwardAffineEstimator(window_size=512, min_samples=5, min_bucket_span=16)
    for b in (128, 248, 320, 352):
        true_r = 18.0 + 0.025 * b
        for step in range(9):
            # Inject 2 huge GC spikes per bucket; per-bucket median must reject them.
            val = true_r + 120.0 if step in (2, 7) else true_r
            est2.update(b, val)
    a0, s = est2.get()
    assert a0 == pytest.approx(18.0, abs=1e-5)
    assert s == pytest.approx(0.025, abs=1e-6)

    # Non-negative clamping: negative residual clamps to (0.0, 0.0).
    est_neg = _ForwardAffineEstimator(window_size=64, min_samples=5, min_bucket_span=16)
    for _ in range(6):
        est_neg.update(248, -5.0)
    assert est_neg.get() == (0.0, 0.0)


def test_affine_cost_model_unlocks_high_buckets_unlike_phantom_slope(monkeypatch):
    # Realistic seq_len=2 baseline C_2(B) with small tile step between 248 and 256/320/352.
    bucket_costs = {
        128: 15.0,
        248: 18.0,
        256: 18.3,
        320: 20.2,
        352: 21.1,
        384: 22.0,
    }
    p_affine = _make_planner(monkeypatch, bucket_costs, affine=True, adaptive=False)
    p_legacy = _make_planner(monkeypatch, bucket_costs, affine=False, adaptive=True)

    # Feed realistic 67K-ctx production timings at bucket 248: C_2(248)=18.0, real=40.0 (+22ms fixed ctx cost).
    for _ in range(12):
        p_affine.update_runtime(req_num=90, verify_batch_size=240, replay_bucket=248, target_ms=40.0, overhead_ms=1.0)
        p_legacy.update_runtime(req_num=90, verify_batch_size=240, replay_bucket=248, target_ms=40.0, overhead_ms=1.0)

    # At B=248 vs B=320:
    # Legacy adds phantom slope (22/248)=0.0887 ms/row -> +6.39 ms extra penalty at 320!
    # Affine attributes +22ms to A_0 -> true delta(320-248) = 2.2 ms!
    assert p_affine._estimate_target_cost_ms(248) == pytest.approx(40.0, abs=1e-5)
    assert p_affine._estimate_target_cost_ms(320) == pytest.approx(42.2, abs=1e-5)
    assert p_legacy._estimate_target_cost_ms(320) > 48.0

    # With N=90 reqs and moderate survival probs (~0.40 for slots 249..320), affine unlocks 320 while legacy pins at 248!
    scores = np.array([0.85] * 158 + [0.42] * 72 + [0.05] * 220, dtype=np.float64)
    q_affine = p_affine._select_dynamic_batch_size_from_sorted_scores(
        req_num=90, max_batch_size=540, sorted_survival_scores=scores, recorded_req_num=90
    )
    q_legacy = p_legacy._select_dynamic_batch_size_from_sorted_scores(
        req_num=90, max_batch_size=540, sorted_survival_scores=scores, recorded_req_num=90
    )
    assert q_affine == 320
    assert q_legacy == 248


def test_dp_max_free_fill_raises_lighter_ranks_and_respects_caps(monkeypatch):
    bucket_costs = {128: 15.0, 232: 17.5, 256: 18.0, 320: 20.0, 384: 22.0}
    fake_group = object()
    planner = _make_planner(monkeypatch, bucket_costs, dp_free_fill=True, dp_group=fake_group)

    seen_inputs = []

    def fake_all_reduce(tensor, op, group):
        assert group is fake_group
        seen_inputs.append(int(tensor[0].item()))
        # Peer rank requested bucket 320.
        tensor[0] = max(int(tensor[0].item()), 320)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    # Seed low survival scores so local optimal Q is small (~232), while full_batch_size=480, max_graph=384.
    low_scores = np.array([0.8] * 140 + [0.05] * 260, dtype=np.float64)
    planner._latest_survival_scores = (80, low_scores)

    # Case 1: Lighter rank (N=80, full=480) fills up to Q_max=320.
    plan = planner.plan_next_queued(decode_reqs=[object()] * 80, origin_batch_size=480)
    assert plan.dynamic_batch_size == 320

    # Case 2: Small rank (N=30, full=180 < Q_max=320) clamps to full=180 (N_r + valid_drafts).
    planner._latest_survival_scores = (30, np.full(150, 0.05, dtype=np.float64))
    plan_small = planner.plan_next_queued(decode_reqs=[object()] * 30, origin_batch_size=180)
    assert plan_small.dynamic_batch_size == 180

    # Case 3: Idle rank (N=0) participates in collective with 0 and returns 0.
    seen_before = len(seen_inputs)
    plan_idle = planner.plan_next_queued(decode_reqs=[], origin_batch_size=0)
    assert len(seen_inputs) == seen_before + 1
    assert seen_inputs[-1] == 0
    assert plan_idle.dynamic_batch_size == 0

    # Case 4: Peer Q_max exceeds max_graph (384) -> graph-eligible rank clamps to max_graph=384!
    def fake_all_reduce_huge(tensor, op, group):
        tensor[0] = 600

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce_huge)
    planner._latest_survival_scores = (80, low_scores)
    plan_capped = planner.plan_next_queued(decode_reqs=[object()] * 80, origin_batch_size=480)
    assert plan_capped.dynamic_batch_size == 384


def test_compact_queued_target_preserves_executed_telemetry_for_planner_and_timelog(monkeypatch):
    impl = _import_dp_impl()

    class _DummyAsyncMask:
        def __init__(self, values):
            self.tensor = torch.tensor(values, dtype=torch.int32)

        def wait(self):
            pass

    class _DummyReq:
        def __init__(self, req_idx, finished=False):
            self.req_idx = req_idx
            self.mtp_step = 3
            self.infer_aborted = False
            self.finish_status = SimpleNamespace(is_finished=lambda: finished)
            self.multimodal_params = {"images": [], "audios": []}

    class _CpuWrap:
        def __init__(self, t):
            self._t = t

        def cuda(self, non_blocking=False):
            return self._t

    backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=3)
    backend.model = SimpleNamespace(
        _align_decode_batch_size=lambda rows: rows,
        graph=SimpleNamespace(find_closest_graph_batch_size=lambda rows: 8 if rows <= 8 else 16),
    )

    req0 = _DummyReq(0, finished=False)
    req1_done = _DummyReq(1, finished=True)
    req2 = _DummyReq(2, finished=False)
    mask = [1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0]  # 6 executed rows -> bucket 8

    queued = impl.QueuedDSparkTarget(
        requests=[req0, req1_done, req2],
        model_input=SimpleNamespace(
            batch_size=6,
            multimodal_params=[{}] * 6,
            b_req_idx=torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int32),
            b_seq_len=torch.tensor([10, 11, 20, 30, 31, 32], dtype=torch.int32),
            b_mtp_index=torch.tensor([0, 1, 0, 0, 1, 2], dtype=torch.int32),
            b_position_delta=torch.zeros(6, dtype=torch.int32),
            b_shared_seq_len=torch.zeros(6, dtype=torch.int32),
            b_shared_radix_node_id=torch.full((6,), -1, dtype=torch.int64),
            input_ids=torch.tensor([100, 101, 200, 300, 301, 302], dtype=torch.int64),
        ),
        model_output=SimpleNamespace(
            logits=torch.zeros((6, 4)),
            mtp_collector=SimpleNamespace(spec_hidden=torch.zeros((6, 2))),
        ),
        timing_events=None,
        timing_start=None,
        spec_plan=SpecDecodePlan(origin_batch_size=12, dynamic_batch_size=6, draft_step=3, pre_draft_step=3),
        selected_row_mask_cpu=_DummyAsyncMask(mask),
    )

    with mock.patch.object(impl.torch.cuda, "stream", lambda _s: nullcontext()), mock.patch.object(
        impl.g_infer_context, "get_overlap_stream", lambda: None
    ), mock.patch.object(
        impl.g_pin_mem_manager,
        "gen_from_list",
        lambda key, data, dtype: _CpuWrap(torch.tensor(data, dtype=dtype)),
    ):
        live = backend._compact_queued_dspark_target(queued)

    # Model input is compacted to 5 live rows, while executed telemetry stays at 6 (bucket 8)!
    assert live == [req0, req2]
    assert queued.model_input.batch_size == 5
    assert queued.live_rows == 5
    assert queued.executed_batch_size == 6
    assert queued.planned_q == 6
    assert queued.replay_bucket == 8
    assert queued.executed_req_num == 3

    # Verify decode_mtp passes executed_rows / replay_bucket to both planner.update_runtime and timelog.finish,
    # even when ALL queued requests finish (req_num == 0, live_rows == 0)!
    planner_calls = []
    timelog_finish_calls = []

    class _FakeEvent:
        def __init__(self, ts):
            self.ts = ts

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.ts - self.ts

    fake_planner = DSparkPlanner.__new__(DSparkPlanner)
    fake_planner.enable_adaptive_cost = False
    fake_planner.enable_affine_cost = True
    fake_planner.update_runtime = lambda **kwargs: planner_calls.append(kwargs)

    fake_timelog = SimpleNamespace(
        active=True,
        every=1,
        wall_start=0.0,
        events={
            "round_start": _FakeEvent(0.0),
            "target_start": _FakeEvent(0.0),
            "target_end": _FakeEvent(40.0),
            "kv_commit_start": _FakeEvent(40.0),
            "kv_commit_end": _FakeEvent(40.2),
            "draft_start": _FakeEvent(40.2),
            "draft_end": _FakeEvent(44.5),
            "round_end": _FakeEvent(45.5),
        },
        begin=lambda: None,
        mark=lambda name: None,
        add_cpu_phase=lambda name, ms: None,
        finish=lambda **kwargs: timelog_finish_calls.append(kwargs),
    )

    queued_all_done = impl.QueuedDSparkTarget(
        requests=[req1_done],
        model_input=SimpleNamespace(
            batch_size=0,
            b_req_idx=torch.empty((0,), dtype=torch.int32),
            b_mtp_index=torch.empty((0,), dtype=torch.int32),
        ),
        model_output=SimpleNamespace(
            logits=torch.empty((0, 4)),
            mtp_collector=SimpleNamespace(spec_hidden=torch.empty((0, 2))),
        ),
        timing_events=dict(fake_timelog.events),
        timing_start=0.0,
        spec_plan=SpecDecodePlan(origin_batch_size=12, dynamic_batch_size=6, draft_step=3, pre_draft_step=3),
        run_reqs=[],
        executed_batch_size=6,
        planned_q=6,
        replay_bucket=8,
        executed_req_num=3,
        live_rows=0,
    )

    backend.decode_timelog = fake_timelog
    backend.pd_decode_handoff_timelog = None
    backend.queue_dspark_target = True
    backend.spec_engine = SimpleNamespace(
        planner=fake_planner,
        propose_next=lambda **kwargs: None,
    )
    backend.control_state_machine = SimpleNamespace(step_count=0)

    event_pack = SimpleNamespace(
        notify_forward_and_wait_post_handle=lambda: None,
        notify_pre_post_handle=lambda: None,
    )

    with mock.patch.object(impl.torch.cuda, "stream", lambda _s: nullcontext()), mock.patch.object(
        impl.torch.cuda, "Event", lambda enable_timing=False: _FakeEvent(0.0)
    ), mock.patch.object(impl, "forbid_cuda_sync", lambda: nullcontext()), mock.patch.object(
        impl.g_infer_context, "get_overlap_stream", lambda: None
    ), mock.patch.object(
        impl.g_infer_context, "get_can_alloc_token_num", lambda: 1000
    ):
        backend.decode_mtp(event_pack=event_pack, decode_reqs=[], queued_target=queued_all_done)

    assert len(planner_calls) == 1
    assert planner_calls[0]["req_num"] == 0
    assert planner_calls[0]["verify_batch_size"] == 6
    assert planner_calls[0]["replay_bucket"] == 8
    assert planner_calls[0]["used_cudagraph"] is True
    assert planner_calls[0]["live_rows"] == 0
    assert planner_calls[0]["planned_q"] == 6
    assert planner_calls[0]["target_ms"] == pytest.approx(40.0)
    assert planner_calls[0]["overhead_ms"] is None

    assert len(timelog_finish_calls) == 1
    assert timelog_finish_calls[0]["requests"] == 0
    assert timelog_finish_calls[0]["verify_rows"] == 6
    assert backend._last_decode_telemetry["replay_bucket"] == 8
    assert backend._last_decode_telemetry["used_cudagraph"] is True
    assert backend._last_decode_telemetry["live_rows"] == 0
    assert backend._last_decode_telemetry["hold_rows"] == 8
    assert backend._last_decode_telemetry["committed_tokens"] == 0


def test_eager_fallback_does_not_pollute_affine_graph_estimator(monkeypatch):
    impl = _import_dp_impl()
    bucket_costs = {128: 15.0, 248: 18.0, 320: 20.0}
    planner = _make_planner(monkeypatch, bucket_costs, affine=True)

    # Eager long-context forward (used_cudagraph=False) must NOT train the graph-bucket estimator.
    for _ in range(15):
        planner.update_runtime(
            req_num=80,
            verify_batch_size=248,
            replay_bucket=248,
            target_ms=120.0,
            overhead_ms=1.0,
            used_cudagraph=False,
        )
    assert planner._forward_affine_estimator.get() == (0.0, 0.0)

    # _resolve_replay_bucket checks graph.can_run(rows, max_kv_seq_len) just like basemodel.py:781.
    backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
    backend.model = SimpleNamespace(
        _align_decode_batch_size=lambda r: r,
        graph=SimpleNamespace(
            can_run=lambda bsz, max_len: bsz <= 320 and max_len <= 1024,
            find_closest_graph_batch_size=lambda bsz: 248 if bsz <= 248 else 320,
        ),
    )
    assert backend._resolve_replay_bucket(240, max_kv_seq_len=512) == (248, True)
    assert backend._resolve_replay_bucket(240, max_kv_seq_len=4096) == (240, False)
    # Empty DP rank pads to 1 dummy row matching basemodel.py:776.
    assert backend._resolve_replay_bucket(0, max_kv_seq_len=2) == (248, True)

    # Non-finite target_ms / overhead_ms and unmatched explicit replay_bucket must be ignored.
    for bad_t in (float("inf"), float("nan")):
        for _ in range(12):
            planner.update_runtime(
                req_num=95,
                verify_batch_size=248,
                replay_bucket=248,
                target_ms=bad_t,
                overhead_ms=bad_t,
                used_cudagraph=True,
            )
    assert planner._forward_affine_estimator.get() == (0.0, 0.0)
    assert 95 not in planner._overhead_by_req_num
    assert planner._get_overhead_ms(80) == pytest.approx(1.0)

    # Explicit replay_bucket=200 is not in table {128, 248, 320} -> must NOT bisect into bucket 248!
    for _ in range(12):
        planner.update_runtime(
            req_num=80,
            verify_batch_size=200,
            replay_bucket=200,
            target_ms=50.0,
            overhead_ms=1.0,
            used_cudagraph=True,
        )
    assert planner._forward_affine_estimator.get() == (0.0, 0.0)
