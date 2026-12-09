import importlib.machinery
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from lightllm.common.basemodel.triton_kernel.post_process.apply_constraint_mask import apply_constraint_mask
from lightllm.server.pd_io_struct import PDChunckedTransTaskGroup
from lightllm.server.router.model_infer.mode_backend import generic_post_process
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl import decode_trans_process
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl.decode_impl import PDDecodeNode
from lightllm.server.router.model_infer.mtp_speculative.planner.base import SpecDecodePlan
from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import DSparkPlanner


def _import_dp_impl():
    if "librosa" not in sys.modules:
        mod = types.ModuleType("librosa")
        mod.__spec__ = importlib.machinery.ModuleSpec("librosa", None)
        sys.modules["librosa"] = mod
    from lightllm.server.router.model_infer.mode_backend.dp_backend import impl

    return impl


class _FakeEvent:
    _clock = 0.0

    def __init__(self, ts=None):
        self.ts = ts
        self.recorded = False

    def record(self):
        self.recorded = True
        if self.ts is None:
            _FakeEvent._clock += 10.0
            self.ts = _FakeEvent._clock

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        if not (self.recorded and other.recorded):
            raise RuntimeError("Both events must be completed before calculating elapsed time")
        return float(other.ts - self.ts)


def _make_fake_planner(calls):
    planner = DSparkPlanner.__new__(DSparkPlanner)
    planner.enable_adaptive_cost = False
    planner.enable_affine_cost = True
    planner._get_draft_cost_ms = lambda req_num, verify_batch_size, draft_step: 4.0
    planner.update_runtime = lambda **kwargs: calls.append(kwargs)
    return planner


def _make_fake_timelog(*, every=128, active=False):
    marks = []
    return SimpleNamespace(
        every=every,
        active=active,
        wall_start=0.0,
        events={},
        marks=marks,
        begin=lambda: None,
        mark=lambda name: marks.append(name),
        add_cpu_phase=lambda name, ms: None,
        finish=lambda **kwargs: None,
    )


def test_dspark_planner_timing_runs_every_8_steps_with_inactive_timelog_unqueued():
    impl = _import_dp_impl()
    _FakeEvent._clock = 0.0
    planner_calls = []
    fake_planner = _make_fake_planner(planner_calls)
    fake_timelog = _make_fake_timelog(every=128, active=False)

    backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=3)
    backend.decode_timelog = fake_timelog
    backend.pd_decode_handoff_timelog = None
    backend.queue_dspark_target = False
    backend.control_state_machine = SimpleNamespace(step_count=8)
    backend.model = SimpleNamespace(
        _align_decode_batch_size=lambda rows: rows,
        graph=SimpleNamespace(can_run=lambda b, l: True, find_closest_graph_batch_size=lambda rows: 16),
        forward=lambda mi: SimpleNamespace(logits=torch.zeros((0, 4)), mtp_collector=SimpleNamespace()),
    )
    backend.spec_engine = SimpleNamespace(
        planner=fake_planner,
        plan_decode=lambda model_input, decode_reqs: SpecDecodePlan(
            origin_batch_size=12, dynamic_batch_size=12, draft_step=3, pre_draft_step=3
        ),
        prepare_decode_model_input=lambda model_input, req_num, plan: (model_input, None),
        propose_next=lambda **kwargs: None,
    )

    model_input = SimpleNamespace(
        batch_size=12,
        max_kv_seq_len=64,
        b_req_idx=torch.empty((0,), dtype=torch.int32),
        b_mtp_index=torch.empty((0,), dtype=torch.int32),
    )
    event_pack = SimpleNamespace(
        notify_post_handle_and_wait_pre_post_handle=lambda: None,
        notify_forward_and_wait_post_handle=lambda: None,
        notify_pre_post_handle=lambda: None,
    )

    with mock.patch.object(impl, "prepare_decode_inputs", lambda req_objs: (model_input, [])), mock.patch.object(
        impl, "_to_cuda_pinned_decode_input", lambda *args, **kwargs: None
    ), mock.patch.object(impl.torch.cuda, "stream", lambda _s: nullcontext()), mock.patch.object(
        impl.torch.cuda, "Event", lambda enable_timing=False: _FakeEvent()
    ), mock.patch.object(impl, "forbid_cuda_sync", lambda: nullcontext()), mock.patch.object(
        impl.g_infer_context, "get_overlap_stream", lambda: None
    ), mock.patch.object(impl.g_infer_context, "get_can_alloc_token_num", lambda: 1000):
        backend.decode_mtp(event_pack=event_pack, decode_reqs=[], queued_target=None)

    assert len(planner_calls) == 1
    assert planner_calls[0]["verify_batch_size"] == 12
    assert planner_calls[0]["replay_bucket"] == 16
    assert planner_calls[0]["target_ms"] == pytest.approx(10.0)
    assert fake_timelog.marks == []


def test_dspark_planner_timing_queued_inactive_timelog_and_active_collision():
    impl = _import_dp_impl()
    _FakeEvent._clock = 0.0
    planner_calls = []
    fake_planner = _make_fake_planner(planner_calls)
    fake_timelog = _make_fake_timelog(every=128, active=False)

    backend = impl.DPChunkedPrefillBackend.__new__(impl.DPChunkedPrefillBackend)
    backend.args = SimpleNamespace(mtp_step=3, mtp_dynamic_verify=False)
    backend.decode_timelog = fake_timelog
    backend.pd_decode_handoff_timelog = None
    backend.queue_dspark_target = True
    backend.profiler = None
    backend.dspark_eos_ids = torch.empty((0,), dtype=torch.int64)
    backend.model = SimpleNamespace(
        _align_decode_batch_size=lambda rows: rows,
        graph=SimpleNamespace(can_run=lambda b, l: True, find_closest_graph_batch_size=lambda rows: 16),
        req_manager=SimpleNamespace(
            HOLD_REQUEST_ID=999,
            req_sampling_params_manager=SimpleNamespace(req_to_next_token_ids=None),
        ),
        forward=lambda mi: SimpleNamespace(logits=torch.zeros((mi.batch_size, 4)), mtp_collector=SimpleNamespace()),
    )
    backend.spec_engine = SimpleNamespace(
        planner=fake_planner,
        propose_next=lambda **kwargs: None,
    )

    def _make_next_input():
        return SimpleNamespace(
            batch_size=12,
            total_token_num=12,
            max_kv_seq_len=64,
            b_req_idx=torch.empty((0,), dtype=torch.int32),
            b_seq_len=torch.empty((0,), dtype=torch.int32),
            b_mtp_index=torch.empty((0,), dtype=torch.int32),
            b_position_delta=torch.empty((0,), dtype=torch.int32),
            b_shared_seq_len=torch.empty((0,), dtype=torch.int32),
            b_shared_radix_node_id=torch.empty((0,), dtype=torch.int64),
            input_ids=torch.empty((0,), dtype=torch.int64),
        )

    def _fake_stage(tensors, *args, **kwargs):
        return (*tensors, torch.empty((0,), dtype=torch.int64))

    class _CpuPinWrap:
        def __init__(self, tensor):
            self._t = tensor

        def view(self, *shape):
            return _CpuPinWrap(self._t.view(*shape))

        def numpy(self):
            return self._t.numpy()

        def cuda(self, non_blocking=False):
            return self._t

    # Step 8 with timelog.every=128: must record planner_timing_events, not full timing_events.
    backend.control_state_machine = SimpleNamespace(step_count=8)
    with mock.patch.object(impl, "_to_cuda_pinned_decode_input", lambda *args, **kwargs: None), mock.patch.object(
        impl, "stage_next_dspark_target_rows_dynamic", _fake_stage
    ), mock.patch.object(
        impl.g_pin_mem_manager,
        "alloc_pin_tensor",
        lambda key, size, dtype: _CpuPinWrap(torch.zeros((size,), dtype=dtype)),
    ), mock.patch.object(impl.torch.cuda, "Event", lambda enable_timing=False: _FakeEvent()):
        queued_planner = backend._queue_next_dspark_target(
            next_input=_make_next_input(),
            next_reqs=[],
            source_groups=[],
            accept_len=torch.empty((0,), dtype=torch.int32),
            sampled=torch.empty((0,), dtype=torch.int64),
        )
    assert queued_planner.timing_events is None
    assert queued_planner.planner_timing_events is not None
    assert all(ev.recorded for ev in queued_planner.planner_timing_events)

    # Step 9 consumes queued_planner (even with all requests compacted, req_num=0) -> 1 planner update.
    backend.control_state_machine = SimpleNamespace(step_count=9)
    queued_planner.executed_batch_size = 12
    queued_planner.live_rows = 0
    queued_planner.replay_bucket = 16
    queued_planner.used_cudagraph = True
    queued_planner.planned_q = 12
    queued_planner.model_input = SimpleNamespace(
        batch_size=0,
        b_req_idx=torch.empty((0,), dtype=torch.int32),
        b_mtp_index=torch.empty((0,), dtype=torch.int32),
    )
    queued_planner.run_reqs = []
    event_pack = SimpleNamespace(
        notify_post_handle_and_wait_pre_post_handle=lambda: None,
        notify_forward_and_wait_post_handle=lambda: None,
        notify_pre_post_handle=lambda: None,
    )
    with mock.patch.object(impl.torch.cuda, "stream", lambda _s: nullcontext()), mock.patch.object(
        impl.torch.cuda, "Event", lambda enable_timing=False: _FakeEvent()
    ), mock.patch.object(impl, "forbid_cuda_sync", lambda: nullcontext()), mock.patch.object(
        impl.g_infer_context, "get_overlap_stream", lambda: None
    ), mock.patch.object(impl.g_infer_context, "get_can_alloc_token_num", lambda: 1000):
        backend.decode_mtp(event_pack=event_pack, decode_reqs=[], queued_target=queued_planner)

    assert len(planner_calls) == 1
    assert planner_calls[0]["verify_batch_size"] == 12
    assert planner_calls[0]["replay_bucket"] == 16
    assert planner_calls[0]["target_ms"] == pytest.approx(10.0)

    # Step 128 collides with both % 128 == 0 and % 8 == 0: must record ONLY full timing_events.
    backend.control_state_machine = SimpleNamespace(step_count=128)
    with mock.patch.object(impl, "_to_cuda_pinned_decode_input", lambda *args, **kwargs: None), mock.patch.object(
        impl, "stage_next_dspark_target_rows_dynamic", _fake_stage
    ), mock.patch.object(
        impl.g_pin_mem_manager,
        "alloc_pin_tensor",
        lambda key, size, dtype: _CpuPinWrap(torch.zeros((size,), dtype=dtype)),
    ), mock.patch.object(impl.torch.cuda, "Event", lambda enable_timing=False: _FakeEvent()):
        queued_full = backend._queue_next_dspark_target(
            next_input=_make_next_input(),
            next_reqs=[],
            source_groups=[],
            accept_len=torch.empty((0,), dtype=torch.int32),
            sampled=torch.empty((0,), dtype=torch.int64),
        )
    assert queued_full.timing_events is not None
    assert queued_full.planner_timing_events is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mtp", [False, True])
def test_compact_constraint_mask_matches_full_table_sparse_dense_and_padded(monkeypatch, mtp):
    vocab_size = 513
    padding = 19
    width = vocab_size + padding
    words = (vocab_size + 31) // 32
    cap = 64
    full_width = 6

    gen = torch.Generator().manual_seed(1234)
    full_bitmask = torch.randint(-(1 << 31), (1 << 31) - 1, (cap, full_width, words), dtype=torch.int32, generator=gen)
    full_enabled = torch.zeros(cap, dtype=torch.bool)
    full_enabled[3] = True
    full_enabled[51] = True

    manager = SimpleNamespace(
        vocab_size=vocab_size,
        req_to_bitmask=full_bitmask,
        req_to_bitmask_enabled=full_enabled,
    )
    req_ids_list = [3, 3, 10, 51, 51, 51, 10]
    reqs = [SimpleNamespace(req_idx=r) for r in req_ids_list]
    b_req_idx = torch.tensor(req_ids_list, dtype=torch.int32, device="cuda")
    b_mtp_index = torch.tensor([0, 2, 0, 0, 1, 5, 1], dtype=torch.int32, device="cuda") if mtp else None

    base_logits = torch.randn((len(reqs), width), dtype=torch.float32, device="cuda")
    expected = base_logits.clone()
    apply_constraint_mask(
        logits=expected,
        b_req_idx=b_req_idx,
        req_to_bitmask=full_bitmask.cuda(),
        req_to_bitmask_enabled=full_enabled.cuda(),
        vocab_size=vocab_size,
        b_mtp_index=b_mtp_index,
    )

    seen_shapes = []
    orig_apply = generic_post_process.apply_constraint_mask

    def spy_apply(**kwargs):
        seen_shapes.append(tuple(kwargs["req_to_bitmask"].shape))
        return orig_apply(**kwargs)

    monkeypatch.setattr(generic_post_process, "apply_constraint_mask", spy_apply)

    actual = base_logits.clone()
    generic_post_process._apply_output_constraint_mask_compacted(
        logits=actual,
        reqs=reqs,
        b_req_idx=b_req_idx,
        sampling_params_manager=manager,
        b_mtp_index=b_mtp_index,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert seen_shapes == [(2, full_width if mtp else 1, words)]

    # Dense fallback (> 50% active rows when mtp=True) must transfer full table and match reference.
    seen_shapes.clear()
    dense_enabled = torch.zeros(cap, dtype=torch.bool)
    dense_enabled[:40] = True
    manager.req_to_bitmask_enabled = dense_enabled
    dense_req_ids = list(range(40))
    dense_reqs = [SimpleNamespace(req_idx=r) for r in dense_req_ids]
    dense_b_req_idx = torch.tensor(dense_req_ids, dtype=torch.int32, device="cuda")
    dense_b_mtp = torch.zeros(40, dtype=torch.int32, device="cuda") if mtp else None
    dense_base = torch.randn((40, width), dtype=torch.float32, device="cuda")
    dense_expected = dense_base.clone()
    orig_apply(
        logits=dense_expected,
        b_req_idx=dense_b_req_idx,
        req_to_bitmask=full_bitmask.cuda(),
        req_to_bitmask_enabled=dense_enabled.cuda(),
        vocab_size=vocab_size,
        b_mtp_index=dense_b_mtp,
    )
    dense_actual = dense_base.clone()
    generic_post_process._apply_output_constraint_mask_compacted(
        logits=dense_actual,
        reqs=dense_reqs,
        b_req_idx=dense_b_req_idx,
        sampling_params_manager=manager,
        b_mtp_index=dense_b_mtp,
    )
    torch.testing.assert_close(dense_actual, dense_expected, rtol=0, atol=0)
    if mtp:
        assert seen_shapes == [(cap, full_width, words)]
    else:
        # Width shrinks 6x (6 -> 1), so 40*1*2 = 80 <= 64*6 = 384 stays compacted!
        assert seen_shapes == [(40, 1, words)]

    # k == 0 stale-flag edge case must still mask padded vocabulary columns to -inf.
    manager.req_to_bitmask_enabled = torch.zeros(cap, dtype=torch.bool)
    stale_logits = torch.ones((len(reqs), width), dtype=torch.float32, device="cuda")
    generic_post_process._apply_output_constraint_mask_compacted(
        logits=stale_logits,
        reqs=reqs,
        b_req_idx=b_req_idx,
        sampling_params_manager=manager,
        b_mtp_index=b_mtp_index,
    )
    assert torch.all(stale_logits[:, :vocab_size] == 1.0)
    assert torch.all(torch.isneginf(stale_logits[:, vocab_size:]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compact_constraint_mask_staging_pool_safe_across_back_to_back_async_calls():
    vocab_size = 256
    words = vocab_size // 32
    cap = 32
    manager = SimpleNamespace(
        vocab_size=vocab_size,
        req_to_bitmask=torch.zeros((cap, 4, words), dtype=torch.int32, pin_memory=True),
        req_to_bitmask_enabled=torch.zeros(cap, dtype=torch.bool, pin_memory=True),
    )
    manager.req_to_bitmask_enabled[5] = True
    reqs = [SimpleNamespace(req_idx=5)]
    b_req_idx = torch.tensor([5], dtype=torch.int32, device="cuda")
    b_mtp_index = torch.tensor([0], dtype=torch.int32, device="cuda")

    stream = torch.cuda.Stream()
    outputs = []
    expected_allowed = []
    # Submit 8 unsynchronized calls back-to-back, mutating req_to_bitmask between calls.
    with torch.cuda.stream(stream):
        for step in range(8):
            token_id = 3 * step + 1
            manager.req_to_bitmask[5].zero_()
            manager.req_to_bitmask[5, 0, token_id // 32] = 1 << (token_id % 32)
            logits = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
            generic_post_process._apply_output_constraint_mask_compacted(
                logits=logits,
                reqs=reqs,
                b_req_idx=b_req_idx,
                sampling_params_manager=manager,
                b_mtp_index=b_mtp_index,
            )
            outputs.append(logits)
            expected_allowed.append(token_id)

    stream.synchronize()
    for logits, token_id in zip(outputs, expected_allowed):
        allowed_ids = torch.isfinite(logits[0]).nonzero().flatten().tolist()
        assert allowed_ids == [token_id]


def test_decode_trans_device_selection_default_offset_and_local_opt_in(monkeypatch):
    def make_req(req_id):
        return SimpleNamespace(
            req_id=req_id,
            req_idx=0,
            pd_trans_device_id=-1,
            pd_task_num=0,
            sampling_param=SimpleNamespace(pd_master_node_id=1),
        )

    # Default mode: offsets starting GPU by local DP rank, then rotates across all node GPUs.
    monkeypatch.delenv("LIGHTLLM_PD_DECODE_LOCAL_TRANS_DEVICE", raising=False)
    first_devices = []
    for dp_rank in range(8):
        backend = PDDecodeNode.__new__(PDDecodeNode)
        backend.dp_rank_in_node = dp_rank
        backend.dp_world_size = 1
        backend.node_world_size = 8
        req0 = make_req(100 + dp_rank)
        req1 = make_req(200 + dp_rank)
        g0, g1 = PDChunckedTransTaskGroup(), PDChunckedTransTaskGroup()
        backend._create_pd_trans_task(req0, np.array([0], dtype=np.int32), 0, 1, g0)
        backend._create_pd_trans_task(req1, np.array([1], dtype=np.int32), 0, 1, g1)
        first_devices.append(req0.pd_trans_device_id)
        assert req1.pd_trans_device_id == (dp_rank + 1) % 8
    assert first_devices == list(range(8))

    # Opt-in local mode: DP8 pins each rank strictly to its own GPU, and preserves device across chunks.
    monkeypatch.setenv("LIGHTLLM_PD_DECODE_LOCAL_TRANS_DEVICE", "1")
    for dp_rank in range(8):
        backend = PDDecodeNode.__new__(PDDecodeNode)
        backend.dp_rank_in_node = dp_rank
        backend.dp_world_size = 1
        backend.node_world_size = 8
        for k in range(3):
            req = make_req(300 + dp_rank * 10 + k)
            grp = PDChunckedTransTaskGroup()
            backend._create_pd_trans_task(req, np.array([0], dtype=np.int32), 0, 1, grp)
            backend._create_pd_trans_task(req, np.array([1], dtype=np.int32), 1, 2, grp)
            assert req.pd_trans_device_id == dp_rank
            assert [t.dst_device_id for t in grp.task_list] == [dp_rank, dp_rank]

    # Opt-in local mode with DP4 TP2: rank r cycles strictly within [2r, 2r+1].
    backend_tp2 = PDDecodeNode.__new__(PDDecodeNode)
    backend_tp2.dp_rank_in_node = 2
    backend_tp2.dp_world_size = 2
    backend_tp2.node_world_size = 8
    assigned = []
    for k in range(4):
        req = make_req(500 + k)
        grp = PDChunckedTransTaskGroup()
        backend_tp2._create_pd_trans_task(req, np.array([0], dtype=np.int32), 0, 1, grp)
        assigned.append(req.pd_trans_device_id)
    assert assigned == [4, 5, 4, 5]


def test_accept_peer_task_loop_throttles_timeout_scans_and_fires_first_pass(monkeypatch):
    class _StopLoop(Exception):
        pass

    module = decode_trans_process._DecodeTransModule.__new__(decode_trans_process._DecodeTransModule)
    module.device_id = 0
    module.waiting_dict = {}
    module.waiting_dict_lock = mock.MagicMock()
    module._poll_active_sleep_sec = 0.0

    # Advance fake monotonic clock: 100.00 (due immediately), 100.10 (skip), 100.49 (skip), 100.51 (due -> stop).
    times = iter([100.00, 100.10, 100.49, 100.51])
    polls = [0]

    def fake_get_new_notifs():
        polls[0] += 1
        return {"peer": [b"not-a-task"]}  # Continuous notification traffic

    scan_calls = []

    def fake_check_timeout():
        scan_calls.append(polls[0])
        if len(scan_calls) == 2:
            raise _StopLoop()

    monkeypatch.setenv("LIGHTLLM_PD_TRANS_TIMEOUT_CHECK_INTERVAL_SEC", "0.5")
    monkeypatch.setattr(decode_trans_process.torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(decode_trans_process.time, "monotonic", lambda: next(times))
    module.transporter = SimpleNamespace(get_new_notifs=fake_get_new_notifs)
    module._check_tasks_time_out = fake_check_timeout

    with pytest.raises(_StopLoop):
        module.accept_peer_task_loop()

    assert polls[0] == 4
    assert scan_calls == [1, 4]


@pytest.mark.parametrize("raw,expected", [("", 0.5), ("   ", 0.5), ("0", 0.0), ("0.0", 0.0), ("1.25", 1.25)])
def test_parse_timeout_check_interval_valid_values(monkeypatch, raw, expected):
    monkeypatch.setenv("LIGHTLLM_PD_TRANS_TIMEOUT_CHECK_INTERVAL_SEC", raw)
    assert decode_trans_process._parse_timeout_check_interval_sec() == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["abc", "inf", "-inf", "nan", "-0.1", "-1"])
def test_parse_timeout_check_interval_rejects_invalid_values(monkeypatch, raw):
    monkeypatch.setenv("LIGHTLLM_PD_TRANS_TIMEOUT_CHECK_INTERVAL_SEC", raw)
    with pytest.raises(ValueError, match="LIGHTLLM_PD_TRANS_TIMEOUT_CHECK_INTERVAL_SEC"):
        decode_trans_process._parse_timeout_check_interval_sec()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compact_constraint_mask_staging_pool_bounded_and_contiguous_across_widths(monkeypatch):
    vocab_size = 256
    words = vocab_size // 32
    cap = 32
    manager = SimpleNamespace(
        vocab_size=vocab_size,
        req_to_bitmask=torch.zeros((cap, 6, words), dtype=torch.int32, pin_memory=True),
        req_to_bitmask_enabled=torch.zeros(cap, dtype=torch.bool, pin_memory=True),
    )
    manager.req_to_bitmask_enabled[2] = True
    manager.req_to_bitmask[2, :, 0] = 0b1010
    reqs = [SimpleNamespace(req_idx=2)]
    b_req_idx = torch.tensor([2], dtype=torch.int32, device="cuda")

    # 1. Verify width=6 -> width=1 switch keeps the staged H2D tensor contiguous & pinned.
    uploaded_meta = []
    orig_cuda = torch.Tensor.cuda

    def track_cuda(tensor, *args, **kwargs):
        if tensor.ndim == 3 and tensor.shape[2] == words:
            uploaded_meta.append((tuple(tensor.shape), tensor.is_contiguous(), tensor.is_pinned()))
        return orig_cuda(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cuda", track_cuda)
    logits_mtp = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
    generic_post_process._apply_output_constraint_mask_compacted(
        logits=logits_mtp,
        reqs=reqs,
        b_req_idx=b_req_idx,
        sampling_params_manager=manager,
        b_mtp_index=torch.tensor([0], dtype=torch.int32, device="cuda"),
    )
    torch.cuda.synchronize()
    logits_plain = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
    generic_post_process._apply_output_constraint_mask_compacted(
        logits=logits_plain,
        reqs=reqs,
        b_req_idx=b_req_idx,
        sampling_params_manager=manager,
        b_mtp_index=None,
    )
    torch.cuda.synchronize()
    assert uploaded_meta == [((1, 6, words), True, True), ((1, 1, words), True, True)]
    assert torch.isfinite(logits_plain[0]).nonzero().flatten().tolist() == [1, 3]

    # 2. Verify pool never grows past _MAX_COMPACT_BITMASK_STAGING_SLOTS when all slots stay busy.
    monkeypatch.setattr(generic_post_process._CompactBitmaskStagingSlot, "is_ready", lambda self: False)
    for _ in range(generic_post_process._MAX_COMPACT_BITMASK_STAGING_SLOTS + 4):
        logits = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
        generic_post_process._apply_output_constraint_mask_compacted(
            logits=logits,
            reqs=reqs,
            b_req_idx=b_req_idx,
            sampling_params_manager=manager,
            b_mtp_index=None,
        )
        assert torch.isfinite(logits[0]).nonzero().flatten().tolist() == [1, 3]
    assert len(manager._compact_bitmask_staging_pool) == generic_post_process._MAX_COMPACT_BITMASK_STAGING_SLOTS

