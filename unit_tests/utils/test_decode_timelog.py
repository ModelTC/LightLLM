from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, get_native_id
from unittest.mock import Mock

import pytest
import torch

from lightllm.utils import profiler


def test_timelog_samples_without_sync_and_limits_log_volume(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(profiler.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(profiler.time, "perf_counter", lambda: clock[0])
    events = []

    class Event:
        def __init__(self, **kwargs):
            self.record_count = 0
            events.append(self)

        def record(self):
            self.record_count += 1

        def elapsed_time(self, other):
            return 2.0

        def synchronize(self):
            raise AssertionError("timelog must reuse the caller synchronization")

    monkeypatch.setattr(torch.cuda, "Event", Event)
    log = Mock()
    monkeypatch.setattr(profiler.logger, "info", log)
    timer = profiler.DecodeTimeLog(every=128, rank=9)
    for step in range(257):
        clock[0] = step / 2
        timer.begin()
        for name in [
            "round_start",
            "target_start",
            "target_end",
            "kv_commit_start",
            "kv_commit_end",
            "draft_start",
            "draft_end",
            "round_end",
        ]:
            timer.mark(name)
        timer.finish(requests=0, verify_rows=0, accepted_tokens=0)
    assert len(events) == 8
    assert {e.record_count for e in events} == {3}
    assert log.call_count == 2
    import json

    reports = [json.loads(call.args[1]) for call in log.call_args_list]
    assert [r["sampled_steps"] for r in reports] == [2, 1]
    assert reports[-1]["rank"] == 9
    assert reports[-1]["mean"]["target_ms"] == 2.0
    assert reports[-1]["mean"]["accepted_tokens"] == 0


def test_profiler_diagnostics_can_disable_expensive_capture(monkeypatch, tmp_path):
    monkeypatch.setenv("LIGHTLLM_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("LIGHTLLM_PROFILER_WITH_STACK", "0")
    monkeypatch.setenv("LIGHTLLM_PROFILER_RECORD_SHAPES", "0")
    p = profiler.ProcessProfiler(mode="torch_profiler")
    assert not p.torch_profiler_with_stack
    assert not p.torch_profiler_record_shapes
    record = Mock()
    monkeypatch.setattr(torch.profiler, "record_function", record)
    with p.phase("inactive"):
        pass
    record.assert_not_called()
    p.is_active = True
    p.phase("dspark.target_verify")
    record.assert_called_once_with("dspark.target_verify")


def test_timelog_skips_unready_event_and_keeps_sampling():
    timer = profiler.DecodeTimeLog(every=1, rank=0)
    timer.events = {
        f"{phase}_{boundary}": Mock()
        for phase in ("round", "target", "kv_commit", "draft")
        for boundary in ("start", "end")
    }
    for event in timer.events.values():
        event.elapsed_time.return_value = 2.0
    timer.events["kv_commit_start"].elapsed_time.side_effect = RuntimeError(
        "Both events must be completed before calculating elapsed time."
    )
    timer.begin()
    timer.finish(requests=1, verify_rows=4, accepted_tokens=2)
    assert not timer.samples

    timer.events["kv_commit_start"].elapsed_time.side_effect = None
    timer.begin()
    timer.finish(requests=1, verify_rows=4, accepted_tokens=2)
    assert len(timer.samples) == 1
    assert timer.samples[0]["kv_commit_ms"] == 2.0


def test_timelog_sampling_state_is_local_to_each_inference_thread():
    timer = profiler.DecodeTimeLog(every=2, rank=0)
    timer.begin()

    def sample_in_other_thread():
        timer.begin()
        return timer.active, timer.steps

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(sample_in_other_thread).result() == (True, 1)
    assert timer.active and timer.steps == 1


def test_timelog_reports_identify_threads_with_independent_step_counters(monkeypatch):
    import json

    log = Mock()
    monkeypatch.setattr(profiler.logger, "info", log)
    timer = profiler.DecodeTimeLog(every=1, rank=9)
    barrier = Barrier(2)

    def emit_report():
        timer.begin()
        timer.last_report -= 61
        timer.events = {
            f"{phase}_{boundary}": Mock(elapsed_time=Mock(return_value=2.0))
            for phase in ("round", "target", "kv_commit", "draft")
            for boundary in ("start", "end")
        }
        barrier.wait(timeout=10)
        timer.finish(requests=1, verify_rows=4, accepted_tokens=2)
        return get_native_id()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(emit_report) for _ in range(2)]
        tids = {future.result() for future in futures}

    reports = [json.loads(call.args[1]) for call in log.call_args_list]
    assert len(reports) == len(tids) == 2
    assert {report["tid"] for report in reports} == tids
    assert all(report["rank"] == 9 and report["steps"] == 1 for report in reports)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_timelog_can_measure_graph_replay_after_normal_round_sync(monkeypatch):
    monkeypatch.setattr(profiler.logger, "info", Mock())
    timer = profiler.DecodeTimeLog(every=128, rank=0)
    x = torch.ones(32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = x + 1
    timer.begin()
    timer.mark("round_start")
    for phase in ["target", "kv_commit", "draft"]:
        timer.mark(phase + "_start")
        graph.replay()
        timer.mark(phase + "_end")
    timer.mark("round_end")
    # This represents the synchronization already required by decode_mtp.
    done = torch.cuda.Event()
    done.record()
    done.synchronize()
    timer.finish(requests=1, verify_rows=4, accepted_tokens=2)
    assert len(timer.samples) == 1
    assert timer.samples[0]["gpu_round_ms"] >= 0
    torch.testing.assert_close(y, x + 1)


def test_decode_timelog_cpu_subphases_schema_and_zero_cuda_sync(monkeypatch):
    import json

    clock = [0.0]
    monkeypatch.setattr(profiler.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(profiler.time, "perf_counter", lambda: clock[0])

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("DecodeTimeLog must never call torch.cuda.synchronize()")

    monkeypatch.setattr(torch.cuda, "synchronize", _forbid_sync)

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

        def elapsed_time(self, other):
            return 10.0

        def synchronize(self):
            raise AssertionError("DecodeTimeLog must never call Event.synchronize()")

    monkeypatch.setattr(torch.cuda, "Event", Event)
    log = Mock()
    monkeypatch.setattr(profiler.logger, "info", log)

    timer = profiler.DecodeTimeLog(every=2, rank=3)

    # Step 0 (sampled): round_start..round_end = 40ms, target=10, kv_commit=10, draft=10 -> gpu_bubble=10ms
    clock[0] = 0.0
    timer.reset_cpu_phases()
    timer.add_cpu_phase("router_wait_ms", 1.5)
    timer.add_cpu_phase("init_reqs_ms", 2.0)
    timer.add_cpu_phase("dp_sync_ms", 3.0)
    timer.begin()
    for name in ("round_start", "target_start", "target_end", "kv_commit_start", "kv_commit_end", "draft_start", "draft_end", "round_end"):
        timer.mark(name)
    timer.events["round_start"].elapsed_time = lambda other: 40.0
    timer.add_cpu_phase("prepare_ms", 4.0)
    timer.add_cpu_phase("post_handle_ms", 5.0)
    timer.add_cpu_phase("ipc_send_ms", 0.5)
    timer.add_cpu_phase("kv_wait_ms", 12.0)
    timer.add_cpu_phase("queued_wait_ms", 27.5)
    clock[0] = 0.065
    timer.finish(requests=32, verify_rows=120, accepted_tokens=90)

    # Step 1 (non-sampled): should advance global_steps and clock, clear cpu_phases, zero events
    timer.reset_cpu_phases()
    timer.add_cpu_phase("router_wait_ms", 99.0)
    timer.begin()
    clock[0] = 0.105
    timer.finish(requests=32, verify_rows=120, accepted_tokens=90)
    assert timer.cpu_phases == {}

    # Step 2 (sampled, triggers 60s report): step_period_ms should be (60.145 - 0.105) * 1000
    clock[0] = 60.105
    timer.reset_cpu_phases()
    timer.add_cpu_phase("router_wait_ms", 2.5)
    timer.add_cpu_phase("init_reqs_ms", 1.0)
    timer.add_cpu_phase("dp_sync_ms", 1.0)
    timer.begin()
    for name in ("round_start", "target_start", "target_end", "kv_commit_start", "kv_commit_end", "draft_start", "draft_end", "round_end"):
        timer.mark(name)
    timer.events["round_start"].elapsed_time = lambda other: 35.0
    timer.add_cpu_phase("prepare_ms", 2.0)
    timer.add_cpu_phase("post_handle_ms", 3.0)
    timer.add_cpu_phase("ipc_send_ms", 0.5)
    timer.add_cpu_phase("kv_wait_ms", 8.0)
    timer.add_cpu_phase("queued_wait_ms", 22.5)
    clock[0] = 60.145
    timer.finish(requests=36, verify_rows=128, accepted_tokens=100)

    assert log.call_count == 1
    assert log.call_args.args[0] == "decode_timelog %s"
    report = json.loads(log.call_args.args[1])
    assert report["rank"] == 3
    assert report["steps"] == 3
    assert report["global_steps"] == 3
    assert report["sampled_steps"] == 2

    expected_keys = {
        "target_ms",
        "kv_commit_ms",
        "draft_ms",
        "gpu_round_ms",
        "gpu_bubble_ms",
        "wall_round_ms",
        "step_period_ms",
        "router_wait_ms",
        "init_reqs_ms",
        "dp_sync_ms",
        "prepare_ms",
        "post_handle_ms",
        "ipc_send_ms",
        "kv_wait_ms",
        "queued_wait_ms",
        "requests",
        "verify_rows",
        "accepted_tokens",
    }
    assert expected_keys.issubset(set(report["mean"].keys()))
    assert expected_keys.issubset(set(report["max"].keys()))
    assert report["mean"]["router_wait_ms"] == pytest.approx(2.0)
    assert report["max"]["router_wait_ms"] == pytest.approx(2.5)
    assert report["mean"]["init_reqs_ms"] == pytest.approx(1.5)
    assert report["mean"]["dp_sync_ms"] == pytest.approx(2.0)
    assert report["mean"]["prepare_ms"] == pytest.approx(3.0)
    assert report["mean"]["post_handle_ms"] == pytest.approx(4.0)
    assert report["mean"]["ipc_send_ms"] == pytest.approx(0.5)
    assert report["mean"]["kv_wait_ms"] == pytest.approx(10.0)
    assert report["mean"]["queued_wait_ms"] == pytest.approx(25.0)
    assert report["mean"]["gpu_bubble_ms"] == pytest.approx(7.5)
    assert report["max"]["gpu_bubble_ms"] == pytest.approx(10.0)


def test_decode_timelog_shared_step_clock_across_threads(monkeypatch):
    import json

    log = Mock()
    monkeypatch.setattr(profiler.logger, "info", log)
    timer = profiler.DecodeTimeLog(every=1, rank=0)
    barrier = Barrier(2)

    def run_one():
        timer.begin()
        timer.last_report -= 61
        timer.events = {
            f"{phase}_{boundary}": Mock(elapsed_time=Mock(return_value=5.0))
            for phase in ("round", "target", "kv_commit", "draft")
            for boundary in ("start", "end")
        }
        barrier.wait(timeout=10)
        timer.finish(requests=1, verify_rows=4, accepted_tokens=2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(run_one) for _ in range(2)]
        for f in futs:
            f.result()

    reports = [json.loads(call.args[1]) for call in log.call_args_list]
    assert len(reports) == 2
    assert sorted(r["global_steps"] for r in reports) == [1, 2]
    assert all(r["mean"]["step_period_ms"] >= 0.0 for r in reports)


def test_pd_decode_handoff_timelog_windowed_summary(monkeypatch):
    import json

    clock = [100.0]
    monkeypatch.setattr(profiler.time, "monotonic", lambda: clock[0])

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("PDDecodeHandoffTimeLog must never call torch.cuda.synchronize()")

    monkeypatch.setattr(torch.cuda, "synchronize", _forbid_sync)
    log = Mock()
    monkeypatch.setattr(profiler.logger, "info", log)

    handoff = profiler.PDDecodeHandoffTimeLog(rank=4, report_interval_s=60.0)
    handoff.record_kv_alloc(0.4)
    handoff.record_kv_alloc(1.6)
    handoff.record_nixl_trans(12.0)
    handoff.record_nixl_trans(28.0)
    handoff.record_decode_queue_wait(3.0)
    assert log.call_count == 0

    clock[0] = 161.0
    handoff.record_decode_queue_wait(9.0)
    assert log.call_count == 1
    assert log.call_args.args[0] == "pd_decode_handoff_timelog %s"
    report = json.loads(log.call_args.args[1])
    assert report["rank"] == 4
    assert report["counts"] == {"kv_alloc_wait_ms": 2, "nixl_trans_ms": 2, "decode_queue_wait_ms": 2}
    assert report["mean"]["kv_alloc_wait_ms"] == pytest.approx(1.0)
    assert report["max"]["kv_alloc_wait_ms"] == pytest.approx(1.6)
    assert report["mean"]["nixl_trans_ms"] == pytest.approx(20.0)
    assert report["max"]["nixl_trans_ms"] == pytest.approx(28.0)
    assert report["mean"]["decode_queue_wait_ms"] == pytest.approx(6.0)
    assert report["max"]["decode_queue_wait_ms"] == pytest.approx(9.0)
    assert set(report["p90"].keys()) == {"kv_alloc_wait_ms", "nixl_trans_ms", "decode_queue_wait_ms"}
