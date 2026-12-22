from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
import threading
import time
import traceback
from typing import Any, Literal, Optional
import weakref
import torch

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def _safe_json_default(obj: Any):
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), default=_safe_json_default)

DECODE_CPU_PHASE_KEYS = (
    "router_wait_ms",
    "init_reqs_ms",
    "dp_sync_ms",
    "prepare_ms",
    "post_handle_ms",
    "ipc_send_ms",
    "kv_wait_ms",
    "queued_wait_ms",
)


class _DecodeStepClock:
    """Shared across threads of a DecodeTimeLog instance to measure true step period."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_ts: Optional[float] = None
        self.global_steps = 0

    def record_step(self, now: float) -> tuple[float, int]:
        with self._lock:
            period_ms = 0.0 if self._last_ts is None else max(0.0, (now - self._last_ts) * 1000.0)
            self._last_ts = now
            self.global_steps += 1
            return period_ms, self.global_steps


_DECODE_STEP_CLOCKS: "weakref.WeakKeyDictionary[Any, _DecodeStepClock]" = weakref.WeakKeyDictionary()
_DECODE_STEP_CLOCKS_LOCK = threading.Lock()


def _get_decode_step_clock(owner: Any) -> _DecodeStepClock:
    with _DECODE_STEP_CLOCKS_LOCK:
        clock = _DECODE_STEP_CLOCKS.get(owner)
        if clock is None:
            clock = _DecodeStepClock()
            _DECODE_STEP_CLOCKS[owner] = clock
        return clock


@dataclass
class ProfilerCmd:
    cmd: Literal["start", "stop"]


def _get_thread_id() -> int:
    # Get native thread ID (LWP) for correlation with system tools like htop/nsys
    if hasattr(threading, "get_native_id"):
        return threading.get_native_id()
    return threading.get_ident()


class DecodeTimeLog(threading.local):
    """Sample DSpark phases in each inference thread after its normal CUDA sync."""

    def __init__(self, every: int, rank: int):
        assert every > 0
        self.every = every
        self.rank = rank
        self.dspark_queue_decisions = {}
        self.steps = 0
        self.active = False
        self.events = {}
        self.samples = []
        self.cpu_phases: dict[str, float] = {}
        self._step_clock = _get_decode_step_clock(self)
        self.last_report = time.monotonic()

    def reset_cpu_phases(self) -> None:
        self.cpu_phases.clear()

    def add_cpu_phase(self, name: str, elapsed_ms: float) -> None:
        self.cpu_phases[name] = self.cpu_phases.get(name, 0.0) + max(0.0, float(elapsed_ms))

    def begin(self):
        self.active = self.steps % self.every == 0
        self.steps += 1
        if self.active:
            self.wall_start = time.perf_counter()

    def mark(self, name: str):
        if self.active:
            if name not in self.events:
                self.events[name] = torch.cuda.Event(enable_timing=True)
            self.events[name].record()

    def finish(
        self,
        requests: int,
        verify_rows: int,
        accepted_tokens: int,
        free_kv_tokens: Optional[int] = None,
    ):
        now_perf = time.perf_counter()
        step_period_ms, global_steps = self._step_clock.record_step(now_perf)
        requests = int(requests)
        verify_rows = int(verify_rows)
        accepted_tokens = int(accepted_tokens)
        free_kv_tokens = None if free_kv_tokens is None else int(free_kv_tokens)
        from lightllm.utils.gc_utils import consume_gc_pause_ms

        gc_pause_ms = float(consume_gc_pause_ms())
        if not self.active:
            if (step_period_ms > 60.0 or gc_pause_ms > 15.0) and logger.isEnabledFor(10):
                try:
                    dom_phase, dom_ms = self._dominant_cpu_phase()
                    logger.debug(
                        "decode_slow_step %s",
                        _safe_json_dumps(
                            {
                                "rank": int(self.rank),
                                "global_steps": int(global_steps),
                                "step_period_ms": round(float(step_period_ms), 2),
                                "dominant_phase": dom_phase,
                                "dominant_ms": round(float(dom_ms), 2),
                                "reqs": requests,
                                "verify_rows": verify_rows,
                                "free_kv_tokens": free_kv_tokens,
                                "gc_pause_ms": round(gc_pause_ms, 2),
                            }
                        ),
                    )
                except Exception:
                    pass
            self.cpu_phases.clear()
            return
        phases = ("target", "kv_commit", "draft")
        try:
            sample = {
                name + "_ms": float(self.events[name + "_start"].elapsed_time(self.events[name + "_end"]))
                for name in phases
            }
            sample["gpu_round_ms"] = float(self.events["round_start"].elapsed_time(self.events["round_end"]))
        except RuntimeError as exc:
            # Timing events can still be unready after the decode completion wait.
            # Drop this sample without adding a GPU wait or failing the request.
            self.cpu_phases.clear()
            if "Both events must be completed before calculating elapsed time" not in str(exc):
                raise
            return
        sample["gpu_bubble_ms"] = max(
            0.0,
            sample["gpu_round_ms"] - sample["target_ms"] - sample["kv_commit_ms"] - sample["draft_ms"],
        )
        sample["wall_round_ms"] = (now_perf - self.wall_start) * 1000.0
        sample["step_period_ms"] = step_period_ms
        for key in DECODE_CPU_PHASE_KEYS:
            sample[key] = float(self.cpu_phases.get(key, 0.0))
        if (step_period_ms > 60.0 or sample["gpu_bubble_ms"] > 10.0 or gc_pause_ms > 15.0) and logger.isEnabledFor(10):
            try:
                dom_phase, dom_ms = self._dominant_cpu_phase()
                logger.debug(
                    "decode_slow_step %s",
                    _safe_json_dumps(
                        {
                            "rank": int(self.rank),
                            "global_steps": int(global_steps),
                            "step_period_ms": round(float(step_period_ms), 2),
                            "gpu_round_ms": round(float(sample["gpu_round_ms"]), 2),
                            "gpu_bubble_ms": round(float(sample["gpu_bubble_ms"]), 2),
                            "dominant_phase": dom_phase,
                            "dominant_ms": round(float(dom_ms), 2),
                            "reqs": requests,
                            "verify_rows": verify_rows,
                            "accepted_tokens": accepted_tokens,
                            "free_kv_tokens": free_kv_tokens,
                            "gc_pause_ms": round(gc_pause_ms, 2),
                        }
                    ),
                )
            except Exception:
                pass
        self.cpu_phases.clear()
        sample.update(requests=requests, verify_rows=verify_rows, accepted_tokens=accepted_tokens)
        self.samples.append(sample)
        now = time.monotonic()
        if now - self.last_report < float(os.getenv("LIGHTLLM_D_DECODE_TIMELOG_REPORT_SECS", "60")):
            return
        report = dict(
            rank=int(self.rank),
            steps=int(self.steps),
            global_steps=int(global_steps),
            sampled_steps=len(self.samples),
            sample_every=int(self.every),
        )
        if self.dspark_queue_decisions:
            report["dspark_queue_decisions"] = self.dspark_queue_decisions
        report["tid"] = _get_thread_id()
        report["mean"] = {key: sum(row[key] for row in self.samples) / len(self.samples) for key in sample}
        report["max"] = {key: max(row[key] for row in self.samples) for key in sample}
        logger.info("decode_timelog %s", _safe_json_dumps(report))
        self.samples.clear()
        self.dspark_queue_decisions.clear()
        self.last_report = now

    def _dominant_cpu_phase(self) -> tuple[str, float]:
        best_k = "none"
        best_v = 0.0
        for key in DECODE_CPU_PHASE_KEYS:
            if key == "queued_wait_ms":
                continue
            v = self.cpu_phases.get(key, 0.0)
            if v > best_v:
                best_k, best_v = key, v
        return best_k, best_v


class PDDecodeHandoffTimeLog:
    """Windowed pure-CPU logger for PD Decode KV-handoff phases (zero CUDA syncs)."""

    _METRICS = ("kv_alloc_wait_ms", "nixl_trans_ms", "decode_queue_wait_ms")

    def __init__(self, rank: int, report_interval_s: float = 60.0):
        self.rank = int(rank)
        self.report_interval_s = float(report_interval_s)
        self._lock = threading.Lock()
        self._buckets: dict[str, list[float]] = {k: [] for k in self._METRICS}
        self._last_report = time.monotonic()

    def record_kv_alloc(self, elapsed_ms: float) -> None:
        self._record("kv_alloc_wait_ms", elapsed_ms)

    def record_nixl_trans(self, elapsed_ms: float) -> None:
        self._record("nixl_trans_ms", elapsed_ms)

    def record_decode_queue_wait(self, elapsed_ms: float) -> None:
        self._record("decode_queue_wait_ms", elapsed_ms)

    def maybe_log_slow_handoff(
        self,
        *,
        req_id: int,
        input_len: int,
        kv_pages: int,
        kv_alloc_wait_ms: float,
        nixl_trans_ms: float,
        decode_queue_wait_ms: float,
        out_of_order_att_state: bool = False,
    ) -> bool:
        if not logger.isEnabledFor(10):
            return False
        if not (
            kv_alloc_wait_ms > 20.0
            or decode_queue_wait_ms > 60.0
            or out_of_order_att_state
            or nixl_trans_ms > 5000.0
        ):
            return False
        try:
            logger.debug(
                "pd_decode_slow_handoff %s",
                _safe_json_dumps(
                    {
                        "rank": int(self.rank),
                        "req_id": int(req_id),
                        "input_len": int(input_len),
                        "kv_pages": int(kv_pages),
                        "kv_alloc_wait_ms": round(float(kv_alloc_wait_ms), 2),
                        "nixl_trans_ms": round(float(nixl_trans_ms), 2),
                        "decode_queue_wait_ms": round(float(decode_queue_wait_ms), 2),
                        "out_of_order_att_state": bool(out_of_order_att_state),
                    }
                ),
            )
        except Exception:
            return False
        return True

    def _record(self, key: str, elapsed_ms: float) -> None:
        val = max(0.0, float(elapsed_ms))
        report = None
        with self._lock:
            self._buckets[key].append(val)
            now = time.monotonic()
            if now - self._last_report >= self.report_interval_s:
                report = self._build_report_locked()
                self._last_report = now
        if report is not None:
            logger.info("pd_decode_handoff_timelog %s", _safe_json_dumps(report))

    def _build_report_locked(self) -> Optional[dict[str, Any]]:
        counts = {k: len(self._buckets[k]) for k in self._METRICS}
        if not any(counts.values()):
            return None
        mean: dict[str, float] = {}
        p90: dict[str, float] = {}
        mx: dict[str, float] = {}
        for k in self._METRICS:
            vals = self._buckets[k]
            if vals:
                s = sorted(vals)
                mean[k] = sum(s) / len(s)
                p90[k] = s[min(len(s) - 1, int(0.9 * (len(s) - 1)))]
                mx[k] = s[-1]
            else:
                mean[k] = 0.0
                p90[k] = 0.0
                mx[k] = 0.0
            vals.clear()
        return {
            "rank": self.rank,
            "counts": counts,
            "mean": mean,
            "p90": p90,
            "max": mx,
        }


class PrefillTimeLog:
    """Lightweight opt-in Prefill step timelog (LIGHTLLM_P_PREFILL_TIMELOG_EVERY).

    Measures per-round GPU phases (after the existing completion sync, zero extra
    GPU syncs), inter-round wall gap and its CPU sub-phase breakdown, cross-DP KV
    transfer time, S1 coalescing/rematch counters, YoCo skip-decoder hit rate, and
    DP token distribution across all DP ranks via CPU Gloo.
    """

    PHASE_KEYS = (
        "router_wait_ms",
        "init_reqs_ms",
        "cross_dp_rematch_ms",
        "rematch_ms",
        "dp_barrier_ms",
        "prepare_ms",
        "post_handle_ms",
        "overlap_wait_ms",
        "pd_kv_wait_ms",
    )

    def __init__(self, every: int, rank: int, dp_size: int = 1):
        if every <= 0:
            raise ValueError(f"PrefillTimeLog every must be > 0, got {every}")
        self.every = int(every)
        self.rank = int(rank)
        self.dp_size = max(1, int(dp_size))
        self.dp_gather_every = max(1, int(os.getenv("LIGHTLLM_PREFILL_TIMELOG_DP_GATHER_EVERY", "10")))
        self._lock = threading.Lock()
        self.steps = 0
        self._begin_calls = 0
        self._last_end: Optional[float] = None
        self._last_start: Optional[float] = None
        self._pending_kv_trans_ms = 0.0
        self._pending_kv_trans_hits = 0
        self._pending_phases: dict[str, float] = {k: 0.0 for k in self.PHASE_KEYS}
        self._pending_coalesce_deferred = 0
        self._pending_coalesce_wait_ms_max = 0.0
        self._pending_rematch_hits = 0
        self._pending_rematch_saved_toks = 0
        self._last_radix_evicted_total: Optional[int] = None
        self._last_l2_totals: Optional[dict[str, int]] = None
        self.slow_gap_ms = float(os.getenv("LIGHTLLM_PREFILL_SLOW_GAP_MS", "50.0"))
        self.slow_gpu_ms = float(os.getenv("LIGHTLLM_PREFILL_SLOW_GPU_MS", "500.0"))
        self._cur_wall_start: Optional[float] = None
        self._cur_gap_ms = 0.0
        self._cur_step_period_ms = 0.0
        self._cur_dp_toks: list[int] = []
        self._cur_events: dict[str, Any] = {}
        self._cur_ctx: Optional[dict[str, Any]] = None
        self.samples: list[dict[str, Any]] = []

    def record_kv_trans(self, elapsed_ms: float) -> None:
        with self._lock:
            self._pending_kv_trans_ms += float(elapsed_ms)
            self._pending_kv_trans_hits += 1

    def record_phase(self, phase: str, elapsed_ms: float, ctx: Optional[dict[str, Any]] = None) -> None:
        val = float(elapsed_ms)
        if val < 0.0:
            val = 0.0
        with self._lock:
            if ctx is not None:
                phases = ctx.get("phases")
                if phases is not None and phase in phases:
                    phases[phase] += val
            elif phase in self._pending_phases:
                self._pending_phases[phase] += val

    def record_s1(
        self,
        coalesce_deferred: int = 0,
        rematch_hits: int = 0,
        rematch_saved_toks: int = 0,
        coalesce_wait_ms_max: float = 0.0,
    ) -> None:
        wait_ms = max(0.0, float(coalesce_wait_ms_max))
        with self._lock:
            self._pending_coalesce_deferred += int(coalesce_deferred)
            if wait_ms > self._pending_coalesce_wait_ms_max:
                self._pending_coalesce_wait_ms_max = wait_ms
            self._pending_rematch_hits += int(rematch_hits)
            self._pending_rematch_saved_toks += int(rematch_saved_toks)

    def begin(
        self,
        local_tokens: int,
        dp_control_group: Any = None,
        shm_collective: Any = None,
    ) -> dict[str, Any]:
        dp_toks = [int(local_tokens)]
        dp_gathered = self.dp_size <= 1
        begin_barrier_ms = 0.0
        with self._lock:
            call_idx = self._begin_calls
            self._begin_calls += 1
        gather_stride = min(self.every, self.dp_gather_every)
        should_gather = (call_idx % gather_stride) == 0
        if self.dp_size > 1 and should_gather:
            if shm_collective is not None:
                import numpy as np

                t_b0 = time.perf_counter()
                local_np = getattr(self, "_gather_local_np", None)
                gathered_np = getattr(self, "_gather_buf_np", None)
                world = int(shm_collective.world_size)
                if local_np is None:
                    local_np = np.zeros(1, dtype=np.int64)
                    self._gather_local_np = local_np
                if gathered_np is None or gathered_np.shape != (world, 1):
                    gathered_np = np.empty((world, 1), dtype=np.int64)
                    self._gather_buf_np = gathered_np
                local_np[0] = int(local_tokens)
                shm_collective.all_gather_int64(local_np, out=gathered_np)
                dp_toks = [int(gathered_np[r, 0]) for r in range(world)]
                dp_gathered = True
                begin_barrier_ms = max(0.0, (time.perf_counter() - t_b0) * 1000.0)
            elif dp_control_group is not None:
                import torch.distributed as dist

                if dist.is_available() and dist.is_initialized():
                    t_b0 = time.perf_counter()
                    group_world = dist.get_world_size(group=dp_control_group)
                    local_t = getattr(self, "_gather_local", None)
                    gathered = getattr(self, "_gather_bufs", None)
                    if local_t is None or gathered is None or len(gathered) != group_world:
                        local_t = torch.zeros(1, dtype=torch.int64, device="cpu")
                        gathered = [torch.zeros(1, dtype=torch.int64, device="cpu") for _ in range(group_world)]
                        self._gather_local = local_t
                        self._gather_bufs = gathered
                    local_t[0] = int(local_tokens)
                    dist.all_gather(gathered, local_t, group=dp_control_group)
                    dp_toks = [int(t.item()) for t in gathered]
                    dp_gathered = True
                    begin_barrier_ms = max(0.0, (time.perf_counter() - t_b0) * 1000.0)
        now = time.perf_counter()
        with self._lock:
            gap_ms = 0.0 if self._last_end is None else max(0.0, (now - self._last_end) * 1000.0)
            step_period_ms = 0.0 if self._last_start is None else max(0.0, (now - self._last_start) * 1000.0)
            self._last_start = now
            kv_trans_ms = self._pending_kv_trans_ms
            kv_trans_hits = self._pending_kv_trans_hits
            self._pending_kv_trans_ms = 0.0
            self._pending_kv_trans_hits = 0
            phases = dict(self._pending_phases)
            if begin_barrier_ms > 0.0:
                phases["dp_barrier_ms"] += begin_barrier_ms
            for k in self.PHASE_KEYS:
                self._pending_phases[k] = 0.0
            coalesce_deferred = self._pending_coalesce_deferred
            coalesce_wait_ms_max = self._pending_coalesce_wait_ms_max
            rematch_hits = self._pending_rematch_hits
            rematch_saved_toks = self._pending_rematch_saved_toks
            self._pending_coalesce_deferred = 0
            self._pending_coalesce_wait_ms_max = 0.0
            self._pending_rematch_hits = 0
            self._pending_rematch_saved_toks = 0
            ctx: dict[str, Any] = {
                "wall_start": now,
                "gap_ms": gap_ms,
                "step_period_ms": step_period_ms,
                "kv_trans_ms": kv_trans_ms,
                "kv_trans_hits": kv_trans_hits,
                "phases": phases,
                "coalesce_deferred": coalesce_deferred,
                "coalesce_wait_ms_max": coalesce_wait_ms_max,
                "rematch_hits": rematch_hits,
                "rematch_saved_toks": rematch_saved_toks,
                "dp_toks": dp_toks,
                "dp_gathered": dp_gathered,
                "events": {},
            }
            self._cur_gap_ms = gap_ms
            self._cur_step_period_ms = step_period_ms
            self._cur_wall_start = now
            self._cur_dp_toks = dp_toks
            self._cur_events = ctx["events"]
            self._cur_ctx = ctx
            return ctx

    def mark(self, name: str, ctx: Optional[dict[str, Any]] = None) -> None:
        if self.rank != 0 or not torch.cuda.is_available():
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        with self._lock:
            events = ctx["events"] if ctx is not None else self._cur_events
            events[name] = ev

    def finish(
        self,
        requests: int,
        skip_decoder: bool = False,
        ctx: Optional[dict[str, Any]] = None,
        radix_free_toks: Optional[int] = None,
        radix_cached_toks: Optional[int] = None,
        radix_evicted_total: Optional[int] = None,
        l2_stats: Optional[dict[str, int]] = None,
    ) -> Optional[dict[str, Any]]:
        now = time.perf_counter()
        with self._lock:
            self.steps += 1
            active_ctx = ctx if ctx is not None else getattr(self, "_cur_ctx", None)
            if active_ctx is not None:
                wall_round_ms = (now - active_ctx["wall_start"]) * 1000.0
                gap_ms = active_ctx["gap_ms"]
                step_period_ms = active_ctx["step_period_ms"]
                kv_trans_ms = active_ctx["kv_trans_ms"]
                kv_trans_hits = active_ctx["kv_trans_hits"]
                phases = dict(active_ctx.get("phases", {k: 0.0 for k in self.PHASE_KEYS}))
                coalesce_deferred = int(active_ctx.get("coalesce_deferred", 0))
                coalesce_wait_ms_max = float(active_ctx.get("coalesce_wait_ms_max", 0.0))
                rematch_hits = int(active_ctx.get("rematch_hits", 0))
                rematch_saved_toks = int(active_ctx.get("rematch_saved_toks", 0))
                events = active_ctx["events"]
                dp_toks = list(active_ctx["dp_toks"]) if ctx is not None else list(self._cur_dp_toks)
                dp_gathered = bool(active_ctx.get("dp_gathered", True))
                if ctx is None and self._cur_events is not events:
                    events = self._cur_events
            else:
                wall_round_ms = (now - self._cur_wall_start) * 1000.0 if self._cur_wall_start is not None else 0.0
                gap_ms = self._cur_gap_ms
                step_period_ms = self._cur_step_period_ms
                kv_trans_ms = self._pending_kv_trans_ms
                kv_trans_hits = self._pending_kv_trans_hits
                self._pending_kv_trans_ms = 0.0
                self._pending_kv_trans_hits = 0
                phases = dict(self._pending_phases)
                for k in self.PHASE_KEYS:
                    self._pending_phases[k] = 0.0
                coalesce_deferred = self._pending_coalesce_deferred
                coalesce_wait_ms_max = self._pending_coalesce_wait_ms_max
                rematch_hits = self._pending_rematch_hits
                rematch_saved_toks = self._pending_rematch_saved_toks
                self._pending_coalesce_deferred = 0
                self._pending_coalesce_wait_ms_max = 0.0
                self._pending_rematch_hits = 0
                self._pending_rematch_saved_toks = 0
                events = self._cur_events
                dp_toks = list(self._cur_dp_toks)
                dp_gathered = True
            self._last_end = now

            radix_evicted_delta: Optional[int] = None
            if radix_evicted_total is not None:
                cur_evicted = int(radix_evicted_total)
                if self._last_radix_evicted_total is None:
                    radix_evicted_delta = 0
                else:
                    radix_evicted_delta = max(0, cur_evicted - self._last_radix_evicted_total)
                self._last_radix_evicted_total = cur_evicted

            l2_sample: Optional[dict[str, int]] = None
            if l2_stats is not None:
                is_node_shared = bool(l2_stats.get("l2_node_shared", 0))
                cur_totals = {
                    "l2_spills": int(l2_stats.get("l2_spills_total", 0)),
                    "l2_spills_dropped": int(l2_stats.get("l2_spills_dropped_total", 0)),
                    "l2_restores": int(l2_stats.get("l2_restores_total", 0)),
                    "l2_restored_toks": int(l2_stats.get("l2_restored_toks_total", 0)),
                }
                if is_node_shared:
                    # Rank-local counters (matching rank-0 l2_spills / l2_restores above).
                    cur_totals["l2_dedup_skips"] = int(l2_stats.get("l2_dedup_skips_total", 0))
                    cur_totals["l2_cross_rank_hits"] = int(l2_stats.get("l2_cross_rank_restore_hits_total", 0))
                    # Explicit node-wide shared slab counters (prefixed l2_shared_*).
                    cur_totals["l2_shared_spills"] = int(l2_stats.get("l2_shared_spills_total", 0))
                    cur_totals["l2_shared_dedup_skips"] = int(l2_stats.get("l2_shared_dedup_skips_total", 0))
                    cur_totals["l2_shared_foreign_dedup_skips"] = int(
                        l2_stats.get("l2_shared_foreign_dedup_skips_total", 0)
                    )
                    cur_totals["l2_shared_cross_rank_hits"] = int(
                        l2_stats.get("l2_shared_cross_rank_restore_hits_total", 0)
                    )
                    cur_totals["l2_shared_evictions"] = int(l2_stats.get("l2_shared_evictions_total", 0))
                if self._last_l2_totals is None:
                    l2_deltas = dict(cur_totals)
                else:
                    l2_deltas = {k: max(0, cur_totals[k] - self._last_l2_totals.get(k, 0)) for k in cur_totals}
                self._last_l2_totals = cur_totals
                l2_sample = {
                    **l2_deltas,
                    "l2_pages_used": int(l2_stats.get("l2_pages_used", 0)),
                    "l2_waiters": int(l2_stats.get("l2_waiters", 0)),
                }
                if is_node_shared:
                    l2_sample["l2_node_shared"] = 1
                    l2_sample["l2_shared_pages_used"] = int(l2_stats.get("l2_shared_pages_used", 0))
                    l2_sample["l2_shared_pages_capacity"] = int(l2_stats.get("l2_shared_pages_capacity", 0))

            if self.rank != 0:
                return None

            gpu_total_ms = None
            forward_ms = None
            dspark_ms = None
            if "round_start" in events and "round_end" in events:
                try:
                    gpu_total_ms = float(events["round_start"].elapsed_time(events["round_end"]))
                    if "forward_start" in events and "forward_end" in events:
                        forward_ms = float(events["forward_start"].elapsed_time(events["forward_end"]))
                    if "dspark_start" in events and "dspark_end" in events:
                        dspark_ms = float(events["dspark_start"].elapsed_time(events["dspark_end"]))
                except RuntimeError as exc:
                    if "Both events must be completed before calculating elapsed time" not in str(exc):
                        raise

            dp_toks = dp_toks or [0]
            dp_mean = sum(dp_toks) / len(dp_toks)
            dp_max = max(dp_toks)
            dp_imb = (dp_max / dp_mean) if dp_mean > 0.0 else 1.0
            sample = {
                "wall_round_ms": wall_round_ms,
                "gap_ms": gap_ms,
                "step_period_ms": step_period_ms,
                "gpu_ms": gpu_total_ms,
                "forward_ms": forward_ms,
                "dspark_ms": dspark_ms,
                "kv_trans_ms": kv_trans_ms,
                "kv_trans_hits": kv_trans_hits,
                "coalesce_deferred": coalesce_deferred,
                "coalesce_wait_ms_max": coalesce_wait_ms_max,
                "rematch_hits": rematch_hits,
                "rematch_saved_toks": rematch_saved_toks,
                "dp_toks_mean": dp_mean,
                "dp_toks_max": float(dp_max),
                "dp_imbalance": dp_imb,
                "dp_toks": dp_toks,
                "dp_gathered": dp_gathered,
                "reqs": int(requests),
                "skip_decoder": 1.0 if skip_decoder else 0.0,
                "l2": l2_sample,
            }
            for k in self.PHASE_KEYS:
                sample[k] = phases.get(k, 0.0)

            is_slow_gap = gap_ms > self.slow_gap_ms
            is_slow_gpu = gpu_total_ms is not None and gpu_total_ms > self.slow_gpu_ms
            if is_slow_gap or is_slow_gpu:
                phase_candidates = {k: round(phases.get(k, 0.0), 2) for k in self.PHASE_KEYS}
                if kv_trans_ms > 0.0:
                    phase_candidates["kv_trans_ms"] = round(kv_trans_ms, 2)
                attributed_sum = sum(phases.get(k, 0.0) for k in self.PHASE_KEYS)
                unattributed_ms = round(max(0.0, gap_ms - attributed_sum), 2)
                if is_slow_gpu and (not is_slow_gap or (gpu_total_ms or 0.0) >= gap_ms):
                    dominant_phase = "gpu_ms"
                    dominant_phase_ms = round(gpu_total_ms, 2)
                else:
                    best_phase, best_val = max(phase_candidates.items(), key=lambda kv: kv[1])
                    if unattributed_ms > best_val:
                        dominant_phase = "unattributed_gap_ms"
                        dominant_phase_ms = unattributed_ms
                    else:
                        dominant_phase = best_phase
                        dominant_phase_ms = best_val
                reason = "gap+gpu" if (is_slow_gap and is_slow_gpu) else ("gap" if is_slow_gap else "gpu")
                slow_payload = {
                    "rank": self.rank,
                    "step": self.steps,
                    "reason": reason,
                    "dominant_phase": dominant_phase,
                    "dominant_phase_ms": dominant_phase_ms,
                    "gap_ms": round(gap_ms, 2),
                    "gpu_ms": round(gpu_total_ms, 2) if gpu_total_ms is not None else None,
                    "forward_ms": round(forward_ms, 2) if forward_ms is not None else None,
                    "dspark_ms": round(dspark_ms, 2) if dspark_ms is not None else None,
                    "dp_toks_per_rank": dp_toks,
                    "reqs": int(requests),
                    "kv_trans_hits": int(kv_trans_hits),
                    "kv_trans_ms": round(kv_trans_ms, 2),
                    "skip_decoder": bool(skip_decoder),
                    "radix_free_toks": radix_free_toks,
                    "radix_cached_toks": radix_cached_toks,
                    "radix_evicted_delta": radix_evicted_delta,
                    "coalesce_wait_ms_max": round(coalesce_wait_ms_max, 2),
                    "phases": phase_candidates,
                }
                try:
                    logger.debug("prefill_slow_step %s", _safe_json_dumps(slow_payload))
                except Exception:
                    pass

            self.samples.append(sample)
            if len(self.samples) < self.every:
                return None

            n = len(self.samples)
            dp_samples = [r for r in self.samples if r.get("dp_gathered", True)] or self.samples
            n_dp = len(dp_samples)

            def _mean_opt(key: str) -> Optional[float]:
                vals = [row[key] for row in self.samples if row[key] is not None]
                return round(sum(vals) / len(vals), 2) if vals else None

            report = {
                "rank": self.rank,
                "steps": self.steps,
                "window": n,
                "wall_round_ms": round(sum(r["wall_round_ms"] for r in self.samples) / n, 2),
                "step_period_ms": round(sum(r["step_period_ms"] for r in self.samples) / n, 2),
                "gap_ms": round(sum(r["gap_ms"] for r in self.samples) / n, 2),
                "gap_ms_max": round(max(r["gap_ms"] for r in self.samples), 2),
                "gpu_ms": _mean_opt("gpu_ms"),
                "forward_ms": _mean_opt("forward_ms"),
                "dspark_ms": _mean_opt("dspark_ms"),
                "kv_trans_ms": round(sum(r["kv_trans_ms"] for r in self.samples) / n, 2),
                "kv_trans_hits": int(sum(r["kv_trans_hits"] for r in self.samples)),
                "dp_toks_mean": round(sum(r["dp_toks_mean"] for r in dp_samples) / n_dp, 1),
                "dp_toks_max": round(sum(r["dp_toks_max"] for r in dp_samples) / n_dp, 1),
                "dp_imbalance": round(sum(r["dp_imbalance"] for r in dp_samples) / n_dp, 3),
                "dp_toks_last": dp_samples[-1]["dp_toks"],
                "reqs_mean": round(sum(r["reqs"] for r in self.samples) / n, 2),
                "skip_decoder_pct": round(100.0 * sum(r["skip_decoder"] for r in self.samples) / n, 1),
                "coalesce_deferred": int(sum(r["coalesce_deferred"] for r in self.samples)),
                "coalesce_wait_ms_max": round(max(r["coalesce_wait_ms_max"] for r in self.samples), 2),
                "rematch_hits": int(sum(r["rematch_hits"] for r in self.samples)),
                "rematch_saved_toks": int(sum(r["rematch_saved_toks"] for r in self.samples)),
            }
            l2_rows = [r["l2"] for r in self.samples if r.get("l2") is not None]
            if l2_rows:
                report["l2_spills"] = int(sum(row["l2_spills"] for row in l2_rows))
                report["l2_spills_dropped"] = int(sum(row["l2_spills_dropped"] for row in l2_rows))
                report["l2_restores"] = int(sum(row["l2_restores"] for row in l2_rows))
                report["l2_restored_toks"] = int(sum(row["l2_restored_toks"] for row in l2_rows))
                report["l2_pages_used"] = int(l2_rows[-1]["l2_pages_used"])
                report["l2_waiters"] = int(l2_rows[-1]["l2_waiters"])
                if any(row.get("l2_node_shared", 0) for row in l2_rows):
                    report["l2_node_shared"] = 1
                    report["l2_dedup_skips"] = int(sum(row.get("l2_dedup_skips", 0) for row in l2_rows))
                    report["l2_cross_rank_hits"] = int(sum(row.get("l2_cross_rank_hits", 0) for row in l2_rows))
                    report["l2_shared_spills"] = int(sum(row.get("l2_shared_spills", 0) for row in l2_rows))
                    report["l2_shared_dedup_skips"] = int(sum(row.get("l2_shared_dedup_skips", 0) for row in l2_rows))
                    report["l2_shared_foreign_dedup_skips"] = int(
                        sum(row.get("l2_shared_foreign_dedup_skips", 0) for row in l2_rows)
                    )
                    report["l2_shared_cross_rank_hits"] = int(
                        sum(row.get("l2_shared_cross_rank_hits", 0) for row in l2_rows)
                    )
                    report["l2_shared_evictions"] = int(sum(row.get("l2_shared_evictions", 0) for row in l2_rows))
                    report["l2_shared_pages_used"] = int(l2_rows[-1].get("l2_shared_pages_used", 0))
                    report["l2_shared_pages_capacity"] = int(l2_rows[-1].get("l2_shared_pages_capacity", 0))
            for k in self.PHASE_KEYS:
                report[k] = round(sum(r[k] for r in self.samples) / n, 2)
                report[f"{k}_max"] = round(max(r[k] for r in self.samples), 2)
            logger.info("prefill_timelog %s", _safe_json_dumps(report))
            self.samples.clear()
            return report


class ProcessProfiler:
    def __init__(
        self,
        mode: Literal["torch_profiler", "nvtx"],
        name: Optional[str] = None,
        use_multi_thread: bool = False,
        torch_profiler_with_stack: bool = True,
    ) -> None:
        """
        Process Level Profiler Manager.
        For multi-threading, set `use_multi_thread=True`
        and call `.multi_thread_helper()` regularly in each worker thread.
        """
        self.mode = mode
        self.name = name or "unnamed"
        self.use_multi_thread = use_multi_thread
        self.torch_profiler_with_stack = (
            torch_profiler_with_stack and os.getenv("LIGHTLLM_PROFILER_WITH_STACK", "1") == "1"
        )
        self.torch_profiler_record_shapes = os.getenv("LIGHTLLM_PROFILER_RECORD_SHAPES", "1") == "1"

        self.is_active: bool = False  # Process-level logical state
        self._threadlocal = threading.local()

        # make sure only one active torch.profiler per process
        self._lock = threading.Lock()
        self._process_torch_profiler_active_tid: int | None = None

        if self.mode == "torch_profiler":
            self._trace_dir = os.getenv("LIGHTLLM_TRACE_DIR", "./trace")
            os.makedirs(self._trace_dir, exist_ok=True)
        elif self.mode == "nvtx":
            self._nvtx_toplevel_mark = "LIGHTLLM_PROFILE"
        else:
            raise ValueError("invalid profiler mode")

        self._log_init_info()

    @property
    def _local(self):
        """Lazy initialization of thread-local storage."""
        if not hasattr(self._threadlocal, "initialized"):
            self._threadlocal.initialized = True
            self._threadlocal.is_active = False
            self._threadlocal.profiler_obj = None
            self._threadlocal.nvtx_range_id = None
        return self._threadlocal

    def _log_init_info(self):
        logger.warning("-" * 50)
        logger.warning(
            f"[pid={os.getpid()} tid={_get_thread_id()}] Profiler <{self.name}> initialized with mode: {self.mode}"
        )
        if self.mode == "torch_profiler":
            logger.warning(
                "Profiler support for torch.profiler enabled (--enable_profiling=torch_profiler), "
                "trace files will be saved to %s (change it with LIGHTLLM_TRACE_DIR env var)",
                self._trace_dir,
            )
        elif self.mode == "nvtx":
            logger.warning(
                "Profiler support for NVTX enabled (--enable_profiling=nvtx), toplevel NVTX mark is '%s'\n"
                "you can use it with external profiling tools like NVIDIA Nsight Systems.",
                self._nvtx_toplevel_mark,
            )
            logger.warning(
                "e.g. nsys profile --capture-range=nvtx --nvtx-capture=%s --trace=cuda,nvtx "
                "-e NSYS_NVTX_PROFILER_REGISTER_ONLY=0 [other nsys options] "
                "python -m lightllm.server.api_server --enable_profiling=nvtx [other lightllm options]",
                self._nvtx_toplevel_mark,
            )
        logger.warning("Use /profiler_start and /profiler_stop HTTP GET APIs to start/stop profiling")
        logger.warning("DO NOT enable this feature in production environment")
        logger.warning("-" * 50)

    def _torch_profiler_start(self) -> None:
        with self._lock:
            if self._process_torch_profiler_active_tid is not None:
                return
            self._process_torch_profiler_active_tid = _get_thread_id()

        torch.cuda.synchronize()
        worker_name = f"{self.name}_tid{_get_thread_id()}" if self.use_multi_thread else self.name

        trace_handler = torch.profiler.tensorboard_trace_handler(
            self._trace_dir,
            worker_name=worker_name,
            use_gzip=True,
        )

        p = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=None,
            with_stack=self.torch_profiler_with_stack,
            record_shapes=self.torch_profiler_record_shapes,
            on_trace_ready=trace_handler,
        )

        self._local.profiler_obj = p
        p.start()
        torch.cuda.synchronize()

    def _nvtx_start(self) -> None:
        torch.cuda.synchronize()
        self._local.nvtx_range_id = torch.cuda.nvtx.range_start(self._nvtx_toplevel_mark)
        torch.cuda.synchronize()

    def _thread_start(self) -> None:
        if self._local.is_active:
            return

        try:
            logger.info(f"[{self.name} @ tid={_get_thread_id()}] Start Profiler.")
            if self.mode == "torch_profiler":
                self._torch_profiler_start()
            elif self.mode == "nvtx":
                self._nvtx_start()

            self._local.is_active = True
        except Exception as e:
            logger.error(
                f"[{self.name} @ tid={_get_thread_id()}] Failed to start profiler in thread {_get_thread_id()}: {e}"
            )
            traceback.print_exc()
            # Reset state on failure to prevent infinite retry loops
            self._local.is_active = False

    def _torch_profiler_stop(self) -> None:
        if self._process_torch_profiler_active_tid != _get_thread_id():
            return

        torch.cuda.synchronize()
        logger.info(f"[{self.name} @ tid={_get_thread_id()}] Saving trace (blocking)...")
        try:
            if self._local.profiler_obj:
                self._local.profiler_obj.stop()
        except Exception as e:
            logger.error(f"[{self.name} @ tid={_get_thread_id()}] Error stopping torch profiler: {e}")
        finally:
            self._local.profiler_obj = None  # Explicitly release reference to allow GC
            self._process_torch_profiler_active_tid = None

        torch.cuda.synchronize()

    def _nvtx_stop(self) -> None:
        torch.cuda.synchronize()
        if self._local.nvtx_range_id is not None:
            torch.cuda.nvtx.range_end(self._local.nvtx_range_id)
            self._local.nvtx_range_id = None
        torch.cuda.synchronize()

    def _thread_stop(self) -> None:
        if not self._local.is_active:
            return

        try:
            if self.mode == "torch_profiler":
                self._torch_profiler_stop()
            elif self.mode == "nvtx":
                self._nvtx_stop()
            logger.info(f"[{self.name} @ tid={_get_thread_id()}] Profiler stopped.")
        except Exception as e:
            logger.error(f"[{self.name} @ tid={_get_thread_id()}] Failed to stop profiler: {e}")
        finally:
            # Mark inactive regardless of success to avoid repeated errors
            self._local.is_active = False

    def start(self) -> None:
        self.is_active = True
        if not self.use_multi_thread:
            self._thread_start()

    def stop(self) -> None:
        self.is_active = False
        if not self.use_multi_thread:
            self._thread_stop()

    def multi_thread_helper(self) -> None:
        """
        **only for multi-threading use cases**
        Worker polling method. Must be called within the inference loop.
        """
        if not self.use_multi_thread:
            return

        # Catch-all to prevent profiler errors from crashing inference logic
        try:
            local_active = self._local.is_active

            if self.is_active and not local_active:
                self._thread_start()
            elif not self.is_active and local_active:
                self._thread_stop()
        except Exception:
            pass

    def phase(self, name: str):
        if self.is_active and self.mode == "torch_profiler":
            return torch.profiler.record_function(name)
        return nullcontext()

    def cmd(self, cmd_obj: ProfilerCmd) -> None:
        if cmd_obj.cmd == "start":
            self.start()
        elif cmd_obj.cmd == "stop":
            self.stop()
        else:
            raise ValueError(f"Invalid profiler cmd: {cmd_obj.cmd}")
