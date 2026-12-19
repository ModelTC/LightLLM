from __future__ import annotations

import bisect
import math
import os
from collections import deque
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sortedcontainers import SortedList
import torch
import torch.distributed as dist

from lightllm.distributed.communication_op import dist_group_manager
from lightllm.server.router.model_infer.mtp_speculative.planner.base import (
    BaseMtpPlanner,
    SpecDecodePlan,
    _InferCostMsTable,
)
from lightllm.server.router.model_infer.mtp_speculative.proposers.proposal_type import DSparkSpecProposal

if TYPE_CHECKING:
    from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend


class _SlidingMedianEstimator:
    """Rolling median over a fixed-size window (ported from DeepInfer's SamplerRuntimeEstimator)."""

    def __init__(self, window_size: int = 9, min_samples: int = 5) -> None:
        self._window_size = int(window_size)
        self._min_samples = int(min_samples)
        self._samples: deque[float] = deque(maxlen=self._window_size)
        self._sorted = SortedList()

    def update(self, value_ms: float) -> None:
        value = float(value_ms)
        if len(self._samples) == self._window_size:
            old = self._samples.popleft()
            self._sorted.remove(old)
        self._samples.append(value)
        self._sorted.add(value)

    def get(self) -> Optional[float]:
        size = len(self._sorted)
        if size < self._min_samples:
            return None
        mid = size // 2
        if size % 2 == 0:
            return 0.5 * (float(self._sorted[mid - 1]) + float(self._sorted[mid]))
        return float(self._sorted[mid])


class _ForwardSlopeEstimator:
    """Two-level rolling median estimating per-token forward latency slope above the seq_len=2 baseline.

    Ported from DeepInfer's ``ForwardRuntimeEstimator`` (``csrc/engine/mtp_varlen.hpp``):
    tracks ``(actual_forward_ms - baseline_ms) / graph_size`` over recent steps,
    computes the per-graph-bucket median (for buckets with at least ``min_samples``
    observations), and takes the median across those bucket medians.
    """

    def __init__(self, window_size: int = 512, min_samples: int = 10) -> None:
        self._window_size = int(window_size)
        self._min_samples = int(min_samples)
        self._window: deque[Tuple[int, float]] = deque()
        self._samples_by_graph: Dict[int, SortedList] = {}
        self._graph_medians = SortedList()

    @staticmethod
    def _median(sorted_values: SortedList) -> float:
        size = len(sorted_values)
        mid = size // 2
        if size % 2 == 0:
            return 0.5 * (float(sorted_values[mid - 1]) + float(sorted_values[mid]))
        return float(sorted_values[mid])

    def _update_graph(self, graph_size: int, value: float, insert: bool) -> None:
        samples = self._samples_by_graph.get(graph_size)
        if samples is None:
            if not insert:
                return
            samples = SortedList()
            self._samples_by_graph[graph_size] = samples
        if len(samples) >= self._min_samples:
            self._graph_medians.remove(self._median(samples))
        if insert:
            samples.add(value)
        else:
            samples.remove(value)
        if len(samples) >= self._min_samples:
            self._graph_medians.add(self._median(samples))
        elif len(samples) == 0:
            self._samples_by_graph.pop(graph_size, None)

    def update(self, graph_size: int, normalized_residual_ms: float) -> None:
        graph_size = int(graph_size)
        value = float(normalized_residual_ms)
        if len(self._window) == self._window_size:
            old_graph, old_value = self._window.popleft()
            self._update_graph(old_graph, old_value, insert=False)
        self._window.append((graph_size, value))
        self._update_graph(graph_size, value, insert=True)

    def get(self) -> float:
        if not self._graph_medians:
            return 0.0
        return self._median(self._graph_medians)


class _ForwardAffineEstimator:
    """Robust online affine estimator for residual target latency above the seq_len=2 baseline.

    Fits ``target_ms(B) - C_2(B) ~= A_0 + s * B`` with ``A_0 >= 0, s >= 0`` on matched
    replay buckets ``B``. Uses per-bucket rolling medians to reject single-step spikes and a
    Theil-Sen median-of-pairwise-slopes fit when buckets span at least ``min_bucket_span``.
    With a single bucket (or narrow span), attributes the residual to ``A_0`` (``s = 0.0``)
    so fixed context-length overhead never inflates the marginal per-row slope.
    """

    def __init__(self, window_size: int = 512, min_samples: int = 10, min_bucket_span: int = 16) -> None:
        self._window_size = int(window_size)
        self._min_samples = int(min_samples)
        self._min_bucket_span = int(min_bucket_span)
        self._window: deque[Tuple[int, float]] = deque()
        self._samples_by_graph: Dict[int, SortedList] = {}
        self._cached_params: Optional[Tuple[float, float]] = None

    @staticmethod
    def _median(sorted_values: SortedList) -> float:
        size = len(sorted_values)
        mid = size // 2
        if size % 2 == 0:
            return 0.5 * (float(sorted_values[mid - 1]) + float(sorted_values[mid]))
        return float(sorted_values[mid])

    def _update_graph(self, graph_size: int, value: float, insert: bool) -> None:
        samples = self._samples_by_graph.get(graph_size)
        if samples is None:
            if not insert:
                return
            samples = SortedList()
            self._samples_by_graph[graph_size] = samples
        if insert:
            samples.add(value)
        else:
            samples.remove(value)
            if len(samples) == 0:
                self._samples_by_graph.pop(graph_size, None)

    def update(self, graph_size: int, residual_ms: float) -> None:
        graph_size = int(graph_size)
        value = float(residual_ms)
        if len(self._window) == self._window_size:
            old_graph, old_value = self._window.popleft()
            self._update_graph(old_graph, old_value, insert=False)
        self._window.append((graph_size, value))
        self._update_graph(graph_size, value, insert=True)
        self._cached_params = None

    def get(self) -> Tuple[float, float]:
        if self._cached_params is not None:
            return self._cached_params
        points = [
            (graph_size, self._median(samples))
            for graph_size, samples in sorted(self._samples_by_graph.items())
            if len(samples) >= self._min_samples
        ]
        if not points:
            self._cached_params = (0.0, 0.0)
            return self._cached_params
        if len(points) == 1:
            self._cached_params = (max(0.0, float(points[0][1])), 0.0)
            return self._cached_params

        slopes: List[float] = []
        for i in range(len(points)):
            b_i, m_i = points[i]
            for j in range(i + 1, len(points)):
                b_j, m_j = points[j]
                if b_j - b_i >= self._min_bucket_span:
                    slopes.append((m_j - m_i) / float(b_j - b_i))

        if not slopes:
            a0 = max(0.0, float(np.median([m for _, m in points])))
            self._cached_params = (a0, 0.0)
            return self._cached_params

        slope = max(0.0, float(np.median(slopes)))
        raw_a0 = float(np.median([m - slope * b for b, m in points]))
        if raw_a0 < 0.0:
            a0 = 0.0
            ratios = [m / float(b) for b, m in points if b > 0]
            slope = max(0.0, float(np.median(ratios))) if ratios else 0.0
        else:
            a0 = raw_a0
        self._cached_params = (a0, slope)
        return self._cached_params

    def get_bucket_residual(self, graph_size: int) -> Optional[float]:
        """Return piecewise-linear rolling-median residual_ms at graph_size (captures non-linear HW knees)."""
        points = [
            (b, self._median(samples))
            for b, samples in sorted(self._samples_by_graph.items())
            if len(samples) >= self._min_samples
        ]
        if not points:
            return None
        b_target = int(graph_size)
        for b, m in points:
            if b == b_target:
                return float(m)
        if b_target < points[0][0]:
            # Extrapolate down gently using affine fit or first bucket scaled
            a0, slope = self.get()
            if a0 > 0.0 or slope > 0.0:
                return max(0.0, a0 + slope * b_target)
            return float(points[0][1])
        if b_target > points[-1][0]:
            if len(points) >= 2:
                b0, m0 = points[-2]
                b1, m1 = points[-1]
                local_slope = max(0.0, (m1 - m0) / max(1, b1 - b0))
                return float(m1) + local_slope * (b_target - b1)
            return float(points[-1][1])
        for i in range(len(points) - 1):
            b0, m0 = points[i]
            b1, m1 = points[i + 1]
            if b0 < b_target < b1:
                t = float(b_target - b0) / float(b1 - b0)
                return float(m0) * (1.0 - t) + float(m1) * t
        return None


def _select_best_throughput_index(expected: Sequence[float], times: Sequence[float]) -> int:
    best_throughput = 0.0
    best_idx = 0
    for idx, (benefit, cost) in enumerate(zip(expected, times)):
        if cost <= 0.0 or not np.isfinite(cost):
            continue
        throughput = benefit / max(cost, 1e-6)
        if throughput > best_throughput:
            best_throughput = throughput
            best_idx = idx
    return best_idx


class DSparkPlanner(BaseMtpPlanner):
    """DSpark's confidence-based verify-capacity planner with DP synchronization.

    DSpark always drafts a complete block. Confidence from one proposal selects
    the target verify capacity two iterations later. When DP > 1, ranks
    synchronize the verify capacity ``Q`` over the CPU Gloo control group
    (``simple`` upper-median or ``complex`` global SUM(expected)/MAX(time),
    matching DeepInfer's ``MTPVarlen``) so no rank drops high-confidence draft
    tokens while still waiting on slower peer ranks.
    """

    def __init__(self, backend: ModeBackend) -> None:
        self.backend = backend
        self.max_draft_step = int(backend.max_draft_step)
        self.block_size = int(backend.draft_models[0].block_size)
        self.target_infer_costs = _InferCostMsTable()
        self.draft_infer_costs = _InferCostMsTable()
        self.kv_commit_infer_costs = _InferCostMsTable()
        self._register_cuda_graph_costs()
        # Each entry stores (recorded_req_num, sorted_descending_survival_scores_1d).
        self._pending_survival_scores: deque[Tuple[int, np.ndarray]] = deque(maxlen=2)
        self._latest_survival_scores: Optional[Tuple[int, np.ndarray]] = None
        # Keep backward-compatible attribute for any tests inspecting it.
        self._pending_verify_batch_sizes: deque[int] = deque(maxlen=2)

        raw_sync_algo = os.getenv("LIGHTLLM_DSPARK_DP_SYNC_ALGO", "").strip().lower()
        if raw_sync_algo in ("simple", "complex", "disable"):
            self.dp_sync_algorithm = raw_sync_algo
        else:
            # Opt-in: live H200 A/B showed DP-synced complex Q over-prunes verify width (-13% MTP).
            self.dp_sync_algorithm = "disable"

        self.enable_adaptive_cost = os.getenv("LIGHTLLM_DSPARK_ADAPTIVE_COST", "0") == "1"
        self.enable_affine_cost = os.getenv("LIGHTLLM_DSPARK_AFFINE_COST", "0") == "1"
        self.enable_dp_max_free_fill = os.getenv("LIGHTLLM_DSPARK_DP_MAX_FREE_FILL", "0") == "1"
        raw_min_surv = os.getenv("LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB", "0.0").strip()
        try:
            self.min_survival_prob = float(raw_min_surv) if raw_min_surv else 0.0
        except ValueError as exc:
            raise ValueError(f"LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB must be a float in [0.0, 1.0), got {raw_min_surv!r}") from exc
        if not (0.0 <= self.min_survival_prob < 1.0) or not math.isfinite(self.min_survival_prob):
            raise ValueError(f"LIGHTLLM_DSPARK_MIN_SURVIVAL_PROB must be in [0.0, 1.0), got {raw_min_surv!r}")

        self.enable_bucket_cost = os.getenv("LIGHTLLM_DSPARK_BUCKET_COST", "0") == "1"
        self.adaptive_min_surv_cfg: Optional[Tuple[float, int, float, int]] = None
        raw_adapt_surv = os.getenv("LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV", "").strip()
        if raw_adapt_surv:
            parts = raw_adapt_surv.split(":")
            if len(parts) != 4:
                raise ValueError(
                    f"LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV must be p_lo:r_lo:p_hi:r_hi, got {raw_adapt_surv!r}"
                )
            p_lo, r_lo, p_hi, r_hi = float(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])
            if not (0.0 <= p_lo < 1.0 and 0.0 <= p_hi < 1.0 and r_hi >= r_lo >= 0):
                raise ValueError(f"Invalid LIGHTLLM_DSPARK_ADAPTIVE_MIN_SURV: {raw_adapt_surv!r}")
            self.adaptive_min_surv_cfg = (p_lo, r_lo, p_hi, r_hi)

        raw_min_span = os.getenv("LIGHTLLM_DSPARK_MIN_BUCKET_SPAN", "16").strip()
        try:
            self.affine_min_bucket_span = int(raw_min_span) if raw_min_span else 16
        except ValueError as exc:
            raise ValueError(f"LIGHTLLM_DSPARK_MIN_BUCKET_SPAN must be an integer >= 1, got {raw_min_span!r}") from exc
        if self.affine_min_bucket_span < 1:
            raise ValueError(f"LIGHTLLM_DSPARK_MIN_BUCKET_SPAN must be >= 1, got {raw_min_span!r}")

        self._forward_slope_estimator = _ForwardSlopeEstimator()
        self._forward_affine_estimator = _ForwardAffineEstimator(min_bucket_span=self.affine_min_bucket_span)
        self._overhead_by_req_num: Dict[int, _SlidingMedianEstimator] = {}
        self._overhead_fallback = _SlidingMedianEstimator()
        self._dp_sync_collective = None
        self._validate_dp_sync_config()

    def _validate_dp_sync_config(self) -> None:
        """Ensure all DP ranks agree on planner sync / free-fill / target-queue flags to prevent collective mismatch."""
        group = self._get_dp_control_group()
        if group is None or not dist.is_initialized() or not isinstance(group, dist.ProcessGroup):
            return
        algo_code = {"disable": 0, "simple": 1, "complex": 2}.get(self.dp_sync_algorithm, 0)
        free_fill_flag = 1 if self.enable_dp_max_free_fill else 0
        queue_flag = (
            1
            if (
                bool(getattr(self.backend, "queue_dspark_target", False))
                or os.getenv("LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET") == "1"
            )
            else 0
        )
        mode_code = (algo_code * 2 + free_fill_flag) * 2 + queue_flag
        bounds = torch.tensor([-mode_code, mode_code], dtype=torch.int32, device="cpu")
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=group)
        if int(-bounds[0].item()) != int(bounds[1].item()):
            raise ValueError(
                "Inconsistent DSpark DP planner flags across ranks "
                f"(dp_sync_algorithm={self.dp_sync_algorithm!r}, "
                f"enable_dp_max_free_fill={self.enable_dp_max_free_fill}, "
                f"queue_dspark_target={bool(queue_flag)}); "
                "all DP ranks must use identical LIGHTLLM_DSPARK_DP_SYNC_ALGO, "
                "LIGHTLLM_DSPARK_DP_MAX_FREE_FILL, and LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET settings."
            )

    @property
    def needs_runtime_timing(self) -> bool:
        return bool(
            getattr(self, "enable_adaptive_cost", False)
            or getattr(self, "enable_affine_cost", False)
            or getattr(self, "enable_bucket_cost", False)
        )

    def _resolve_dp_size(self) -> int:
        dp_size = getattr(self.backend, "dp_size", None)
        if dp_size is not None:
            return int(dp_size)
        args = getattr(self.backend, "args", None)
        if args is not None and hasattr(args, "dp"):
            return int(args.dp)
        return 1

    def _get_dp_control_group(self):
        group = getattr(self.backend, "dp_control_group", None)
        if group is not None:
            return group
        return dist_group_manager.dp_control_group

    def _get_dp_sync_target(self):
        coll = getattr(self, "_dp_sync_collective", None)
        if coll is not None:
            return coll
        return self._get_dp_control_group()

    def _should_dp_sync(self) -> bool:
        return (
            self.dp_sync_algorithm != "disable"
            and self._get_dp_sync_target() is not None
            and len(self.target_infer_costs.infer_cost_ms_table) > 0
        )

    def _should_dp_max_free_fill(self) -> bool:
        return (
            bool(getattr(self, "enable_dp_max_free_fill", False))
            and self.dp_sync_algorithm == "disable"
            and self._get_dp_sync_target() is not None
        )

    def _snap_to_graph_bucket(self, batch_size: int) -> int:
        batch_size = int(batch_size)
        table = self.target_infer_costs.infer_cost_ms_table
        if len(table) > 0:
            max_graph = int(table.peekitem(-1)[0])
            if batch_size <= max_graph:
                idx = table.bisect_left(batch_size)
                return int(table.peekitem(idx)[0])
        return batch_size

    def _get_max_graph_batch_size(self) -> Optional[int]:
        target_graph = getattr(getattr(self.backend, "model", None), "graph", None)
        if target_graph is None or len(self.target_infer_costs.infer_cost_ms_table) == 0:
            return None
        return int(self.target_infer_costs.infer_cost_ms_table.peekitem(-1)[0])

    def _get_overhead_ms(self, req_num: int) -> float:
        if not self.needs_runtime_timing:
            return 0.0
        key = max(1, int(req_num))
        est = self._overhead_by_req_num.get(key)
        value = est.get() if est is not None else None
        if value is None:
            value = self._overhead_fallback.get()
        return max(0.0, value) if value is not None else 0.0

    def _get_forward_slope_ms(self) -> float:
        if not self.enable_adaptive_cost:
            return 0.0
        return max(0.0, self._forward_slope_estimator.get())

    def _estimate_target_cost_ms(self, batch_size: int) -> float:
        batch_size = int(batch_size)
        baseline_ms = self.target_infer_costs.estimate(batch_size)
        if getattr(self, "enable_bucket_cost", False):
            graph_size = self._snap_to_graph_bucket(batch_size)
            bucket_res = self._forward_affine_estimator.get_bucket_residual(graph_size)
            if bucket_res is not None:
                return max(0.1, baseline_ms + bucket_res)
        if getattr(self, "enable_affine_cost", False):
            a0, slope_ms = self._forward_affine_estimator.get()
            if a0 <= 0.0 and slope_ms <= 0.0:
                return baseline_ms
            graph_size = self._snap_to_graph_bucket(batch_size)
            return baseline_ms + a0 + slope_ms * graph_size
        slope_ms = self._get_forward_slope_ms()
        if slope_ms <= 0.0:
            return baseline_ms
        # Snap to the graph bucket that actually executes this batch_size.
        graph_size = self._snap_to_graph_bucket(batch_size)
        return baseline_ms + slope_ms * graph_size

    def _estimate_round_cost_ms(self, req_num: int, verify_batch_size: int) -> float:
        return (
            self._estimate_target_cost_ms(verify_batch_size)
            + self._get_draft_cost_ms(
                req_num=req_num,
                verify_batch_size=verify_batch_size,
                draft_step=self.max_draft_step,
            )
            + self._get_overhead_ms(req_num)
        )

    def update_runtime(
        self,
        *,
        req_num: int,
        verify_batch_size: int,
        target_ms: float,
        overhead_ms: Optional[float] = None,
        replay_bucket: Optional[int] = None,
        live_rows: Optional[int] = None,
        planned_q: Optional[int] = None,
        used_cudagraph: bool = True,
    ) -> None:
        """Update rolling-median runtime latency and fixed step overhead estimators."""
        del live_rows, planned_q
        effective_rows = int(replay_bucket) if (replay_bucket is not None and replay_bucket > 0) else int(verify_batch_size)
        if not self.needs_runtime_timing or effective_rows <= 0:
            return
        table = self.target_infer_costs.infer_cost_ms_table
        if used_cudagraph and len(table) > 0:
            max_graph = int(table.peekitem(-1)[0])
            graph_size: Optional[int] = None
            baseline_ms = 0.0
            if replay_bucket is not None:
                # Explicit replay_bucket must match a recorded graph bucket directly;
                # never misattribute an unmatched bucket to a larger bucket's baseline.
                if effective_rows in table:
                    graph_size = effective_rows
                    baseline_ms = float(table[effective_rows])
            elif effective_rows <= max_graph:
                idx = table.bisect_left(effective_rows)
                raw_graph_size, raw_baseline_ms = table.peekitem(idx)
                graph_size = int(raw_graph_size)
                baseline_ms = float(raw_baseline_ms)
            # Ignore tiny batches (e.g. C=1 prompts) and non-finite timings.
            if graph_size is not None and graph_size >= 16 and math.isfinite(target_ms) and target_ms > 0.0:
                residual_ms = float(target_ms) - baseline_ms
                if getattr(self, "enable_affine_cost", False) or getattr(self, "enable_bucket_cost", False):
                    self._forward_affine_estimator.update(graph_size, residual_ms)
                if getattr(self, "enable_adaptive_cost", False):
                    self._forward_slope_estimator.update(graph_size, residual_ms / graph_size)
        if overhead_ms is not None and math.isfinite(overhead_ms) and overhead_ms >= 0.0 and req_num > 0:
            key = max(1, int(req_num))
            est = self._overhead_by_req_num.get(key)
            if est is None:
                est = _SlidingMedianEstimator()
                self._overhead_by_req_num[key] = est
            est.update(float(overhead_ms))
            self._overhead_fallback.update(float(overhead_ms))

    def plan(self, decode_reqs: List, origin_batch_size: int) -> SpecDecodePlan:
        """Plan the verify capacity for the current decode step (2-step delayed confidence)."""
        req_num = len(decode_reqs)
        delayed_scores = self._pop_delayed_survival_scores()
        return self._build_plan(
            req_num=req_num,
            origin_batch_size=origin_batch_size,
            delayed_scores=delayed_scores,
        )

    def plan_next_queued(self, decode_reqs: List, origin_batch_size: int) -> SpecDecodePlan:
        """Plan verify capacity for the next queued target step ``t + 1``.

        When called at the start of round ``t`` (after round ``t - 1``'s
        ``update_planner_statics`` has completed), ``self._latest_survival_scores``
        holds confidence from step ``t - 1`` — exactly two steps prior to
        the queued target step ``t + 1``, matching DeepInfer's ZOS schedule.
        """
        req_num = len(decode_reqs)
        return self._build_plan(
            req_num=req_num,
            origin_batch_size=origin_batch_size,
            delayed_scores=self._latest_survival_scores,
        )

    def _build_plan(
        self,
        *,
        req_num: int,
        origin_batch_size: int,
        delayed_scores: Optional[Tuple[int, np.ndarray]],
    ) -> SpecDecodePlan:
        if req_num <= 0:
            # Clear stale confidence state when this rank becomes idle so the
            # next arriving request starts cleanly without inheriting a prior request.
            self._latest_survival_scores = None
            self._pending_survival_scores.clear()
            self._pending_verify_batch_sizes.clear()
            delayed_scores = None
        full_batch_size = int(origin_batch_size)
        if self._should_dp_sync():
            dynamic_batch_size = self._plan_dp_synced_batch_size(
                req_num=req_num,
                origin_batch_size=full_batch_size,
                delayed_scores=delayed_scores,
            )
        elif delayed_scores is not None and req_num > 0:
            recorded_req_num, sorted_scores = delayed_scores
            predicted = self._select_dynamic_batch_size_from_sorted_scores(
                req_num=req_num,
                max_batch_size=full_batch_size,
                sorted_survival_scores=sorted_scores,
                recorded_req_num=recorded_req_num,
            )
            dynamic_batch_size = min(max(int(predicted), req_num), full_batch_size)
        else:
            # Cold start (before 2 confidence observations): keep full width,
            # but avoid falling off the CUDA graph cliff when req_num fits in graph.
            dynamic_batch_size = full_batch_size
            max_graph = self._get_max_graph_batch_size()
            if max_graph is not None and req_num > 0 and req_num <= max_graph < dynamic_batch_size:
                dynamic_batch_size = max_graph

        if self._should_dp_max_free_fill():
            local_bucket = self._snap_to_graph_bucket(dynamic_batch_size) if req_num > 0 else 0
            q_max = self._dp_sync_max_free_fill(
                group=self._get_dp_sync_target(),
                local_bucket=local_bucket,
            )
            if req_num > 0 and q_max > dynamic_batch_size:
                fill_cap = full_batch_size
                if delayed_scores is not None:
                    fill_cap = self._apply_min_survival_prob_cap(
                        req_num=req_num,
                        max_batch_size=fill_cap,
                        sorted_survival_scores=delayed_scores[1],
                        recorded_req_num=delayed_scores[0],
                    )
                max_graph = self._get_max_graph_batch_size()
                if max_graph is not None and req_num <= max_graph < fill_cap:
                    fill_cap = max_graph
                dynamic_batch_size = min(max(int(q_max), int(dynamic_batch_size), req_num), fill_cap)

        return SpecDecodePlan(
            origin_batch_size=full_batch_size,
            dynamic_batch_size=dynamic_batch_size,
            draft_step=self.max_draft_step,
            pre_draft_step=self.max_draft_step,
        )

    def _expected_extra_tokens(
        self,
        *,
        selected_draft_count: int,
        req_num: int,
        delayed_scores: Optional[Tuple[int, np.ndarray]],
        prefix_sums: Optional[np.ndarray],
    ) -> float:
        if selected_draft_count <= 0 or req_num <= 0:
            return 0.0
        if delayed_scores is None or prefix_sums is None:
            # Cold start with active draft tokens: assume optimistic 1.0 survival (DeepInfer convention).
            return float(selected_draft_count)
        recorded_req_num, sorted_scores = delayed_scores
        total_recorded = int(sorted_scores.shape[0])
        if total_recorded == 0:
            return 0.0
        if recorded_req_num <= 0 or recorded_req_num == req_num:
            return float(prefix_sums[min(selected_draft_count, total_recorded)])
        if req_num > recorded_req_num:
            # Newly admitted requests have no proposal yet (0 expected extra accepts).
            return float(prefix_sums[min(selected_draft_count, total_recorded)])
        # Fewer active requests than recorded: scale quantile proportionally.
        scale = float(req_num) / float(recorded_req_num)
        mapped_k = min(int(round(selected_draft_count / scale)), total_recorded)
        return float(prefix_sums[mapped_k]) * scale

    def _plan_dp_synced_batch_size(
        self,
        *,
        req_num: int,
        origin_batch_size: int,
        delayed_scores: Optional[Tuple[int, np.ndarray]],
    ) -> int:
        """Synchronize verify capacity Q across DP ranks on the CPU Gloo control group."""
        curve: List[int] = [int(k) for k in self.target_infer_costs.infer_cost_ms_table.keys()]
        curve_len = len(curve)
        assert curve_len > 0

        prefix_sums: Optional[np.ndarray] = None
        if delayed_scores is not None and delayed_scores[1].size > 0:
            prefix_sums = np.concatenate(([0.0], np.cumsum(delayed_scores[1], dtype=np.float64)))

        expected = [0.0] * curve_len
        times = [float("inf")] * curve_len

        if req_num <= 0:
            # Empty rank contributes 0 expected tokens and pads to the smallest bucket.
            empty_cost = self._estimate_round_cost_ms(req_num=0, verify_batch_size=curve[0])
            for i in range(curve_len):
                expected[i] = 0.0
                times[i] = empty_cost
            local_best_q = curve[0]
        else:
            local_max_q = int(origin_batch_size)
            if delayed_scores is not None:
                local_max_q = self._apply_min_survival_prob_cap(
                    req_num=req_num,
                    max_batch_size=local_max_q,
                    sorted_survival_scores=delayed_scores[1],
                    recorded_req_num=delayed_scores[0],
                )
            for i, target_q in enumerate(curve):
                if target_q < req_num:
                    continue
                capped_q = min(target_q, local_max_q)
                selected_draft_count = capped_q - req_num
                extra = self._expected_extra_tokens(
                    selected_draft_count=selected_draft_count,
                    req_num=req_num,
                    delayed_scores=delayed_scores,
                    prefix_sums=prefix_sums,
                )
                expected[i] = float(req_num) + extra
                times[i] = self._estimate_round_cost_ms(req_num=req_num, verify_batch_size=capped_q)

            if req_num > curve[-1]:
                local_best_q = req_num
            else:
                local_best_q = curve[_select_best_throughput_index(expected, times)]

        group = self._get_dp_sync_target()
        if self.dp_sync_algorithm == "simple":
            target_q = self._dp_sync_simple(
                group=group,
                curve=curve,
                local_best_q=local_best_q,
                req_num=req_num,
            )
        else:
            target_q = self._dp_sync_complex(
                group=group,
                curve=curve,
                local_best_q=local_best_q,
                req_num=req_num,
                expected=expected,
                times=times,
            )

        if req_num <= 0:
            return 0
        return min(max(int(target_q), req_num), int(local_max_q))

    @staticmethod
    def _dp_sync_max_free_fill(*, group, local_bucket: int) -> int:
        """Return Q_max = max_r bucket(q_r) across DP ranks so lighter ranks fill spare capacity."""
        if group is None:
            return int(local_bucket)
        if hasattr(group, "all_reduce_int64"):
            res = group.all_reduce_int64([int(local_bucket)], op="max")
            return int(res[0])
        q_max = torch.tensor([int(local_bucket)], dtype=torch.int32, device="cpu")
        dist.all_reduce(q_max, op=dist.ReduceOp.MAX, group=group)
        return int(q_max[0].item())

    @staticmethod
    def _dp_sync_simple(
        *,
        group,
        curve: List[int],
        local_best_q: int,
        req_num: int,
    ) -> int:
        """Upper median of rank-local optimal Q, floored by max(req_num) and rounded up to a graph bucket."""
        if hasattr(group, "all_gather_int64"):
            gathered_np = group.all_gather_int64([int(local_best_q), int(req_num)])
            choices = sorted(int(gathered_np[r, 0]) for r in range(group.world_size))
            max_num_seqs = max(int(gathered_np[r, 1]) for r in range(group.world_size))
        else:
            world_size = dist.get_world_size(group=group)
            local_pair = torch.tensor([int(local_best_q), int(req_num)], dtype=torch.int32, device="cpu")
            gathered = [torch.empty(2, dtype=torch.int32, device="cpu") for _ in range(world_size)]
            dist.all_gather(gathered, local_pair, group=group)

            choices = sorted(int(entry[0].item()) for entry in gathered)
            max_num_seqs = max(int(entry[1].item()) for entry in gathered)
        upper_median = choices[len(choices) // 2]
        minimum_q = max(upper_median, max_num_seqs)

        idx = bisect.bisect_left(curve, minimum_q)
        if idx < len(curve):
            return curve[idx]
        return minimum_q

    @staticmethod
    def _dp_sync_complex(
        *,
        group,
        curve: List[int],
        local_best_q: int,
        req_num: int,
        expected: List[float],
        times: List[float],
    ) -> int:
        """Global SUM(expected) / MAX(time) optimization across [min_q, max_q] graph buckets."""
        if hasattr(group, "all_reduce_float64"):
            bounds_np = group.all_reduce_float64(
                [-float(local_best_q), float(local_best_q), float(req_num)],
                op="max",
            )
            min_best_q = int(round(-float(bounds_np[0])))
            max_q = int(round(float(bounds_np[1])))
            max_num_seqs = int(round(float(bounds_np[2])))
            min_q = max(min_best_q, max_num_seqs)

            first = bisect.bisect_left(curve, min_q)
            last = bisect.bisect_right(curve, max_q)
            if first >= last:
                return max(max_q, min_q)
            if last - first == 1:
                return curve[first]

            max_chunk = max(1, int(getattr(group, "max_elems", last - first)))
            exp_list: List[float] = []
            time_list: List[float] = []
            for start in range(first, last, max_chunk):
                end = min(last, start + max_chunk)
                exp_list.extend(group.all_reduce_float64(expected[start:end], op="sum").tolist())
                time_list.extend(group.all_reduce_float64(times[start:end], op="max").tolist())
            best_offset = _select_best_throughput_index(exp_list, time_list)
            return curve[first + best_offset]

        bounds = torch.tensor(
            [-float(local_best_q), float(local_best_q), float(req_num)],
            dtype=torch.float64,
            device="cpu",
        )
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=group)
        min_best_q = int(round(-float(bounds[0].item())))
        max_q = int(round(float(bounds[1].item())))
        max_num_seqs = int(round(float(bounds[2].item())))
        min_q = max(min_best_q, max_num_seqs)

        first = bisect.bisect_left(curve, min_q)
        last = bisect.bisect_right(curve, max_q)
        if first >= last:
            return max(max_q, min_q)
        if last - first == 1:
            return curve[first]

        exp_slice = torch.tensor(expected[first:last], dtype=torch.float64, device="cpu")
        time_slice = torch.tensor(times[first:last], dtype=torch.float64, device="cpu")
        dist.all_reduce(exp_slice, op=dist.ReduceOp.SUM, group=group)
        dist.all_reduce(time_slice, op=dist.ReduceOp.MAX, group=group)

        best_offset = _select_best_throughput_index(exp_slice.tolist(), time_slice.tolist())
        return curve[first + best_offset]

    def update_statics(
        self,
        plan: SpecDecodePlan,
        proposal: DSparkSpecProposal,
        req_num: int,
        accept_lengths,
    ) -> None:
        if proposal.schedule_scores_cpu is not None:
            self._update_confidence_probs(
                confidence_probs=proposal.schedule_scores_cpu,
                req_num=req_num,
            )

    def _get_draft_cost_ms(self, req_num: int, verify_batch_size: int, draft_step: int) -> float:
        """Return the cost of committing verify rows and generating one complete block."""
        extend_cost_ms = (
            self.kv_commit_infer_costs.estimate(verify_batch_size)
            if len(self.kv_commit_infer_costs.infer_cost_ms_table) > 0
            else 0.0
        )
        block_rows = max(self.block_size, req_num * self.block_size) if req_num > 0 else self.block_size
        block_cost_ms = (
            self.draft_infer_costs.estimate(block_rows)
            if len(self.draft_infer_costs.infer_cost_ms_table) > 0
            else 0.0
        )
        return extend_cost_ms + block_cost_ms

    def _register_cuda_graph_costs(self) -> None:
        target_graph = self.backend.model.graph
        if target_graph is not None:
            for batch_size, infer_cost_ms in target_graph.infer_cost_ms_by_batch_size.items():
                self.target_infer_costs.update(batch_size=batch_size, infer_cost_ms=infer_cost_ms)

        for draft_model in self.backend.draft_models:
            for batch_size, infer_cost_ms in draft_model.get_mtp_kv_commit_infer_costs().items():
                self.kv_commit_infer_costs.update(batch_size=batch_size, infer_cost_ms=infer_cost_ms)
            draft_graph = draft_model.graph
            if draft_graph is None:
                continue
            for batch_size, infer_cost_ms in draft_graph.infer_cost_ms_by_batch_size.items():
                self.draft_infer_costs.update(batch_size=batch_size, infer_cost_ms=infer_cost_ms)

    def _update_confidence_probs(self, confidence_probs, req_num: int) -> None:
        """Record a confidence-derived future survival score distribution.

        The current decode step still routes rows by the current probabilities
        stored in req_to_next_token_scores. This queue is used to choose the
        future capacity K after a two-step delay, matching the asynchronous
        scheduler constraint described by DSpark / DeepInfer.
        """
        if req_num <= 0:
            return

        probs = np.asarray(confidence_probs, dtype=np.float64)
        if probs.ndim != 2 or probs.shape[1] == 0:
            return

        draft_confidence_probs = probs[:, : self.max_draft_step]
        if draft_confidence_probs.size == 0:
            return

        # Proposal scores are dense request rows and contain draft columns only.
        conditional_probs = np.clip(draft_confidence_probs, 0.01, 0.99)
        survival_scores = np.cumprod(conditional_probs, axis=1)
        sorted_scores = np.sort(survival_scores.reshape(-1))[::-1].copy()
        entry = (int(req_num), sorted_scores)
        self._pending_survival_scores.append(entry)
        self._latest_survival_scores = entry

    def _pop_delayed_survival_scores(self) -> Optional[Tuple[int, np.ndarray]]:
        if len(self._pending_survival_scores) < 2:
            return None
        if self._pending_verify_batch_sizes:
            self._pending_verify_batch_sizes.popleft()
        return self._pending_survival_scores.popleft()

    def _pop_delayed_batch_size(self, req_num: int, max_batch_size: int) -> Optional[int]:
        if len(self._pending_verify_batch_sizes) < 2:
            return None
        predicted_batch_size = int(self._pending_verify_batch_sizes.popleft())
        return min(max(predicted_batch_size, int(req_num)), int(max_batch_size))

    def _apply_min_survival_prob_cap(
        self,
        *,
        req_num: int,
        max_batch_size: int,
        sorted_survival_scores: Optional[np.ndarray],
        recorded_req_num: int,
    ) -> int:
        """Cap verify batch size to draft rows meeting ``self.min_survival_prob`` (opt-in)."""
        min_survival_prob = float(getattr(self, "min_survival_prob", 0.0))
        adapt_cfg = getattr(self, "adaptive_min_surv_cfg", None)
        if adapt_cfg is not None and req_num > 0:
            p_lo, r_lo, p_hi, r_hi = adapt_cfg
            if req_num <= r_lo or r_hi <= r_lo:
                min_survival_prob = p_lo
            elif req_num >= r_hi:
                min_survival_prob = p_hi
            else:
                frac = float(req_num - r_lo) / float(r_hi - r_lo)
                min_survival_prob = p_lo + frac * (p_hi - p_lo)
        if min_survival_prob <= 0.0 or sorted_survival_scores is None or req_num <= 0:
            return int(max_batch_size)
        if sorted_survival_scores.size == 0:
            return int(req_num)
        # sorted_survival_scores is sorted descending; count entries >= min_survival_prob.
        valid_recorded = int(np.searchsorted(-sorted_survival_scores, -min_survival_prob, side="right"))
        if recorded_req_num > 0 and req_num < recorded_req_num:
            max_valid_drafts = int(round(valid_recorded * (float(req_num) / float(recorded_req_num))))
        else:
            max_valid_drafts = valid_recorded
        return min(int(max_batch_size), int(req_num) + max(0, max_valid_drafts))

    def _select_dynamic_batch_size_from_sorted_scores(
        self,
        *,
        req_num: int,
        max_batch_size: int,
        sorted_survival_scores: np.ndarray,
        recorded_req_num: int,
    ) -> int:
        if sorted_survival_scores.shape[0] == 0 or max_batch_size <= req_num:
            return int(req_num)
        if len(self.target_infer_costs.infer_cost_ms_table) == 0:
            return self._apply_min_survival_prob_cap(
                req_num=req_num,
                max_batch_size=max_batch_size,
                sorted_survival_scores=sorted_survival_scores,
                recorded_req_num=recorded_req_num,
            )

        max_graph = self._get_max_graph_batch_size()
        effective_max_batch_size = (
            min(max_batch_size, max_graph)
            if max_graph is not None and req_num <= max_graph < max_batch_size
            else max_batch_size
        )
        effective_max_batch_size = self._apply_min_survival_prob_cap(
            req_num=req_num,
            max_batch_size=effective_max_batch_size,
            sorted_survival_scores=sorted_survival_scores,
            recorded_req_num=recorded_req_num,
        )

        candidate_batch_sizes = set(
            self.target_infer_costs.get_batch_size_keys_between(req_num, effective_max_batch_size)
        )
        candidate_batch_sizes.add(int(req_num))
        candidate_batch_sizes.add(int(effective_max_batch_size))
        candidate_batch_sizes = {
            min(max(int(bsz), int(req_num)), int(effective_max_batch_size)) for bsz in candidate_batch_sizes
        }

        prefix_sums = np.concatenate(([0.0], np.cumsum(sorted_survival_scores, dtype=np.float64)))
        delayed_entry = (int(recorded_req_num), sorted_survival_scores)

        best_batch_size = int(req_num)
        best_throughput = -float("inf")
        for dynamic_batch_size in sorted(candidate_batch_sizes):
            selected_draft_count = dynamic_batch_size - int(req_num)
            expected_extra = self._expected_extra_tokens(
                selected_draft_count=selected_draft_count,
                req_num=req_num,
                delayed_scores=delayed_entry,
                prefix_sums=prefix_sums,
            )
            expected_tokens = float(req_num) + expected_extra
            round_ms = self._estimate_round_cost_ms(req_num=req_num, verify_batch_size=dynamic_batch_size)
            throughput = expected_tokens / max(round_ms, 1e-6)
            if throughput > best_throughput:
                best_throughput = throughput
                best_batch_size = dynamic_batch_size
        return best_batch_size

    def _select_dynamic_batch_size_from_survival_scores(
        self,
        req_num: int,
        survival_scores: np.ndarray,
    ) -> int:
        flat_survival_scores = np.asarray(survival_scores, dtype=np.float64).reshape(-1)
        max_batch_size = int(req_num + flat_survival_scores.shape[0])
        if flat_survival_scores.shape[0] == 0:
            return int(req_num)
        sorted_scores = np.sort(flat_survival_scores)[::-1]
        return self._select_dynamic_batch_size_from_sorted_scores(
            req_num=int(req_num),
            max_batch_size=max_batch_size,
            sorted_survival_scores=sorted_scores,
            recorded_req_num=int(req_num),
        )

    @staticmethod
    def _topk_prefix_sums(values: np.ndarray, counts: List[int]) -> Dict[int, float]:
        """Return sum(top-k(values)) only for the requested k values."""
        if not counts:
            return {}

        flat_values = np.asarray(values, dtype=np.float64).reshape(-1)
        value_count = int(flat_values.shape[0])
        normalized_counts = sorted({min(max(int(count), 0), value_count) for count in counts})
        if value_count == 0:
            return {count: 0.0 for count in normalized_counts}

        prefix_sums = np.concatenate(([0.0], np.cumsum(np.sort(flat_values)[::-1], dtype=np.float64)))
        return {count: float(prefix_sums[count]) for count in normalized_counts}
