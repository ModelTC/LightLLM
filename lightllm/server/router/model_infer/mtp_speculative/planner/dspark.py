from __future__ import annotations

import bisect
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
        self._forward_slope_estimator = _ForwardSlopeEstimator()
        self._overhead_by_req_num: Dict[int, _SlidingMedianEstimator] = {}
        self._overhead_fallback = _SlidingMedianEstimator()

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

    def _should_dp_sync(self) -> bool:
        return (
            self.dp_sync_algorithm != "disable"
            and self._get_dp_control_group() is not None
            and len(self.target_infer_costs.infer_cost_ms_table) > 0
        )

    def _get_max_graph_batch_size(self) -> Optional[int]:
        target_graph = getattr(getattr(self.backend, "model", None), "graph", None)
        if target_graph is None or len(self.target_infer_costs.infer_cost_ms_table) == 0:
            return None
        return int(self.target_infer_costs.infer_cost_ms_table.peekitem(-1)[0])

    def _get_overhead_ms(self, req_num: int) -> float:
        if not self.enable_adaptive_cost:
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
        slope_ms = self._get_forward_slope_ms()
        if slope_ms <= 0.0:
            return baseline_ms
        # Snap to the graph bucket that actually executes this batch_size.
        table = self.target_infer_costs.infer_cost_ms_table
        if len(table) > 0:
            max_graph = int(table.peekitem(-1)[0])
            if batch_size <= max_graph:
                idx = table.bisect_left(batch_size)
                graph_size = int(table.peekitem(idx)[0])
            else:
                graph_size = batch_size
        else:
            graph_size = batch_size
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
    ) -> None:
        """Update rolling-median context-length slope and fixed step overhead estimators."""
        if not self.enable_adaptive_cost or verify_batch_size <= 0:
            return
        table = self.target_infer_costs.infer_cost_ms_table
        if len(table) == 0:
            return
        max_graph = int(table.peekitem(-1)[0])
        if verify_batch_size <= max_graph:
            idx = table.bisect_left(verify_batch_size)
            graph_size, baseline_ms = table.peekitem(idx)
            graph_size = int(graph_size)
            # Ignore tiny batches (e.g. C=1 prompts) where constant KV-read latency
            # divided by a small graph_size produces an artificially steep slope.
            if graph_size >= 16 and target_ms > 0.0:
                self._forward_slope_estimator.update(graph_size, (float(target_ms) - float(baseline_ms)) / graph_size)
        if overhead_ms is not None and overhead_ms >= 0.0:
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

        group = self._get_dp_control_group()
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
        return min(max(int(target_q), req_num), int(origin_batch_size))

    @staticmethod
    def _dp_sync_simple(
        *,
        group,
        curve: List[int],
        local_best_q: int,
        req_num: int,
    ) -> int:
        """Upper median of rank-local optimal Q, floored by max(req_num) and rounded up to a graph bucket."""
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

        if len(self.target_infer_costs.infer_cost_ms_table) > 0:
            dynamic_batch_size = self._select_dynamic_batch_size_from_survival_scores(
                req_num=int(req_num),
                survival_scores=survival_scores,
            )
            self._pending_verify_batch_sizes.append(dynamic_batch_size)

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
            return int(max_batch_size)

        max_graph = self._get_max_graph_batch_size()
        effective_max_batch_size = (
            min(max_batch_size, max_graph)
            if max_graph is not None and req_num <= max_graph < max_batch_size
            else max_batch_size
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
