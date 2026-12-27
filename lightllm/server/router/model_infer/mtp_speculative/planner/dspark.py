from __future__ import annotations

import os
from collections import deque
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np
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


class DSparkPlanner(BaseMtpPlanner):
    """DSpark's confidence-based verify-capacity planner.

    DSpark always drafts a complete block. Confidence from one proposal selects
    the target verify capacity two iterations later.
    """

    def __init__(self, backend: ModeBackend) -> None:
        self.backend = backend
        self.max_draft_step = int(backend.max_draft_step)
        self.block_size = int(backend.draft_models[0].block_size)
        self.enable_cost_smooth = os.getenv("LIGHTLLM_DSPARK_COST_SMOOTH", "0") == "1"
        self.long_ctx_slope_ms = max(0.0, float(os.getenv("LIGHTLLM_DSPARK_LONG_CTX_SLOPE_US", "0"))) * 1e-3
        self.fixed_round_overhead_ms = max(0.0, float(os.getenv("LIGHTLLM_DSPARK_FIXED_OVERHEAD_MS", "0")))
        self.max_verify_rows = max(0, int(os.getenv("LIGHTLLM_DSPARK_MAX_VERIFY_ROWS", "0")))
        self.target_infer_costs = _InferCostMsTable()
        self.draft_infer_costs = _InferCostMsTable()
        self.kv_commit_infer_costs = _InferCostMsTable()
        self._register_cuda_graph_costs()
        self._pending_verify_batch_sizes = deque(maxlen=2)

        self.enable_dp_max_free_fill = os.getenv("LIGHTLLM_DSPARK_DP_MAX_FREE_FILL", "0") == "1"
        self.dp_sync_algorithm = "disable"
        if (
            getattr(backend, "run_mode", None) == "decode"
            and os.getenv("LIGHTLLM_DSPARK_QUEUE_NEXT_DYNAMIC_TARGET") == "1"
        ):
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

    def _get_dp_control_group(self):
        group = getattr(self.backend, "dp_control_group", None)
        if group is not None:
            return group
        return dist_group_manager.dp_control_group

    def _should_dp_max_free_fill(self) -> bool:
        return (
            bool(getattr(self, "enable_dp_max_free_fill", False))
            and self.dp_sync_algorithm == "disable"
            and self._get_dp_control_group() is not None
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

    @staticmethod
    def _dp_sync_max_free_fill(*, group, local_bucket: int) -> int:
        """Return Q_max = max_r bucket(q_r) across DP ranks so lighter ranks fill spare capacity."""
        q_max = torch.tensor([int(local_bucket)], dtype=torch.int32, device="cpu")
        dist.all_reduce(q_max, op=dist.ReduceOp.MAX, group=group)
        return int(q_max[0].item())

    def plan(self, decode_reqs: List, origin_batch_size: int) -> SpecDecodePlan:
        req_num = len(decode_reqs)
        full_batch_size = origin_batch_size
        dynamic_batch_size = full_batch_size
        delayed_batch_size = self.consume_verify_history()
        if delayed_batch_size is not None:
            dynamic_batch_size = min(max(delayed_batch_size, req_num), full_batch_size)

        return SpecDecodePlan(
            origin_batch_size=origin_batch_size,
            dynamic_batch_size=dynamic_batch_size,
            draft_step=self.max_draft_step,
            pre_draft_step=self.max_draft_step,
        )

    def plan_next_queued(self, req_num: int, *, current_has_proposal: bool) -> SpecDecodePlan:
        # At submission the current round has not published its proposal yet.
        # The newest published capacity is the two-round-delayed estimate for
        # the successor. A veto leaves the normal planner's history untouched.
        full_batch_size = req_num * (self.max_draft_step + 1)
        pending = self._pending_verify_batch_sizes
        size = full_batch_size
        if current_has_proposal and pending:
            size = min(max(pending[-1], req_num), full_batch_size)
        # Only the queued scheduling pass runs once on every DP rank, including
        # idle ranks. A fallback plan() may be local and must not synchronize.
        if getattr(self, "enable_dp_max_free_fill", False):
            size = self._fill_graph_budget(req_num, full_batch_size, size)
        return SpecDecodePlan(full_batch_size, size, self.max_draft_step, self.max_draft_step)

    def _fill_graph_budget(self, req_num: int, full_batch_size: int, dynamic_batch_size: int) -> int:
        if self._should_dp_max_free_fill():
            local_bucket = self._snap_to_graph_bucket(dynamic_batch_size) if req_num > 0 else 0
            q_max = self._dp_sync_max_free_fill(
                group=self._get_dp_control_group(),
                local_bucket=local_bucket,
            )
            if req_num > 0 and q_max > dynamic_batch_size:
                fill_cap = full_batch_size
                max_graph = self._get_max_graph_batch_size()
                if max_graph is not None and req_num <= max_graph < fill_cap:
                    fill_cap = max_graph
                max_verify_rows = int(getattr(self, "max_verify_rows", 0))
                if max_verify_rows > 0 and req_num <= max_verify_rows < fill_cap:
                    fill_cap = max_verify_rows
                dynamic_batch_size = min(max(int(q_max), int(dynamic_batch_size), req_num), fill_cap)

        return dynamic_batch_size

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

        extend_cost_ms = self.kv_commit_infer_costs.estimate(verify_batch_size)
        block_cost_ms = self.draft_infer_costs.estimate(req_num * self.block_size)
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

        if getattr(self, "enable_cost_smooth", False):
            self._smooth_cost_table_monotonic(self.target_infer_costs)
            self._smooth_cost_table_monotonic(self.kv_commit_infer_costs)
            self._smooth_cost_table_monotonic(self.draft_infer_costs)

    @staticmethod
    def _smooth_cost_table_monotonic(cost_table: _InferCostMsTable) -> None:
        """Clip upward single-replay startup jitter spikes via right-to-left running min."""
        table = cost_table.infer_cost_ms_table
        if len(table) < 2:
            return
        keys = list(table.keys())
        running_min = float(table[keys[-1]])
        for key in reversed(keys[:-1]):
            val = float(table[key])
            if val > running_min:
                table[key] = running_min
            else:
                running_min = val

    def _update_confidence_probs(self, confidence_probs, req_num: int) -> None:
        """Record a confidence-derived future capacity estimate.

        The current decode step still routes rows by the current probabilities
        stored in req_to_next_token_scores. This queue is only used to choose
        the future capacity K after a two-step delay, matching the asynchronous
        scheduler constraint described by DSpark.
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
        dynamic_batch_size = self._select_dynamic_batch_size_from_survival_scores(
            req_num=int(req_num),
            survival_scores=survival_scores,
        )
        self._pending_verify_batch_sizes.append(dynamic_batch_size)

    def consume_verify_history(self) -> Optional[int]:
        """Advance one round, including when an already-issued target has no live requests."""
        if len(self._pending_verify_batch_sizes) < 2:
            return None
        return int(self._pending_verify_batch_sizes.popleft())

    def _select_dynamic_batch_size_from_survival_scores(
        self,
        req_num: int,
        survival_scores: np.ndarray,
    ) -> int:
        flat_survival_scores = survival_scores.reshape(-1)
        max_batch_size = int(req_num + flat_survival_scores.shape[0])
        max_verify_rows = int(getattr(self, "max_verify_rows", 0))
        if max_verify_rows > 0:
            max_batch_size = min(max_batch_size, max(int(req_num), max_verify_rows))
        if flat_survival_scores.shape[0] == 0:
            return int(req_num)

        candidate_batch_sizes = set(self.target_infer_costs.get_batch_size_keys_between(req_num, max_batch_size))
        candidate_batch_sizes.add(int(req_num))
        candidate_batch_sizes.add(max_batch_size)

        candidate_batch_sizes = {
            min(max(int(dynamic_batch_size), int(req_num)), max_batch_size)
            for dynamic_batch_size in candidate_batch_sizes
        }
        selected_draft_counts = sorted(
            {int(dynamic_batch_size) - int(req_num) for dynamic_batch_size in candidate_batch_sizes}
        )
        expected_accepts_by_count = self._topk_prefix_sums(
            values=flat_survival_scores,
            counts=selected_draft_counts,
        )

        fixed_overhead_ms = float(getattr(self, "fixed_round_overhead_ms", 0.0))
        slope_ms = float(getattr(self, "long_ctx_slope_ms", 0.0))
        best_batch_size = int(req_num)
        best_throughput = -float("inf")
        for dynamic_batch_size in sorted(candidate_batch_sizes):
            selected_draft_count = dynamic_batch_size - int(req_num)
            expected_tokens = float(req_num) + float(expected_accepts_by_count[selected_draft_count])
            round_ms = (
                self.target_infer_costs.estimate(dynamic_batch_size)
                + self._get_draft_cost_ms(
                    req_num=req_num,
                    verify_batch_size=dynamic_batch_size,
                    draft_step=self.max_draft_step,
                )
                + fixed_overhead_ms
                + slope_ms * float(dynamic_batch_size)
            )
            throughput = expected_tokens / max(round_ms, 1e-6)
            if throughput > best_throughput:
                best_throughput = throughput
                best_batch_size = dynamic_batch_size
        return best_batch_size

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
