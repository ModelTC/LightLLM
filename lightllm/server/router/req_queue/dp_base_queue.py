import os
import random
import time
from typing import List
from ..batch import Batch, Req
from lightllm.server.router.req_queue.base_queue import BaseQueue
from lightllm.server.router.req_queue.dp_balancer import get_dp_balancer
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

DP_LATE_BINDING_ENV = "LIGHTLLM_DP_LATE_BINDING"
DP_LATE_BINDING_TOKEN_MULT_ENV = "LIGHTLLM_DP_LATE_BINDING_TOKEN_MULT"


def is_dp_late_binding_enabled() -> bool:
    raw = os.getenv(DP_LATE_BINDING_ENV, "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def get_dp_late_binding_token_cap(args) -> int:
    raw = os.getenv(DP_LATE_BINDING_TOKEN_MULT_ENV, "").strip()
    mult = 2.5 if not raw else float(raw)
    if mult <= 0.0:
        raise ValueError(f"{DP_LATE_BINDING_TOKEN_MULT_ENV} must be > 0, got {raw!r}")
    chunk_size = int(
        getattr(args, "chunked_prefill_size", None) or getattr(args, "batch_max_tokens", None) or 8192
    )
    return max(chunk_size, int(round(mult * chunk_size)))


def estimate_req_remaining_runnable_tokens(req: Req) -> int:
    cur_kv = int(getattr(req, "shm_cur_kv_len", 0) or 0)
    rem = max(0, int(req.input_len) - cur_kv)
    if cur_kv == 0:
        est_unc = getattr(req, "_dp_cache_aware_est_uncached", None)
        if est_unc is not None:
            rem = min(rem, max(0, int(est_unc)))
    return rem


class DpQueue:
    def __init__(self, args, router, base_queue_class, dp_size_in_node) -> None:
        self.args = args
        self.dp_size_in_node = dp_size_in_node
        self.base_queue_class = base_queue_class
        from lightllm.server.router.manager import RouterManager

        self.router: RouterManager = router
        self.inner_queues: List[BaseQueue] = [
            base_queue_class(args, router, dp_index, dp_size_in_node) for dp_index in range(self.dp_size_in_node)
        ]
        self.dp_balancer = get_dp_balancer(args, dp_size_in_node, self.inner_queues)
        self.reqs_waiting_for_dp_index: List[List[Req]] = []
        self.late_binding_enabled = (
            is_dp_late_binding_enabled()
            and getattr(args, "run_mode", None) == "prefill"
            and self.dp_size_in_node > 1
        )
        self.late_binding_token_cap = get_dp_late_binding_token_cap(args) if self.late_binding_enabled else 0
        if self.late_binding_enabled:
            logger.info(
                "Enabled DP late-binding router dispatch (dp_size=%d, token_cap=%d)",
                self.dp_size_in_node,
                self.late_binding_token_cap,
            )
        return

    def release_aborted_req(self, req: Req):
        dp_index = req.sample_params.suggested_dp_index
        if dp_index < 0 or dp_index >= self.dp_size_in_node:
            # Request aborted while still held in the unbound late-binding pool.
            remaining_groups: List[List[Req]] = []
            for grp in self.reqs_waiting_for_dp_index:
                filtered = [r for r in grp if r.request_id != req.request_id]
                if filtered:
                    remaining_groups.append(filtered)
            self.reqs_waiting_for_dp_index = remaining_groups
            self.inner_queues[0].release_aborted_req(req)
            return
        self.inner_queues[dp_index].release_aborted_req(req)
        return

    def get_dp_queue(self, dp_index: int):
        assert dp_index < self.dp_size_in_node, "dp index out of range"
        return self.inner_queues[dp_index]

    def get_wait_req_num(self):
        unbound = sum(len(grp) for grp in self.reqs_waiting_for_dp_index)
        return unbound + sum(queue.get_wait_req_num() for queue in self.inner_queues)

    def _filter_aborted_unbound_groups(self) -> None:
        if not self.reqs_waiting_for_dp_index:
            return
        ref_queue = self.inner_queues[0]
        aborted_reqs = [
            r for grp in self.reqs_waiting_for_dp_index for r in grp if ref_queue.should_release_aborted_req_in_queue(r)
        ]
        if not aborted_reqs:
            return
        # Stabilize staggered group abort writes (matching BaseQueue.filter_aborted_reqs)
        # so partially-aborted multi-request groups are never split across DP ranks.
        prev_ids = {r.request_id for r in aborted_reqs}
        for _ in range(100):
            time.sleep(0.01)
            aborted_reqs = [
                r
                for grp in self.reqs_waiting_for_dp_index
                for r in grp
                if ref_queue.should_release_aborted_req_in_queue(r)
            ]
            cur_ids = {r.request_id for r in aborted_reqs}
            if prev_ids == cur_ids:
                break
            prev_ids = cur_ids
        else:
            logger.warning(
                "unbound aborted reqs not stable after 100 retries, skip release this round, aborted_ids=%s",
                sorted(prev_ids),
            )
            return

        aborted_ids = {r.request_id for r in aborted_reqs}
        kept_groups: List[List[Req]] = []
        extra_released: List[Req] = []
        for grp in self.reqs_waiting_for_dp_index:
            # Never drop a group's master (grp[0]) while leaving orphaned slaves behind.
            if grp and grp[0].request_id in aborted_ids:
                for r in grp[1:]:
                    if r.request_id not in aborted_ids:
                        extra_released.append(r)
                continue
            survivors = [r for r in grp if r.request_id not in aborted_ids]
            if survivors:
                kept_groups.append(survivors)
        self.reqs_waiting_for_dp_index = kept_groups
        for r in aborted_reqs:
            ref_queue.release_aborted_req(r)
        for r in extra_released:
            ref_queue.release_aborted_req(r)

    def _compute_admitted_per_dp(self, current_batch: Batch, chunk_budget: int, long_threshold: int):
        admitted_tokens = [0] * self.dp_size_in_node
        admitted_reqs = [0] * self.dp_size_in_node
        next_step_runnable = [0] * self.dp_size_in_node
        long_reqs = [0] * self.dp_size_in_node
        for dp_index, q in enumerate(self.inner_queues):
            for req in q.waiting_req_list:
                rem = estimate_req_remaining_runnable_tokens(req)
                admitted_tokens[dp_index] += rem
                admitted_reqs[dp_index] += 1
                next_step_runnable[dp_index] = min(chunk_budget, next_step_runnable[dp_index] + rem)
                if rem > long_threshold:
                    long_reqs[dp_index] += 1
        if current_batch is not None:
            for req in current_batch.reqs:
                dp_index = req.sample_params.suggested_dp_index
                if 0 <= dp_index < self.dp_size_in_node:
                    rem = estimate_req_remaining_runnable_tokens(req)
                    admitted_tokens[dp_index] += rem
                    admitted_reqs[dp_index] += 1
                    next_step_runnable[dp_index] = min(chunk_budget, next_step_runnable[dp_index] + rem)
                    if rem > long_threshold:
                        long_reqs[dp_index] += 1
        return admitted_tokens, admitted_reqs, next_step_runnable, long_reqs

    def _assign_reqs_late_binding(self, current_batch: Batch) -> None:
        self._filter_aborted_unbound_groups()
        if not self.reqs_waiting_for_dp_index:
            return
        token_cap = self.late_binding_token_cap
        short_reserved = getattr(self.dp_balancer, "short_reserved_ranks", frozenset())
        tiered_cfg = getattr(self.dp_balancer, "tiered_config", None)
        allow_borrow = bool(getattr(tiered_cfg, "allow_idle_short_lane_borrow", False))
        short_max = int(getattr(tiered_cfg, "sla_short_max_tokens", 32_768))
        chunk_budget = max(
            1,
            int(
                getattr(tiered_cfg, "next_step_chunk_budget", None)
                or getattr(self.args, "chunked_prefill_size", None)
                or 8192
            ),
        )
        long_threshold = int(getattr(tiered_cfg, "long_req_token_threshold", 65_536))
        admitted_tokens, admitted_reqs, next_step_runnable, long_reqs = self._compute_admitted_per_dp(
            current_batch, chunk_budget, long_threshold
        )
        supports_eligible_kw = hasattr(self.dp_balancer, "tiered_config")

        # Count all pending short groups so binding one group at a time does not let a long
        # request borrow a short-reserved rank ahead of a queued short request.
        remaining_short_groups = sum(
            1 for grp in self.reqs_waiting_for_dp_index if max(1, grp[0].input_len) <= short_max
        )

        held_groups: List[List[Req]] = []
        for req_group in self.reqs_waiting_for_dp_index:
            first_req = req_group[0]
            is_short_group = max(1, first_req.input_len) <= short_max
            if is_short_group:
                remaining_short_groups = max(0, remaining_short_groups - 1)
            is_high_prio = bool(first_req.sample_params.high_priority_request)

            if not is_high_prio:
                if short_reserved and first_req.input_len > short_max:
                    non_reserved = [dp for dp in range(self.dp_size_in_node) if dp not in short_reserved]
                    non_reserved_saturated = all(next_step_runnable[dp] >= chunk_budget for dp in non_reserved)
                    candidate_ranks = list(non_reserved)
                    if allow_borrow and remaining_short_groups == 0 and non_reserved_saturated:
                        # Include a short-reserved rank ONLY if it actually satisfies the borrow predicate.
                        for dp in sorted(short_reserved):
                            if long_reqs[dp] == 0 and next_step_runnable[dp] < chunk_budget:
                                candidate_ranks.append(dp)
                    if not candidate_ranks:
                        candidate_ranks = list(range(self.dp_size_in_node))
                else:
                    candidate_ranks = list(range(self.dp_size_in_node))
                ranks_with_headroom = [
                    dp for dp in candidate_ranks if admitted_tokens[dp] < token_cap or admitted_reqs[dp] == 0
                ]
                if not ranks_with_headroom:
                    held_groups.append(req_group)
                    continue
            else:
                ranks_with_headroom = None

            # Bind this request group atomically via the configured DP balancer (preserving S1/prefix affinity & MM groups).
            single_batch = [req_group]
            if supports_eligible_kw:
                self.dp_balancer.assign_reqs_to_dp(
                    current_batch,
                    single_batch,
                    eligible_dp_ranks=ranks_with_headroom,
                    extra_pending_short_groups=remaining_short_groups,
                )
            else:
                # For balancers without eligible_dp_ranks support, assign directly to the least-loaded
                # rank with headroom when constrained (preserving oversized-req progress & MM atomicity).
                if ranks_with_headroom is not None and len(ranks_with_headroom) < self.dp_size_in_node:
                    selected_dp = min(ranks_with_headroom, key=lambda dp: (admitted_tokens[dp], admitted_reqs[dp], dp))
                    for req in req_group:
                        req.sample_params.suggested_dp_index = selected_dp
                    self.inner_queues[selected_dp].extend(req_group)
                else:
                    self.dp_balancer.assign_reqs_to_dp(current_batch, single_batch)
            selected_dp = first_req.sample_params.suggested_dp_index
            if 0 <= selected_dp < self.dp_size_in_node:
                added = sum(estimate_req_remaining_runnable_tokens(r) for r in req_group)
                admitted_tokens[selected_dp] += added
                admitted_reqs[selected_dp] += len(req_group)
                next_step_runnable[selected_dp] = min(chunk_budget, next_step_runnable[selected_dp] + added)
                if added > long_threshold:
                    long_reqs[selected_dp] += 1

        self.reqs_waiting_for_dp_index = held_groups

    # @calculate_time(show=True, min_cost_ms=10)
    def generate_new_batch(self, current_batch: Batch):
        if self.late_binding_enabled:
            self._assign_reqs_late_binding(current_batch)
        else:
            self.dp_balancer.assign_reqs_to_dp(current_batch, self.reqs_waiting_for_dp_index)
        batches = [
            self.inner_queues[dp_index].generate_new_batch(current_batch) for dp_index in range(self.dp_size_in_node)
        ]
        return self._merge_batch(batches)

    def _merge_batch(self, dp_batches: List[Batch]):
        merged_batch: Batch = None
        for iter_batch in dp_batches:
            if merged_batch is not None:
                merged_batch.merge(iter_batch)
            else:
                merged_batch = iter_batch
        return merged_batch

    def extend(self, req_group: List[Req]):
        now = time.monotonic()
        for req in req_group:
            if not hasattr(req, "_router_enqueue_monotonic_time"):
                req._router_enqueue_monotonic_time = now
        suggested_dp_index = req_group[0].sample_params.suggested_dp_index
        if suggested_dp_index >= self.dp_size_in_node or suggested_dp_index < 0:
            # 同一个组的，要分配在同一个 dp 上
            if req_group[0].sample_params.high_priority_request:
                # 高优先级请求组插在第一个普通请求组之前，同时保持高优先级组之间的 FIFO 顺序。
                first_normal_group_index = len(self.reqs_waiting_for_dp_index)
                for index, waiting_group in enumerate(self.reqs_waiting_for_dp_index):
                    if not waiting_group[0].sample_params.high_priority_request:
                        first_normal_group_index = index
                        break
                self.reqs_waiting_for_dp_index.insert(first_normal_group_index, req_group)
            else:
                self.reqs_waiting_for_dp_index.append(req_group)
        else:
            self.inner_queues[suggested_dp_index].extend(req_group)
        return

    def is_busy(self):
        return True

    def update_token_load(self, current_batch: Batch, force_update=False):
        if self.router.shared_token_load.need_update_dynamic_max_load() or force_update:
            for dp_index in range(self.dp_size_in_node):
                estimated_peak_token_count, dynamic_max_load = self.inner_queues[dp_index].calcu_batch_token_load(
                    current_batch
                )
                token_ratio1 = self.router.get_used_tokens(dp_index) / self.router.max_total_token_num
                self.router.shared_token_load.set_current_load(token_ratio1, dp_index)
                self.router.shared_token_load.set_estimated_peak_token_count(estimated_peak_token_count, dp_index)
                self.router.shared_token_load.set_dynamic_max_load(dynamic_max_load, dp_index)
        return
