import os
import time
from typing import TYPE_CHECKING, List

from .base import PrefillQueueStrategy

if TYPE_CHECKING:
    from lightllm.server.router.model_infer.infer_batch import InferReq


def _read_nonneg_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = float(raw)
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0, got {raw!r}")
    return val


def _read_pos_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = float(raw)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {raw!r}")
    return val


def remaining_prefill_tokens(req: "InferReq") -> int:
    return max(0, req.shm_req.input_len - req.cur_kv_len)


def infer_priority(req: "InferReq") -> int:
    # 默认为 0；PD Master 在 Decode 容量不足、重新发起第二段及后续生成时设为 -1。
    # 这是生成分段的内部优先级，普通 chunked prefill 续算不会因此自动变为 -1。
    return req.shm_req.sample_params.infer_high_priority


def _sync_tp_scheduling_now(backend, now: float) -> float:
    """Ensure TP/CP peers inside the same DP replica observe an identical scheduling timestamp."""
    dp_world_size = int(getattr(backend, "dp_world_size", 1) or 1)
    if dp_world_size <= 1:
        return now
    backend_sync = getattr(backend, "_sync_tp_monotonic_now", None)
    if callable(backend_sync) and (
        getattr(backend, "_shm_tp_sched", None) is not None
        or getattr(backend, "tp_sched_gloo_group", None) is not None
    ):
        return float(backend_sync(now))
    try:
        import torch
        import torch.distributed as dist

        if not dist.is_initialized():
            return now
        from lightllm.distributed.communication_op import dist_group_manager

        sync_group = None
        if len(dist_group_manager) > 0:
            default_group = dist_group_manager.get_default_group()
            sync_group = getattr(default_group, "device_group", None)
        if sync_group is None:
            sync_group = getattr(dist_group_manager, "dp_control_group", None)
        if sync_group is None:
            return now
        backend_name = dist.get_backend(sync_group)
        device = "cuda" if backend_name == "nccl" and torch.cuda.is_available() else "cpu"
        ts = torch.tensor([now], dtype=torch.float64, device=device)
        dist.all_reduce(ts, op=dist.ReduceOp.MAX, group=sync_group)
        return float(ts.item())
    except Exception:
        return now


class FCFSStrategy(PrefillQueueStrategy):
    """按 prefill 推理优先级排队；优先级相同时保持 FCFS 顺序。"""

    def reorder_prefill(self, prefill_reqs: List["InferReq"]) -> List["InferReq"]:
        # 这里依赖 Python 的 sorted 为稳定排序，确保相同优先级的请求保持 FCFS 顺序。
        return sorted(prefill_reqs, key=infer_priority)


class PromoteShortestPrefillStrategy(PrefillQueueStrategy):
    """在普通 prefill 请求中，只将剩余 token 最少的一个请求提升到普通队列头部。

    负优先级请求按原始相对顺序排在前面，非负优先级请求视为普通请求。
    除被提升的最短请求外，其他普通请求保持原始相对顺序。
    prompt 已处理完成的请求按零个剩余 token 计算。
    """

    def reorder_prefill(self, prefill_reqs: List["InferReq"]) -> List["InferReq"]:
        high_priority_reqs = [req for req in prefill_reqs if infer_priority(req) < 0]
        normal_reqs = [req for req in prefill_reqs if infer_priority(req) >= 0]
        if not normal_reqs:
            return high_priority_reqs

        shortest_req = min(normal_reqs, key=remaining_prefill_tokens)
        normal_reqs.remove(shortest_req)
        high_priority_reqs.append(shortest_req)
        high_priority_reqs.extend(normal_reqs)
        return high_priority_reqs


class HRRNPrefillStrategy(PrefillQueueStrategy):
    """使用基于 token aging 的最高响应比优先策略排列普通 prefill 请求。

    负优先级请求仍按原始相对顺序排在最前面。普通请求按
    ``waited_prefill_tokens / uncached_prefill_tokens`` 从大到小排列；等待越久或
    首次参与 HRRN 排序时需要计算的 token 越少，越早获得调度。请求 ID 用作相同比率下的
    确定性次级排序键。PD Prefill 续算还按最近一次进展后的等待量和下一段成本排序。

    可选开启 ``LIGHTLLM_HRRN_MAX_WAIT_S`` (> 0) 防饥饿保护：当普通请求（无论是否已开始
    chunked prefill）的墙上等待时间达到阈值后，按 ``LIGHTLLM_HRRN_MAX_WAIT_INTERVAL_BATCHES``
    （默认 2.0 个 ``batch_max_tokens``）限频地将一个超时请求（优先推进已开始续算、否则最老）
    提升到普通队列头部，避免 >128K 长 prompt 无限期饥饿，同时为短请求保留至少一半带宽。
    """

    def __init__(self, backend):
        super().__init__(backend)
        self.max_wait_s = _read_nonneg_float_env("LIGHTLLM_HRRN_MAX_WAIT_S", 0.0)
        self.max_wait_interval_batches = _read_pos_float_env("LIGHTLLM_HRRN_MAX_WAIT_INTERVAL_BATCHES", 2.0)
        self.base_credit_tokens = _read_nonneg_float_env("LIGHTLLM_HRRN_BASE_CREDIT_TOKENS", 0.0)
        self.next_max_wait_priority_tokens = 0
        self._promoted_max_wait_this_step = False
        self._last_promoted_req_id = None

    def _sync_tp_now(self, now: float) -> float:
        return _sync_tp_scheduling_now(self.backend, now)

    def reorder_prefill(self, prefill_reqs: List["InferReq"]) -> List["InferReq"]:
        high_priority_reqs = [req for req in prefill_reqs if infer_priority(req) < 0]
        normal_reqs = [req for req in prefill_reqs if infer_priority(req) >= 0]
        self._promoted_max_wait_this_step = False
        self._last_promoted_req_id = None
        if not normal_reqs:
            return high_priority_reqs
        processed_prefill_tokens = self.backend.processed_prefill_tokens
        max_wait_s = self.max_wait_s
        base_credit_tokens = self.base_credit_tokens
        now = self._sync_tp_now(time.monotonic()) if max_wait_s > 0.0 else 0.0
        single_node = int(getattr(self.backend, "nnodes", 1) or 1) == 1

        def hrrn_key(req: "InferReq"):
            # 首次参与 HRRN 普通请求排序时记录 aging 起点，后续轮次保留该快照。
            if not hasattr(req, "arrival_processed_prefill_tokens"):
                req.arrival_processed_prefill_tokens = processed_prefill_tokens
            if max_wait_s > 0.0 and not hasattr(req, "arrival_monotonic_time"):
                shared_ts = getattr(req.shm_req, "router_arrival_time", 0.0) if single_node else 0.0
                if shared_ts and float(shared_ts) > 0.0:
                    req.arrival_monotonic_time = float(shared_ts)
                else:
                    req.arrival_monotonic_time = now
            # 首次排序时按模型实际计算起点估算成本，计入短续段需要重算的缓存窗口。
            # 后续 chunked prefill 不再改变该请求的服务成本。
            if not hasattr(req, "uncached_prefill_tokens"):
                prompt_len = req.shm_req.input_len
                prefill_start = req.get_prefill_input_start(prompt_len) if req.cur_kv_len < prompt_len else prompt_len
                req.uncached_prefill_tokens = max(1, prompt_len - prefill_start)
            uncached_prefill_tokens = req.uncached_prefill_tokens
            waited_tokens = max(0, processed_prefill_tokens - req.arrival_processed_prefill_tokens)
            score = (waited_tokens + base_credit_tokens) / uncached_prefill_tokens
            last_progress_tokens = req.pd_resume_processed_tokens
            if last_progress_tokens is not None:
                remaining = req.shm_req.input_len - req.cur_kv_len
                if remaining > 0:
                    chunk_cost = min(self.backend.args.chunked_prefill_size, remaining)
                    score = max(score, (processed_prefill_tokens - last_progress_tokens) / chunk_cost)
            return (-score, req.req_id)

        normal_reqs.sort(key=hrrn_key)

        if max_wait_s > 0.0 and normal_reqs and processed_prefill_tokens >= self.next_max_wait_priority_tokens:
            overdue = min(
                (
                    (
                        0 if req.pd_resume_processed_tokens is not None else 1,
                        req.arrival_monotonic_time,
                        req.req_id,
                        index,
                    )
                    for index, req in enumerate(normal_reqs)
                    if req.cur_kv_len < req.shm_req.input_len and (now - req.arrival_monotonic_time) >= max_wait_s
                ),
                default=None,
            )
            if overdue is not None:
                _, _, _, index = overdue
                if index > 0:
                    normal_reqs.insert(0, normal_reqs.pop(index))
                self._last_promoted_req_id = normal_reqs[0].req_id
                batch_max = (
                    getattr(self.backend, "batch_max_tokens", None)
                    or getattr(self.backend.args, "batch_max_tokens", None)
                    or getattr(self.backend.args, "chunked_prefill_size", None)
                    or 8192
                )
                interval = max(1, int(round(self.max_wait_interval_batches * batch_max)))
                self.next_max_wait_priority_tokens = processed_prefill_tokens + interval
                self._promoted_max_wait_this_step = True

        high_priority_reqs.extend(normal_reqs)
        return high_priority_reqs


class HRRNResumePrefillStrategy(HRRNPrefillStrategy):
    """在 HRRN 基础上，周期性将一个过久未推进的 PD prefill 续算请求移到普通队列头部。

    只调整排队顺序，不修改 infer_high_priority 或 chunk 大小；实际执行仍受后续预算和容量检查约束。
    """

    def __init__(self, backend):
        super().__init__(backend)
        # 下次允许额外提权的累计 prefill token 门槛；初始为 0，首次检查无需等待冷却。
        # 提权后会更新为当前累计值加间隔，并不是一直为 0。
        self.next_resume_priority_tokens = 0

    def reorder_prefill(self, prefill_reqs: List["InferReq"]) -> List["InferReq"]:
        # 先保留父类的高优先级分组及 HRRN 排序，再尝试额外提升一个普通请求。
        ordered = super().reorder_prefill(prefill_reqs)
        if self._promoted_max_wait_this_step:
            return ordered
        # 本后端累计提交执行的 prefill token 数，用作工作量时钟，不是墙上时间。
        processed = self.backend.processed_prefill_tokens
        if processed < self.next_resume_priority_tokens:
            return ordered

        # 提权最多到普通队列头部，不能越过 infer_high_priority < 0 的内部高优先级请求。
        first_normal = next((index for index, req in enumerate(ordered) if infer_priority(req) >= 0), len(ordered))
        # early 按最近一次发页、deferred 按最近一次实际计算累计等待；仅命中缓存不计为进展。
        oldest = min(
            (
                (req.pd_resume_processed_tokens, req.req_id, index)
                for index, req in enumerate(ordered)
                if index >= first_normal
                and req.pd_resume_processed_tokens is not None
                and 0 < req.cur_kv_len < req.shm_req.input_len
            ),
            default=None,
        )
        if oldest is not None:
            last_progress_tokens, _, index = oldest
            # 用四个 batch token 上限的工作量同时限制请求等待门槛和相邻两次提权的间隔。
            # 这不等于固定经过四轮调度：每轮实际提交的 token 数可能不足 batch_max_tokens。
            interval = 4 * self.backend.batch_max_tokens
            if processed - last_progress_tokens >= interval:
                ordered.insert(first_normal, ordered.pop(index))
                self._last_promoted_req_id = ordered[first_normal].req_id
                # 本次调整顺序后就进入冷却，不等待请求实际执行；没有合格候选时不更新门槛。
                self.next_resume_priority_tokens = processed + interval
        return ordered


class AdaptiveHRRNPrefillStrategy(HRRNResumePrefillStrategy):
    """HRRN + overdue continuation anti-starvation paired with quadratic budget adaptive chunking."""

    use_adaptive_chunk_budget = True

    def __init__(self, backend):
        super().__init__(backend)
        self._chunk_planner = None

    @property
    def chunk_planner(self):
        if self._chunk_planner is None:
            from lightllm.server.router.req_queue.adaptive_chunk import AdaptiveChunkBudgetPlanner

            args = self.backend.args
            batch_max = getattr(self.backend, "batch_max_tokens", None) or getattr(args, "batch_max_tokens", None) or 8192
            chunk_size = getattr(args, "chunked_prefill_size", None) or batch_max
            page_size = getattr(args, "page_size", None) or 256
            self._chunk_planner = AdaptiveChunkBudgetPlanner(
                chunked_prefill_size=chunk_size,
                batch_max_tokens=batch_max,
                page_size=page_size,
            )
        return self._chunk_planner


class SLASRPTPrefillStrategy(PrefillQueueStrategy):
    """4-tier deadline-aware SRPT prefill scheduler (opt-in via ``sla_srpt``).

    Tiers for normal requests (negative ``infer_high_priority`` always stays strictly first):
      - Tier 0 (Hard-deadline anti-180s-timeout): requests with ``wait + est_rem >= hard_deadline_s``
        (default 80s), rate-limited to 1 promotion every ``hard_deadline_interval_batches`` batches
        so monsters never hit the 180s PD timeout and never convoy-starve short requests.
      - Tier 1 (Salvageable urgent S/M/L): ``0 <= slack < urgent_slack`` for S/M/L SLA buckets,
        ordered by shortest remaining tokens (SRPT) to maximize SLA-passing completions.
      - Tier 2 (Feasible S/M/L): ``slack >= urgent_slack``, ordered by SRPT.
      - Tier 3 (Infeasible monsters): ``slack < 0``, ordered by shortest remaining tokens (preventing
        convoy collapse while Tier 0 guarantees bounded tail completion).
    """

    def __init__(self, backend):
        super().__init__(backend)
        self.hard_deadline_s = _read_pos_float_env("LIGHTLLM_SLA_SRPT_HARD_DEADLINE_S", 80.0)
        self.hard_deadline_interval_batches = _read_pos_float_env(
            "LIGHTLLM_SLA_SRPT_HARD_DEADLINE_INTERVAL_BATCHES", 2.0
        )
        self.est_rank_tok_per_sec = _read_pos_float_env("LIGHTLLM_SLA_SRPT_RANK_TOK_PER_SEC", 18_000.0)
        self.quad_cost_per_100k = _read_nonneg_float_env("LIGHTLLM_SLA_SRPT_QUAD_PER_100K", 0.10)
        # SLA_v2 TTFT budgets (b_i), safety guards (g_i), and urgency slack thresholds (u_i).
        self.short_max_tokens = 32_768
        self.med_max_tokens = 131_072
        self.short_budget_s = _read_pos_float_env("LIGHTLLM_SLA_SRPT_SHORT_BUDGET_S", 5.0)
        self.med_budget_s = _read_pos_float_env("LIGHTLLM_SLA_SRPT_MED_BUDGET_S", 10.0)
        self.long_budget_s = _read_pos_float_env("LIGHTLLM_SLA_SRPT_LONG_BUDGET_S", 30.0)
        self.short_guard_s = _read_nonneg_float_env("LIGHTLLM_SLA_SRPT_SHORT_GUARD_S", 0.5)
        self.med_guard_s = _read_nonneg_float_env("LIGHTLLM_SLA_SRPT_MED_GUARD_S", 1.0)
        self.long_guard_s = _read_nonneg_float_env("LIGHTLLM_SLA_SRPT_LONG_GUARD_S", 2.0)
        self.short_urgent_slack_s = _read_nonneg_float_env("LIGHTLLM_SLA_SRPT_SHORT_URGENT_SLACK_S", 1.5)
        self.med_urgent_slack_s = _read_nonneg_float_env("LIGHTLLM_SLA_SRPT_MED_URGENT_SLACK_S", 2.5)
        self.long_urgent_slack_s = _read_nonneg_float_env("LIGHTLLM_SLA_SRPT_LONG_URGENT_SLACK_S", 5.0)
        self.next_hard_deadline_tokens = 0
        # Track the last promoted hard-deadline req and its cur_kv_len so cooldown is only
        # charged once the promoted req actually makes progress (not skipped by YoCo/coalesce).
        self._pending_hard_deadline_req_id = None
        self._pending_hard_deadline_kv_len = -1
        self._last_promoted_req_id = None

    def _sync_tp_now(self, now: float) -> float:
        """Ensure TP peers inside the same DP replica observe an identical scheduling timestamp."""
        return _sync_tp_scheduling_now(self.backend, now)

    @staticmethod
    def _get_arrival_monotonic_time(req: "InferReq", now: float) -> float:
        if hasattr(req, "arrival_monotonic_time"):
            return float(req.arrival_monotonic_time)
        # Prefer the router's shared monotonic arrival timestamp so router late-binding wait is preserved
        # and all TP peers observe the exact same arrival timestamp.
        shared_ts = getattr(req.shm_req, "router_arrival_time", 0.0)
        if shared_ts and float(shared_ts) > 0.0:
            req.arrival_monotonic_time = float(shared_ts)
        else:
            req.arrival_monotonic_time = now
        return float(req.arrival_monotonic_time)

    def _estimate_remaining_service_s(self, req: "InferReq", rem_toks: int) -> float:
        if rem_toks <= 0:
            return 0.0
        prefix = max(0, int(req.cur_kv_len))
        quad_factor = 1.0 + self.quad_cost_per_100k * (prefix + 0.5 * rem_toks) / 100_000.0
        return (float(rem_toks) / self.est_rank_tok_per_sec) * quad_factor

    def _sla_params(self, input_len: int):
        if input_len <= self.short_max_tokens:
            return self.short_budget_s, self.short_guard_s, self.short_urgent_slack_s
        if input_len <= self.med_max_tokens:
            return self.med_budget_s, self.med_guard_s, self.med_urgent_slack_s
        return self.long_budget_s, self.long_guard_s, self.long_urgent_slack_s

    def reorder_prefill(self, prefill_reqs: List["InferReq"], *, now_s: float | None = None) -> List["InferReq"]:
        self._last_promoted_req_id = None
        high_priority_reqs = [req for req in prefill_reqs if infer_priority(req) < 0]
        normal_reqs = [req for req in prefill_reqs if infer_priority(req) >= 0]
        if not normal_reqs:
            return high_priority_reqs

        now = self._sync_tp_now(time.monotonic()) if now_s is None else float(now_s)
        processed_prefill_tokens = getattr(self.backend, "processed_prefill_tokens", 0) or 0

        # Check if a previously promoted Tier-0 req actually advanced (or finished/left queue).
        if self._pending_hard_deadline_req_id is not None:
            pending_req = next((r for r in normal_reqs if r.req_id == self._pending_hard_deadline_req_id), None)
            if pending_req is None or pending_req.cur_kv_len > self._pending_hard_deadline_kv_len:
                args = getattr(self.backend, "args", None)
                batch_max = (
                    getattr(self.backend, "batch_max_tokens", None)
                    or getattr(args, "batch_max_tokens", None)
                    or getattr(args, "chunked_prefill_size", None)
                    or 8192
                )
                interval = max(1, int(round(self.hard_deadline_interval_batches * batch_max)))
                self.next_hard_deadline_tokens = processed_prefill_tokens + interval
                self._pending_hard_deadline_req_id = None
                self._pending_hard_deadline_kv_len = -1

        hard_deadline_candidates = []
        tier_entries = []

        for req in normal_reqs:
            arrival_t = self._get_arrival_monotonic_time(req, now)
            wait_s = max(0.0, now - arrival_t)
            rem_toks = remaining_prefill_tokens(req)
            est_rem_s = self._estimate_remaining_service_s(req, rem_toks)
            budget_s, guard_s, urgent_slack_s = self._sla_params(int(req.shm_req.input_len))
            slack_s = (budget_s - guard_s - wait_s) - est_rem_s

            if rem_toks > 0 and (wait_s + est_rem_s) >= self.hard_deadline_s:
                # Order overdue candidates strictly by most overdue (wait + est_rem), then oldest arrival & req_id.
                hard_deadline_candidates.append((-(wait_s + est_rem_s), arrival_t, req.req_id, req))

            if slack_s < 0.0:
                tier = 3
                sort_key = (tier, rem_toks, arrival_t, req.req_id)
            elif slack_s < urgent_slack_s:
                tier = 1
                sort_key = (tier, rem_toks, slack_s, req.req_id)
            else:
                tier = 2
                sort_key = (tier, rem_toks, arrival_t, req.req_id)
            tier_entries.append((sort_key, req))

        tier_entries.sort(key=lambda item: item[0])
        ordered_normal = [req for _, req in tier_entries]

        # Tier 0: rate-limited hard-deadline promotion to prevent 180s PD timeouts without convoying.
        if hard_deadline_candidates and (
            self._pending_hard_deadline_req_id is not None
            or processed_prefill_tokens >= self.next_hard_deadline_tokens
        ):
            hard_deadline_candidates.sort(key=lambda item: item[:3])
            promoted_req = hard_deadline_candidates[0][3]
            try:
                idx = ordered_normal.index(promoted_req)
                if idx > 0:
                    ordered_normal.insert(0, ordered_normal.pop(idx))
            except ValueError:
                pass
            self._pending_hard_deadline_req_id = promoted_req.req_id
            self._pending_hard_deadline_kv_len = promoted_req.cur_kv_len
            self._last_promoted_req_id = promoted_req.req_id

        high_priority_reqs.extend(ordered_normal)
        return high_priority_reqs


class AdaptiveSLASRPTPrefillStrategy(SLASRPTPrefillStrategy):
    """4-tier SLA-SRPT ordering paired with calibrated quadratic budget adaptive chunking."""

    use_adaptive_chunk_budget = True

    def __init__(self, backend):
        super().__init__(backend)
        self._chunk_planner = None

    @property
    def chunk_planner(self):
        if self._chunk_planner is None:
            from lightllm.server.router.req_queue.adaptive_chunk import AdaptiveChunkBudgetPlanner

            args = self.backend.args
            batch_max = getattr(self.backend, "batch_max_tokens", None) or getattr(args, "batch_max_tokens", None) or 8192
            chunk_size = getattr(args, "chunked_prefill_size", None) or batch_max
            page_size = getattr(args, "page_size", None) or 256
            self._chunk_planner = AdaptiveChunkBudgetPlanner(
                chunked_prefill_size=chunk_size,
                batch_max_tokens=batch_max,
                page_size=page_size,
            )
        return self._chunk_planner


class CacheSRPTPrefillStrategy(PrefillQueueStrategy):
    """Cache-preserving shortest-uncached-first prefill scheduler (opt-in via ``cache_srpt``).

    Orders normal requests by shortest remaining uncached tokens first, breaking ties in favor
    of requests with a longer already-cached prefix (``-cur_kv_len``) so warm multi-turn
    requests execute while their HBM prefix is still resident instead of being displaced by
    cold turn-0 prompts. Negative ``infer_high_priority`` requests remain strictly first.

    A rate-limited anti-timeout guard (``LIGHTLLM_CACHE_SRPT_MAX_WAIT_S``, default 90.0s,
    ``0`` to disable) promotes the oldest overdue request and charges cooldown only after
    that request actually advances ``cur_kv_len`` (preventing PD WRITE-task timeout).
    """

    def __init__(self, backend):
        super().__init__(backend)
        self.max_wait_s = _read_nonneg_float_env("LIGHTLLM_CACHE_SRPT_MAX_WAIT_S", 90.0)
        self.max_wait_interval_batches = _read_pos_float_env(
            "LIGHTLLM_CACHE_SRPT_MAX_WAIT_INTERVAL_BATCHES", 2.0
        )
        self.next_max_wait_tokens = 0
        self._pending_promoted_req_id = None
        self._pending_promoted_kv_len = -1
        self._last_promoted_req_id = None

    def _sync_tp_now(self, now: float) -> float:
        return _sync_tp_scheduling_now(self.backend, now)

    @staticmethod
    def _get_arrival_monotonic_time(req: "InferReq", now: float, single_node: bool) -> float:
        if hasattr(req, "arrival_monotonic_time"):
            return float(req.arrival_monotonic_time)
        shared_ts = getattr(req.shm_req, "router_arrival_time", 0.0) if single_node else 0.0
        if shared_ts and float(shared_ts) > 0.0:
            req.arrival_monotonic_time = float(shared_ts)
        else:
            req.arrival_monotonic_time = now
        return float(req.arrival_monotonic_time)

    def reorder_prefill(self, prefill_reqs: List["InferReq"], *, now_s: float | None = None) -> List["InferReq"]:
        self._last_promoted_req_id = None
        high_priority_reqs = [req for req in prefill_reqs if infer_priority(req) < 0]
        normal_reqs = [req for req in prefill_reqs if infer_priority(req) >= 0]
        if not normal_reqs:
            return high_priority_reqs

        max_wait_s = self.max_wait_s
        now = (
            (self._sync_tp_now(time.monotonic()) if now_s is None else float(now_s))
            if max_wait_s > 0.0
            else 0.0
        )
        single_node = int(getattr(self.backend, "nnodes", 1) or 1) == 1
        processed_prefill_tokens = getattr(self.backend, "processed_prefill_tokens", 0) or 0

        if max_wait_s > 0.0 and self._pending_promoted_req_id is not None:
            pending_req = next((r for r in normal_reqs if r.req_id == self._pending_promoted_req_id), None)
            if pending_req is None or pending_req.cur_kv_len > self._pending_promoted_kv_len:
                args = getattr(self.backend, "args", None)
                batch_max = (
                    getattr(self.backend, "batch_max_tokens", None)
                    or getattr(args, "batch_max_tokens", None)
                    or getattr(args, "chunked_prefill_size", None)
                    or 8192
                )
                interval = max(1, int(round(self.max_wait_interval_batches * batch_max)))
                self.next_max_wait_tokens = processed_prefill_tokens + interval
                self._pending_promoted_req_id = None
                self._pending_promoted_kv_len = -1

        overdue_candidates = []
        if max_wait_s > 0.0:
            for req in normal_reqs:
                arrival_t = self._get_arrival_monotonic_time(req, now, single_node)
                if req.cur_kv_len < req.shm_req.input_len and (now - arrival_t) >= max_wait_s:
                    overdue_candidates.append(
                        (0 if req.pd_resume_processed_tokens is not None else 1, arrival_t, req.req_id, req)
                    )

        normal_reqs.sort(
            key=lambda req: (
                remaining_prefill_tokens(req),
                -int(req.cur_kv_len),
                req.req_id,
            )
        )

        if overdue_candidates and (
            self._pending_promoted_req_id is not None
            or processed_prefill_tokens >= self.next_max_wait_tokens
        ):
            overdue_candidates.sort(key=lambda item: item[:3])
            promoted_req = overdue_candidates[0][3]
            idx = normal_reqs.index(promoted_req)
            if idx > 0:
                normal_reqs.insert(0, normal_reqs.pop(idx))
            self._pending_promoted_req_id = promoted_req.req_id
            self._pending_promoted_kv_len = promoted_req.cur_kv_len
            self._last_promoted_req_id = promoted_req.req_id

        high_priority_reqs.extend(normal_reqs)
        return high_priority_reqs
