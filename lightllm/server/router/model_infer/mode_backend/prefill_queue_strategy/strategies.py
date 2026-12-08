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

    def reorder_prefill(self, prefill_reqs: List["InferReq"]) -> List["InferReq"]:
        high_priority_reqs = [req for req in prefill_reqs if infer_priority(req) < 0]
        normal_reqs = [req for req in prefill_reqs if infer_priority(req) >= 0]
        processed_prefill_tokens = self.backend.processed_prefill_tokens
        max_wait_s = self.max_wait_s
        base_credit_tokens = self.base_credit_tokens
        now = time.monotonic() if max_wait_s > 0.0 else 0.0
        self._promoted_max_wait_this_step = False

        def hrrn_key(req: "InferReq"):
            # 首次参与 HRRN 普通请求排序时记录 aging 起点，后续轮次保留该快照。
            if not hasattr(req, "arrival_processed_prefill_tokens"):
                req.arrival_processed_prefill_tokens = processed_prefill_tokens
            if max_wait_s > 0.0 and not hasattr(req, "arrival_monotonic_time"):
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
