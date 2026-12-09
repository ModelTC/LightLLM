import os
import uuid
from typing import Tuple
from ...batch import Batch, Req
from lightllm.server.router.req_queue.base_queue import BaseQueue
from lightllm.server.router.req_queue.dp_base_queue import (
    estimate_req_remaining_runnable_tokens,
    get_dp_late_binding_token_cap,
    is_dp_late_binding_enabled,
)
from lightllm.utils.log_utils import init_logger


logger = init_logger(__name__)


class PDPrefillQueue(BaseQueue):
    _ADMISSION_LOOKAHEAD = 8

    def __init__(self, args, router, dp_index, dp_size_in_node) -> None:
        super().__init__(args, router, dp_index, dp_size_in_node)
        self._bypassed_request_id = None
        self._late_binding_enabled = (
            is_dp_late_binding_enabled() and self.dp_size_in_node > 1 and getattr(args, "run_mode", None) == "prefill"
        )
        self._late_binding_token_cap = get_dp_late_binding_token_cap(args) if self._late_binding_enabled else 0
        logger.info(
            "PD prefill requests normally generate only one output token; "
            "estimate peak KV usage by summing each request's a_len + b_len, "
            "including page alignment, MTP and asynchronous exit reserves"
        )

    # @calculate_time(show=True, min_cost_ms=0.1)
    def _can_add_new_req(self, req: Req, estimated_peak_token_num: int, batch_req_num: int) -> Tuple[bool, int, int]:
        # 与已有 batch 使用相同的请求容量估算，确保新请求准入也计入分页、MTP 和异步退出所需的余量。
        a_len, b_len = req.get_tuple_tokens(self.is_busy(), self.router.router_statics.ema_req_out_len)
        estimated_peak_token_num = estimated_peak_token_num + (a_len + b_len)
        ok_token_num = estimated_peak_token_num < self.max_total_tokens
        batch_req_num += 1
        ok_req_num = batch_req_num <= self.running_max_req_size

        if ok_token_num and ok_req_num:
            self.router.shared_token_load.set_estimated_peak_token_count(estimated_peak_token_num, self.dp_index)
            self.router.shared_token_load.set_dynamic_max_load(
                estimated_peak_token_num / self.max_total_tokens,
                self.dp_index,
            )
            return True, estimated_peak_token_num, batch_req_num
        else:
            return False, None, None

    def _caclu_batch_estimated_peak_token_num(self, batch: Batch):
        is_busy = self.is_busy()
        estimated_peak_token_num = 0
        if batch is not None:
            for req in batch.reqs:
                if req.sample_params.suggested_dp_index == self.dp_index:
                    # PD prefill 请求通常只生成一个 token，其 KV 占用不会像 decode 请求一样持续增长，
                    # 因此直接累加每个请求的 a_len + b_len，作为整个 batch 的峰值容量估算。
                    # get_tuple_tokens 会结合当前输出长度和 KV 长度估算请求容量，并统一计入分页对齐、
                    # 两轮 MTP 以及 stop_str 等异步操作造成的退出延迟所需的余量，具体计算见该方法。
                    a_len, b_len = req.get_tuple_tokens(is_busy, self.router.router_statics.ema_req_out_len)
                    estimated_peak_token_num = estimated_peak_token_num + (a_len + b_len)

        return estimated_peak_token_num

    # @calculate_time(show=True, min_cost_ms=10)
    def generate_new_batch(self, current_batch: Batch):
        # 即使调度容量已满，也要先清理 abort 请求，避免继续占用共享请求槽位。
        self.filter_aborted_reqs()
        if not self.waiting_req_list:
            return None

        # 如果当前已经被调度的请求数量超过了上限，直接不调度新的请求了。
        exist_req_num = self.get_batch_dp_req_size(current_batch)
        if exist_req_num >= self.running_max_req_size:
            return None

        estimated_peak_token_num = self._caclu_batch_estimated_peak_token_num(current_batch)
        batch_req_num = exist_req_num
        late_binding_enabled = getattr(self, "_late_binding_enabled", False)
        late_binding_token_cap = getattr(self, "_late_binding_token_cap", 0)
        admitted_runnable_tokens = 0
        if late_binding_enabled and current_batch is not None:
            for req in current_batch.reqs:
                if req.sample_params.suggested_dp_index == self.dp_index:
                    admitted_runnable_tokens += estimate_req_remaining_runnable_tokens(req)

        can_run_list = []

        waiting_queue = self.waiting_req_list

        for req in waiting_queue:
            same_group_as_prev = (
                bool(can_run_list)
                and getattr(req, "group_req_id", None) is not None
                and getattr(req, "group_req_id", None) == getattr(can_run_list[-1], "group_req_id", None)
            )
            if (
                late_binding_enabled
                and not same_group_as_prev
                and not req.sample_params.high_priority_request
                and (exist_req_num > 0 or len(can_run_list) > 0)
                and admitted_runnable_tokens >= late_binding_token_cap
            ):
                break
            ok_insert, next_peak, next_count = self._can_add_new_req(
                req=req, estimated_peak_token_num=estimated_peak_token_num, batch_req_num=batch_req_num
            )
            if not ok_insert:
                break
            estimated_peak_token_num, batch_req_num = next_peak, next_count
            if late_binding_enabled:
                admitted_runnable_tokens += estimate_req_remaining_runnable_tokens(req)
            can_run_list.append(req)

        first_waiting = len(can_run_list)
        effective_strategy = os.getenv("LIGHTLLM_PREFILL_QUEUE_STRATEGY", "").strip() or self.args.prefill_queue_strategy
        late_binding_capped = (
            late_binding_enabled
            and (exist_req_num > 0 or len(can_run_list) > 0)
            and admitted_runnable_tokens >= late_binding_token_cap
        )
        if (
            first_waiting < len(waiting_queue)
            and batch_req_num < self.running_max_req_size
            and not late_binding_capped
            and self.args.enable_cpu_cache
            and effective_strategy in ("hrrn_resume", "adaptive_hrrn", "sla_srpt", "adaptive_sla_srpt")
            and not self.args.diverse_mode
        ):
            blocked = waiting_queue[first_waiting]
            if not blocked.sample_params.high_priority_request and blocked.request_id != self._bypassed_request_id:
                # Each blocked head can yield once to a request with at most one chunk of prefill work.
                search_end = min(first_waiting + 1 + self._ADMISSION_LOOKAHEAD, len(waiting_queue))
                for index in range(first_waiting + 1, search_end):
                    req = waiting_queue[index]
                    host_len = req.get_host_cache_match_len()
                    if req.input_len - host_len > self.args.chunked_prefill_size:
                        continue
                    ok_insert, _, _ = self._can_add_new_req(req, estimated_peak_token_num, batch_req_num)
                    if ok_insert:
                        self._bypassed_request_id = blocked.request_id
                        can_run_list.append(waiting_queue.pop(index))
                        break

        self.waiting_req_list = waiting_queue[first_waiting:]
        if can_run_list:
            return Batch(uuid.uuid4().int, can_run_list, dp_size_in_node=self.dp_size_in_node)
        return None

    def _calcu_batch_token_load_batch_not_none(self, current_batch: Batch):

        estimated_peak_token_num = self._caclu_batch_estimated_peak_token_num(current_batch)

        return (estimated_peak_token_num, estimated_peak_token_num / self.max_total_tokens)
