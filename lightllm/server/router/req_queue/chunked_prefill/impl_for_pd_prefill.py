import os
import time
import uuid
from collections import Counter
from typing import Tuple
from ...batch import Batch, Req
from ...pd_kv_stage import StagedReservation
from lightllm.server.router.req_queue.base_queue import BaseQueue
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class PDPrefillQueue(BaseQueue):
    _ADMISSION_LOOKAHEAD = 8
    _bypass_limit = 1
    _bypass_age = 0.0
    _bypass_count = 0
    _backfill_chunks = 1
    _multi_count = 0
    _stats = None
    stage = None

    def __init__(self, args, router, dp_index, dp_size_in_node) -> None:
        super().__init__(args, router, dp_index, dp_size_in_node)
        self._bypassed_request_id = None
        limit = int(os.getenv("LIGHTLLM_PD_STAGED_KV_TOKENS", "0"))
        if limit:
            self.stage = StagedReservation(
                limit, args, self.max_total_tokens, adaptive=os.getenv("LIGHTLLM_PD_ADAPTIVE_STAGE") == "1"
            )
        backfill = os.getenv("LIGHTLLM_PD_BOUNDED_BACKFILL")
        if backfill == "short8":
            # A long head may already have waited several seconds when it
            # reaches the front. Bound bypasses by count, independent of age.
            # Never change KV or slot admission, or bypass a priority head.
            self._ADMISSION_LOOKAHEAD = 48
            self._bypass_limit = 8
            self._bypass_age = 0.0
        elif backfill == "1":
            self._ADMISSION_LOOKAHEAD = 32
            self._bypass_limit = 4
            self._bypass_age = 5.0
        chunks = os.getenv("LIGHTLLM_PD_BACKFILL_CHUNKS", "1")
        if chunks not in ("1", "2", "4"):
            raise ValueError("LIGHTLLM_PD_BACKFILL_CHUNKS must be 1, 2 or 4")
        self._backfill_chunks = int(chunks)
        if os.getenv("LIGHTLLM_PD_ADMISSION_STATS") == "1":
            self._stats = Counter()
            self._waiting = Counter()
            self._sample_time = time.monotonic()
            self._next_stats = time.monotonic() + 30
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
        staged = (
            not ok_token_num
            and self.stage is not None
            and self.stage.permits(req, estimated_peak_token_num, self.max_total_tokens)
        )
        batch_req_num += 1
        ok_req_num = batch_req_num <= self.running_max_req_size

        if (ok_token_num or staged) and ok_req_num:
            if staged:
                self.stage.used = True
                self._observe("stage_admit")
                self._observe("stage_extra_tokens", a_len + b_len)
            self.router.shared_token_load.set_estimated_peak_token_count(estimated_peak_token_num, self.dp_index)
            self.router.shared_token_load.set_dynamic_max_load(
                min(1.0, estimated_peak_token_num / self.max_total_tokens),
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

    def _observe(self, event, count=1):
        if self._stats is not None:
            self._stats[event] += count

    def _charge_wait(self, now):
        # Integral of post-admission queue depth. This is sampled time, not a
        # counterfactual latency saving. Aborts between ticks can add one tick.
        elapsed_us = round((now - self._sample_time) * 1e6)
        for cause, count in self._waiting.items():
            self._stats[cause] += elapsed_us * count
        self._waiting.clear()
        self._sample_time = now

    def _sample_wait(self, count, peak):
        if not self.waiting_req_list:
            return
        if count >= self.running_max_req_size:
            self._waiting["slot_wait_us"] = len(self.waiting_req_list)
            return
        # get_tuple_tokens has no admission side effects. Never use
        # _can_add_new_req for diagnostic probes; it updates shared load.
        busy = self.is_busy()
        remaining = self.max_total_tokens - peak
        for req in self.waiting_req_list:
            need = sum(req.get_tuple_tokens(busy, self.router.router_statics.ema_req_out_len))
            if need >= remaining and not (
                self.stage is not None and self.stage.permits(req, peak + need, self.max_total_tokens)
            ):
                self._waiting["own_kv_wait_us"] += 1
            elif (miss := req.input_len - req.get_host_cache_match_len()) <= self.args.chunked_prefill_size:
                self._waiting["fits_one_chunk_wait_us"] += 1
            else:
                self._waiting["fits_long_wait_us"] += 1
                # Subsets of fits_long. Keep them out of the exclusive wait_us totals.
                if miss <= 2 * self.args.chunked_prefill_size:
                    self._waiting["fits_long_2_chunks_us"] += 1
                elif miss <= 4 * self.args.chunked_prefill_size:
                    self._waiting["fits_long_3_4_chunks_us"] += 1

    def _can_bypass(self, head):
        if head.sample_params.high_priority_request:
            self._observe("priority_head")
            return False
        if self._bypassed_request_id != head.request_id:
            self._bypassed_request_id = head.request_id
            self._bypass_count = 0
            self._multi_count = 0
        if self._bypass_count >= self._bypass_limit:
            self._observe("limit_reached")
            return False
        if self._bypass_age and time.monotonic() - head.router_arrival_time >= self._bypass_age:
            self._observe("age_guard")
            return False
        return True

    def _backfill_candidates(self, waiting, start, stop):
        # Always try the original FIFO one-chunk path first. Limit secondary
        # bypasses per blocked head, counting them against the same total cap.
        chunk = self.args.chunked_prefill_size
        extra = self._backfill_chunks > 1 and self._multi_count < 2
        candidates = []
        for index in range(start, stop):
            req = waiting[index]
            miss = req.input_len - req.get_host_cache_match_len()
            if miss <= chunk:
                yield index, False
            elif extra and miss <= chunk * self._backfill_chunks and req.sample_params.max_new_tokens == 1:
                candidates.append((miss, index))
        for _, index in sorted(candidates):
            yield index, True

    def generate_new_batch(self, current_batch: Batch):
        # 即使调度容量已满，也要先清理 abort 请求，避免继续占用共享请求槽位。
        self.filter_aborted_reqs()
        if self._stats is not None:
            self._charge_wait(time.monotonic())
        if self._stats is not None and time.monotonic() >= self._next_stats:
            logger.info("PD admission dp=%d interval_counts=%s", self.dp_index, dict(self._stats))
            self._stats.clear()
            self._next_stats = time.monotonic() + 30
        peak = None
        if self.stage is not None and (self.waiting_req_list or self.stage.request_id is not None):
            peak = self._caclu_batch_estimated_peak_token_num(current_batch)
            self.stage.update(current_batch, self, peak, time.monotonic())
        if not self.waiting_req_list:
            return None

        # 如果当前已经被调度的请求数量超过了上限，直接不调度新的请求了。
        exist_req_num = self.get_batch_dp_req_size(current_batch)
        if exist_req_num >= self.running_max_req_size:
            self._observe("req_limit")
            if self._stats is not None:
                self._sample_wait(exist_req_num, 0)
            return None

        estimated_peak_token_num = (
            peak if peak is not None else self._caclu_batch_estimated_peak_token_num(current_batch)
        )
        batch_req_num = exist_req_num

        can_run_list = []
        waiting_queue = self.waiting_req_list
        for req in waiting_queue:
            ok_insert, next_peak, next_count = self._can_add_new_req(req, estimated_peak_token_num, batch_req_num)
            if not ok_insert:
                self._observe("req_limit" if batch_req_num >= self.running_max_req_size else "kv_limit")
                break
            estimated_peak_token_num, batch_req_num = next_peak, next_count
            can_run_list.append(req)

        first_waiting = len(can_run_list)
        if (
            first_waiting < len(waiting_queue)
            and batch_req_num < self.running_max_req_size
            and self.args.enable_cpu_cache
            and self.args.prefill_queue_strategy in ("hrrn_resume", "cache_srpt")
            and not self.args.diverse_mode
        ):
            blocked = waiting_queue[first_waiting]
            if self._can_bypass(blocked):
                # At most one backfill per scheduling iteration. Always recheck capacity.
                search_end = min(first_waiting + 1 + self._ADMISSION_LOOKAHEAD, len(waiting_queue))
                for index, multi in self._backfill_candidates(waiting_queue, first_waiting + 1, search_end):
                    req = waiting_queue[index]
                    ok_insert, next_peak, next_count = self._can_add_new_req(
                        req, estimated_peak_token_num, batch_req_num
                    )
                    if ok_insert:
                        estimated_peak_token_num, batch_req_num = next_peak, next_count
                        self._bypass_count += 1
                        if multi:
                            self._multi_count += 1
                            self._observe("backfill_multi")
                        self._observe("backfill")
                        can_run_list.append(waiting_queue.pop(index))
                        break

        self.waiting_req_list = waiting_queue[first_waiting:]
        if self._stats is not None:
            self._sample_wait(batch_req_num, estimated_peak_token_num)
        if can_run_list:
            if self._stats is not None:
                now = time.monotonic()
                self._observe("selected", len(can_run_list))
                for req in can_run_list:
                    req._pd_admission = (now, self._stats)
                    wait = now - req.router_arrival_time
                    self._observe("wait_ms", round(1000 * wait))
                    self._observe("wait_ge_10s" if wait >= 10 else "wait_ge_1s" if wait >= 1 else "wait_lt_1s")
            return Batch(uuid.uuid4().int, can_run_list, dp_size_in_node=self.dp_size_in_node)
        return None

    def _calcu_batch_token_load_batch_not_none(self, current_batch: Batch):

        estimated_peak_token_num = self._caclu_batch_estimated_peak_token_num(current_batch)

        return (estimated_peak_token_num, min(1.0, estimated_peak_token_num / self.max_total_tokens))
