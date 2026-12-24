import uuid
import numpy as np
from ...batch import Batch, Req
from lightllm.server.router.req_queue.base_queue import BaseQueue


class ChunkedPrefillQueue(BaseQueue):
    def _init_cache_list(self, current_batch: Batch, is_busy):
        if current_batch is not None:
            self.cache_len_list = [
                req.get_tuple_tokens(is_busy, self.router.router_statics.ema_req_out_len)
                for req in current_batch.reqs
                if req.sample_params.suggested_dp_index == self.dp_index
            ]
        else:
            self.cache_len_list = []
        return

    # @calculate_time(show=True, min_cost_ms=0.1)
    def _can_add_new_req(self, req: Req, is_busy):
        self.cache_len_list.append(
            req.get_tuple_tokens(is_busy, self.router.router_statics.ema_req_out_len)
        )  # hard to analysis
        self.cache_len_list.sort(key=lambda x: -x[1])

        left_out_len_array = np.array([e[1] for e in self.cache_len_list])
        has_run_len_array = np.array([e[0] for e in self.cache_len_list])
        cum_run_len_array = np.cumsum(has_run_len_array)
        size_array = np.arange(1, len(self.cache_len_list) + 1, 1)

        need_max_token_num = (left_out_len_array * size_array + cum_run_len_array).max()
        ok_token_num = need_max_token_num < self.max_total_tokens

        ok_req_num = len(self.cache_len_list) <= self.running_max_req_size

        if ok_token_num and ok_req_num:
            self.router.shared_token_load.set_estimated_peak_token_count(need_max_token_num, self.dp_index)
            self.router.shared_token_load.set_dynamic_max_load(
                need_max_token_num / self.max_total_tokens,
                self.dp_index,
            )
            return True
        else:
            return False

    @staticmethod
    def _estimate_peak_token_num(cache_len_list):
        if not cache_len_list:
            return 0
        cache_len_list.sort(key=lambda x: -x[1])
        left_out_len_array = np.array([e[1] for e in cache_len_list])
        has_run_len_array = np.array([e[0] for e in cache_len_list])
        cum_run_len_array = np.cumsum(has_run_len_array)
        size_array = np.arange(1, len(cache_len_list) + 1, 1)
        return int((left_out_len_array * size_array + cum_run_len_array).max())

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

        is_busy = self.is_busy()

        self._init_cache_list(current_batch, is_busy)
        waiting_queue = self.waiting_req_list
        can_admit_count = min(len(waiting_queue), self.running_max_req_size - exist_req_num)
        initial_cache_len_list = self.cache_len_list
        first_candidate = waiting_queue[0].get_tuple_tokens(is_busy, self.router.router_statics.ema_req_out_len)
        first_cache = initial_cache_len_list + [first_candidate]
        need_max_token_num = self._estimate_peak_token_num(first_cache)
        if need_max_token_num >= self.max_total_tokens:
            consumed_req_count = 0
            self.cache_len_list = first_cache
        else:
            candidate_tuples = [first_candidate] + [
                req.get_tuple_tokens(is_busy, self.router.router_statics.ema_req_out_len)
                for req in waiting_queue[1:can_admit_count]
            ]

            # Adding a request cannot lower any existing row's peak requirement:
            # earlier rows only gain its has-run length, while later rows also gain
            # one output-length unit. The feasible waiting-queue prefix is therefore
            # monotonic and can be found without recomputing every intermediate prefix.
            all_candidates = initial_cache_len_list + candidate_tuples
            need_max_token_num = self._estimate_peak_token_num(all_candidates)
            if need_max_token_num < self.max_total_tokens:
                consumed_req_count = can_admit_count
                self.cache_len_list = all_candidates
            else:
                low = 1
                high = can_admit_count - 1
                while low < high:
                    mid = (low + high + 1) // 2
                    candidate_cache = initial_cache_len_list + candidate_tuples[:mid]
                    if self._estimate_peak_token_num(candidate_cache) < self.max_total_tokens:
                        low = mid
                    else:
                        high = mid - 1
                consumed_req_count = low
                self.cache_len_list = initial_cache_len_list + candidate_tuples[:consumed_req_count]
                need_max_token_num = self._estimate_peak_token_num(self.cache_len_list)

        can_run_list = waiting_queue[:consumed_req_count]
        new_batch = None
        if can_run_list:
            self.router.shared_token_load.set_estimated_peak_token_count(need_max_token_num, self.dp_index)
            self.router.shared_token_load.set_dynamic_max_load(
                need_max_token_num / self.max_total_tokens,
                self.dp_index,
            )
            new_batch = Batch(uuid.uuid4().int, can_run_list, dp_size_in_node=self.dp_size_in_node)
        self.waiting_req_list = waiting_queue[consumed_req_count:]
        return new_batch

    def _calcu_batch_token_load_batch_not_none(self, current_batch: Batch):
        is_busy = self.is_busy()
        self._init_cache_list(current_batch, is_busy)
        if len(self.cache_len_list) != 0:
            self.cache_len_list.sort(key=lambda x: -x[1])
            left_out_len_array = np.array([e[1] for e in self.cache_len_list])
            has_run_len_array = np.array([e[0] for e in self.cache_len_list])
            cum_run_len_array = np.cumsum(has_run_len_array)
            size_array = np.arange(1, len(self.cache_len_list) + 1, 1)
            need_max_token_num = (left_out_len_array * size_array + cum_run_len_array).max()
        else:
            need_max_token_num = 0

        return (need_max_token_num, need_max_token_num / self.max_total_tokens)
