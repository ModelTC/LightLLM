"""Two-phase KV reservation for single-GPU-per-rank PD prefill.

Only one running continuation per rank may defer its tail. Every other
request is charged in full, including those selected but not dispatched.
Router owns pd_stage_end (0 -> page boundary -> -1). Infer owns pd_stage_ack
(0 -> same boundary, or -1 to decline). Never reuse a boundary on one request.
"""
from typing import Optional


def stage_blocks(req) -> bool:
    """Called by the P worker before scheduling another continuation chunk."""
    shm = req.shm_req
    end = getattr(shm, "pd_stage_end", 0)
    if end <= 0 or shm.pd_stage_ack < 0:
        return False
    if not shm.pd_stage_ack:
        # Cache restore can jump arbitrarily far. Only acknowledge *after*
        # a real forward, with no outstanding prefix restore or partial chunk.
        if (
            getattr(req, "pd_resume_processed_tokens", None) is None
            or req.mm_input_spans
            or req.paused
            or req.hold_kv_len > end
            or req.cur_kv_len > end
            or end % req.args.page_size
            or end >= shm.input_len
        ):
            shm.pd_stage_ack = -1
            return False
        shm.pd_stage_ack = end
    # The cap is page aligned. A fitted sub-chunk cannot exceed the normal end.
    if req.get_chuncked_input_token_len() > end:
        shm.pd_stage_waiting = True
        return True
    return False


class StagedReservation:
    def __init__(self, limit: int, args, capacity: int, *, adaptive: bool = False):
        if limit not in (65536, 131072, 262144, 524288):
            raise ValueError("Unsupported PD staged KV token limit")
        if not (
            args.run_mode == "prefill"
            and args.tp == args.dp
            and args.tp > 0
            and args.nnodes > 0
            and args.dp % args.nnodes == 0
            and not args.diverse_mode
            and not args.disable_chunked_prefill
            and args.pd_decode_allocation_policy == "last_chunk"
            and args.chunked_prefill_size > 0
            and args.page_size > 0
            and args.chunked_prefill_size % args.page_size == 0
            and limit <= capacity // 8
        ):
            raise ValueError("Staged KV requires single-rank chunked LAST_CHUNK prefill and <= 1/8 of KV")
        self.limit = limit
        self.adaptive = adaptive
        self.page = args.page_size
        self.chunk = args.chunked_prefill_size
        self.guard = max(2 * self.chunk, 2 * self.page)
        if self.guard >= self.limit:
            raise ValueError("Staged KV must exceed the safety margin")
        self.request_id: Optional[int] = None
        self.end = 0
        self.deadline = 0.0
        self.used = False
        self.confirmed = False
        self.allowance = 0

    def _reset(self):
        self.request_id = None
        self.used = self.confirmed = False
        self.allowance = 0

    def update(self, batch, queue, peak, now):
        self.allowance = 0
        observe = queue._observe
        if self.request_id is not None:
            # Never hold a reference to a recycled shared slot across ticks.
            r = batch.id_to_reqs.get(self.request_id) if batch is not None else None
            if r is None:
                observe("stage_retired")
                self._reset()
                return
            ready = r.pd_stage_ack == self.end and r.pd_stage_end == self.end
            if ready and not self.confirmed:
                self.confirmed = True
                observe("stage_ack")
            expired = now >= self.deadline
            stop = self.used or expired or r.is_aborted or r.pd_stage_ack < 0 or r.pd_stage_waiting
            if stop:
                # Once extra requests enter, drain naturally. A timeout must
                # never lift the cap while the full remaining batch cannot fit.
                if not self.used or peak + queue.running_max_req_size < queue.max_total_tokens:
                    if r.pd_stage_waiting:
                        observe("stage_boundary")
                    observe("stage_release" if self.used else "stage_unused")
                    r.pd_stage_end = -1
                    self._reset()
                return
            if ready:
                # Reserve all page/MTP/exit overhead and keep two extra chunks free.
                self.allowance = min(self.limit, r.input_len - self.end) - self.guard
            return

        if not queue.waiting_req_list or batch is None or peak + self.limit < queue.max_total_tokens:
            return
        if self.adaptive:
            # Keep the one-shot offer for real pressure. The front request
            # can change after dispatch, so eligibility is checked again later.
            head = queue.waiting_req_list[0]
            if peak + sum(head.get_tuple_tokens(True, 0)) < queue.max_total_tokens:
                return
        best = None
        distance = 0
        for r in batch.reqs:
            if r.sample_params.suggested_dp_index != queue.dp_index:
                continue
            if r.sample_params.max_new_tokens != 1:
                return
            if r.pd_stage_end or r.is_aborted or r.is_paused or r.sample_params.high_priority_request:
                continue
            current = r.shm_cur_kv_len
            if current and r.input_len - current > distance:
                best, distance = r, r.input_len - current
        if best is None:
            return
        offer = self.limit
        if self.adaptive:
            # Leave at least eight full chunks before the stop page. Round
            # available runway DOWN before choosing a whole-page tail.
            runway = (best.input_len // self.page * self.page) - best.shm_cur_kv_len
            offer = min(self.limit, (runway - 8 * self.chunk) // self.page * self.page)
            if offer < max(65536, self.guard + self.page):
                return
            observe("stage_offered_tokens", offer)
        elif distance < self.limit + 4 * self.chunk:
            return
        self.end = (best.input_len - offer) // self.page * self.page
        self.deadline = now + 1.0
        self.request_id = best.request_id
        best.pd_stage_end = self.end
        observe("stage_offer")

    def permits(self, req, peak, capacity):
        return bool(self.allowance and req.sample_params.max_new_tokens == 1 and peak < capacity + self.allowance)
