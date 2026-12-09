"""Coordinated DP=8 YoCo phase batching for Prefill nodes (opt-in).

When ``LIGHTLLM_YOCO_PHASE_BATCHING=1`` is set on a multi-DP Prefill node with
``LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER=1``, all DP ranks coordinate via a
2-int CPU Gloo collective on ``dp_control_group`` before each scheduling tick to
alternate pure **Encoder-Only rounds** (every rank schedules only intermediate
chunks -> ``global_has_decoder == False`` -> ``infer_state.skip_decoder == True``
on all GPUs, skipping layers 21..39 and DSpark prefill completely) with packed
**Decoder rounds** (normal HRRN scheduling packing finishing requests together
across all GPUs).

Safety invariants:
- Strictly opt-in (default OFF -> 100% unchanged).
- ``min_encoder_ranks`` defaults to ``dp_size`` (all DP ranks must have eligible
  intermediate chunks), preventing idle-GPU throughput loss on Encoder-Only rounds.
- ``max_encoder_streak`` defaults to ``1`` (at most one Encoder-Only round before
  a guaranteed Decoder round when final chunks exist), preventing short-request
  starvation.
- ``classify_local_ready_reqs`` is strictly read-only (zero side effects).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import AbstractSet, Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist

from lightllm.distributed.communication_op import all_reduce
from lightllm.utils.envs_utils import is_yoco_skip_intermediate_decoder_enabled
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

YOCO_PHASE_BATCHING_ENV = "LIGHTLLM_YOCO_PHASE_BATCHING"
YOCO_PHASE_MAX_ENCODER_STREAK_ENV = "LIGHTLLM_YOCO_PHASE_MAX_ENCODER_STREAK"
YOCO_PHASE_MIN_ENCODER_RANKS_ENV = "LIGHTLLM_YOCO_PHASE_MIN_ENCODER_RANKS"
YOCO_PHASE_MAX_FINAL_WAIT_MS_ENV = "LIGHTLLM_YOCO_PB_MAX_FINAL_WAIT_MS"
YOCO_PHASE_MIN_INTER_FILL_RATIO_ENV = "LIGHTLLM_YOCO_PB_MIN_INTER_FILL_RATIO"
YOCO_PHASE_TTFT_SLACK_FLUSH_MS_ENV = "LIGHTLLM_YOCO_PB_TTFT_SLACK_FLUSH_MS"
YOCO_PHASE_ENC_VS_DEC_WORK_RATIO_ENV = "LIGHTLLM_YOCO_PB_ENC_VS_DEC_WORK_RATIO"
YOCO_PHASE_PACK_FINALS_ON_DECODER_ENV = "LIGHTLLM_YOCO_PB_PACK_FINALS_ON_DECODER"

# Default SLA_v2 TTFT budgets (seconds) by prompt length bucket for arrival-based slack flushing.
_SLA_SHORT_MAX_TOKENS = 32_768
_SLA_MED_MAX_TOKENS = 131_072
_SLA_SHORT_BUDGET_S = 5.0
_SLA_MED_BUDGET_S = 10.0
_SLA_LONG_BUDGET_S = 30.0
_WEIGHTED_FLAG_HAS_INTER = 1
_WEIGHTED_FLAG_URGENT_FINAL = 2


def _read_nonneg_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = float(raw)
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0, got {raw!r}")
    return val


@dataclass(frozen=True)
class LocalYoCoPhaseStats:
    """Per-DP-rank read-only snapshot of runnable intermediate vs final prefill work."""

    inter_runnable_toks: int
    final_runnable_toks: int
    has_intermediate: bool
    has_final: bool
    oldest_final_wait_ms: float
    has_urgent_final: bool = False
    min_final_slack_ms: Optional[float] = None


def _read_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be boolean (0/1/true/false), got {raw!r}")


def _read_pos_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = int(raw)
    if val <= 0:
        raise ValueError(f"{name} must be > 0, got {raw!r}")
    return val


class YoCoPhaseBatcher:
    """Lockstep DP phase coordinator for Encoder-Only vs Packed-Decoder prefill rounds."""

    def __init__(
        self,
        *,
        dp_size: int,
        max_encoder_streak: int = 3,
        min_encoder_ranks: Optional[int] = None,
        batch_max_tokens: int = 8192,
        max_final_wait_ms: float = 800.0,
        min_inter_fill_ratio: float = 0.75,
        ttft_slack_flush_ms: float = 1500.0,
        enc_vs_dec_work_ratio: float = 0.89,
        pack_finals_on_decoder: bool = False,
    ) -> None:
        if dp_size <= 1:
            raise ValueError(f"YoCoPhaseBatcher requires dp_size > 1, got {dp_size}")
        if max_encoder_streak <= 0:
            raise ValueError(f"max_encoder_streak must be > 0, got {max_encoder_streak}")
        resolved_min = max(1, dp_size - 1) if min_encoder_ranks is None else int(min_encoder_ranks)
        if not (1 <= resolved_min <= dp_size):
            raise ValueError(f"min_encoder_ranks must be in [1, {dp_size}], got {resolved_min}")
        if batch_max_tokens <= 0:
            raise ValueError(f"batch_max_tokens must be > 0, got {batch_max_tokens}")
        if max_final_wait_ms < 0.0:
            raise ValueError(f"max_final_wait_ms must be >= 0, got {max_final_wait_ms}")
        if not (0.0 <= min_inter_fill_ratio <= 1.0):
            raise ValueError(f"min_inter_fill_ratio must be in [0, 1], got {min_inter_fill_ratio}")
        if ttft_slack_flush_ms < 0.0:
            raise ValueError(f"ttft_slack_flush_ms must be >= 0, got {ttft_slack_flush_ms}")
        if not (0.0 <= enc_vs_dec_work_ratio <= 1.0):
            raise ValueError(f"enc_vs_dec_work_ratio must be in [0, 1], got {enc_vs_dec_work_ratio}")
        self.dp_size = int(dp_size)
        self.max_encoder_streak = int(max_encoder_streak)
        self.min_encoder_ranks = resolved_min
        self.batch_max_tokens = int(batch_max_tokens)
        self.max_final_wait_ms = float(max_final_wait_ms)
        self.min_inter_fill_ratio = float(min_inter_fill_ratio)
        self.ttft_slack_flush_ms = float(ttft_slack_flush_ms)
        self.enc_vs_dec_work_ratio = float(enc_vs_dec_work_ratio)
        self.pack_finals_on_decoder = bool(pack_finals_on_decoder)
        self.encoder_streak = 0
        self.last_decision_reason: str = ""
        self.decision_counts: Dict[str, int] = {}
        self._shm_collective: Optional[Any] = None
        self._sync_tensor = torch.zeros(2, dtype=torch.int32, device="cpu")
        self._sync_np = np.zeros(2, dtype=np.int64)
        self._weighted_local = torch.zeros(4, dtype=torch.int64, device="cpu")
        self._weighted_local_np = np.zeros(4, dtype=np.int64)
        self._weighted_gathered: Optional[list[torch.Tensor]] = None
        self._weighted_gathered_np: Optional[np.ndarray] = None
        self._final_first_seen_ts: Dict[int, float] = {}

    @staticmethod
    def classify_local_ready_reqs(
        requests_mapping: Dict[int, Any],
        infer_req_ids: Sequence[int],
        *,
        no_decode: bool,
        strict_prefill: bool,
    ) -> Tuple[bool, bool]:
        """Pure read-only scan returning ``(has_intermediate_chunk, has_final_chunk)``."""
        has_intermediate = False
        has_final = False
        for req_id in infer_req_ids:
            req_obj = requests_mapping.get(req_id)
            if req_obj is None:
                continue
            if (
                req_obj.filter_mark
                or req_obj.infer_aborted
                or req_obj.finish_status.is_finished()
                or req_obj.wait_pause
                or req_obj.paused
                or req_obj.is_slave_req()
            ):
                continue
            if getattr(req_obj, "_grammar_sync_pending", False):
                continue
            if hasattr(req_obj, "is_output_constraint_ready") and not req_obj.is_output_constraint_ready():
                continue
            if req_obj.shm_req.input_len <= req_obj.cur_kv_len:
                continue
            if not no_decode:
                is_decode = req_obj.cur_kv_len + 1 == req_obj.get_cur_total_len()
                if is_decode and strict_prefill and req_obj.cur_kv_len + 1 == req_obj.shm_req.input_len:
                    is_decode = False
                if is_decode:
                    continue
            if req_obj.get_chuncked_input_token_len() < req_obj.get_cur_total_len():
                has_intermediate = True
            else:
                has_final = True
            if has_intermediate and has_final:
                break
        return has_intermediate, has_final

    def summarize_local_ready_reqs(
        self,
        requests_mapping: Optional[Dict[int, Any]],
        infer_req_ids: Sequence[int],
        *,
        no_decode: bool,
        strict_prefill: bool,
        batch_max_tokens: Optional[int] = None,
        now_s: Optional[float] = None,
        ready_reqs: Optional[Sequence[Any]] = None,
        deferred_req_ids: AbstractSet[int] = frozenset(),
    ) -> LocalYoCoPhaseStats:
        """Read-only scan computing per-rank runnable intermediate/final tokens & oldest final wait.

        When ``ready_reqs`` is provided (post-poll, post-rematch, post-grammar-filter),
        scans those request objects directly and skips any ID in ``deferred_req_ids`` so
        coalesced followers or L2-restore waiters cannot poison final wait/urgency timers.
        """
        cap = self.batch_max_tokens if batch_max_tokens is None else max(1, int(batch_max_tokens))
        now = time.monotonic() if now_s is None else float(now_s)
        inter_toks = 0
        final_toks = 0
        has_inter = False
        has_final = False
        oldest_final_wait_ms = 0.0
        has_urgent_final = False
        min_final_slack_ms: Optional[float] = None
        active_final_ids: set[int] = set()

        if ready_reqs is not None:
            candidates = ready_reqs
        else:
            mapping = requests_mapping or {}
            candidates = [mapping.get(req_id) for req_id in infer_req_ids]

        for req_obj in candidates:
            if req_obj is None:
                continue
            req_id = req_obj.req_id
            if req_id in deferred_req_ids:
                continue
            if (
                req_obj.filter_mark
                or req_obj.infer_aborted
                or req_obj.finish_status.is_finished()
                or req_obj.wait_pause
                or req_obj.paused
                or req_obj.is_slave_req()
            ):
                continue
            if getattr(req_obj, "_grammar_sync_pending", False):
                continue
            if hasattr(req_obj, "is_output_constraint_ready") and not req_obj.is_output_constraint_ready():
                continue
            if req_obj.shm_req.input_len <= req_obj.cur_kv_len:
                continue
            if not no_decode:
                is_decode = req_obj.cur_kv_len + 1 == req_obj.get_cur_total_len()
                if is_decode and strict_prefill and req_obj.cur_kv_len + 1 == req_obj.shm_req.input_len:
                    is_decode = False
                if is_decode:
                    continue
            chunk_end = req_obj.get_chuncked_input_token_len()
            chunk_toks = max(0, int(chunk_end - req_obj.cur_kv_len))
            if chunk_toks <= 0:
                continue
            if chunk_end < req_obj.get_cur_total_len():
                has_inter = True
                if inter_toks < cap:
                    inter_toks = min(cap, inter_toks + chunk_toks)
            else:
                has_final = True
                active_final_ids.add(req_id)
                if final_toks < cap:
                    final_toks = min(cap, final_toks + chunk_toks)
                first_seen = self._final_first_seen_ts.get(req_id)
                if first_seen is None:
                    self._final_first_seen_ts[req_id] = now
                    wait_ms = 0.0
                else:
                    wait_ms = max(0.0, (now - first_seen) * 1000.0)
                if wait_ms > oldest_final_wait_ms:
                    oldest_final_wait_ms = wait_ms
                if self.ttft_slack_flush_ms > 0.0:
                    arrival_ts = getattr(req_obj.shm_req, "router_arrival_time", 0.0)
                    if not arrival_ts or float(arrival_ts) <= 0.0:
                        arrival_ts = getattr(req_obj, "arrival_monotonic_time", None)
                    if arrival_ts is not None and float(arrival_ts) > 0.0:
                        input_len = int(req_obj.shm_req.input_len)
                        if input_len <= _SLA_SHORT_MAX_TOKENS:
                            budget_s = _SLA_SHORT_BUDGET_S
                        elif input_len <= _SLA_MED_MAX_TOKENS:
                            budget_s = _SLA_MED_BUDGET_S
                        else:
                            budget_s = _SLA_LONG_BUDGET_S
                        slack_ms = (budget_s - max(0.0, now - float(arrival_ts))) * 1000.0
                        if min_final_slack_ms is None or slack_ms < min_final_slack_ms:
                            min_final_slack_ms = slack_ms
                        # Flush salvageable urgent finals before they breach their SLA TTFT gate.
                        if 0.0 <= slack_ms <= self.ttft_slack_flush_ms:
                            has_urgent_final = True

        # Prune finished/gone final req IDs to keep tracking dict bounded.
        if self._final_first_seen_ts:
            for stale_id in [rid for rid in self._final_first_seen_ts if rid not in active_final_ids]:
                del self._final_first_seen_ts[stale_id]

        return LocalYoCoPhaseStats(
            inter_runnable_toks=inter_toks,
            final_runnable_toks=final_toks,
            has_intermediate=has_inter,
            has_final=has_final,
            oldest_final_wait_ms=oldest_final_wait_ms,
            has_urgent_final=has_urgent_final,
            min_final_slack_ms=min_final_slack_ms,
        )

    def _record_decision(self, reason: str, encoder_only: bool) -> bool:
        self.last_decision_reason = reason
        self.decision_counts[reason] = self.decision_counts.get(reason, 0) + 1
        return encoder_only

    def decide_from_global_stats(
        self,
        *,
        global_inter_toks: int,
        global_final_toks: int,
        global_inter_ranks: int,
        global_final_ranks: int,
        max_final_wait_ms: float,
        has_urgent_final: bool = False,
        global_combined_toks: Optional[int] = None,
    ) -> bool:
        """Deterministic work-weighted + TTFT-slack decision (identical across all EP/DP ranks)."""
        if global_inter_ranks <= 0 and global_final_ranks <= 0:
            self.encoder_streak = 0
            return self._record_decision("empty", False)
        if global_inter_ranks <= 0 or global_inter_toks <= 0:
            self.encoder_streak = 0
            return self._record_decision("no_inter", False)
        if global_final_ranks <= 0 or global_final_toks <= 0:
            # No final chunks exist anywhere -> natural Encoder-Only without consuming streak.
            self.encoder_streak = 0
            return self._record_decision("no_final", True)
        if has_urgent_final:
            # Arrival-based TTFT slack deadline: flush salvageable urgent finals immediately.
            self.encoder_streak = 0
            return self._record_decision("urgent_final", False)
        if self.max_final_wait_ms > 0.0 and max_final_wait_ms >= self.max_final_wait_ms:
            # Anti-starvation deadline: flush oldest final chunk immediately.
            self.encoder_streak = 0
            return self._record_decision("max_final_wait", False)
        min_required_inter_toks = int(self.min_inter_fill_ratio * self.dp_size * self.batch_max_tokens)
        combined_work = (
            min(self.dp_size * self.batch_max_tokens, global_inter_toks + global_final_toks)
            if global_combined_toks is None
            else int(global_combined_toks)
        )
        meets_work_ratio = (
            self.enc_vs_dec_work_ratio <= 0.0
            or combined_work <= 0
            or float(global_inter_toks) >= self.enc_vs_dec_work_ratio * float(combined_work)
        )
        if self.encoder_streak >= self.max_encoder_streak:
            self.encoder_streak = 0
            return self._record_decision("max_streak", False)
        if global_inter_ranks < self.min_encoder_ranks:
            self.encoder_streak = 0
            return self._record_decision("min_ranks", False)
        if global_inter_toks < min_required_inter_toks:
            self.encoder_streak = 0
            return self._record_decision("min_fill", False)
        if not meets_work_ratio:
            self.encoder_streak = 0
            return self._record_decision("work_ratio", False)
        self.encoder_streak += 1
        return self._record_decision("encoder_only", True)

    def select_encoder_only_weighted(
        self,
        *,
        local_stats: LocalYoCoPhaseStats,
        dp_control_group: Any,
        is_master_in_dp: bool = True,
        shm_collective: Any = None,
    ) -> bool:
        """Aggregate [inter_toks, final_toks, flags, oldest_final_wait_ms] in one lockstep collective."""
        shm = shm_collective if shm_collective is not None else getattr(self, "_shm_collective", None)
        if shm is None and dp_control_group is None:
            return False

        if is_master_in_dp:
            flags = (_WEIGHTED_FLAG_HAS_INTER if local_stats.has_intermediate else 0) | (
                _WEIGHTED_FLAG_URGENT_FINAL if local_stats.has_urgent_final else 0
            )
            local_i = int(local_stats.inter_runnable_toks)
            local_f = int(local_stats.final_runnable_toks)
            local_w = int(round(max(0.0, local_stats.oldest_final_wait_ms)))
        else:
            local_i = 0
            local_f = 0
            flags = 0
            local_w = 0

        global_inter_toks = 0
        global_final_toks = 0
        global_combined_toks = 0
        global_inter_ranks = 0
        global_final_ranks = 0
        max_final_wait_ms = 0.0
        any_urgent_final = False
        cap = self.batch_max_tokens

        if shm is not None:
            local_np = self._weighted_local_np
            local_np[0] = local_i
            local_np[1] = local_f
            local_np[2] = flags
            local_np[3] = local_w
            if self._weighted_gathered_np is None or self._weighted_gathered_np.shape != (shm.world_size, 4):
                self._weighted_gathered_np = np.empty((shm.world_size, 4), dtype=np.int64)
            gathered_np = shm.all_gather_int64(local_np, out=self._weighted_gathered_np)
            for r in range(shm.world_size):
                i_toks = int(gathered_np[r, 0])
                f_toks = int(gathered_np[r, 1])
                r_flags = int(gathered_np[r, 2])
                f_wait = float(gathered_np[r, 3])
                i_act = bool(r_flags & _WEIGHTED_FLAG_HAS_INTER)
                if r_flags & _WEIGHTED_FLAG_URGENT_FINAL:
                    any_urgent_final = True
                global_inter_toks += i_toks
                global_final_toks += f_toks
                global_combined_toks += min(cap, i_toks + f_toks)
                if i_act or i_toks > 0:
                    global_inter_ranks += 1
                if f_toks > 0:
                    global_final_ranks += 1
                if f_wait > max_final_wait_ms:
                    max_final_wait_ms = f_wait
        else:
            self._weighted_local[0] = local_i
            self._weighted_local[1] = local_f
            self._weighted_local[2] = flags
            self._weighted_local[3] = local_w

            group_world = dist.get_world_size(group=dp_control_group)
            if self._weighted_gathered is None or len(self._weighted_gathered) != group_world:
                self._weighted_gathered = [torch.zeros(4, dtype=torch.int64, device="cpu") for _ in range(group_world)]
            dist.all_gather(self._weighted_gathered, self._weighted_local, group=dp_control_group)

            for row in self._weighted_gathered:
                i_toks = int(row[0].item())
                f_toks = int(row[1].item())
                r_flags = int(row[2].item())
                f_wait = float(row[3].item())
                i_act = bool(r_flags & _WEIGHTED_FLAG_HAS_INTER)
                if r_flags & _WEIGHTED_FLAG_URGENT_FINAL:
                    any_urgent_final = True
                global_inter_toks += i_toks
                global_final_toks += f_toks
                global_combined_toks += min(cap, i_toks + f_toks)
                if i_act or i_toks > 0:
                    global_inter_ranks += 1
                if f_toks > 0:
                    global_final_ranks += 1
                if f_wait > max_final_wait_ms:
                    max_final_wait_ms = f_wait

        return self.decide_from_global_stats(
            global_inter_toks=global_inter_toks,
            global_final_toks=global_final_toks,
            global_inter_ranks=global_inter_ranks,
            global_final_ranks=global_final_ranks,
            max_final_wait_ms=max_final_wait_ms,
            has_urgent_final=any_urgent_final,
            global_combined_toks=global_combined_toks,
        )

    def decide_from_global_counts(self, global_inter_ranks: int, global_final_ranks: int) -> bool:
        """Deterministic state-machine step (must receive identical inputs on all DP ranks)."""
        if global_inter_ranks <= 0:
            self.encoder_streak = 0
            return False
        if global_final_ranks <= 0:
            self.encoder_streak = 0
            return True
        if self.encoder_streak < self.max_encoder_streak and global_inter_ranks >= self.min_encoder_ranks:
            self.encoder_streak += 1
            return True
        self.encoder_streak = 0
        return False

    def select_encoder_only(
        self,
        *,
        local_has_intermediate: bool,
        local_has_final: bool,
        dp_control_group: Any,
        is_master_in_dp: bool = True,
        shm_collective: Any = None,
    ) -> bool:
        shm = shm_collective if shm_collective is not None else getattr(self, "_shm_collective", None)
        if shm is not None:
            self._sync_np[0] = int(local_has_intermediate and is_master_in_dp)
            self._sync_np[1] = int(local_has_final and is_master_in_dp)
            shm.all_reduce_int64(self._sync_np, op="sum", out=self._sync_np)
            return self.decide_from_global_counts(int(self._sync_np[0]), int(self._sync_np[1]))
        if dp_control_group is None:
            return False
        self._sync_tensor[0] = int(local_has_intermediate and is_master_in_dp)
        self._sync_tensor[1] = int(local_has_final and is_master_in_dp)
        all_reduce(
            self._sync_tensor,
            op=dist.ReduceOp.SUM,
            group=dp_control_group,
        )
        global_inter = int(self._sync_tensor[0].item())
        global_final = int(self._sync_tensor[1].item())
        return self.decide_from_global_counts(global_inter, global_final)


def create_yoco_phase_batcher(backend: Any) -> Optional[YoCoPhaseBatcher]:
    """Instantiate a YoCoPhaseBatcher only when explicitly enabled on a compatible DP Prefill node."""
    if not _read_bool_env(YOCO_PHASE_BATCHING_ENV, False):
        return None
    if getattr(backend, "run_mode", None) != "prefill":
        return None
    dp_size = int(getattr(backend, "dp_size", 1))
    if dp_size <= 1:
        return None
    if getattr(backend, "disable_chunked_prefill", False):
        return None
    if not is_yoco_skip_intermediate_decoder_enabled():
        logger.warning(
            "%s=1 ignored because LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER is not enabled",
            YOCO_PHASE_BATCHING_ENV,
        )
        return None
    model = getattr(backend, "model", None)
    if getattr(model, "return_all_prompt_logics", False):
        return None
    if getattr(model, "_yoco_chunk_too_small", False):
        logger.warning(
            "%s=1 ignored because chunked_prefill_size < yoco_decoder_tail_window disabled YoCo decoder skip",
            YOCO_PHASE_BATCHING_ENV,
        )
        return None
    max_streak = _read_pos_int_env(YOCO_PHASE_MAX_ENCODER_STREAK_ENV, 3)
    min_ranks = _read_pos_int_env(YOCO_PHASE_MIN_ENCODER_RANKS_ENV, max(1, dp_size - 1))
    max_final_wait_ms = _read_nonneg_float_env(YOCO_PHASE_MAX_FINAL_WAIT_MS_ENV, 800.0)
    min_inter_fill_ratio = _read_nonneg_float_env(YOCO_PHASE_MIN_INTER_FILL_RATIO_ENV, 0.75)
    ttft_slack_flush_ms = _read_nonneg_float_env(YOCO_PHASE_TTFT_SLACK_FLUSH_MS_ENV, 1500.0)
    enc_vs_dec_work_ratio = _read_nonneg_float_env(YOCO_PHASE_ENC_VS_DEC_WORK_RATIO_ENV, 0.89)
    pack_finals_on_decoder = _read_bool_env(YOCO_PHASE_PACK_FINALS_ON_DECODER_ENV, False)
    batch_max_tokens = int(getattr(backend, "batch_max_tokens", 8192) or 8192)
    batcher = YoCoPhaseBatcher(
        dp_size=dp_size,
        max_encoder_streak=max_streak,
        min_encoder_ranks=min_ranks,
        batch_max_tokens=batch_max_tokens,
        max_final_wait_ms=max_final_wait_ms,
        min_inter_fill_ratio=min_inter_fill_ratio,
        ttft_slack_flush_ms=ttft_slack_flush_ms,
        enc_vs_dec_work_ratio=enc_vs_dec_work_ratio,
        pack_finals_on_decoder=pack_finals_on_decoder,
    )
    logger.info(
        "Enabled YoCo phase batching (dp_size=%d, max_encoder_streak=%d, min_encoder_ranks=%d, "
        "batch_max_tokens=%d, max_final_wait_ms=%.1f, min_inter_fill_ratio=%.2f, "
        "ttft_slack_flush_ms=%.1f, enc_vs_dec_work_ratio=%.2f, pack_finals_on_decoder=%s)",
        dp_size,
        max_streak,
        min_ranks,
        batch_max_tokens,
        max_final_wait_ms,
        min_inter_fill_ratio,
        ttft_slack_flush_ms,
        enc_vs_dec_work_ratio,
        pack_finals_on_decoder,
    )
    return batcher
