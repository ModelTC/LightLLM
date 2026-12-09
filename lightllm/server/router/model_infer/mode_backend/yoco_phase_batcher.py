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
from typing import Any, Dict, Optional, Sequence, Tuple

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
        max_encoder_streak: int = 1,
        min_encoder_ranks: Optional[int] = None,
        batch_max_tokens: int = 8192,
        max_final_wait_ms: float = 400.0,
        min_inter_fill_ratio: float = 0.75,
    ) -> None:
        if dp_size <= 1:
            raise ValueError(f"YoCoPhaseBatcher requires dp_size > 1, got {dp_size}")
        if max_encoder_streak <= 0:
            raise ValueError(f"max_encoder_streak must be > 0, got {max_encoder_streak}")
        resolved_min = dp_size if min_encoder_ranks is None else int(min_encoder_ranks)
        if not (1 <= resolved_min <= dp_size):
            raise ValueError(f"min_encoder_ranks must be in [1, {dp_size}], got {resolved_min}")
        if batch_max_tokens <= 0:
            raise ValueError(f"batch_max_tokens must be > 0, got {batch_max_tokens}")
        if max_final_wait_ms < 0.0:
            raise ValueError(f"max_final_wait_ms must be >= 0, got {max_final_wait_ms}")
        if not (0.0 <= min_inter_fill_ratio <= 1.0):
            raise ValueError(f"min_inter_fill_ratio must be in [0, 1], got {min_inter_fill_ratio}")
        self.dp_size = int(dp_size)
        self.max_encoder_streak = int(max_encoder_streak)
        self.min_encoder_ranks = resolved_min
        self.batch_max_tokens = int(batch_max_tokens)
        self.max_final_wait_ms = float(max_final_wait_ms)
        self.min_inter_fill_ratio = float(min_inter_fill_ratio)
        self.encoder_streak = 0
        self._sync_tensor = torch.zeros(2, dtype=torch.int32, device="cpu")
        self._weighted_local = torch.zeros(4, dtype=torch.int64, device="cpu")
        self._weighted_gathered: Optional[list[torch.Tensor]] = None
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
        requests_mapping: Dict[int, Any],
        infer_req_ids: Sequence[int],
        *,
        no_decode: bool,
        strict_prefill: bool,
        batch_max_tokens: Optional[int] = None,
        now_s: Optional[float] = None,
    ) -> LocalYoCoPhaseStats:
        """Read-only scan computing per-rank runnable intermediate/final tokens & oldest final wait."""
        cap = self.batch_max_tokens if batch_max_tokens is None else max(1, int(batch_max_tokens))
        now = time.monotonic() if now_s is None else float(now_s)
        inter_toks = 0
        final_toks = 0
        has_inter = False
        has_final = False
        oldest_final_wait_ms = 0.0
        active_final_ids: set[int] = set()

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
        )

    def decide_from_global_stats(
        self,
        *,
        global_inter_toks: int,
        global_final_toks: int,
        global_inter_ranks: int,
        global_final_ranks: int,
        max_final_wait_ms: float,
    ) -> bool:
        """Deterministic token-weighted + final-deadline decision (identical across all EP/DP ranks)."""
        if global_inter_ranks <= 0 or global_inter_toks <= 0:
            self.encoder_streak = 0
            return False
        if global_final_ranks <= 0 or global_final_toks <= 0:
            # No final chunks exist anywhere -> natural Encoder-Only without consuming streak.
            self.encoder_streak = 0
            return True
        if self.max_final_wait_ms > 0.0 and max_final_wait_ms >= self.max_final_wait_ms:
            # Anti-starvation deadline: flush oldest final chunk immediately.
            self.encoder_streak = 0
            return False
        min_required_inter_toks = int(self.min_inter_fill_ratio * self.dp_size * self.batch_max_tokens)
        if (
            self.encoder_streak < self.max_encoder_streak
            and global_inter_ranks >= self.min_encoder_ranks
            and global_inter_toks >= min_required_inter_toks
        ):
            self.encoder_streak += 1
            return True
        self.encoder_streak = 0
        return False

    def select_encoder_only_weighted(
        self,
        *,
        local_stats: LocalYoCoPhaseStats,
        dp_control_group: Any,
        is_master_in_dp: bool = True,
    ) -> bool:
        """Aggregate [inter_toks, final_toks, inter_active, oldest_final_wait_ms] in one lockstep collective."""
        if dp_control_group is None:
            return False
        if is_master_in_dp:
            self._weighted_local[0] = int(local_stats.inter_runnable_toks)
            self._weighted_local[1] = int(local_stats.final_runnable_toks)
            self._weighted_local[2] = 1 if local_stats.has_intermediate else 0
            self._weighted_local[3] = int(round(max(0.0, local_stats.oldest_final_wait_ms)))
        else:
            self._weighted_local.zero_()

        group_world = dist.get_world_size(group=dp_control_group)
        if self._weighted_gathered is None or len(self._weighted_gathered) != group_world:
            self._weighted_gathered = [torch.zeros(4, dtype=torch.int64, device="cpu") for _ in range(group_world)]
        dist.all_gather(self._weighted_gathered, self._weighted_local, group=dp_control_group)

        global_inter_toks = 0
        global_final_toks = 0
        global_inter_ranks = 0
        global_final_ranks = 0
        max_final_wait_ms = 0.0
        for row in self._weighted_gathered:
            i_toks = int(row[0].item())
            f_toks = int(row[1].item())
            i_act = int(row[2].item())
            f_wait = float(row[3].item())
            global_inter_toks += i_toks
            global_final_toks += f_toks
            if i_act > 0 or i_toks > 0:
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
    ) -> bool:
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
    max_streak = _read_pos_int_env(YOCO_PHASE_MAX_ENCODER_STREAK_ENV, 1)
    min_ranks = _read_pos_int_env(YOCO_PHASE_MIN_ENCODER_RANKS_ENV, dp_size)
    max_final_wait_ms = _read_nonneg_float_env(YOCO_PHASE_MAX_FINAL_WAIT_MS_ENV, 400.0)
    min_inter_fill_ratio = _read_nonneg_float_env(YOCO_PHASE_MIN_INTER_FILL_RATIO_ENV, 0.75)
    batch_max_tokens = int(getattr(backend, "batch_max_tokens", 8192) or 8192)
    batcher = YoCoPhaseBatcher(
        dp_size=dp_size,
        max_encoder_streak=max_streak,
        min_encoder_ranks=min_ranks,
        batch_max_tokens=batch_max_tokens,
        max_final_wait_ms=max_final_wait_ms,
        min_inter_fill_ratio=min_inter_fill_ratio,
    )
    logger.info(
        "Enabled YoCo phase batching (dp_size=%d, max_encoder_streak=%d, min_encoder_ranks=%d, "
        "batch_max_tokens=%d, max_final_wait_ms=%.1f, min_inter_fill_ratio=%.2f)",
        dp_size,
        max_streak,
        min_ranks,
        batch_max_tokens,
        max_final_wait_ms,
        min_inter_fill_ratio,
    )
    return batcher
