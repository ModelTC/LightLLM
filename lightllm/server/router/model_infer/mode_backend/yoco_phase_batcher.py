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

import os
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
    ) -> None:
        if dp_size <= 1:
            raise ValueError(f"YoCoPhaseBatcher requires dp_size > 1, got {dp_size}")
        if max_encoder_streak <= 0:
            raise ValueError(f"max_encoder_streak must be > 0, got {max_encoder_streak}")
        resolved_min = dp_size if min_encoder_ranks is None else int(min_encoder_ranks)
        if not (1 <= resolved_min <= dp_size):
            raise ValueError(f"min_encoder_ranks must be in [1, {dp_size}], got {resolved_min}")
        self.dp_size = int(dp_size)
        self.max_encoder_streak = int(max_encoder_streak)
        self.min_encoder_ranks = resolved_min
        self.encoder_streak = 0
        self._sync_tensor = torch.zeros(2, dtype=torch.int32, device="cpu")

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
    batcher = YoCoPhaseBatcher(
        dp_size=dp_size,
        max_encoder_streak=max_streak,
        min_encoder_ranks=min_ranks,
    )
    logger.info(
        "Enabled YoCo phase batching (dp_size=%d, max_encoder_streak=%d, min_encoder_ranks=%d)",
        dp_size,
        max_streak,
        min_ranks,
    )
    return batcher
