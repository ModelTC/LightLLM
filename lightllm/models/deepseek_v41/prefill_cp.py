"""Prefill Context Parallelism (CP) layout and collectives for DeepSeek-V4.1.

Replicated-KV interleave CP splits each prefill chunk's query/FFN rows evenly
across the within-DP group (``cp_size = tp // dp``, ``attn_tp = 1``) while
keeping all 64/64 Q heads local, EP8 MoE native across all 8 GPUs, and SWA /
compressed KV / Indexer-K / C2 compressor state replicated identically on every
CP rank. Supports CP8 (dp=1, tp=8), DP2xCP4 (dp=2, tp=8), and DP4xCP2
(dp=4, tp=8) with one unified implementation and zero Decode/NIXL wire changes.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Callable, Optional

import torch
import torch.distributed as dist

from lightllm.distributed.communication_op import all_gather_into_tensor, all_reduce
from lightllm.utils.dist_utils import get_current_rank_in_dp, get_dp_world_size
from lightllm.utils.envs_utils import get_env_start_args

PREFILL_CP_ENV = "LIGHTLLM_ENABLE_PREFILL_CP"


def is_prefill_cp_requested(args=None) -> bool:
    """Return True if prefill CP is requested via CLI flag or env var."""
    if args is None:
        try:
            args = get_env_start_args()
        except Exception:
            args = None
    if args is not None and bool(getattr(args, "enable_prefill_cp", False)):
        return True
    raw = os.getenv(PREFILL_CP_ENV, "0").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("", "0", "false", "no", "off"):
        return False
    raise ValueError(f"{PREFILL_CP_ENV} must be a boolean (0/1/true/false), got {raw!r}")


def is_deepseek_v41_prefill_cp_enabled(args=None, dp_world_size: Optional[int] = None) -> bool:
    """Return True when DeepSeek-V4.1 prefill CP is active on this process."""
    if args is None:
        try:
            args = get_env_start_args()
        except Exception:
            args = None
    if not is_prefill_cp_requested(args):
        return False
    run_mode = getattr(args, "run_mode", None) if args is not None else None
    if run_mode is not None and run_mode != "prefill":
        return False
    if dp_world_size is None:
        try:
            dp_world_size = get_dp_world_size()
        except Exception:
            if args is not None and getattr(args, "tp", None) and getattr(args, "dp", None):
                dp_world_size = int(args.tp) // int(args.dp)
            else:
                dp_world_size = 1
    return int(dp_world_size) > 1


def get_effective_attn_tp(
    args=None,
    tp_rank: Optional[int] = None,
    tp_world_size: Optional[int] = None,
) -> tuple[int, int]:
    """Return ``(attn_tp_rank, attn_tp_world_size)`` for attention weights/layers.

    Under prefill CP, attention weights are replicated across the within-DP CP
    group so every rank executes all 64/64 Q heads locally with zero padding.
    """
    resolved_world = get_dp_world_size() if tp_world_size is None else int(tp_world_size)
    if is_deepseek_v41_prefill_cp_enabled(args=args, dp_world_size=resolved_world):
        return 0, 1
    resolved_rank = get_current_rank_in_dp() if tp_rank is None else int(tp_rank)
    return resolved_rank, resolved_world


@dataclass
class PrefillCPPlan:
    """Row ownership and collective gather plan for one CP phase (encoder or tail)."""

    global_num_tokens: int
    cp_rank: int
    cp_size: int
    padded_local_tokens: int
    local_real_tokens: int
    real_global_indices: torch.Tensor
    local_valid_mask: torch.Tensor
    gather_index: Optional[torch.Tensor] = None
    owner_ranks: Optional[torch.Tensor] = None
    local_slots: Optional[torch.Tensor] = None
    parent_local_indices: Optional[torch.Tensor] = None

    @property
    def pad_tokens(self) -> int:
        return self.padded_local_tokens - self.local_real_tokens

    @classmethod
    def create_interleave(
        cls,
        global_num_tokens: int,
        cp_rank: int,
        cp_size: int,
        device: torch.device,
    ) -> "PrefillCPPlan":
        """Create a uniform round-robin interleave-1 plan over ``global_num_tokens``."""
        assert cp_size > 1, f"PrefillCPPlan requires cp_size > 1, got {cp_size}"
        assert 0 <= cp_rank < cp_size, f"invalid cp_rank={cp_rank} for cp_size={cp_size}"
        assert global_num_tokens >= 0, f"global_num_tokens must be >= 0, got {global_num_tokens}"

        padded_local_tokens = max(1, (global_num_tokens + cp_size - 1) // cp_size)
        if cp_rank < global_num_tokens:
            real_global_indices = torch.arange(
                cp_rank, global_num_tokens, cp_size, dtype=torch.long, device=device
            )
        else:
            real_global_indices = torch.empty((0,), dtype=torch.long, device=device)
        local_real_tokens = int(real_global_indices.numel())
        local_valid_mask = torch.zeros((padded_local_tokens,), dtype=torch.bool, device=device)
        if local_real_tokens > 0:
            local_valid_mask[:local_real_tokens] = True
        return cls(
            global_num_tokens=global_num_tokens,
            cp_rank=cp_rank,
            cp_size=cp_size,
            padded_local_tokens=padded_local_tokens,
            local_real_tokens=local_real_tokens,
            real_global_indices=real_global_indices,
            local_valid_mask=local_valid_mask,
            gather_index=None,
            owner_ranks=None,
            local_slots=None,
            parent_local_indices=None,
        )

    @classmethod
    def create_tail_plan(
        cls,
        parent_plan: "PrefillCPPlan",
        tail_global_indices: torch.Tensor | slice,
    ) -> "PrefillCPPlan":
        """Create an owner-preserving tail plan with ZERO cross-rank redistribution.

        Each selected tail row keeps its existing encoder CP owner rank, so
        layer 20 extracts ``(x, residual, res_mix, post_mix, attn_pre)`` purely
        locally via ``slice_parent_local_activations()``.
        """
        device = parent_plan.real_global_indices.device
        if isinstance(tail_global_indices, slice):
            start, stop, step = tail_global_indices.indices(parent_plan.global_num_tokens)
            tail_idx = torch.arange(start, stop, step, dtype=torch.long, device=device)
        else:
            tail_idx = tail_global_indices.to(dtype=torch.long, device=device)

        total_tail = int(tail_idx.numel())
        assert total_tail > 0, "create_tail_plan requires at least one tail token"
        cp_size = parent_plan.cp_size
        cp_rank = parent_plan.cp_rank

        owner_ranks = parent_plan.owner_of(tail_idx)
        parent_slots = parent_plan.local_slot_of(tail_idx)

        counts = torch.bincount(owner_ranks, minlength=cp_size)
        padded_local_tokens = max(1, int(counts.max().item()))

        order = torch.argsort(owner_ranks, stable=True)
        rank_starts = torch.cumsum(counts, dim=0) - counts
        local_slots = torch.empty_like(owner_ranks)
        local_slots[order] = torch.arange(total_tail, dtype=torch.long, device=device) - rank_starts[
            owner_ranks[order]
        ]
        gather_index = owner_ranks * padded_local_tokens + local_slots

        local_tail_positions = (owner_ranks == cp_rank).nonzero(as_tuple=True)[0]
        local_real_tokens = int(local_tail_positions.numel())
        parent_local_indices = parent_slots.index_select(0, local_tail_positions)

        local_valid_mask = torch.zeros((padded_local_tokens,), dtype=torch.bool, device=device)
        if local_real_tokens > 0:
            local_valid_mask[:local_real_tokens] = True

        return cls(
            global_num_tokens=total_tail,
            cp_rank=cp_rank,
            cp_size=cp_size,
            padded_local_tokens=padded_local_tokens,
            local_real_tokens=local_real_tokens,
            real_global_indices=local_tail_positions,
            local_valid_mask=local_valid_mask,
            gather_index=gather_index,
            owner_ranks=owner_ranks,
            local_slots=local_slots,
            parent_local_indices=parent_local_indices,
        )

    def owner_of(self, global_indices: torch.Tensor) -> torch.Tensor:
        if self.owner_ranks is not None:
            return self.owner_ranks.index_select(0, global_indices)
        return global_indices % self.cp_size

    def local_slot_of(self, global_indices: torch.Tensor) -> torch.Tensor:
        if self.local_slots is not None:
            return self.local_slots.index_select(0, global_indices)
        return global_indices // self.cp_size

    def slice_global_tensor(self, global_tensor: torch.Tensor, *, pad_value=0) -> torch.Tensor:
        """Select this rank's owned global rows and pad tail rows to ``padded_local_tokens``."""
        if self.pad_tokens == 0:
            if self.gather_index is None and global_tensor.shape[0] % self.cp_size == 0:
                return global_tensor[self.cp_rank :: self.cp_size].contiguous()
            return global_tensor.index_select(0, self.real_global_indices)

        out = global_tensor.new_full((self.padded_local_tokens, *global_tensor.shape[1:]), pad_value)
        if self.local_real_tokens > 0:
            out[: self.local_real_tokens].copy_(global_tensor.index_select(0, self.real_global_indices))
        return out

    def slice_swa_indices(self, global_swa_indices: torch.Tensor, hold_swa_slot: int) -> torch.Tensor:
        """Slice SWA index table; padded rows read only ``hold_swa_slot`` at col 0."""
        out = self.slice_global_tensor(global_swa_indices, pad_value=-1)
        if self.pad_tokens > 0:
            out[self.local_real_tokens :, 0] = int(hold_swa_slot)
        return out

    def slice_parent_local_activations(self, parent_tensor: torch.Tensor, *, pad_value=0) -> torch.Tensor:
        """Extract this rank's tail activations from the parent encoder local tensor."""
        assert self.parent_local_indices is not None, "tail plan required for slice_parent_local_activations"
        if self.pad_tokens == 0:
            return parent_tensor.index_select(0, self.parent_local_indices)
        out = parent_tensor.new_full((self.padded_local_tokens, *parent_tensor.shape[1:]), pad_value)
        if self.local_real_tokens > 0:
            out[: self.local_real_tokens].copy_(parent_tensor.index_select(0, self.parent_local_indices))
        return out

    def gather_to_global(
        self,
        local_tensor: torch.Tensor,
        dist_group,
        *,
        alloc_func: Optional[Callable] = None,
    ) -> torch.Tensor:
        """All-gather ``[padded_local_tokens, *rest]`` and restore global order ``[global_num_tokens, *rest]``."""
        assert local_tensor.shape[0] == self.padded_local_tokens, (
            f"gather_to_global expected {self.padded_local_tokens} local rows, got {local_tensor.shape[0]}"
        )
        local_contig = local_tensor.contiguous()
        rest_shape = local_contig.shape[1:]
        gathered_shape = (self.cp_size * self.padded_local_tokens, *rest_shape)
        if alloc_func is not None:
            gathered = alloc_func(gathered_shape, dtype=local_contig.dtype, device=local_contig.device)
        else:
            gathered = local_contig.new_empty(gathered_shape)
        all_gather_into_tensor(gathered, local_contig, group=dist_group, async_op=False)
        if self.gather_index is None:
            return (
                gathered.view(self.cp_size, self.padded_local_tokens, *rest_shape)
                .transpose(0, 1)
                .reshape(self.cp_size * self.padded_local_tokens, *rest_shape)[: self.global_num_tokens]
                .contiguous()
            )
        return gathered.index_select(0, self.gather_index)

    def gather_selected_rows_to_all(
        self,
        local_tensor: torch.Tensor,
        global_row_indices: torch.Tensor,
        dist_group,
    ) -> torch.Tensor:
        """Gather a compact list of global row indices (e.g. last token per request) onto all CP ranks."""
        idx = global_row_indices.to(dtype=torch.long, device=local_tensor.device)
        out = local_tensor.new_zeros((idx.numel(), *local_tensor.shape[1:]))
        if idx.numel() == 0:
            return out
        owners = self.owner_of(idx)
        slots = self.local_slot_of(idx)
        owned_mask = owners == self.cp_rank
        if bool(owned_mask.any()):
            out[owned_mask] = local_tensor.index_select(0, slots[owned_mask])
        all_reduce(out, op=dist.ReduceOp.SUM, group=dist_group, async_op=False)
        return out
