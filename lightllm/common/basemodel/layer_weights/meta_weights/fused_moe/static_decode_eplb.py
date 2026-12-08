"""Opt-in static Decode EPLB placement loading and Decode expert count dumping.

Controlled by two environment variables (both OFF by default):
  - ``LIGHTLLM_DUMP_DECODE_EXPERT_COUNTS_PATH``:
      When set on a target model running in ``decode`` or ``normal`` mode,
      accumulates per-layer logical routed-expert counts into a static
      CUDA-Graph-safe GPU counter and periodically writes the EP-summed
      counts JSON on rank 0 (interval controlled by
      ``LIGHTLLM_DUMP_DECODE_EXPERT_COUNTS_INTERVAL``, default 200 steps).
  - ``LIGHTLLM_DECODE_STATIC_EPLB_PATH``:
      When set on ``run_mode == "decode"``, loads a frozen offline-computed
      ``[num_layers, world_size, R]`` redundant-expert placement JSON once at
      startup before CUDA Graph capture. Decode routes logical experts to
      physical replicas with ``record_load=False`` and zero runtime
      rebalancing, leaving DSpark draft layers and ``QUEUE_NEXT_TARGET``
      untouched.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.eplb_placement import (
    _estimate_rank_load,
    plan_redundant_experts,
)
from lightllm.utils.dist_utils import get_global_rank, get_global_world_size, get_node_world_size
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

STATIC_DECODE_EPLB_ENV = "LIGHTLLM_DECODE_STATIC_EPLB_PATH"
DUMP_DECODE_EXPERT_COUNTS_PATH_ENV = "LIGHTLLM_DUMP_DECODE_EXPERT_COUNTS_PATH"
DUMP_DECODE_EXPERT_COUNTS_INTERVAL_ENV = "LIGHTLLM_DUMP_DECODE_EXPERT_COUNTS_INTERVAL"

STATIC_DECODE_EPLB_FORMAT = "lightllm_static_decode_eplb_v1"
DECODE_EXPERT_COUNTS_FORMAT = "lightllm_decode_expert_counts_v1"
DEFAULT_DUMP_INTERVAL = 200
PLACEMENT_MODE_REDUNDANT_ONLY = "redundant_only"
PLACEMENT_MODE_FULL_PERMUTATION = "full_permutation"
VALID_PLACEMENT_MODES = (PLACEMENT_MODE_REDUNDANT_ONLY, PLACEMENT_MODE_FULL_PERMUTATION)


def get_decode_static_eplb_path() -> str:
    return os.environ.get(STATIC_DECODE_EPLB_ENV, "").strip()


def get_dump_decode_expert_counts_path() -> str:
    return os.environ.get(DUMP_DECODE_EXPERT_COUNTS_PATH_ENV, "").strip()


def get_dump_decode_expert_counts_interval() -> int:
    raw = os.environ.get(DUMP_DECODE_EXPERT_COUNTS_INTERVAL_ENV, "").strip()
    if not raw:
        return DEFAULT_DUMP_INTERVAL
    interval = int(raw)
    if interval <= 0:
        raise ValueError(f"{DUMP_DECODE_EXPERT_COUNTS_INTERVAL_ENV} must be > 0, got {interval}")
    return interval


def is_decode_static_eplb_enabled(args: Any) -> bool:
    """Return True when static Decode EPLB is explicitly enabled on a decode worker."""
    path = get_decode_static_eplb_path()
    if not path:
        return False
    if getattr(args, "run_mode", None) != "decode":
        return False
    if getattr(args, "enable_prefill_eplb", False):
        raise ValueError(f"{STATIC_DECODE_EPLB_ENV} cannot be combined with --enable_prefill_eplb")
    if not getattr(args, "enable_ep_moe", False):
        raise ValueError(f"{STATIC_DECODE_EPLB_ENV} requires --enable_ep_moe")
    if getattr(args, "ep_moe_backend", None) == "triton":
        raise ValueError(f"--ep_moe_backend triton does not support {STATIC_DECODE_EPLB_ENV}")
    return True


def _validate_layer_placement_rows(
    rows: Any,
    *,
    layer_num: int,
    num_logical_experts: int,
    world_size: int,
) -> torch.Tensor:
    if not isinstance(rows, list) or len(rows) != world_size:
        raise ValueError(
            f"static decode EPLB layer {layer_num} must have {world_size} rank entries, "
            f"got {type(rows).__name__} of len {len(rows) if isinstance(rows, list) else 'N/A'}"
        )
    if num_logical_experts <= 0 or num_logical_experts % world_size != 0:
        raise ValueError(
            f"num_logical_experts ({num_logical_experts}) must be positive and divisible by world_size ({world_size})"
        )
    num_primary_per_rank = num_logical_experts // world_size
    redundant_per_rank: Optional[int] = None
    parsed_rows: List[List[int]] = []
    for rank, slot_list in enumerate(rows):
        if not isinstance(slot_list, list) or len(slot_list) == 0:
            raise ValueError(f"static decode EPLB layer {layer_num} rank {rank} must have >= 1 redundant expert")
        if redundant_per_rank is None:
            redundant_per_rank = len(slot_list)
        elif len(slot_list) != redundant_per_rank:
            raise ValueError(
                f"static decode EPLB layer {layer_num} rank {rank} has {len(slot_list)} redundant experts, "
                f"expected uniform {redundant_per_rank}"
            )
        seen_on_rank = set()
        parsed_slots: List[int] = []
        for eid in slot_list:
            if isinstance(eid, bool) or not isinstance(eid, int):
                raise ValueError(f"static decode EPLB layer {layer_num} rank {rank} expert id must be int, got {eid!r}")
            if not (0 <= eid < num_logical_experts):
                raise ValueError(
                    f"static decode EPLB layer {layer_num} rank {rank} expert id {eid} out of range "
                    f"[0, {num_logical_experts})"
                )
            if eid // num_primary_per_rank == rank:
                raise ValueError(
                    f"static decode EPLB layer {layer_num} rank {rank} cannot replicate its own primary expert {eid}"
                )
            if eid in seen_on_rank:
                raise ValueError(
                    f"static decode EPLB layer {layer_num} rank {rank} has duplicate redundant expert {eid}"
                )
            seen_on_rank.add(eid)
            parsed_slots.append(eid)
        parsed_rows.append(parsed_slots)
    return torch.tensor(parsed_rows, dtype=torch.int64)


def _validate_full_permutation_layer_rows(
    rows: Any,
    *,
    layer_num: int,
    num_logical_experts: int,
    world_size: int,
) -> torch.Tensor:
    if not isinstance(rows, list) or len(rows) != world_size:
        raise ValueError(
            f"static decode EPLB full_permutation layer {layer_num} must have {world_size} rank entries, "
            f"got {type(rows).__name__} of len {len(rows) if isinstance(rows, list) else 'N/A'}"
        )
    if num_logical_experts <= 0 or num_logical_experts % world_size != 0:
        raise ValueError(
            f"num_logical_experts ({num_logical_experts}) must be positive and divisible by world_size ({world_size})"
        )
    num_primary_per_rank = num_logical_experts // world_size
    slots_per_rank: Optional[int] = None
    parsed_rows: List[List[int]] = []
    covered_logical = set()
    for rank, slot_list in enumerate(rows):
        if not isinstance(slot_list, list) or len(slot_list) < num_primary_per_rank:
            raise ValueError(
                f"static decode EPLB full_permutation layer {layer_num} rank {rank} must have >= "
                f"{num_primary_per_rank} experts, got {len(slot_list) if isinstance(slot_list, list) else 'N/A'}"
            )
        if slots_per_rank is None:
            slots_per_rank = len(slot_list)
        elif len(slot_list) != slots_per_rank:
            raise ValueError(
                f"static decode EPLB full_permutation layer {layer_num} rank {rank} has {len(slot_list)} experts, "
                f"expected uniform {slots_per_rank}"
            )
        seen_on_rank = set()
        parsed_slots: List[int] = []
        for eid in slot_list:
            if isinstance(eid, bool) or not isinstance(eid, int):
                raise ValueError(f"static decode EPLB layer {layer_num} rank {rank} expert id must be int, got {eid!r}")
            if not (0 <= eid < num_logical_experts):
                raise ValueError(
                    f"static decode EPLB layer {layer_num} rank {rank} expert id {eid} out of range "
                    f"[0, {num_logical_experts})"
                )
            if eid in seen_on_rank:
                raise ValueError(
                    f"static decode EPLB full_permutation layer {layer_num} rank {rank} has duplicate expert {eid}"
                )
            seen_on_rank.add(eid)
            covered_logical.add(eid)
            parsed_slots.append(eid)
        parsed_rows.append(parsed_slots)
    if len(covered_logical) != num_logical_experts:
        missing = sorted(set(range(num_logical_experts)) - covered_logical)[:8]
        raise ValueError(
            f"static decode EPLB full_permutation layer {layer_num} is missing {num_logical_experts - len(covered_logical)} "
            f"logical experts (sample: {missing})"
        )
    return torch.tensor(parsed_rows, dtype=torch.int64)


def build_full_permutation_logical_to_physical_map(
    rank_expert_ids: torch.Tensor,
    num_logical_experts: int,
    *,
    source_rank: Optional[int] = None,
    node_world_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(logical_to_physical [E, W], replica_counts [E])`` int32 maps for full-permutation placement."""
    if rank_expert_ids.ndim != 2:
        raise ValueError(f"rank_expert_ids must have shape [world_size, slots_per_rank], got {tuple(rank_expert_ids.shape)}")
    world_size, slots_per_rank = int(rank_expert_ids.shape[0]), int(rank_expert_ids.shape[1])
    replicas: List[List[int]] = [[] for _ in range(num_logical_experts)]
    for rank in range(world_size):
        row = rank_expert_ids[rank].tolist()
        for local_slot, logical_id in enumerate(row):
            replicas[int(logical_id)].append(rank * slots_per_rank + local_slot)

    logical_to_physical = torch.full((num_logical_experts, world_size), -1, dtype=torch.int32)
    replica_counts = torch.zeros((num_logical_experts,), dtype=torch.int32)
    source_node = None
    if source_rank is not None:
        if node_world_size is None or node_world_size <= 0:
            raise ValueError("node_world_size must be positive when source_rank is specified")
        source_node = int(source_rank) // int(node_world_size)

    for logical_id, phys_list in enumerate(replicas):
        if not phys_list:
            raise ValueError(f"full_permutation placement is missing logical expert {logical_id}")
        if len(phys_list) > world_size:
            raise ValueError(
                f"full_permutation logical expert {logical_id} has {len(phys_list)} replicas > world_size {world_size}"
            )
        selected = phys_list
        if source_node is not None:
            same_node = [p for p in phys_list if (p // slots_per_rank) // int(node_world_size) == source_node]
            if same_node:
                selected = same_node
            rot = int(source_rank) % len(selected)
            if rot:
                selected = selected[rot:] + selected[:rot]
        count = len(selected)
        replica_counts[logical_id] = count
        for idx, phys_id in enumerate(selected):
            logical_to_physical[logical_id, idx] = phys_id
    return logical_to_physical, replica_counts


@lru_cache(maxsize=8)
def _load_static_decode_eplb_cached(
    path: str,
    mtime_ns: int,
    file_size: int,
    num_logical_experts: int,
    world_size: int,
) -> Tuple[str, int, Dict[int, torch.Tensor]]:
    del mtime_ns, file_size
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"static decode EPLB file {path} must contain a JSON object")

    placement_mode = str(payload.get("placement_mode", PLACEMENT_MODE_REDUNDANT_ONLY)).strip().lower()
    if placement_mode not in VALID_PLACEMENT_MODES:
        raise ValueError(
            f"static decode EPLB {path} unsupported placement_mode={placement_mode!r}, expected one of {VALID_PLACEMENT_MODES}"
        )

    declared_experts = payload.get("num_logical_experts")
    if declared_experts is not None and int(declared_experts) != num_logical_experts:
        raise ValueError(
            f"static decode EPLB {path} num_logical_experts={declared_experts} != model {num_logical_experts}"
        )
    declared_world = payload.get("world_size")
    if declared_world is not None and int(declared_world) != world_size:
        raise ValueError(f"static decode EPLB {path} world_size={declared_world} != runtime {world_size}")

    raw_layers: Dict[int, Any] = {}
    if "layers" in payload:
        layers_obj = payload["layers"]
        if not isinstance(layers_obj, dict) or not layers_obj:
            raise ValueError(f"static decode EPLB {path} 'layers' must be a non-empty object")
        for key, value in layers_obj.items():
            raw_layers[int(key)] = value
    elif "placement" in payload:
        placement_list = payload["placement"]
        if not isinstance(placement_list, list) or not placement_list:
            raise ValueError(f"static decode EPLB {path} 'placement' must be a non-empty list")
        layer_ids = payload.get("layer_ids")
        if layer_ids is not None:
            if not isinstance(layer_ids, list) or len(layer_ids) != len(placement_list):
                raise ValueError(f"static decode EPLB {path} 'layer_ids' length must match 'placement'")
            for lid, value in zip(layer_ids, placement_list):
                raw_layers[int(lid)] = value
        else:
            for lid, value in enumerate(placement_list):
                raw_layers[lid] = value
    else:
        raise ValueError(f"static decode EPLB {path} must contain 'layers' or 'placement'")

    declared_redundant = payload.get("num_redundant_experts_per_rank")
    validated: Dict[int, torch.Tensor] = {}
    uniform_redundant: Optional[int] = int(declared_redundant) if declared_redundant is not None else None
    num_primary_per_rank = num_logical_experts // world_size if world_size > 0 and num_logical_experts % world_size == 0 else 0
    for layer_num, rows in sorted(raw_layers.items()):
        if placement_mode == PLACEMENT_MODE_FULL_PERMUTATION:
            tensor = _validate_full_permutation_layer_rows(
                rows,
                layer_num=layer_num,
                num_logical_experts=num_logical_experts,
                world_size=world_size,
            )
            r = int(tensor.shape[1]) - num_primary_per_rank
        else:
            tensor = _validate_layer_placement_rows(
                rows,
                layer_num=layer_num,
                num_logical_experts=num_logical_experts,
                world_size=world_size,
            )
            r = int(tensor.shape[1])
        if uniform_redundant is None:
            uniform_redundant = r
        elif r != uniform_redundant:
            raise ValueError(
                f"static decode EPLB {path} layer {layer_num} has {r} redundant experts/rank, expected {uniform_redundant}"
            )
        validated[layer_num] = tensor

    if placement_mode == PLACEMENT_MODE_FULL_PERMUTATION:
        if uniform_redundant is None or uniform_redundant < 0:
            raise ValueError(f"static decode EPLB {path} full_permutation requires redundant_per_rank >= 0")
    else:
        if uniform_redundant is None or uniform_redundant <= 0:
            raise ValueError(f"static decode EPLB {path} must define at least one layer with redundant experts")
    return placement_mode, uniform_redundant, validated


def load_static_decode_eplb_spec(
    path: str,
    *,
    num_logical_experts: int,
    world_size: int,
) -> Tuple[str, int, Dict[int, torch.Tensor]]:
    stat = os.stat(path)
    return _load_static_decode_eplb_cached(
        os.path.abspath(path),
        stat.st_mtime_ns,
        stat.st_size,
        int(num_logical_experts),
        int(world_size),
    )


def load_static_decode_eplb_placement(
    path: str,
    *,
    num_logical_experts: int,
    world_size: int,
) -> Tuple[int, Dict[int, torch.Tensor]]:
    _, num_redundant, layers = load_static_decode_eplb_spec(
        path,
        num_logical_experts=num_logical_experts,
        world_size=world_size,
    )
    return num_redundant, layers


def get_decode_static_eplb_num_redundant_experts_per_rank(
    args: Any,
    *,
    num_logical_experts: int,
    world_size: int,
) -> int:
    if not is_decode_static_eplb_enabled(args):
        return 0
    num_redundant, _ = load_static_decode_eplb_placement(
        get_decode_static_eplb_path(),
        num_logical_experts=num_logical_experts,
        world_size=world_size,
    )
    return num_redundant


def load_static_decode_eplb_layer_spec(
    path: str,
    *,
    layer_num: int,
    num_logical_experts: int,
    world_size: int,
) -> Tuple[str, torch.Tensor]:
    placement_mode, _, layers = load_static_decode_eplb_spec(
        path,
        num_logical_experts=num_logical_experts,
        world_size=world_size,
    )
    if layer_num not in layers:
        raise ValueError(f"static decode EPLB {path} is missing layer {layer_num}")
    return placement_mode, layers[layer_num].clone()


def load_static_decode_eplb_layer_placement(
    path: str,
    *,
    layer_num: int,
    num_logical_experts: int,
    world_size: int,
) -> torch.Tensor:
    _, tensor = load_static_decode_eplb_layer_spec(
        path,
        layer_num=layer_num,
        num_logical_experts=num_logical_experts,
        world_size=world_size,
    )
    return tensor


def _plan_full_permutation_layer(
    weights: Sequence[float],
    *,
    world_size: int,
    num_redundant_experts_per_rank: int,
) -> Tuple[List[List[int]], List[float]]:
    """Plan a full-permutation LPT placement across all ranks with optional hot-expert replication."""
    num_logical_experts = len(weights)
    if num_logical_experts <= 0 or num_logical_experts % world_size != 0:
        raise ValueError(
            f"num_logical_experts ({num_logical_experts}) must be positive and divisible by world_size ({world_size})"
        )
    if num_redundant_experts_per_rank < 0:
        raise ValueError(f"num_redundant_experts_per_rank must be >= 0, got {num_redundant_experts_per_rank}")
    num_primary_per_rank = num_logical_experts // world_size
    slots_per_rank = num_primary_per_rank + num_redundant_experts_per_rank
    if slots_per_rank > num_logical_experts:
        raise ValueError(
            f"slots_per_rank ({slots_per_rank}) cannot exceed num_logical_experts ({num_logical_experts})"
        )

    w = [max(0.0, float(v)) for v in weights]
    reps = [1] * num_logical_experts
    extra_slots = num_redundant_experts_per_rank * world_size
    for _ in range(extra_slots):
        best_e = max(
            (e for e in range(num_logical_experts) if reps[e] < world_size),
            key=lambda e: (w[e] / reps[e], -e),
        )
        reps[best_e] += 1

    rank_slots: List[List[int]] = [[] for _ in range(world_size)]
    rank_loads: List[float] = [0.0] * world_size

    # Place replicated experts first (highest multiplicity first, then highest per-copy load)
    # onto k distinct least-loaded ranks. If choosing purely by load would leave fewer than
    # max_future_k non-full ranks, fall back to max-remaining-capacity (Gale-Ryser feasibility).
    replicated_experts = sorted(
        (e for e in range(num_logical_experts) if reps[e] > 1),
        key=lambda e: (reps[e], w[e] / reps[e], -e),
        reverse=True,
    )
    for idx, eid in enumerate(replicated_experts):
        k = reps[eid]
        per_copy_load = w[eid] / float(k)
        eligible = [r for r in range(world_size) if len(rank_slots[r]) < slots_per_rank]
        if len(eligible) < k:
            raise RuntimeError(
                f"full_permutation planner could not find {k} distinct ranks with free slots for expert {eid}"
            )
        chosen = sorted(eligible, key=lambda r: (rank_loads[r], len(rank_slots[r]), r))[:k]
        max_future_k = max((reps[x] for x in replicated_experts[idx + 1 :]), default=0)
        if max_future_k > 0:
            chosen_set = set(chosen)
            remaining_non_full = sum(
                1 for r in range(world_size) if len(rank_slots[r]) + (1 if r in chosen_set else 0) < slots_per_rank
            )
            if remaining_non_full < max_future_k:
                chosen = sorted(eligible, key=lambda r: (len(rank_slots[r]), rank_loads[r], r))[:k]
        for r in chosen:
            rank_slots[r].append(eid)
            rank_loads[r] += per_copy_load

    unique_experts = sorted(
        (e for e in range(num_logical_experts) if reps[e] == 1),
        key=lambda e: (w[e], -e),
        reverse=True,
    )
    for eid in unique_experts:
        best_r = min(
            (r for r in range(world_size) if len(rank_slots[r]) < slots_per_rank),
            key=lambda r: (rank_loads[r], len(rank_slots[r]), r),
        )
        rank_slots[best_r].append(eid)
        rank_loads[best_r] += w[eid]

    for r in range(world_size):
        rank_slots[r].sort()
    return rank_slots, rank_loads


def plan_static_decode_eplb_placement(
    counts: torch.Tensor | Sequence[Sequence[float]],
    *,
    world_size: int,
    num_redundant_experts_per_rank: int,
    layer_ids: Optional[Sequence[int]] = None,
    node_world_size: Optional[int] = None,
    expert_alignment: Optional[int] = None,
    placement_mode: str = PLACEMENT_MODE_REDUNDANT_ONLY,
) -> Dict[str, Any]:
    """Build a validated static Decode EPLB JSON payload from ``[num_layers, num_logical_experts]`` counts."""
    placement_mode = str(placement_mode).strip().lower()
    if placement_mode not in VALID_PLACEMENT_MODES:
        raise ValueError(f"Unsupported placement_mode={placement_mode!r}, expected one of {VALID_PLACEMENT_MODES}")

    counts_tensor = torch.as_tensor(counts, dtype=torch.float64, device="cpu")
    if counts_tensor.ndim != 2:
        raise ValueError(f"counts must have shape [num_layers, num_logical_experts], got {tuple(counts_tensor.shape)}")
    num_layers, num_logical_experts = counts_tensor.shape
    if layer_ids is None:
        resolved_layer_ids = list(range(num_layers))
    else:
        resolved_layer_ids = [int(lid) for lid in layer_ids]
        if len(resolved_layer_ids) != num_layers:
            raise ValueError(f"layer_ids length ({len(resolved_layer_ids)}) != counts rows ({num_layers})")

    resolved_node_world_size = world_size if node_world_size is None else int(node_world_size)
    if resolved_node_world_size <= 0 or world_size % resolved_node_world_size != 0:
        raise ValueError(f"world_size ({world_size}) must be divisible by node_world_size ({resolved_node_world_size})")
    num_nodes = world_size // resolved_node_world_size

    # plan_redundant_experts expects [samples, layers, source_nodes, experts].
    source_load = counts_tensor.unsqueeze(0).unsqueeze(2)
    if num_nodes > 1:
        source_load = source_load.expand(1, num_layers, num_nodes, num_logical_experts) / float(num_nodes)

    no_redundant = torch.full((num_layers, world_size, 0), -1, dtype=torch.int64)
    baseline_rank_load = _estimate_rank_load(source_load, no_redundant, expert_alignment, resolved_node_world_size)
    baseline_critical = baseline_rank_load.max(dim=-1).values.sum()
    baseline_mean = baseline_rank_load.mean(dim=-1).sum().clamp_min(1.0)

    if placement_mode == PLACEMENT_MODE_FULL_PERMUTATION:
        layers_dict: Dict[str, List[List[int]]] = {}
        planned_loads_rows: List[List[float]] = []
        for idx, lid in enumerate(resolved_layer_ids):
            rank_slots, rank_loads = _plan_full_permutation_layer(
                counts_tensor[idx].tolist(),
                world_size=world_size,
                num_redundant_experts_per_rank=num_redundant_experts_per_rank,
            )
            layers_dict[str(lid)] = rank_slots
            planned_loads_rows.append(rank_loads)
        planned_rank_load = torch.tensor(planned_loads_rows, dtype=torch.float64)
        planned_critical = planned_rank_load.max(dim=-1).values.sum()
        planned_mean = planned_rank_load.mean(dim=-1).sum().clamp_min(1.0)
        estimated_gain = float(((baseline_critical - planned_critical) / baseline_critical.clamp_min(1.0)).item())
        return {
            "format": STATIC_DECODE_EPLB_FORMAT,
            "placement_mode": PLACEMENT_MODE_FULL_PERMUTATION,
            "num_logical_experts": int(num_logical_experts),
            "world_size": int(world_size),
            "node_world_size": int(resolved_node_world_size),
            "num_redundant_experts_per_rank": int(num_redundant_experts_per_rank),
            "expert_alignment": expert_alignment,
            "metrics": {
                "baseline_imbalance_ratio": float((baseline_critical / baseline_mean).item()),
                "planned_imbalance_ratio": float((planned_critical / planned_mean).item()),
                "estimated_gain": estimated_gain,
            },
            "layers": layers_dict,
        }

    placement = plan_redundant_experts(
        source_load,
        num_ranks=world_size,
        num_redundant_experts_per_rank=num_redundant_experts_per_rank,
        expert_alignment=expert_alignment,
        node_world_size=resolved_node_world_size,
    )

    planned_rank_load = _estimate_rank_load(source_load, placement, expert_alignment, resolved_node_world_size)
    planned_critical = planned_rank_load.max(dim=-1).values.sum()
    planned_mean = planned_rank_load.mean(dim=-1).sum().clamp_min(1.0)
    estimated_gain = float(((baseline_critical - planned_critical) / baseline_critical.clamp_min(1.0)).item())

    return {
        "format": STATIC_DECODE_EPLB_FORMAT,
        "placement_mode": PLACEMENT_MODE_REDUNDANT_ONLY,
        "num_logical_experts": int(num_logical_experts),
        "world_size": int(world_size),
        "node_world_size": int(resolved_node_world_size),
        "num_redundant_experts_per_rank": int(num_redundant_experts_per_rank),
        "expert_alignment": expert_alignment,
        "metrics": {
            "baseline_imbalance_ratio": float((baseline_critical / baseline_mean).item()),
            "planned_imbalance_ratio": float((planned_critical / planned_mean).item()),
            "estimated_gain": estimated_gain,
        },
        "layers": {
            str(lid): placement[idx].tolist()
            for idx, lid in enumerate(resolved_layer_ids)
        },
    }


def plan_static_decode_eplb_file(
    counts_path: str,
    output_path: str,
    *,
    num_redundant_experts_per_rank: int = 2,
    world_size: Optional[int] = None,
    node_world_size: Optional[int] = None,
    expert_alignment: Optional[int] = None,
    placement_mode: str = PLACEMENT_MODE_REDUNDANT_ONLY,
) -> Dict[str, Any]:
    """Read a dumped Decode expert-counts JSON and write a static Decode EPLB placement JSON."""
    with open(counts_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    resolved_world_size = int(world_size if world_size is not None else data["world_size"])
    resolved_node_world_size = (
        int(node_world_size)
        if node_world_size is not None
        else int(data.get("node_world_size", resolved_world_size))
    )
    payload = plan_static_decode_eplb_placement(
        data["counts"],
        world_size=resolved_world_size,
        num_redundant_experts_per_rank=num_redundant_experts_per_rank,
        layer_ids=data.get("layer_ids"),
        node_world_size=resolved_node_world_size,
        expert_alignment=expert_alignment,
        placement_mode=placement_mode,
    )
    _atomic_write_json(output_path, payload)
    return payload


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


class DecodeExpertCountDumper:
    """Accumulates per-layer Decode routed-expert counts in static GPU memory and dumps JSON periodically."""

    def __init__(
        self,
        *,
        output_path: str,
        layer_ids: Sequence[int],
        num_logical_experts: int,
        interval: int,
        device: torch.device,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        node_world_size: Optional[int] = None,
    ) -> None:
        if not layer_ids:
            raise ValueError("DecodeExpertCountDumper requires at least one MoE layer")
        if interval <= 0:
            raise ValueError(f"interval must be > 0, got {interval}")
        self.output_path = output_path
        self.layer_ids = [int(lid) for lid in layer_ids]
        self.num_logical_experts = int(num_logical_experts)
        self.interval = int(interval)
        self.rank = get_global_rank() if rank is None else int(rank)
        self.world_size = get_global_world_size() if world_size is None else int(world_size)
        self.node_world_size = get_node_world_size() if node_world_size is None else int(node_world_size)
        self.counts = torch.zeros((len(self.layer_ids), self.num_logical_experts), dtype=torch.int64, device=device)
        self.step_count = 0

    def counter_for_index(self, idx: int) -> torch.Tensor:
        return self.counts[idx]

    def reset(self) -> None:
        self.counts.zero_()
        self.step_count = 0

    def step(self) -> bool:
        """Advance step counter unconditionally in lockstep across EP ranks; dump every ``interval`` steps."""
        self.step_count += 1
        if self.step_count % self.interval != 0:
            return False
        self.dump()
        return True

    def dump(self) -> None:
        global_counts = self.counts.clone()
        if self.world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
        if self.rank != 0:
            return
        payload = {
            "format": DECODE_EXPERT_COUNTS_FORMAT,
            "steps": self.step_count,
            "world_size": self.world_size,
            "node_world_size": self.node_world_size,
            "num_logical_experts": self.num_logical_experts,
            "layer_ids": self.layer_ids,
            "counts": global_counts.cpu().tolist(),
        }
        _atomic_write_json(self.output_path, payload)
        logger.info(
            "Dumped decode expert routing counts to %s (steps=%d, layers=%d, experts=%d)",
            self.output_path,
            self.step_count,
            len(self.layer_ids),
            self.num_logical_experts,
        )


def create_decode_expert_count_dumper(model: Any) -> Optional[DecodeExpertCountDumper]:
    """Attach CUDA-Graph-safe per-layer Decode routing counters when env var is set."""
    output_path = get_dump_decode_expert_counts_path()
    if not output_path:
        return None
    if getattr(model, "is_mtp_draft_model", False):
        return None
    args = getattr(model, "args", None)
    if getattr(args, "run_mode", None) not in ("decode", "normal"):
        return None

    moe_entries: List[Tuple[int, Any]] = []
    num_logical_experts: Optional[int] = None
    device: Optional[torch.device] = None
    for idx, layer_weight in enumerate(getattr(model, "trans_layers_weight", ())):
        experts = getattr(layer_weight, "experts", None)
        if experts is None:
            experts = getattr(layer_weight, "experts_", None)
        if experts is None:
            continue
        n_experts = getattr(experts, "n_routed_experts", None)
        if n_experts is None:
            continue
        if num_logical_experts is None:
            num_logical_experts = int(n_experts)
        elif int(n_experts) != num_logical_experts:
            raise ValueError(
                f"Decode expert count dumper requires uniform n_routed_experts across layers, "
                f"got {n_experts} vs {num_logical_experts}"
            )
        if device is None:
            w13 = getattr(experts, "w13", None)
            w_tensor = getattr(w13, "weight", None)
            if w_tensor is not None:
                device = w_tensor.device
        layer_id = int(getattr(experts, "layer_num_", getattr(layer_weight, "layer_num_", idx)))
        moe_entries.append((layer_id, experts))

    if not moe_entries or num_logical_experts is None:
        return None
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    dumper = DecodeExpertCountDumper(
        output_path=output_path,
        layer_ids=[lid for lid, _ in moe_entries],
        num_logical_experts=num_logical_experts,
        interval=get_dump_decode_expert_counts_interval(),
        device=device,
    )
    for idx, (_lid, experts) in enumerate(moe_entries):
        experts._decode_route_counter = dumper.counter_for_index(idx)
    logger.info(
        "Enabled Decode expert count dumper -> %s (interval=%d, layers=%d, experts=%d)",
        output_path,
        dumper.interval,
        len(moe_entries),
        num_logical_experts,
    )
    return dumper


def _main() -> None:
    parser = argparse.ArgumentParser(description="Plan static Decode EPLB placement JSON from dumped expert counts.")
    parser.add_argument("--counts", required=True, help="Path to dumped decode expert counts JSON.")
    parser.add_argument("--output", required=True, help="Output path for static decode EPLB placement JSON.")
    parser.add_argument("--redundant-per-rank", type=int, default=2, help="Redundant experts per EP rank (default: 2).")
    parser.add_argument(
        "--placement-mode",
        choices=VALID_PLACEMENT_MODES,
        default=PLACEMENT_MODE_REDUNDANT_ONLY,
        help="Placement strategy: redundant_only (default) or full_permutation (permutes all experts across ranks).",
    )
    parser.add_argument("--world-size", type=int, default=None, help="Override EP world size.")
    parser.add_argument("--node-world-size", type=int, default=None, help="Override per-node EP world size.")
    parser.add_argument("--expert-alignment", type=int, default=None, help="Optional per-expert token alignment.")
    ns = parser.parse_args()
    payload = plan_static_decode_eplb_file(
        ns.counts,
        ns.output,
        num_redundant_experts_per_rank=ns.redundant_per_rank,
        world_size=ns.world_size,
        node_world_size=ns.node_world_size,
        expert_alignment=ns.expert_alignment,
        placement_mode=ns.placement_mode,
    )
    metrics = payload["metrics"]
    print(
        f"Wrote static decode EPLB placement to {ns.output} "
        f"(mode={payload['placement_mode']}, layers={len(payload['layers'])}, world_size={payload['world_size']}, "
        f"redundant_per_rank={payload['num_redundant_experts_per_rank']}, "
        f"imbalance {metrics['baseline_imbalance_ratio']:.4f} -> {metrics['planned_imbalance_ratio']:.4f}, "
        f"estimated_gain={metrics['estimated_gain'] * 100:.2f}%)"
    )


if __name__ == "__main__":
    _main()
