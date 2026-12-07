from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QSAAttConfig:
    """QSA calls share one implementation; the per-layer cache views live on the layer."""


@dataclass
class QSAAttInputs:
    """Tensors of one QSA call. The execution state and batch are built outside the backend."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    execution: QSAExecutionState
    control: QSAAttControl
    batch: QSABatch
    max_visible_length: int | None
    tp_world_size: int
    tp_rank: int
    dist_group: object
