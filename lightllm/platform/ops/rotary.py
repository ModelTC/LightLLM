from dataclasses import dataclass
from typing import Protocol

import torch


class RotaryEmb(Protocol):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        rotary_dim: int,
        is_neox_style: bool = True,
    ) -> None:
        ...


@dataclass(frozen=True)
class RotaryOps:
    rotary_emb: RotaryEmb
