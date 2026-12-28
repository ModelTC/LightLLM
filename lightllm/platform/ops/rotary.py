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
    # 原地旋转位置编码前向算子，按 positions 从 cos/sin 查表并旋转 q（及可选 k）的前 rotary_dim 维
    rotary_emb: RotaryEmb
