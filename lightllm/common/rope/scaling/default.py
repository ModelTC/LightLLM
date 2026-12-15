from typing import Any, Mapping

import torch

from ..config import RopeConfig
from ..utils import cos_sin_from_inv_freq, get_scaling_factor


class DefaultRopeConfig(RopeConfig):
    """Standard RoPE and linear position scaling."""

    def _init_scaling(self, params: Mapping[str, Any]) -> None:
        self.factor = get_scaling_factor(params)

    def _scaling_key(self) -> tuple:
        return (self.factor,)

    def build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        rotary_dim = self.rotary_dim
        inv_freq = 1.0 / (self.base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        positions = torch.arange(self.max_position, dtype=torch.float32) / self.factor
        return cos_sin_from_inv_freq(positions, inv_freq)
