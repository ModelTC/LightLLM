from typing import Any, Mapping

import torch

from ..config import RopeConfig
from ..utils import cos_sin_from_inv_freq, get_scaling_factor


class ProportionalRopeConfig(RopeConfig):
    def _init_scaling(self, params: Mapping[str, Any]) -> None:
        self.partial_rotary_factor = params["partial_rotary_factor"]
        self.factor = get_scaling_factor(params)

    def _scaling_key(self) -> tuple:
        return (self.partial_rotary_factor, self.factor)

    def build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        rotary_dim = self.rotary_dim
        # Unrotated channels have zero frequency, so the table spans the full head.
        num_freqs = int(self.partial_rotary_factor * rotary_dim // 2)
        exponents = torch.arange(0, 2 * num_freqs, 2, dtype=torch.float32) / rotary_dim
        inv_freq = torch.zeros(rotary_dim // 2, dtype=torch.float32)
        inv_freq[:num_freqs] = 1.0 / (self.base ** exponents)
        inv_freq /= self.factor
        positions = torch.arange(self.max_position, dtype=torch.float32)
        return cos_sin_from_inv_freq(positions, inv_freq)
