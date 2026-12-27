from typing import Any, Mapping

import torch

from ..config import RopeConfig
from ..utils import cos_sin_from_inv_freq, get_scaling_factor


class DynamicNTKRopeConfig(RopeConfig):
    def _init_scaling(self, params: Mapping[str, Any]) -> None:
        self.max_position_embeddings = int(params["max_position_embeddings"])
        self.factor = get_scaling_factor(params)

    def _scaling_key(self) -> tuple:
        return (self.max_position_embeddings, self.factor)

    def build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        rotary_dim = self.rotary_dim
        unscaled_length = min(self.max_position, self.max_position_embeddings)
        exponents = torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim
        cos = torch.empty((self.max_position, rotary_dim // 2), dtype=torch.float32)
        sin = torch.empty_like(cos)
        positions = torch.arange(unscaled_length, dtype=torch.float32)
        cos[:unscaled_length], sin[:unscaled_length] = cos_sin_from_inv_freq(positions, 1.0 / (self.base ** exponents))

        if self.max_position > self.max_position_embeddings:
            positions = torch.arange(self.max_position_embeddings, self.max_position, dtype=torch.float64)
            ntk_scale = self.factor * (positions + 1) / self.max_position_embeddings - (self.factor - 1)
            scaled_base = self.base * ntk_scale ** (rotary_dim / (rotary_dim - 2))
            inv_freq = (1.0 / (scaled_base[:, None] ** exponents.double()[None, :])).float()
            freqs = positions.float()[:, None] * inv_freq
            cos[unscaled_length:], sin[unscaled_length:] = torch.cos(freqs), torch.sin(freqs)
        return cos, sin
