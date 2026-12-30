import math
from typing import Any, Mapping

import torch

from ..config import RopeConfig
from ..utils import cos_sin_from_inv_freq


class Llama3RopeConfig(RopeConfig):
    def _init_scaling(self, params: Mapping[str, Any]) -> None:
        assert params.get("factor") is not None, "llama3 RoPE requires an explicit factor"
        self.factor = float(params["factor"])
        self.low_freq_factor = params["low_freq_factor"]
        self.high_freq_factor = params["high_freq_factor"]
        self.original_max_position_embeddings = int(params["original_max_position_embeddings"])

    def _scaling_key(self) -> tuple:
        return (self.factor, self.low_freq_factor, self.high_freq_factor, self.original_max_position_embeddings)

    def build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        rotary_dim = self.rotary_dim
        inv_freq = 1.0 / (self.base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        low_freq_wavelen = self.original_max_position_embeddings / self.low_freq_factor
        high_freq_wavelen = self.original_max_position_embeddings / self.high_freq_factor
        wavelen = 2 * math.pi / inv_freq
        smooth = (self.original_max_position_embeddings / wavelen - self.low_freq_factor) / (
            self.high_freq_factor - self.low_freq_factor
        )
        smoothed = (1 - smooth) * inv_freq / self.factor + smooth * inv_freq
        inv_freq = torch.where(
            wavelen < high_freq_wavelen,
            inv_freq,
            torch.where(wavelen > low_freq_wavelen, inv_freq / self.factor, smoothed),
        )
        positions = torch.arange(self.max_position, dtype=torch.float32)
        return cos_sin_from_inv_freq(positions, inv_freq)
