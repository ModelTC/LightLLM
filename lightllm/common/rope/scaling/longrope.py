import math
from typing import Any, Mapping

import torch

from ..config import RopeConfig
from ..utils import cos_sin_from_inv_freq, get_scaling_factor


class LongRopeConfig(RopeConfig):
    def _init_scaling(self, params: Mapping[str, Any]) -> None:
        self.original_max_position_embeddings = int(params["original_max_position_embeddings"])
        self.factor = get_scaling_factor(params, original_length=self.original_max_position_embeddings)
        self.short_factor = tuple(params["short_factor"])
        self.long_factor = tuple(params["long_factor"])

        attention_factor = params.get("attention_factor")
        if attention_factor is not None:
            self.attention_factor = float(attention_factor)
        elif self.factor <= 1.0:
            self.attention_factor = 1.0
        else:
            log_ratio = math.log(self.factor) / math.log(self.original_max_position_embeddings)
            self.attention_factor = math.sqrt(1 + log_ratio)

    def _scaling_key(self) -> tuple:
        return (
            self.original_max_position_embeddings,
            self.factor,
            self.short_factor,
            self.long_factor,
            self.attention_factor,
        )

    def build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        rotary_dim = self.rotary_dim
        original = self.original_max_position_embeddings
        positions = torch.arange(self.max_position, dtype=torch.float32)
        pos_freqs = self.base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        short_factor = torch.tensor(self.short_factor, dtype=torch.float32)
        short_inv_freq = 1.0 / (short_factor * pos_freqs)
        short_cos, short_sin = cos_sin_from_inv_freq(
            positions[:original], short_inv_freq, attention_factor=self.attention_factor
        )
        if self.max_position <= original:
            return short_cos, short_sin

        # The long table starts after the short one and includes positions from zero.
        long_factor = torch.tensor(self.long_factor, dtype=torch.float32)
        long_inv_freq = 1.0 / (long_factor * pos_freqs)
        long_cos, long_sin = cos_sin_from_inv_freq(positions, long_inv_freq, attention_factor=self.attention_factor)
        return torch.cat((short_cos, long_cos)), torch.cat((short_sin, long_sin))
