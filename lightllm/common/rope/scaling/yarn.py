import math
from typing import Any, Mapping

import torch

from ..config import RopeConfig
from ..utils import cos_sin_from_inv_freq, get_scaling_factor


class YarnRopeConfig(RopeConfig):
    @staticmethod
    def _mscale(factor: float, mscale: float = 1.0) -> float:
        if factor <= 1:
            return 1.0
        return 0.1 * mscale * math.log(factor) + 1.0

    def _init_scaling(self, params: Mapping[str, Any]) -> None:
        self.original_max_position_embeddings = int(params["original_max_position_embeddings"])
        self.factor = get_scaling_factor(params, original_length=self.original_max_position_embeddings)
        self.beta_fast = params.get("beta_fast") or 32.0
        self.beta_slow = params.get("beta_slow") or 1.0
        self.truncate = params.get("truncate", True)

        # The rotary multiplier and the full QK score multiplier are independent.
        mscale = params.get("mscale")
        mscale_all_dim = params.get("mscale_all_dim")
        all_dim_scale = self._mscale(self.factor, mscale=mscale_all_dim) if mscale_all_dim else 1.0
        self.softmax_scale_factor = all_dim_scale ** 2
        attention_factor = params.get("attention_factor")
        if attention_factor is not None:
            self.attention_factor = float(attention_factor)
        elif mscale and mscale_all_dim:
            self.attention_factor = self._mscale(self.factor, mscale=mscale) / all_dim_scale
        else:
            self.attention_factor = self._mscale(self.factor)

    def _scaling_key(self) -> tuple:
        return (
            self.original_max_position_embeddings,
            self.factor,
            self.beta_fast,
            self.beta_slow,
            self.truncate,
            self.attention_factor,
            self.softmax_scale_factor,
        )

    def build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        rotary_dim = self.rotary_dim
        original = self.original_max_position_embeddings
        pos_freqs = self.base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        inv_freq_extrap = 1.0 / pos_freqs
        inv_freq_interp = 1.0 / (self.factor * pos_freqs)

        low = (rotary_dim * math.log(original / (self.beta_fast * 2 * math.pi))) / (2 * math.log(self.base))
        high = (rotary_dim * math.log(original / (self.beta_slow * 2 * math.pi))) / (2 * math.log(self.base))
        if self.truncate:
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, rotary_dim - 1)
        if low == high:
            high += 0.001
        indices = torch.arange(rotary_dim // 2, dtype=torch.float32)
        inv_freq_mask = 1 - torch.clamp((indices - low) / (high - low), min=0, max=1)
        inv_freq = inv_freq_interp * (1 - inv_freq_mask) + inv_freq_extrap * inv_freq_mask

        positions = torch.arange(self.max_position, dtype=torch.float32)
        return cos_sin_from_inv_freq(positions, inv_freq, attention_factor=self.attention_factor)
