import math
from typing import Any, Mapping

import torch

from ..config import RopeConfig
from ..utils import cos_sin_from_inv_freq


class NTKAlphaRopeConfig(RopeConfig):
    """One table per NTK alpha, selected by the request length."""

    def _init_scaling(self, params: Mapping[str, Any]) -> None:
        self.seq_length = int(params["seq_length"])
        max_index = max(0, math.ceil(math.log2(int(params["max_position_embeddings"]) / self.seq_length)))
        self.alphas = tuple(2 ** (index + 1) - 1 for index in range(max_index + 1))

    def _scaling_key(self) -> tuple:
        return (self.seq_length, self.alphas)

    def build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        rotary_dim = self.rotary_dim
        exponents = torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim
        positions = torch.arange(self.max_position, dtype=torch.float32)
        cos_blocks, sin_blocks = [], []
        for alpha in self.alphas:
            scaled_base = self.base * alpha ** (rotary_dim / (rotary_dim - 2))
            cos, sin = cos_sin_from_inv_freq(positions, 1.0 / (scaled_base ** exponents))
            cos_blocks.append(cos)
            sin_blocks.append(sin)
        return torch.cat(cos_blocks), torch.cat(sin_blocks)
