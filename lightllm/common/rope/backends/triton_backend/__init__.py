"""Triton GPU RoPE backend."""

from typing import Optional, Tuple

import torch

from .. import RopeBackend
from .mrope import mrope_fwd
from .rope import rope_fwd


class TritonRopeBackend(RopeBackend):
    """High-performance Triton backend for CUDA/Triton-capable accelerators."""

    name = "triton"
    default_device = "cuda"

    def apply_rope(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        rotary_dim: int,
        is_neox_style: bool = True,
    ) -> None:
        rope_fwd(q, k, cos, sin, positions, rotary_dim, is_neox_style)

    def apply_mrope(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        rotary_dim: int,
        mrope_section: Tuple[int, ...],
        is_interleaved: bool,
    ) -> None:
        mrope_fwd(q, k, cos, sin, positions, rotary_dim, mrope_section, is_interleaved)
