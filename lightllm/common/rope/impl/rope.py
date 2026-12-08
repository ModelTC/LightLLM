from typing import Optional

import torch

from ..kernels.rope import rope_fwd
from ..spec import RopeSpec
from ..tables import build_cos_sin


class Rope:
    """Rotary position embedding of one layer type.

    Holds the cos/sin tables described by ``spec`` (``[rows, rotary_dim // 2]``, in the model
    dtype) and rotates q/k in place. Layers call it as ``self.rope(positions, q, k)``, where
    ``positions`` holds the table row of each token, normally its position in the sequence.
    """

    def __init__(self, spec: RopeSpec, cos_cached: torch.Tensor, sin_cached: torch.Tensor):
        assert cos_cached.shape == sin_cached.shape and cos_cached.shape[-1] == spec.rotary_dim // 2
        self.spec = spec
        self.cos_cached = cos_cached
        self.sin_cached = sin_cached

    @classmethod
    def build(cls, spec: RopeSpec, dtype: torch.dtype, device="cuda") -> "Rope":
        """Builds the tables of ``spec`` and moves them to ``device`` in ``dtype``."""
        cos, sin = build_cos_sin(spec)
        return cls(spec, cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype))

    @classmethod
    def from_rope(cls, other: "Rope") -> "Rope":
        """Reuses ``other``'s tables as an instance of ``cls`` (returns ``other`` if already ``cls``)."""
        return other if type(other) is cls else cls(other.spec, other.cos_cached, other.sin_cached)

    def __call__(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        is_neox_style: Optional[bool] = None,
    ) -> None:
        """Rotates the first ``spec.rotary_dim`` channels of every head of q (and k) in place.

        Args:
            positions: integer ``[T]``, the table row of each token.
            q: ``[T, Hq, head_dim]``, may be a strided view.
            k: ``[T, Hk, head_dim]`` or None (e.g. layers that reuse another layer's KV).
            is_neox_style: overrides ``spec.is_neox_style`` for callers that lay out the same
                rotation differently (the DeepSeek-V3.2 indexer).
        """
        if is_neox_style is None:
            is_neox_style = self.spec.is_neox_style
        rope_fwd(q, k, self.cos_cached, self.sin_cached, positions, self.spec.rotary_dim, is_neox_style)
