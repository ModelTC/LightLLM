"""Rotary embeddings with per-device tables shared across layers and models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import torch

from .config import RopeConfig, RopeTableKey

if TYPE_CHECKING:
    from lightllm.platform import DeviceLike


class _RopeBase:
    """Share cos/sin tables across Rope and MRope instances."""

    _tables: dict[tuple[RopeTableKey, torch.dtype, DeviceLike], tuple[torch.Tensor, torch.Tensor]] = {}

    def __init__(self, config: RopeConfig, dtype: torch.dtype, device: Optional[DeviceLike] = None) -> None:
        self.config = config
        if device is None:
            from lightllm.platform import get_device

            target_device: DeviceLike = get_device()
        else:
            target_device = device
        key = (config.table_key(), dtype, target_device)
        if key not in self._tables:
            cos, sin = config.build_cos_sin()
            self._tables[key] = cos.to(device=target_device, dtype=dtype), sin.to(device=target_device, dtype=dtype)
        self.cos_cached, self.sin_cached = self._tables[key]

    @classmethod
    def clear_cache(cls) -> None:
        cls._tables.clear()


class Rope(_RopeBase):
    """In-place NeoX or GPT-J rotation."""

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        """Rotate Q and optional K at positions [T]."""
        from .kernels.rope import rope_fwd

        # For stacked tables, the model already includes the block offset in positions.
        rope_fwd(
            q,
            k,
            self.cos_cached,
            self.sin_cached,
            positions,
            rotary_dim=self.config.rotary_dim,
            is_neox_style=self.config.is_neox_style,
        )

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        return self.forward(positions, q, k)


class MRope(_RopeBase):
    """Three-axis multimodal RoPE."""

    def __init__(self, config: RopeConfig, dtype: torch.dtype, device: Optional[DeviceLike] = None) -> None:
        section = config.mrope_section
        assert section is not None and len(section) == 3, f"mrope_section must have three values, got {section}"
        assert min(section) >= 0, f"mrope_section values must be non-negative, got {section}"
        super().__init__(config, dtype=dtype, device=device)

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor) -> None:
        """Rotate Q and K at positions [3, T]."""
        from .kernels.mrope import mrope_fwd

        mrope_fwd(
            q,
            k,
            self.cos_cached,
            self.sin_cached,
            positions,
            rotary_dim=self.config.rotary_dim,
            mrope_section=self.config.mrope_section,
            is_interleaved=self.config.mrope_interleaved,
            is_neox_style=self.config.is_neox_style,
        )

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor) -> None:
        return self.forward(positions, q, k)


class MultiAxisRope:
    """Rotate disjoint channel ranges with independent tables."""

    def __init__(self, axes: Sequence[Rope]) -> None:
        self.axes = tuple(axes)
        self.head_dim = sum(rope.config.head_dim for rope in self.axes)

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        start = 0
        for axis, rope in enumerate(self.axes):
            end = start + rope.config.head_dim
            rope.forward(positions[axis], q[..., start:end], None if k is None else k[..., start:end])
            start = end

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        return self.forward(positions, q, k)


def get_rope(
    config: RopeConfig,
    dtype: torch.dtype,
    device: Optional[DeviceLike] = None,
    rope_cls: type[Rope] | type[MRope] = Rope,
) -> Rope | MRope:
    # A multimodal target (MRope) and its text-only draft (Rope) can share the same config.
    return rope_cls(config, dtype=dtype, device=device)
