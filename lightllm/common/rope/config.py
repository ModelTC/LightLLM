"""Per-layer RoPE configuration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch

from .utils import get_rotary_dim, resolve_rope_params


@dataclass(frozen=True)
class RopeTableKey:
    config_type: type[RopeConfig]
    head_dim: int
    rotary_dim: int
    base: float
    max_position: int
    mrope_section: tuple[int, ...] | None
    scaling: tuple


@dataclass(kw_only=True, eq=False)
class RopeConfig(ABC):
    head_dim: int
    # Only the first rotary_dim channels of each head participate in RoPE.
    rotary_dim: int
    base: float
    # Positions span [0, max_position). Stacked tables can have more rows.
    max_position: int
    # NeoX (True) pairs (i, i + rotary_dim // 2). GPT-J (False) pairs (2 * i, 2 * i + 1).
    is_neox_style: bool = True
    # Channel pair counts for time, height, and width, in that order.
    mrope_section: tuple[int, ...] | None = None
    # True interleaves the three axes across frequencies. False groups frequencies by axis.
    mrope_interleaved: bool = False
    rope_params: Mapping[str, Any] = field(default_factory=dict, repr=False)
    # YaRN can scale QK logits separately from the cos/sin amplitude.
    softmax_scale_factor: float = field(default=1.0, init=False)

    def __post_init__(self) -> None:
        assert 0 < self.rotary_dim <= self.head_dim, f"rotary_dim={self.rotary_dim} outside (0, {self.head_dim}]"
        assert self.rotary_dim % 2 == 0, f"rotary_dim must be even, got {self.rotary_dim}"
        self._init_scaling(self.rope_params)

    @staticmethod
    def from_hf_config(
        model_config: Mapping[str, Any],
        head_dim: int,
        max_position: int,
        layer_type: str | None = None,
        is_neox_style: bool = True,
        mrope_interleaved: bool = False,
    ) -> RopeConfig:
        from .scaling import ROPE_CONFIGS

        params = resolve_rope_params(model_config, layer_type=layer_type)
        theta = params["rope_theta"]
        if theta is None:
            theta = model_config.get("rotary_emb_base")
        assert theta is not None, "RoPE requires rope_theta or rotary_emb_base"

        if params.get("use_dynamic_ntk"):
            params["rope_type"] = "ntk_alpha_set"
        rope_type = params.get("rope_type") or params.get("type") or "default"
        config_cls = ROPE_CONFIGS[rope_type]
        section = params.get("mrope_section")
        return config_cls(
            head_dim=head_dim,
            rotary_dim=get_rotary_dim(params, head_dim=head_dim),
            base=float(theta),
            max_position=max_position,
            is_neox_style=is_neox_style,
            mrope_section=tuple(section) if section is not None else None,
            mrope_interleaved=mrope_interleaved,
            rope_params=params,
        )

    def table_key(self) -> RopeTableKey:
        # Channel pairing and axis order only affect how kernels read the tables.
        return RopeTableKey(
            config_type=type(self),
            head_dim=self.head_dim,
            rotary_dim=self.rotary_dim,
            base=self.base,
            max_position=self.max_position,
            mrope_section=self.mrope_section,
            scaling=self._scaling_key(),
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RopeConfig) and self.table_key() == other.table_key()

    @abstractmethod
    def _init_scaling(self, params: Mapping[str, Any]) -> None:
        """Read the scaling fields used by this algorithm."""

    @abstractmethod
    def _scaling_key(self) -> tuple:
        """Return this algorithm's resolved parameters."""

    @abstractmethod
    def build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the FP32 tables on CPU."""
