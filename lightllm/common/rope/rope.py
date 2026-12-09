from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type, Union

import torch

from .config import RopeConfig
from .scaling import build_cos_sin


class Rope:
    def __init__(self, config: RopeConfig, cos_cached: torch.Tensor, sin_cached: torch.Tensor):
        self.config = config
        self.cos_cached = cos_cached
        self.sin_cached = sin_cached

    @classmethod
    def build(cls, config: RopeConfig, dtype: torch.dtype, device: Union[str, torch.device] = "cuda") -> "Rope":
        cos, sin = build_cos_sin(config)
        return cls(config, cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype))

    @classmethod
    def from_hf_config(
        cls,
        config: Mapping[str, Any],
        *,
        head_dim: int,
        max_position: int,
        dtype: torch.dtype,
        device: Union[str, torch.device] = "cuda",
        layer_type: Optional[str] = None,
        ntk_alpha: float = 1.0,
        is_neox_style: bool = True,
        mrope_interleaved: Optional[bool] = None,
        default_mrope_section: Optional[Tuple[int, ...]] = None,
    ) -> "Rope":
        rope_cfg = RopeConfig.from_hf_config(
            config,
            head_dim=head_dim,
            max_position=max_position,
            layer_type=layer_type,
            ntk_alpha=ntk_alpha,
            is_neox_style=is_neox_style,
            mrope_interleaved=mrope_interleaved,
            default_mrope_section=default_mrope_section,
        )
        return cls.build(rope_cfg, dtype=dtype, device=device)

    @classmethod
    def from_rope(cls, other: "Rope") -> "Rope":
        return other if type(other) is cls else cls(other.config, other.cos_cached, other.sin_cached)

    def __call__(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        is_neox_style: Optional[bool] = None,
    ) -> None:
        from .kernels.rope import rope_fwd

        neox = self.config.is_neox_style if is_neox_style is None else is_neox_style
        rope_fwd(q, k, self.cos_cached, self.sin_cached, positions, self.config.rotary_dim, neox)


class MRope(Rope):
    def __init__(self, config: RopeConfig, cos_cached: torch.Tensor, sin_cached: torch.Tensor):
        if config.mrope_section is None or len(config.mrope_section) != 3:
            raise ValueError(f"MRope requires a 3-element mrope_section, got {config.mrope_section}")
        if not config.is_neox_style:
            raise ValueError("MRope only supports NeoX layout")
        super().__init__(config, cos_cached, sin_cached)

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor) -> None:
        from .kernels.mrope import mrope_fwd

        mrope_fwd(
            q,
            k,
            self.cos_cached,
            self.sin_cached,
            positions,
            self.config.rotary_dim,
            self.config.mrope_section,
            self.config.mrope_interleaved,
        )


class MultiAxisRope:
    def __init__(self, axes: Sequence[Rope]):
        self.axes = tuple(axes)
        self.head_dim = sum(rope.config.head_dim for rope in self.axes)

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        start = 0
        for axis, rope in enumerate(self.axes):
            end = start + rope.config.head_dim
            rope(positions[axis], q[..., start:end], None if k is None else k[..., start:end])
            start = end


def build_ropes(
    layer_types: Sequence[str],
    config: Mapping[str, Any],
    *,
    head_dim: Union[int, Mapping[str, int]],
    max_position: int,
    dtype: torch.dtype,
    ntk_alpha: float = 1.0,
    device: Union[str, torch.device] = "cuda",
    rope_cls: Type[Rope] = Rope,
    shared_ropes: Optional[Mapping[str, Optional[Rope]]] = None,
    is_neox_style: bool = True,
    mrope_interleaved: Optional[bool] = None,
    default_mrope_section: Optional[Tuple[int, ...]] = None,
) -> Dict[str, Optional[Rope]]:
    ropes: Dict[str, Optional[Rope]] = {}
    built: List[Tuple[RopeConfig, Rope]] = []

    for layer_type in dict.fromkeys(layer_types):
        if shared_ropes and (main_rope := shared_ropes.get(layer_type)) is not None:
            ropes[layer_type] = rope_cls.from_rope(main_rope)
            continue
        if layer_type == "linear_attention":
            ropes[layer_type] = None
            continue

        dim = head_dim[layer_type] if isinstance(head_dim, Mapping) else head_dim
        rope_cfg = RopeConfig.from_hf_config(
            config,
            head_dim=dim,
            max_position=max_position,
            layer_type=layer_type,
            ntk_alpha=ntk_alpha,
            is_neox_style=is_neox_style,
            mrope_interleaved=mrope_interleaved,
            default_mrope_section=default_mrope_section,
        )
        matched = next((r for c, r in built if c == rope_cfg), None)
        if matched is None:
            matched = rope_cls.build(rope_cfg, dtype=dtype, device=device)
            built.append((rope_cfg, matched))
        ropes[layer_type] = matched

    return ropes
