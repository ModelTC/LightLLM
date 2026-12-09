from typing import Any, Mapping, Optional, Sequence, Tuple, Type, Union
from weakref import WeakValueDictionary

import torch

from .config import RopeConfig
from .scaling import build_cos_sin


class _RopeTable:
    def __init__(self, cos: torch.Tensor, sin: torch.Tensor):
        self.cos = cos
        self.sin = sin


_table_cache: "WeakValueDictionary[Tuple[Any, ...], _RopeTable]" = WeakValueDictionary()
_rope_cache: "WeakValueDictionary[Tuple[Any, ...], Rope]" = WeakValueDictionary()


class Rope:
    def __init__(
        self,
        config: RopeConfig,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
        _table: Optional[_RopeTable] = None,
    ):
        self.config = config
        self.cos_cached = cos_cached
        self.sin_cached = sin_cached
        self._table = _table

    @classmethod
    def build(cls, config: RopeConfig, dtype: torch.dtype, device: Union[str, torch.device] = "cuda") -> "Rope":
        cos, sin = build_cos_sin(config)
        return cls(config, cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype))

    @classmethod
    def from_rope(cls, other: "Rope") -> "Rope":
        if type(other) is cls:
            return other
        return cls(other.config, other.cos_cached, other.sin_cached, _table=other._table)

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
    def __init__(
        self,
        config: RopeConfig,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
        _table: Optional[_RopeTable] = None,
    ):
        if config.mrope_section is None or len(config.mrope_section) != 3:
            raise ValueError(f"MRope requires a 3-element mrope_section, got {config.mrope_section}")
        if not config.is_neox_style:
            raise ValueError("MRope only supports NeoX layout")
        super().__init__(config, cos_cached, sin_cached, _table=_table)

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


def get_rope(
    config: Union[RopeConfig, Mapping[str, Any]],
    *,
    dtype: torch.dtype,
    device: Union[str, torch.device] = "cuda",
    rope_cls: Type[Rope] = Rope,
    head_dim: Optional[int] = None,
    max_position: Optional[int] = None,
    layer_type: Optional[str] = None,
    ntk_alpha: float = 1.0,
    is_neox_style: bool = True,
    mrope_interleaved: Optional[bool] = None,
    default_mrope_section: Optional[Tuple[int, ...]] = None,
) -> Rope:
    if isinstance(config, RopeConfig):
        rope_cfg = config
    else:
        if head_dim is None or max_position is None:
            raise ValueError("head_dim and max_position are required when building from an HF config dict")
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

    dev_key = str(torch.device(device))
    table_key = (rope_cfg.table_key(), dtype, dev_key)
    rope_key = (rope_cls, table_key, rope_cfg.is_neox_style, rope_cfg.mrope_section, rope_cfg.mrope_interleaved)

    cached = _rope_cache.get(rope_key)
    if cached is not None:
        return cached

    table = _table_cache.get(table_key)
    if table is None:
        cos, sin = build_cos_sin(rope_cfg)
        table = _RopeTable(cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype))
        _table_cache[table_key] = table

    rope = rope_cls(rope_cfg, table.cos, table.sin, _table=table)
    _rope_cache[rope_key] = rope
    return rope
