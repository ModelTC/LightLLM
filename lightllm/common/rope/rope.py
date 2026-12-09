from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Type, Union

import torch

from .config import RopeConfig
from .scaling import build_cos_sin


class Rope:
    def __init__(
        self,
        config: RopeConfig,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ):
        self.config = config
        self.cos_cached = cos_cached
        self.sin_cached = sin_cached
        self._freqs_cis = freqs_cis

    @classmethod
    def build(cls, config: RopeConfig, dtype: torch.dtype, device: Union[str, torch.device] = "cuda") -> "Rope":
        cos, sin = build_cos_sin(config)
        if dtype == torch.complex64:
            freqs_cis = torch.complex(cos.to(device=device), sin.to(device=device))
            return cls(config, freqs_cis.real, freqs_cis.imag, freqs_cis=freqs_cis)
        return cls(config, cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype))

    @property
    def freqs_cis(self) -> torch.Tensor:
        if self._freqs_cis is None:
            self._freqs_cis = torch.complex(self.cos_cached.float(), self.sin_cached.float())
        return self._freqs_cis

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        from .kernels.rope import rope_fwd

        cos = self.cos_cached if self.cos_cached.stride(1) == 1 else self.cos_cached.contiguous()
        sin = self.sin_cached if self.sin_cached.stride(1) == 1 else self.sin_cached.contiguous()
        rope_fwd(q, k, cos, sin, positions, self.config.rotary_dim, self.config.is_neox_style)


class MRope(Rope):
    def __init__(
        self,
        config: RopeConfig,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ):
        if config.mrope_section is None or len(config.mrope_section) != 3:
            raise ValueError(f"MRope requires a 3-element mrope_section, got {config.mrope_section}")
        if not config.is_neox_style:
            raise ValueError("MRope only supports NeoX layout")
        Rope.__init__(self, config, cos_cached, sin_cached, freqs_cis=freqs_cis)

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

    def gather_cos_sin(self, positions: torch.Tensor, *, repeat_half: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        from .kernels.mrope import gather_mrope_cos_sin

        return gather_mrope_cos_sin(
            self.cos_cached,
            self.sin_cached,
            positions,
            self.config.mrope_section,
            self.config.mrope_interleaved,
            repeat_half=repeat_half,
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


_table_cache: Dict[Tuple[Any, ...], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}
_rope_cache: Dict[Tuple[Any, ...], Rope] = {}


def get_rope(
    config: Union[RopeConfig, Mapping[str, Any]],
    *,
    dtype: torch.dtype,
    device: Union[str, torch.device] = "cuda",
    rope_cls: Type[Rope] = Rope,
    head_dim: Optional[int] = None,
    max_position: Optional[int] = None,
    layer_type: Optional[str] = None,
    ntk_alpha: Optional[float] = None,
    is_neox_style: bool = True,
    mrope_interleaved: Optional[bool] = None,
    default_mrope_section: Optional[Tuple[int, ...]] = None,
) -> Rope:
    if isinstance(config, RopeConfig):
        rope_cfg = config
    else:
        if head_dim is None or max_position is None:
            raise ValueError("head_dim and max_position are required when building from an HF config dict")
        if ntk_alpha is None:
            from lightllm.utils.envs_utils import get_rope_ntk_alpha

            ntk_alpha = get_rope_ntk_alpha()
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

    table_key = (rope_cfg.table_key(), dtype, str(torch.device(device)))
    rope_key = (rope_cls, table_key, rope_cfg.is_neox_style, rope_cfg.mrope_section, rope_cfg.mrope_interleaved)
    if rope_key in _rope_cache:
        return _rope_cache[rope_key]

    if table_key not in _table_cache:
        rope = rope_cls.build(rope_cfg, dtype=dtype, device=device)
        _table_cache[table_key] = (rope.cos_cached, rope.sin_cached, rope._freqs_cis)
    else:
        cos, sin, freqs_cis = _table_cache[table_key]
        rope = rope_cls(rope_cfg, cos, sin, freqs_cis=freqs_cis)
    _rope_cache[rope_key] = rope
    return rope
