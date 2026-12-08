"""RoPE layer operators (``Rope``, ``MRope``, ``MultiAxisRope``) and per-layer-type builder."""

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Type, Union

import torch

from .spec import RopeSpec
from .tables import build_cos_sin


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
    def build(cls, spec: RopeSpec, dtype: torch.dtype, device: Union[str, torch.device] = "cuda") -> "Rope":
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
        """Rotates the first ``spec.rotary_dim`` channels of every head of q (and k) in place."""
        from .kernels.rope import rope_fwd

        neox = self.spec.is_neox_style if is_neox_style is None else is_neox_style
        rope_fwd(q, k, self.cos_cached, self.sin_cached, positions, self.spec.rotary_dim, neox)


class MRope(Rope):
    """Multimodal RoPE (Qwen2-VL / Qwen3-VL / Qwen3.5).

    Uses the same 1D tables as ``Rope``; each frequency takes its angle from the temporal, height
    or width position of the token, as laid out by ``spec.mrope_section`` and
    ``spec.mrope_interleaved``. ``positions`` is ``[3, T]``.
    """

    def __init__(self, spec: RopeSpec, cos_cached: torch.Tensor, sin_cached: torch.Tensor):
        assert spec.mrope_section is not None, "MRope needs RopeSpec.mrope_section"
        assert spec.is_neox_style, "MRope only supports the NeoX layout"
        super().__init__(spec, cos_cached, sin_cached)

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor) -> None:
        from .kernels.mrope import mrope_fwd

        mrope_fwd(
            q,
            k,
            self.cos_cached,
            self.sin_cached,
            positions,
            self.spec.rotary_dim,
            self.spec.mrope_section,
            self.spec.mrope_interleaved,
        )


class MultiAxisRope:
    """RoPE over consecutive channel sections of each head, one position axis per section (Neo).

    Section ``i`` spans ``axes[i].spec.head_dim`` channels and is rotated by ``axes[i]`` with the
    positions ``positions[i]``. Axes may share a ``Rope`` (and thus its tables).
    """

    def __init__(self, axes: Sequence[Rope]):
        self.axes = tuple(axes)
        self.head_dim = sum(rope.spec.head_dim for rope in self.axes)

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        """Rotates q (and k), ``[T, H, head_dim]``, in place; ``positions`` is ``[len(axes), T]``."""
        assert positions.shape[0] == len(self.axes) and q.shape[-1] == self.head_dim, (positions.shape, q.shape)
        start = 0
        for axis, rope in enumerate(self.axes):
            end = start + rope.spec.head_dim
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
    """Builds one RoPE op per unique layer type, deduplicating equal specs and reusing shared tables."""
    ropes: Dict[str, Optional[Rope]] = {}
    built_by_spec: Dict[RopeSpec, Rope] = {}

    for layer_type in dict.fromkeys(layer_types):
        if shared_ropes and (main_rope := shared_ropes.get(layer_type)) is not None:
            ropes[layer_type] = rope_cls.from_rope(main_rope)
            continue
        if layer_type == "linear_attention":
            ropes[layer_type] = None
            continue

        dim = head_dim[layer_type] if isinstance(head_dim, Mapping) else head_dim
        spec = RopeSpec.from_hf_config(
            config,
            head_dim=dim,
            max_position=max_position,
            layer_type=layer_type,
            ntk_alpha=ntk_alpha,
            is_neox_style=is_neox_style,
            mrope_interleaved=mrope_interleaved,
            default_mrope_section=default_mrope_section,
        )
        if spec not in built_by_spec:
            built_by_spec[spec] = rope_cls.build(spec, dtype=dtype, device=device)
        ropes[layer_type] = built_by_spec[spec]

    return ropes
