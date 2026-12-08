"""Rotary position embedding (RoPE) as a standard layer.

Four-part layout:

* ``spec.py``: ``RopeSpec``, normalized RoPE configuration parsed from HF config.
* ``tables.py``: CPU float32 cos/sin table builders, registered by scaling type.
* ``layers.py``: hardware-agnostic ops (``Rope``, ``MRope``, ``MultiAxisRope``).
* ``backends/``: pluggable hardware backends (``triton``, ``torch``, and future accelerators).

A model builds one op per layer type via ``init_model_ropes`` (called from
``TpPartBaseModel._init_rope``) and binds it to its layers as ``layer.rope``; a layer applies
it with ``self.rope(positions, q, k)``.
"""

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Type, Union

import torch

from lightllm.utils.envs_utils import get_rope_ntk_alpha

from .backends import RopeBackend, get_backend, register_backend, registered_backends
from .layers import MRope, MultiAxisRope, Rope
from .spec import RopeScaling, RopeSpec
from .tables import build_cos_sin, qwen_ntk_alphas, register, registered_types

__all__ = [
    "MRope",
    "MultiAxisRope",
    "Rope",
    "RopeBackend",
    "RopeScaling",
    "RopeSpec",
    "build_cos_sin",
    "get_backend",
    "init_model_ropes",
    "qwen_ntk_alphas",
    "register",
    "register_backend",
    "registered_backends",
    "registered_types",
]


def init_model_ropes(
    layers_infer: Sequence[Any],
    config: Mapping[str, Any],
    *,
    head_dim: Union[int, Mapping[str, int]],
    max_position: int,
    dtype: torch.dtype,
    device: Optional[Union[str, torch.device]] = None,
    backend: Optional[Union[str, RopeBackend]] = None,
    layer_types: Optional[Sequence[str]] = None,
    rope_cls: Type[Rope] = Rope,
    shared_ropes: Optional[Mapping[str, Optional[Rope]]] = None,
    is_neox_style: bool = True,
    mrope_interleaved: Optional[bool] = None,
    default_mrope_section: Optional[Tuple[int, ...]] = None,
) -> Dict[str, Optional[Rope]]:
    """Builds one RoPE op per layer type (deduplicating equal specs / sharing draft tables) and binds ``layer.rope``."""
    if layer_types is None:
        cfg_types = config.get("layer_types")
        layer_types = (
            [cfg_types[layer.layer_num_] for layer in layers_infer]
            if cfg_types
            else ["full_attention"] * len(layers_infer)
        )
    assert len(layer_types) == len(layers_infer), (len(layer_types), len(layers_infer))

    ntk_alpha = get_rope_ntk_alpha()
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
            built_by_spec[spec] = rope_cls.build(spec, dtype=dtype, device=device, backend=backend)
        ropes[layer_type] = built_by_spec[spec]

    for layer, layer_type in zip(layers_infer, layer_types):
        layer.rope = ropes[layer_type]
    return ropes
