"""Model-level RoPE assembly: spec resolution, table deduplication, draft sharing, and layer binding."""

import dataclasses
from typing import Any, Dict, Mapping, Optional, Sequence, Type, Union

import torch

from lightllm.utils.envs_utils import get_rope_ntk_alpha

from .impl import Rope
from .spec import RopeSpec

_NO_ROPE_LAYER_TYPES = frozenset({"linear_attention"})


def _resolve_layer_types(
    config: Mapping[str, Any],
    layers_infer: Sequence[Any],
    *,
    is_draft: bool = False,
) -> list[str]:
    """Resolves the HF layer type for each layer in ``layers_infer``."""
    layer_types = config.get("layer_types")
    if is_draft or not layer_types:
        return ["full_attention"] * len(layers_infer)
    return [layer_types[layer.layer_num_] for layer in layers_infer]


def build_rope_spec(
    config: Mapping[str, Any],
    *,
    head_dim: int,
    max_seq_length: int = 0,
    max_position: Optional[int] = None,
    layer_type: str = "full_attention",
    default_mrope_section: Optional[tuple[int, ...]] = None,
    **spec_overrides: Any,
) -> Optional[RopeSpec]:
    """Builds a normalized ``RopeSpec`` for ``layer_type``, or None if that layer type has no RoPE."""
    if layer_type in _NO_ROPE_LAYER_TYPES:
        return None
    if max_position is None:
        max_position = max(max_seq_length, config.get("max_position_embeddings", 0))
    spec = RopeSpec.from_hf_config(
        config,
        head_dim=head_dim,
        max_position=max_position,
        layer_type=layer_type,
        ntk_alpha=get_rope_ntk_alpha(),
    )
    if default_mrope_section is not None and spec.mrope_section is None:
        spec_overrides.setdefault("mrope_section", default_mrope_section)
    return dataclasses.replace(spec, **spec_overrides) if spec_overrides else spec


def build_rope(
    config: Mapping[str, Any],
    *,
    head_dim: int,
    max_seq_length: int = 0,
    max_position: Optional[int] = None,
    layer_type: str = "full_attention",
    dtype: torch.dtype,
    device: str = "cuda",
    rope_cls: Type[Rope] = Rope,
    default_mrope_section: Optional[tuple[int, ...]] = None,
    **spec_overrides: Any,
) -> Optional[Rope]:
    """Builds a single RoPE op for ``layer_type``, or None if that layer type has no RoPE."""
    spec = build_rope_spec(
        config,
        head_dim=head_dim,
        max_seq_length=max_seq_length,
        max_position=max_position,
        layer_type=layer_type,
        default_mrope_section=default_mrope_section,
        **spec_overrides,
    )
    if spec is None:
        return None
    return rope_cls.build(spec, dtype=dtype, device=device)


def init_model_ropes(
    layers_infer: Sequence[Any],
    config: Mapping[str, Any],
    *,
    head_dim: Union[int, Mapping[str, int]],
    max_seq_length: int = 0,
    max_position: Optional[int] = None,
    dtype: torch.dtype,
    device: str = "cuda",
    layer_types: Optional[Sequence[str]] = None,
    rope_cls: Type[Rope] = Rope,
    shared_ropes: Optional[Mapping[str, Optional[Rope]]] = None,
    is_draft: bool = False,
    default_mrope_section: Optional[tuple[int, ...]] = None,
    **spec_overrides: Any,
) -> Dict[str, Optional[Rope]]:
    """Builds one RoPE op per layer type (deduplicating equal specs / sharing draft tables) and binds ``layer.rope``."""
    resolved_types = _resolve_layer_types(config, layers_infer, is_draft=is_draft) if layer_types is None else list(layer_types)
    assert len(resolved_types) == len(layers_infer), (len(resolved_types), len(layers_infer))

    ropes: Dict[str, Optional[Rope]] = {}
    built_by_spec: Dict[RopeSpec, Rope] = {}

    for layer_type in dict.fromkeys(resolved_types):
        main_rope = shared_ropes.get(layer_type) if shared_ropes is not None else None
        if main_rope is not None:
            ropes[layer_type] = rope_cls.from_rope(main_rope)
            continue

        dim = head_dim[layer_type] if isinstance(head_dim, Mapping) else head_dim
        spec = build_rope_spec(
            config,
            head_dim=dim,
            max_seq_length=max_seq_length,
            max_position=max_position,
            layer_type=layer_type,
            default_mrope_section=default_mrope_section,
            **spec_overrides,
        )
        if spec is None:
            ropes[layer_type] = None
            continue
        if spec not in built_by_spec:
            built_by_spec[spec] = rope_cls.build(spec, dtype=dtype, device=device)
        ropes[layer_type] = built_by_spec[spec]

    for layer, layer_type in zip(layers_infer, resolved_types):
        layer.rope = ropes[layer_type]

    return ropes
