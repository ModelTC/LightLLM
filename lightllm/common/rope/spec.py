"""Normalized, immutable description of a model's rotary position embedding (RoPE).

``RopeSpec.from_hf_config`` is the single place that understands the different ways HF configs
describe RoPE: ``rope_scaling`` and ``rope_parameters`` (flat or grouped by layer type),
``rope_type`` / ``type`` keys, ``partial_rotary_factor`` at either level, and a few legacy
model-specific keys (Gemma3 ``rope_local_base_freq``, Phi3 top-level
``original_max_position_embeddings``, Qwen1 ``use_dynamic_ntk``).
"""

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

# HF spellings that map onto another registered type.
_TYPE_ALIASES = {
    "su": "longrope",
    # MRoPE only changes how positions are laid out (see ``RopeSpec.mrope_section``).
    "mrope": "default",
}

# Type-specific keys copied from the rope parameters into ``RopeScaling.params``.
_SCALING_KEYS = {
    "default": (),
    "linear": (),
    "dynamic": (),
    "yarn": ("beta_fast", "beta_slow", "mscale", "mscale_all_dim", "attention_factor", "truncate"),
    "llama3": ("low_freq_factor", "high_freq_factor"),
    "longrope": ("short_factor", "long_factor", "attention_factor"),
    "proportional": (),
    "ntk_alpha_set": (),
}

# Default ``factor`` when the config omits it (matches the existing LightLLM builders).
_DEFAULT_FACTOR = {"llama3": 8.0}


def _freeze(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class RopeScaling:
    """Scaling rule applied on top of the base frequencies.

    ``params`` holds the type-specific settings as sorted ``(name, value)`` pairs, with lists
    stored as tuples, so that the whole spec stays hashable.
    """

    type: str = "default"
    factor: float = 1.0
    params: Tuple[Tuple[str, Any], ...] = ()

    def get(self, key: str, default: Any = None) -> Any:
        for name, value in self.params:
            if name == key:
                return value
        return default


@dataclass(frozen=True)
class RopeSpec:
    """Everything needed to build a RoPE cos/sin table.

    Attributes:
        head_dim: size of one attention head.
        rotary_dim: number of channels of each head that are rotated (``head_dim`` times the
            partial rotary factor; ``head_dim`` for ``proportional``, which encodes the partial
            factor as zero frequencies instead).
        base: RoPE theta.
        max_position: number of table rows. Positions passed to the RoPE kernels must be
            smaller than this (for ``ntk_alpha_set`` it is the row count of each alpha block).
        scaling: frequency scaling rule.
        is_neox_style: True rotates channel ``i`` with ``i + rotary_dim // 2``; False rotates
            adjacent pairs (GPT-J style).
        mrope_section: per-axis frequency sections for multimodal RoPE, or None.
        mrope_interleaved: whether MRoPE sections are interleaved across frequencies.
    """

    head_dim: int
    rotary_dim: int
    base: float
    max_position: int
    scaling: RopeScaling = RopeScaling()
    is_neox_style: bool = True
    mrope_section: Optional[Tuple[int, ...]] = None
    mrope_interleaved: bool = False

    def __post_init__(self):
        if self.rotary_dim <= 0 or self.rotary_dim % 2 != 0 or self.rotary_dim > self.head_dim:
            raise ValueError(f"rotary_dim must be even and in (0, head_dim={self.head_dim}], got {self.rotary_dim}")
        if self.max_position <= 0:
            raise ValueError(f"max_position must be positive, got {self.max_position}")

    @classmethod
    def from_hf_config(
        cls,
        config: Mapping[str, Any],
        *,
        head_dim: int,
        max_position: int,
        layer_type: Optional[str] = None,
        ntk_alpha: float = 1.0,
        is_neox_style: bool = True,
        mrope_interleaved: Optional[bool] = None,
        default_mrope_section: Optional[Tuple[int, ...]] = None,
    ) -> "RopeSpec":
        """Builds the spec of one layer type from an HF-style config dict.

        Args:
            config: the model config (``config.json`` contents after LightLLM normalization).
            head_dim: head size of the layers this spec is for.
            max_position: number of table rows to build.
            layer_type: HF layer type (``"full_attention"``, ``"sliding_attention"``, ...). Required
                when the rope parameters are grouped by layer type.
            ntk_alpha: NTK-aware base scaling for ``default`` / ``linear`` RoPE (from
                ``LIGHTLLM_NTK_ALPHA``; read by the caller, never here).
        """
        params = _rope_params(config, layer_type)

        if config.get("use_dynamic_ntk", False) and config.get("use_logn_attn", False):
            # Qwen1: one table per NTK alpha, selected per request by sequence length.
            rope_type = "ntk_alpha_set"
        else:
            raw_type = params.get("rope_type", params.get("type", "default"))
            rope_type = _TYPE_ALIASES.get(raw_type, raw_type)

        base = float(params.get("rope_theta", config.get("rope_theta", config.get("rotary_emb_base", 10000.0))))
        if layer_type == "sliding_attention" and "rope_local_base_freq" in config:
            # Gemma3: sliding layers use plain RoPE with their own base; rope_scaling is for global layers.
            base = float(config["rope_local_base_freq"])
            rope_type, params = "default", {}

        partial = float(params.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0)))
        factor = float(params.get("factor", _DEFAULT_FACTOR.get(rope_type, 1.0)))
        rotary_dim = head_dim if rope_type == "proportional" else int(partial * head_dim)

        if rope_type in ("default", "linear") and ntk_alpha > 1:
            base = base * (ntk_alpha ** (rotary_dim / (rotary_dim - 2)))

        extra = {key: params[key] for key in _SCALING_KEYS.get(rope_type, ()) if key in params}
        if rope_type in ("yarn", "llama3", "longrope"):
            # Same precedence as HF: a top-level value (Phi3) wins over the rope parameters, and
            # max_position_embeddings is the fallback.
            original = (
                config.get("original_max_position_embeddings")
                or params.get("original_max_position_embeddings")
                or config.get("max_position_embeddings")
            )
            if original is not None:
                extra["original_max_position_embeddings"] = int(original)
                if rope_type == "yarn" and "factor" not in params and "max_position_embeddings" in config:
                    factor = config["max_position_embeddings"] / original
        if rope_type in ("dynamic", "longrope", "ntk_alpha_set") and "max_position_embeddings" in config:
            extra["max_position_embeddings"] = int(config["max_position_embeddings"])
        if rope_type == "ntk_alpha_set":
            extra["seq_length"] = int(config.get("seq_length", 2048))
            extra.setdefault("max_position_embeddings", 8 * 1024)
        if rope_type == "proportional":
            extra["partial_rotary_factor"] = partial

        mrope_section = params.get("mrope_section")
        resolved_section = _freeze(mrope_section) if mrope_section is not None else default_mrope_section
        resolved_interleaved = (
            bool(params.get("mrope_interleaved", False)) if mrope_interleaved is None else mrope_interleaved
        )
        return cls(
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            base=base,
            max_position=max_position,
            scaling=RopeScaling(
                type=rope_type,
                factor=factor,
                params=tuple(sorted((k, _freeze(v)) for k, v in extra.items())),
            ),
            is_neox_style=is_neox_style,
            mrope_section=resolved_section,
            mrope_interleaved=resolved_interleaved,
        )


def _rope_params(config: Mapping[str, Any], layer_type: Optional[str]) -> dict:
    """Returns the rope parameter dict that applies to ``layer_type``."""
    params = config.get("rope_parameters")
    if params is None:
        params = config.get("rope_scaling")
    if not params:
        return {}
    if all(isinstance(value, Mapping) for value in params.values()):
        # Grouped by layer type, e.g. {"sliding_attention": {...}, "full_attention": {...}}.
        if layer_type is None:
            raise ValueError(f"rope parameters are grouped by layer type {sorted(params)}; pass layer_type")
        if layer_type not in params:
            raise ValueError(f"no rope parameters for layer_type={layer_type!r}; available: {sorted(params)}")
        return dict(params[layer_type])
    return dict(params)
