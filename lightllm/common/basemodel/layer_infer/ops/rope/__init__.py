"""Rotary position embedding (RoPE): config parsing and cos/sin table construction.

``RopeSpec.from_hf_config`` parses a model config into a hashable spec; ``build_cos_sin`` builds
the float32 tables for it from the central registry of scaling types.
"""

from .spec import RopeScaling, RopeSpec
from .tables import build_cos_sin, qwen_ntk_alphas, register, registered_types

__all__ = ["RopeScaling", "RopeSpec", "build_cos_sin", "qwen_ntk_alphas", "register", "registered_types"]
