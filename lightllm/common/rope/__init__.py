"""Rotary position embedding (RoPE) as a standard, framework-agnostic layer.

Four-part layout:

* ``spec.py``: ``RopeSpec``, normalized RoPE configuration parsed from HF config.
* ``tables.py``: CPU float32 cos/sin table builders, registered by scaling type.
* ``layers.py``: RoPE ops (``Rope``, ``MRope``, ``MultiAxisRope``) and ``build_ropes``.
* ``kernels/``: Triton kernels behind the ops (lazy-imported on forward call).
"""

from .layers import MRope, MultiAxisRope, Rope, build_ropes
from .spec import RopeScaling, RopeSpec
from .tables import build_cos_sin, qwen_ntk_alphas, register, registered_types

__all__ = [
    "MRope",
    "MultiAxisRope",
    "Rope",
    "RopeScaling",
    "RopeSpec",
    "build_cos_sin",
    "build_ropes",
    "qwen_ntk_alphas",
    "register",
    "registered_types",
]
