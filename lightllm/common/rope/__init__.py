"""Rotary position embedding (RoPE) as a standard, framework-agnostic layer.

Template layout (reusable for future standard layers such as norm, activation, linear):

* ``spec.py``: ``RopeSpec``, normalized configuration parsed from HF config.
* ``tables.py``: CPU float32 cos/sin table builders, registered by scaling type.
* ``layers.py``: hardware-agnostic ops (``Rope``, ``MRope``, ``MultiAxisRope``) + ``build_ropes``.
* ``backends/``: pluggable hardware backends built on ``BackendRegistry`` (``triton``, ``torch``,
  and future domestic accelerators such as Ascend NPU, Cambricon MLU, Moore Threads MUSA).
"""

from .backends import ROPE_BACKENDS, RopeBackend, get_backend, register_backend, registered_backends
from .layers import MRope, MultiAxisRope, Rope, build_ropes
from .spec import RopeScaling, RopeSpec
from .tables import build_cos_sin, qwen_ntk_alphas, register, registered_types

__all__ = [
    "MRope",
    "MultiAxisRope",
    "ROPE_BACKENDS",
    "Rope",
    "RopeBackend",
    "RopeScaling",
    "RopeSpec",
    "build_cos_sin",
    "build_ropes",
    "get_backend",
    "qwen_ntk_alphas",
    "register",
    "register_backend",
    "registered_backends",
    "registered_types",
]
