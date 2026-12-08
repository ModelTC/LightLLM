"""Rotary position embedding (RoPE) as a standard layer.

Layout, mirroring ``lightllm.common.attention``:

* ``spec.py``: ``RopeSpec``, the normalized description of one layer type's RoPE, parsed from an
  HF config by ``RopeSpec.from_hf_config``.
* ``tables.py``: the central registry of cos/sin table builders, keyed by scaling type.
* ``impl/``: the ops that transformer layers call (``Rope``, ``MRope``, ``MultiAxisRope``).
* ``kernels/``: the Triton kernels behind the ops.
* ``builder.py``: model-level RoPE assembly, spec deduplication, draft sharing, and layer binding.

A model builds one op per layer type (``TpPartBaseModel._init_rope`` -> ``init_model_ropes``) and
binds it to its layers as ``layer.rope``; a layer applies it with ``self.rope(positions, q, k)``.
"""

from .builder import build_rope, build_rope_spec, init_model_ropes
from .spec import RopeScaling, RopeSpec
from .tables import build_cos_sin, qwen_ntk_alphas, register, registered_types
from .impl import MRope, MultiAxisRope, Rope

__all__ = [
    "MRope",
    "MultiAxisRope",
    "Rope",
    "RopeScaling",
    "RopeSpec",
    "build_cos_sin",
    "build_rope",
    "build_rope_spec",
    "init_model_ropes",
    "qwen_ntk_alphas",
    "register",
    "registered_types",
]
