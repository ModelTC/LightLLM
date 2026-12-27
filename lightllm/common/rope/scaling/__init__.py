"""Hugging Face RoPE types and their per-layer configurations."""

from .default import DefaultRopeConfig
from .dynamic_ntk import DynamicNTKRopeConfig
from .llama3 import Llama3RopeConfig
from .longrope import LongRopeConfig
from .ntk_alpha import NTKAlphaRopeConfig
from .proportional import ProportionalRopeConfig
from .yarn import YarnRopeConfig

ROPE_CONFIGS = {
    "default": DefaultRopeConfig,
    "linear": DefaultRopeConfig,
    "mrope": DefaultRopeConfig,
    "dynamic": DynamicNTKRopeConfig,
    "llama3": Llama3RopeConfig,
    "longrope": LongRopeConfig,
    "su": LongRopeConfig,
    "ntk_alpha_set": NTKAlphaRopeConfig,
    "proportional": ProportionalRopeConfig,
    "yarn": YarnRopeConfig,
}
