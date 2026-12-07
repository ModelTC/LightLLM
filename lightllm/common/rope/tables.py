"""RoPE cos/sin table builders, registered by scaling type.

Every builder is a pure function of a ``RopeSpec``: it runs on the CPU in float32 and returns
``(cos, sin)`` tables of shape ``[rows, rotary_dim // 2]``. Row ``p`` holds the values for
position ``p``; any per-token choice of table (e.g. Qwen1's NTK alpha) is expressed as a row
offset, so every RoPE kernel reads tables the same way.

This module holds the only registry of scaling types. Models never register builders; model
specific variants (several layer types, multi-axis RoPE) are compositions of these types.

The arithmetic deliberately follows the order of operations of the builders previously defined
on the model classes, so that the tables are bit-identical where the old code ran on the CPU.
"""

import math
from typing import Callable, Dict, Tuple

import torch

from .spec import RopeSpec

Table = Tuple[torch.Tensor, torch.Tensor]
TableFn = Callable[[RopeSpec], Table]

_TABLE_FNS: Dict[str, TableFn] = {}


def register(*type_names: str) -> Callable[[TableFn], TableFn]:
    """Registers a table builder for one or more scaling types."""

    def decorator(fn: TableFn) -> TableFn:
        for name in type_names:
            if name in _TABLE_FNS:
                raise ValueError(f"RoPE scaling type {name!r} is already registered")
            _TABLE_FNS[name] = fn
        return fn

    return decorator


def registered_types() -> Tuple[str, ...]:
    return tuple(sorted(_TABLE_FNS))


def build_cos_sin(spec: RopeSpec) -> Table:
    """Builds the float32 CPU cos/sin tables described by ``spec``."""
    fn = _TABLE_FNS.get(spec.scaling.type)
    if fn is None:
        raise ValueError(f"unsupported RoPE scaling type {spec.scaling.type!r}; supported: {registered_types()}")
    cos, sin = fn(spec)
    assert cos.shape == sin.shape and cos.shape[-1] == spec.rotary_dim // 2, (cos.shape, sin.shape, spec)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    return cos, sin


def _exponents(dim: int, denominator: int) -> torch.Tensor:
    return torch.arange(0, dim, 2, device="cpu", dtype=torch.float32) / denominator


def _base_inv_freq(base: float, rotary_dim: int) -> torch.Tensor:
    return 1.0 / (base ** _exponents(rotary_dim, rotary_dim))


def _positions(start: int, end: int) -> torch.Tensor:
    return torch.arange(start, end, device="cpu", dtype=torch.float32)


def _cos_sin(t: torch.Tensor, inv_freq: torch.Tensor, attention_factor: float = 1.0) -> Table:
    freqs = torch.outer(t, inv_freq)
    if attention_factor == 1.0:
        return torch.cos(freqs), torch.sin(freqs)
    return torch.cos(freqs) * attention_factor, torch.sin(freqs) * attention_factor


@register("default", "linear")
def _default(spec: RopeSpec) -> Table:
    # ``factor`` divides positions (linear interpolation). For ``default`` the factor is normally
    # 1.0; it is honored when present to stay compatible with existing LightLLM behavior.
    t = _positions(0, spec.max_position) / spec.scaling.factor
    return _cos_sin(t, _base_inv_freq(spec.base, spec.rotary_dim))


@register("proportional")
def _proportional(spec: RopeSpec) -> Table:
    # Gemma4 full attention: the first ``partial * head_dim / 2`` frequencies use ``head_dim`` as the
    # exponent denominator; the remaining channels get frequency 0 (identity rotation).
    head_dim = spec.head_dim
    rope_angles = int(spec.scaling.get("partial_rotary_factor", 1.0) * head_dim // 2)
    inv_freq = 1.0 / (spec.base ** _exponents(2 * rope_angles, head_dim))
    nope_angles = head_dim // 2 - rope_angles
    if nope_angles > 0:
        inv_freq = torch.cat([inv_freq, torch.zeros(nope_angles, dtype=torch.float32)])
    return _cos_sin(_positions(0, spec.max_position), inv_freq)


@register("dynamic")
def _dynamic_ntk(spec: RopeSpec) -> Table:
    # Positions beyond ``max_position_embeddings`` use a position-dependent NTK base, so each row is
    # what dynamic NTK scaling yields for a sequence ending at that position.
    dim, factor, rows = spec.rotary_dim, spec.scaling.factor, spec.max_position
    trained = spec.scaling.get("max_position_embeddings", 2048)
    head = min(rows, trained)
    cos = torch.empty((rows, dim // 2), dtype=torch.float32)
    sin = torch.empty((rows, dim // 2), dtype=torch.float32)
    cos[:head], sin[:head] = _cos_sin(_positions(0, head), _base_inv_freq(spec.base, dim))
    if rows > trained:
        p = torch.arange(trained, rows, dtype=torch.float64)
        new_base = spec.base * ((factor * (p + 1) / trained) - (factor - 1)) ** (dim / (dim - 2))
        inv_freq = (1.0 / (new_base[:, None] ** _exponents(dim, dim).double()[None, :])).float()
        freqs = p.float()[:, None] * inv_freq
        cos[head:], sin[head:] = torch.cos(freqs), torch.sin(freqs)
    return cos, sin


def _yarn_find_correction_dim(num_rotations, dim, base, max_position_embeddings):
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


def _yarn_find_correction_range(low_rot, high_rot, dim, base, max_position_embeddings, truncate=True):
    low = _yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)
    high = _yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(low, high, dim):
    if low == high:
        high += 0.001  # Prevent singularity
    return torch.clamp((torch.arange(dim, dtype=torch.float32) - low) / (high - low), 0, 1)


def _yarn_mscale(scale, mscale=1.0):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


@register("yarn")
def _yarn(spec: RopeSpec) -> Table:
    # One implementation for the Llama/Qwen, DeepSeek and GPT-OSS flavors, following HF semantics.
    dim, base, scale, sc = spec.rotary_dim, spec.base, spec.scaling.factor, spec.scaling
    original = sc.get("original_max_position_embeddings", 2048)
    pos_freqs = base ** _exponents(dim, dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (scale * pos_freqs)
    low, high = _yarn_find_correction_range(
        sc.get("beta_fast") or 32.0, sc.get("beta_slow") or 1.0, dim, base, original, sc.get("truncate", True)
    )
    inv_freq_mask = 1 - _yarn_linear_ramp_mask(low, high, dim // 2)
    inv_freq = inv_freq_interpolation * (1 - inv_freq_mask) + inv_freq_extrapolation * inv_freq_mask

    attention_factor = sc.get("attention_factor")
    if attention_factor is None:
        mscale, mscale_all_dim = sc.get("mscale"), sc.get("mscale_all_dim")
        if mscale and mscale_all_dim:
            attention_factor = _yarn_mscale(scale, mscale) / _yarn_mscale(scale, mscale_all_dim)
        else:
            attention_factor = _yarn_mscale(scale)
    return _cos_sin(_positions(0, spec.max_position), inv_freq, float(attention_factor))


@register("llama3")
def _llama3(spec: RopeSpec) -> Table:
    sc, factor = spec.scaling, spec.scaling.factor
    low_freq_factor = sc.get("low_freq_factor", 1.0)
    high_freq_factor = sc.get("high_freq_factor", 4.0)
    original = sc.get("original_max_position_embeddings", 8192)

    inv_freq = _base_inv_freq(spec.base, spec.rotary_dim)
    low_freq_wavelen = original / low_freq_factor
    high_freq_wavelen = original / high_freq_factor
    wavelen = 2 * math.pi / inv_freq
    smooth = (original / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) * inv_freq / factor + smooth * inv_freq
    inv_freq = torch.where(
        wavelen < high_freq_wavelen, inv_freq, torch.where(wavelen > low_freq_wavelen, inv_freq / factor, smoothed)
    )
    return _cos_sin(_positions(0, spec.max_position), inv_freq)


@register("longrope")
def _longrope(spec: RopeSpec) -> Table:
    # Positions below ``original_max_position_embeddings`` use ``short_factor``, the rest ``long_factor``.
    sc, dim, rows = spec.scaling, spec.rotary_dim, spec.max_position
    original = sc.get("original_max_position_embeddings")
    if original is None:
        raise ValueError("longrope RoPE requires original_max_position_embeddings")
    trained = sc.get("max_position_embeddings", original)

    attention_factor = sc.get("attention_factor")
    if attention_factor is None:
        scale = trained / original
        attention_factor = 1.0 if scale <= 1.0 else math.sqrt(1 + math.log(scale) / math.log(original))

    exponents = _exponents(dim, dim)
    cos = torch.empty((rows, dim // 2), dtype=torch.float32)
    sin = torch.empty((rows, dim // 2), dtype=torch.float32)
    head = min(rows, original)
    short_factor = torch.tensor(sc.get("short_factor"), dtype=torch.float32)
    inv_freq = 1.0 / (short_factor * spec.base ** exponents)
    cos[:head], sin[:head] = _cos_sin(_positions(0, head), inv_freq, attention_factor)
    if rows > original:
        long_factor = torch.tensor(sc.get("long_factor"), dtype=torch.float32)
        inv_freq = 1.0 / (long_factor * spec.base ** exponents)
        cos[head:], sin[head:] = _cos_sin(_positions(original, rows), inv_freq, attention_factor)
    return cos, sin


def qwen_ntk_alphas(max_position_embeddings: int, seq_length: int) -> Tuple[int, ...]:
    """NTK alphas Qwen1 can select (``2 ** ceil(log2(len / seq_length) + 1)``), ascending."""
    alphas = {
        max(2 ** math.ceil(math.log(seq_len / seq_length, 2) + 1), 1)
        for seq_len in range(1, max_position_embeddings + 1)
    }
    return tuple(sorted(alphas))


@register("ntk_alpha_set")
def _ntk_alpha_set(spec: RopeSpec) -> Table:
    # Qwen1 dynamic NTK: one block of ``max_position`` rows per alpha, stacked in ascending alpha
    # order. A token of a request that uses alpha index ``i`` reads row ``i * max_position + pos``.
    dim, sc = spec.rotary_dim, spec.scaling
    alphas = qwen_ntk_alphas(sc.get("max_position_embeddings"), sc.get("seq_length"))
    t = _positions(0, spec.max_position)
    blocks = [_cos_sin(t, _base_inv_freq(spec.base * alpha ** (dim / (dim - 2)), dim)) for alpha in alphas]
    return torch.cat([c for c, _ in blocks]), torch.cat([s for _, s in blocks])
