import math
from typing import Tuple

import torch

from .config import RopeConfig


def build_cos_sin(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    builders = {
        "default": _default,
        "linear": _default,
        "proportional": _proportional,
        "dynamic": _dynamic_ntk,
        "yarn": _yarn,
        "llama3": _llama3,
        "longrope": _longrope,
        "ntk_alpha_set": _ntk_alpha_set,
    }
    builder = builders.get(cfg.scaling_type)
    if builder is None:
        raise ValueError(f"unsupported RoPE scaling type {cfg.scaling_type!r}; supported: {sorted(builders)}")
    return builder(cfg)


def _exponents(dim: int, denominator: int) -> torch.Tensor:
    return torch.arange(0, dim, 2, device="cpu", dtype=torch.float32) / denominator


def _base_inv_freq(base: float, rotary_dim: int) -> torch.Tensor:
    return 1.0 / (base ** _exponents(rotary_dim, rotary_dim))


def _cos_sin(
    positions: torch.Tensor, inv_freq: torch.Tensor, attention_factor: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = torch.outer(positions, inv_freq)
    if attention_factor == 1.0:
        return torch.cos(freqs), torch.sin(freqs)
    return torch.cos(freqs) * attention_factor, torch.sin(freqs) * attention_factor


def _default(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    t = torch.arange(0, cfg.max_position, device="cpu", dtype=torch.float32) / cfg.scaling_factor
    return _cos_sin(t, _base_inv_freq(cfg.base, cfg.rotary_dim))


def _proportional(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    head_dim = cfg.head_dim
    rope_angles = int(cfg.scaling_params.get("partial_rotary_factor", 1.0) * head_dim // 2)
    inv_freq = 1.0 / (cfg.base ** _exponents(2 * rope_angles, head_dim))
    nope_angles = head_dim // 2 - rope_angles
    if nope_angles > 0:
        inv_freq = torch.cat([inv_freq, torch.zeros(nope_angles, dtype=torch.float32)])
    if cfg.scaling_factor != 1.0:
        inv_freq = inv_freq / cfg.scaling_factor
    t = torch.arange(0, cfg.max_position, device="cpu", dtype=torch.float32)
    return _cos_sin(t, inv_freq)


def _dynamic_ntk(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    dim, factor, rows = cfg.rotary_dim, cfg.scaling_factor, cfg.max_position
    trained = cfg.scaling_params.get("max_position_embeddings", 2048)
    head = min(rows, trained)
    cos = torch.empty((rows, dim // 2), dtype=torch.float32)
    sin = torch.empty((rows, dim // 2), dtype=torch.float32)
    t_head = torch.arange(0, head, device="cpu", dtype=torch.float32)
    cos[:head], sin[:head] = _cos_sin(t_head, _base_inv_freq(cfg.base, dim))
    if rows > trained:
        p = torch.arange(trained, rows, dtype=torch.float64)
        new_base = cfg.base * ((factor * (p + 1) / trained) - (factor - 1)) ** (dim / (dim - 2))
        inv_freq = (1.0 / (new_base[:, None] ** _exponents(dim, dim).double()[None, :])).float()
        freqs = p.float()[:, None] * inv_freq
        cos[head:], sin[head:] = torch.cos(freqs), torch.sin(freqs)
    return cos, sin


def _yarn_correction_dim(num_rotations, dim, base, max_position_embeddings):
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


def _yarn_correction_range(low_rot, high_rot, dim, base, max_position_embeddings, truncate=True):
    low = _yarn_correction_dim(low_rot, dim, base, max_position_embeddings)
    high = _yarn_correction_dim(high_rot, dim, base, max_position_embeddings)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(low, high, dim):
    if low == high:
        high += 0.001
    return torch.clamp((torch.arange(dim, dtype=torch.float32) - low) / (high - low), 0, 1)


def _yarn_mscale(scale, mscale=1.0):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    dim, base, scale, p = cfg.rotary_dim, cfg.base, cfg.scaling_factor, cfg.scaling_params
    original = p.get("original_max_position_embeddings", 2048)
    pos_freqs = base ** _exponents(dim, dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (scale * pos_freqs)
    low, high = _yarn_correction_range(
        p.get("beta_fast") or 32.0, p.get("beta_slow") or 1.0, dim, base, original, p.get("truncate", True)
    )
    inv_freq_mask = 1 - _yarn_linear_ramp_mask(low, high, dim // 2)
    inv_freq = inv_freq_interpolation * (1 - inv_freq_mask) + inv_freq_extrapolation * inv_freq_mask

    attention_factor = p.get("attention_factor")
    if attention_factor is None:
        mscale, mscale_all_dim = p.get("mscale"), p.get("mscale_all_dim")
        if mscale and mscale_all_dim:
            attention_factor = _yarn_mscale(scale, mscale) / _yarn_mscale(scale, mscale_all_dim)
        else:
            attention_factor = _yarn_mscale(scale)
    t = torch.arange(0, cfg.max_position, device="cpu", dtype=torch.float32)
    return _cos_sin(t, inv_freq, float(attention_factor))


def _llama3(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    p, factor = cfg.scaling_params, cfg.scaling_factor
    low_freq_factor = p.get("low_freq_factor", 1.0)
    high_freq_factor = p.get("high_freq_factor", 4.0)
    original = p.get("original_max_position_embeddings", 8192)

    inv_freq = _base_inv_freq(cfg.base, cfg.rotary_dim)
    low_freq_wavelen = original / low_freq_factor
    high_freq_wavelen = original / high_freq_factor
    wavelen = 2 * math.pi / inv_freq
    smooth = (original / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) * inv_freq / factor + smooth * inv_freq
    inv_freq = torch.where(
        wavelen < high_freq_wavelen, inv_freq, torch.where(wavelen > low_freq_wavelen, inv_freq / factor, smoothed)
    )
    t = torch.arange(0, cfg.max_position, device="cpu", dtype=torch.float32)
    return _cos_sin(t, inv_freq)


def _longrope(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    p, dim, rows = cfg.scaling_params, cfg.rotary_dim, cfg.max_position
    original = p.get("original_max_position_embeddings")
    if original is None:
        raise ValueError("longrope RoPE requires original_max_position_embeddings")
    attention_factor = p.get("attention_factor")
    if attention_factor is None:
        scale = cfg.scaling_factor
        attention_factor = 1.0 if scale <= 1.0 else math.sqrt(1 + math.log(scale) / math.log(original))

    raw_short = p.get("short_factor")
    raw_long = p.get("long_factor")
    if raw_short is None or (rows > original and raw_long is None):
        raise ValueError("longrope RoPE requires short_factor and long_factor")

    exponents = _exponents(dim, dim)
    cos = torch.empty((rows, dim // 2), dtype=torch.float32)
    sin = torch.empty((rows, dim // 2), dtype=torch.float32)
    head = min(rows, original)
    short_factor = torch.tensor(raw_short, dtype=torch.float32)
    inv_freq = 1.0 / (short_factor * cfg.base ** exponents)
    t_head = torch.arange(0, head, device="cpu", dtype=torch.float32)
    cos[:head], sin[:head] = _cos_sin(t_head, inv_freq, attention_factor)
    if rows > original:
        long_factor = torch.tensor(raw_long, dtype=torch.float32)
        inv_freq = 1.0 / (long_factor * cfg.base ** exponents)
        t_tail = torch.arange(original, rows, device="cpu", dtype=torch.float32)
        cos[head:], sin[head:] = _cos_sin(t_tail, inv_freq, attention_factor)
    return cos, sin


def qwen_ntk_alphas(max_position_embeddings: int, seq_length: int) -> Tuple[int, ...]:
    alphas = {
        max(2 ** math.ceil(math.log(seq_len / seq_length, 2) + 1), 1)
        for seq_len in range(1, max_position_embeddings + 1)
    }
    return tuple(sorted(alphas))


def _ntk_alpha_set(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    dim, p = cfg.rotary_dim, cfg.scaling_params
    alphas = qwen_ntk_alphas(p.get("max_position_embeddings"), p.get("seq_length"))
    t = torch.arange(0, cfg.max_position, device="cpu", dtype=torch.float32)
    blocks = [_cos_sin(t, _base_inv_freq(cfg.base * alpha ** (dim / (dim - 2)), dim)) for alpha in alphas]
    return torch.cat([c for c, _ in blocks]), torch.cat([s for _, s in blocks])
