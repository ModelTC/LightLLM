import math
from typing import Tuple

import torch

from .config import RopeConfig


class RopeScaling:
    @staticmethod
    def build(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
        builders = {
            "default": RopeScaling.default,
            "linear": RopeScaling.default,
            "proportional": RopeScaling.proportional,
            "dynamic": RopeScaling.dynamic_ntk,
            "yarn": RopeScaling.yarn,
            "llama3": RopeScaling.llama3,
            "longrope": RopeScaling.longrope,
            "ntk_alpha_set": RopeScaling.ntk_alpha_set,
        }
        builder = builders.get(cfg.scaling_type)
        if builder is None:
            raise ValueError(f"unsupported RoPE scaling type {cfg.scaling_type!r}; supported: {sorted(builders)}")
        return builder(cfg)

    @staticmethod
    def _cos_sin(
        positions: torch.Tensor, inv_freq: torch.Tensor, attention_factor: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(positions, inv_freq)
        if attention_factor == 1.0:
            return torch.cos(freqs), torch.sin(freqs)
        return torch.cos(freqs) * attention_factor, torch.sin(freqs) * attention_factor

    @staticmethod
    def default(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
        dim = cfg.rotary_dim
        inv_freq = 1.0 / (cfg.base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(0, cfg.max_position, dtype=torch.float32) / cfg.scaling_factor
        return RopeScaling._cos_sin(t, inv_freq)

    @staticmethod
    def proportional(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
        head_dim = cfg.head_dim
        rope_angles = int(cfg.scaling_params.get("partial_rotary_factor", 1.0) * head_dim // 2)
        inv_freq = 1.0 / (cfg.base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
        nope_angles = head_dim // 2 - rope_angles
        if nope_angles > 0:
            inv_freq = torch.cat([inv_freq, torch.zeros(nope_angles, dtype=torch.float32)])
        if cfg.scaling_factor != 1.0:
            inv_freq = inv_freq / cfg.scaling_factor
        t = torch.arange(0, cfg.max_position, dtype=torch.float32)
        return RopeScaling._cos_sin(t, inv_freq)

    @staticmethod
    def dynamic_ntk(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
        dim, factor, rows = cfg.rotary_dim, cfg.scaling_factor, cfg.max_position
        trained = cfg.scaling_params.get("max_position_embeddings", 2048)
        exponents = torch.arange(0, dim, 2, dtype=torch.float32) / dim
        head = min(rows, trained)
        cos = torch.empty((rows, dim // 2), dtype=torch.float32)
        sin = torch.empty((rows, dim // 2), dtype=torch.float32)
        t_head = torch.arange(0, head, dtype=torch.float32)
        cos[:head], sin[:head] = RopeScaling._cos_sin(t_head, 1.0 / (cfg.base ** exponents))
        if rows > trained:
            p = torch.arange(trained, rows, dtype=torch.float64)
            new_base = cfg.base * ((factor * (p + 1) / trained) - (factor - 1)) ** (dim / (dim - 2))
            inv_freq = (1.0 / (new_base[:, None] ** exponents.double()[None, :])).float()
            freqs = p.float()[:, None] * inv_freq
            cos[head:], sin[head:] = torch.cos(freqs), torch.sin(freqs)
        return cos, sin

    @staticmethod
    def yarn_mscale(scale: float, mscale: float = 1.0) -> float:
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    @staticmethod
    def yarn(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
        dim, base, scale, p = cfg.rotary_dim, cfg.base, cfg.scaling_factor, cfg.scaling_params
        original = p.get("original_max_position_embeddings", 2048)
        pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        inv_freq_extrap = 1.0 / pos_freqs
        inv_freq_interp = 1.0 / (scale * pos_freqs)

        beta_fast = p.get("beta_fast") or 32.0
        beta_slow = p.get("beta_slow") or 1.0
        low = (dim * math.log(original / (beta_fast * 2 * math.pi))) / (2 * math.log(base))
        high = (dim * math.log(original / (beta_slow * 2 * math.pi))) / (2 * math.log(base))
        if p.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, dim - 1)
        if low == high:
            high += 0.001
        inv_freq_mask = 1 - torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
        inv_freq = inv_freq_interp * (1 - inv_freq_mask) + inv_freq_extrap * inv_freq_mask

        attention_factor = p.get("attention_factor")
        if attention_factor is None:
            mscale, mscale_all_dim = p.get("mscale"), p.get("mscale_all_dim")
            if mscale and mscale_all_dim:
                attention_factor = RopeScaling.yarn_mscale(scale, mscale) / RopeScaling.yarn_mscale(
                    scale, mscale_all_dim
                )
            else:
                attention_factor = RopeScaling.yarn_mscale(scale)
        t = torch.arange(0, cfg.max_position, dtype=torch.float32)
        return RopeScaling._cos_sin(t, inv_freq, float(attention_factor))

    @staticmethod
    def llama3(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
        p, factor, dim = cfg.scaling_params, cfg.scaling_factor, cfg.rotary_dim
        low_freq_factor = p.get("low_freq_factor", 1.0)
        high_freq_factor = p.get("high_freq_factor", 4.0)
        original = p.get("original_max_position_embeddings", 8192)

        inv_freq = 1.0 / (cfg.base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        low_freq_wavelen = original / low_freq_factor
        high_freq_wavelen = original / high_freq_factor
        wavelen = 2 * math.pi / inv_freq
        smooth = (original / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
        smoothed = (1 - smooth) * inv_freq / factor + smooth * inv_freq
        inv_freq = torch.where(
            wavelen < high_freq_wavelen, inv_freq, torch.where(wavelen > low_freq_wavelen, inv_freq / factor, smoothed)
        )
        t = torch.arange(0, cfg.max_position, dtype=torch.float32)
        return RopeScaling._cos_sin(t, inv_freq)

    @staticmethod
    def longrope(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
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

        exponents = torch.arange(0, dim, 2, dtype=torch.float32) / dim
        cos = torch.empty((rows, dim // 2), dtype=torch.float32)
        sin = torch.empty((rows, dim // 2), dtype=torch.float32)
        head = min(rows, original)
        inv_freq = 1.0 / (torch.tensor(raw_short, dtype=torch.float32) * cfg.base ** exponents)
        cos[:head], sin[:head] = RopeScaling._cos_sin(torch.arange(0, head, dtype=torch.float32), inv_freq, attention_factor)
        if rows > original:
            inv_freq = 1.0 / (torch.tensor(raw_long, dtype=torch.float32) * cfg.base ** exponents)
            cos[head:], sin[head:] = RopeScaling._cos_sin(
                torch.arange(original, rows, dtype=torch.float32), inv_freq, attention_factor
            )
        return cos, sin

    @staticmethod
    def qwen_ntk_alphas(max_position_embeddings: int, seq_length: int) -> Tuple[int, ...]:
        alphas = {
            max(2 ** math.ceil(math.log(seq_len / seq_length, 2) + 1), 1)
            for seq_len in range(1, max_position_embeddings + 1)
        }
        return tuple(sorted(alphas))

    @staticmethod
    def ntk_alpha_set(cfg: RopeConfig) -> Tuple[torch.Tensor, torch.Tensor]:
        dim, p = cfg.rotary_dim, cfg.scaling_params
        exponents = torch.arange(0, dim, 2, dtype=torch.float32) / dim
        alphas = RopeScaling.qwen_ntk_alphas(p.get("max_position_embeddings"), p.get("seq_length"))
        t = torch.arange(0, cfg.max_position, dtype=torch.float32)
        blocks = [
            RopeScaling._cos_sin(t, 1.0 / ((cfg.base * alpha ** (dim / (dim - 2))) ** exponents)) for alpha in alphas
        ]
        return torch.cat([c for c, _ in blocks]), torch.cat([s for _, s in blocks])


build_cos_sin = RopeScaling.build
yarn_mscale = RopeScaling.yarn_mscale
qwen_ntk_alphas = RopeScaling.qwen_ntk_alphas
