"""Shared RoPE configuration and math helpers."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch


def resolve_rope_params(model_config: Mapping[str, Any], layer_type: Optional[str] = None) -> dict[str, Any]:
    """Select the layer's RoPE settings and inherit same-name model fields."""
    rope_params = model_config.get("rope_parameters")
    if rope_params is None:
        rope_params = model_config.get("rope_scaling") or {}

    if layer_type in rope_params:
        params = dict(rope_params[layer_type])
    else:
        params = dict(rope_params)
        # Phi3 stores the pretraining length outside the shared RoPE settings.
        original_length = model_config.get("original_max_position_embeddings")
        if original_length is not None:
            params["original_max_position_embeddings"] = original_length

    for key in ("rope_theta", "partial_rotary_factor"):
        if params.get(key) is None:
            params[key] = model_config.get(key)
    for key in ("max_position_embeddings", "seq_length", "use_dynamic_ntk"):
        if key in model_config:
            params[key] = model_config[key]
    if params.get("original_max_position_embeddings") is None:
        params["original_max_position_embeddings"] = params.get("max_position_embeddings")
    partial = params["partial_rotary_factor"]
    params["partial_rotary_factor"] = 1.0 if partial is None else float(partial)
    return params


def get_rotary_dim(params: Mapping[str, Any], head_dim: int) -> int:
    """Compute the rotary width without building position tables."""
    # Proportional RoPE keeps the full head and zeroes unused frequencies.
    if (params.get("rope_type") or params.get("type")) == "proportional":
        return head_dim
    return int(head_dim * params["partial_rotary_factor"])


def get_scaling_factor(params: Mapping[str, Any], original_length: int | None = None) -> float:
    """YaRN and LongRoPE can infer a missing factor from the context lengths."""
    factor = params.get("factor")
    if factor is not None:
        return float(factor)
    max_length = params.get("max_position_embeddings")
    if original_length is not None and max_length is not None:
        return max_length / original_length
    return 1.0


def cos_sin_from_inv_freq(
    positions: torch.Tensor, inv_freq: torch.Tensor, attention_factor: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = torch.outer(positions, inv_freq)
    if attention_factor == 1.0:
        return torch.cos(freqs), torch.sin(freqs)
    return torch.cos(freqs) * attention_factor, torch.sin(freqs) * attention_factor
