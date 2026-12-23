"""NVFP4 GQA 后端共用的无状态辅助函数。"""

from __future__ import annotations

import torch

from . import NVFP4AttConfig


def require_nvfp4_device() -> None:
    """确认当前运行在支持 E4M3 转换的 NVIDIA GPU（SM89+）上。"""
    if torch.version.hip is not None or not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        raise NotImplementedError("NVFP4 GQA requires an NVIDIA GPU with compute capability 8.9 or newer")


def check_nvfp4_flashinfer_config(att_config: NVFP4AttConfig) -> None:
    """校验 NVFP4 FlashInfer 后端支持的静态配置（因果、无滑窗/sink/ALiBi、默认 scale、head_dim 128/256）。"""
    supported = (
        att_config.causal
        and att_config.sliding_window == (-1, -1)
        and att_config.has_default_scale
        and not att_config.has_sinks
        and not att_config.has_alibi
        and not att_config.bidirectional_image_spans
    )
    if not supported:
        raise NotImplementedError(
            "FlashInfer GQA supports only causal attention without sliding window or sinks, "
            "with softmax_scale 1/sqrt(head_dim)"
        )
    if att_config.head_dim not in (128, 256):
        raise NotImplementedError("NVFP4 FlashInfer requires head_dim 128 or 256")


def nvfp4_paged_views(
    k: torch.Tensor,
    v: torch.Tensor,
    page_size: int,
    head_dim: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """在不拷贝缓存的前提下暴露打包的 K/V 与其 E4M3 block scale 视图。"""
    k = k.view(-1, page_size, k.shape[1], k.shape[2])
    v = v.view(-1, page_size, v.shape[1], v.shape[2])
    half_dim = head_dim // 2
    return (
        (k[..., :half_dim], v[..., :half_dim]),
        (k[..., half_dim:].view(torch.float8_e4m3fn), v[..., half_dim:].view(torch.float8_e4m3fn)),
    )
