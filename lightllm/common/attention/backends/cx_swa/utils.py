"""CxSWA backends 共用的辅助函数。"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from inspect import signature

import torch


def write_flashmla_swa(
    *,
    kernel: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    tile_scheduler_metadata: object,
    softmax_scale: float,
    indices: torch.Tensor,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor,
    extra_k_cache: torch.Tensor | None,
    extra_indices_in_kvcache: torch.Tensor | None,
    extra_topk_length: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """把 FlashMLA 的结果写进 out。q 和 out 都是 [rows, 1, heads, dim] / [rows, heads, dim]。

    接受 out 的版本直接写入连续 buffer。否则 kernel 返回自己的输出，再拷进来。
    """
    if _supports_flashmla_out(kernel=kernel) and out.is_contiguous():
        kernel(
            q=q,
            k_cache=k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=head_dim_v,
            tile_scheduler_metadata=tile_scheduler_metadata,
            num_splits=None,
            softmax_scale=softmax_scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=extra_indices_in_kvcache,
            extra_topk_length=extra_topk_length,
            out=out.unsqueeze(1),
        )
        return
    result, _lse = kernel(
        q=q,
        k_cache=k_cache,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=head_dim_v,
        tile_scheduler_metadata=tile_scheduler_metadata,
        num_splits=None,
        softmax_scale=softmax_scale,
        causal=False,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        topk_length=topk_length,
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=extra_indices_in_kvcache,
        extra_topk_length=extra_topk_length,
    )
    out.copy_(result.squeeze(1))


@lru_cache(maxsize=2)
def _supports_flashmla_out(kernel: Callable[..., tuple[torch.Tensor, torch.Tensor]]) -> bool:
    """这个 FlashMLA kernel 是否把结果写进调用方的 out。旧版本会自己返回一块输出。"""
    return "out" in signature(kernel).parameters
