"""未量化 QSA 的 FA3。query 和 KV 都按模型 dtype 直接计算。"""

from __future__ import annotations

from typing import Callable, Optional

import torch


def qsa_fa3_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    alloc_func: Callable[..., torch.Tensor] = torch.empty,
) -> torch.Tensor:
    """对已经选出的页跑 FA3。每个 query 自己占一行，页长是 1。"""
    from lightllm.utils.sgl_utils import flash_attn_with_kvcache

    output_dtype = query.dtype
    if out is None:
        out = alloc_func((*query.shape[:-1], value.shape[-1]), dtype=output_dtype, device=query.device)
    if not query.shape[0]:
        return out

    flash_attn_with_kvcache(
        q=query.unsqueeze(1),
        k_cache=key.unsqueeze(1),
        v_cache=value.unsqueeze(1),
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        causal=False,
        out=out.unsqueeze(1),
    )
    return out
