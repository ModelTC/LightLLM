"""静态 per-tensor FP8 QSA 的 FA3。先把 query 按 token 动态量化成 E4M3，再和 FP8 KV 一起计算。"""

from __future__ import annotations

from typing import Callable, Optional

import torch


def qsa_fp8_per_tensor_fa3_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    kv_descales: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    alloc_func: Callable[..., torch.Tensor] = torch.empty,
) -> torch.Tensor:
    """动态量化 query，对已经选出的页跑静态 per-tensor FP8 FA3。每个 query 自己占一行，页长是 1。"""
    from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
        lightllm_per_token_group_quant_fp8,
    )
    from lightllm.utils.sgl_utils import flash_attn_with_kvcache

    output_dtype = query.dtype
    if out is None:
        out = alloc_func((*query.shape[:-1], value.shape[-1]), dtype=output_dtype, device=query.device)
    if not query.shape[0]:
        return out

    key = key.view(torch.float8_e4m3fn)
    value = value.view(torch.float8_e4m3fn)
    flat_query = query.flatten(1).contiguous()
    query_fp8 = alloc_func(flat_query.shape, dtype=key.dtype, device=flat_query.device)
    q_descale = alloc_func((query.shape[0], key.shape[1]), dtype=torch.float32, device=query.device)
    lightllm_per_token_group_quant_fp8(
        x=flat_query,
        group_size=flat_query.shape[1] // key.shape[1],
        x_q=query_fp8,
        x_s=q_descale,
    )
    query_q = query_fp8.view_as(query)
    k_descale, v_descale = kv_descales[:, None, :].expand(-1, query.shape[0], -1).unbind()
    # sgl_kernel FP8 FA3 仅支持 bfloat16 原地输出；float16 时写回前转一次类型。
    direct_out = out.unsqueeze(1) if out.dtype == torch.bfloat16 else None
    result = flash_attn_with_kvcache(
        q=query_q.unsqueeze(1),
        k_cache=key.unsqueeze(1),
        v_cache=value.unsqueeze(1),
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        causal=False,
        out=direct_out,
    )
    if direct_out is None:
        out.copy_(result.squeeze(1).to(output_dtype))
    return out
