"""静态 per-head FP8 QSA 的 FA3。按 KV 头静态或动态量化 query 后，与 per-head FP8 KV 一起计算。"""

from __future__ import annotations

from typing import Callable, Optional

import torch


def qsa_fp8_per_head_fa3_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    kv_descales: torch.Tensor,
    q_scale: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    alloc_func: Callable[..., torch.Tensor] = torch.empty,
) -> torch.Tensor:
    """量化 query（静态 per-head 或动态 per-token），对已经选出的页跑 per-head FP8 FA3。"""
    from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
        lightllm_per_token_group_quant_fp8,
    )
    from lightllm.common.basemodel.triton_kernel.quantization.q_per_head_fp8_quant import (
        q_per_head_static_fp8_quant,
    )
    from lightllm.utils.sgl_utils import flash_attn_with_kvcache

    output_dtype = query.dtype
    if out is None:
        out = alloc_func((*query.shape[:-1], value.shape[-1]), dtype=output_dtype, device=query.device)
    if not query.shape[0]:
        return out

    key = key.view(torch.float8_e4m3fn)
    value = value.view(torch.float8_e4m3fn)
    kv_heads = key.shape[1]
    flat_query = query.flatten(1).contiguous()
    if q_scale is not None:
        q_scale = q_scale.contiguous()
        assert q_scale.shape == (kv_heads,), f"expected q_scale shape {(kv_heads,)}, got {tuple(q_scale.shape)}"
        grouped_query = flat_query.view(query.shape[0], kv_heads, -1)
        query_q = q_per_head_static_fp8_quant(q=grouped_query, scales=q_scale).view_as(query)
        q_descale = q_scale.view(1, kv_heads).expand(query.shape[0], kv_heads)
    else:
        query_fp8 = alloc_func(flat_query.shape, dtype=key.dtype, device=flat_query.device)
        q_descale = alloc_func((query.shape[0], kv_heads), dtype=torch.float32, device=query.device)
        lightllm_per_token_group_quant_fp8(
            x=flat_query,
            group_size=flat_query.shape[1] // kv_heads,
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
