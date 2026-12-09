"""FP8 QSA 的 FA3。先把 query 量化成 E4M3，再和 FP8 KV 一起计算。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from . import FP8QSAAttInputs


def qsa_fp8_fa3_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    kv_descales: torch.Tensor,
) -> torch.Tensor:
    """量化 query，对已经选出的页跑 FA3。每个 query 自己占一行，页长是 1。"""
    from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
        lightllm_per_token_group_quant_fp8,
    )
    from lightllm.utils.sgl_utils import flash_attn_with_kvcache

    if not query.shape[0]:
        return query.new_empty((*query.shape[:-1], value.shape[-1]))

    output_dtype = query.dtype
    key = key.view(torch.float8_e4m3fn)
    value = value.view(torch.float8_e4m3fn)
    flat_query = query.flatten(1).contiguous()
    query_fp8 = torch.empty_like(flat_query, dtype=key.dtype)
    q_descale = torch.empty((query.shape[0], key.shape[1]), dtype=torch.float32, device=query.device)
    lightllm_per_token_group_quant_fp8(
        x=flat_query,
        group_size=flat_query.shape[1] // key.shape[1],
        x_q=query_fp8,
        x_s=q_descale,
    )
    query = query_fp8.view_as(query)
    k_descale, v_descale = kv_descales[:, None, :].expand(-1, query.shape[0], -1).unbind()
    output = flash_attn_with_kvcache(
        q=query.unsqueeze(1),
        k_cache=key.unsqueeze(1),
        v_cache=value.unsqueeze(1),
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        causal=False,
    )
    return output.squeeze(1).to(output_dtype)


def run_qsa(*, att_inputs: FP8QSAAttInputs, out: torch.Tensor) -> torch.Tensor:
    """对 indexer 已经准备好的页跑 FP8 FA3，把结果写入 out 并返回 out。"""
    result = qsa_fp8_fa3_attention(
        query=att_inputs.q,
        key=att_inputs.k_cache,
        value=att_inputs.v_cache,
        page_table=att_inputs.page_table,
        cache_seqlens=att_inputs.b_att_seq_len,
        kv_descales=att_inputs.kv_descales,
    )
    if result.data_ptr() != out.data_ptr():
        out.copy_(result)
    return out


def check_qsa_fa3_available() -> None:
    """Hopper 上要有 FlashAttention-3。"""
    from lightllm.utils.device_utils import is_hopper
    from lightllm.utils.sgl_utils import flash_attn_with_kvcache

    if flash_attn_with_kvcache is None or not is_hopper():
        raise NotImplementedError("Qwen4 QSA requires FlashAttention-3 on a Hopper GPU")
