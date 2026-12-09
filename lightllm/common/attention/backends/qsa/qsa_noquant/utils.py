"""未量化 QSA 的 FA3。query 和 KV 都按模型 dtype 直接计算。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from . import QSAAttInputs


def qsa_fa3_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
) -> torch.Tensor:
    """对已经选出的页跑 FA3。每个 query 自己占一行，页长是 1。"""
    from lightllm.utils.sgl_utils import flash_attn_with_kvcache

    if not query.shape[0]:
        return query.new_empty((*query.shape[:-1], value.shape[-1]))

    output = flash_attn_with_kvcache(
        q=query.unsqueeze(1),
        k_cache=key.unsqueeze(1),
        v_cache=value.unsqueeze(1),
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        causal=False,
    )
    return output.squeeze(1).to(query.dtype)


def run_qsa(*, att_inputs: QSAAttInputs, out: torch.Tensor) -> torch.Tensor:
    """对 indexer 已经准备好的页跑 FA3，把结果写入 out 并返回 out。"""
    result = qsa_fa3_attention(
        query=att_inputs.q,
        key=att_inputs.k_cache,
        value=att_inputs.v_cache,
        page_table=att_inputs.page_table,
        cache_seqlens=att_inputs.b_att_seq_len,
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
