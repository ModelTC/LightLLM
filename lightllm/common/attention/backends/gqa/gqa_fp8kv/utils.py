"""FP8 GQA 的检查，以及 FA3、FlashInfer 各自的启动参数。"""

from __future__ import annotations

import torch

from lightllm.common.attention.backends.gqa.gqa_fp8kv import FP8KVAttConfig, FP8KVAttInputs


def check_fp8_fa3_config(att_config: FP8KVAttConfig) -> None:
    """按头的 FP8 cache 只接受 BF16、默认 scale，并且没有窗口、sink、ALiBi 和 image span。"""
    if att_config.kv_quant != "fp8_per_head":
        raise NotImplementedError(f"FA3 FP8 GQA supports kv_quant 'fp8_per_head', got {att_config.kv_quant!r}")
    if att_config.dtype != torch.bfloat16:
        # FA3 的 FP8 输出只写成 BF16。
        raise NotImplementedError(f"FA3 GQA with an FP8 cache needs a BF16 model, got {att_config.dtype}")
    if att_config.head_dim > 256:
        raise NotImplementedError(
            f"FA3 GQA supports FP16/BF16 with head_dim <= 256, got {att_config.dtype}, {att_config.head_dim}"
        )
    if att_config.has_alibi or att_config.bidirectional_image_spans:
        raise NotImplementedError("FA3 GQA supports bidirectional image spans without KV quantization, window or sinks")
    plain = att_config.sliding_window == (-1, -1) and not att_config.has_sinks and att_config.has_default_scale
    if not plain:
        raise NotImplementedError("FA3 GQA with an FP8 cache supports only the default scale without window or sinks")


def check_fp8_fa3_inputs(att_config: FP8KVAttConfig, att_inputs: FP8KVAttInputs) -> None:
    """核对 q、FP8 cache 和按头的 scale。"""
    q, scales = att_inputs.q, att_inputs.kv_scales
    assert q.shape[1:] == (att_config.num_heads, att_config.head_dim) and q.dtype == att_config.dtype
    assert att_inputs.k_cache.shape[1:] == (
        att_config.num_kv_heads,
        att_config.head_dim,
    )
    assert scales is not None, "kv_scales must be given exactly with kv_quant"
    assert (scales.q_scale is not None) == att_config.has_q_scale


def run_fp8_fa3_attention(
    att_config: FP8KVAttConfig,
    att_inputs: FP8KVAttInputs,
    att_metadata,
    out: torch.Tensor,
) -> None:
    """按 KV 头量化 q，再在 FP8 cache 上跑 FA3。descale 的形状是 [requests, kv_heads]。"""
    from lightllm.common.basemodel.triton_kernel.quantization.q_per_head_fp8_quant import (
        q_per_head_fp8_quant,
        q_per_head_static_fp8_quant,
    )
    from lightllm.utils.sgl_utils import flash_attn_with_kvcache

    kv_heads, scales = att_config.num_kv_heads, att_inputs.kv_scales
    requests = att_metadata.b_att_seq_len.shape[0]
    q = att_inputs.q.reshape(att_inputs.q.shape[0], kv_heads, -1)
    if scales.q_scale is None:
        # 没有静态 scale 时，每个请求用自己的 per-head scale 量化 query。
        cu_seqlens_q = att_metadata.b1_cu_q_seq_len
        q, q_scale = q_per_head_fp8_quant(
            q=q,
            seq_lens=cu_seqlens_q[1:] - cu_seqlens_q[:-1],
            b1_start_loc=cu_seqlens_q,
        )
    else:
        q = q_per_head_static_fp8_quant(q=q, scales=scales.q_scale)
        q_scale = scales.q_scale.view(1, kv_heads).expand(requests, kv_heads)

    flash_attn_with_kvcache(
        q=q.reshape(-1, att_config.num_heads, att_config.head_dim),
        k_cache=att_inputs.k_cache.view(
            -1, att_metadata.page_size, att_inputs.k_cache.shape[1], att_inputs.k_cache.shape[2]
        ).view(torch.float8_e4m3fn),
        v_cache=att_inputs.v_cache.view(
            -1, att_metadata.page_size, att_inputs.v_cache.shape[1], att_inputs.v_cache.shape[2]
        ).view(torch.float8_e4m3fn),
        q_descale=q_scale.view(requests, kv_heads),
        k_descale=scales.k_scale.view(1, kv_heads).expand(requests, kv_heads),
        v_descale=scales.v_scale.view(1, kv_heads).expand(requests, kv_heads),
        page_table=att_metadata.page_table,
        cache_seqlens=att_metadata.b_att_seq_len,
        cu_seqlens_q=att_metadata.b1_cu_q_seq_len,
        cu_seqlens_k_new=att_metadata.b1_cu_kv_seq_len,
        max_seqlen_q=att_metadata.max_q_seq_len,
        causal=att_config.causal,
        window_size=(-1, -1),
        softcap=0.0,
        return_softmax_lse=False,
        out=out,
    )


def check_fp8_flashinfer_config(att_config: FP8KVAttConfig) -> None:
    """整份 cache 一份 scale。只接受因果、无窗口、无 sink、默认 scale。"""
    supported = (
        att_config.kv_quant == "fp8_per_tensor"
        and att_config.causal
        and att_config.sliding_window == (-1, -1)
        and att_config.has_default_scale
        and not att_config.has_sinks
        and not att_config.has_alibi
        and not att_config.bidirectional_image_spans
    )
    if not supported:
        raise NotImplementedError(
            "FlashInfer FP8 GQA supports only causal attention without sliding window or sinks, "
            "with softmax_scale 1/sqrt(head_dim) and kv_quant 'fp8_per_tensor'"
        )


def init_fp8_flashinfer_gqa(backend, att_config: FP8KVAttConfig, build_info) -> None:
    """页大小固定为 1。FP8 FlashInfer 还不能按 cache 自己的页来读。"""
    import triton

    # TODO: FP8 FlashInfer 支持多 token 页之后，改用 cache 自己的页大小。
    backend.page_size = 1
    backend.max_pages_per_request = triton.cdiv(build_info.max_seq_len, backend.page_size)
    backend._plan_args = (
        att_config.num_heads,
        att_config.num_kv_heads,
        att_config.head_dim,
        backend.page_size,
    )
    backend._dtypes = dict(
        q_data_type=att_config.dtype,
        kv_data_type=torch.float8_e4m3fn,
    )
