"""未量化 GQA 各实现自己的检查和 FlashInfer 启动参数。prefill 和 decode 共用。"""

from __future__ import annotations

import torch

from . import GQAAttConfig, GQAAttInputs


def check_fa3_gqa_config(att_config: GQAAttConfig) -> None:
    """FA3 GQA 能跑 FP16/BF16，head_dim 不超过 256，没有 ALiBi。"""
    if att_config.dtype not in (torch.float16, torch.bfloat16) or att_config.head_dim > 256:
        raise NotImplementedError(
            f"FA3 GQA supports FP16/BF16 with head_dim <= 256, got {att_config.dtype}, {att_config.head_dim}"
        )
    if att_config.has_alibi:
        raise NotImplementedError("FA3 GQA does not support ALiBi")
    plain = att_config.sliding_window == (-1, -1) and not att_config.has_sinks
    if att_config.bidirectional_image_spans and not plain:
        raise NotImplementedError("FA3 GQA supports bidirectional image spans without window or sinks")


def check_fa3_gqa_inputs(att_config: GQAAttConfig, att_inputs: GQAAttInputs) -> None:
    """核对 q 和未量化 cache 是否与这份配置一致。"""
    q = att_inputs.q
    assert q.shape[1:] == (att_config.num_heads, att_config.head_dim) and q.dtype == att_config.dtype
    assert att_inputs.k_cache.shape[1:] == (
        att_config.num_kv_heads,
        att_config.head_dim,
    )
    assert (
        att_inputs.sink_logits is not None
    ) == att_config.has_sinks, "sinks must be given exactly when the AttConfig has sinks"


def init_flashinfer_gqa(backend, att_config: GQAAttConfig, build_info) -> None:
    """写入这一组 prefill 和 decode 共用的页大小和 plan 参数。"""
    import triton

    backend.page_size = build_info.page_size
    backend.max_pages_per_request = triton.cdiv(build_info.max_seq_len, backend.page_size)
    backend._plan_args = (
        att_config.num_heads,
        att_config.num_kv_heads,
        att_config.head_dim,
        backend.page_size,
    )
    backend._dtypes = dict(q_data_type=att_config.dtype, kv_data_type=att_config.dtype)


def check_flashinfer_gqa_config(att_config: GQAAttConfig) -> None:
    """FlashInfer GQA 只接受因果、无窗口、无 sink、默认 scale。"""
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


def check_triton_gqa_config(att_config: GQAAttConfig) -> None:
    """Triton GQA 自己算 1/sqrt(head_dim)，只看 query 左边。ALiBi 只给没有滑窗的 MHA。"""
    if att_config.head_dim not in (16, 32, 64, 128, 256, 512):
        raise NotImplementedError(f"Triton GQA does not support head_dim={att_config.head_dim}")
    if not att_config.has_default_scale:
        raise NotImplementedError(
            f"Triton GQA supports only softmax_scale=1/sqrt(head_dim), got {att_config.softmax_scale}"
        )
    if att_config.sliding_window[1] > 0:
        raise NotImplementedError(
            f"Triton GQA supports only causal sliding windows (left, 0), got {att_config.sliding_window}"
        )
    if not att_config.causal or att_config.has_sinks:
        raise NotImplementedError("Triton GQA supports only causal attention without sinks")
    if att_config.has_alibi and att_config.bidirectional_image_spans:
        raise NotImplementedError("Triton GQA does not combine ALiBi with bidirectional image spans")
    if att_config.has_alibi and (
        att_config.num_heads != att_config.num_kv_heads or att_config.sliding_window != (-1, -1)
    ):
        raise NotImplementedError("Triton GQA supports ALiBi only for MHA without sliding window")
    # ALiBi 和没有滑窗的 image span kernel 只到 head_dim 256。
    unwindowed_spans = att_config.bidirectional_image_spans and att_config.sliding_window == (-1, -1)
    if att_config.head_dim > 256 and (att_config.has_alibi or unwindowed_spans):
        raise NotImplementedError(
            f"Triton GQA supports head_dim <= 256 for ALiBi and unwindowed image spans, got {att_config.head_dim}"
        )


def check_triton_gqa_inputs(att_config: GQAAttConfig, att_inputs: GQAAttInputs) -> None:
    """核对 q 和未量化 cache。"""
    q, k = att_inputs.q, att_inputs.k_cache
    assert q.shape[1:] == (
        att_config.num_heads,
        att_config.head_dim,
    ), "q does not match the att_config"
    assert q.dtype == att_config.dtype, "q does not match the att_config"
    assert k.shape[1:] == (
        att_config.num_kv_heads,
        att_config.head_dim,
    ), "KV cache does not match the att_config"
    assert k.dtype == q.dtype and att_inputs.v_cache.dtype == q.dtype, "Triton GQA needs a KV cache of q's dtype"
    assert (att_inputs.alibi_slopes is not None) == att_config.has_alibi, "alibi_slopes must match has_alibi"
