"""GQA backends 共用的辅助函数。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import GQAAttConfig, GQAAttInputs

if TYPE_CHECKING:
    from lightllm.common.attention.backend import AttentionBackend
    from lightllm.common.basemodel.infer_struct import InferStateInfo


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


def paged_kv_cache(cache: torch.Tensor, page_size: int) -> torch.Tensor:
    """把 [slots, heads, dim] 的 cache 看成 [pages, page_size, heads, dim]。"""
    return cache.view(-1, page_size, cache.shape[1], cache.shape[2])


def group_fa3_decode_rows(backend: "AttentionBackend", infer_state: "InferStateInfo"):
    """把 decode 行收成 attention 请求，返回 int32 的 query/kv 累积起点、kv 长度和请求槽。"""
    from lightllm.common.basemodel.triton_kernel.gen_prefill_params import (
        gen_cumsum_pad0_tensor,
    )

    rows, batch_size = backend.max_decode_rows_per_request, infer_state.batch_size
    if backend.dynamic_verify:
        from lightllm.common.basemodel.triton_kernel.fa3_utils import (
            build_dynamic_spec_fa3_decode_params,
        )
        from lightllm.common.basemodel.triton_kernel.mtp_utils import (
            build_mtp_shared_group_markers,
        )

        markers = build_mtp_shared_group_markers(
            infer_state.b_req_idx, hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID
        )
        (q_lens, kv_lens, att_req_idx, cache_seqlens,) = build_dynamic_spec_fa3_decode_params(
            b_req_idx=infer_state.b_req_idx,
            b_seq_len=infer_state.b_seq_len,
            b_mark_mtp_shared_group=markers,
            att_batch_size=batch_size,
            hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID,
        )
    elif rows > 1:
        assert batch_size % rows == 0, (
            "FA3 fixed-layout decode requires batch_size to be divisible by the rows per request, "
            f"got batch_size={batch_size}, rows={rows}"
        )
        # 每个请求的最后一行看到最长的前缀。
        q_lens = torch.full(
            (batch_size // rows,),
            rows,
            dtype=torch.int32,
            device=infer_state.b_seq_len.device,
        )
        kv_lens = infer_state.b_seq_len[rows - 1 :: rows]
        att_req_idx = infer_state.b_req_idx[rows - 1 :: rows]
        cache_seqlens = kv_lens.contiguous()
    else:
        cu_q, cu_kv = infer_state.b1_cu_q_seq_len, infer_state.b1_cu_kv_seq_len
        return cu_q.int(), cu_kv.int(), infer_state.b_seq_len, infer_state.b_req_idx
    cu_seqlens_q, cu_seqlens_k = gen_cumsum_pad0_tensor(q_lens, kv_lens)
    return cu_seqlens_q.int(), cu_seqlens_k.int(), cache_seqlens, att_req_idx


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


def flashinfer_page_metadata(infer_state: "InferStateInfo", page_size: int, kv_indices: torch.Tensor):
    """返回每个请求的页偏移和最后一页长度，并把页号写进 kv_indices。"""
    from lightllm.common.basemodel.triton_kernel.gen_prefill_params import (
        gen_cumsum_pad0_tensor,
    )
    from lightllm.common.basemodel.triton_kernel.repack_kv_index import repack_kv_index

    # 最后一页不满也算一页。
    b_page_len = (infer_state.b_seq_len + (page_size - 1)) // page_size
    page_indptr, _ = gen_cumsum_pad0_tensor(b_page_len, b_page_len)
    kv_last_page_len = infer_state.b_seq_len - (b_page_len - 1) * page_size
    repack_kv_index(
        req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
        b_req_idx=infer_state.b_req_idx,
        b_token_len=infer_state.b_seq_len,
        b_page_start_loc=page_indptr[:-1],
        max_token_len=infer_state.max_kv_seq_len,
        out_page_indices=kv_indices,
        page_size=page_size,
    )
    return page_indptr, kv_last_page_len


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
