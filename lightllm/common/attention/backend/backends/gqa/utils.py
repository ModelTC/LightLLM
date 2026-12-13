"""三种 GQA 配置共用的布局，以及 FA3 decode 分组和 FlashInfer 的页元数据。"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from .. import require_positive

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


def apply_gqa_layout(config: Any) -> None:
    """检查头数和滑窗，并把 sliding_window、softmax_scale 收成最终值。"""
    require_positive(config, "num_heads", "num_kv_heads", "head_dim")
    if config.num_heads % config.num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({config.num_heads}) must be a positive multiple of num_kv_heads ({config.num_kv_heads})"
        )
    left, right = (int(item) for item in config.sliding_window)
    if (left, right) != (-1, -1) and (left < 0 or right < 0):
        raise ValueError(f"sliding_window must be (-1, -1) or have both sides >= 0, got {(left, right)}")
    if config.causal and right > 0:
        raise ValueError(f"a causal sliding_window cannot look right, got {(left, right)}")
    config.sliding_window = (left, right)
    if config.softmax_scale is None:
        config.softmax_scale = 1.0 / math.sqrt(config.head_dim)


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


def dynamic_fa3_decode_rows(
    infer_state: "InferStateInfo",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """可变草稿长度的 decode。返回 b1_cu_q_seq_len、b1_cu_kv_seq_len、b_att_seq_len、b_att_req_idx。"""
    from lightllm.common.basemodel.triton_kernel.fa3_utils import (
        build_dynamic_spec_fa3_decode_params,
    )
    from lightllm.common.basemodel.triton_kernel.gen_prefill_params import (
        gen_cumsum_pad0_tensor,
    )
    from lightllm.common.basemodel.triton_kernel.mtp_utils import (
        build_mtp_shared_group_markers,
    )

    markers = build_mtp_shared_group_markers(
        b_req_idx=infer_state.b_req_idx,
        hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID,
    )
    q_lens, kv_lens, b_att_req_idx, b_att_seq_len = build_dynamic_spec_fa3_decode_params(
        b_req_idx=infer_state.b_req_idx,
        b_seq_len=infer_state.b_seq_len,
        b_mark_mtp_shared_group=markers,
        att_batch_size=infer_state.batch_size,
        hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID,
    )
    b1_cu_q_seq_len, b1_cu_kv_seq_len = gen_cumsum_pad0_tensor(b_q_seq_len=q_lens, b_kv_seq_len=kv_lens)
    return b1_cu_q_seq_len.int(), b1_cu_kv_seq_len.int(), b_att_seq_len, b_att_req_idx


def fixed_fa3_decode_rows(
    infer_state: "InferStateInfo",
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """每个请求固定 rows 行。最后一行看到最长的 kv 前缀。返回值和 dynamic_fa3_decode_rows 相同。"""
    from lightllm.common.basemodel.triton_kernel.gen_prefill_params import (
        gen_cumsum_pad0_tensor,
    )

    batch_size = infer_state.batch_size
    assert batch_size % rows == 0, (
        "FA3 fixed-layout decode requires batch_size to be divisible by the rows per request, "
        f"got batch_size={batch_size}, rows={rows}"
    )
    q_lens = torch.full(
        size=(batch_size // rows,),
        fill_value=rows,
        dtype=torch.int32,
        device=infer_state.b_seq_len.device,
    )
    kv_lens = infer_state.b_seq_len[rows - 1 :: rows]
    b_att_req_idx = infer_state.b_req_idx[rows - 1 :: rows]
    b_att_seq_len = kv_lens.contiguous()
    b1_cu_q_seq_len, b1_cu_kv_seq_len = gen_cumsum_pad0_tensor(b_q_seq_len=q_lens, b_kv_seq_len=kv_lens)
    return b1_cu_q_seq_len.int(), b1_cu_kv_seq_len.int(), b_att_seq_len, b_att_req_idx


def single_fa3_decode_rows(
    infer_state: "InferStateInfo",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """每个请求一行。返回这一步的 b1_cu_q_seq_len、b1_cu_kv_seq_len、b_seq_len、b_req_idx。"""
    return (
        infer_state.b1_cu_q_seq_len.int(),
        infer_state.b1_cu_kv_seq_len.int(),
        infer_state.b_seq_len,
        infer_state.b_req_idx,
    )
