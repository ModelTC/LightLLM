"""Prefill 一步里各层共用的 query 行布局。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class PrefillQueryRows:
    """Prefill 每个 query token 的可见 KV 长度、请求槽，以及 ragged key 起点。"""

    q_kv_seq_len: torch.Tensor
    q_req_idx: torch.Tensor
    q_kv_start_loc: Optional[torch.Tensor] = None


def build_prefill_query_rows(infer_state: InferStateInfo) -> PrefillQueryRows:
    """按 position 把这一步的 prefill query 铺成每个 token 一行。"""
    assert infer_state.is_prefill, "PrefillQueryRows is built for a prefill step"
    from lightllm.common.attention.backend.kernels.sparse_mla.prefill_nsa_params import prefill_nsa_params

    q_kv_seq_len, q_req_idx, q_kv_start_loc = prefill_nsa_params(
        position_ids=infer_state.position_ids,
        b_req_idx=infer_state.b_req_idx,
        b1_cu_q_seq_len=infer_state.b1_cu_q_seq_len,
        b1_cu_kv_seq_len=infer_state.b1_cu_kv_seq_len,
    )
    return PrefillQueryRows(q_kv_seq_len=q_kv_seq_len, q_req_idx=q_req_idx, q_kv_start_loc=q_kv_start_loc)
