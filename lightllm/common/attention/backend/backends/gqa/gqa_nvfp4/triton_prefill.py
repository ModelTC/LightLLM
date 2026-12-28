"""Triton NVFP4 GQA prefill：在 tile 内逐块反量化 E2M1 与 E4M3 scale。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, PrefillAttentionBackend
from . import NVFP4AttConfig
from ..gqa_noquant import GQAAttInputs
from .utils import require_nvfp4_device

if TYPE_CHECKING:
    from lightllm.common.attention.backend.kernels.gqa.nvfp4.prefill import NVFP4PrefillPlan
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NVFP4TritonPrefillMetadata:
    """Triton NVFP4 prefill 步级元数据，各层共享。"""

    # 每请求的请求池编号，反量化时查对应的物理槽位。
    b_req_idx: torch.Tensor
    # 查询在合并输入中的起始行位置。
    b_q_start_loc: torch.Tensor
    # 各请求原始 KV 长度，含当前块的 token。
    b_seq_len: torch.Tensor
    # 每请求已缓存的历史长度，用于计算因果位置。
    b_ready_cache_len: torch.Tensor
    # 请求编号和逻辑位置到 KV 物理槽位的映射表。
    req_to_token_indexs: torch.Tensor
    # 各层共享的预填充分块和归并计划。
    plan: "NVFP4PrefillPlan"


class NVFP4TritonPrefillBackend(PrefillAttentionBackend[NVFP4AttConfig, NVFP4TritonPrefillMetadata, GQAAttInputs]):
    """直接继承 PrefillAttentionBackend 的 Triton NVFP4 prefill 实现。"""

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: NVFP4AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        require_nvfp4_device()
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        from lightllm.common.attention.backend.kernels.gqa.nvfp4.prefill import (
            context_attention_nvfp4,
            plan_nvfp4_prefill,
        )

        self._plan_prefill = plan_nvfp4_prefill
        self._prefill = context_attention_nvfp4

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NVFP4TritonPrefillMetadata:
        config = self.att_config
        plan = self._plan_prefill(
            batch=infer_state.b_req_idx.numel(),
            heads=config.num_heads,
            dim=config.head_dim,
            max_q_len=infer_state.max_q_seq_len,
            max_kv_len=infer_state.max_kv_seq_len,
            sliding_window=config.sliding_window,
        )
        return NVFP4TritonPrefillMetadata(
            b_req_idx=infer_state.b_req_idx,
            b_q_start_loc=infer_state.b_q_start_loc,
            b_seq_len=infer_state.b_seq_len,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            plan=plan,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NVFP4TritonPrefillMetadata,
        att_inputs: GQAAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ) -> torch.Tensor:
        self._prefill(
            q=att_inputs.q,
            k=att_inputs.k_cache,
            v=att_inputs.v_cache,
            out=out,
            req=att_metadata.b_req_idx,
            starts=att_metadata.b_q_start_loc,
            lengths=att_metadata.b_seq_len,
            ready=att_metadata.b_ready_cache_len,
            table=att_metadata.req_to_token_indexs,
            plan=att_metadata.plan,
            alloc_func=alloc_func,
            causal=self.att_config.causal,
            sliding_window=self.att_config.sliding_window,
        )
        return out
