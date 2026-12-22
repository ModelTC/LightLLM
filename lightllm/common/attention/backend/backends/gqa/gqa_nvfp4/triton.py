"""Tile-local NVFP4 dequantization for GQA prefill and decode."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, PrefillAttentionBackend
from . import NVFP4AttConfig, NVFP4DeviceBackend
from ..gqa_noquant import GQAAttInputs
from ..gqa_noquant.triton_decode import TritonGQADecodeBackend

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from lightllm.common.attention.backend.kernels.gqa.nvfp4.prefill import NVFP4PrefillPlan
    from lightllm.common.attention.backend.kernels.gqa.nvfp4.decode import NVFP4DecodePlan


@dataclass(frozen=True)
class NVFP4TritonPrefillMetadata:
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


class NVFP4TritonPrefillBackend(NVFP4DeviceBackend, PrefillAttentionBackend):
    def __init__(self, role: str, microbatch_index: int, att_config: NVFP4AttConfig, build_info: AttentionBuildInfo):
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
        from lightllm.common.attention.backend.kernels.gqa.nvfp4.prefill import (
            context_attention_nvfp4,
            plan_nvfp4_prefill,
        )

        self._plan_prefill = plan_nvfp4_prefill
        self._prefill = context_attention_nvfp4

    def create_att_metadata(self, infer_state: "InferStateInfo"):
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
        infer_state: "InferStateInfo",
        att_metadata: NVFP4TritonPrefillMetadata,
        att_inputs: GQAAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ):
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


@dataclass(frozen=True)
class NVFP4DecodeMetadata:
    # 请求编号到已写入物理槽的映射，在各层解码时只读。
    req_to_token_indexs: torch.Tensor
    # 每行的请求编号，MTP 同一请求占连续多行。
    b_req_idx: torch.Tensor
    # 含当前 token 的各行原始序列长度，定位窗口中心。
    b_seq_len: torch.Tensor
    # eager 的实际最大长度或图捕获容量，供分片规划。
    plan: "NVFP4DecodePlan"
    # MTP 共享组的尾行记录组大小，普通单行请求无需此标记。
    b_mark_shared_group: torch.Tensor | None
    # 解码每行可见的 KV 长度。非因果 MTP 组共享上界，图回放时按步刷新。
    visible_lengths: torch.Tensor | None = None


class NVFP4TritonDecodeBackend(NVFP4DeviceBackend, TritonGQADecodeBackend):
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: NVFP4AttConfig, build_info: AttentionBuildInfo):
        if not att_config.causal and build_info.dynamic_verify:
            raise NotImplementedError("NVFP4 noncausal decode requires fixed-size query blocks")

    def create_att_metadata(self, infer_state: "InferStateInfo"):
        from lightllm.common.attention.backend.kernels.gqa.nvfp4.decode import plan_nvfp4_decode

        metadata = super().create_att_metadata(infer_state=infer_state)
        visible_lengths = None
        block = self.max_decode_rows_per_request
        if not self.att_config.causal and block > 1:
            visible_lengths = metadata.b_seq_len.view(-1, block).amax(1).repeat_interleave(block)
        return NVFP4DecodeMetadata(
            req_to_token_indexs=metadata.req_to_token_indexs,
            b_req_idx=metadata.b_req_idx,
            b_seq_len=metadata.b_seq_len,
            plan=plan_nvfp4_decode(
                batch=metadata.b_req_idx.numel(),
                group=self.att_config.num_heads // self.att_config.num_kv_heads,
                max_kv_len=metadata.kv_seq_len_bound,
                max_group_size=block,
                sliding_window=self.att_config.sliding_window,
            ),
            b_mark_shared_group=metadata.b_mark_shared_group,
            visible_lengths=visible_lengths,
        )

    def forward(
        self,
        infer_state: "InferStateInfo",
        att_metadata: NVFP4DecodeMetadata,
        att_inputs: GQAAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ):
        from lightllm.common.attention.backend.kernels.gqa.nvfp4.decode import decode_attention_nvfp4

        return decode_attention_nvfp4(
            q=att_inputs.q,
            k=att_inputs.k_cache,
            v=att_inputs.v_cache,
            table=att_metadata.req_to_token_indexs,
            req=att_metadata.b_req_idx,
            visible=att_metadata.b_seq_len if att_metadata.visible_lengths is None else att_metadata.visible_lengths,
            original_lengths=att_metadata.b_seq_len,
            plan=att_metadata.plan,
            markers=att_metadata.b_mark_shared_group,
            sliding_window=self.att_config.sliding_window,
            alloc_func=alloc_func,
            out=out,
        )
