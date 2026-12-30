"""Triton NVFP4 GQA decode：在 tile 内逐块反量化，支持滑窗、CUDA Graph 与 MTP 共享组。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, DecodeAttentionBackend
from . import NVFP4AttConfig
from ..gqa_noquant import GQAAttInputs
from .utils import require_nvfp4_device

if TYPE_CHECKING:
    from lightllm.common.attention.backend.kernels.gqa.nvfp4.decode import NVFP4DecodePlan
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NVFP4TritonDecodeMetadata:
    """Triton NVFP4 decode 步级元数据，各层共享。"""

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


class NVFP4TritonDecodeBackend(DecodeAttentionBackend[NVFP4AttConfig, NVFP4TritonDecodeMetadata, GQAAttInputs]):
    """直接继承 DecodeAttentionBackend 的 Triton NVFP4 decode 实现。"""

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
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len
        self.max_decode_rows_per_request = build_info.max_decode_rows_per_request

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NVFP4TritonDecodeMetadata:
        from lightllm.common.attention.backend.kernels.gqa.nvfp4.decode import plan_nvfp4_decode
        from lightllm.common.types import GraphMode

        if infer_state.graph_mode is not GraphMode.EAGER:
            kv_seq_len_bound = self.graph_max_kv_seq_len
            assert (
                kv_seq_len_bound is not None
            ), f"a {infer_state.graph_mode.value} step needs the CUDA graph kv length capacity"
        else:
            kv_seq_len_bound = infer_state.max_kv_seq_len

        block = self.max_decode_rows_per_request
        markers = None
        if block > 1:
            from lightllm.common.basemodel.triton_kernel.mtp_utils import build_mtp_shared_group_markers

            markers = build_mtp_shared_group_markers(
                b_req_idx=infer_state.b_req_idx,
                hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID,
            )

        visible_lengths = None
        if not self.att_config.causal and block > 1:
            visible_lengths = infer_state.b_seq_len.view(-1, block).amax(1).repeat_interleave(block)

        return NVFP4TritonDecodeMetadata(
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            b_seq_len=infer_state.b_seq_len,
            plan=plan_nvfp4_decode(
                batch=infer_state.b_req_idx.numel(),
                group=self.att_config.num_heads // self.att_config.num_kv_heads,
                max_kv_len=kv_seq_len_bound,
                max_group_size=block,
                sliding_window=self.att_config.sliding_window,
            ),
            b_mark_shared_group=markers,
            visible_lengths=visible_lengths,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NVFP4TritonDecodeMetadata,
        att_inputs: GQAAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ) -> torch.Tensor:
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

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls,
        role: str,
        att_config: NVFP4AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        if not att_config.causal and build_info.dynamic_verify:
            raise NotImplementedError("NVFP4 noncausal decode requires fixed-size query blocks")
