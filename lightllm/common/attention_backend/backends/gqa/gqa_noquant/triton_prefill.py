"""Triton GQA prefill。KV cache 按模型 dtype 存。普通、ALiBi、双向 image span 各走自己的 kernel。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention_backend.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from . import GQAAttConfig, GQAAttInputs
from .utils import check_triton_gqa_config, check_triton_gqa_inputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class TritonGQAPrefillMetadata:
    """打包后的 prefill。请求 i 的 query 从 b_q_start_loc[i] 开始。"""

    # 请求编号。
    b_req_idx: torch.Tensor
    # 请求 i 的 query 起点。
    b_q_start_loc: torch.Tensor
    # 请求 i 的 kv 长度，含当前 token。
    b_seq_len: torch.Tensor
    # 请求 i 在这一步之前已经在 cache 里的 token 数。
    b_ready_cache_len: torch.Tensor
    # 这一步最长的 query。
    max_q_seq_len: int
    # 请求到 cache 槽的映射。
    req_to_token_indexs: torch.Tensor
    # 每个 query token 的 image span 右端，不含该位置。只有双向 image span 的层会读。Gemma4 和 Neo 会填，其他模型留空。
    b_image_token_end: Optional[torch.Tensor]
    # 滑窗时每个 span 的起点，用来把窗外的 span key 留住。没有滑窗时为空。
    b_image_token_start: Optional[torch.Tensor]


class TritonGQAPrefillBackend(PrefillAttentionBackend[GQAAttConfig, TritonGQAPrefillMetadata, GQAAttInputs]):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> TritonGQAPrefillMetadata:
        return TritonGQAPrefillMetadata(
            b_req_idx=infer_state.b_req_idx,
            b_q_start_loc=infer_state.b_q_start_loc,
            b_seq_len=infer_state.b_seq_len,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            max_q_seq_len=infer_state.max_q_seq_len,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_image_token_end=getattr(infer_state, "b_image_token_end", None),
            b_image_token_start=getattr(infer_state, "b_image_token_start", None),
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: TritonGQAPrefillMetadata,
        att_inputs: GQAAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入并返回 out，形状、dtype 和设备与 q 相同。

        q、K、V、out 是同一块 CUDA 设备上的 FP16 或 BF16。head 维 stride 为 1，
        token 和 head 的 stride 互不重叠，可以带 padding。K、V 可以是同一块存储上切开的两段。
        不支持任意 stride。调用方要把 q.device 设成当前 CUDA 设备。
        out 不能和 att_inputs、att_metadata 的张量别名。prefill 不用 scratch，不调用 alloc_func。
        """
        config = self.att_config
        check_triton_gqa_inputs(att_config=config, att_inputs=att_inputs)
        q, k, v = att_inputs.q, att_inputs.k_cache, att_inputs.v_cache

        if config.bidirectional_image_spans:
            assert att_metadata.b_image_token_end is not None, "bidirectional image spans need b_image_token_end"
            args = (
                q,
                k,
                v,
                out,
                att_metadata.b_req_idx,
                att_metadata.b_q_start_loc,
                att_metadata.b_seq_len,
                att_metadata.b_ready_cache_len,
                att_metadata.max_q_seq_len,
                att_metadata.req_to_token_indexs,
                att_metadata.b_image_token_end,
            )
            if config.sliding_window == (-1, -1):
                from lightllm.common.attention_backend.kernels.gqa.bf16.prefill.context_attention_fwd_neo import (
                    context_attention_fwd_neo,
                )

                context_attention_fwd_neo(*args)
            else:
                from lightllm.common.attention_backend.kernels.gqa.bf16.prefill.context_attention_fwd_gemma4_mm import (
                    context_attention_fwd_gemma4_mm,
                )

                # span 可能伸到滑窗外面，所以 kernel 还要每个 span 的起点。
                assert att_metadata.b_image_token_start is not None, "windowed image spans need b_image_token_start"
                context_attention_fwd_gemma4_mm(
                    *args,
                    att_metadata.b_image_token_start,
                    sliding_window=config.sliding_window,
                )
        elif config.has_alibi:
            from lightllm.common.attention_backend.kernels.gqa.alibi.context_flashattention_nopad import (
                context_attention_fwd as alibi_context_attention_fwd,
            )

            alibi_context_attention_fwd(
                q,
                k,
                v,
                out,
                att_metadata.b_req_idx,
                att_inputs.alibi_slopes,
                att_metadata.b_q_start_loc,
                att_metadata.b_seq_len,
                att_metadata.b_ready_cache_len,
                att_metadata.max_q_seq_len,
                att_metadata.req_to_token_indexs,
            )
        else:
            from lightllm.common.attention_backend.kernels.gqa.bf16.prefill.context_flashattention_nopad import (
                context_attention_fwd,
            )

            context_attention_fwd(
                q=q,
                k=k,
                v=v,
                o=out,
                b_req_idx=att_metadata.b_req_idx,
                b_start_loc=att_metadata.b_q_start_loc,
                b_seq_len=att_metadata.b_seq_len,
                b_prompt_cache_len=att_metadata.b_ready_cache_len,
                max_input_len=att_metadata.max_q_seq_len,
                req_to_token_indexs=att_metadata.req_to_token_indexs,
                sliding_window=config.sliding_window,
            )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        """头维度支持 16、32、64、128、256、512，softmax_scale 为 1/sqrt(head_dim)。"""
        check_triton_gqa_config(att_config=att_config)
