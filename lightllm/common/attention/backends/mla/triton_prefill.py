"""Triton MLA: prefill over expanded keys and values, decode over the latent cache with a split schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from . import (
    MLADecodeAttConfig,
    MLADecodeAttInputs,
    MLAPrefillAttConfig,
    MLAPrefillAttInputs,
    expand_mla_keys,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from lightllm.common.attention.kernels.mla.decode.gqa_flash_decoding import (
        MLADecodeSchedule,
    )


@dataclass(frozen=True)
class TritonMLAPrefillMetadata:
    """Packed prefill: request i's queries start at b_q_start_loc[i], its keys and values at
    b1_cu_kv_seq_len[i], and b_ready_cache_len[i] of its b_seq_len[i] keys were cached before the step.
    """

    b_q_start_loc: torch.Tensor
    b1_cu_kv_seq_len: torch.Tensor
    b_seq_len: torch.Tensor
    b_ready_cache_len: torch.Tensor
    max_q_seq_len: int


class TritonMLAPrefillBackend(
    PrefillAttentionBackend[MLAPrefillAttConfig, TritonMLAPrefillMetadata, MLAPrefillAttInputs]
):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> TritonMLAPrefillMetadata:
        return TritonMLAPrefillMetadata(
            b_q_start_loc=infer_state.b_q_start_loc,
            b1_cu_kv_seq_len=infer_state.b1_cu_kv_seq_len,
            b_seq_len=infer_state.b_seq_len,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            max_q_seq_len=infer_state.max_q_seq_len,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: TritonMLAPrefillMetadata,
        att_inputs: MLAPrefillAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Write causal attention to out [query_tokens, num_heads, v_head_dim] and return it.

        Operands share dtype/device and have unit last stride. out must be disjoint from att_inputs.
        """
        config, q = self.att_config, att_inputs.q
        nope_dim = config.qk_nope_head_dim
        assert q.shape[1:] == (
            config.num_heads,
            nope_dim + config.qk_rope_head_dim,
        ), "q does not match the att_config"
        assert q.dtype == config.dtype, "q does not match the att_config"

        if nope_dim + config.qk_rope_head_dim == 256:
            # 256-dim queries (GLM-4 MoE Lite: 192 nope + 64 rope) run the contiguous-KV GQA prefill
            # kernel over keys expanded per head.
            from lightllm.common.attention.kernels.gqa.bf16.prefill.context_flashattention_nopad import (
                context_attention_fwd_contiguous_kv,
            )

            context_attention_fwd_contiguous_kv(
                q,
                expand_mla_keys(att_inputs, alloc_func),
                att_inputs.v,
                out,
                att_metadata.b_q_start_loc,
                att_metadata.b1_cu_kv_seq_len,
                att_metadata.b_seq_len,
                att_metadata.max_q_seq_len,
                att_metadata.b_ready_cache_len,
                softmax_scale=config.softmax_scale,
            )
        else:
            from lightllm.common.attention.kernels.mla.prefill.context_flashattention_nopad_with_v import (
                context_attention_fwd_with_v,
            )

            context_attention_fwd_with_v(
                q_nope=q[:, :, :nope_dim],
                q_rope=q[:, :, nope_dim:],
                k_nope=att_inputs.k_nope,
                k_rope=att_inputs.k_rope,
                v=att_inputs.v,
                o=out,
                b_start_loc=att_metadata.b_q_start_loc,
                b_kv_start_loc=att_metadata.b1_cu_kv_seq_len,
                b_seq_len=att_metadata.b_seq_len,
                b_prompt_cache_len=att_metadata.b_ready_cache_len,
                max_input_len=att_metadata.max_q_seq_len,
                softmax_scale=config.softmax_scale,
            )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: MLAPrefillAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if not att_config.causal:
            raise NotImplementedError("Triton MLA prefill supports only causal attention")
