"""KDA native Triton prefill。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import PrefillAttentionBackend
from .. import KDAAttConfig, KDAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class KDAPrefillMetadata:
    """打包后的 prefill。请求 i 的 token 从 attn_cu_seqlens[i] 开始。"""

    # 请求 i 的 conv 状态槽，取请求编号。
    conv_idx: torch.Tensor
    # 请求 i 的 SSM 状态槽。按投机行数展开后取第一槽。
    ssm_idx: torch.Tensor
    # conv 用的 int32 累积起点。
    conv_cu_seqlens: torch.Tensor
    # attention 用的 int32 累积起点。
    attn_cu_seqlens: torch.Tensor
    # 请求 i 在这一步之前已经有的 token 数。
    b_ready_cache_len: torch.Tensor
    # 这一步最长的 query。
    max_q_seq_len: int


class KDAPrefillBackend(PrefillAttentionBackend[KDAAttConfig, KDAPrefillMetadata, KDAAttInputs]):
    """Prefill over native state. The fused conv L2-normalizes q and k, then the Triton chunk kernel runs."""

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> KDAPrefillMetadata:
        """native prefill。每个请求占 state_draft_capacity + 1 个连续 SSM 槽。"""
        req = infer_state.b_req_idx
        slots_per_request = self.att_config.state_draft_capacity + 1
        return KDAPrefillMetadata(
            conv_idx=req,
            ssm_idx=req * slots_per_request,
            conv_cu_seqlens=infer_state.b1_cu_q_seq_len,
            attn_cu_seqlens=infer_state.b1_cu_q_seq_len,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            max_q_seq_len=infer_state.max_q_seq_len,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: KDAPrefillMetadata,
        att_inputs: KDAAttInputs,
        *,
        out: Optional[torch.Tensor],
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Return the chunk output, writing it into out when given; update the conv and SSM states in place."""
        from lightllm.common.attention.kernels.kda.causal_conv1d_qkv import (
            causal_conv1d_qkv,
        )

        config = self.att_config
        q, k, v = causal_conv1d_qkv(
            att_inputs.mixed_qkv,
            att_inputs.conv_weight,
            # Prefill uses only the kernel window; speculative columns follow it.
            att_inputs.conv_states[..., : config.conv_kernel_size - 1],
            att_metadata.conv_cu_seqlens,
            att_metadata.conv_idx,
            att_metadata.b_ready_cache_len,
            att_metadata.max_q_seq_len,
            use_qk_l2norm=True,
        )
        from lightllm.common.attention.kernels.kda.kda_prefill import triton_kda_prefill

        result = triton_kda_prefill(
            q=q,
            k=k,
            v=v,
            raw_g=att_inputs.raw_gate.view(1, -1, config.num_heads, config.head_dim),
            raw_beta=att_inputs.raw_beta.view(1, -1, config.num_heads),
            A_log=att_inputs.A_log,
            g_bias=att_inputs.dt_bias,
            ssm_states=att_inputs.ssm_states,
            state_indices=att_metadata.ssm_idx,
            qk_normalized=True,
            cu_seqlens=att_metadata.attn_cu_seqlens,
            lower_bound=config.gate_lower_bound,
            out=None if out is None else out.view(v.shape),
        )
        return result.squeeze(0) if out is None else out
