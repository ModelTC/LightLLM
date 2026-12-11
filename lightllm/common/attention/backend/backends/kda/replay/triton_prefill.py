"""KDA replay Triton prefill。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend.backend import PrefillAttentionBackend
from .. import KDAAttConfig, KDAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class ReplayKDAPrefillMetadata:
    """打包后的 prefill。请求 i 的 token 从 b1_cu_q_seq_len[i] 开始。每个请求一个 SSM 槽。"""

    # 请求 i 的 conv 状态槽，取请求编号。
    b_conv_buffer_idx: torch.Tensor
    # 请求 i 的 SSM 状态槽。
    b_ssm_buffer_idx: torch.Tensor
    # query 的 int32 累积起点，形状 [batch + 1]。conv 和 attention 共用。
    b1_cu_q_seq_len: torch.Tensor
    # 请求 i 在这一步之前已经有的 token 数。
    b_ready_cache_len: torch.Tensor
    # 这一步最长的 query。
    max_q_seq_len: int


class ReplayKDAPrefillBackend(PrefillAttentionBackend[KDAAttConfig, ReplayKDAPrefillMetadata, KDAAttInputs]):
    """Prefill over replay state. q and k stay raw; the Triton chunk kernel normalizes them."""

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> ReplayKDAPrefillMetadata:
        """replay 状态每个请求一个 SSM 槽。"""
        req = infer_state.b_req_idx
        # A native conv update with zero input can read from an adjacent
        # sequence. Skip only that convolution, retaining the request's SSM.
        bounds = infer_state.b1_cu_q_seq_len
        return ReplayKDAPrefillMetadata(
            b_conv_buffer_idx=req.masked_fill(bounds[1:] == bounds[:-1], -1),
            b_ssm_buffer_idx=req,
            b1_cu_q_seq_len=infer_state.b1_cu_q_seq_len,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            max_q_seq_len=infer_state.max_q_seq_len,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: ReplayKDAPrefillMetadata,
        att_inputs: KDAAttInputs,
        out: Optional[torch.Tensor],
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Like native prefill, but replay state keeps the raw q/k, so they are not L2-normalized."""
        config = self.att_config
        # Prefill uses only the kernel window; speculative columns follow it.
        conv_states = att_inputs.conv_states[..., : config.conv_kernel_size - 1]
        from lightllm.common.attention.backend.kernels.gdn.causal_conv1d import causal_conv1d_fn

        mixed_qkv = causal_conv1d_fn(
            att_inputs.mixed_qkv.transpose(0, 1),
            att_inputs.conv_weight,
            bias=None,
            query_start_loc=att_metadata.b1_cu_q_seq_len,
            cache_indices=att_metadata.b_conv_buffer_idx,
            has_initial_state=att_metadata.b_ready_cache_len > 0,
            conv_states=conv_states,
            activation="silu",
        ).transpose(0, 1)
        q, k, v = (
            x.view(1, -1, config.num_heads, config.head_dim)
            for x in mixed_qkv.split(config.num_heads * config.head_dim, -1)
        )
        from lightllm.common.attention.backend.kernels.kda.kda_prefill import triton_kda_prefill

        result = triton_kda_prefill(
            q=q,
            k=k,
            v=v,
            raw_g=att_inputs.raw_gate.view(1, -1, config.num_heads, config.head_dim),
            raw_beta=att_inputs.raw_beta.view(1, -1, config.num_heads),
            A_log=att_inputs.A_log,
            g_bias=att_inputs.dt_bias,
            ssm_states=att_inputs.ssm_states,
            state_indices=att_metadata.b_ssm_buffer_idx,
            qk_normalized=False,
            cu_seqlens=att_metadata.b1_cu_q_seq_len,
            lower_bound=config.gate_lower_bound,
            out=None if out is None else out.view(v.shape),
        )
        return result.squeeze(0) if out is None else out
