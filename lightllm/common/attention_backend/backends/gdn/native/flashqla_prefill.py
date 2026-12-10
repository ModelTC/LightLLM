"""GDN native FlashQLA prefill。decode 走 Triton。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention_backend.backend import AttentionBuildInfo, PrefillAttentionBackend
from .. import GDNAttConfig, GDNAttInputs
from ..utils import split_qkv

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FlashQLAGDNPrefillMetadata:
    """打包后的 prefill。请求 i 的 token 从 cu_seqlens[i] 开始。"""

    # 请求 i 的 conv 状态槽，取请求编号。
    b_conv_buffer_idx: torch.Tensor
    # 请求 i 的 SSM 状态槽。按投机行数展开后取第一槽。
    b_ssm_buffer_idx: torch.Tensor
    # 各请求 query token 的 int32 累积起点。
    b1_cu_q_seq_len: torch.Tensor
    # 请求 i 是否带着更早的 token。为真时 conv 从已有状态接着算。
    has_initial_state: torch.Tensor


class FlashQLAGDNPrefillBackend(PrefillAttentionBackend[GDNAttConfig, FlashQLAGDNPrefillMetadata, GDNAttInputs]):
    """Native prefill。每个请求占连续 SSM 槽，计算走 FlashQLA。"""

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashQLAGDNPrefillMetadata:
        """native 状态：每个请求占 state_draft_capacity + 1 个连续 SSM 槽。"""
        req = infer_state.b_req_idx
        slots_per_request = self.att_config.state_draft_capacity + 1
        return FlashQLAGDNPrefillMetadata(
            b_conv_buffer_idx=req,
            b_ssm_buffer_idx=req * slots_per_request,
            b1_cu_q_seq_len=infer_state.b1_cu_q_seq_len,
            has_initial_state=infer_state.b_ready_cache_len > 0,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FlashQLAGDNPrefillMetadata,
        att_inputs: GDNAttInputs,
        out: Optional[torch.Tensor],
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """返回 FlashQLA chunk kernel 的输出。传入 out 时拷进去。conv 和 SSM 状态原地更新。"""
        from flash_qla import chunk_gated_delta_rule
        from lightllm.common.attention_backend.kernels.gdn.causal_conv1d import causal_conv1d_fn
        from lightllm.common.attention_backend.kernels.gdn.fused_gdn_gating import (
            fused_gdn_gating,
        )

        config = self.att_config
        g, beta = fused_gdn_gating(att_inputs.A_log, att_inputs.a, att_inputs.b, att_inputs.dt_bias)
        conv_states = att_inputs.conv_states
        if config.state_draft_capacity > 0:
            conv_states = conv_states[:, :, : -config.state_draft_capacity]
        mixed_qkv = causal_conv1d_fn(
            att_inputs.mixed_qkv.transpose(0, 1),
            att_inputs.conv_weight,
            bias=att_inputs.conv_bias,
            query_start_loc=att_metadata.b1_cu_q_seq_len,
            cache_indices=att_metadata.b_conv_buffer_idx,
            has_initial_state=att_metadata.has_initial_state,
            conv_states=conv_states,
            activation=config.activation,
        ).transpose(0, 1)
        query, key, value = split_qkv(att_config=config, mixed_qkv=mixed_qkv)
        tokens = query.shape[0]
        ssm_states = att_inputs.ssm_states
        core, last_state = chunk_gated_delta_rule(
            q=query.view(1, tokens, config.num_k_heads, config.k_head_dim),
            k=key.view(1, tokens, config.num_k_heads, config.k_head_dim),
            v=value.view(1, tokens, config.num_v_heads, config.v_head_dim),
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=ssm_states[att_metadata.b_ssm_buffer_idx],
            output_final_state=True,
            cu_seqlens=att_metadata.b1_cu_q_seq_len,
            use_qk_l2norm_in_kernel=True,
        )
        # chunk kernel 在 float32 上累加，写回时要转成 SSM 状态自己的 dtype。
        ssm_states[att_metadata.b_ssm_buffer_idx] = last_state.to(dtype=ssm_states.dtype, copy=False)
        output = core.view(tokens, config.num_v_heads, config.v_head_dim)
        if out is None:
            return output
        out.copy_(output)
        return out

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: GDNAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one short sequence through FlashQLA and compare it with the vendored chunk kernel."""
        from flash_qla import chunk_gated_delta_rule as flashqla_chunk_gated_delta_rule

        from lightllm.common.attention_backend.kernels.gdn.third_party_fla.ops.chunk import (
            chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
        )

        tokens = 4
        q = torch.randn(1, tokens, att_config.num_k_heads, att_config.k_head_dim, dtype=att_config.dtype, device="cuda")
        k = torch.randn_like(q)
        v = torch.randn(1, tokens, att_config.num_v_heads, att_config.v_head_dim, dtype=att_config.dtype, device="cuda")
        g = -torch.rand(1, tokens, att_config.num_v_heads, dtype=torch.float32, device="cuda")
        beta = torch.rand(1, tokens, att_config.num_v_heads, dtype=torch.float32, device="cuda")
        initial_state = torch.randn(
            1,
            att_config.num_v_heads,
            att_config.k_head_dim,
            att_config.v_head_dim,
            dtype=torch.float32,
            device="cuda",
        )
        b1_cu_q_seq_len = torch.tensor(data=[0, tokens], dtype=torch.int32, device="cuda")
        expected_out, expected_state = fla_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=b1_cu_q_seq_len,
            use_qk_l2norm_in_kernel=True,
        )
        out, final_state = flashqla_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=b1_cu_q_seq_len,
            use_qk_l2norm_in_kernel=True,
        )
        torch.cuda.synchronize()
        for name, actual, expected in (
            ("output", out, expected_out),
            ("final state", final_state, expected_state),
        ):
            if not torch.allclose(actual, expected, rtol=1e-2, atol=1e-2):
                diff = (actual - expected).abs().max().item()
                raise RuntimeError(f"{cls.__name__} runtime check {name} mismatch: max diff {diff:.6f}")
