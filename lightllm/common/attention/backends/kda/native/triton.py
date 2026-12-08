"""KDA Triton prefill and decode over native state.

Replay subclasses live in replay/triton.py. FlashKDA prefill is a separate implementation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.common.attention.backends.gdn.native.triton_decode import NativeDecodeMetadata
from .. import KDAAttConfig, KDAAttInputs
from ..utils import (
    KDAPrefillMetadata,
    _conv_update,
    build_kda_prefill_metadata,
    run_triton_prefill,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


class KDAPrefillBackend(PrefillAttentionBackend[KDAAttConfig, KDAPrefillMetadata, KDAAttInputs]):
    """Prefill over native state. The fused conv L2-normalizes q and k, then the Triton chunk kernel runs."""

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> KDAPrefillMetadata:
        return build_kda_prefill_metadata(
            att_config=self.att_config,
            infer_state=infer_state,
            attn_cu_seqlens=infer_state.b1_cu_q_seq_len,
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
        return run_triton_prefill(
            att_config=config,
            att_metadata=att_metadata,
            att_inputs=att_inputs,
            q=q,
            k=k,
            v=v,
            qk_normalized=True,
            out=out,
        )


class TritonKDADecodeBackend(DecodeAttentionBackend[KDAAttConfig, NativeDecodeMetadata, KDAAttInputs]):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: KDAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.max_decode_rows_per_request = build_info.max_decode_rows_per_request
        self.dynamic_verify = build_info.dynamic_verify

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NativeDecodeMetadata:
        """native decode：每个请求占 max_draft_tokens + 1 个连续 SSM 槽。"""
        from lightllm.common.attention.kernels.gdn.mtp_state_params import (
            build_dynamic_mtp_linear_att_state_params,
        )

        req, rows = infer_state.b_req_idx, self.max_decode_rows_per_request
        if rows == 1:
            return NativeDecodeMetadata(
                conv_idx=req,
                ssm_idx=req,
                cu_seqlens=None,
                num_accepted_tokens=None,
                max_draft_tokens=0,
            )

        # 接受下标由该角色的 recurrent state 持有，每步原地更新。
        indexes = [
            state.mtp_state_index
            for state in infer_state.att_state_manager.get_bounded_attention_states(self.role)
            if getattr(state, "mtp_state_index", None) is not None
            and state.get_state_type().startswith(("gdn", "kda"))
        ]
        assert len(indexes) == 1, "speculative recurrent decode needs this role's mtp_state_index"
        accepted_index = indexes[0]
        if self.dynamic_verify:
            cu, conv_idx, accepted = build_dynamic_mtp_linear_att_state_params(
                b_req_idx=req,
                b_mtp_index=infer_state.b_mtp_index,
                req_to_mtp_state_index=accepted_index,
                hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID,
            )
        else:
            assert infer_state.batch_size % rows == 0, (
                "KDA fixed-layout decode requires batch_size to be divisible by max_draft_tokens + 1, "
                f"got batch_size={infer_state.batch_size}, max_draft_tokens={rows - 1}."
            )
            cu = torch.arange(0, infer_state.batch_size + 1, rows, dtype=torch.int32, device=req.device)
            conv_idx = req.view(-1, rows)[:, 0].contiguous()
            accepted = accepted_index[conv_idx] + 1
        offsets = torch.arange(rows, device=req.device, dtype=req.dtype).view(1, rows)
        ssm_idx = (conv_idx * rows).view(-1, 1) + offsets
        return NativeDecodeMetadata(
            conv_idx=conv_idx,
            ssm_idx=ssm_idx,
            cu_seqlens=cu,
            num_accepted_tokens=accepted,
            max_draft_tokens=rows - 1,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NativeDecodeMetadata,
        att_inputs: KDAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [rows, num_heads, head_dim]; update the conv and SSM states in place."""
        from lightllm.common.attention.kernels.gdn.third_party_fla.ops.kda_decode import (
            fused_recurrent_kda,
        )

        config = self.att_config
        hidden = config.num_heads * config.head_dim
        q, k, v = _conv_update(att_inputs, att_metadata).split(hidden, dim=-1)
        shape = (1, -1) if att_metadata.max_draft_tokens > 0 else (-1, 1)
        fused_recurrent_kda(
            q=q.view(*shape, config.num_heads, config.head_dim),
            k=k.view(*shape, config.num_heads, config.head_dim),
            v=v.view(*shape, config.num_heads, config.head_dim),
            raw_gate=att_inputs.raw_gate.view(*shape, hidden),
            raw_beta=att_inputs.raw_beta.view(*shape, config.num_heads),
            a_log=att_inputs.A_log,
            gate_bias=att_inputs.dt_bias,
            initial_state=att_inputs.ssm_states,
            lower_bound=config.gate_lower_bound,
            inplace_final_state=True,
            ssm_state_indices=att_metadata.ssm_idx,
            cu_seqlens=att_metadata.cu_seqlens,
            num_accepted_tokens=att_metadata.num_accepted_tokens,
            out=out.view(*shape, config.num_heads, config.head_dim),
        )
        return out
