"""KDA Triton prefill and decode over native state.

Replay subclasses live in replay/triton.py. FlashKDA prefill is a separate implementation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import AttentionBackend, TensorAllocator
from lightllm.common.attention.backends.gdn.native.triton import (
    RecurrentDecodeMetadata,
    build_recurrent_decode_metadata,
)
from .. import KDAAttConfig, KDAAttInputs
from ..utils import KDAPrefillMetadata, _check_state, _conv_update, run_triton_prefill

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


class KDAPrefillBackend(AttentionBackend[KDAAttConfig, KDAPrefillMetadata, KDAAttInputs]):
    """Prefill over native state. The fused conv L2-normalizes q and k, then the Triton chunk kernel runs."""

    name = "kda_prefill"
    phase = "prefill"
    # Which state layout the backend runs over; see KDAAttConfig.use_ssm_replay.
    use_ssm_replay = False

    @classmethod
    def check_att_config_supported(cls, att_config: KDAAttConfig) -> None:
        _check_state(cls, att_config)

    @classmethod
    def metadata_config_key(cls, att_config: KDAAttConfig):
        return att_config.use_ssm_replay, att_config.state_draft_capacity

    def build_att_metadata(self, infer_state: InferStateInfo) -> KDAPrefillMetadata:
        config, req, cu = (
            self.att_config,
            infer_state.b_req_idx,
            infer_state.b1_cu_q_seq_len,
        )
        # Native state keeps a slot per speculative row; replay state keeps one per request.
        slots_per_request = 1 if config.use_ssm_replay else config.state_draft_capacity + 1
        return KDAPrefillMetadata(
            conv_idx=req,
            ssm_idx=req * slots_per_request,
            conv_cu_seqlens=cu,
            attn_cu_seqlens=cu,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            max_q_seq_len=infer_state.max_q_seq_len,
        )

    def forward(
        self,
        att_metadata: KDAPrefillMetadata,
        att_inputs: KDAAttInputs,
        *,
        out: Optional[torch.Tensor],
        alloc_func: TensorAllocator = torch.empty,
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


class TritonKDADecodeBackend(AttentionBackend[KDAAttConfig, RecurrentDecodeMetadata, KDAAttInputs]):
    name = "triton_kda_decode"
    phase = "decode"
    use_ssm_replay = False

    @classmethod
    def check_att_config_supported(cls, att_config: KDAAttConfig) -> None:
        _check_state(cls, att_config)

    @classmethod
    def metadata_config_key(cls, att_config: KDAAttConfig):
        return att_config.use_ssm_replay

    def build_att_metadata(self, infer_state: InferStateInfo) -> RecurrentDecodeMetadata:
        return build_recurrent_decode_metadata(self, infer_state)

    def forward(
        self,
        att_metadata: RecurrentDecodeMetadata,
        att_inputs: KDAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func: TensorAllocator = torch.empty,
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
