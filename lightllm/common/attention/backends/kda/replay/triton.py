"""KDA replay. Prefill and decode inherit the native Triton classes and replace forward."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

from typing import Optional

import torch

from lightllm.common.attention.backends.gdn.replay.triton_decode import ReplayDecodeMetadata
from .. import KDAAttInputs
from ..native.triton import (
    KDAPrefillBackend,
    KDAPrefillMetadata,
    TritonKDADecodeBackend,
)
from ..utils import _conv_update, run_triton_prefill


class ReplayKDAPrefillBackend(KDAPrefillBackend):
    """Prefill over replay state. q and k stay raw; the Triton chunk kernel normalizes them."""

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> KDAPrefillMetadata:
        """replay 状态每个请求一个 SSM 槽。"""
        req = infer_state.b_req_idx
        return KDAPrefillMetadata(
            conv_idx=req,
            ssm_idx=req,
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
        """Like native prefill, but replay state keeps the raw q/k, so they are not L2-normalized."""
        config = self.att_config
        # Prefill uses only the kernel window; speculative columns follow it.
        conv_states = att_inputs.conv_states[..., : config.conv_kernel_size - 1]
        from lightllm.common.attention.kernels.gdn.causal_conv1d import causal_conv1d_fn

        mixed_qkv = causal_conv1d_fn(
            att_inputs.mixed_qkv.transpose(0, 1),
            att_inputs.conv_weight,
            bias=None,
            query_start_loc=att_metadata.conv_cu_seqlens,
            cache_indices=att_metadata.conv_idx,
            has_initial_state=att_metadata.b_ready_cache_len > 0,
            conv_states=conv_states,
            activation="silu",
        ).transpose(0, 1)
        q, k, v = (
            x.view(1, -1, config.num_heads, config.head_dim)
            for x in mixed_qkv.split(config.num_heads * config.head_dim, -1)
        )
        return run_triton_prefill(
            att_config=config,
            att_metadata=att_metadata,
            att_inputs=att_inputs,
            q=q,
            k=k,
            v=v,
            qk_normalized=False,
            out=out,
        )


class ReplayKDADecodeBackend(TritonKDADecodeBackend):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> ReplayDecodeMetadata:
        """replay decode：每个请求一个 SSM 槽，并始终带上行偏移。"""
        from lightllm.common.attention.kernels.gdn.mtp_state_params import (
            build_dynamic_mtp_linear_att_state_params,
        )

        req, rows = infer_state.b_req_idx, self.max_decode_rows_per_request
        if rows == 1:
            return ReplayDecodeMetadata(
                conv_idx=req,
                ssm_idx=req,
                cu_seqlens=torch.arange(req.numel() + 1, dtype=torch.int32, device=req.device),
                num_accepted_tokens=None,
                max_draft_tokens=0,
            )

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
        return ReplayDecodeMetadata(
            conv_idx=conv_idx,
            ssm_idx=conv_idx,
            cu_seqlens=cu,
            num_accepted_tokens=accepted,
            max_draft_tokens=rows - 1,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: ReplayDecodeMetadata,
        att_inputs: KDAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [rows, num_heads, head_dim]; update the conv state and append history.

        Every model layer reads the cursors of the step's start; the last model layer's call advances them.
        """
        from lightllm.common.attention.kernels.kda.replay_kda import replay

        config = self.att_config
        hidden = config.num_heads * config.head_dim
        q, k, v = (
            x.view(-1, config.num_heads, config.head_dim)
            for x in _conv_update(att_inputs, att_metadata).split(hidden, -1)
        )
        state = att_inputs.replay_state
        layer = state.storage_layer(att_inputs.logical_layer_id)
        replay(
            state_ssm=state.ssm_state[layer],
            state_keys=state.keys[layer],
            state_deltas=state.deltas[layer],
            state_gates=state.gates[layer],
            state_raw_keys=state.raw_keys[layer],
            state_raw_values=state.raw_values[layer],
            state_betas=state.betas[layer],
            state_cursors=state.cursors,
            state_tile_sync_mark=state.tile_sync_mark,
            q=q,
            k=k,
            v=v,
            a=att_inputs.raw_gate.reshape(-1, hidden),
            b=att_inputs.raw_beta.reshape(-1, config.num_heads),
            a_log=att_inputs.A_log,
            bias=att_inputs.dt_bias,
            reqs=att_metadata.conv_idx,
            cu_seqlens=att_metadata.cu_seqlens,
            state_verify_width=state.verify_width,
            state_compute_mode=state.compute_mode,
            state_gate_lower_bound=state.gate_lower_bound,
            out=out.view(v.shape),
        )
        state.finish_decode_token(att_inputs.logical_layer_id, att_metadata.conv_idx, att_metadata.cu_seqlens)
        return out
