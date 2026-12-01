"""KDA replay. Prefill and decode inherit the native Triton classes and replace forward."""

from __future__ import annotations

from typing import Optional

import torch

from lightllm.common.attention.backend import TensorAllocator
from lightllm.common.attention.backends.gdn.native.triton import RecurrentDecodeMetadata
from .. import KDAAttInputs
from ..native.triton import KDAPrefillBackend, KDAPrefillMetadata, TritonKDADecodeBackend
from ..utils import _conv_update, _prefill


class ReplayKDAPrefillBackend(KDAPrefillBackend):
    """Prefill over replay state, which keeps raw q/k: the fused conv runs only for FlashKDA with width 4."""

    name = "replay_kda_prefill"
    phase = "prefill"
    use_ssm_replay = True

    def forward(
        self,
        att_metadata: KDAPrefillMetadata,
        att_inputs: KDAAttInputs,
        *,
        out: Optional[torch.Tensor],
        alloc_func: TensorAllocator = torch.empty,
    ) -> torch.Tensor:
        """Like native prefill, but replay state keeps the raw q/k, so they are not L2-normalized."""
        config = self.att_config
        # Prefill uses only the kernel window; speculative columns follow it.
        conv_states = att_inputs.conv_states[..., : config.conv_kernel_size - 1]
        if att_metadata.flash_kda_fwd is not None and config.conv_kernel_size == 4:
            from lightllm.common.attention.kernels.kda.causal_conv1d_qkv import causal_conv1d_qkv

            q, k, v = causal_conv1d_qkv(
                att_inputs.mixed_qkv,
                att_inputs.conv_weight,
                conv_states,
                att_metadata.conv_cu_seqlens,
                att_metadata.conv_idx,
                att_metadata.b_ready_cache_len,
                att_metadata.max_q_seq_len,
                use_qk_l2norm=False,
            )
        else:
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
        return _prefill(config, att_metadata, att_inputs, q, k, v, qk_normalized=False, out=out)


class ReplayKDADecodeBackend(TritonKDADecodeBackend):
    name = "replay_kda_decode"
    phase = "decode"
    use_ssm_replay = True

    def forward(
        self,
        att_metadata: RecurrentDecodeMetadata,
        att_inputs: KDAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func: TensorAllocator = torch.empty,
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
