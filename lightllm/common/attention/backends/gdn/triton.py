"""GDN implementations: chunked Triton prefill (flashqla.py subclasses it) and decode over native or replay
recurrent state.

Replay decode appends rows to a per-layer history that the replay kernel reads from each request's
cursor, instead of updating SSM states every token. Prefill is the regular chunked prefill with one
SSM slot per request.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import AttentionBackend, TensorAllocator
from . import GDNAttConfig, GDNAttInputs, _split_qkv

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class GDNPrefillMetadata:
    """Packed prefill: request i's tokens start at cu_seqlens[i]; its conv state is slot conv_idx[i] and
    its SSM state slot ssm_idx[i]; has_initial_state[i] says whether it continues earlier tokens."""

    conv_idx: torch.Tensor
    ssm_idx: torch.Tensor
    cu_seqlens: torch.Tensor
    has_initial_state: torch.Tensor


@dataclass(frozen=True)
class RecurrentDecodeMetadata:
    """Decode rows grouped into requests.

    Without speculative decoding (max_draft_tokens 0) each row is a request with conv and SSM slots
    conv_idx/ssm_idx, and cu_seqlens is None for native state. With max_draft_tokens > 0, cu_seqlens gives
    each request's rows, conv_idx its conv slot, num_accepted_tokens how many of the previous step's
    drafts it accepted, and ssm_idx its SSM slots ([requests, max_draft_tokens + 1] for native state, which
    keeps one per draft; [requests] for replay state). Replay decode always has cu_seqlens.
    """

    conv_idx: torch.Tensor
    ssm_idx: torch.Tensor
    cu_seqlens: Optional[torch.Tensor]
    num_accepted_tokens: Optional[torch.Tensor]
    max_draft_tokens: int


def build_recurrent_decode_metadata(backend: AttentionBackend, infer_state: InferStateInfo) -> RecurrentDecodeMetadata:
    """Group decode rows into requests for a GDN or KDA decode backend (its AttConfig has use_ssm_replay).

    A CUDA graph step keeps derived tensors per (microbatch, batch size), rewritten in place.
    """
    from lightllm.common.attention.kernels.gdn.mtp_state_params import build_dynamic_mtp_linear_att_state_params

    replay = backend.att_config.use_ssm_replay
    req, rows = infer_state.b_req_idx, infer_state.max_decode_rows_per_request
    if rows == 1:
        # Each row is its own request; replay decode still reads per-request row offsets.
        cu = None
        if replay:
            cu = torch.arange(req.numel() + 1, dtype=torch.int32, device=req.device)
            cu = backend.update_graph_tensor(infer_state, "cu", cu)
        return RecurrentDecodeMetadata(
            conv_idx=req, ssm_idx=req, cu_seqlens=cu, num_accepted_tokens=None, max_draft_tokens=0
        )

    assert infer_state.req_to_mtp_state_index is not None, "speculative GDN decode needs req_to_mtp_state_index"
    if infer_state.is_dynamic_verify:
        cu, conv_idx, accepted = build_dynamic_mtp_linear_att_state_params(
            b_req_idx=req,
            b_mtp_index=infer_state.b_mtp_index,
            req_to_mtp_state_index=infer_state.req_to_mtp_state_index,
            hold_req_id=infer_state.pad_req_idx,
        )
    else:
        assert infer_state.batch_size % rows == 0, (
            "GDN fixed-layout decode requires batch_size to be divisible by max_draft_tokens + 1, "
            f"got batch_size={infer_state.batch_size}, max_draft_tokens={rows - 1}."
        )
        cu = torch.arange(0, infer_state.batch_size + 1, rows, dtype=torch.int32, device=req.device)
        conv_idx = req.view(-1, rows)[:, 0].contiguous()
        accepted = infer_state.req_to_mtp_state_index[conv_idx] + 1
    cu = backend.update_graph_tensor(infer_state, "cu", cu)
    conv_idx = backend.update_graph_tensor(infer_state, "conv_idx", conv_idx)
    accepted = backend.update_graph_tensor(infer_state, "accepted", accepted)

    if replay:
        ssm_idx = conv_idx
    else:
        # Each request owns rows consecutive recurrent-state slots.
        offsets = torch.arange(rows, device=req.device, dtype=req.dtype).view(1, rows)
        ssm_idx = backend.update_graph_tensor(infer_state, "ssm_idx", (conv_idx * rows).view(-1, 1) + offsets)
    return RecurrentDecodeMetadata(
        conv_idx=conv_idx, ssm_idx=ssm_idx, cu_seqlens=cu, num_accepted_tokens=accepted, max_draft_tokens=rows - 1
    )


def _update_conv_and_pack_decode_inputs(att_config: GDNAttConfig, att_inputs: GDNAttInputs, conv_idx: torch.Tensor):
    from lightllm.common.attention.kernels.gdn.gdn_decode_pack import conv_pack_gdn_decode_inputs

    # Fused conv update and q/k/v/gate packing, without materializing the post-conv qkv.
    return conv_pack_gdn_decode_inputs(
        att_inputs.mixed_qkv,
        att_inputs.a,
        att_inputs.b,
        att_inputs.conv_states,
        att_inputs.conv_weight,
        att_inputs.conv_bias,
        conv_idx,
        att_config.activation,
        att_config.conv_kernel_size,
        att_config.num_k_heads,
        att_config.k_head_dim,
        att_config.num_v_heads,
        att_config.v_head_dim,
    )


def _mtp_conv(att_config: GDNAttConfig, att_inputs: GDNAttInputs, att_metadata: RecurrentDecodeMetadata):
    from lightllm.common.attention.kernels.gdn.causal_conv1d_mtp import causal_conv1d_update

    return causal_conv1d_update(
        att_inputs.mixed_qkv,
        att_inputs.conv_states,
        att_inputs.conv_weight,
        mtp_step=att_metadata.max_draft_tokens,
        bias=att_inputs.conv_bias,
        activation=att_config.activation,
        conv_state_indices=att_metadata.conv_idx,
        num_accepted_tokens=att_metadata.num_accepted_tokens,
        query_start_loc=att_metadata.cu_seqlens,
    )


class TritonGDNPrefillBackend(AttentionBackend[GDNAttConfig, GDNPrefillMetadata, GDNAttInputs]):
    name = "triton_gdn_prefill"
    phase = "prefill"

    def __init__(self, att_config: GDNAttConfig) -> None:
        super().__init__(att_config)
        # Resolve the chunk kernel at model load so auto-selection can skip unavailable backends.
        try:
            self.chunk_gated_delta_rule = self.load_chunk_kernel()
        except Exception as e:
            raise NotImplementedError(f"{type(self).__name__} cannot load its chunk kernel: {e!r}") from e

    @staticmethod
    def load_chunk_kernel():
        from lightllm.common.attention.kernels.gdn.third_party_fla.ops.chunk import chunk_gated_delta_rule

        return chunk_gated_delta_rule

    @classmethod
    def metadata_config_key(cls, att_config: GDNAttConfig):
        return att_config.use_ssm_replay, att_config.state_draft_capacity

    def build_att_metadata(self, infer_state: InferStateInfo) -> GDNPrefillMetadata:
        req, config = infer_state.b_req_idx, self.att_config
        # Native state keeps a slot per speculative row; replay state keeps one per request.
        slots_per_request = 1 if config.use_ssm_replay else config.state_draft_capacity + 1
        return GDNPrefillMetadata(
            conv_idx=req,
            ssm_idx=req if slots_per_request == 1 else req * slots_per_request,
            cu_seqlens=infer_state.b1_cu_q_seq_len,
            has_initial_state=infer_state.b_ready_cache_len > 0,
        )

    def forward(
        self,
        att_metadata: GDNPrefillMetadata,
        att_inputs: GDNAttInputs,
        *,
        out: Optional[torch.Tensor],
        alloc_func: TensorAllocator = torch.empty,
    ) -> torch.Tensor:
        """Return the chunk output, copying into out if supplied, and update the conv and SSM states in place."""
        from lightllm.common.attention.kernels.gdn.causal_conv1d import causal_conv1d_fn
        from lightllm.common.attention.kernels.gdn.fused_gdn_gating import fused_gdn_gating

        config = self.att_config
        g, beta = fused_gdn_gating(att_inputs.A_log, att_inputs.a, att_inputs.b, att_inputs.dt_bias)
        conv_states = att_inputs.conv_states
        if config.state_draft_capacity > 0:
            conv_states = conv_states[:, :, : -config.state_draft_capacity]
        mixed_qkv = causal_conv1d_fn(
            att_inputs.mixed_qkv.transpose(0, 1),
            att_inputs.conv_weight,
            bias=att_inputs.conv_bias,
            query_start_loc=att_metadata.cu_seqlens,
            cache_indices=att_metadata.conv_idx,
            has_initial_state=att_metadata.has_initial_state,
            conv_states=conv_states,
            activation=config.activation,
        ).transpose(0, 1)
        query, key, value = _split_qkv(config, mixed_qkv)
        tokens = query.shape[0]
        ssm_states = att_inputs.ssm_states
        core, last_state = self.chunk_gated_delta_rule(
            q=query.view(1, tokens, config.num_k_heads, config.k_head_dim),
            k=key.view(1, tokens, config.num_k_heads, config.k_head_dim),
            v=value.view(1, tokens, config.num_v_heads, config.v_head_dim),
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=ssm_states[att_metadata.ssm_idx],
            output_final_state=True,
            cu_seqlens=att_metadata.cu_seqlens,
            use_qk_l2norm_in_kernel=True,
        )
        # The chunk kernel accumulates in float32; index_put does not convert dtypes implicitly.
        ssm_states[att_metadata.ssm_idx] = last_state.to(ssm_states.dtype, copy=False)
        output = core.view(tokens, config.num_v_heads, config.v_head_dim)
        if out is None:
            return output
        out.copy_(output)
        return out


class TritonGDNDecodeBackend(AttentionBackend[GDNAttConfig, RecurrentDecodeMetadata, GDNAttInputs]):
    name = "triton_gdn_decode"
    phase = "decode"
    # Which state layout the backend runs over; see GDNAttConfig.use_ssm_replay.
    use_ssm_replay = False

    @classmethod
    def _check_supported(cls, att_config: GDNAttConfig) -> None:
        if att_config.use_ssm_replay != cls.use_ssm_replay:
            state = "replay" if att_config.use_ssm_replay else "native"
            raise NotImplementedError(f"{cls.name} does not run over {state} state")

    @classmethod
    def metadata_config_key(cls, att_config: GDNAttConfig):
        return att_config.use_ssm_replay

    def build_att_metadata(self, infer_state: InferStateInfo) -> RecurrentDecodeMetadata:
        return build_recurrent_decode_metadata(self, infer_state)

    def forward(
        self,
        att_metadata: RecurrentDecodeMetadata,
        att_inputs: GDNAttInputs,
        *,
        out: torch.Tensor,
        alloc_func: TensorAllocator = torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [rows, num_v_heads, v_head_dim]; update the conv and SSM states in place."""
        config = self.att_config
        if att_metadata.max_draft_tokens == 0:
            from lightllm.common.attention.kernels.gdn.third_party_fla.ops.fused_recurrent import (
                fused_recurrent_gated_delta_rule,
            )

            query, key, value, a, b = _update_conv_and_pack_decode_inputs(config, att_inputs, att_metadata.conv_idx)
            fused_recurrent_gated_delta_rule(
                q=query,
                k=key,
                v=value,
                initial_state=att_inputs.ssm_states,
                inplace_final_state=True,
                ssm_state_indices=att_metadata.ssm_idx,
                use_qk_l2norm_in_kernel=True,
                A_log=att_inputs.A_log,
                dt_bias=att_inputs.dt_bias,
                a_raw=a,
                b_raw=b,
                out=out.view(value.shape),
            )
        else:
            from lightllm.common.attention.kernels.gdn.mtp_fused_recurrent import mtp_fused_recurrent_gated_delta_rule

            mixed_qkv = _mtp_conv(config, att_inputs, att_metadata)
            query, key, value = _split_qkv(config, mixed_qkv)
            rows = query.shape[0]
            # num_accepted_tokens >= 1 is guaranteed upstream: cache restore sets 1 and MTP decode
            # only writes values in [1, max_draft_tokens + 1].
            values = value.view(1, rows, config.num_v_heads, config.v_head_dim)
            mtp_fused_recurrent_gated_delta_rule(
                q=query.view(1, rows, config.num_k_heads, config.k_head_dim),
                k=key.view(1, rows, config.num_k_heads, config.k_head_dim),
                v=values,
                initial_state=att_inputs.ssm_states,
                cu_seqlens=att_metadata.cu_seqlens.to(torch.long),
                ssm_state_indices=att_metadata.ssm_idx,
                ssm_state_write_indices=att_metadata.ssm_idx,
                num_accepted_tokens=att_metadata.num_accepted_tokens,
                A_log=att_inputs.A_log,
                dt_bias=att_inputs.dt_bias,
                a_raw=att_inputs.a,
                b_raw=att_inputs.b,
                out=out.view(values.shape),
            )
        return out


class ReplayGDNDecodeBackend(TritonGDNDecodeBackend):
    name = "replay_gdn_decode"
    phase = "decode"
    use_ssm_replay = True

    def forward(
        self,
        att_metadata: RecurrentDecodeMetadata,
        att_inputs: GDNAttInputs,
        *,
        out: torch.Tensor,
        alloc_func: TensorAllocator = torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [rows, num_v_heads, v_head_dim]; update the conv state and append history.

        Every model layer reads the cursors of the step's start; the last model layer's call advances them.
        """
        from lightllm.common.attention.kernels.gdn.replayssm.replay_gdn import replay

        config = self.att_config
        assert (
            att_inputs.replay_state is not None and att_inputs.logical_layer_id is not None
        ), "replay decode needs replay_state"
        if att_metadata.max_draft_tokens == 0:
            query, key, value, a, b = _update_conv_and_pack_decode_inputs(config, att_inputs, att_metadata.conv_idx)
        else:
            query, key, value = _split_qkv(config, _mtp_conv(config, att_inputs, att_metadata))
            a, b = att_inputs.a, att_inputs.b
        query = query.view(-1, config.num_k_heads, config.k_head_dim)
        key = key.view(-1, config.num_k_heads, config.k_head_dim)
        value = value.view(-1, config.num_v_heads, config.v_head_dim)

        state = att_inputs.replay_state
        replay(
            state,
            state.storage_layer(att_inputs.logical_layer_id),
            query,
            key,
            value,
            a,
            b,
            att_inputs.A_log,
            att_inputs.dt_bias,
            att_metadata.conv_idx,
            att_metadata.cu_seqlens,
            out=out.view(value.shape),
        )
        state.finish_decode_token(att_inputs.logical_layer_id, att_metadata.conv_idx, att_metadata.cu_seqlens)
        return out
