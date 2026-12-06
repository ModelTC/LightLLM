"""Helpers shared by the native and replay KDA backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch

from . import KDAAttConfig, KDAAttInputs

if TYPE_CHECKING:
    from lightllm.common.attention.backend import AttentionBackend
    from lightllm.common.attention.backends.gdn.native.triton import (
        RecurrentDecodeMetadata,
    )
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class KDAPrefillMetadata:
    """Packed prefill: request i's tokens start at attn_cu_seqlens[i], its conv and SSM states are slots
    conv_idx[i] and ssm_idx[i], and b_ready_cache_len[i] tokens precede the step. conv_cu_seqlens keeps
    the int32 offsets for the convolution. Triton keeps attn_cu_seqlens int32; FlashKDA uses int64."""

    conv_idx: torch.Tensor
    ssm_idx: torch.Tensor
    conv_cu_seqlens: torch.Tensor
    attn_cu_seqlens: torch.Tensor
    b_ready_cache_len: torch.Tensor
    max_q_seq_len: int


def build_kda_prefill_metadata(
    att_config: KDAAttConfig,
    infer_state: InferStateInfo,
    attn_cu_seqlens: torch.Tensor,
) -> KDAPrefillMetadata:
    """Pack one prefill step. Native state keeps a slot per speculative row; replay keeps one per request."""
    req = infer_state.b_req_idx
    slots_per_request = 1 if att_config.use_ssm_replay else att_config.state_draft_capacity + 1
    return KDAPrefillMetadata(
        conv_idx=req,
        ssm_idx=req * slots_per_request,
        conv_cu_seqlens=infer_state.b1_cu_q_seq_len,
        attn_cu_seqlens=attn_cu_seqlens,
        b_ready_cache_len=infer_state.b_ready_cache_len,
        max_q_seq_len=infer_state.max_q_seq_len,
    )


def run_triton_prefill(
    att_config: KDAAttConfig,
    att_metadata: KDAPrefillMetadata,
    att_inputs: KDAAttInputs,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qk_normalized: bool,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    """Run the Triton KDA chunk kernel and return the token output."""
    from lightllm.common.attention.kernels.kda.kda_prefill import triton_kda_prefill

    result = triton_kda_prefill(
        q=q,
        k=k,
        v=v,
        raw_g=att_inputs.raw_gate.view(1, -1, att_config.num_heads, att_config.head_dim),
        raw_beta=att_inputs.raw_beta.view(1, -1, att_config.num_heads),
        A_log=att_inputs.A_log,
        g_bias=att_inputs.dt_bias,
        ssm_states=att_inputs.ssm_states,
        state_indices=att_metadata.ssm_idx,
        qk_normalized=qk_normalized,
        cu_seqlens=att_metadata.attn_cu_seqlens,
        lower_bound=att_config.gate_lower_bound,
        out=None if out is None else out.view(v.shape),
    )
    return result.squeeze(0) if out is None else out


def run_flash_prefill(
    att_config: KDAAttConfig,
    att_metadata: KDAPrefillMetadata,
    att_inputs: KDAAttInputs,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    flash_kda_fwd: Callable,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    """Run the FlashKDA kernel selected for this backend and return the token output."""
    from lightllm.common.attention.kernels.kda.kda_prefill import flash_kda_prefill

    result = flash_kda_prefill(
        q=q,
        k=k,
        v=v,
        raw_g=att_inputs.raw_gate.view(1, -1, att_config.num_heads, att_config.head_dim),
        raw_beta=att_inputs.raw_beta.view(1, -1, att_config.num_heads),
        A_log=att_inputs.A_log,
        g_bias=att_inputs.dt_bias,
        ssm_states=att_inputs.ssm_states,
        state_indices=att_metadata.ssm_idx,
        cu_seqlens=att_metadata.attn_cu_seqlens,
        lower_bound=att_config.gate_lower_bound,
        flash_kda_fwd=flash_kda_fwd,
        qk_normalized=False,
        out=None if out is None else out.view(v.shape),
    )
    return result.squeeze(0) if out is None else out


def _check_state(backend: AttentionBackend, att_config: KDAAttConfig) -> None:
    """Reject an AttConfig whose state layout (native or replay) differs from the backend's."""
    if att_config.use_ssm_replay != backend.use_ssm_replay:
        state = "replay" if att_config.use_ssm_replay else "native"
        raise NotImplementedError(f"{type(backend).__name__} does not run over {state} state")


def _conv_update(att_inputs: KDAAttInputs, att_metadata: RecurrentDecodeMetadata):
    from lightllm.common.attention.kernels.gdn.causal_conv1d import causal_conv1d_update
    from lightllm.common.attention.kernels.gdn.causal_conv1d_mtp import (
        causal_conv1d_update as causal_conv1d_update_mtp,
    )

    kwargs = dict(bias=None, activation="silu", conv_state_indices=att_metadata.conv_idx)
    update = causal_conv1d_update
    if att_metadata.max_draft_tokens > 0:
        update = causal_conv1d_update_mtp
        kwargs.update(
            mtp_step=att_metadata.max_draft_tokens,
            num_accepted_tokens=att_metadata.num_accepted_tokens,
            query_start_loc=att_metadata.cu_seqlens,
        )
    return update(att_inputs.mixed_qkv, att_inputs.conv_states, att_inputs.conv_weight, **kwargs)
