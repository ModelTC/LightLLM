"""Helpers shared by the native and replay KDA backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import KDAAttConfig, KDAAttInputs

if TYPE_CHECKING:
    from lightllm.common.attention.backends.gdn.native.triton import RecurrentDecodeMetadata
    from .native.triton import KDAPrefillMetadata


def _prefill(
    att_config: KDAAttConfig,
    att_metadata: KDAPrefillMetadata,
    att_inputs: KDAAttInputs,
    q,
    k,
    v,
    qk_normalized,
    out,
):
    from lightllm.common.attention.kernels.kda.kda_prefill import kda_prefill

    result = kda_prefill(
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
        flash_kda_fwd=att_metadata.flash_kda_fwd,
        out=None if out is None else out.view(v.shape),
    )
    return result.squeeze(0) if out is None else out


def _check_state(cls, att_config: KDAAttConfig) -> None:
    """Reject an AttConfig whose state layout (native or replay) differs from the backend's."""
    if att_config.use_ssm_replay != cls.use_ssm_replay:
        state = "replay" if att_config.use_ssm_replay else "native"
        raise NotImplementedError(f"{cls.name} does not run over {state} state")


def _check_flashkda(cls, att_config: KDAAttConfig) -> None:
    """Accept only FlashKDA prefill on this backend's state layout."""
    _check_state(cls, att_config)
    if att_config.prefill_kernel != "flashkda":
        raise NotImplementedError(f"{cls.name} does not run prefill_kernel {att_config.prefill_kernel!r}")


def _conv_update(att_inputs: KDAAttInputs, att_metadata: RecurrentDecodeMetadata):
    from lightllm.common.attention.kernels.gdn.causal_conv1d import causal_conv1d_update
    from lightllm.common.attention.kernels.gdn.causal_conv1d_mtp import causal_conv1d_update as causal_conv1d_update_mtp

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
