"""KDA implementations: chunked prefill (Triton, or FlashKDA for short steps) and decode over native or
replay recurrent state. Decode rows group into requests like GDN decode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch

from lightllm.common.attention.backend import AttentionBackend, TensorAllocator
from ..gdn.triton import RecurrentDecodeMetadata, build_recurrent_decode_metadata
from . import KDAAttConfig, KDAAttInputs
from .flashkda import import_flash_kda_fwd, load_flash_kda_fwd

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class KDAPrefillMetadata:
    """Packed prefill: request i's tokens start at attn_cu_seqlens[i] (int64 when FlashKDA runs), its conv
    and SSM states are slots conv_idx[i] and ssm_idx[i], and b_ready_cache_len[i] tokens precede the
    step. conv_cu_seqlens keeps the int32 offsets for the convolution. flash_kda_fwd is the FlashKDA
    kernel chosen for this step, or None for Triton."""

    conv_idx: torch.Tensor
    ssm_idx: torch.Tensor
    conv_cu_seqlens: torch.Tensor
    attn_cu_seqlens: torch.Tensor
    b_ready_cache_len: torch.Tensor
    max_q_seq_len: int
    flash_kda_fwd: Optional[Callable]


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


class KDAPrefillBackend(AttentionBackend[KDAAttConfig, KDAPrefillMetadata, KDAAttInputs]):
    """Prefill over native state: the fused conv emits q/k/v (L2-normalized unless FlashKDA runs)."""

    name = "kda_prefill"
    phase = "prefill"
    # Which state layout the backend runs over; see KDAAttConfig.use_ssm_replay.
    use_ssm_replay = False

    def __init__(self, att_config: KDAAttConfig) -> None:
        super().__init__(att_config)
        # A requested FlashKDA must load when the model loads, not on the first prefill step.
        if att_config.prefill_kernel == "flashkda":
            try:
                import_flash_kda_fwd()
            except ImportError as e:
                raise NotImplementedError(str(e)) from e

    @classmethod
    def _check_supported(cls, att_config: KDAAttConfig) -> None:
        _check_state(cls, att_config)

    @classmethod
    def metadata_config_key(cls, att_config: KDAAttConfig):
        c = att_config
        return c.use_ssm_replay, c.state_draft_capacity, c.prefill_kernel, c.num_heads, c.dtype, c.ssm_dtype

    def init_runtime(self, infer_state: InferStateInfo) -> None:
        config = self.att_config
        self.flash_kda_fwd = load_flash_kda_fwd(config.prefill_kernel, dtype=config.dtype, ssm_dtype=config.ssm_dtype)
        # Automatic selection keeps FlashKDA to the step lengths it was validated on.
        self.max_flashkda_seq_len = None
        if config.prefill_kernel == "auto":
            self.max_flashkda_seq_len = 2048 if config.num_heads < 16 else 8192

    def build_att_metadata(self, infer_state: InferStateInfo) -> KDAPrefillMetadata:
        config, req, cu = self.att_config, infer_state.b_req_idx, infer_state.b1_cu_q_seq_len
        flash_kda_fwd = self.flash_kda_fwd
        if (
            flash_kda_fwd is not None
            and self.max_flashkda_seq_len is not None
            and infer_state.max_q_seq_len > self.max_flashkda_seq_len
        ):
            flash_kda_fwd = None
        # Native state keeps a slot per speculative row; replay state keeps one per request.
        slots_per_request = 1 if config.use_ssm_replay else config.state_draft_capacity + 1
        return KDAPrefillMetadata(
            conv_idx=req,
            ssm_idx=req * slots_per_request,
            conv_cu_seqlens=cu,
            attn_cu_seqlens=cu.to(torch.int64).contiguous() if flash_kda_fwd is not None else cu,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            max_q_seq_len=infer_state.max_q_seq_len,
            flash_kda_fwd=flash_kda_fwd,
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
        from lightllm.common.attention.kernels.kda.causal_conv1d_qkv import causal_conv1d_qkv

        config = self.att_config
        use_flashkda = att_metadata.flash_kda_fwd is not None
        q, k, v = causal_conv1d_qkv(
            att_inputs.mixed_qkv,
            att_inputs.conv_weight,
            # Prefill uses only the kernel window; speculative columns follow it.
            att_inputs.conv_states[..., : config.conv_kernel_size - 1],
            att_metadata.conv_cu_seqlens,
            att_metadata.conv_idx,
            att_metadata.b_ready_cache_len,
            att_metadata.max_q_seq_len,
            use_qk_l2norm=not use_flashkda,
        )
        return _prefill(config, att_metadata, att_inputs, q, k, v, qk_normalized=not use_flashkda, out=out)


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


class TritonKDADecodeBackend(AttentionBackend[KDAAttConfig, RecurrentDecodeMetadata, KDAAttInputs]):
    name = "triton_kda_decode"
    phase = "decode"
    use_ssm_replay = False

    @classmethod
    def _check_supported(cls, att_config: KDAAttConfig) -> None:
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
        from lightllm.common.attention.kernels.gdn.third_party_fla.ops.kda_decode import fused_recurrent_kda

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
