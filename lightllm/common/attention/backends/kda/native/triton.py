"""KDA Triton prefill and decode over native state.

auto mixes FlashKDA and Triton in this prefill. An explicit FlashKDA prefill is native/flashkda.py.
Replay subclasses live in replay/triton.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch

from lightllm.common.attention.backend import AttentionBackend, TensorAllocator
from lightllm.common.attention.backends.gdn.native.triton import (
    RecurrentDecodeMetadata,
    build_recurrent_decode_metadata,
)
from .. import KDAAttConfig, KDAAttInputs
from ..flashkda import import_flash_kda_fwd, load_flash_kda_fwd
from ..utils import _check_state, _conv_update, _prefill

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
        if att_config.prefill_kernel == "flashkda":
            raise NotImplementedError(f"{cls.name} does not run prefill_kernel 'flashkda'")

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
