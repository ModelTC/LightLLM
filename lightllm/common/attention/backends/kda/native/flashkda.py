"""KDA FlashKDA prefill over native state.

Once this backend is selected it always runs FlashKDA. Machine and conv-width checks happen at selection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import AttentionBackend, TensorAllocator
from .. import KDAAttConfig, KDAAttInputs
from ..flashkda import load_flash_kda_fwd
from ..utils import KDAPrefillMetadata, _check_state, _prefill

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


class FlashKDAPrefillBackend(AttentionBackend[KDAAttConfig, KDAPrefillMetadata, KDAAttInputs]):
    """Prefill over native state. FlashKDA reads raw q/k."""

    name = "flashkda_prefill"
    phase = "prefill"
    use_ssm_replay = False

    @classmethod
    def check_att_config_supported(cls, att_config: KDAAttConfig) -> None:
        _check_state(cls, att_config)
        if att_config.conv_kernel_size != 4:
            raise NotImplementedError(f"{cls.name} supports only conv_kernel_size 4, got {att_config.conv_kernel_size}")

    @classmethod
    def check_runtime_available(cls, att_config: KDAAttConfig) -> None:
        if att_config.dtype != torch.bfloat16 or att_config.ssm_dtype != torch.bfloat16:
            raise RuntimeError("FlashKDA requires a BF16 model and a BF16 SSM state")
        if torch.version.hip is not None or not torch.cuda.is_available():
            raise RuntimeError("FlashKDA requires CUDA")
        if torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("FlashKDA requires an SM90 GPU")
        from ..flashkda import import_flash_kda_fwd

        import_flash_kda_fwd()

    @classmethod
    def metadata_config_key(cls, att_config: KDAAttConfig):
        return att_config.use_ssm_replay, att_config.state_draft_capacity

    def init_runtime(self, infer_state: InferStateInfo) -> None:
        config = self.att_config
        fwd = load_flash_kda_fwd(requested=config.prefill_kernel, dtype=config.dtype, ssm_dtype=config.ssm_dtype)
        if fwd is None:
            raise RuntimeError("FlashKDA kernel is not available")
        self.flash_kda_fwd = fwd

    def build_att_metadata(self, infer_state: InferStateInfo) -> KDAPrefillMetadata:
        config, req, cu = self.att_config, infer_state.b_req_idx, infer_state.b1_cu_q_seq_len
        # Native state keeps a slot per speculative row; replay state keeps one per request.
        slots_per_request = 1 if config.use_ssm_replay else config.state_draft_capacity + 1
        return KDAPrefillMetadata(
            conv_idx=req,
            ssm_idx=req * slots_per_request,
            conv_cu_seqlens=cu,
            attn_cu_seqlens=cu.to(torch.int64).contiguous(),
            b_ready_cache_len=infer_state.b_ready_cache_len,
            max_q_seq_len=infer_state.max_q_seq_len,
            flash_kda_fwd=self.flash_kda_fwd,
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
        q, k, v = causal_conv1d_qkv(
            att_inputs.mixed_qkv,
            att_inputs.conv_weight,
            # Prefill uses only the kernel window; speculative columns follow it.
            att_inputs.conv_states[..., : config.conv_kernel_size - 1],
            att_metadata.conv_cu_seqlens,
            att_metadata.conv_idx,
            att_metadata.b_ready_cache_len,
            att_metadata.max_q_seq_len,
            use_qk_l2norm=False,
        )
        return _prefill(config, att_metadata, att_inputs, q=q, k=k, v=v, qk_normalized=False, out=out)
