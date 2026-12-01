"""KDA FlashKDA prefill over native state.

Once this backend is selected it always runs FlashKDA. Machine and conv-width checks happen at selection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import torch

from lightllm.common.attention.backend import AttentionBackend
from .. import KDAAttConfig, KDAAttInputs
from ..flashkda import import_flash_kda_fwd
from ..utils import KDAPrefillMetadata, _check_state, build_kda_prefill_metadata, run_flash_prefill

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


class FlashKDAPrefillBackend(AttentionBackend[KDAAttConfig, KDAPrefillMetadata, KDAAttInputs]):
    """Prefill over native state. FlashKDA reads raw q/k."""

    # --- 类方法 ---
    def check_att_config_supported(self, att_config: KDAAttConfig) -> None:
        _check_state(backend=self, att_config=att_config)
        if att_config.conv_kernel_size != 4:
            raise NotImplementedError(
                f"{self.name} supports only conv_kernel_size 4, got {att_config.conv_kernel_size}"
            )

    @classmethod
    def check_runtime_available(cls, att_config: KDAAttConfig) -> None:
        if att_config.dtype != torch.bfloat16 or att_config.ssm_dtype != torch.bfloat16:
            raise RuntimeError("FlashKDA requires a BF16 model and a BF16 SSM state")
        if torch.version.hip is not None or not torch.cuda.is_available():
            raise RuntimeError("FlashKDA requires CUDA")
        if torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("FlashKDA requires an SM90 GPU")
        import_flash_kda_fwd()

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "flashkda_prefill"

    @property
    def phase(self) -> str:
        return "prefill"

    @property
    def flash_kda_fwd(self) -> Callable:
        """FlashKDA's prefill kernel, loaded on first use so a rejected config probe does not import it."""
        loaded = getattr(self, "_flash_kda_fwd", None)
        if loaded is None:
            loaded = self._flash_kda_fwd = import_flash_kda_fwd()
        return loaded

    use_ssm_replay = False

    # --- 功能函数 ---
    def create_att_metadata(
        self, infer_state: InferStateInfo, *, workspace: torch.Tensor | None = None
    ) -> KDAPrefillMetadata:
        cu = infer_state.b1_cu_q_seq_len
        return build_kda_prefill_metadata(
            att_config=self.att_config,
            infer_state=infer_state,
            attn_cu_seqlens=cu.to(torch.int64).contiguous(),
        )

    def forward(
        self,
        att_metadata: KDAPrefillMetadata,
        att_inputs: KDAAttInputs,
        *,
        out: Optional[torch.Tensor],
        alloc_func=torch.empty,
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
        return run_flash_prefill(
            att_config=config,
            att_metadata=att_metadata,
            att_inputs=att_inputs,
            q=q,
            k=k,
            v=v,
            flash_kda_fwd=self.flash_kda_fwd,
            out=out,
        )
