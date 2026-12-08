"""KDA FlashKDA prefill。

Native 与 replay 各有一个类，选中之后每步都走 FlashKDA。机器和 conv 宽度检查发生在选择时。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import torch

from lightllm.common.attention.backend import AttentionBuildInfo, PrefillAttentionBackend
from .. import KDAAttConfig, KDAAttInputs
from ..flashkda import import_flash_kda_fwd
from ..utils import KDAPrefillMetadata, build_kda_prefill_metadata, run_flash_prefill

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


class FlashKDAPrefillBackend(PrefillAttentionBackend[KDAAttConfig, KDAPrefillMetadata, KDAAttInputs]):
    """Native prefill。FlashKDA 读原始 q/k，每个请求占连续的投机 SSM 槽。"""

    # --- 属性 ---

    @property
    def flash_kda_fwd(self) -> Callable:
        """FlashKDA's prefill kernel, loaded on first use so a rejected config probe does not import it."""
        loaded = getattr(self, "_flash_kda_fwd", None)
        if loaded is None:
            loaded = self._flash_kda_fwd = import_flash_kda_fwd()
        return loaded

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> KDAPrefillMetadata:
        cu = infer_state.b1_cu_q_seq_len
        return build_kda_prefill_metadata(
            att_config=self.att_config,
            infer_state=infer_state,
            attn_cu_seqlens=cu.to(torch.int64).contiguous(),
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

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: KDAAttConfig, build_info: AttentionBuildInfo) -> None:
        if att_config.conv_kernel_size != 4:
            raise NotImplementedError(
                f"{cls.__name__} supports only conv_kernel_size 4, got {att_config.conv_kernel_size}"
            )

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: KDAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one short sequence through FlashKDA and compare it with the Triton chunk kernel."""
        from lightllm.common.attention.kernels.kda.kda_prefill import flash_kda_prefill, triton_kda_prefill

        if att_config.dtype != torch.bfloat16 or att_config.ssm_dtype != torch.bfloat16:
            raise RuntimeError("FlashKDA requires a BF16 model and a BF16 SSM state")
        if torch.version.hip is not None or not torch.cuda.is_available():
            raise RuntimeError("FlashKDA requires CUDA")
        if torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("FlashKDA requires an SM90 GPU")
        flash_kda_fwd = import_flash_kda_fwd()
        tokens, heads, dim = 4, att_config.num_heads, att_config.head_dim
        q = torch.randn(1, tokens, heads, dim, dtype=att_config.dtype, device="cuda") * 0.1
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        raw_g = torch.randn_like(q)
        raw_beta = torch.randn(1, tokens, heads, dtype=att_config.dtype, device="cuda") * 0.1
        A_log = torch.randn(heads, dtype=att_config.dtype, device="cuda") * 0.1
        g_bias = torch.randn(heads * dim, dtype=att_config.dtype, device="cuda") * 0.1
        initial_state = torch.randn(1, heads, dim, dim, dtype=att_config.ssm_dtype, device="cuda") * 0.1
        cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
        state_indices = torch.zeros(1, dtype=torch.int32, device="cuda")
        triton_state = initial_state.clone()
        flash_state = initial_state.clone()
        triton_out = triton_kda_prefill(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            g_bias=g_bias,
            ssm_states=triton_state,
            state_indices=state_indices,
            cu_seqlens=cu_seqlens,
            lower_bound=att_config.gate_lower_bound,
            qk_normalized=False,
        )
        flash_out = flash_kda_prefill(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            g_bias=g_bias,
            ssm_states=flash_state,
            state_indices=state_indices,
            cu_seqlens=cu_seqlens.to(dtype=torch.int64),
            lower_bound=att_config.gate_lower_bound,
            flash_kda_fwd=flash_kda_fwd,
            qk_normalized=False,
        )
        torch.cuda.synchronize()
        for name, actual, expected, atol in (
            ("output", flash_out, triton_out, 4e-3),
            ("final state", flash_state, triton_state, 8e-3),
        ):
            if not torch.allclose(actual.float(), expected.float(), atol=atol, rtol=3e-2):
                diff = (actual.float() - expected.float()).abs().max().item()
                raise RuntimeError(f"{cls.__name__} runtime check {name} mismatch: max diff {diff:.6f}")


class ReplayFlashKDAPrefillBackend(FlashKDAPrefillBackend):
    """Replay prefill。计算走 FlashKDA，metadata 每个请求一个 SSM 槽。"""

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> KDAPrefillMetadata:
        """replay 状态每个请求一个 SSM 槽。attn 偏移用 int64，给 FlashKDA。"""
        req = infer_state.b_req_idx
        return KDAPrefillMetadata(
            conv_idx=req,
            ssm_idx=req,
            conv_cu_seqlens=infer_state.b1_cu_q_seq_len,
            attn_cu_seqlens=infer_state.b1_cu_q_seq_len.to(torch.int64).contiguous(),
            b_ready_cache_len=infer_state.b_ready_cache_len,
            max_q_seq_len=infer_state.max_q_seq_len,
        )
