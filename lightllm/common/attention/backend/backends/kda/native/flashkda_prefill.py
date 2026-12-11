"""KDA native FlashKDA prefill。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, PrefillAttentionBackend
from lightllm.utils.log_utils import init_logger
from .. import KDAAttConfig, KDAAttInputs

logger = init_logger(__name__)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FlashKDAPrefillMetadata:
    """打包后的 prefill。请求 i 的 token 从 b1_cu_q_seq_len[i] 开始。FlashKDA 用 int64 的 b1_cu_q_seq_len_i64。"""

    # 请求 i 的 conv 状态槽，取请求编号。
    b_conv_buffer_idx: torch.Tensor
    # 请求 i 的 SSM 状态槽。按投机行数展开后取第一槽。
    b_ssm_buffer_idx: torch.Tensor
    # conv 用的 int32 累积起点。
    b1_cu_q_seq_len: torch.Tensor
    # attention 用的 int64 累积起点。
    b1_cu_q_seq_len_i64: torch.Tensor
    # 请求 i 在这一步之前已经有的 token 数。
    b_ready_cache_len: torch.Tensor
    # 这一步最长的 query。
    max_q_seq_len: int


class FlashKDAPrefillBackend(PrefillAttentionBackend[KDAAttConfig, FlashKDAPrefillMetadata, KDAAttInputs]):
    """Native prefill。FlashKDA 读原始 q/k，每个请求占连续的投机 SSM 槽。"""

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashKDAPrefillMetadata:
        """native prefill。每个请求占连续 SSM 槽。attn 偏移用 int64，给 FlashKDA。"""
        req = infer_state.b_req_idx
        slots_per_request = self.att_config.state_draft_capacity + 1
        cu = infer_state.b1_cu_q_seq_len
        return FlashKDAPrefillMetadata(
            b_conv_buffer_idx=req,
            b_ssm_buffer_idx=req * slots_per_request,
            b1_cu_q_seq_len=cu,
            b1_cu_q_seq_len_i64=cu.to(dtype=torch.int64).contiguous(),
            b_ready_cache_len=infer_state.b_ready_cache_len,
            max_q_seq_len=infer_state.max_q_seq_len,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FlashKDAPrefillMetadata,
        att_inputs: KDAAttInputs,
        out: Optional[torch.Tensor],
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Return the chunk output, writing it into out when given; update the conv and SSM states in place."""
        from lightllm.common.attention.backend.kernels.kda.causal_conv1d_qkv import causal_conv1d_qkv

        config = self.att_config
        q, k, v = causal_conv1d_qkv(
            att_inputs.mixed_qkv,
            att_inputs.conv_weight,
            # Prefill uses only the kernel window; speculative columns follow it.
            att_inputs.conv_states[..., : config.conv_kernel_size - 1],
            att_metadata.b1_cu_q_seq_len,
            att_metadata.b_conv_buffer_idx,
            att_metadata.b_ready_cache_len,
            att_metadata.max_q_seq_len,
            use_qk_l2norm=False,
        )
        from flash_kda import fwd
        from lightllm.common.attention.backend.kernels.kda.kda_prefill import flash_kda_prefill

        result = flash_kda_prefill(
            q=q,
            k=k,
            v=v,
            raw_g=att_inputs.raw_gate.view(1, -1, config.num_heads, config.head_dim),
            raw_beta=att_inputs.raw_beta.view(1, -1, config.num_heads),
            A_log=att_inputs.A_log,
            g_bias=att_inputs.dt_bias,
            ssm_states=att_inputs.ssm_states,
            state_indices=att_metadata.b_ssm_buffer_idx,
            cu_seqlens=att_metadata.b1_cu_q_seq_len_i64,
            lower_bound=config.gate_lower_bound,
            flash_kda_fwd=fwd,
            qk_normalized=False,
            out=None if out is None else out.view(v.shape),
        )
        return result.squeeze(0) if out is None else out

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
        from lightllm.common.attention.backend.kernels.kda.kda_prefill import flash_kda_prefill, triton_kda_prefill

        if att_config.dtype != torch.bfloat16 or att_config.ssm_dtype != torch.bfloat16:
            raise RuntimeError("FlashKDA requires a BF16 model and a BF16 SSM state")
        if torch.version.hip is not None or not torch.cuda.is_available():
            raise RuntimeError("FlashKDA requires CUDA")
        if torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("FlashKDA requires an SM90 GPU")
        try:
            from flash_kda import fwd as flash_kda_fwd
        except (ImportError, OSError) as exc:
            message = (
                "The flashkda prefill backend requires FlashKDA. Install it with "
                "`pip install --no-build-isolation git+https://github.com/MoonshotAI/FlashKDA.git` "
                "and build it for the current GPU and PyTorch/CUDA versions."
            )
            logger.error(message)
            raise ImportError(message) from exc

        tokens, heads, dim = 4, att_config.num_heads, att_config.head_dim
        q = torch.randn(1, tokens, heads, dim, dtype=att_config.dtype, device="cuda") * 0.1
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        raw_g = torch.randn_like(q)
        raw_beta = torch.randn(1, tokens, heads, dtype=att_config.dtype, device="cuda") * 0.1
        A_log = torch.randn(heads, dtype=att_config.dtype, device="cuda") * 0.1
        g_bias = torch.randn(heads * dim, dtype=att_config.dtype, device="cuda") * 0.1
        initial_state = torch.randn(1, heads, dim, dim, dtype=att_config.ssm_dtype, device="cuda") * 0.1
        b1_cu_q_seq_len = torch.tensor(data=[0, tokens], dtype=torch.int32, device="cuda")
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
            cu_seqlens=b1_cu_q_seq_len,
            lower_bound=att_config.gate_lower_bound,
            qk_normalized=False,
            # The chunk kernel reuses v when out is omitted. FlashKDA still needs the original v.
            out=torch.empty_like(v),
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
            cu_seqlens=b1_cu_q_seq_len.to(dtype=torch.int64),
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
