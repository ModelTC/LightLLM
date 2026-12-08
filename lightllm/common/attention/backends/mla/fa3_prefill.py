"""FA3 MLA. Decode reuses the FA3 GQA decode state: its row grouping and page table are the same."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dataclasses import dataclass

import torch

from lightllm.common.attention.backend import AttentionBuildInfo, PrefillAttentionBackend
from . import MLAPrefillAttConfig, MLAPrefillAttInputs, expand_mla_keys

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FA3MLAPrefillMetadata:
    """int32 cumulative query and kv offsets of the step's packed, expanded keys and values."""

    b1_cu_q_seq_len: torch.Tensor
    b1_cu_kv_seq_len: torch.Tensor
    max_q_seq_len: int
    max_kv_seq_len: int


class FA3MLAPrefillBackend(PrefillAttentionBackend[MLAPrefillAttConfig, FA3MLAPrefillMetadata, MLAPrefillAttInputs]):
    # --- 属性 ---

    @property
    def requires_cpu_cache_sync(self) -> bool:
        # 设为 1 / TRUE / ON 时，FA3 与 CPU cache 搬运在 GPU 上互相等待。
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3MLAPrefillMetadata:
        return FA3MLAPrefillMetadata(
            b1_cu_q_seq_len=infer_state.b1_cu_q_seq_len.int(),
            b1_cu_kv_seq_len=infer_state.b1_cu_kv_seq_len.int(),
            max_q_seq_len=infer_state.max_q_seq_len,
            max_kv_seq_len=infer_state.max_kv_seq_len,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FA3MLAPrefillMetadata,
        att_inputs: MLAPrefillAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [query_tokens, num_heads, v_head_dim]; keys are expanded into alloc_func scratch.

        FA3 aligns the causal mask to each request's last key, so cached prefixes stay visible.
        """
        from lightllm.utils.sgl_utils import flash_attn_varlen_func

        config = self.att_config
        flash_attn_varlen_func(
            q=att_inputs.q,
            k=expand_mla_keys(att_inputs, alloc_func),
            v=att_inputs.v,
            cu_seqlens_q=att_metadata.b1_cu_q_seq_len,
            cu_seqlens_k=att_metadata.b1_cu_kv_seq_len,
            max_seqlen_q=att_metadata.max_q_seq_len,
            max_seqlen_k=att_metadata.max_kv_seq_len,
            softmax_scale=config.softmax_scale,
            causal=config.causal,
            return_softmax_lse=False,
            out=out,
        )
        return out

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: MLAPrefillAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        """Run one request of this AttConfig through FA3 MLA prefill."""
        from lightllm.utils.sgl_utils import flash_attn_varlen_func

        tokens = 4
        heads = att_config.num_heads
        qk_dim = att_config.qk_nope_head_dim + att_config.qk_rope_head_dim
        q = torch.randn(tokens, heads, qk_dim, dtype=att_config.dtype, device="cuda")
        k_nope = torch.randn(
            tokens,
            heads,
            att_config.qk_nope_head_dim,
            dtype=att_config.dtype,
            device="cuda",
        )
        k_rope = torch.randn(
            tokens,
            1,
            att_config.qk_rope_head_dim,
            dtype=att_config.dtype,
            device="cuda",
        )
        v = torch.randn(tokens, heads, att_config.v_head_dim, dtype=att_config.dtype, device="cuda")
        cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
        out = torch.empty(tokens, heads, att_config.v_head_dim, dtype=att_config.dtype, device="cuda")
        flash_attn_varlen_func(
            q=q,
            k=expand_mla_keys(MLAPrefillAttInputs(q=q, k_nope=k_nope, k_rope=k_rope, v=v), torch.empty),
            v=v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=tokens,
            max_seqlen_k=tokens,
            softmax_scale=att_config.softmax_scale,
            causal=att_config.causal,
            return_softmax_lse=False,
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
