"""FlashInfer MLA: ragged prefill over expanded keys and values, paged decode over the latent cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from .. import configure_flashinfer_jit_arch
from . import (
    MLADecodeAttConfig,
    MLADecodeAttInputs,
    MLAPrefillAttConfig,
    MLAPrefillAttInputs,
    expand_mla_keys,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from flashinfer.mla import BatchMLAPagedAttentionWrapper
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

# FlashInfer MLA's workspace has a fixed size, separate from the GQA one (--flashinfer_workspace_size).

_WORKSPACE_BYTES = 256 * 1024 * 1024


class FlashInferMLAPrefillBackend(
    PrefillAttentionBackend[MLAPrefillAttConfig, "BatchPrefillWithRaggedKVCacheWrapper", MLAPrefillAttInputs]
):
    """The attention state is a causal ragged-KV wrapper planned over the step's expanded keys and values."""

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """One workspace. Overlap's other microbatch reuses it after reset, so it is not added again."""
        configure_flashinfer_jit_arch()
        return _WORKSPACE_BYTES

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> "BatchPrefillWithRaggedKVCacheWrapper":
        """Plan a fresh wrapper for the step's query and kv offsets."""
        # The other microbatch runs later on the same stream, so it reuses this workspace.
        infer_state.attention_backend_manager.reset_scratch()
        workspace = infer_state.attention_backend_manager.alloc_scratch_bytes(nbytes=self.get_scratch_buffer_bytes())
        import flashinfer

        config = self.att_config
        wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
        wrapper.plan(
            qo_indptr=infer_state.b1_cu_q_seq_len.int(),
            kv_indptr=infer_state.b1_cu_kv_seq_len.int(),
            num_qo_heads=config.num_heads,
            num_kv_heads=config.num_heads,
            head_dim_qk=config.qk_nope_head_dim + config.qk_rope_head_dim,
            head_dim_vo=config.v_head_dim,
            q_data_type=config.dtype,
            causal=True,
            sm_scale=config.softmax_scale,
        )
        return wrapper

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: "BatchPrefillWithRaggedKVCacheWrapper",
        att_inputs: MLAPrefillAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [query_tokens, num_heads, v_head_dim]; keys are expanded into alloc_func scratch."""
        att_metadata.run(att_inputs.q, expand_mla_keys(att_inputs, alloc_func), att_inputs.v, out=out)
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: MLAPrefillAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if not att_config.causal:
            raise NotImplementedError("FlashInfer MLA prefill supports only causal attention")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: MLAPrefillAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        """Run one request of this AttConfig through FlashInfer ragged MLA prefill."""
        configure_flashinfer_jit_arch()
        import flashinfer

        tokens, heads = 4, att_config.num_heads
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
        workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
        wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
        wrapper.plan(
            qo_indptr=cu,
            kv_indptr=cu,
            num_qo_heads=heads,
            num_kv_heads=heads,
            head_dim_qk=qk_dim,
            head_dim_vo=att_config.v_head_dim,
            q_data_type=att_config.dtype,
            causal=True,
            sm_scale=att_config.softmax_scale,
        )
        out = torch.empty(tokens, heads, att_config.v_head_dim, dtype=att_config.dtype, device="cuda")
        wrapper.run(
            q,
            expand_mla_keys(MLAPrefillAttInputs(q=q, k_nope=k_nope, k_rope=k_rope, v=v), torch.empty),
            v,
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
