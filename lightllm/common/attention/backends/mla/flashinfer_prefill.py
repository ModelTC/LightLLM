"""FlashInfer MLA prefill。key 按头展开，走 ragged KV。"""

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
from . import MLADecodeAttConfig, MLADecodeAttInputs, MLAPrefillAttConfig, MLAPrefillAttInputs
from .utils import expand_mla_keys

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from flashinfer.mla import BatchMLAPagedAttentionWrapper
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

# FlashInfer MLA 的 workspace 大小固定，和 GQA 的 --flashinfer_workspace_size 分开。

_WORKSPACE_BYTES = 256 * 1024 * 1024


class FlashInferMLAPrefillBackend(
    PrefillAttentionBackend[MLAPrefillAttConfig, "BatchPrefillWithRaggedKVCacheWrapper", MLAPrefillAttInputs]
):
    """attention 状态是一个因果 ragged KV wrapper，按这一步展开后的 key 和 value 做 plan。"""

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """一份 workspace。overlap 的另一个 microbatch 在 reset 之后复用它，所以不再另算一份。"""
        configure_flashinfer_jit_arch()
        return _WORKSPACE_BYTES

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> "BatchPrefillWithRaggedKVCacheWrapper":
        """按这一步的 query 和 kv 偏移重新 plan 一个 wrapper。"""
        # 另一个 microbatch 稍后在同一条 stream 上跑，所以复用这份 workspace。
        infer_state.attention_backend_manager.reset_scratch()
        workspace = infer_state.attention_backend_manager.alloc_scratch_bytes(nbytes=self.get_scratch_buffer_bytes())
        import flashinfer

        config = self.att_config
        wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
        # TODO: 消除 FlashInfer prefill planner 的同步回读。plan() 会把 Q 和 KV 的累计长度从 GPU 拷回 CPU。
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
        """把结果写入 out 并返回。out 形状 [query_tokens, num_heads, v_head_dim]，key 展开到 alloc_func 的临时存储。"""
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
        """用这份 AttConfig 跑一个请求的 FlashInfer ragged MLA prefill。"""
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
