"""FA3 稀疏 MLA decode。不带旋转通道，KV cache 按模型 dtype 存。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
from . import NopeSparseMLAAttConfig, NopeSparseMLADecodeAttInputs


@dataclass(frozen=True)
class NopeFA3SparseMLADecodeMetadata:
    """这一步每个请求读到的选中槽。"""

    # 每个请求读到的选中槽数，形状 [batch]。
    nsa_cache_seqlens: torch.Tensor
    # query 的 int32 累积起点，形状 [batch + 1]。
    b1_cu_q_seq_len: torch.Tensor
    # nsa_cache_seqlens 的 int32 前缀和，形状 [batch + 1]。
    b1_cu_nsa_seq_len: torch.Tensor
    # 这一步最长的 query。
    max_q_seq_len: int


class NopeFA3SparseMLADecodeBackend(
    DecodeAttentionBackend[NopeSparseMLAAttConfig, NopeFA3SparseMLADecodeMetadata, NopeSparseMLADecodeAttInputs]
):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: NopeSparseMLAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NopeFA3SparseMLADecodeMetadata:
        """按 kpool 打分的 indexer 会在 top-k 宽度内选整池，再加上最新的不满一池。"""
        lengths, topk, kpool = (
            infer_state.b_seq_len,
            self.att_config.topk,
            self.att_config.kpool,
        )
        topk_tensor = torch.full((infer_state.batch_size,), topk, dtype=lengths.dtype, device=lengths.device)
        if kpool == 1:
            cache_seqlens = torch.minimum(topk_tensor, lengths)
        else:
            cache_seqlens = torch.minimum(lengths // kpool * kpool, topk_tensor) + lengths % kpool
        padded = torch.zeros(infer_state.batch_size + 1, dtype=torch.int32, device=lengths.device)
        padded[1:].copy_(cache_seqlens, non_blocking=True)
        cu_seqlens_k = padded.cumsum(dim=0, dtype=torch.int32)
        return NopeFA3SparseMLADecodeMetadata(
            nsa_cache_seqlens=cache_seqlens,
            b1_cu_q_seq_len=infer_state.b1_cu_q_seq_len,
            b1_cu_nsa_seq_len=cu_seqlens_k,
            max_q_seq_len=infer_state.max_q_seq_len,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NopeFA3SparseMLADecodeMetadata,
        att_inputs: NopeSparseMLADecodeAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入 out 并返回。out 与 q_nope 同形状。"""
        from sgl_kernel.flash_attn import flash_attn_with_kvcache

        config, q_nope = self.att_config, att_inputs.q_nope
        assert q_nope.shape[1] == config.num_heads, "q does not match the att_config"
        flash_attn_with_kvcache(
            q=None,
            qv=q_nope,
            k_cache=None,
            v_cache=att_inputs.kv_cache.view(-1, 1, 1, config.kv_lora_rank),
            only_qv=True,
            page_table=att_inputs.topk_cache_indices,
            cache_seqlens=att_metadata.nsa_cache_seqlens,
            cu_seqlens_q=att_metadata.b1_cu_q_seq_len,
            cu_seqlens_k_new=att_metadata.b1_cu_nsa_seq_len,
            max_seqlen_q=att_metadata.max_q_seq_len,
            softmax_scale=config.softmax_scale,
            causal=False,
            out=out,
        )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if att_config.kv_cache_format != "bf16":
            raise NotImplementedError("FA3 NoPE sparse MLA decode supports only the bf16 cache")
        if att_config.topk is None:
            raise NotImplementedError("FA3 NoPE sparse MLA decode needs the AttConfig's topk")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        """用这份 AttConfig 跑一行 query 的 FA3 稀疏 MLA decode。"""
        from sgl_kernel.flash_attn import flash_attn_with_kvcache

        heads, rank = att_config.num_heads, att_config.kv_lora_rank
        topk = att_config.topk
        q_nope = torch.randn(1, heads, rank, dtype=att_config.dtype, device="cuda")
        kv = torch.randn(topk, 1, rank, dtype=att_config.dtype, device="cuda")
        out = torch.empty_like(q_nope)
        flash_attn_with_kvcache(
            q=None,
            qv=q_nope,
            k_cache=None,
            v_cache=kv.view(-1, 1, 1, rank),
            only_qv=True,
            page_table=torch.arange(topk, dtype=torch.int32, device="cuda").view(1, topk),
            cache_seqlens=torch.tensor([topk], dtype=torch.int32, device="cuda"),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            cu_seqlens_k_new=torch.tensor([0, topk], dtype=torch.int32, device="cuda"),
            max_seqlen_q=1,
            softmax_scale=att_config.softmax_scale,
            causal=False,
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
