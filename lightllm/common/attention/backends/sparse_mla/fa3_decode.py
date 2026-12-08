"""FA3 sparse MLA: the top-k cache slots serve as a one-token-per-page page table.

Decode covers bf16 caches, with or without rotary channels; prefill covers GLM-5's packed FP8 cache,
which it dequantizes chunk by chunk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from . import SparseMLADecodeAttInputs, SparseMLAAttConfig, SparseMLAPrefillAttInputs
from .dsv32_indexer import build_dsv32_indexer_tensors, dsv32_ragged_reused_bytes

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FA3SparseMLADecodeMetadata:
    """nsa_cache_seqlens is the number of selected slots each request reads, shape [batch].
    b1_cu_nsa_seq_len is its int32 prefix sum, shape [batch + 1], and b1_cu_q_seq_len the query offsets.

    ks, ke, lengths and ragged_mem_index are this step's indexer coordinates.
    """

    nsa_cache_seqlens: torch.Tensor
    b1_cu_q_seq_len: torch.Tensor
    b1_cu_nsa_seq_len: torch.Tensor
    max_q_seq_len: int
    ks: torch.Tensor
    ke: torch.Tensor
    lengths: torch.Tensor
    ragged_mem_index: torch.Tensor


class FA3SparseMLADecodeBackend(
    DecodeAttentionBackend[SparseMLAAttConfig, FA3SparseMLADecodeMetadata, SparseMLADecodeAttInputs]
):
    """The AttConfig's causal is the kernel's mask mode, which does not change one-row decode."""

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: SparseMLAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.max_decode_rows = build_info.max_decode_rows
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len
        self.max_seq_len = build_info.max_seq_len

    # --- 缓冲 ---
    def get_reused_buffer_bytes(self) -> int:
        return dsv32_ragged_reused_bytes(self)

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3SparseMLADecodeMetadata:
        """An indexer that scores pools of kpool keys selects whole pools within the top-k width plus the
        newest partial pool.
        """
        lengths, topk, kpool = (
            infer_state.b_seq_len,
            self.att_config.topk,
            self.att_config.kpool,
        )
        topk = torch.full((infer_state.batch_size,), topk, dtype=lengths.dtype, device=lengths.device)
        if kpool == 1:
            cache_seqlens = torch.minimum(topk, lengths)
        else:
            cache_seqlens = torch.minimum(lengths // kpool * kpool, topk) + lengths % kpool
        padded = torch.zeros(infer_state.batch_size + 1, dtype=torch.int32, device=lengths.device)
        padded[1:].copy_(cache_seqlens, non_blocking=True)
        cu_seqlens_k = padded.cumsum(dim=0, dtype=torch.int32)
        ks, ke, lengths, ragged_mem_index = build_dsv32_indexer_tensors(backend=self, infer_state=infer_state)
        return FA3SparseMLADecodeMetadata(
            nsa_cache_seqlens=cache_seqlens,
            b1_cu_q_seq_len=infer_state.b1_cu_q_seq_len,
            b1_cu_nsa_seq_len=cu_seqlens_k,
            max_q_seq_len=infer_state.max_q_seq_len,
            ks=ks,
            ke=ke,
            lengths=lengths,
            ragged_mem_index=ragged_mem_index,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FA3SparseMLADecodeMetadata,
        att_inputs: SparseMLADecodeAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out with q_nope's shape."""
        from sgl_kernel.flash_attn import flash_attn_with_kvcache

        config, q_nope = self.att_config, att_inputs.q_nope
        assert q_nope.shape[1] == config.num_heads, "q does not match the att_config"
        kv, rank, rope = (
            att_inputs.kv_cache,
            config.kv_lora_rank,
            config.qk_rope_head_dim,
        )
        selected = dict(
            page_table=att_inputs.topk_cache_indices,
            cache_seqlens=att_metadata.nsa_cache_seqlens,
            cu_seqlens_q=att_metadata.b1_cu_q_seq_len,
            cu_seqlens_k_new=att_metadata.b1_cu_nsa_seq_len,
            max_seqlen_q=att_metadata.max_q_seq_len,
            softmax_scale=config.softmax_scale,
            causal=config.causal,
            out=out,
        )
        if rope == 0:
            # NoPE: only_qv attends with the latent query and cache alone.
            flash_attn_with_kvcache(
                q=None,
                qv=q_nope,
                k_cache=None,
                v_cache=kv.view(-1, 1, 1, rank),
                only_qv=True,
                **selected,
            )
        else:
            flash_attn_with_kvcache(
                q=att_inputs.q_rope,
                k_cache=kv[:, :, rank:].view(-1, 1, 1, rope),
                v_cache=kv[:, :, :rank].view(-1, 1, 1, rank),
                qv=q_nope,
                **selected,
            )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: SparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if att_config.kv_cache_format != "bf16":
            raise NotImplementedError("FA3 sparse MLA decode supports only the bf16 cache")
        if att_config.topk is None:
            raise NotImplementedError("FA3 sparse MLA decode needs the AttConfig's topk")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: SparseMLAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one query row of this AttConfig through FA3 sparse MLA decode."""
        from sgl_kernel.flash_attn import flash_attn_with_kvcache

        heads, rank, rope = (
            att_config.num_heads,
            att_config.kv_lora_rank,
            att_config.qk_rope_head_dim,
        )
        topk = att_config.topk
        q_nope = torch.randn(1, heads, rank, dtype=att_config.dtype, device="cuda")
        kv = torch.randn(topk, 1, rank + rope, dtype=att_config.dtype, device="cuda")
        page_table = torch.arange(topk, dtype=torch.int32, device="cuda").view(1, topk)
        selected = dict(
            page_table=page_table,
            cache_seqlens=torch.tensor([topk], dtype=torch.int32, device="cuda"),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            cu_seqlens_k_new=torch.tensor([0, topk], dtype=torch.int32, device="cuda"),
            max_seqlen_q=1,
            softmax_scale=att_config.softmax_scale,
            causal=att_config.causal,
            out=torch.empty_like(q_nope),
        )
        if rope == 0:
            flash_attn_with_kvcache(
                q=None,
                qv=q_nope,
                k_cache=None,
                v_cache=kv.view(-1, 1, 1, rank),
                only_qv=True,
                **selected,
            )
        else:
            flash_attn_with_kvcache(
                q=torch.randn(1, heads, rope, dtype=att_config.dtype, device="cuda"),
                k_cache=kv[:, :, rank:].view(-1, 1, 1, rope),
                v_cache=kv[:, :, :rank].view(-1, 1, 1, rank),
                qv=q_nope,
                **selected,
            )
        torch.cuda.synchronize()
        if not torch.isfinite(selected["out"]).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
