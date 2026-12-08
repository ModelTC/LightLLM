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
class FA3SparseMLAPrefillMetadata:
    """The step's requests: request i's keys start at cu_kv_seq_len[i] of the step's ragged key layout and
    its queries at cu_q_seq_len[i]; total_token_num is the number of keys over all requests.
    """

    req_to_token_indexs: torch.Tensor
    b_req_idx: torch.Tensor
    total_token_num: int
    cu_kv_seq_len: torch.Tensor
    cu_q_seq_len: torch.Tensor


@dataclass(frozen=True)
class FA3SparseMLADecodeMetadata:
    """cache_seqlens is the number of selected slots each request reads; cu_seqlens_k is its int32
    prefix sum and cu_seqlens_q the int32 query offsets.

    ks, ke, lengths and ragged_mem_index are this step's indexer coordinates.
    """

    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    ks: torch.Tensor
    ke: torch.Tensor
    lengths: torch.Tensor
    ragged_mem_index: torch.Tensor


class FA3SparseMLAPrefillBackend(
    PrefillAttentionBackend[SparseMLAAttConfig, FA3SparseMLAPrefillMetadata, SparseMLAPrefillAttInputs]
):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3SparseMLAPrefillMetadata:
        return FA3SparseMLAPrefillMetadata(
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            total_token_num=infer_state.total_token_num,
            cu_kv_seq_len=infer_state.b1_cu_kv_seq_len,
            cu_q_seq_len=infer_state.b1_cu_q_seq_len,
        )

    @torch.no_grad()
    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FA3SparseMLAPrefillMetadata,
        att_inputs: SparseMLAPrefillAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [query_tokens, num_heads, kv_lora_rank].

        The step's keys (cached history dequantized next to current_kv) are gathered in chunks into
        the workspace; each chunk's partial attention merges into the output in FP32.
        """
        import triton
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
        from lightllm.common.attention.kernels.sparse_mla.fp8_group64_prefill import (
            _gather_prefill_kv_kernel,
            _compact_topk_indices_kernel,
            _merge_att_output_kernel,
        )

        q, packed_kv = att_inputs.q, att_inputs.kv_cache
        current_kv, topk_token_positions = (
            att_inputs.current_kv,
            att_inputs.topk_token_positions,
        )
        assert current_kv is not None and topk_token_positions is not None and att_inputs.q_kv_start_loc is not None
        buffers = att_inputs.fp8_workspace
        if buffers is None:
            raise ValueError("FA3 sparse MLA prefill requires the reserved FP8 workspace")
        q_token_num, q_head_num, _ = q.shape
        topk_size = topk_token_positions.shape[1]
        assert q_token_num <= buffers["chunk_cache_seqlens"].numel()
        assert topk_size <= buffers["chunk_topk_indices"].shape[1]

        # The workspace, viewed at this step's sizes.
        gathered_kv = buffers["gathered_kv"]
        chunk_topk_indices = buffers["chunk_topk_indices"].view(-1)[: q_token_num * topk_size]
        chunk_topk_indices = chunk_topk_indices.view(q_token_num, topk_size)
        chunk_cache_seqlens = buffers["chunk_cache_seqlens"][:q_token_num]
        cu_seqlens_q = buffers["cu_seqlens_q"][: q_token_num + 1]

        req_to_token_indexs, b_req_idx = (
            att_metadata.req_to_token_indexs,
            att_metadata.b_req_idx,
        )
        total_token_num = att_metadata.total_token_num
        has_history = total_token_num > q_token_num
        if not has_history and current_kv.stride(-1) != 1:
            current_kv = current_kv.contiguous()
        gather_chunk_size = min(gathered_kv.shape[0], total_token_num)
        # One chunk writes out directly; several merge their outputs in FP32 first.
        single_chunk = gather_chunk_size >= total_token_num

        output = softmax_lse = None
        for chunk_start in range(0, total_token_num, gather_chunk_size):
            chunk_token_num = min(gather_chunk_size, total_token_num - chunk_start)
            if has_history:
                _gather_prefill_kv_kernel[(chunk_token_num // 2 + b_req_idx.numel(),)](
                    packed_kv,
                    current_kv,
                    gathered_kv,
                    req_to_token_indexs,
                    b_req_idx,
                    att_metadata.cu_kv_seq_len,
                    att_metadata.cu_q_seq_len,
                    chunk_start,
                    chunk_token_num,
                    packed_kv.stride(0),
                    current_kv.stride(0),
                    current_kv.stride(2),
                    req_to_token_indexs_stride_b=req_to_token_indexs.stride(0),
                    req_to_token_indexs_stride_s=req_to_token_indexs.stride(1),
                    batch_size=b_req_idx.numel(),
                    BLOCK_ROWS=2,
                    num_warps=2,
                )
                chunk_kv = gathered_kv[:chunk_token_num].view(-1, 1, 1, 512)
            else:
                # The step's own keys already form the complete request layout.
                chunk_kv = current_kv[chunk_start : chunk_start + chunk_token_num].view(-1, 1, 1, 512)
            _compact_topk_indices_kernel[(q_token_num,)](
                topk_token_positions,
                att_inputs.q_kv_start_loc,
                chunk_topk_indices,
                chunk_cache_seqlens,
                chunk_start,
                chunk_start + chunk_token_num,
                topk_token_positions.stride(0),
                topk_token_positions.stride(1),
                TOPK=topk_size,
                BLOCK=triton.next_power_of_2(topk_size),
            )
            chunk_output, chunk_softmax_lse, *_ = flash_attn_with_kvcache(
                # only_qv ignores Q/K; these views avoid allocating placeholder tensors.
                q=q[..., :64],
                k_cache=chunk_kv[..., :64],
                qv=q,
                v_cache=chunk_kv,
                page_table=chunk_topk_indices,
                cache_seqlens=chunk_cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=1,
                softmax_scale=self.att_config.softmax_scale,
                causal=False,
                only_qv=True,
                num_splits=1,
                return_softmax_lse=True,
                out=out if single_chunk else None,
            )
            if chunk_start == 0:
                output, softmax_lse = chunk_output, chunk_softmax_lse
            else:
                # Keep the online reduction in FP32 across all remaining chunks.
                output = output.float()
                _merge_att_output_kernel[(q_token_num, triton.cdiv(q_head_num, 4))](
                    output,
                    softmax_lse,
                    chunk_output,
                    chunk_softmax_lse,
                    chunk_softmax_lse.stride(1),
                    chunk_softmax_lse.stride(0),
                    q_head_num=q_head_num,
                    q_token_num=q_token_num,
                    BLOCK_HEADS=4,
                )
            del chunk_output, chunk_softmax_lse
        if not single_chunk:
            out.copy_(output)
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: SparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if att_config.kv_cache_format != "fp8_group64_e8m0" or att_config.qk_rope_head_dim != 0:
            raise NotImplementedError("FA3 sparse MLA prefill supports only the NoPE fp8_group64_e8m0 cache")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: SparseMLAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one request with no cached prefix through FA3 sparse MLA prefill."""
        tokens, heads, rank = 2, att_config.num_heads, att_config.kv_lora_rank
        topk = att_config.topk or 4
        q = torch.randn(tokens, heads, rank, dtype=att_config.dtype, device="cuda")
        current_kv = torch.randn(tokens, 1, rank, dtype=att_config.dtype, device="cuda")
        positions = torch.full((tokens, topk), -1, dtype=torch.int32, device="cuda")
        positions[:, : min(tokens, topk)] = torch.arange(min(tokens, topk), dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        from types import SimpleNamespace

        cls(role=role, att_config=att_config, build_info=build_info, microbatch_index=0).forward(
            SimpleNamespace(),
            FA3SparseMLAPrefillMetadata(
                req_to_token_indexs=torch.zeros(1, tokens, dtype=torch.int32, device="cuda"),
                b_req_idx=torch.zeros(1, dtype=torch.int32, device="cuda"),
                total_token_num=tokens,
                cu_kv_seq_len=torch.tensor([0, tokens], dtype=torch.int32, device="cuda"),
                cu_q_seq_len=torch.tensor([0, tokens], dtype=torch.int32, device="cuda"),
            ),
            SparseMLAPrefillAttInputs(
                q=q,
                kv_cache=current_kv,
                topk_cache_indices=positions,
                topk_token_positions=positions,
                current_kv=current_kv,
                q_kv_start_loc=torch.zeros(tokens, dtype=torch.int32, device="cuda"),
                fp8_workspace={
                    "gathered_kv": torch.empty(tokens, 1, rank, dtype=att_config.dtype, device="cuda"),
                    "chunk_topk_indices": torch.empty(tokens, topk, dtype=torch.int32, device="cuda"),
                    "chunk_cache_seqlens": torch.empty(tokens, dtype=torch.int32, device="cuda"),
                    "cu_seqlens_q": torch.arange(tokens + 1, dtype=torch.int32, device="cuda"),
                },
            ),
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")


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
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=infer_state.b1_cu_q_seq_len,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=infer_state.max_q_seq_len,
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
            cache_seqlens=att_metadata.cache_seqlens,
            cu_seqlens_q=att_metadata.cu_seqlens_q,
            cu_seqlens_k_new=att_metadata.cu_seqlens_k,
            max_seqlen_q=att_metadata.max_seqlen_q,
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
