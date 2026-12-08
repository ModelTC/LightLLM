"""FlashMLA sparse MLA: prefill over bf16 or packed FP8 caches and decode over packed FP8 caches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
from . import SparseMLADecodeAttInputs, SparseMLAAttConfig, SparseMLAPrefillAttInputs
from .utils import supports_flashmla_out
from .dsv32_indexer import build_dsv32_indexer_tensors, dsv32_ragged_reused_bytes


@dataclass(frozen=True)
class FP8SparseMLADecodeMetadata:
    """FlashMLA's tile scheduler metadata, filled on the step's first kernel call.

    ks, ke, lengths and ragged_mem_index are this step's indexer coordinates.
    """

    sched_meta: object
    ks: torch.Tensor
    ke: torch.Tensor
    lengths: torch.Tensor
    ragged_mem_index: torch.Tensor


class FP8SparseMLADecodeBackend(
    DecodeAttentionBackend[SparseMLAAttConfig, FP8SparseMLADecodeMetadata, SparseMLADecodeAttInputs]
):
    """direct_decode_topk_bound, when set, bounds the valid entries of every top-k row, which lets small
    CUDA graph steps over the "fp8_group64_e8m0" cache use a direct Triton kernel."""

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
        # 2048 pooled entries plus at most three kpool remainder entries fit the direct window.
        topk, kpool = att_config.topk, att_config.kpool
        self.direct_decode_topk_bound = topk + kpool - 1 if (topk, kpool) == (2048, 4) else None
        self._graph_sched_meta: dict[int, object] = {}
        self.max_decode_rows = build_info.max_decode_rows
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len
        self.max_seq_len = build_info.max_seq_len

    # --- 缓冲 ---
    def get_reused_buffer_bytes(self) -> int:
        return dsv32_ragged_reused_bytes(self)

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FP8SparseMLADecodeMetadata:
        """A CUDA graph step keeps the captured scheduler metadata per batch size."""
        import flash_mla
        from lightllm.common.basemodel.infer_struct import GraphMode

        if infer_state.graph_mode is not GraphMode.EAGER:
            key = infer_state.batch_size
            if key not in self._graph_sched_meta:
                self._graph_sched_meta[key] = flash_mla.get_mla_metadata()[0]
            sched_meta = self._graph_sched_meta[key]
        else:
            sched_meta = flash_mla.get_mla_metadata()[0]
        ks, ke, lengths, ragged_mem_index = build_dsv32_indexer_tensors(backend=self, infer_state=infer_state)
        return FP8SparseMLADecodeMetadata(
            sched_meta=sched_meta,
            ks=ks,
            ke=ke,
            lengths=lengths,
            ragged_mem_index=ragged_mem_index,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FP8SparseMLADecodeMetadata,
        att_inputs: SparseMLADecodeAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out with q_nope's shape; each request has one query row."""
        import flash_mla

        config, q_nope, packed = self.att_config, att_inputs.q_nope, att_inputs.kv_cache
        assert q_nope.shape[1] == config.num_heads and q_nope.dtype == config.dtype, "q does not match the att_config"
        indices = att_inputs.topk_cache_indices
        # FlashMLA reads indices shaped [rows, 1, topk].
        if indices.ndim == 2:
            indices = indices.unsqueeze(1)
        assert indices.shape[1] == 1, "FlashMLA sparse decode expects one query row per request"
        heads = q_nope.shape[1]

        if config.kv_cache_format == "fp8_group64_e8m0":
            from lightllm.common.attention.kernels.sparse_mla import fp8_group64_decode
            from lightllm.common.attention.kernels.sparse_mla.pad_query_heads import (
                pad_query_heads,
            )
            from lightllm.common.basemodel.infer_struct import GraphMode

            is_cuda_graph_capture = infer_state.graph_mode is GraphMode.CAPTURE
            if fp8_group64_decode.can_use_fp8_sparse_direct_decode(
                q_nope,
                packed,
                indices,
                config.kv_lora_rank,
                self.direct_decode_topk_bound,
                is_cuda_graph_capture=is_cuda_graph_capture,
            ):
                fp8_group64_decode.fp8_sparse_direct_decode(q_nope, packed, indices, config.softmax_scale, out=out)
                return out
            q = pad_query_heads(q_nope, is_cuda_graph_capture=is_cuda_graph_capture)
        else:
            q = torch.cat([q_nope, att_inputs.q_rope], dim=-1).unsqueeze(1).contiguous()

        # One cache slot per page, so the top-k indices address slots directly.
        kv = torch.as_strided(
            packed,
            size=(packed.shape[0], 1, 1, packed.shape[-1]),
            stride=(
                packed.stride(0),
                packed.shape[-1],
                packed.shape[-1],
                packed.stride(-1),
            ),
        )
        kernel = flash_mla.flash_mla_with_kvcache
        # Padded heads or an older FlashMLA leave the result in the kernel's own output.
        writes_out = q.shape[2] == heads and supports_flashmla_out(kernel=kernel)
        result, _ = kernel(
            q=q,
            k_cache=kv,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=config.kv_lora_rank,
            tile_scheduler_metadata=att_metadata.sched_meta,
            softmax_scale=config.softmax_scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices,
            **({"out": out.unsqueeze(1)} if writes_out else {}),
        )
        if not writes_out:
            out.copy_(result[:, 0, :heads])
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: SparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if att_config.kv_cache_format not in ("fp8_ds_mla", "fp8_group64_e8m0"):
            raise NotImplementedError("FlashMLA sparse decode supports only the packed FP8 caches")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: SparseMLAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one query row of this AttConfig through FlashMLA sparse decode."""
        import triton

        import flash_mla

        heads, rank, rope = (
            att_config.num_heads,
            att_config.kv_lora_rank,
            att_config.qk_rope_head_dim,
        )
        backend = cls(role=role, att_config=att_config, build_info=build_info, microbatch_index=0)
        q_nope = torch.randn(1, heads, rank, dtype=att_config.dtype, device="cuda")
        q_rope = torch.randn(1, heads, rope, dtype=att_config.dtype, device="cuda")
        direct = att_config.kv_cache_format == "fp8_group64_e8m0" and backend.direct_decode_topk_bound is not None
        if att_config.kv_cache_format == "fp8_group64_e8m0":
            packed = torch.zeros(4, 1, 584, dtype=torch.uint8, device="cuda")
            packed[:, :, 576:583] = 127
            index_width = (
                triton.cdiv(att_config.topk + att_config.kpool - 1, 128) * 128 if direct else (att_config.topk or 4)
            )
        else:
            packed = torch.zeros(4, 1, rank + 16 + rope * 2, dtype=torch.uint8, device="cuda")
            packed[:, :, rank : rank + 16].copy_(
                torch.ones(4, 1, 4, dtype=torch.float32, device="cuda").view(dtype=torch.uint8)
            )
            index_width = att_config.topk or 4
        indices = torch.full((1, index_width), -1, dtype=torch.int32, device="cuda")
        indices[:, 0] = 0
        out = torch.empty_like(q_nope)
        indexer = torch.empty(0, dtype=torch.int32, device="cuda")
        from types import SimpleNamespace
        from lightllm.common.basemodel.infer_struct import GraphMode

        infer_state = SimpleNamespace(graph_mode=GraphMode.CAPTURE if direct else GraphMode.EAGER)
        result = backend.forward(
            infer_state,
            FP8SparseMLADecodeMetadata(
                sched_meta=flash_mla.get_mla_metadata()[0],
                ks=indexer,
                ke=indexer,
                lengths=indexer,
                ragged_mem_index=indexer,
            ),
            SparseMLADecodeAttInputs(
                q_nope=q_nope,
                q_rope=q_rope,
                kv_cache=packed,
                topk_cache_indices=indices,
            ),
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(result).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
