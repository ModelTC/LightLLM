"""FA3 sparse decode over the selected rows of a packed NVFP4 cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, DecodeAttentionBackend
from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_selected import (
    nvfp4_selected_attention,
    prepare_selected_metadata,
    query_tile_size,
)
from . import NopeSparseMLAAttConfig, NopeSparseMLADecodeAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NopeNVFP4SparseMLADecodeMetadata:
    # Graph replay copies the two step-dependent tensors individually.
    cache_lengths: torch.Tensor
    scheduler_metadata: torch.Tensor
    scheduler_offsets: tuple[tuple[int, int], ...]


class NopeNVFP4SparseMLADecodeBackend(
    DecodeAttentionBackend[NopeSparseMLAAttConfig, NopeNVFP4SparseMLADecodeMetadata, NopeSparseMLADecodeAttInputs]
):
    def __init__(
        self, role: str, microbatch_index: int, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        super().__init__(role, microbatch_index, att_config, build_info)
        # The indexer appends the unfinished pool and rounds its output to 128 entries.
        self.width = -(-(att_config.topk + att_config.kpool - 1) // 128) * 128
        capacity = query_tile_size(build_info.max_decode_rows, self.width)
        self.page_table = torch.arange(capacity * self.width, device="cuda", dtype=torch.int32).view(
            capacity, self.width
        )
        self.cu_q = torch.arange(capacity + 1, device="cuda", dtype=torch.int32)

    def create_att_metadata(self, infer_state: InferStateInfo) -> NopeNVFP4SparseMLADecodeMetadata:
        # The GLM indexer emits complete pools followed by the unfinished tail,
        # then -1 padding. Compute the prefix length once for all sparse layers.
        lengths = infer_state.b_seq_len
        pool = self.att_config.kpool
        selected = ((lengths // pool * pool).clamp_max(self.att_config.topk) + lengths % pool).int()
        plan, offsets = prepare_selected_metadata(selected, self.att_config.num_heads, self.width, self.cu_q)
        return NopeNVFP4SparseMLADecodeMetadata(selected, plan, offsets)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NopeNVFP4SparseMLADecodeMetadata,
        att_inputs: NopeSparseMLADecodeAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        if not att_inputs.compact_prefix:
            return nvfp4_selected_attention(
                att_inputs.q_nope,
                att_inputs.kv_cache,
                att_inputs.topk_cache_indices.contiguous(),
                self.att_config.softmax_scale,
                out=out,
            )
        if att_inputs.topk_cache_indices.shape[-1] != self.width:
            raise ValueError("NVFP4 decode needs the padded width used to plan the scheduler")
        return nvfp4_selected_attention(
            att_inputs.q_nope,
            att_inputs.kv_cache,
            att_inputs.topk_cache_indices,
            self.att_config.softmax_scale,
            cache_lengths=att_metadata.cache_lengths,
            page_table=self.page_table,
            cu_q=self.cu_q,
            scheduler_metadata=att_metadata.scheduler_metadata,
            scheduler_offsets=att_metadata.scheduler_offsets,
            out=out,
        )

    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if att_config.kv_cache_format != "nvfp4":
            raise NotImplementedError("NVFP4 sparse decode requires an NVFP4 cache")
        if att_config.dtype != torch.bfloat16 or att_config.kv_lora_rank != 512 or att_config.topk is None:
            raise NotImplementedError("NVFP4 decode requires BF16, 512 latent channels and a topk bound")

    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        from types import SimpleNamespace

        backend = cls(role, 0, att_config, build_info)
        infer = SimpleNamespace(b_seq_len=torch.ones(1, device="cuda", dtype=torch.int32))
        q = torch.randn(1, att_config.num_heads, 512, dtype=torch.bfloat16, device="cuda")
        packed = torch.zeros(1, 1, 288, dtype=torch.uint8, device="cuda")
        indices = torch.full((1, backend.width), -1, dtype=torch.int32, device="cuda")
        indices[:, 0] = 0
        inputs = NopeSparseMLADecodeAttInputs(q, packed, indices, compact_prefix=True)
        out = backend.forward(infer, backend.create_att_metadata(infer), inputs, out=torch.empty_like(q))
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
