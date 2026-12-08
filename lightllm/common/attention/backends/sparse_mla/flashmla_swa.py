"""FlashMLA sparse attention over a sliding-window cache plus an optional compressed cache (DeepSeek V4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from . import SWASparseMLAAttConfig, SWASparseMLAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FlashMLASWAMetadata:
    """FlashMLA scheduler metadata of the group's compress ratio, filled on the step's first kernel call.

    A step being captured also carries a second one, so warm-up runs do not fill it and its planning
    kernels are recorded in the graph to run again on every replay.
    """

    sched_meta: object
    capture_sched_meta: Optional[object] = None


class FlashMLASWAPrefillBackend(
    PrefillAttentionBackend[SWASparseMLAAttConfig, FlashMLASWAMetadata, SWASparseMLAAttInputs]
):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashMLASWAMetadata:
        """Prepare scheduler objects whose GPU planning runs at the first kernel call."""
        import flash_mla
        from lightllm.common.basemodel.infer_struct import GraphMode

        will_capture = infer_state.graph_mode is GraphMode.CAPTURE
        return FlashMLASWAMetadata(
            sched_meta=flash_mla.get_mla_metadata()[0],
            capture_sched_meta=flash_mla.get_mla_metadata()[0] if will_capture else None,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FlashMLASWAMetadata,
        att_inputs: SWASparseMLAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [rows, num_heads, v_head_dim], written by FlashMLA in place."""
        import flash_mla

        att_config = self.att_config
        assert att_inputs.q.shape[1] == att_config.num_heads, "q does not match the att_config"
        assert (att_inputs.compressed_cache is not None) == (att_config.compress_ratio != 0)
        assert (att_inputs.sink_logits is not None) == att_config.has_sinks
        sched_meta = att_metadata.sched_meta
        if att_metadata.capture_sched_meta is not None and torch.cuda.is_current_stream_capturing():
            sched_meta = att_metadata.capture_sched_meta
        flash_mla.flash_mla_with_kvcache(
            q=att_inputs.q.unsqueeze(1),
            k_cache=att_inputs.swa_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=att_config.v_head_dim,
            tile_scheduler_metadata=sched_meta,
            num_splits=None,
            softmax_scale=att_config.softmax_scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=att_inputs.swa_indices,
            attn_sink=att_inputs.sink_logits,
            topk_length=att_inputs.swa_lengths,
            extra_k_cache=att_inputs.compressed_cache,
            extra_indices_in_kvcache=att_inputs.compressed_indices,
            extra_topk_length=att_inputs.compressed_lengths,
            out=out.unsqueeze(1),
        )
        return out

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls,
        role: str,
        att_config: SWASparseMLAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        """Run one query row of this AttConfig through FlashMLA sliding-window sparse attention."""
        import flash_mla

        heads, rank = att_config.num_heads, att_config.v_head_dim
        # One FP8/E8M0 page: token data, then one E8M0 scale byte-group per token.
        page_tokens, data_bytes, kv_bytes = 128, 576, 584
        packed_bytes = ((page_tokens * kv_bytes + data_bytes - 1) // data_bytes) * data_bytes
        packed = torch.zeros(1, packed_bytes, dtype=torch.uint8, device="cuda")
        packed[:, page_tokens * data_bytes : page_tokens * kv_bytes].view(page_tokens, 8)[:, :7] = 127
        swa_cache = packed[:, : page_tokens * kv_bytes].view(1, page_tokens, 1, kv_bytes)
        indices = torch.full((1, 1, page_tokens), -1, dtype=torch.int32, device="cuda")
        indices[:, :, 0] = 0
        lengths = torch.ones(1, dtype=torch.int32, device="cuda")
        compressed_cache = compressed_indices = compressed_lengths = None
        if att_config.compress_ratio != 0:
            entries = 256 // att_config.compress_ratio
            extra_bytes = ((entries * kv_bytes + data_bytes - 1) // data_bytes) * data_bytes
            extra = torch.zeros(1, extra_bytes, dtype=torch.uint8, device="cuda")
            extra[:, entries * data_bytes : entries * kv_bytes].view(entries, 8)[:, :7] = 127
            compressed_cache = extra[:, : entries * kv_bytes].view(1, entries, 1, kv_bytes)
            compressed_indices = indices.clone()
            compressed_lengths = lengths.clone()
        out = torch.empty(1, heads, rank, dtype=att_config.dtype, device="cuda")
        from types import SimpleNamespace

        cls(role=role, att_config=att_config, build_info=build_info, microbatch_index=0).forward(
            SimpleNamespace(),
            FlashMLASWAMetadata(sched_meta=flash_mla.get_mla_metadata()[0]),
            SWASparseMLAAttInputs(
                q=torch.randn(1, heads, rank, dtype=att_config.dtype, device="cuda"),
                swa_cache=swa_cache,
                swa_indices=indices,
                swa_lengths=lengths,
                compressed_cache=compressed_cache,
                compressed_indices=compressed_indices,
                compressed_lengths=compressed_lengths,
                sink_logits=torch.zeros(heads, dtype=torch.float32, device="cuda") if att_config.has_sinks else None,
            ),
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")


class FlashMLASWADecodeBackend(
    DecodeAttentionBackend[SWASparseMLAAttConfig, FlashMLASWAMetadata, SWASparseMLAAttInputs]
):
    """Decode runs the same FlashMLA kernel as prefill; only the registered phase differs."""

    create_att_metadata = FlashMLASWAPrefillBackend.create_att_metadata
    forward = FlashMLASWAPrefillBackend.forward

    # --- 机器检查 ---
    check_runtime_available = FlashMLASWAPrefillBackend.check_runtime_available
