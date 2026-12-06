"""FlashMLA sparse attention over a sliding-window cache plus an optional compressed cache (DeepSeek V4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import AttentionBuildInfo, DecodeAttentionBackend, PrefillAttentionBackend
from lightllm.common.basemodel.infer_struct import GraphMode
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
    # --- 类方法 ---
    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: SWASparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        from lightllm.utils.backend_validator import (
            _validate_flashmla_sparse,
            raise_unless_available,
        )

        raise_unless_available(*_validate_flashmla_sparse())

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "flashmla_swa_sparse_mla_prefill"

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashMLASWAMetadata:
        """Prepare scheduler objects whose GPU planning runs at the first kernel call."""
        import flash_mla

        will_capture = infer_state.graph_mode is GraphMode.CAPTURE
        return FlashMLASWAMetadata(
            sched_meta=flash_mla.get_mla_metadata()[0],
            capture_sched_meta=flash_mla.get_mla_metadata()[0] if will_capture else None,
        )

    def forward(
        self,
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


class FlashMLASWADecodeBackend(
    DecodeAttentionBackend[SWASparseMLAAttConfig, FlashMLASWAMetadata, SWASparseMLAAttInputs]
):
    """Decode runs the same FlashMLA kernel as prefill; only the registered phase differs."""

    check_runtime_available = FlashMLASWAPrefillBackend.check_runtime_available
    create_att_metadata = FlashMLASWAPrefillBackend.create_att_metadata
    forward = FlashMLASWAPrefillBackend.forward

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "flashmla_swa_sparse_mla_decode"
