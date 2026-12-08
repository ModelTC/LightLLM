"""FlashMLA CxSWA prefill。x 是 compress_ratio，见 cx_swa 包说明。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from . import CxSWAAttConfig, CxSWAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FlashMLACxSWAPrefillMetadata:
    """这一组 compress ratio 的 FlashMLA scheduler metadata。"""

    # 第一次 kernel 调用时填好。
    sched_meta: object
    # 正在捕获的步再带一份。预热不填它，plan kernel 记进图里，每次回放再跑。
    capture_sched_meta: Optional[object] = None


class FlashMLACxSWAPrefillBackend(
    PrefillAttentionBackend[CxSWAAttConfig, FlashMLACxSWAPrefillMetadata, CxSWAAttInputs]
):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashMLACxSWAPrefillMetadata:
        """准备 scheduler 对象。GPU 上的 plan 在第一次 kernel 调用时跑。"""
        import flash_mla
        from lightllm.common.basemodel.infer_struct import GraphMode

        will_capture = infer_state.graph_mode is GraphMode.CAPTURE
        return FlashMLACxSWAPrefillMetadata(
            sched_meta=flash_mla.get_mla_metadata()[0],
            capture_sched_meta=flash_mla.get_mla_metadata()[0] if will_capture else None,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FlashMLACxSWAPrefillMetadata,
        att_inputs: CxSWAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入 out 并返回。形状 [rows, num_heads, v_head_dim]，由 FlashMLA 原地写入。"""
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
        att_config: CxSWAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        """用这份 AttConfig 跑一行 query 的 FlashMLA 滑窗稀疏 attention。"""
        import flash_mla

        heads, rank = att_config.num_heads, att_config.v_head_dim
        # 一页 FP8/E8M0：先是 token 数据，每个 token 再跟一组 E8M0 scale 字节。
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
            FlashMLACxSWAPrefillMetadata(sched_meta=flash_mla.get_mla_metadata()[0]),
            CxSWAAttInputs(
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
