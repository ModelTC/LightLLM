import weakref
from dataclasses import dataclass

import torch

from lightllm.models.qwen3_5.infer_struct import Qwen35InferStateInfo
from .triton_kernel.input_metadata import build_qwen4_decode_metadata, build_qwen4_prefill_metadata, gather_qsa_cos_sin


@dataclass(frozen=True)
class PackedBatchMetadata:
    """Qwen4-MoE 单步按请求分段打包后的批级位置与长度元数据。"""

    # 每段有效 query token 在打包输入中的起止偏移（[num_segments + 1]）。
    b1_cu_q_seq_len: torch.Tensor
    # 每段对应的请求槽位索引，无效/HOLD 填充段为 -1（[num_segments]）。
    active_rows: torch.Tensor
    # 每段最后一个 query token 的可见 KV 总长度（[num_segments]）。
    key_lengths: torch.Tensor
    # 每个 query token 对应的请求槽位索引，HOLD 位置为 HOLD_REQUEST_ID（[num_tokens]）。
    query_rows: torch.Tensor
    # 每个 query token 当前步的因果可见 KV 长度（[num_tokens]）。
    visible_lengths: torch.Tensor
    # 每个 query token 是否为有效非填充 token 的掩码（[num_tokens]）。
    token_mask: torch.Tensor

    @classmethod
    @torch.no_grad()
    def prepare(
        cls,
        requests,
        lengths,
        query_lengths,
        token_count: int,
        hold_request: int,
        segment_capacity=None,
        decode=False,
    ):
        if decode:
            return cls(*build_qwen4_decode_metadata(requests, lengths, hold_request))
        return cls(
            *build_qwen4_prefill_metadata(requests, lengths, query_lengths, token_count, hold_request, segment_capacity)
        )


class Qwen4MoeInferStateInfo(Qwen35InferStateInfo):
    def init_some_extra_state(self, model):
        self._qwen4_moe_model = weakref.ref(model)
        self.qwen4_moe_config = model.config
        self.engram_prefetch = None
        self.engram_embedding_row_ids = None
        self.qwen4_moe_segment_capacity = model.max_req_num + 1 if self.is_prefill else None
        self._prepare_qwen_state(model)

    def prepare_decode(self):
        model = self._qwen4_moe_model()
        if model.engram_prefetch is not None:
            rows = self.engram_embedding_row_ids
            layers = self.engram_layer_indices
            self.engram_prefetch = model.engram_prefetch.start(lambda layer: rows[layers[layer]])

    def _prepare_qwen_state(self, model):
        super().init_some_extra_state(model)
        metadata = PackedBatchMetadata.prepare(
            self.b_req_idx,
            self.b_seq_len,
            self.b_q_seq_len,
            self.input_ids.numel(),
            self.req_manager.HOLD_REQUEST_ID,
            segment_capacity=self.qwen4_moe_segment_capacity,
            decode=not self.is_prefill,
        )
        self.qwen4_b1_cu_q_seq_len = metadata.b1_cu_q_seq_len
        self.qwen4_active_req_idx = metadata.active_rows
        self.qwen4_active_kv_seq_len = metadata.key_lengths
        self.qwen4_q_req_idx = metadata.query_rows
        self.qwen4_q_kv_seq_len = metadata.visible_lengths
        self.qwen4_token_mask = metadata.token_mask

        rope = model.qsa_rope
        has_images = self.is_prefill and any(params.get("images") for params in (self.multimodal_params or ()))
        if has_images and self.position_ids.ndim == 2:
            self.qwen4_qsa_position_cos, self.qwen4_qsa_position_sin = gather_qsa_cos_sin(
                rope.cos_cached,
                rope.sin_cached,
                self.position_ids,
                mrope_section=rope.config.mrope_section,
                is_interleaved=rope.config.mrope_interleaved,
            )
        else:
            # Text and decode share the same position on all three axes.
            pos = self.position_ids[0] if self.position_ids.ndim == 2 else self.position_ids
            self.qwen4_qsa_position_cos = rope.cos_cached[pos]
            self.qwen4_qsa_position_sin = rope.sin_cached[pos]

        hasher = model.engram_hasher
        if hasher is not None:
            self.engram_layer_indices = hasher.layer_indices
            self.engram_embedding_row_ids = hasher.compute_embedding_row_ids(
                self.input_ids,
                self.mem_index,
                self.qwen4_q_kv_seq_len,
                self.qwen4_q_req_idx,
                self.req_manager.req_to_token_indexs,
            )
