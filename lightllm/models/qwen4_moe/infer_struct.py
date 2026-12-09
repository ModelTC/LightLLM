import weakref
from dataclasses import dataclass

import torch

from lightllm.common.basemodel.attention.qsa.fa3 import QSABatch
from lightllm.common.basemodel.infer_struct import GraphMode
from lightllm.models.qwen3_5.infer_struct import Qwen35InferStateInfo
from .triton_kernel.input_metadata import build_qwen4_decode_metadata, build_qwen4_prefill_metadata, combine_mrope


@dataclass(frozen=True)
class PackedBatchMetadata:
    # Each pair of adjacent offsets delimits a segment of packed query tokens.
    b1_cu_q_seq_len: torch.Tensor
    active_rows: torch.Tensor
    key_lengths: torch.Tensor
    query_rows: torch.Tensor
    visible_lengths: torch.Tensor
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

    def copy_from(self, other: "PackedBatchMetadata"):
        self.b1_cu_q_seq_len.copy_(other.b1_cu_q_seq_len, non_blocking=True)
        self.active_rows.copy_(other.active_rows, non_blocking=True)
        self.key_lengths.copy_(other.key_lengths, non_blocking=True)
        self.query_rows.copy_(other.query_rows, non_blocking=True)
        self.visible_lengths.copy_(other.visible_lengths, non_blocking=True)
        self.token_mask.copy_(other.token_mask, non_blocking=True)


class Qwen4MoeInferStateInfo(Qwen35InferStateInfo):
    def init_some_extra_state(self, model):
        self._qwen4_moe_model = weakref.ref(model)
        self.qwen4_moe_config = model.config
        self.engram_prefetch = None
        self.engram_embedding_row_ids = None
        self.qsa_batch = None
        self.qwen4_moe_segment_capacity = model.max_req_num + 1 if self.is_prefill else None
        self.qwen4_moe_speculative = not self.is_prefill and model.args.mtp_step > 0
        self._decode_metadata_in_graph = not self.is_prefill and self.graph_mode is not GraphMode.EAGER
        if not self._decode_metadata_in_graph:
            self._prepare_qwen_state(model)

    def prepare_decode(self):
        model = self._qwen4_moe_model()
        if self._decode_metadata_in_graph:
            self._prepare_qwen_state(model)
            if self.decode_att_state is not None:
                # Graph warmup shallow-copies InferState. Bind QSA to this copy and its metadata.
                self.decode_att_state = self.decode_att_state.backend.create_att_decode_state(self)
                self.decode_att_state.init_state()
        if model.engram_prefetch is not None:
            rows = self.engram_embedding_row_ids
            layers = self.engram_layer_indices
            self.engram_prefetch = model.engram_prefetch.start(lambda layer: rows[:, layers[layer]])

    def _prepare_qwen_state(self, model):
        super().init_some_extra_state(model)
        config = self.qwen4_moe_config
        ratio = config["indexer_compress_ratio"]
        self.qwen4_moe_metadata = PackedBatchMetadata.prepare(
            self.b_req_idx,
            self.b_seq_len,
            self.b_q_seq_len,
            self.input_ids.numel(),
            self.req_manager.HOLD_REQUEST_ID,
            segment_capacity=self.qwen4_moe_segment_capacity,
            decode=not self.is_prefill,
        )
        rope = next(layer.rope for layer in model.layers_infer if layer.rope is not None)
        cos, sin = combine_mrope(rope.cos_cached, rope.sin_cached, self.position_ids, rope.config.mrope_section)
        self.qsa_batch = QSABatch.from_metadata(
            self.qwen4_moe_metadata,
            self.req_manager.req_to_token_indexs,
            self.mem_index,
            cos,
            sin,
            ratio,
            config["indexer_budget"],
        )

        self.qwen4_moe_ple_histories = {}
        hasher = model.engram_hasher
        if hasher is not None:
            metadata = self.qwen4_moe_metadata
            self.engram_layer_indices = hasher.layer_indices
            self.engram_embedding_row_ids = hasher.compute_embedding_row_ids(
                self.input_ids,
                self.mem_index,
                metadata.visible_lengths,
                metadata.query_rows,
                self.req_manager.req_to_token_indexs,
            )
            self.qwen4_moe_ple_state = self.att_state_manager.main_qwen4_ple_state
            self.qwen4_moe_ple_histories = self.qwen4_moe_ple_state.gather_histories(
                metadata, reset_empty_prefix=self.is_prefill
            )

    def _copy_qwen_state(self, new_state):
        self.qwen4_moe_metadata.copy_from(new_state.qwen4_moe_metadata)
        old, new = self.qsa_batch, new_state.qsa_batch
        old.cos.copy_(new.cos, non_blocking=True)
        old.sin.copy_(new.sin, non_blocking=True)
        old.cache_seqlens.copy_(new.cache_seqlens, non_blocking=True)
        if self.engram_embedding_row_ids is not None:
            self.engram_embedding_row_ids.copy_(new_state.engram_embedding_row_ids, non_blocking=True)
        for layer, conv_input_history in self.qwen4_moe_ple_histories.items():
            conv_input_history.copy_(new_state.qwen4_moe_ple_histories[layer], non_blocking=True)

    def copy_for_cuda_graph(self, new_infer_state):
        super().copy_for_cuda_graph(new_infer_state)
        if not self._decode_metadata_in_graph:
            self._copy_qwen_state(new_infer_state)

    def copy_for_prefill_cuda_graph(self, new_infer_state):
        super().copy_for_prefill_cuda_graph(new_infer_state)
        self._copy_qwen_state(new_infer_state)
