import weakref
from dataclasses import dataclass

import torch

from lightllm.models.qwen3_5.infer_struct import Qwen35InferStateInfo
from .triton_kernel.input_metadata import build_qwen4_decode_metadata, build_qwen4_prefill_metadata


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


class Qwen4MoeInferStateInfo(Qwen35InferStateInfo):
    def init_some_extra_state(self, model):
        self._qwen4_moe_model = weakref.ref(model)
        self.qwen4_moe_config = model.config
        self.engram_prefetch = None
        self.engram_embedding_row_ids = None
        self.qsa_batch = None
        self.qwen4_moe_segment_capacity = model.max_req_num + 1 if self.is_prefill else None
        self.qwen4_moe_speculative = not self.is_prefill and model.args.mtp_step > 0
        self._prepare_qwen_state(model)

    def prepare_decode(self):
        model = self._qwen4_moe_model()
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
        from lightllm.common.attention.backends.qsa.utils import build_qsa_batch, publish_qsa_batch

        publish_qsa_batch(
            infer_state=self,
            batch=build_qsa_batch(
                infer_state=self,
                compress_ratio=ratio,
                token_budget=config["indexer_budget"],
            ),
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
        self._share_cuda_graph_tensors()

    def _share_cuda_graph_tensors(self) -> None:
        """把这一步的张量挂到 infer state 上，供基类拷进已捕获的 buffer。

        metadata 和 QSABatch 持有同一块存储。回放时基类按张量字段 copy_，图里的 kernel 读到新数据。
        """
        metadata = self.qwen4_moe_metadata
        self.qwen4_packed_b1_cu_q_seq_len = metadata.b1_cu_q_seq_len
        self.qwen4_active_rows = metadata.active_rows
        self.qwen4_key_lengths = metadata.key_lengths
        self.qwen4_query_rows = metadata.query_rows
        self.qwen4_visible_lengths = metadata.visible_lengths
        self.qwen4_token_mask = metadata.token_mask
        batch = self.qsa_batch
        self.qwen4_qsa_position_cos = batch.position_cos
        self.qwen4_qsa_position_sin = batch.position_sin
        self.qwen4_qsa_b_att_seq_len = batch.b_att_seq_len
        histories = self.qwen4_moe_ple_histories
        if not histories:
            self.qwen4_ple_history = None
            return
        self.qwen4_ple_history = torch.stack(tuple(histories.values()))
        self.qwen4_moe_ple_histories = {layer: self.qwen4_ple_history[index] for index, layer in enumerate(histories)}
