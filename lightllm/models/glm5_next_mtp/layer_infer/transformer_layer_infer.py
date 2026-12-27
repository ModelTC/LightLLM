from lightllm.common.basemodel.prefill_cuda_graph import eager_on_prefill_graph
from lightllm.models.glm5_next.layer_infer.transformer_layer_infer import Glm5NextTransformerLayerInfer


class Glm5NextMTPTransformerLayerInfer(Glm5NextTransformerLayerInfer):
    def context_forward(self, input_embeddings, infer_state, layer_weight):
        if not getattr(infer_state, "prefill_kv_only", False):
            return super().context_forward(input_embeddings, infer_state, layer_weight)

        normed = self._att_norm(input_embeddings, infer_state, layer_weight)
        hidden, _, kv = self._project_sparse_qkv_a(normed, infer_state, layer_weight)
        infer_state.mtp_draft_input_hiddens = None
        self._post_cache_kv(self._normalize_sparse_kv(kv, layer_weight), infer_state, layer_weight)
        self._write_k_pools(
            hidden_states=hidden,
            infer_state=infer_state,
            layer_weight=layer_weight,
        )
        # BaseModel pads empty ranks to at least one row. An empty result marks
        # the discarded draft output for our post layer without retaining hiddens.
        return input_embeddings.new_empty((0, self.embed_dim_))

    @eager_on_prefill_graph
    def _write_k_pools(self, hidden_states, infer_state, layer_weight) -> None:
        # compress_pools 依赖动态 batch_size、b_req_idx/b1_cu_q_seq_len 及 att_metadata.query_rows，
        # 必须在 Prefill CUDA Graph 图外使用当步最新 infer_state 执行。
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase="prefill",
            logical_layer_id=self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        self.indexer.write_k_pools(
            hidden_states=hidden_states,
            infer_state=infer_state,
            layer_weight=layer_weight,
            nsa_metadata=infer_state.att_metadata[backend.att_config].query_rows,
        )
