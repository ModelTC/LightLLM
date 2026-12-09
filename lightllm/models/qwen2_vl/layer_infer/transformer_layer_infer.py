from lightllm.common.rope import MRope, get_rope
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer


class Qwen2VLTransformerLayerInfer(LlamaTransformerLayerInfer):
    def init_rope(self, dtype, max_seq_length: int, device: str = "cuda"):
        max_position = max(max_seq_length, self.network_config_.get("max_position_embeddings", 0))
        self.rope = get_rope(
            self.network_config_,
            head_dim=self.head_dim_,
            max_position=max_position,
            dtype=dtype,
            device=device,
            rope_cls=MRope,
        )

    def _get_qkv(self, input, infer_state, layer_weight):
        input = self._tpsp_allgather(input, infer_state)
        q = layer_weight.q_proj.mm(input)
        cache_kv = layer_weight.kv_proj.mm(input).view(-1, (self.tp_k_head_num_ + self.tp_v_head_num_), self.head_dim_)
        self.rope(
            infer_state.position_ids,
            q.view(-1, self.tp_q_head_num_, self.head_dim_),
            cache_kv[:, : self.tp_k_head_num_, :],
        )
        if infer_state.need_dp_prefill_balance:
            q = infer_state._all_to_all_unbalance_get(data=q)
            cache_kv = infer_state._all_to_all_unbalance_get(data=cache_kv)
        return q, cache_kv
