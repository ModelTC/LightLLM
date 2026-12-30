from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.models.qwen.layer_weights.transformer_layer_weight import QwenTransformerLayerWeight
from lightllm.models.qwen.infer_struct import QwenInferStateInfo


class QwenTransformerLayerInfer(LlamaTransformerLayerInfer):
    def _get_qkv(self, input_emb, infer_state: QwenInferStateInfo, layer_weight: QwenTransformerLayerWeight):
        input_emb = self._tpsp_allgather(input_emb, infer_state)
        q = layer_weight.q_proj.mm(input_emb)
        cache_kv = layer_weight.kv_proj.mm(input_emb).view(
            -1, self.tp_k_head_num_ + self.tp_v_head_num_, self.head_dim_
        )

        self.rope(
            infer_state.position_ids,
            q.view(-1, self.tp_q_head_num_, self.head_dim_),
            cache_kv[:, : self.tp_k_head_num_, :],
        )
        if infer_state.logn_values is not None:
            q.mul_(infer_state.logn_values.view(-1, 1))
        return q, cache_kv
