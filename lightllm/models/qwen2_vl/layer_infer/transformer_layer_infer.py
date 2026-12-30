from lightllm.common.rope import MRope, RopeConfig, get_rope
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.utils import envs_utils


class Qwen2VLTransformerLayerInfer(LlamaTransformerLayerInfer):
    def init_rope(self):
        layer_types = self.network_config_.get("layer_types")
        rope_config = RopeConfig.from_hf_config(
            self.network_config_,
            head_dim=self.head_dim_,
            max_position=self.network_config_["max_seq_length"],
            layer_type=layer_types[self.layer_num_] if layer_types else None,
            mrope_interleaved=False,
        )
        self.rope = get_rope(rope_config, dtype=envs_utils.get_llm_data_type(), rope_cls=MRope)

    def _get_qkv(self, input, infer_state, layer_weight):
        input = self._tpsp_allgather(input, infer_state)
        q = layer_weight.q_proj.mm(input)
        cache_kv = layer_weight.kv_proj.mm(input).view(-1, (self.tp_k_head_num_ + self.tp_v_head_num_), self.head_dim_)
        self.rope(
            infer_state.position_ids,
            q.view(-1, self.tp_q_head_num_, self.head_dim_),
            cache_kv[:, : self.tp_k_head_num_, :],
        )
        return q, cache_kv
