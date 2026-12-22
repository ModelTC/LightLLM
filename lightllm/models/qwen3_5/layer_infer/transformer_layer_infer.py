from typing import Tuple

import torch

from lightllm.common.rope import MRope, RopeConfig, get_rope
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.models.qwen3_5.layer_weights.transformer_layer_weight import Qwen35TransformerLayerWeight
from lightllm.models.qwen3next.layer_infer.transformer_layer_infer import Qwen3NextTransformerLayerInfer
from lightllm.utils import envs_utils


class Qwen35TransformerLayerInfer(Qwen3NextTransformerLayerInfer):
    def init_rope(self):
        if self.is_linear_attention_layer:
            return
        rope_config = RopeConfig.from_hf_config(
            self.network_config_,
            head_dim=self.head_dim_,
            max_position=self.network_config_["max_seq_length"],
            layer_type="full_attention",
            mrope_interleaved=True,
        )
        self.rope = get_rope(rope_config, dtype=envs_utils.get_llm_data_type(), rope_cls=MRope)

    def _get_qkv(
        self,
        input: torch.Tensor,
        infer_state: LlamaInferStateInfo,
        layer_weight: Qwen35TransformerLayerWeight,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input=input, infer_state=infer_state)
        return self._project_qkv(input, infer_state, layer_weight)

    def _project_qkv(self, input, infer_state, layer_weight):
        qkv_gate_out = layer_weight.qkvo_gate_proj.mm(input)
        qkv_out, o_gate = qkv_gate_out.split(
            [
                self.tp_q_head_num_ * self.head_dim_ + (self.tp_k_head_num_ + self.tp_v_head_num_) * self.head_dim_,
                self.tp_q_head_num_ * self.head_dim_,
            ],
            dim=-1,
        )
        q, cache_kv = qkv_out.split(
            [self.tp_q_head_num_ * self.head_dim_, (self.tp_k_head_num_ + self.tp_v_head_num_) * self.head_dim_], dim=-1
        )

        infer_state.gate_logics_value = o_gate
        layer_weight.qk_norm_weight_(
            q,
            cache_kv[:, : self.tp_k_head_num_ * self.head_dim_],
            eps=self.eps_,
        )
        cache_kv = cache_kv.view(-1, (self.tp_k_head_num_ + self.tp_v_head_num_), self.head_dim_)

        self.rope(
            infer_state.position_ids,
            q.view(-1, self.tp_q_head_num_, self.head_dim_),
            cache_kv[:, : self.tp_k_head_num_, :],
        )
        return q, cache_kv
