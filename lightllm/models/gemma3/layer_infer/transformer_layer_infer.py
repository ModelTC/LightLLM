import torch
import torch.nn as nn

from lightllm.common.attention.backend.backends.gqa import gqa_att_config, gqa_has_q_scale
from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.rope import RopeConfig, get_rope
from lightllm.models.gemma3.layer_weights.transformer_layer_weight import Gemma3TransformerLayerWeight
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.utils import envs_utils


class Gemma3TransformerLayerInfer(LlamaTransformerLayerInfer):
    def init_rope(self):
        config = self.network_config_
        rope_config = RopeConfig.from_hf_config(
            config,
            head_dim=self.head_dim_,
            max_position=config["max_seq_length"],
            layer_type=config["layer_types"][self.layer_num_],
        )
        self.rope = get_rope(rope_config, dtype=envs_utils.get_llm_data_type())

    def attention_config(self, model) -> LayerAttentionConfig:
        config = self.network_config_
        is_sliding = config["layer_types"][self.layer_num_] == "sliding_attention"
        args = model.args
        attention = gqa_att_config(
            num_heads=self.tp_q_head_num_,
            num_kv_heads=self.tp_k_head_num_,
            head_dim=self.head_dim_,
            dtype=model.data_type,
            llm_kv_type=args.llm_kv_type,
            kv_quant_group_size=args.llm_kv_quant_group_size,
            has_q_scale=gqa_has_q_scale(
                llm_kv_type=args.llm_kv_type,
                calibration_config_path=args.kv_quant_calibration_config_path,
            ),
            sliding_window=(config["sliding_window"] - 1, 0) if is_sliding else (-1, -1),
            softmax_scale=config["query_pre_attn_scalar"] ** -0.5,
        )
        return LayerAttentionConfig(prefill=attention, decode=attention)

    def _get_qkv(
        self, input, infer_state: LlamaInferStateInfo, layer_weight: Gemma3TransformerLayerWeight
    ) -> torch.Tensor:
        input = self._tpsp_allgather(input=input, infer_state=infer_state)
        q = layer_weight.q_proj.mm(input)
        # kv = layer_weight.kv_proj.mm(input)
        # kv = kv.view(-1, (self.tp_k_head_num_ + self.tp_v_head_num_), self.head_dim_)
        k = layer_weight.k_proj.mm(input)
        v = layer_weight.v_proj.mm(input)
        cache_kv = torch.cat(
            [k.view(-1, self.tp_k_head_num_, self.head_dim_), v.view(-1, self.tp_v_head_num_, self.head_dim_)], dim=1
        )

        # gemma3 use qk norm
        q = q.view(-1, self.tp_q_head_num_, self.head_dim_)
        k = cache_kv[:, 0 : self.tp_k_head_num_, :]

        q = layer_weight.q_norm_weight_(input=q.float(), eps=self.eps_, alloc_func=self.alloc_tensor).to(cache_kv.dtype)

        cache_kv[:, 0 : self.tp_k_head_num_, :] = layer_weight.k_norm_weight_(
            input=k.float(), eps=self.eps_, alloc_func=self.alloc_tensor
        ).to(cache_kv.dtype)

        self.rope(
            infer_state.position_ids,
            q.view(-1, self.tp_q_head_num_, self.head_dim_),
            cache_kv[:, 0 : self.tp_k_head_num_, :],
        )
        return q, cache_kv

    def _ffn(self, input, infer_state: LlamaInferStateInfo, layer_weight: Gemma3TransformerLayerWeight) -> torch.Tensor:
        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input=input, infer_state=infer_state)
        gate = layer_weight.gate_proj.mm(input)
        up = layer_weight.up_proj.mm(input)
        # gelu_and_mul_fwd(up_gate_out, ffn1_out)
        ffn1_out = nn.functional.gelu(gate, approximate="tanh") * up
        input = None
        ffn2_out = layer_weight.down_proj.mm(ffn1_out)
        ffn1_out = None
        ffn2_out = self._tpsp_reduce(input=ffn2_out, infer_state=infer_state)
        return ffn2_out

    def context_forward(self, input_embdings, infer_state: InferStateInfo, layer_weight: Gemma3TransformerLayerWeight):
        input_embdings = input_embdings.to(torch.bfloat16)
        input1 = self._att_norm(input_embdings.view(-1, self.embed_dim_).float(), infer_state, layer_weight).to(
            torch.bfloat16
        )
        q, cache_kv = self._get_qkv(input1, infer_state, layer_weight)
        input1 = None
        self._post_cache_kv(cache_kv, infer_state, layer_weight)
        o = self._context_attention_kernel(q, cache_kv, infer_state, layer_weight)
        q = None
        o = self._get_o(o, infer_state, layer_weight)
        o = self._ffn_norm(o.float(), infer_state, layer_weight).to(torch.bfloat16)
        input_embdings.add_(o.view(-1, self.embed_dim_))
        o = None

        input1 = layer_weight.pre_feedforward_layernorm_weight_(
            input=input_embdings.float(), eps=self.eps_, alloc_func=self.alloc_tensor
        ).to(torch.bfloat16)

        ffn_out = self._ffn(input1, infer_state, layer_weight)
        input1 = None

        ffn_out = layer_weight.post_feedforward_layernorm_weight_(
            input=ffn_out.float(), eps=self.eps_, alloc_func=self.alloc_tensor
        ).to(torch.bfloat16)

        input_embdings.add_(ffn_out.view(-1, self.embed_dim_))
        return input_embdings

    def token_forward(self, input_embdings, infer_state: InferStateInfo, layer_weight: Gemma3TransformerLayerWeight):
        input_embdings = input_embdings.to(torch.bfloat16)
        input1 = self._att_norm(input_embdings.view(-1, self.embed_dim_).float(), infer_state, layer_weight).to(
            torch.bfloat16
        )
        q, cache_kv = self._get_qkv(input1, infer_state, layer_weight)
        input1 = None
        self._post_cache_kv(cache_kv, infer_state, layer_weight)
        o = self._token_attention_kernel(q, infer_state, layer_weight)
        q = None
        o = self._get_o(o, infer_state, layer_weight)
        o = self._ffn_norm(o.float(), infer_state, layer_weight).to(torch.bfloat16)
        input_embdings.add_(o.view(-1, self.embed_dim_))
        o = None

        input1 = layer_weight.pre_feedforward_layernorm_weight_(
            input=input_embdings.float(), eps=self.eps_, alloc_func=self.alloc_tensor
        ).to(torch.bfloat16)

        ffn_out = self._ffn(input1, infer_state, layer_weight)
        input1 = None

        ffn_out = layer_weight.post_feedforward_layernorm_weight_(
            input=ffn_out.float(), eps=self.eps_, alloc_func=self.alloc_tensor
        ).to(torch.bfloat16)

        input_embdings.add_(ffn_out.view(-1, self.embed_dim_))
        return input_embdings
