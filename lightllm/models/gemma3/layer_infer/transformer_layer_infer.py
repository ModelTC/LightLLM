import torch
import torch.nn as nn
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.models.gemma3.layer_weights.transformer_layer_weight import Gemma3TransformerLayerWeight
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.common.rope import get_rope
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.utils.envs_utils import get_rope_ntk_alpha


class Gemma3TransformerLayerInfer(LlamaTransformerLayerInfer):
    """ """

    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.tp_k_head_num_ = network_config["num_key_value_heads"]
        self.tp_v_head_num_ = network_config["num_key_value_heads"]
        self.eps_ = 1e-6
        self.head_dim_ = 256
        self.sliding_window_pattern = 6
        return

    def init_rope(self, dtype, max_seq_length: int, device: str = "cuda", shared_rope=None):
        is_sliding = bool((self.layer_num_ + 1) % self.sliding_window_pattern)
        config = self.network_config_
        if is_sliding and "rope_local_base_freq" in config:
            config = {"rope_theta": config["rope_local_base_freq"]}
        max_position = max(max_seq_length, self.network_config_.get("max_position_embeddings", 0))
        self.rope = get_rope(
            config,
            head_dim=self.head_dim_,
            max_position=max_position,
            dtype=dtype,
            device=device,
            ntk_alpha=get_rope_ntk_alpha(),
        )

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
        if infer_state.need_dp_prefill_balance:
            q = infer_state._all_to_all_unbalance_get(data=q)
            cache_kv = infer_state._all_to_all_unbalance_get(data=cache_kv)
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
