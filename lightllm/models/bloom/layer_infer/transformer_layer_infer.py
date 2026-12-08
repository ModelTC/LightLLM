import torch
from typing import Tuple

# basemodel 要先导入。attention.manager 会拉到 FA3，FA3 再导入 basemodel；包还没开始初始化时两边会循环。
from lightllm.common.basemodel import InferStateInfo, TransformerLayerInferTpl
from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.common.attention.backends.gqa import GQAAttConfig, GQAAttInputs, gqa_kv_quant_fields
from lightllm.common.attention.manager import LayerAttentionConfig
from lightllm.common.attention_state.full_att import FullAttentionState
from lightllm.models.bloom.layer_weights.transformer_layer_weight import BloomTransformerLayerWeight


class BloomTransformerLayerInfer(TransformerLayerInferTpl):
    """ """

    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.eps_ = network_config["layer_norm_epsilon"]
        self.tp_q_head_num_ = network_config["num_attention_heads"] // self.tp_world_size_
        self.tp_k_head_num_ = self.tp_q_head_num_
        self.tp_v_head_num_ = self.tp_q_head_num_
        self.tp_o_head_num_ = self.tp_q_head_num_
        self.head_dim_ = network_config["n_embed"] // network_config["num_attention_heads"]
        self.embed_dim_ = network_config["n_embed"]
        return

    def attention_config(self, model: TpPartBaseModel) -> LayerAttentionConfig:
        # Only the Triton backend implements ALiBi.
        state = model.att_state_manager.get_state(
            model_role=model.att_state_role,
            state_type_filter="gqa",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        scales = state.get_layer_kv_scales(logical_layer_id=self.layer_num_)
        quant_fields = gqa_kv_quant_fields(
            llm_kv_type=model.args.llm_kv_type,
            kv_scales=scales,
            head_dim=self.head_dim_,
        )
        config = GQAAttConfig(
            num_heads=self.tp_q_head_num_,
            num_kv_heads=self.tp_k_head_num_,
            head_dim=self.head_dim_,
            dtype=model.data_type,
            kv_quant=quant_fields["kv_quant"],
            kv_quant_group_size=quant_fields["kv_quant_group_size"],
            has_q_scale=quant_fields["has_q_scale"],
            has_alibi=True,
        )
        return LayerAttentionConfig(prefill=config, decode=config)

    def _gqa_attention(self, phase: str, q: torch.Tensor, infer_state: InferStateInfo, layer_weight) -> torch.Tensor:
        backend = infer_state.attention_backend_manager.get_backend(
            model_role=infer_state.att_state_role,
            phase=phase,
            logical_layer_id=self.layer_num_,
            microbatch_index=infer_state.microbatch_index,
        )
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="gqa",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        keys, values = state.get_layer_view(logical_layer_id=self.layer_num_)
        config = backend.att_config
        query = q.view(-1, config.num_heads, config.head_dim)
        inputs = GQAAttInputs(
            q=query,
            k_cache=keys,
            v_cache=values,
            kv_scales=state.get_layer_kv_scales(logical_layer_id=self.layer_num_),
            sink_logits=None,
            alibi_slopes=layer_weight.tp_alibi,
        )
        output = backend.forward(
            infer_state=infer_state,
            att_metadata=infer_state.att_metadata[backend.att_config],
            att_inputs=inputs,
            out=self.alloc_tensor(shape=query.shape, dtype=query.dtype, device=query.device),
            alloc_func=self.alloc_tensor,
        )
        return output.view(q.shape)

    def _context_attention_kernel(self, q, kv, infer_state: InferStateInfo, layer_weight, out=None) -> torch.Tensor:
        return self._gqa_attention(phase="prefill", q=q, infer_state=infer_state, layer_weight=layer_weight)

    def _token_attention_kernel(self, q, infer_state: InferStateInfo, layer_weight, out=None) -> torch.Tensor:
        return self._gqa_attention(phase="decode", q=q, infer_state=infer_state, layer_weight=layer_weight)

    def _att_norm(
        self, input: torch.Tensor, infer_state: InferStateInfo, layer_weight: BloomTransformerLayerWeight
    ) -> torch.Tensor:
        return layer_weight.att_norm_weight_(
            input=input.view(-1, self.embed_dim_), eps=self.eps_, alloc_func=self.alloc_tensor
        )

    def _ffn_norm(
        self, input: torch.Tensor, infer_state: InferStateInfo, layer_weight: BloomTransformerLayerWeight
    ) -> torch.Tensor:
        return layer_weight.ffn_norm_weight_(
            input=input.view(-1, self.embed_dim_), eps=self.eps_, alloc_func=self.alloc_tensor
        )

    def _get_qkv(
        self, input, infer_state: InferStateInfo, layer_weight: BloomTransformerLayerWeight
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input = self._tpsp_allgather(input, infer_state)
        q = layer_weight.q_proj.mm(input.view(-1, self.embed_dim_))
        cache_kv = layer_weight.kv_proj.mm(input).view(-1, (self.tp_k_head_num_ + self.tp_v_head_num_), self.head_dim_)
        assert infer_state.need_dp_prefill_balance is False, "bloom does not support dp prefill balance"
        return q, cache_kv

    def _get_o(self, input, infer_state: InferStateInfo, layer_weight: BloomTransformerLayerWeight) -> torch.Tensor:
        assert infer_state.need_dp_prefill_balance is False, "bloom does not support dp prefill balance"
        o_tensor = layer_weight.o_proj.mm(input.view(-1, self.tp_o_head_num_ * self.head_dim_))
        o_tensor = self._tpsp_reduce(o_tensor, infer_state)
        return o_tensor

    def _ffn(self, input, infer_state: InferStateInfo, layer_weight: BloomTransformerLayerWeight) -> torch.Tensor:
        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input=input, infer_state=infer_state)
        ffn1_out = layer_weight.gate_up_proj.mm(input)
        input = None
        gelu_out = torch.nn.functional.gelu(ffn1_out, approximate="tanh")
        ffn1_out = None
        ffn2_out = layer_weight.down_proj.mm(gelu_out)
        gelu_out = None
        ffn2_out = self._tpsp_reduce(ffn2_out, infer_state)
        return ffn2_out
