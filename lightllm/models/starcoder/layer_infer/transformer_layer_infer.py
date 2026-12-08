import torch

from lightllm.common.attention.backends.gqa import GQAAttConfig, GQAAttInputs, gqa_kv_quant_fields
from lightllm.common.attention.manager import LayerAttentionConfig
from lightllm.common.attention_state.full_att import FullAttentionState
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.models.bloom.layer_infer.transformer_layer_infer import BloomTransformerLayerInfer


class StarcoderTransformerLayerInfer(BloomTransformerLayerInfer):
    """Bloom's layer with multi-query attention and no ALiBi."""

    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.tp_k_head_num_ = 1
        self.tp_v_head_num_ = 1
        return

    def attention_config(self, model) -> LayerAttentionConfig:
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
            has_alibi=False,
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
            alibi_slopes=None,
        )
        output = backend.forward(
            infer_state=infer_state,
            att_metadata=infer_state.att_metadata[backend.att_config],
            att_inputs=inputs,
            out=self.alloc_tensor(shape=query.shape, dtype=query.dtype, device=query.device),
            alloc_func=self.alloc_tensor,
        )
        return output.view(q.shape)
