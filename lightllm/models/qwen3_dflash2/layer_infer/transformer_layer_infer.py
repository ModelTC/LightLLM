import torch

from lightllm.common.attention.backends.gqa import GQAAttConfig, GQAAttInputs, gqa_kv_quant_fields
from lightllm.common.attention_state.full_att import FullAttentionState
from lightllm.common.attention.manager import LayerAttentionConfig
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.models.qwen3_dflash.layer_infer.transformer_layer_infer import Qwen3DFlashTransformerLayerInfer
from lightllm.models.qwen3_dflash2.triton_kernel import grouped_dynamic_conv


class Qwen3DFlash2TransformerLayerInfer(Qwen3DFlashTransformerLayerInfer):
    """DFlash2 layer with a grouped dynamic convolution around each sublayer."""

    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.block_size_ = int(network_config["block_size"])
        self.conv_group_size_ = int(network_config["conv_group_size"])
        self.sliding_window_ = int(network_config.get("sliding_window", 0) or 0)

    def attention_config(self, model) -> LayerAttentionConfig:
        # DFlash2 attention is non-causal, so its local window must retain both
        # the visible prefix on the left and the complete draft block on the right.
        window = max(self.sliding_window_, 0) - 1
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
        decode = GQAAttConfig(
            num_heads=self.tp_q_head_num_,
            num_kv_heads=self.tp_k_head_num_,
            head_dim=self.head_dim_,
            dtype=model.data_type,
            sliding_window=(window, window),
            causal=False,
            kv_quant=quant_fields["kv_quant"],
            kv_quant_group_size=quant_fields["kv_quant_group_size"],
            has_q_scale=quant_fields["has_q_scale"],
        )
        return LayerAttentionConfig(prefill=None, decode=decode)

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
        keys = keys.view(keys.shape[0], self.tp_k_head_num_, self.head_dim_)
        values = values.view(values.shape[0], self.tp_k_head_num_, self.head_dim_)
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

    def _token_attention_kernel(self, q, infer_state, layer_weight, out=None):
        output = super()._token_attention_kernel(q, infer_state, layer_weight)
        return output.view(-1, self.tp_q_head_num_ * self.head_dim_)

    def _post_cache_kv(self, cache_kv, infer_state, layer_weight):
        state = infer_state.att_state_manager.get_state(
            model_role=infer_state.att_state_role,
            state_type_filter="gqa",
            logical_layer_id=self.layer_num_,
            state_class=FullAttentionState,
        )
        storage_head_num = state.config.head_num
        storage_head_dim = state.config.head_dim
        storage_kv = cache_kv.view(cache_kv.shape[0], 2 * storage_head_num, storage_head_dim)
        return super()._post_cache_kv(storage_kv, infer_state, layer_weight)

    def token_forward(self, input_embdings, infer_state, layer_weight):
        attention_input = self._att_norm(input_embdings, infer_state, layer_weight)
        attention_dynamic_weights = layer_weight.attention_conv_projection_weight_.mm(attention_input)
        attention_input = grouped_dynamic_conv(
            hidden=attention_input.contiguous(),
            dynamic_weights=attention_dynamic_weights.contiguous(),
            base_kernel=layer_weight.attention_conv_base_weight_.weight.contiguous(),
            block_size=self.block_size_,
            group_size=self.conv_group_size_,
            conv_side=0,
        )
        attention_output = self.token_attention_forward(attention_input, infer_state, layer_weight)
        attention_output = grouped_dynamic_conv(
            hidden=attention_output.contiguous(),
            dynamic_weights=attention_dynamic_weights.contiguous(),
            base_kernel=layer_weight.attention_conv_base_weight_.weight.contiguous(),
            block_size=self.block_size_,
            group_size=self.conv_group_size_,
            conv_side=1,
        )
        input_embdings.add_(attention_output.view(-1, self.embed_dim_))

        mlp_input = self._ffn_norm(input_embdings, infer_state, layer_weight)
        mlp_dynamic_weights = layer_weight.mlp_conv_projection_weight_.mm(mlp_input)
        mlp_input = grouped_dynamic_conv(
            hidden=mlp_input.contiguous(),
            dynamic_weights=mlp_dynamic_weights.contiguous(),
            base_kernel=layer_weight.mlp_conv_base_weight_.weight.contiguous(),
            block_size=self.block_size_,
            group_size=self.conv_group_size_,
            conv_side=0,
        )
        mlp_output = self._ffn(mlp_input, infer_state, layer_weight)
        mlp_output = grouped_dynamic_conv(
            hidden=mlp_output.contiguous(),
            dynamic_weights=mlp_dynamic_weights.contiguous(),
            base_kernel=layer_weight.mlp_conv_base_weight_.weight.contiguous(),
            block_size=self.block_size_,
            group_size=self.conv_group_size_,
            conv_side=1,
        )
        input_embdings.add_(mlp_output.view(-1, self.embed_dim_))
        return input_embdings
