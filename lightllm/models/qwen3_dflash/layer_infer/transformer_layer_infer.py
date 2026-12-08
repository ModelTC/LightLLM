import torch

from lightllm.common.attention.backends.gqa import GQAAttConfig, gqa_kv_quant_fields
from lightllm.common.attention.manager import LayerAttentionConfig
from lightllm.common.attention_state.full_att import FullAttentionState
from lightllm.common.basemodel.triton_kernel.norm.qk_norm import qk_rmsnorm_forward
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.models.llama.triton_kernel.rotary_emb import rotary_emb_fwd
from lightllm.models.qwen3_dflash.infer_struct import Qwen3DFlashInferStateInfo
from lightllm.models.qwen3_dflash.layer_weights.transformer_layer_weight import Qwen3DFlashTransformerLayerWeight


class Qwen3DFlashTransformerLayerInfer(LlamaTransformerLayerInfer):
    """DFlash layer inference.

    The model path is built from two explicit layer primitives:
    - commit accepted target hidden rows into draft KV
    - run one non-causal draft block over prefix KV + scratch KV

    Only decode attends; its attention is non-causal, which only FA3 supports so far.
    """

    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.head_dim_ = network_config["head_dim"]
        self.partial_rotary_factor = network_config.get("partial_rotary_factor", 1.0)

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
        decode = GQAAttConfig(
            num_heads=self.tp_q_head_num_,
            num_kv_heads=self.tp_k_head_num_,
            head_dim=self.head_dim_,
            dtype=model.data_type,
            causal=False,
            kv_quant=quant_fields["kv_quant"],
            kv_quant_group_size=quant_fields["kv_quant_group_size"],
            has_q_scale=quant_fields["has_q_scale"],
        )
        return LayerAttentionConfig(prefill=None, decode=decode)

    def context_forward(
        self,
        input_embdings: torch.Tensor,
        infer_state: Qwen3DFlashInferStateInfo,
        layer_weight: Qwen3DFlashTransformerLayerWeight,
    ) -> torch.Tensor:
        token_num, _ = input_embdings.shape
        cache_kv = layer_weight.kv_proj.mm(input_embdings, use_custom_tensor_mananger=False)
        qk_rmsnorm_forward(
            cache_kv[:, : self.tp_k_head_num_ * self.head_dim_],
            layer_weight.qk_norm_weight_.k_weight,
            self.eps_,
        )
        cache_kv = cache_kv.view(token_num, self.tp_k_head_num_ + self.tp_v_head_num_, self.head_dim_)
        rotary_emb_fwd(
            cache_kv[:, : self.tp_k_head_num_, :],
            None,
            infer_state.position_cos,
            infer_state.position_sin,
            partial_rotary_factor=self.partial_rotary_factor,
        )
        self._post_cache_kv(cache_kv, infer_state, layer_weight)
        return input_embdings

    def _get_qkv(self, input, infer_state: Qwen3DFlashInferStateInfo, layer_weight: Qwen3DFlashTransformerLayerWeight):
        q = layer_weight.q_proj.mm(input, use_custom_tensor_mananger=False)
        cache_kv = layer_weight.kv_proj.mm(input, use_custom_tensor_mananger=False)

        layer_weight.qk_norm_weight_(
            q,
            cache_kv[:, : self.tp_k_head_num_ * self.head_dim_],
            eps=self.eps_,
        )
        cache_kv = cache_kv.view(
            -1,
            self.tp_k_head_num_ + self.tp_v_head_num_,
            self.head_dim_,
        )

        rotary_emb_fwd(
            q.view(-1, self.tp_q_head_num_, self.head_dim_),
            cache_kv[:, : self.tp_k_head_num_, :],
            infer_state.position_cos,
            infer_state.position_sin,
            partial_rotary_factor=self.partial_rotary_factor,
        )
        return q, cache_kv
