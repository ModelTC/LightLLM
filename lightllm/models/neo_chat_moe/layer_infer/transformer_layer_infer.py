import torch

from lightllm.common.attention.backend.backends.gqa import gqa_att_config, gqa_has_q_scale
from lightllm.common.attention.backend.manager import LayerAttentionConfig
from lightllm.common.rope import MultiAxisRope, RopeConfig, get_rope
from lightllm.models.neo_chat_moe.infer_struct import NeoChatInferStateInfo
from lightllm.models.neo_chat_moe.layer_weights.transformer_layer_weight import NeoChatMOETransformerLayerWeight
from lightllm.models.qwen3_moe.layer_infer.transformer_layer_infer import Qwen3MOETransformerLayerInfer
from lightllm.utils import envs_utils


class NeoChatMOETransformerLayerInfer(Qwen3MOETransformerLayerInfer):
    def init_rope(self):
        config = self.network_config_
        max_position = config["max_seq_length"]
        temporal_config = RopeConfig.from_hf_config(config, head_dim=self.head_dim_ // 2, max_position=max_position)
        spatial_params = dict(temporal_config.rope_params, rope_theta=config.get("rope_theta_hw", 10000.0))
        spatial_config = RopeConfig.from_hf_config(
            {"rope_parameters": spatial_params},
            head_dim=self.head_dim_ // 4,
            max_position=max(max_position, config.get("max_position_embeddings_hw", 0)),
        )
        dtype = envs_utils.get_llm_data_type()
        temporal = get_rope(temporal_config, dtype=dtype)
        spatial = get_rope(spatial_config, dtype=dtype)
        self.rope = MultiAxisRope([temporal, spatial, spatial])

    def attention_config(self, model) -> LayerAttentionConfig:
        args = model.args
        has_q_scale = gqa_has_q_scale(
            llm_kv_type=args.llm_kv_type,
            calibration_config_path=args.kv_quant_calibration_config_path,
        )
        decode = gqa_att_config(
            num_heads=self.tp_q_head_num_,
            num_kv_heads=self.tp_k_head_num_,
            head_dim=self.head_dim_,
            dtype=model.data_type,
            llm_kv_type=args.llm_kv_type,
            kv_quant_group_size=args.llm_kv_quant_group_size,
            has_q_scale=has_q_scale,
        )
        prefill = gqa_att_config(
            num_heads=self.tp_q_head_num_,
            num_kv_heads=self.tp_k_head_num_,
            head_dim=self.head_dim_,
            dtype=model.data_type,
            llm_kv_type=args.llm_kv_type,
            kv_quant_group_size=args.llm_kv_quant_group_size,
            has_q_scale=has_q_scale,
            bidirectional_image_spans=True,
        )
        return LayerAttentionConfig(prefill=prefill, decode=decode)

    def _get_qkv(self, input, infer_state: NeoChatInferStateInfo, layer_weight: NeoChatMOETransformerLayerWeight):
        input = input.view(-1, self.embed_dim_)

        qkv = layer_weight.qkv_proj.mm(input)
        q, cache_kv = qkv.split(
            [self.tp_q_head_num_ * self.head_dim_, (self.tp_k_head_num_ + self.tp_v_head_num_) * self.head_dim_], dim=-1
        )
        q = q.view(q.shape[0], self.tp_q_head_num_, self.head_dim_)
        q_t, q_hw = q.chunk(2, dim=-1)

        cache_kv = cache_kv.view(-1, (self.tp_k_head_num_ + self.tp_v_head_num_), self.head_dim_)
        k = cache_kv[:, : self.tp_k_head_num_, :]
        v = cache_kv[:, self.tp_k_head_num_ :, :]
        k_t, k_hw = k.chunk(2, dim=-1)

        q_t_2d = q_t.reshape(q.shape[0], -1)
        q_hw_2d = q_hw.reshape(q.shape[0], -1)
        k_t_2d = k_t.reshape(k.shape[0], -1)
        k_hw_2d = k_hw.reshape(k.shape[0], -1)
        layer_weight.qk_norm_weight_(q_t_2d, k_t_2d, eps=self.eps_)
        layer_weight.qk_hw_norm_weight_(q_hw_2d, k_hw_2d, eps=self.eps_)

        q_t = q_t_2d.view(q.shape[0], self.tp_q_head_num_, self.head_dim_ // 2)
        q_hw = q_hw_2d.view(q.shape[0], self.tp_q_head_num_, self.head_dim_ // 2)
        k_t = k_t_2d.view(k.shape[0], self.tp_k_head_num_, self.head_dim_ // 2)
        k_hw = k_hw_2d.view(k.shape[0], self.tp_k_head_num_, self.head_dim_ // 2)

        # Temporal half, then height and width quarters, each rotated with its own position axis.
        q = torch.cat([q_t, q_hw], dim=-1)
        k = torch.cat([k_t, k_hw], dim=-1)
        self.rope(infer_state.position_ids, q, k)

        q = q.reshape(q.shape[0], -1)
        cache_kv = torch.cat([k, v], dim=1)
        return q, cache_kv
