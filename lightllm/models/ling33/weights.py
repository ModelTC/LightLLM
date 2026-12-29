from __future__ import annotations

import torch

from lightllm.common.basemodel.layer_weights.meta_weights import (
    COLMMWeight,
    ROWMMWeight,
    ROWBMMWeight,
    GatedRMSNormWeight,
    TpParameterWeight,
)
from lightllm.models.glm5_next.layer_weights.pre_and_post_layer_weight import Glm5NextPreAndPostLayerWeight
from lightllm.models.glm5_next.layer_weights.transformer_layer_weight import Glm5NextTransformerLayerWeight


class LingEmbeddingWeight(Glm5NextPreAndPostLayerWeight):
    def load_hf_weights(self, weights: dict[str, torch.Tensor]) -> None:
        if "model.word_embeddings.weight" in weights:
            weights["model.embed_tokens.weight"] = weights["model.word_embeddings.weight"]
        super().load_hf_weights(weights=weights)


class LingLayerWeight(Glm5NextTransformerLayerWeight):
    def load_hf_weights(self, weights: dict[str, torch.Tensor]) -> None:
        prefix = f"model.layers.{self.layer_num_}.attention."
        dest = f"model.layers.{self.layer_num_}.self_attn."
        # 只增加共享加载器所需的别名，避免逐层扫描所有专家张量。
        for name, alias in (
            ("q_a_layernorm.weight", "q_a_layernorm.weight"),
            ("kv_a_layernorm.weight", "kv_a_layernorm.weight"),
            ("indexer.wk.weight", "indexer.wk.weight"),
            ("indexer.wq_b.weight", "indexer.wq_b.weight"),
            ("indexer.k_norm.weight", "indexer.k_norm.weight"),
            ("indexer.k_norm.bias", "indexer.k_norm.bias"),
            ("indexer.weights_proj.weight", "indexer.weights_proj.weight"),
            ("indexer.wk_gate.weight", "indexer.index_kpool_compress_gate"),
            ("indexer.wk_gate_ape", "indexer.index_kpool_compress_ape"),
        ):
            if prefix + name in weights:
                weights[dest + alias] = weights[prefix + name]
        kv = prefix + "kv_a_proj_with_mqa.weight"
        if not self.is_linear_attention_layer and self.quant_cfg.quantized_weight and kv in weights:
            # 同一分片可能被其它加载线程观察，避免修改原张量。
            matrix = weights[kv]
            if matrix.size(0) % 128:
                padded = matrix.new_zeros(((matrix.size(0) + 127) // 128 * 128, matrix.size(1)))
                padded[: matrix.size(0)].copy_(matrix)
                weights[kv] = padded
        gate = f"model.layers.{self.layer_num_}.mlp.gate."
        if gate + "expert_bias" in weights:
            weights[gate + "e_score_correction_bias"] = weights[gate + "expert_bias"]
        super().load_hf_weights(weights=weights)

    def _preprocess_kda_weights(self, weights: dict[str, torch.Tensor]) -> None:
        for key in "qkv":
            name = f"model.layers.{self.layer_num_}.attention.{key}_conv1d.weight"
            if name in weights and weights[name].ndim == 3:
                weights[name] = weights[name].squeeze(1)

    def _init_kda(self) -> None:
        prefix = f"model.layers.{self.layer_num_}.attention"
        proj = self.linear_projection_size
        self.qkvfg = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[proj] * 5,
            weight_names=[f"{prefix}.{key}_proj.weight" for key in "qkvfg"],
            data_type=self.data_type_,
            quant_method=self.get_quant_method(name="qkvfg"),
        )
        self.beta = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.linear_num_heads],
            weight_names=f"{prefix}.b_proj.weight",
            data_type=self.data_type_,
            quant_method=None,
        )
        self.linear_qkv_conv1d = ROWMMWeight(
            in_dim=self.linear_conv_kernel_size,
            out_dims=[proj] * 3,
            weight_names=[f"{prefix}.{key}_conv1d.weight" for key in "qkv"],
            data_type=self.data_type_,
            quant_method=None,
        )
        self.linear_A_log = TpParameterWeight(
            weight_name=f"{prefix}.A_log", data_type=torch.float32, weight_shape=(self.linear_num_heads,)
        )
        self.linear_dt_bias = TpParameterWeight(
            weight_name=f"{prefix}.dt_bias", data_type=torch.float32, weight_shape=(proj,)
        )
        self.linear_o_norm = GatedRMSNormWeight(
            dim=self.linear_head_dim,
            weight_name=f"{prefix}.o_norm.weight",
            data_type=self.data_type_,
            gate_type="sigmoid",
        )
        self.linear_o_proj = COLMMWeight(
            in_dim=proj,
            out_dims=[self.n_embed],
            weight_names=f"{prefix}.o_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method(name="linear_o_proj"),
        )

    def _init_mla(self) -> None:
        prefix = f"model.layers.{self.layer_num_}.attention"
        rope = self.network_config_["qk_rope_head_dim"]
        # KV 的 576 通道有不足一个块的尾部，独立量化以免对齐填充落入 Q 通道。
        self.q_a = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.q_lora_rank],
            weight_names=f"{prefix}.q_a_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method(name="q_a_proj"),
            tp_rank=0,
            tp_world_size=1,
        )
        kv_dim = self.kv_lora_rank + rope
        if self.quant_cfg.quantized_weight:
            kv_dim = (kv_dim + 127) // 128 * 128
        self.kv_a = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[kv_dim],
            weight_names=f"{prefix}.kv_a_proj_with_mqa.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method(name="kv_a_proj_with_mqa"),
            tp_rank=0,
            tp_world_size=1,
        )
        self.q_b_proj_ = ROWMMWeight(
            in_dim=self.q_lora_rank,
            out_dims=[self.num_attention_heads * (self.qk_nope_head_dim + rope)],
            weight_names=f"{prefix}.q_b_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method(name="q_b_proj"),
        )
        self.k_b_proj_ = ROWBMMWeight(
            dim0=self.num_attention_heads,
            dim1=self.qk_nope_head_dim,
            dim2=self.kv_lora_rank,
            weight_names=f"{prefix}.w_kc",
            data_type=self.data_type_,
            quant_method=None,
        )
        self.v_b_proj_ = ROWBMMWeight(
            dim0=self.num_attention_heads,
            dim1=self.kv_lora_rank,
            dim2=self.v_head_dim,
            weight_names=f"{prefix}.w_vc",
            data_type=self.data_type_,
            quant_method=None,
        )
        self.head_gate = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.num_attention_heads],
            weight_names=f"{prefix}.g_proj.weight",
            data_type=self.data_type_,
            quant_method=None,
        )
        self.o_weight_ = COLMMWeight(
            in_dim=self.num_attention_heads * self.v_head_dim,
            out_dims=[self.n_embed],
            weight_names=f"{prefix}.dense.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method(name="o_weight"),
        )
