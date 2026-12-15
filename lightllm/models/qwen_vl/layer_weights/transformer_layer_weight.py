import torch

from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    COLMMWeight,
    KVROWNMMWeight,
    RMSNormWeight,
    ROWMMWeight,
)


class QwenVLTransformerLayerWeight(TransformerLayerWeight):
    def __init__(self, layer_num, data_type, network_config, quant_cfg=None):
        super().__init__(layer_num, data_type, network_config, quant_cfg)

    def _init_weight(self):
        self._init_qkv()
        self._init_o()
        self._init_ffn()
        self._init_norm()

    def _parse_config(self):
        self.n_head = self.network_config_["num_attention_heads"]
        self.q_head_num_ = self.network_config_["num_attention_heads"]
        self.k_head_num_ = self.network_config_["num_key_value_heads"]
        self.v_head_num_ = self.k_head_num_
        self.o_head_num_ = self.q_head_num_
        head_dim = self.network_config_["hidden_size"] // self.network_config_["num_attention_heads"]
        self.head_dim = self.network_config_.get("head_dim", head_dim)
        self.n_embed = self.network_config_["hidden_size"]
        self.n_inter = self.network_config_.get("intermediate_size", -1)

    def _init_weight_names(self):
        self._q_weight_name = f"transformer.h.{self.layer_num_}.attn.q_proj.weight"
        self._q_bias_name = f"transformer.h.{self.layer_num_}.attn.q_proj.bias"
        self._k_weight_name = f"transformer.h.{self.layer_num_}.attn.k_proj.weight"
        self._k_bias_name = f"transformer.h.{self.layer_num_}.attn.k_proj.bias"
        self._v_weight_name = f"transformer.h.{self.layer_num_}.attn.v_proj.weight"
        self._v_bias_name = f"transformer.h.{self.layer_num_}.attn.v_proj.bias"
        self._kv_weight_name = f"model.layers.{self.layer_num_}.self_attn.kv_proj.weight"
        self._kv_bias_name = None
        self._o_weight_name = f"transformer.h.{self.layer_num_}.attn.c_proj.weight"
        self._o_bias_name = None

        self._gate_weight_name = f"transformer.h.{self.layer_num_}.mlp.w2.weight"
        self._gate_bias_name = None
        self._up_weight_name = f"transformer.h.{self.layer_num_}.mlp.w1.weight"
        self._up_bias_name = None
        self._gate_up_weight_name = f"model.layers.{self.layer_num_}.mlp.gate_up_proj.weight"
        self._gate_up_bias_name = None
        self._down_weight_name = f"transformer.h.{self.layer_num_}.mlp.c_proj.weight"
        self._down_bias_name = None

        self._att_norm_weight_name = f"transformer.h.{self.layer_num_}.ln_1.weight"
        self._att_norm_bias_name = None
        self._ffn_norm_weight_name = f"transformer.h.{self.layer_num_}.ln_2.weight"
        self._ffn_norm_bias_name = None

    def _init_qkv(self):
        in_dim = self.n_embed
        q_out_dim = self.q_head_num_ * self.head_dim
        self.q_proj = ROWMMWeight(
            in_dim=in_dim,
            out_dims=[q_out_dim],
            weight_names=self._q_weight_name,
            data_type=self.data_type_,
            bias_names=self._q_bias_name,
            quant_method=self.get_quant_method("q_proj"),
        )
        self.kv_proj = KVROWNMMWeight(
            in_dim=in_dim,
            kv_head_num=self.k_head_num_,
            head_dim=self.head_dim,
            weight_names=[self._k_weight_name, self._v_weight_name],
            data_type=self.data_type_,
            bias_names=[self._k_bias_name, self._v_bias_name],
            quant_method=self.get_quant_method("kv_proj"),
        )

    def _init_o(self):
        in_dim = self.o_head_num_ * self.head_dim
        out_dim = self.n_embed
        self.o_proj = COLMMWeight(
            in_dim=in_dim,
            out_dims=[out_dim],
            weight_names=self._o_weight_name,
            data_type=self.data_type_,
            bias_names=self._o_bias_name,
            quant_method=self.get_quant_method("o_proj"),
        )

    def _init_ffn(self):
        self.gate_up_proj = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.n_inter, self.n_inter],
            weight_names=[self._gate_weight_name, self._up_weight_name],
            data_type=self.data_type_,
            bias_names=[self._gate_bias_name, self._up_bias_name],
            quant_method=self.get_quant_method("gate_up_proj"),
        )
        self.down_proj = COLMMWeight(
            in_dim=self.n_inter,
            out_dims=[self.n_embed],
            weight_names=self._down_weight_name,
            data_type=self.data_type_,
            bias_names=self._down_bias_name,
            quant_method=self.get_quant_method("down_proj"),
        )

    def _init_norm(self):
        hidden_size = self.network_config_["hidden_size"]
        self.att_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name=self._att_norm_weight_name,
            data_type=self.data_type_,
        )
        self.ffn_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name=self._ffn_norm_weight_name,
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        qkv_weight_name = f"transformer.h.{self.layer_num_}.attn.c_attn.weight"
        if qkv_weight_name in weights:
            qkv_weight_ = weights[qkv_weight_name]
            split_size = qkv_weight_.shape[0] // 3
            q_weight_, k_weight_, v_weight_ = torch.split(qkv_weight_, split_size, dim=0)
            weights[self._q_weight_name] = q_weight_
            weights[self._k_weight_name] = k_weight_
            weights[self._v_weight_name] = v_weight_
            del weights[qkv_weight_name]

        qkv_bias_name = f"transformer.h.{self.layer_num_}.attn.c_attn.bias"
        if qkv_bias_name in weights:
            qkv_bias = weights[qkv_bias_name]
            split_size = qkv_bias.shape[0] // 3
            q_bias_, k_bias_, v_bias_ = torch.split(qkv_bias, split_size, dim=0)
            weights[self._q_bias_name] = q_bias_
            weights[self._k_bias_name] = k_bias_
            weights[self._v_bias_name] = v_bias_
            del weights[qkv_bias_name]

        super().load_hf_weights(weights)
