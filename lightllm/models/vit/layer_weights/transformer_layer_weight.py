import os
import torch
import math
import numpy as np
import torch.nn.functional as F
from lightllm.platform import to_device
from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    ROWMMWeight,
    COLMMWeight,
    RMSNormWeight,
    LayerNormWeight,
    TpRMSNormWeight,
)
from lightllm.utils.dist_utils import get_current_device_id


class ViTTransformerLayerWeight(TransformerLayerWeight):
    def __init__(self, layer_num, data_type, network_config, quant_cfg=None):
        super().__init__(layer_num, data_type, network_config, quant_cfg)

        self.padding_hidden_size = network_config["padding_hidden_size"]
        self.qk_norm = network_config["qk_normalization"]
        self.use_ls = network_config.get("use_ls", False)
        self.qkv_bias = network_config.get("qkv_bias", True)
        self.layer_norm_eps = network_config.get("layer_norm_eps", 1e-6)
        self.norm_type = network_config.get("norm_type", "layer_norm")
        self.n_embed = network_config["hidden_size"] + self.padding_hidden_size
        mlp_ratio = network_config.get("mlp_ratio", 4)
        self.n_inter = network_config.get("intermediate_size", int(self.n_embed * mlp_ratio))

        self.prefix = f"vision_model.encoder.layers.{layer_num}"
        self._q_weight_name = f"{self.prefix}.attn.q.weight"
        self._k_weight_name = f"{self.prefix}.attn.k.weight"
        self._v_weight_name = f"{self.prefix}.attn.v.weight"
        self._q_bias_name = f"{self.prefix}.attn.q.bias" if self.qkv_bias else None
        self._k_bias_name = f"{self.prefix}.attn.k.bias" if self.qkv_bias else None
        self._v_bias_name = f"{self.prefix}.attn.v.bias" if self.qkv_bias else None
        self._o_weight_name = f"{self.prefix}.attn.proj.weight"

        self._init_qkv()
        self._init_o()
        self._init_ffn()
        self._init_norm()

    def _cuda(self, cpu_tensor):
        device_id = get_current_device_id()
        return to_device(tensor=cpu_tensor.contiguous().to(self.data_type_), device_id=device_id)

    def _init_qkv(self):
        self.qkv_proj = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.n_embed, self.n_embed, self.n_embed],
            weight_names=[self._q_weight_name, self._k_weight_name, self._v_weight_name],
            data_type=self.data_type_,
            bias_names=[self._q_bias_name, self._k_bias_name, self._v_bias_name],
            quant_method=self.get_quant_method("qkv_proj"),
        )

    def _init_o(self):
        self.o_proj = COLMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.n_embed],
            weight_names=self._o_weight_name,
            data_type=self.data_type_,
            bias_names=f"{self.prefix}.attn.proj.bias",
            quant_method=self.get_quant_method("o_proj"),
        )

    def _init_ffn(self):
        self.ffn_1_proj_ = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.n_inter],
            weight_names=f"{self.prefix}.mlp.fc1.weight",
            data_type=self.data_type_,
            bias_names=f"{self.prefix}.mlp.fc1.bias",
            quant_method=self.get_quant_method("ffn_1_proj"),
        )

        self.ffn_2_proj_ = COLMMWeight(
            in_dim=self.n_inter,
            out_dims=[self.n_embed],
            weight_names=f"{self.prefix}.mlp.fc2.weight",
            data_type=self.data_type_,
            bias_names=f"{self.prefix}.mlp.fc2.bias",
            quant_method=self.get_quant_method("ffn_2_proj"),
        )

    def _init_norm(self):
        hidden_size = self.network_config_["hidden_size"]
        if self.norm_type == "rms_norm":
            self.att_norm_weight_ = RMSNormWeight(
                dim=hidden_size,
                weight_name=f"{self.prefix}.norm1.weight",
                data_type=self.data_type_,
            )
            self.ffn_norm_weight_ = RMSNormWeight(
                dim=hidden_size,
                weight_name=f"{self.prefix}.norm2.weight",
                data_type=self.data_type_,
            )
        else:
            self.att_norm_weight_ = LayerNormWeight(
                dim=hidden_size,
                weight_name=f"{self.prefix}.norm1.weight",
                data_type=self.data_type_,
                bias_name=f"{self.prefix}.norm1.bias" if self.norm_type == "layer_norm" else None,
            )
            self.ffn_norm_weight_ = LayerNormWeight(
                dim=hidden_size,
                weight_name=f"{self.prefix}.norm2.weight",
                data_type=self.data_type_,
                bias_name=f"{self.prefix}.norm2.bias" if self.norm_type == "layer_norm" else None,
            )
        if self.qk_norm:
            head_num = self.network_config_["num_attention_heads"]
            head_dim = self.network_config_["hidden_size"] // head_num
            head_dim = self.network_config_.get("head_dim", head_dim)
            self.q_norm_weight_ = TpRMSNormWeight(
                head_num=head_num,
                head_dim=head_dim,
                weight_name=f"{self.prefix}.attn.q_norm.weight",
                data_type=self.data_type_,
            )
            self.k_norm_weight_ = TpRMSNormWeight(
                head_num=head_num,
                head_dim=head_dim,
                weight_name=f"{self.prefix}.attn.k_norm.weight",
                data_type=self.data_type_,
            )

    def load_hf_weights(self, weights):
        if f"{self.prefix}.attn.qkv.weight" in weights:
            n_embed = self.network_config_["hidden_size"]
            att_qkv_dense_weight = weights[f"{self.prefix}.attn.qkv.weight"]
            att_qkv_dense_weight = att_qkv_dense_weight.reshape(3, n_embed, -1)
            q_weight_ = F.pad(att_qkv_dense_weight[0, :, :], (0, 0, 0, self.padding_hidden_size))
            k_weight_ = F.pad(att_qkv_dense_weight[1, :, :], (0, 0, 0, self.padding_hidden_size))
            v_weight_ = F.pad(att_qkv_dense_weight[2, :, :], (0, 0, 0, self.padding_hidden_size))
            del weights[f"{self.prefix}.attn.qkv.weight"]
            weights[self._q_weight_name] = q_weight_
            weights[self._k_weight_name] = k_weight_
            weights[self._v_weight_name] = v_weight_

        if self._o_weight_name in weights:
            weights[self._o_weight_name] = F.pad(weights[self._o_weight_name], (0, self.padding_hidden_size, 0, 0))

        if f"{self.prefix}.attn.qkv.bias" in weights:
            n_embed = self.network_config_["hidden_size"]
            att_qkv_dense_bias = weights[f"{self.prefix}.attn.qkv.bias"]
            att_qkv_dense_bias = F.pad(att_qkv_dense_bias, (0, self.padding_hidden_size)).reshape(3, -1)
            q_bias_ = att_qkv_dense_bias[0]
            k_bias_ = att_qkv_dense_bias[1]
            v_bias_ = att_qkv_dense_bias[2]
            weights[self._q_bias_name] = q_bias_
            weights[self._k_bias_name] = k_bias_
            weights[self._v_bias_name] = v_bias_
            del weights[f"{self.prefix}.attn.qkv.bias"]

        if f"{self.prefix}.ls1" in weights:
            ls1 = weights[f"{self.prefix}.ls1"]
            self.ls1 = self._cuda(ls1)

        if f"{self.prefix}.ls2" in weights:
            ls2 = weights[f"{self.prefix}.ls2"]
            self.ls2 = self._cuda(ls2)
            self.use_ls = True

        return super().load_hf_weights(weights)
