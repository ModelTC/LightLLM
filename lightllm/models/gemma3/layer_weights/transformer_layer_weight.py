from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    COLMMWeight,
    KVROWNMMWeight,
    NoTpGEMMANormWeight,
    ROWMMWeight,
)


class Gemma3TransformerLayerWeight(TransformerLayerWeight):
    def __init__(self, layer_num, data_type, network_config, quant_cfg=None):
        super().__init__(layer_num, data_type, network_config, quant_cfg)

        self.n_embed = network_config["hidden_size"]
        self.q_head_num_ = network_config["num_attention_heads"]
        self.k_head_num_ = network_config["num_key_value_heads"]
        self.head_dim = network_config.get("head_dim", self.n_embed // self.q_head_num_)
        self.n_inter = network_config.get("intermediate_size", -1)

        self.prefix = f"model.layers.{layer_num}"

        self._init_qkv()
        self._init_o()
        self._init_ffn()
        self._init_norm()

    def _init_qkv(self):
        kv_out_dim = self.k_head_num_ * self.head_dim
        self.k_proj = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[kv_out_dim],
            weight_names=f"{self.prefix}.self_attn.k_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("k_proj"),
        )
        self.v_proj = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[kv_out_dim],
            weight_names=f"{self.prefix}.self_attn.v_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("v_proj"),
        )
        in_dim = self.n_embed
        q_out_dim = self.q_head_num_ * self.head_dim
        self.q_proj = ROWMMWeight(
            in_dim=in_dim,
            out_dims=[q_out_dim],
            weight_names=f"{self.prefix}.self_attn.q_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("q_proj"),
        )
        self.kv_proj = KVROWNMMWeight(
            in_dim=in_dim,
            kv_head_num=self.k_head_num_,
            head_dim=self.head_dim,
            weight_names=[f"{self.prefix}.self_attn.k_proj.weight", f"{self.prefix}.self_attn.v_proj.weight"],
            data_type=self.data_type_,
            quant_method=self.get_quant_method("kv_proj"),
        )

    def _init_o(self):
        in_dim = self.q_head_num_ * self.head_dim
        out_dim = self.n_embed
        self.o_proj = COLMMWeight(
            in_dim=in_dim,
            out_dims=[out_dim],
            weight_names=f"{self.prefix}.self_attn.o_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("o_proj"),
        )

    def _init_ffn(self):
        self.gate_proj = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.n_inter],
            weight_names=f"{self.prefix}.mlp.gate_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("gate_proj"),
        )
        self.up_proj = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.n_inter],
            weight_names=f"{self.prefix}.mlp.up_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("up_proj"),
        )
        self.gate_up_proj = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.n_inter, self.n_inter],
            weight_names=[f"{self.prefix}.mlp.gate_proj.weight", f"{self.prefix}.mlp.up_proj.weight"],
            data_type=self.data_type_,
            quant_method=self.get_quant_method("gate_up_proj"),
        )
        self.down_proj = COLMMWeight(
            in_dim=self.n_inter,
            out_dims=[self.n_embed],
            weight_names=f"{self.prefix}.mlp.down_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("down_proj"),
        )

    def _init_norm(self):
        self.att_norm_weight_ = NoTpGEMMANormWeight(
            dim=self.n_embed,
            weight_name=f"{self.prefix}.input_layernorm.weight",
            data_type=self.data_type_,
        )
        self.ffn_norm_weight_ = NoTpGEMMANormWeight(
            dim=self.n_embed,
            weight_name=f"{self.prefix}.post_attention_layernorm.weight",
            data_type=self.data_type_,
        )
        self.k_norm_weight_ = NoTpGEMMANormWeight(
            dim=self.head_dim, weight_name=f"{self.prefix}.self_attn.k_norm.weight", data_type=self.data_type_
        )
        self.q_norm_weight_ = NoTpGEMMANormWeight(
            dim=self.head_dim, weight_name=f"{self.prefix}.self_attn.q_norm.weight", data_type=self.data_type_
        )
        self.pre_feedforward_layernorm_weight_ = NoTpGEMMANormWeight(
            dim=self.n_embed,
            weight_name=f"{self.prefix}.pre_feedforward_layernorm.weight",
            data_type=self.data_type_,
        )
        self.post_feedforward_layernorm_weight_ = NoTpGEMMANormWeight(
            dim=self.n_embed,
            weight_name=f"{self.prefix}.post_feedforward_layernorm.weight",
            data_type=self.data_type_,
        )
