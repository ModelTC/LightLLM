from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    COLMMWeight,
    KVROWNMMWeight,
    ParameterWeight,
    QKRMSNORMWeight,
    RMSNormWeight,
    ROWMMWeight,
)


class Qwen3DFlash2TransformerLayerWeight(TransformerLayerWeight):
    """Draft decoder weights use the checkpoint prefix `layers.{i}`."""

    def __init__(self, layer_num, data_type, network_config, quant_cfg=None):
        super().__init__(layer_num, data_type, network_config, quant_cfg)

        hidden_size = network_config["hidden_size"]
        kernel_size = int(network_config["conv_kernel_size"])
        group_size = int(network_config["conv_group_size"])
        assert hidden_size % group_size == 0
        group_num = hidden_size // group_size
        dynamic_size = 2 * kernel_size * group_num
        weight_prefix = f"layers.{self.layer_num_}"

        self.attention_conv_projection_weight_ = ROWMMWeight(
            in_dim=hidden_size,
            out_dims=[dynamic_size],
            weight_names=f"{weight_prefix}.attention_conv.kernel_projection.weight",
            data_type=self.data_type_,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self.attention_conv_base_weight_ = ParameterWeight(
            weight_name=f"{weight_prefix}.attention_conv.base_kernel",
            data_type=self.data_type_,
            weight_shape=(2, kernel_size, hidden_size),
        )
        self.mlp_conv_projection_weight_ = ROWMMWeight(
            in_dim=hidden_size,
            out_dims=[dynamic_size],
            weight_names=f"{weight_prefix}.mlp_conv.kernel_projection.weight",
            data_type=self.data_type_,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self.mlp_conv_base_weight_ = ParameterWeight(
            weight_name=f"{weight_prefix}.mlp_conv.base_kernel",
            data_type=self.data_type_,
            weight_shape=(2, kernel_size, hidden_size),
        )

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
        weight_prefix = f"layers.{self.layer_num_}"
        self._q_weight_name = f"{weight_prefix}.self_attn.q_proj.weight"
        self._q_bias_name = None
        self._k_weight_name = f"{weight_prefix}.self_attn.k_proj.weight"
        self._k_bias_name = None
        self._v_weight_name = f"{weight_prefix}.self_attn.v_proj.weight"
        self._v_bias_name = None
        self._o_weight_name = f"{weight_prefix}.self_attn.o_proj.weight"
        self._o_bias_name = None

        self._gate_weight_name = f"{weight_prefix}.mlp.gate_proj.weight"
        self._gate_bias_name = None
        self._up_weight_name = f"{weight_prefix}.mlp.up_proj.weight"
        self._up_bias_name = None
        self._down_weight_name = f"{weight_prefix}.mlp.down_proj.weight"
        self._down_bias_name = None

        self._att_norm_weight_name = f"{weight_prefix}.input_layernorm.weight"
        self._ffn_norm_weight_name = f"{weight_prefix}.post_attention_layernorm.weight"
        self._q_norm_name = f"{weight_prefix}.self_attn.q_norm.weight"
        self._k_norm_name = f"{weight_prefix}.self_attn.k_norm.weight"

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
        self.qk_norm_weight_ = QKRMSNORMWeight(
            dim=self.head_dim,
            q_weight_name=self._q_norm_name,
            k_weight_name=self._k_norm_name,
            data_type=self.data_type_,
        )
