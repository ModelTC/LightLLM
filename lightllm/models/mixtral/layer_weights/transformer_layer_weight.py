from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    COLMMWeight,
    FusedMoeWeight,
    KVROWNMMWeight,
    RMSNormWeight,
    ROWMMWeight,
)
from lightllm.utils.envs_utils import get_env_start_args


class MixtralTransformerLayerWeight(TransformerLayerWeight):
    def __init__(self, layer_num, data_type, network_config, quant_cfg=None):
        super().__init__(layer_num, data_type, network_config, quant_cfg)

        self.n_embed = network_config["hidden_size"]
        self.q_head_num_ = network_config["num_attention_heads"]
        self.k_head_num_ = network_config["num_key_value_heads"]
        self.head_dim = network_config.get("head_dim", self.n_embed // self.q_head_num_)
        self.n_inter = network_config.get("intermediate_size", -1)
        self.n_routed_experts = network_config["num_local_experts"]

        self.prefix = f"model.layers.{layer_num}"
        self.moe_gate_weight_name = f"{self.prefix}.block_sparse_moe.gate.weight"
        self.moe_gate_bias_name = None

        self._init_qkv()
        self._init_o()
        self._init_moe()
        self._init_norm()

    def _init_qkv(self):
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

    def _init_norm(self):
        hidden_size = self.network_config_["hidden_size"]
        self.att_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name=f"{self.prefix}.input_layernorm.weight",
            data_type=self.data_type_,
        )
        self.ffn_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name=f"{self.prefix}.post_attention_layernorm.weight",
            data_type=self.data_type_,
        )

    def _init_moe(self):
        inter_size = self.network_config_["intermediate_size"]

        self.moe_gate = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.n_routed_experts],
            weight_names=self.moe_gate_weight_name,
            data_type=self.data_type_,
            bias_names=self.moe_gate_bias_name,
            quant_method=self.get_quant_method("moe_gate"),
            tp_rank=0,
            tp_world_size=1,  # no tensor parallelism
        )
        assert get_env_start_args().enable_ep_moe, "Mixtral only support tp mode."
        self.experts = FusedMoeWeight(
            gate_proj_name="w1",
            down_proj_name="w2",
            up_proj_name="w3",
            e_score_correction_bias_name="",
            weight_prefix=f"{self.prefix}.block_sparse_moe.experts",
            n_routed_experts=self.n_routed_experts,
            hidden_size=self.n_embed,
            moe_intermediate_size=inter_size,
            data_type=self.data_type_,
            quant_method=self.quant_cfg.get_quant_method(self.layer_num_, "fused_moe"),
            layer_num=self.layer_num_,
            network_config=self.network_config_,
        )
