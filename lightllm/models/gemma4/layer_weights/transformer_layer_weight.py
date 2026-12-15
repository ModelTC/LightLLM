import torch

from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import ParameterWeight, RMSNormWeight
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.gemma4_packed_fused_moe_weight import (
    Gemma4PackedFusedMoeWeight,
)
from lightllm.common.basemodel.layer_weights.meta_weights.mm_weight import COLMMWeight, ROWMMWeight
from lightllm.utils.envs_utils import get_env_start_args


class Gemma4TransformerLayerWeight(TransformerLayerWeight):
    def __init__(self, layer_num, data_type, network_config, quant_cfg=None):
        super().__init__(layer_num, data_type, network_config, quant_cfg)

        self.q_head_num_ = network_config["num_attention_heads"]
        self.n_embed = network_config["hidden_size"]
        self.n_inter = network_config["intermediate_size"]
        self._is_moe = bool(network_config.get("enable_moe_block", False))
        layer_type = network_config["layer_types"][layer_num]
        self._is_sliding = layer_type == "sliding_attention"
        # Some E-series checkpoints leave num_global_key_value_heads = null;
        # HF treats that as "fall back to num_key_value_heads".
        num_global_kv = network_config.get("num_global_key_value_heads") or network_config["num_key_value_heads"]
        if self._is_sliding:
            self.head_dim = network_config["head_dim"]
            self.k_head_num_ = network_config["num_key_value_heads"]
            self._layer_k_eq_v = False
        else:
            self.head_dim = network_config["global_head_dim"]
            self.k_head_num_ = num_global_kv
            self._layer_k_eq_v = network_config.get("attention_k_eq_v", True)

        self.prefix = f"model.language_model.layers.{layer_num}"

        self._init_qkv()
        self._init_o()
        self._init_ffn()
        if self._is_moe:
            self._init_moe()
        self._init_norm()
        if network_config.get("hidden_size_per_layer_input"):
            self._init_ple()

    def _init_ple(self):
        ple_dim = self.network_config_["hidden_size_per_layer_input"]
        hidden_size = self.network_config_["hidden_size"]
        self.per_layer_input_gate_ = ROWMMWeight(
            in_dim=hidden_size,
            out_dims=[ple_dim],
            weight_names=f"{self.prefix}.per_layer_input_gate.weight",
            data_type=self.data_type_,
            tp_rank=0,
            tp_world_size=1,
        )
        self.per_layer_projection_ = ROWMMWeight(
            in_dim=ple_dim,
            out_dims=[hidden_size],
            weight_names=f"{self.prefix}.per_layer_projection.weight",
            data_type=self.data_type_,
            tp_rank=0,
            tp_world_size=1,
        )
        self.post_per_layer_input_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name=f"{self.prefix}.post_per_layer_input_norm.weight",
            data_type=self.data_type_,
        )

    def _init_qkv(self):
        in_dim = self.n_embed
        q_out_dim = self.q_head_num_ * self.head_dim
        kv_out_dim = self.k_head_num_ * self.head_dim

        self.q_proj = ROWMMWeight(
            in_dim=in_dim,
            out_dims=[q_out_dim],
            weight_names=f"{self.prefix}.self_attn.q_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("q_proj"),
        )
        self.k_proj = ROWMMWeight(
            in_dim=in_dim,
            out_dims=[kv_out_dim],
            weight_names=f"{self.prefix}.self_attn.k_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("k_proj"),
        )
        if not self._layer_k_eq_v:
            self.v_proj = ROWMMWeight(
                in_dim=in_dim,
                out_dims=[kv_out_dim],
                weight_names=f"{self.prefix}.self_attn.v_proj.weight",
                data_type=self.data_type_,
                quant_method=self.get_quant_method("v_proj"),
            )
        # For k_eq_v layers HF checkpoint has no v_proj weight; the inference
        # code aliases v = k at compute time, so no weight object is created.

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
        # Packed gate+up: ROWMMWeight stitches `gate_proj` and `up_proj` weights
        # along the output dim so the dense FFN runs one matmul + a fused
        # gelu*mul kernel (mirrors llama's gate_up_proj path).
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

    def _init_moe(self):
        enable_ep_moe = get_env_start_args().enable_ep_moe
        assert not enable_ep_moe, "Gemma-4 MoE packed expert weights currently support TP mode only."

        self.router_input_scale_ = ParameterWeight(
            weight_name=f"{self.prefix}.router.scale",
            data_type=self.data_type_,
            weight_shape=(self.n_embed,),
        )
        self.moe_gate = ROWMMWeight(
            in_dim=self.n_embed,
            out_dims=[self.network_config_["num_experts"]],
            weight_names=f"{self.prefix}.router.proj.weight",
            data_type=torch.float32,
            quant_method=self.get_quant_method("moe_gate"),
            tp_rank=0,
            tp_world_size=1,
        )
        self.experts = Gemma4PackedFusedMoeWeight(
            gate_proj_name="gate_proj",
            down_proj_name="down_proj",
            up_proj_name="up_proj",
            e_score_correction_bias_name="",
            weight_prefix=f"{self.prefix}.experts",
            n_routed_experts=self.network_config_["num_experts"],
            hidden_size=self.network_config_["hidden_size"],
            moe_intermediate_size=self.network_config_["moe_intermediate_size"],
            data_type=self.data_type_,
            quant_method=self.quant_cfg.get_quant_method(self.layer_num_, "fused_moe"),
            layer_num=self.layer_num_,
            network_config=self.network_config_,
            per_expert_scale_name=f"{self.prefix}.router.per_expert_scale",
        )

    def _init_norm(self):
        hidden_size = self.network_config_["hidden_size"]
        # Gemma-4 uses standard RMSNorm (x * rsqrt(var+eps) * w), NOT the
        # gemma2/3 (1+w) variant - do not swap in NoTpGEMMANormWeight.
        self.q_norm_weight_ = RMSNormWeight(
            dim=self.head_dim,
            weight_name=f"{self.prefix}.self_attn.q_norm.weight",
            data_type=self.data_type_,
        )
        self.k_norm_weight_ = RMSNormWeight(
            dim=self.head_dim,
            weight_name=f"{self.prefix}.self_attn.k_norm.weight",
            data_type=self.data_type_,
        )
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
        self.pre_feedforward_layernorm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name=f"{self.prefix}.pre_feedforward_layernorm.weight",
            data_type=self.data_type_,
        )
        self.post_feedforward_layernorm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name=f"{self.prefix}.post_feedforward_layernorm.weight",
            data_type=self.data_type_,
        )
        if self._is_moe:
            self.post_feedforward_layernorm_1_weight_ = RMSNormWeight(
                dim=hidden_size,
                weight_name=f"{self.prefix}.post_feedforward_layernorm_1.weight",
                data_type=self.data_type_,
            )
            self.pre_feedforward_layernorm_2_weight_ = RMSNormWeight(
                dim=hidden_size,
                weight_name=f"{self.prefix}.pre_feedforward_layernorm_2.weight",
                data_type=self.data_type_,
            )
            self.post_feedforward_layernorm_2_weight_ = RMSNormWeight(
                dim=hidden_size,
                weight_name=f"{self.prefix}.post_feedforward_layernorm_2.weight",
                data_type=self.data_type_,
            )
        self.layer_scalar_ = ParameterWeight(
            weight_name=f"{self.prefix}.layer_scalar",
            data_type=self.data_type_,
            weight_shape=(1,),
        )
