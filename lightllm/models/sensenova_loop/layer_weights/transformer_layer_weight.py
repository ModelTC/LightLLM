import torch

from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    COLMMWeight,
    FusedMoeWeight,
    GatedRMSNormWeight,
    NoTpGEMMANormWeight,
    ParameterWeight,
    QKGEMMANormWeight,
    QKVGatedROWNMMWeight,
    ROWMMWeight,
    TpParameterWeight,
)
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class SenseNovaLoopTransformerLayerWeight(TransformerLayerWeight):
    def __init__(self, layer_num, data_type, network_config, quant_cfg=None):
        num_full_attention_layers = network_config["full_attention_interval"]
        self.is_linear_attention_layer = (layer_num + 1) % num_full_attention_layers != 0
        self.n_routed_experts = network_config.get("num_experts", 0)
        self.is_moe = (
            network_config.get("num_experts", 0) > 0
            and layer_num not in network_config.get("mlp_only_layers", [])
            and (layer_num + 1) % network_config.get("decoder_sparse_step", 1) == 0
        )
        super().__init__(layer_num, data_type, network_config, quant_cfg)

    def _init_weight(self):
        execution_index = self.network_config_["loop_physical_indices"].index(self.layer_num_)
        self.is_linear_attention_layer = self.network_config_["layer_types"][execution_index] == "linear_attention"
        if self.is_linear_attention_layer:
            self._init_gdn_weight()
        else:
            self._init_qkv()
            self._init_o()

        if self.is_moe:
            self._init_moe()
        else:
            self._init_ffn()
        self._init_norm()
        self.mhc = self.network_config_.get("mhc")
        if self.mhc is not None and self.mhc["start"] <= self.layer_num_ < self.mhc["end"]:
            self._init_mhc()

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
        self.linear_num_v_heads = self.network_config_["linear_num_value_heads"]
        self.linear_num_k_heads = self.network_config_["linear_num_key_heads"]
        self.linear_k_head_dim = self.network_config_["linear_key_head_dim"]
        self.linear_v_head_dim = self.network_config_["linear_value_head_dim"]

    def _init_weight_names(self):
        self._q_weight_name = f"model.layers.{self.layer_num_}.self_attn.q_proj.weight"
        self._q_norm_name = f"model.layers.{self.layer_num_}.self_attn.q_norm.weight"
        self._q_bias_name = None
        self._k_weight_name = f"model.layers.{self.layer_num_}.self_attn.k_proj.weight"
        self._k_norm_name = f"model.layers.{self.layer_num_}.self_attn.k_norm.weight"
        self._k_bias_name = None
        self._v_weight_name = f"model.layers.{self.layer_num_}.self_attn.v_proj.weight"
        self._v_bias_name = None
        self._kv_weight_name = f"model.layers.{self.layer_num_}.self_attn.kv_proj.weight"
        self._kv_bias_name = None
        self._o_weight_name = f"model.layers.{self.layer_num_}.self_attn.o_proj.weight"
        self._o_bias_name = None
        self._att_norm_weight_name = f"model.layers.{self.layer_num_}.input_layernorm.weight"
        self._att_norm_bias_name = None
        self._ffn_norm_weight_name = f"model.layers.{self.layer_num_}.post_attention_layernorm.weight"
        self._ffn_norm_bias_name = None
        self._gate_weight_name = f"model.layers.{self.layer_num_}.mlp.gate_proj.weight"
        self._gate_bias_name = None
        self._up_weight_name = f"model.layers.{self.layer_num_}.mlp.up_proj.weight"
        self._up_bias_name = None
        self._gate_up_weight_name = f"model.layers.{self.layer_num_}.mlp.gate_up_proj.weight"
        self._gate_up_bias_name = None
        self._down_weight_name = f"model.layers.{self.layer_num_}.mlp.down_proj.weight"
        self._down_bias_name = None

    def _init_qkv(self):
        in_dim = self.n_embed
        self._o_gate_weight_name = f"model.layers.{self.layer_num_}.self_attn.o_gate_proj.weight"
        qkv_quant = self.get_quant_method("qkv_proj")
        self.qkvo_gate_proj = QKVGatedROWNMMWeight(
            in_dim=in_dim,
            q_head_num=self.q_head_num_,
            kv_head_num=self.k_head_num_,
            head_dim=self.head_dim,
            weight_names=[self._q_weight_name, self._k_weight_name, self._v_weight_name, self._o_gate_weight_name],
            data_type=self.data_type_,
            bias_names=[self._q_bias_name, self._k_bias_name, self._v_bias_name, None],
            quant_method=qkv_quant,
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
        self.att_norm_weight_ = NoTpGEMMANormWeight(
            dim=hidden_size,
            weight_name=self._att_norm_weight_name,
            data_type=self.data_type_,
        )
        self.ffn_norm_weight_ = NoTpGEMMANormWeight(
            dim=hidden_size,
            weight_name=self._ffn_norm_weight_name,
            data_type=self.data_type_,
        )
        if not self.is_linear_attention_layer:
            self.qk_norm_weight_ = QKGEMMANormWeight(
                dim=self.head_dim,
                q_weight_name=self._q_norm_name,
                k_weight_name=self._k_norm_name,
                data_type=self.data_type_,
            )

    def _init_moe(self):
        moe_intermediate_size = self.network_config_["moe_intermediate_size"]
        self.moe_gate = ROWMMWeight(
            in_dim=self.network_config_["hidden_size"],
            out_dims=[self.n_routed_experts],
            weight_names=f"model.layers.{self.layer_num_}.mlp.gate.weight",
            data_type=self.data_type_,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        enable_ep_moe = get_env_start_args().enable_ep_moe
        # Fused shared expert is only supported in TP mode. EP keeps the shared
        # expert as a separate FFN and adds its output after routed MoE.
        self.num_fused_shared_experts = 0 if enable_ep_moe else 1
        self.shared_expert_gate = ROWMMWeight(
            in_dim=self.network_config_["hidden_size"],
            out_dims=[1],
            weight_names=f"model.layers.{self.layer_num_}.mlp.shared_expert_gate.weight",
            data_type=self.data_type_,
            bias_names=None,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self.experts = FusedMoeWeight(
            gate_proj_name="gate_proj",
            down_proj_name="down_proj",
            up_proj_name="up_proj",
            e_score_correction_bias_name="",
            weight_prefix=f"model.layers.{self.layer_num_}.mlp.experts",
            n_routed_experts=self.n_routed_experts,
            hidden_size=self.network_config_["hidden_size"],
            moe_intermediate_size=moe_intermediate_size,
            data_type=self.data_type_,
            quant_method=self.quant_cfg.get_quant_method(self.layer_num_, "fused_moe"),
            num_fused_shared_experts=self.num_fused_shared_experts,
            layer_num=self.layer_num_,
            network_config=self.network_config_,
        )
        if enable_ep_moe:
            self._init_moe_shared_expert_ffn()
        return

    def _init_moe_shared_expert_ffn(self):
        hidden_size = self.network_config_["hidden_size"]
        prefix = f"model.layers.{self.layer_num_}.mlp.shared_expert"
        inter_size = self.network_config_["shared_expert_intermediate_size"]
        self.gate_up_proj = ROWMMWeight(
            in_dim=hidden_size,
            out_dims=[inter_size, inter_size],
            weight_names=[f"{prefix}.gate_proj.weight", f"{prefix}.up_proj.weight"],
            data_type=self.data_type_,
            quant_method=self.get_quant_method("gate_up_proj"),
            tp_rank=0,
            tp_world_size=1,
        )
        self.down_proj = COLMMWeight(
            in_dim=inter_size,
            out_dims=[hidden_size],
            weight_names=f"{prefix}.down_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("down_proj"),
            tp_rank=0,
            tp_world_size=1,
        )

    def _split_q_with_gate(self, weights):
        if self._q_weight_name in weights:
            weight = weights[self._q_weight_name]
            num_heads = self.q_head_num_
            weight = weight.view(num_heads * 2, self.head_dim, -1)
            _q_proj = weight[0::2].reshape(-1, weight.shape[-1])
            _gate_proj = weight[1::2].reshape(-1, weight.shape[-1])
            weights[self._q_weight_name] = _q_proj
            weights[self._o_gate_weight_name] = _gate_proj

        if self.is_linear_attention_layer:
            return
        quant_method = self.qkvo_gate_proj.quant_method
        if quant_method.method_name not in ("awq", "awq_marlin"):
            return

        # AWQ GEMM stores output channels on the last axis, packed for qweight and qzeros.
        for suffix, factor in (
            ("qweight", quant_method.pack_factor),
            ("qzeros", quant_method.pack_factor),
            ("scales", 1),
        ):
            q_name = self._q_weight_name.removesuffix(".weight") + f".{suffix}"
            weight = weights.get(q_name)
            head_width = self.head_dim // factor
            if weight is None or weight.shape[-1] != 2 * self.q_head_num_ * head_width:
                continue
            q, gate = weight.reshape(weight.shape[0], self.q_head_num_, 2, head_width).unbind(dim=2)
            gate_name = self._o_gate_weight_name.removesuffix(".weight") + f".{suffix}"
            weights[q_name] = q.flatten(1)
            weights[gate_name] = gate.flatten(1)

    def _rename_shared_expert_to_moe_expert(self, weights):
        if self.num_fused_shared_experts != 1:
            return
        assert not get_env_start_args().enable_ep_moe, "fused shared expert is only supported in TP mode"
        assert self.num_fused_shared_experts == 1, "only one fused shared expert is supported"

        # When the shared expert is fused into MoE, load it as the last routed expert.
        # The fused MoE kernel then treats expert id n_routed_experts as this shared expert.
        old_prefix = f"model.layers.{self.layer_num_}.mlp.shared_expert"
        new_prefix = f"model.layers.{self.layer_num_}.mlp.experts.{self.n_routed_experts}"
        suffixes = [
            self.experts.quant_method.weight_suffix,
            self.experts.quant_method.weight_scale_suffix,
            self.experts.quant_method.weight_zero_point_suffix,
        ]
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            for suffix in suffixes:
                if suffix is None:
                    continue
                old_name = f"{old_prefix}.{proj_name}.{suffix}"
                if old_name in weights:
                    weights[f"{new_prefix}.{proj_name}.{suffix}"] = weights[old_name]

    def _init_gdn_weight(self):
        prefix = f"model.layers.{self.layer_num_}.linear_attn"
        hidden_size = self.network_config_["hidden_size"]
        qk_dim = self.linear_num_k_heads * self.linear_k_head_dim
        v_dim = self.linear_num_v_heads * self.linear_v_head_dim
        conv1d_channels = qk_dim + qk_dim + v_dim  # q + k + v concatenated
        kernel_size = self.network_config_.get("linear_conv_kernel_dim", 4)

        # Conv1d weight: after _preprocess_weight, shape is [channels, kernel_size].
        self.linear_conv1d = ROWMMWeight(
            in_dim=kernel_size,
            out_dims=[conv1d_channels],
            weight_names=f"{prefix}.conv1d.weight",
            data_type=self.data_type_,
            quant_method=None,
        )

        # The attention kernels consume [q, k, v, z, b, a].
        self._init_gdn_in_proj(
            out_dims=[qk_dim, qk_dim, v_dim, v_dim, self.linear_num_v_heads, self.linear_num_v_heads],
            weight_names=[f"{prefix}.in_proj_{part}.weight" for part in ("q", "k", "v", "z", "b", "a")],
            quant_method=self.get_quant_method("in_proj_weight"),
        )

        self.linear_out_proj = COLMMWeight(
            in_dim=v_dim,
            out_dims=[hidden_size],
            weight_names=f"{prefix}.out_proj.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("out_proj_weight"),
        )

        self.linear_dt_bias = TpParameterWeight(
            weight_name=f"{prefix}.dt_bias",
            data_type=torch.float32,
            bias_name=None,
            weight_shape=(self.linear_num_v_heads,),  # Full shape before TP split
            bias_shape=None,
        )

        self.linear_A_log = TpParameterWeight(
            weight_name=f"{prefix}.A_log",
            data_type=torch.float32,
            bias_name=None,
            weight_shape=(self.linear_num_v_heads,),  # Full shape before TP split
            bias_shape=None,
        )

        # Norm is applied per-head across head_dim, not across all heads
        linear_norm_dim = self.linear_v_head_dim
        self.linear_norm = GatedRMSNormWeight(
            dim=linear_norm_dim,
            weight_name=f"{prefix}.norm.weight",
            data_type=self.data_type_,
        )

    def _preprocess_weight(self, weights):
        linear_conv1d_weight_name = f"model.layers.{self.layer_num_}.linear_attn.conv1d.weight"
        linear_conv1d_bias_name = f"model.layers.{self.layer_num_}.linear_attn.conv1d.bias"

        if linear_conv1d_weight_name in weights:
            weights[linear_conv1d_weight_name] = self._parse_linear_conv1d(
                weights[linear_conv1d_weight_name].squeeze(1)
            )
        if linear_conv1d_bias_name in weights:
            weights[linear_conv1d_bias_name] = self._parse_linear_conv1d(weights[linear_conv1d_bias_name])

        self._split_linear_in_proj_qkv(weights)

    def _parse_linear_conv1d(self, weight):
        qk_dim = self.linear_num_k_heads * self.linear_k_head_dim
        v_dim = self.linear_num_v_heads * self.linear_v_head_dim
        q, k, v = torch.split(weight, [qk_dim, qk_dim, v_dim], dim=0)
        q_splits = q.chunk(self.tp_world_size_, dim=0)
        k_splits = k.chunk(self.tp_world_size_, dim=0)
        v_splits = v.chunk(self.tp_world_size_, dim=0)
        new_weight = torch.cat(
            [torch.cat([q_splits[i], k_splits[i], v_splits[i]], dim=0) for i in range(self.tp_world_size_)], dim=0
        )
        return new_weight

    def _init_gdn_in_proj(self, out_dims, weight_names, quant_method):
        """Keep the excluded beta/alpha projections in their floating-point layout."""
        self.linear_gate_proj = None
        if quant_method.method_name in ("awq", "awq_marlin"):
            quantization = quant_method.hf_quantization_config or {}
            excluded = {
                name.replace("model.language_model.", "model.", 1)
                for name in (quantization.get("modules_to_not_convert") or ())
            }
            gate_weights = weight_names[-2:]
            gate_modules = [name.removesuffix(".weight") for name in gate_weights]
            if all(any(module == name or module.endswith(f".{name}") for name in excluded) for module in gate_modules):
                self.linear_gate_proj = ROWMMWeight(
                    in_dim=self.network_config_["hidden_size"],
                    out_dims=out_dims[-2:],
                    weight_names=gate_weights,
                    data_type=self.data_type_,
                )
                out_dims, weight_names = out_dims[:-2], weight_names[:-2]

        self.linear_in_proj = ROWMMWeight(
            in_dim=self.network_config_["hidden_size"],
            out_dims=out_dims,
            weight_names=weight_names,
            data_type=self.data_type_,
            quant_method=quant_method,
        )

    def _split_linear_in_proj_qkv(self, weights):
        prefix = f"model.layers.{self.layer_num_}.linear_attn"
        qk_dim = self.linear_num_k_heads * self.linear_k_head_dim
        v_dim = self.linear_num_v_heads * self.linear_v_head_dim
        quant_method = self.linear_in_proj.quant_method
        layouts = [("weight", 0, 1)]
        if quant_method.method_name in ("awq", "awq_marlin"):
            pack_factor = quant_method.pack_factor
            layouts.extend([("qweight", -1, pack_factor), ("qzeros", -1, pack_factor), ("scales", -1, 1)])

        for suffix, axis, factor in layouts:
            qkv_name = f"{prefix}.in_proj_qkv.{suffix}"
            qkv = weights.get(qkv_name)
            if qkv is None:
                continue
            sizes = [qk_dim // factor, qk_dim // factor, v_dim // factor]
            if qkv.shape[axis] != sum(sizes):
                logger.warning(
                    f"Layer {self.layer_num_}: unexpected {qkv_name} shape "
                    f"{tuple(qkv.shape)}, expected dimension {axis} to be {sum(sizes)}; skip split"
                )
                continue
            for part, tensor in zip(("q", "k", "v"), torch.split(qkv, sizes, dim=axis)):
                weights[f"{prefix}.in_proj_{part}.{suffix}"] = tensor
            del weights[qkv_name]

    def _init_mhc(self):
        prefix = f"model.layers.{self.layer_num_}"
        streams = self.mhc["streams"]
        mix_size = (2 + streams) * streams
        flattened_hidden = streams * self.n_embed
        self.mhc_attn = ParameterWeight(
            weight_name=f"{prefix}.mhc_attn.weight",
            bias_name=f"{prefix}.mhc_attn.bias",
            data_type=torch.float32,
            weight_shape=(mix_size, flattened_hidden),
            bias_shape=(mix_size,),
        )
        self.mhc_ffn = ParameterWeight(
            weight_name=f"{prefix}.mhc_ffn.weight",
            bias_name=f"{prefix}.mhc_ffn.bias",
            data_type=torch.float32,
            weight_shape=(mix_size, flattened_hidden),
            bias_shape=(mix_size,),
        )

    def load_hf_weights(self, weights):
        self._split_q_with_gate(weights)
        if self.is_moe:
            self._rename_shared_expert_to_moe_expert(weights)
        if self.is_linear_attention_layer:
            self._preprocess_weight(weights)
        if self.is_moe:
            split_fused_expert_weights(
                weights,
                self.layer_num_,
                self.network_config_["moe_intermediate_size"],
            )
        super().load_hf_weights(weights)


def split_fused_expert_weights(weights: dict, layer_num: int, moe_intermediate_size: int):
    """将 HF 打包的 fused MoE expert 权重拆成按 expert 索引的独立权重。

    部分 checkpoint（如 Qwen3-MoE）把所有 expert 的 gate/up/down 压成
    ``mlp.experts.{gate_up,gate,up,down}_proj`` 的打包张量
    （首维为 expert 数）。本函数只处理 ``model.layers.{layer_num}`` 下的这类
    key：弹出打包权重，再写入
    ``mlp.experts.{expert_idx}.{gate,up,down}_proj.weight``，供后续按 expert
    加载。若存在 fused ``gate_up_proj``，还会按 ``moe_intermediate_size``
    沿 intermediate 维切成 gate / up。
    """
    layer_prefix = f"model.layers.{layer_num}."
    keys = list(weights.keys())

    for k in keys:
        if not k.startswith(layer_prefix):
            continue

        if "mlp.experts.gate_up_proj" in k:
            fused_weight = weights.pop(k)
            prefix = k.rsplit(".gate_up_proj", 1)[0]
            gate_weight = fused_weight[:, :moe_intermediate_size, :]
            up_weight = fused_weight[:, moe_intermediate_size:, :]

            for expert_idx in range(fused_weight.shape[0]):
                weights[f"{prefix}.{expert_idx}.gate_proj.weight"] = gate_weight[expert_idx]
                weights[f"{prefix}.{expert_idx}.up_proj.weight"] = up_weight[expert_idx]

        elif "mlp.experts.gate_proj" in k:
            gate_weight = weights.pop(k)
            prefix = k.rsplit(".gate_proj", 1)[0]
            for expert_idx in range(gate_weight.shape[0]):
                weights[f"{prefix}.{expert_idx}.gate_proj.weight"] = gate_weight[expert_idx]

        elif "mlp.experts.up_proj" in k:
            up_weight = weights.pop(k)
            prefix = k.rsplit(".up_proj", 1)[0]
            for expert_idx in range(up_weight.shape[0]):
                weights[f"{prefix}.{expert_idx}.up_proj.weight"] = up_weight[expert_idx]

        elif "mlp.experts.down_proj" in k:
            down_weight = weights.pop(k)
            prefix = k.rsplit(".down_proj", 1)[0]
            for expert_idx in range(down_weight.shape[0]):
                weights[f"{prefix}.{expert_idx}.down_proj.weight"] = down_weight[expert_idx]
