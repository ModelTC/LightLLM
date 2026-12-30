import torch

from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    COLMMWeight,
    FusedMoeWeight,
    GatedRMSNormWeight,
    NoTpGEMMANormWeight,
    QKGEMMANormWeight,
    QKVGatedROWNMMWeight,
    ROWMMWeight,
    TpParameterWeight,
)
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class Qwen35TransformerLayerWeight(TransformerLayerWeight):
    def __init__(self, layer_num, data_type, network_config, quant_cfg=None):
        super().__init__(layer_num, data_type, network_config, quant_cfg)

        num_full_attention_layers = network_config["full_attention_interval"]
        self.is_linear_attention_layer = (layer_num + 1) % num_full_attention_layers != 0
        self.n_routed_experts = network_config.get("num_experts", 0)
        self.is_moe = (
            network_config.get("num_experts", 0) > 0
            and layer_num not in network_config.get("mlp_only_layers", [])
            and (layer_num + 1) % network_config.get("decoder_sparse_step", 1) == 0
        )

        self.n_embed = network_config["hidden_size"]
        self.q_head_num_ = network_config["num_attention_heads"]
        self.k_head_num_ = network_config["num_key_value_heads"]
        self.head_dim = network_config.get("head_dim", self.n_embed // self.q_head_num_)
        self.n_inter = network_config.get("intermediate_size", -1)
        self.linear_num_v_heads = network_config["linear_num_value_heads"]
        self.linear_num_k_heads = network_config["linear_num_key_heads"]
        self.linear_k_head_dim = network_config["linear_key_head_dim"]
        self.linear_v_head_dim = network_config["linear_value_head_dim"]

        self.prefix = f"model.layers.{layer_num}"
        self._q_weight_name = f"{self.prefix}.self_attn.q_proj.weight"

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

    def _init_qkv(self):
        in_dim = self.n_embed
        self._o_gate_weight_name = f"{self.prefix}.self_attn.o_gate_proj.weight"
        qkv_quant = self.get_quant_method("qkv_proj")
        self.qkvo_gate_proj = QKVGatedROWNMMWeight(
            in_dim=in_dim,
            q_head_num=self.q_head_num_,
            kv_head_num=self.k_head_num_,
            head_dim=self.head_dim,
            weight_names=[
                self._q_weight_name,
                f"{self.prefix}.self_attn.k_proj.weight",
                f"{self.prefix}.self_attn.v_proj.weight",
                self._o_gate_weight_name,
            ],
            data_type=self.data_type_,
            quant_method=qkv_quant,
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
        hidden_size = self.network_config_["hidden_size"]
        self.att_norm_weight_ = NoTpGEMMANormWeight(
            dim=hidden_size,
            weight_name=f"{self.prefix}.input_layernorm.weight",
            data_type=self.data_type_,
        )
        self.ffn_norm_weight_ = NoTpGEMMANormWeight(
            dim=hidden_size,
            weight_name=f"{self.prefix}.post_attention_layernorm.weight",
            data_type=self.data_type_,
        )
        if not self.is_linear_attention_layer:
            self.qk_norm_weight_ = QKGEMMANormWeight(
                dim=self.head_dim,
                q_weight_name=f"{self.prefix}.self_attn.q_norm.weight",
                k_weight_name=f"{self.prefix}.self_attn.k_norm.weight",
                data_type=self.data_type_,
            )

    def _init_moe(self):
        moe_intermediate_size = self.network_config_["moe_intermediate_size"]
        self.moe_gate = ROWMMWeight(
            in_dim=self.network_config_["hidden_size"],
            out_dims=[self.n_routed_experts],
            weight_names=f"{self.prefix}.mlp.gate.weight",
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
            weight_names=f"{self.prefix}.mlp.shared_expert_gate.weight",
            data_type=self.data_type_,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self.experts = FusedMoeWeight(
            gate_proj_name="gate_proj",
            down_proj_name="down_proj",
            up_proj_name="up_proj",
            e_score_correction_bias_name="",
            weight_prefix=f"{self.prefix}.mlp.experts",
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
        prefix = f"{self.prefix}.mlp.shared_expert"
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
        prefix = f"{self.prefix}.linear_attn"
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
        # Offline FP8 checkpoints already carry scales for their own layout.
        online_block_fp8 = (
            quant_method.method_name == "fp8w8a8-b128-deepgemm"
            and not self.quant_cfg.quantized_weight
            and (out_dims[-1] // self.tp_world_size_) % quant_method.block_size != 0
        )
        weight_cls = _GdnBlockFP8InProj if online_block_fp8 else ROWMMWeight
        self.linear_in_proj = weight_cls(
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


class _GdnBlockFP8InProj(ROWMMWeight):
    """在 DeepGEMM 在线 FP8 量化时，将 GDN 输入投影末尾的 B、A 合成一段量化。

    以 Qwen3.5-27B 的 TP1 为例，Q、K、V、Z、B、A 的输出维度依次为
    [2048, 2048, 6144, 6144, 48, 48]。DeepGEMM 按 128 × 128 的权重块计算
    scale，前四段恰好对齐，B 和 A 的 96 行落在同一个输出分块内。若分别量化，
    B 和 A 会各占一行 scale，而整个矩阵在此处只需要一行。因此创建权重时，
    两个未对齐的分段会触发 DeepGEMM 的维度检查，导致模型启动失败。

    将 B、A 合并为 96 行后，只有末段未对齐。每 128 个输入列对应的 B、A 权重
    共用一个 scale，整个矩阵的 scale 行数从 130 降至正确的 129。

    DeepGEMM 的 BF16 输出行宽还需按 16 字节对齐。TP8 下每个 rank 输出 2060 列，
    末尾补 4 行零权重后可计算 2064 列。返回前裁掉补齐的列，保持 GDN 内核读取的
    [Q, K, V, Z, B, A] 顺序和各段维度不变。
    """

    def __init__(self, in_dim, out_dims, weight_names, data_type, quant_method):
        # in_proj_ba 仅供 ROWMMWeight 为合并后的末段分配权重和 scale。
        # 加载时仍用 checkpoint 中原有的 in_proj_b 和 in_proj_a 两个名称。
        self.ba_names = weight_names[-2:]
        self.ba_parts = {}
        super().__init__(
            in_dim=in_dim,
            out_dims=[*out_dims[:-2], sum(out_dims[-2:])],
            weight_names=[*weight_names[:-2], weight_names[-2].replace("in_proj_b.", "in_proj_ba.")],
            data_type=data_type,
            quant_method=quant_method,
        )

    def _create_weight(self):
        # ROWMMWeight 已完成 TP 切分，只需按本地输出宽度在 BA 末尾补齐。
        self.pad_rows = -sum(self.out_dims) % 8
        self.out_dims[-1] += self.pad_rows
        super()._create_weight()

    def _load_weight(self, param_name, weights, sub_child_index):
        if sub_child_index != len(self.weight_names) - 1:
            return super()._load_weight(param_name, weights, sub_child_index)

        # B 和 A 可能来自不同的 checkpoint 分片，加载顺序也不固定。
        # 先分别做 TP 切分，缓存当前 rank 的切片，等两者到齐后按 [B_rank, A_rank] 拼接。
        # 若先拼接再切分，TP2 下 rank 0 会拿到全部 B，rank 1 会拿到全部 A。
        for name in self.ba_names:
            if name in weights:
                self.ba_parts[name] = self.param_slicer._slice_weight(weights[name])
        if len(self.ba_parts) == 2:
            ba = torch.cat([self.ba_parts.pop(name) for name in self.ba_names], dim=0)
            if self.pad_rows:
                ba = torch.nn.functional.pad(ba, (0, 0, 0, self.pad_rows))
            self.quant_method.load_weight(ba, self.mm_param_list[sub_child_index])

    def mm(self, input_tensor, out=None, use_custom_tensor_mananger=True):
        if not self.pad_rows:
            return super().mm(input_tensor, out, use_custom_tensor_mananger)

        # 调用方提供的 out 只有有效列，不能让 DeepGEMM 直接向其中写入补齐列。
        padded_out = None if out is None else out.new_empty((input_tensor.shape[0], sum(self.out_dims)))
        result = super().mm(input_tensor, padded_out, use_custom_tensor_mananger)[:, : -self.pad_rows]
        return result if out is None else out.copy_(result)
