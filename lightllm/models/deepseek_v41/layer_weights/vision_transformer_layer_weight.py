import torch

from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    COLMMWeight,
    FusedMoeWeight,
    MMWeightTpl,
    ParameterWeight,
    RMSNormWeight,
    ROWBMMWeight,
    ROWMMWeight,
    TpAttSinkWeight,
)
from lightllm.common.basemodel.layer_weights.meta_weights.mm_weight.mm_weight import BMMWeightTpl
from lightllm.utils.device_utils import is_hopper
from lightllm.utils.envs_utils import enable_env_vars, get_env_start_args

from .vision_engram_weight import DeepseekV41VisionEngramWeight
from .vision_quant_utils import prepare_fp8_weights


class DeepseekV41VisionTransformerLayerWeight(TransformerLayerWeight):
    def __init__(self, layer_num, data_type, network_config, quant_cfg):
        super().__init__(layer_num, data_type, network_config, quant_cfg)

        cfg = network_config
        self.hidden = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.head_dim = cfg["head_dim"]
        self.rope_dim = cfg["qk_rope_head_dim"]
        self.q_lora_rank = cfg["q_lora_rank"]
        self.o_lora_rank = cfg["o_lora_rank"]
        self.o_groups = cfg["o_groups"]
        self.index_n_heads = cfg["index_n_heads"]
        self.index_head_dim = cfg["index_head_dim"]
        self.n_routed_experts = cfg["n_routed_experts"]
        self.moe_inter = cfg["moe_intermediate_size"]
        self.num_hash_layers = cfg["num_hash_layers"]
        self.vocab_size = cfg["vocab_size"]
        self.hc_mult = cfg["hc_mult"]
        self.mix_hc = (2 + self.hc_mult) * self.hc_mult
        self.compress_ratio = cfg["compress_ratios"][self.layer_num_]
        self.has_compressor = self.layer_num_ in cfg["kv_source_layer_ids"]
        self.has_indexer = self.layer_num_ in cfg["index_source_layer_ids"]
        self.has_engram = self.layer_num_ in cfg["engram_layer_ids"]
        self.is_hash = self.layer_num_ < self.num_hash_layers
        self.has_vision = cfg.get("vision_n_layers", 0) > 0
        self.prefix = f"layers.{self.layer_num_}"
        # TP folds the shared expert into the routed expert list. EP keeps it separate
        # so combine can overlap it. MXFP4 routed experts use a different packed layout.
        args = get_env_start_args()
        self.num_fused_shared_experts = 0
        if args.enable_fused_shared_experts and not args.enable_ep_moe:
            moe_quant = self.quant_cfg.get_quant_method(self.layer_num_, "fused_moe")
            if moe_quant.method_name != "fp4fp8-b32-deepgemm":
                self.num_fused_shared_experts = int(cfg.get("n_shared_experts", 1))

        self._init_qkvo()
        if self.has_compressor:
            self._init_compressor()
        if self.has_indexer:
            self._init_indexer()
        self._init_moe()
        self._init_norm()
        self._init_hyper_connection()
        if self.has_engram:
            self._init_engram()

    def _init_engram(self):
        cfg = self.network_config_
        prefix = f"{self.prefix}.engram"
        index = cfg["engram_layer_ids"].index(self.layer_num_)
        self.engram_embed_ = DeepseekV41VisionEngramWeight(
            weight_name=f"{prefix}.embed.weight",
            scale_name=f"{prefix}.embed.scale",
            table_rows=cfg["engram_num_embeddings"][index],
            dim=cfg["engram_head_dim"],
            output_dtype=torch.bfloat16,
            offload=True,
        )
        self.engram_wkv_ = ROWMMWeight(
            in_dim=(cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"] * cfg["engram_head_dim"],
            out_dims=[(self.hc_mult + 1) * self.hidden],
            weight_names=f"{prefix}.wkv.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("engram_wkv"),
            tp_rank=0,
            tp_world_size=1,
        )
        self.engram_q_ = ParameterWeight(f"{prefix}.q_weight", self.data_type_, (self.hc_mult, self.hidden))
        self.engram_k_ = ParameterWeight(f"{prefix}.k_weight", self.data_type_, (self.hc_mult, self.hidden))

    # ------------------------------------------------------------------ attention
    def _init_qkvo(self):
        p = f"{self.prefix}.attn"
        # q low-rank A and kv (single replicated head) both consume the same attention input ->
        # fuse into one fp8 GEMM; _get_qkv splits the [q_lora_rank | head_dim] output. (q_b is
        # column-parallel over heads.)
        self.wq_a_wkv_ = ROWMMWeight(
            in_dim=self.hidden,
            out_dims=[self.q_lora_rank, self.head_dim],
            weight_names=[f"{p}.wq_a.weight", f"{p}.wkv.weight"],
            data_type=self.data_type_,
            quant_method=self.get_quant_method("wq_a"),
            tp_rank=0,
            tp_world_size=1,
        )
        self.wq_b_ = ROWMMWeight(
            in_dim=self.q_lora_rank,
            out_dims=[self.n_heads * self.head_dim],
            weight_names=f"{p}.wq_b.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("wq_b"),
        )
        self.q_norm_ = RMSNormWeight(dim=self.q_lora_rank, weight_name=f"{p}.q_norm.weight", data_type=self.data_type_)
        self.kv_norm_ = RMSNormWeight(dim=self.head_dim, weight_name=f"{p}.kv_norm.weight", data_type=self.data_type_)
        # Sparse FlashMLA requires sink weights for every head in its 64-head tiles.
        self.attn_sink_ = TpAttSinkWeight(
            all_q_head_num=self.n_heads,
            weight_name=f"{p}.attn_sink",
            data_type=torch.float32,
            head_padding_multiple=64,
        )
        # grouped low-rank output projection (wo_a per-group [in, o_lora], wo_b row-parallel
        # [groups*o_lora -> hidden]).
        per_group_in = self.n_heads * self.head_dim // self.o_groups
        self.wo_b_ = COLMMWeight(
            in_dim=self.o_groups * self.o_lora_rank,
            out_dims=[self.hidden],
            weight_names=f"{p}.wo_b.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("wo_b"),
        )
        # 标记 wo_a 是否走 Hopper 原生 FP8-B128 分组 DeepGEMM 路径，由 _get_o 读取。
        self.wo_a_is_fp8_grouped = False
        # 按 padding 后的 token 数缓存 DeepGEMM 分组 GEMM 所需的静态 int32 m_indices 表，供 CUDA Graph 复用。
        self.wo_a_m_indices_cache = {}
        # Match the official BF16 wo_a computation by default; opt in to native FP8-B128 grouped wo_a on Hopper.
        # A single local group uses GEMM; multiple groups use batched GEMM.
        self.o_proj_use_mm = (self.o_groups // self.tp_world_size_) == 1
        if self.o_proj_use_mm:
            self.wo_a_ = ROWMMWeight(
                in_dim=per_group_in,
                out_dims=[self.o_groups * self.o_lora_rank],
                weight_names=f"{p}.wo_a.weight",
                data_type=self.data_type_,
                quant_method=None,
            )
        else:
            quant_cfg = self.network_config_.get("quantization_config") or {}
            wo_a_qm = self.get_quant_method("wo_a")
            wo_b_qm = self.wo_b_.quant_method
            # 环境变量 LIGHTLLM_DSV4_FP8_WO_A（默认 False，重启生效，遵循 enable_env_vars: ON/TRUE/1）：
            # 作用：在 Hopper（SM90）FP8-B128 部署中保留 wo_a 原生 FP8 权重，以融合转置量化 + 分组 DeepGEMM 衔接 wo_b。
            # 价值：8x H100/H200 上可节省约 1.44 GiB/GPU 权重显存，并降低 Decode 投影延迟约 0.15~0.22 ms/round。
            # 约束：仅在 Hopper GPU、FP8-B128 量化且分组维度按 128 对齐时生效，其余情况自动回退 BF16 路径。
            use_fp8_wo_a = (
                enable_env_vars("LIGHTLLM_DSV4_FP8_WO_A")
                and is_hopper()
                and quant_cfg.get("quant_method") == "fp8"
                and quant_cfg.get("weight_block_size", [128, 128]) == [128, 128]
                and per_group_in % 128 == 0
                and self.o_lora_rank % 128 == 0
                and wo_a_qm is not None
                and wo_b_qm is not None
                and wo_a_qm.method_name == "fp8w8a8-b128-deepgemm"
                and wo_b_qm.method_name == "fp8w8a8-b128-deepgemm"
            )
            if use_fp8_wo_a:
                from lightllm.common.quantization.deepgemm import build_wo_a_m_indices_cache

                self.wo_a_ = ROWMMWeight(
                    in_dim=per_group_in,
                    out_dims=[self.o_groups * self.o_lora_rank],
                    weight_names=f"{p}.wo_a.weight",
                    data_type=self.data_type_,
                    quant_method=wo_a_qm,
                )
                self.wo_a_is_fp8_grouped = True
                self.wo_a_m_indices_cache = build_wo_a_m_indices_cache(
                    device=self.wo_a_.mm_param.weight.device,
                    num_groups=self.o_groups // self.tp_world_size_,
                )
            else:
                self.wo_a_ = ROWBMMWeight(
                    dim0=self.o_groups,
                    dim1=per_group_in,
                    dim2=self.o_lora_rank,
                    weight_names=f"{p}.wo_a.weight",
                    data_type=self.data_type_,
                    quant_method=None,
                )

    # ------------------------------------------------------------------ compressor / indexer
    def _init_compressor(self):
        prefix = f"{self.prefix}.attn.compressor"
        names = [f"{prefix}.wkv.weight"]
        if self.compress_ratio == 2:
            names.append(f"{prefix}.wgate.weight")
        self.compressor_wkv_gate_ = ROWMMWeight(
            in_dim=self.hidden,
            out_dims=[self.head_dim] * len(names),
            weight_names=names,
            data_type=self.data_type_,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self.compressor_norm_ = RMSNormWeight(self.head_dim, f"{prefix}.norm.weight", self.data_type_)

    def _init_indexer(self):
        p = f"{self.prefix}.attn.indexer"
        # The Lightning-Indexer is REPLICATED across TP ranks (like sglang/vllm), not head-sharded:
        # q_lora and the attn input are already full on every rank, so each rank scores all
        # index_n_heads locally and the c4 top-k is identical everywhere -- no gather/all_reduce.
        # wq_b is FP8 in the checkpoint -> de-quantized to bf16 at load.
        self.idx_wq_b_ = ROWMMWeight(
            in_dim=self.q_lora_rank,
            out_dims=[self.index_n_heads * self.index_head_dim],
            weight_names=f"{p}.wq_b.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("idx_wq_b"),
            tp_rank=0,
            tp_world_size=1,
        )
        self.idx_weights_proj_ = ROWMMWeight(
            in_dim=self.hidden,
            out_dims=[self.index_n_heads],
            weight_names=f"{p}.weights_proj.weight",
            data_type=self.data_type_,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self._init_indexer_k()

    def _init_indexer_k(self):
        p = f"{self.prefix}.attn.indexer"
        if self.has_compressor:
            self.idx_wk_ = ROWMMWeight(
                in_dim=self.head_dim,
                out_dims=[self.index_head_dim],
                weight_names=f"{p}.wk.weight",
                data_type=self.data_type_,
                quant_method=None,
                tp_rank=0,
                tp_world_size=1,
            )
            self.idx_k_norm_ = RMSNormWeight(self.index_head_dim, f"{p}.k_norm.weight", self.data_type_)

    # ------------------------------------------------------------------ moe
    def _init_moe(self):
        p = f"{self.prefix}.ffn"
        # Router gate weights stay bf16, but DS4 routing consumes fp32 GEMM output
        # (SGLang linear_bf16_fp32 / vLLM router_logits_dtype=torch.float32).
        self.gate_weight_ = ROWMMWeight(
            in_dim=self.hidden,
            out_dims=[self.n_routed_experts],
            weight_names=f"{p}.gate.weight",
            data_type=torch.bfloat16,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        if self.is_hash:
            self.gate_tid2eid_ = ParameterWeight(
                weight_name=f"{p}.gate.tid2eid",
                data_type=torch.int64,
                weight_shape=(self.vocab_size, self.network_config_["num_experts_per_tok"]),
            )
        else:
            self.gate_bias_ = ParameterWeight(
                weight_name=f"{p}.gate.bias", data_type=torch.float32, weight_shape=(self.n_routed_experts,)
            )
        if self.has_vision:
            self.gate_bias_vl_ = ParameterWeight(
                weight_name=f"{p}.gate.bias_vl", data_type=torch.float32, weight_shape=(self.n_routed_experts,)
            )
        # The fused shared expert is loaded as expert n_routed_experts. Otherwise w1/w3
        # fuse gate/up and w2 projects down for the standalone shared FFN.
        if self.num_fused_shared_experts == 0:
            sp = f"{p}.shared_experts"
            # EP keeps a complete shared expert per rank, so its output needs no per-layer all-reduce.
            enable_ep_moe = get_env_start_args().enable_ep_moe
            shared_tp_rank = 0 if enable_ep_moe else None
            shared_tp_world_size = 1 if enable_ep_moe else None
            self.gate_up_proj = ROWMMWeight(
                in_dim=self.hidden,
                out_dims=[self.moe_inter, self.moe_inter],
                weight_names=[f"{sp}.w1.weight", f"{sp}.w3.weight"],
                data_type=self.data_type_,
                quant_method=self.get_quant_method("shared_gate"),
                tp_rank=shared_tp_rank,
                tp_world_size=shared_tp_world_size,
            )
            self.down_proj = COLMMWeight(
                in_dim=self.moe_inter,
                out_dims=[self.hidden],
                weight_names=f"{sp}.w2.weight",
                data_type=self.data_type_,
                quant_method=self.get_quant_method("shared_down"),
                tp_rank=shared_tp_rank,
                tp_world_size=shared_tp_world_size,
            )
        self.experts = FusedMoeWeight(
            gate_proj_name="w1",
            down_proj_name="w2",
            up_proj_name="w3",
            e_score_correction_bias_name="",
            weight_prefix=f"{p}.experts",
            n_routed_experts=self.n_routed_experts,
            hidden_size=self.hidden,
            moe_intermediate_size=self.moe_inter,
            data_type=self.data_type_,
            quant_method=self.quant_cfg.get_quant_method(self.layer_num_, "fused_moe"),
            num_fused_shared_experts=self.num_fused_shared_experts,
            layer_num=self.layer_num_,
            network_config=self.network_config_,
        )

    def _init_norm(self):
        self.attn_norm_ = RMSNormWeight(
            dim=self.hidden, weight_name=f"{self.prefix}.attn_norm.weight", data_type=self.data_type_
        )
        self.ffn_norm_ = RMSNormWeight(
            dim=self.hidden, weight_name=f"{self.prefix}.ffn_norm.weight", data_type=self.data_type_
        )

    def _init_hyper_connection(self):
        p = self.prefix
        self.hc_attn_fn_ = ParameterWeight(
            weight_name=f"{p}.hc_attn_fn",
            data_type=torch.float32,
            weight_shape=(self.mix_hc, self.hc_mult * self.hidden),
        )
        self.hc_attn_base_ = ParameterWeight(
            weight_name=f"{p}.hc_attn_base", data_type=torch.float32, weight_shape=(self.mix_hc,)
        )
        self.hc_attn_scale_ = ParameterWeight(
            weight_name=f"{p}.hc_attn_scale", data_type=torch.float32, weight_shape=(3,)
        )
        self.hc_ffn_fn_ = ParameterWeight(
            weight_name=f"{p}.hc_ffn_fn",
            data_type=torch.float32,
            weight_shape=(self.mix_hc, self.hc_mult * self.hidden),
        )
        self.hc_ffn_base_ = ParameterWeight(
            weight_name=f"{p}.hc_ffn_base", data_type=torch.float32, weight_shape=(self.mix_hc,)
        )
        self.hc_ffn_scale_ = ParameterWeight(
            weight_name=f"{p}.hc_ffn_scale", data_type=torch.float32, weight_shape=(3,)
        )

    # ------------------------------------------------------------------ loading
    def load_hf_weights(self, weights):
        matrix_weights = (
            weight for weight in self.__dict__.values() if isinstance(weight, (MMWeightTpl, BMMWeightTpl))
        )
        prepare_fp8_weights(
            weights,
            matrix_weights,
            self.data_type_,
            (self.network_config_.get("quantization_config") or {}).get("weight_block_size", [128, 128])[0],
        )
        if self.num_fused_shared_experts > 0:
            self._rename_shared_experts(weights)

        # MXFP4 loads expert .scale unchanged; FP8 expert kernels expect their own suffix.
        expert_scale_suffix = self.experts.quant_method.weight_scale_suffix
        if expert_scale_suffix is not None and expert_scale_suffix != "scale":
            expert_prefix = f"{self.prefix}.ffn.experts."
            for scale_name in tuple(weights):
                if scale_name.startswith(expert_prefix) and scale_name.endswith(".scale"):
                    runtime_scale_name = scale_name.removesuffix("scale") + expert_scale_suffix
                    weights[runtime_scale_name] = weights[scale_name].to(torch.float32)
                    del weights[scale_name]
        # Batched GEMM loads [groups, in, o_lora]; single-group / FP8-grouped GEMM keeps [groups*o_lora, in].
        if not self.o_proj_use_mm and not self.wo_a_is_fp8_grouped:
            woa = f"{self.prefix}.attn.wo_a.weight"
            if woa in weights and weights[woa].dim() == 2:
                w = weights[woa]
                per_group_in = self.n_heads * self.head_dim // self.o_groups
                weights[woa] = w.view(self.o_groups, self.o_lora_rank, per_group_in).transpose(1, 2)
        return super().load_hf_weights(weights)

    def _rename_shared_experts(self, weights):
        # Load the shared expert with the same names as routed expert n_routed_experts.
        old_prefix = f"{self.prefix}.ffn.shared_experts"
        new_prefix = f"{self.prefix}.ffn.experts.{self.n_routed_experts}"
        suffixes = ["weight", "scale"]
        quant_method = self.experts.quant_method
        for suffix in (quant_method.weight_scale_suffix, quant_method.weight_zero_point_suffix):
            if suffix and suffix not in suffixes:
                suffixes.append(suffix)
        for proj in ("w1", "w2", "w3"):
            for suffix in suffixes:
                source = f"{old_prefix}.{proj}.{suffix}"
                if source in weights:
                    weights[f"{new_prefix}.{proj}.{suffix}"] = weights[source]
