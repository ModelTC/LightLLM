import torch
from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.utils.device_utils import is_sm90_gpu
from lightllm.utils.envs_utils import enable_env_vars, get_env_start_args
from lightllm.common.basemodel.layer_weights.meta_weights import (
    MMWeightTpl,
    ROWMMWeight,
    COLMMWeight,
    ROWBMMWeight,
    RMSNormWeight,
    ParameterWeight,
    TpAttSinkWeight,
    FusedMoeWeight,
)
from lightllm.common.basemodel.layer_weights.meta_weights.mm_weight.mm_weight import BMMWeightTpl
from lightllm.common.quantization.flashinfer_fp4_moe import FLASHINFER_SM90_FP4_MOE_METHODS
from .quant_utils import prepare_fp8_weights


class DeepseekV4TransformerLayerWeight(TransformerLayerWeight):
    """Per-layer weights for DeepSeek-V4-Flash.

    DS4 does not share DS2/DS3.2's ``model.layers.*.self_attn/mlp`` layout. Its attention is
    HC + CSA, and routed experts are checkpointed as MXFP4 (fp4 release) or
    FP8 block-128 (fp8 release, same layout as the dense fp8 weights).
    """

    def _parse_config(self):
        cfg = self.network_config_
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
        self.has_compressor = self.compress_ratio != 0
        self.has_indexer = self.compress_ratio == 4
        self.is_hash = self.layer_num_ < self.num_hash_layers
        self.has_vision = cfg.get("vision_n_layers", 0) > 0
        self.prefix = f"layers.{self.layer_num_}"

    def _init_weight(self):
        self._init_qkvo()
        if self.has_compressor:
            self._init_compressor()
        if self.has_indexer:
            self._init_indexer()
        self._init_moe()
        self._init_norm()
        self._init_hyper_connection()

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
        # Match the official BF16 wo_a computation; FP8 checkpoint weights are dequantized on load.
        # A single local group uses GEMM; multiple groups use batched GEMM.
        self.o_proj_use_mm = (self.o_groups // self.tp_world_size_) == 1
        self.wo_a_is_fp8_grouped = False
        quant_cfg = self.network_config_.get("quantization_config", {}) or {}
        if quant_cfg.get("quant_method") == "mxfp8":
            self._pending_wo_a = {}
        self.wo_b_ = COLMMWeight(
            in_dim=self.o_groups * self.o_lora_rank,
            out_dims=[self.hidden],
            weight_names=f"{p}.wo_b.weight",
            data_type=self.data_type_,
            quant_method=self.get_quant_method("wo_b"),
        )
        if self.o_proj_use_mm:
            self.wo_a_ = ROWMMWeight(
                in_dim=per_group_in,
                out_dims=[self.o_groups * self.o_lora_rank],
                weight_names=f"{p}.wo_a.weight",
                data_type=self.data_type_,
                quant_method=None,
            )
        else:
            wo_a_qm = self.get_quant_method("wo_a")
            use_fp8_wo_a = (
                enable_env_vars("LIGHTLLM_DSV4_FP8_WO_A")
                and is_sm90_gpu()
                and quant_cfg.get("quant_method") == "fp8"
                and quant_cfg.get("weight_block_size", [128, 128]) == [128, 128]
                and per_group_in % 128 == 0
                and self.o_lora_rank % 128 == 0
                and wo_a_qm is not None
                and wo_a_qm.method_name == "fp8w8a8-b128-deepgemm"
                and self.wo_b_.quant_method.method_name == "fp8w8a8-b128-deepgemm"
            )
            if use_fp8_wo_a:
                from lightllm.common.quantization.deepgemm import preallocate_wo_a_m_indices

                self.wo_a_ = ROWMMWeight(
                    in_dim=per_group_in,
                    out_dims=[self.o_groups * self.o_lora_rank],
                    weight_names=f"{p}.wo_a.weight",
                    data_type=self.data_type_,
                    quant_method=wo_a_qm,
                )
                self.wo_a_is_fp8_grouped = True
                preallocate_wo_a_m_indices(self.wo_a_.mm_param.weight.device, self.o_groups // self.tp_world_size_)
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
        head_dim = self.head_dim
        ratio = self.compress_ratio

        coff = 2 if ratio == 4 else 1
        # wkv/wgate are bf16 (no scale) and replicated (single KV head).
        self.compressor_wkv_gate_ = ROWMMWeight(
            in_dim=self.hidden,
            out_dims=[coff * head_dim, coff * head_dim],
            weight_names=[f"{prefix}.wkv.weight", f"{prefix}.wgate.weight"],
            data_type=self.data_type_,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self.compressor_norm_ = RMSNormWeight(
            dim=head_dim, weight_name=f"{prefix}.norm.weight", data_type=self.data_type_
        )
        self.compressor_ape_ = ParameterWeight(
            weight_name=f"{prefix}.ape", data_type=torch.float32, weight_shape=(ratio, coff * head_dim)
        )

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
        coff = 2  # indexer compressor always uses ratio 4 (overlap)
        # wkv/wgate share the same input -> one fused bf16 GEMM producing the [kv | gate] layout
        # directly (same as the attention compressor_wkv_gate_).
        self.idx_cmp_wkv_gate_ = ROWMMWeight(
            in_dim=self.hidden,
            out_dims=[coff * self.index_head_dim, coff * self.index_head_dim],
            weight_names=[f"{p}.compressor.wkv.weight", f"{p}.compressor.wgate.weight"],
            data_type=self.data_type_,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self.idx_cmp_norm_ = RMSNormWeight(
            dim=self.index_head_dim, weight_name=f"{p}.compressor.norm.weight", data_type=self.data_type_
        )
        self.idx_cmp_ape_ = ParameterWeight(
            weight_name=f"{p}.compressor.ape", data_type=torch.float32, weight_shape=(4, coff * self.index_head_dim)
        )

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
        # Shared expert: w1/w3 fuse gate/up in the row projection; w2 projects down.
        # _ffn_tp consumes [gate, up] and applies the configured SwiGLU clamp before down_proj.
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
        self._pending_fp4_experts = {}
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
        quant_config = self.network_config_.get("quantization_config", {})
        mxfp8 = quant_config.get("quant_method") == "mxfp8"
        woa = f"{self.prefix}.attn.wo_a.weight"
        if mxfp8:
            woa_scale = woa + "_scale"
            present = [name for name in (woa, woa_scale) if name in weights]
            if len(present) == 1 and (present[0] == woa_scale or weights[woa].dtype == torch.float8_e4m3fn):
                # Some DSpark shards store the projection and its scale separately.
                with self.lock:
                    name = present[0]
                    self._pending_wo_a[name] = weights.pop(name)
                    if len(self._pending_wo_a) == 2:
                        weights.update(self._pending_wo_a)
                        self._pending_wo_a.clear()

        matrix_weights = (
            weight for weight in self.__dict__.values() if isinstance(weight, (MMWeightTpl, BMMWeightTpl))
        )
        prepare_fp8_weights(
            weights,
            matrix_weights,
            self.data_type_,
            quant_config.get("weight_block_size", [128, 128])[0],
            mxfp8=mxfp8,
        )

        # Load-time FP8-B128 -> compact SM90 FP4 expert conversion (skipped when checkpoint is pre-packed MXFP4).
        converted_fp4_keys = []
        if self.experts.quant_method.method_name in FLASHINFER_SM90_FP4_MOE_METHODS and quant_config.get(
            "expert_dtype", "fp8"
        ) not in ("mxfp4", "fp4"):
            converted_fp4_keys = self.experts.quant_method.convert_fp8_b128_expert_weights(
                self.experts,
                f"{self.prefix}.ffn.experts",
                weights,
                self._pending_fp4_experts,
                self.lock,
                fp8_block_size=quant_config.get("weight_block_size", [128, 128])[0],
            )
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
            if woa in weights and weights[woa].dim() == 2:
                w = weights[woa]
                per_group_in = self.n_heads * self.head_dim // self.o_groups
                weights[woa] = w.view(self.o_groups, self.o_lora_rank, per_group_in).transpose(1, 2)
        try:
            return super().load_hf_weights(weights)
        finally:
            for k in converted_fp4_keys:
                weights.pop(k, None)
