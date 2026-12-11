from functools import lru_cache
from itertools import islice

import torch

from lightllm.models.qwen3_5_moe.layer_weights.transformer_layer_weight import Qwen35MOETransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    GatedRMSNormWeight,
    ParameterWeight,
    QKGEMMANormWeight,
    ROWMMWeight,
)
from lightllm.common.basemodel.layer_weights.meta_weights.engram import prime_bucket_counts
from lightllm.common.quantization.no_quant import NoQuantization
from lightllm.common.quantization.quantize_method import WeightPack
from lightllm.utils.envs_utils import get_env_start_args
from .engram_weight import Qwen4EngramWeight
from .pre_and_post_layer_weight import normalize_text_weight_names


class Qwen4MoeTransformerLayerWeight(Qwen35MOETransformerLayerWeight):
    def get_quant_method(self, name):
        method = super().get_quant_method(name)
        if name == "in_proj_weight" and type(method) is NoQuantization:
            aligned = _GDNOutputAlignedProjection()
            aligned.hf_quantization_config = method.hf_quantization_config
            return aligned
        return method

    def _init_weight(self):
        super()._init_weight()
        self._init_hyper_connection()
        if not self.is_linear_attention_layer:
            self._init_qsa_indexer()
        self.ngram_embedding = None
        if self.layer_num_ + 1 in self.network_config_.get("ple_layer_ids", ()):
            self._init_ple()

    def _init_hyper_connection(self):
        config, dtype = self.network_config_, self.data_type_
        branches, rank = config["hc_count"], config["hc_lowrank"]
        width = branches * config["hidden_size"]
        prefix = f"model.layers.{self.layer_num_}"
        attn = f"{prefix}.attn_hyper_connection"
        self.attn_hc_norm = ParameterWeight(f"{attn}.hc_norm.weight", dtype, (width,))
        self.attn_hc_down = ParameterWeight(f"{attn}.input_mix_weight_down.weight", dtype, (rank, width))
        self.attn_hc_up = ParameterWeight(f"{attn}.input_mix_weight_up.weight", dtype, (width, rank))
        self.attn_hc_inject = ParameterWeight(f"{attn}.block_inject_weight.weight", dtype, (branches, width))
        mlp = f"{prefix}.mlp_hyper_connection"
        self.mlp_hc_norm = ParameterWeight(f"{mlp}.hc_norm.weight", dtype, (width,))
        self.mlp_hc_down = ParameterWeight(f"{mlp}.input_mix_weight_down.weight", dtype, (rank, width))
        self.mlp_hc_up = ParameterWeight(f"{mlp}.input_mix_weight_up.weight", dtype, (width, rank))
        self.mlp_hc_inject = ParameterWeight(f"{mlp}.block_inject_weight.weight", dtype, (branches, width))

    def _init_qsa_indexer(self):
        config, dtype = self.network_config_, self.data_type_
        prefix = f"model.layers.{self.layer_num_}.self_attn.indexer"
        head_dim = config["indexer_head_dim"]
        # Each rank projects the same gathered hidden rows before TP-sharded selection.
        self.indexer_qk_proj = ROWMMWeight(
            config["hidden_size"],
            [(config["indexer_n_heads"] + 1) * head_dim],
            f"{prefix}.index_qk_proj.weight",
            dtype,
            tp_rank=0,
            tp_world_size=1,
        )
        self.indexer_q_norm = ParameterWeight(f"{prefix}.q_layernorm.weight", dtype, (head_dim,))
        self.indexer_k_norm = ParameterWeight(f"{prefix}.k_layernorm.weight", dtype, (head_dim,))

    def _init_ple(self):
        config, dtype = self.network_config_, self.data_type_
        prefix = f"model.layers.{self.layer_num_}.ple"
        hidden = config["hidden_size"]
        width = hidden * config["hc_count"]
        embed_dim = config.get("ple_embed_dim", hidden)
        # The embeddings have already been combined across TP ranks.
        self.ple_key_proj = ROWMMWeight(
            embed_dim, [width], f"{prefix}.key_proj.weight", dtype, tp_rank=0, tp_world_size=1
        )
        self.ple_value_proj = ROWMMWeight(
            embed_dim, [hidden], f"{prefix}.value_proj.weight", dtype, tp_rank=0, tp_world_size=1
        )
        self.ple_key_norm = ParameterWeight(f"{prefix}.norm_key.weight", dtype, (width,))
        self.ple_query_norm = ParameterWeight(f"{prefix}.norm_query.weight", dtype, (width,))
        self.ple_conv_norm = ParameterWeight(f"{prefix}.norm_conv.weight", dtype, (width,))
        self.ple_conv = ParameterWeight(f"{prefix}.conv1d.weight", dtype, (width, 1, config["ple_conv_kernel_size"]))

        ngram_prefix = f"{prefix}.ple_embedding"
        ngram_size = config["ngram_size"]
        heads = (ngram_size - 1) * config["heads_per_ngram"]
        self.ngram_multipliers = ParameterWeight(f"{ngram_prefix}.layer_multipliers", torch.int64, (ngram_size,))
        self.ngram_vocab_sizes = ParameterWeight(f"{ngram_prefix}.ngram_heads_vocab_sizes", torch.int64, (heads,))
        self.ngram_offsets = ParameterWeight(f"{ngram_prefix}.ngram_heads_offsets", torch.int64, (heads,))
        table_rows, dim = ngram_table_shape(
            config["ngram_vocab_size_base"],
            heads,
            config["ple_layer_ids"].index(self.layer_num_ + 1),
            embed_dim,
            config["make_ngram_vocab_size_divisible_by"],
        )
        embedding_prefix = f"{ngram_prefix}.ngram_embedding"
        shard_names = [f"{embedding_prefix}.shard_{index}.weight" for index in range(config["split_ngram_parts"])]
        self.ngram_embedding = Qwen4EngramWeight(
            weight_names=shard_names or [f"{embedding_prefix}.weight"],
            table_rows=table_rows,
            dim=dim,
            output_dtype=self.data_type_,
            offload=get_env_start_args().offload_ngram_embedding,
        )

    def _init_gdn_weight(self):
        super()._init_gdn_weight()
        config = self.network_config_
        self.linear_norm = GatedRMSNormWeight(
            self.linear_v_head_dim,
            f"model.layers.{self.layer_num_}.linear_attn.norm.weight",
            self.data_type_,
            gate_type=config.get("output_gate_type") or config["hidden_act"],
            round_before_gate=True,
        )

    def _init_norm(self):
        if not self.is_linear_attention_layer:
            self.qk_norm_weight_ = QKGEMMANormWeight(
                self.head_dim,
                self._q_norm_name,
                self._k_norm_name,
                torch.float32,
            )

    def load_hf_weights(self, weights):
        normalize_text_weight_names(weights)
        super().load_hf_weights(weights)


@lru_cache(maxsize=None)
def ngram_table_shape(base: int, heads: int, ple_index: int, embedding_dim: int, padding: int):
    first_head = ple_index * heads
    bucket_counts = islice(prime_bucket_counts(base), first_head, first_head + heads)
    total = sum(bucket_counts)
    return ((total + padding - 1) // padding) * padding, embedding_dim // heads


class _GDNOutputAlignedProjection(NoQuantization):
    """Keep cuBLAS accumulation stable across batch sizes by padding the GDN output to eight columns."""

    def _create_weight(self, out_dims, in_dim, dtype, device_id, num_experts=1):
        width = sum(out_dims)
        physical_width = (width + 7) // 8 * 8
        self._padded_weight = None
        if physical_width == width:
            return super()._create_weight(out_dims, in_dim, dtype, device_id)
        self._padded_weight = torch.zeros((physical_width, in_dim), dtype=dtype, device=device_id)
        pack = WeightPack(weight=self._padded_weight[:width])
        return pack, self._split_weight_pack(pack, out_dims, -2)

    def apply(self, input_tensor, weight_pack, out=None, workspace=None, use_custom_tensor_mananger=True, bias=None):
        if self._padded_weight is None:
            return super().apply(input_tensor, weight_pack, out, use_custom_tensor_mananger=use_custom_tensor_mananger)
        from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager

        alloc = g_cache_manager.empty if use_custom_tensor_mananger else torch.empty
        rows, width = input_tensor.shape[0], weight_pack.weight.shape[0]
        physical_output = alloc(
            (rows, self._padded_weight.shape[0]), dtype=input_tensor.dtype, device=input_tensor.device
        )
        torch.mm(input_tensor, self._padded_weight.T, out=physical_output)
        if out is None:
            out = alloc((rows, width), dtype=input_tensor.dtype, device=input_tensor.device)
        out.copy_(physical_output[:, :width])
        return out
