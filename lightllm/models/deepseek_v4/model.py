import os

import torch
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.common.req_manager import DeepseekV4ReqManager
from lightllm.common.kv_cache_mem_manager import DeepseekV4MemoryManager
from lightllm.common.state_cache_manager.deepseek4 import DeepseekV4CacheConfig
from lightllm.models.deepseek_v4.layer_weights.pre_and_post_layer_weight import (
    DeepseekV4PreAndPostLayerWeight,
)
from lightllm.models.deepseek_v4.layer_weights.transformer_layer_weight import (
    DeepseekV4TransformerLayerWeight,
)
from lightllm.models.deepseek_v4.layer_infer.pre_layer_infer import (
    DeepseekV4PreLayerInfer,
)
from lightllm.models.deepseek_v4.layer_infer.post_layer_infer import (
    DeepseekV4PostLayerInfer,
)
from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import (
    DeepseekV4TransformerLayerInfer,
)
from lightllm.common.basemodel.attention import get_nsa_prefill_att_backend_class, get_nsa_decode_att_backend_class
from lightllm.common.basemodel.attention.nsa.dsv4_fp8_flashmla_sparse import (
    DSV4_NSA_BACKENDS,
    DeepseekV4FlashMlaFp8SparseAttBackend,
)
from lightllm.common.basemodel.hidden_collector import LayerHiddenCollector
from lightllm.common.basemodel.triton_kernel.mhc import hc_contract, hc_post
from lightllm.common.triton_utils.autotuner import AutotuneKernelType
from lightllm.models.deepseek_v4.infer_struct import DeepseekV4InferStateInfo
from lightllm.models.deepseek_v4.workspace import DeepseekV4Workspace
from lightllm.models.llama.yarn_rotary_utils import (
    find_correction_range,
    linear_ramp_mask,
)
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.distributed.communication_op import dist_group_manager

logger = init_logger(__name__)


class DeepseekV4LayerHiddenCollector(LayerHiddenCollector):
    """Materialize deferred mHC streams before collecting draft-model features."""

    def _load_layer_ids(self):
        layer_ids = self.model.config.get("dspark_target_layer_ids")
        if layer_ids is None:
            return super()._load_layer_ids()
        layer_ids = frozenset(map(int, layer_ids))
        assert layer_ids and all(0 <= layer < self.layer_num for layer in layer_ids)
        return layer_ids

    def add(self, layer_index: int, hidden):
        if layer_index not in self.layer_ids:
            return
        hc_mult = self.model.config["hc_mult"]
        if isinstance(hidden, tuple):
            hidden = hc_post(*hidden, streams=hc_mult)
        super().add(layer_index=layer_index, hidden=hc_contract(hidden, hc_mult))


class DeepseekV4TpPartModel(LlamaTpPartModel):
    req_manager: DeepseekV4ReqManager
    mem_manager: DeepseekV4MemoryManager
    has_vision = False
    has_bidirectional_image_attention = False
    decode_autotune_kernel_type = AutotuneKernelType.DECODE
    uses_shifted_mhc = False

    pre_and_post_weight_class = DeepseekV4PreAndPostLayerWeight
    transformer_weight_class = DeepseekV4TransformerLayerWeight

    pre_layer_infer_class = DeepseekV4PreLayerInfer
    post_layer_infer_class = DeepseekV4PostLayerInfer
    transformer_layer_infer_class = DeepseekV4TransformerLayerInfer

    infer_state_class = DeepseekV4InferStateInfo

    def _verify_params(self):
        assert self.load_way == "HF", "only support HF format weights"
        assert self.config["num_attention_heads"] % self.tp_world_size_ == 0
        assert self.config["o_groups"] % self.tp_world_size_ == 0
        assert self.config["index_n_heads"] % self.tp_world_size_ == 0
        if self.args.enable_dp_prefill_balance:
            raise ValueError(
                "DeepSeek-V4 does not support --enable_dp_prefill_balance: KV slots remain in request order"
            )
        if self.args.enable_ep_moe:
            if self.args.enable_tpsp_mix_mode and self.tp_world_size_ > 1:
                raise ValueError("DeepSeek-V4 EP with TP-SP is not supported: FFN and mHC token layouts differ")
            if self.args.enable_prefill_eplb:
                raise ValueError("DeepSeek-V4 preselected MoE routing does not yet support redundant experts")
        return

    def _init_req_manager(self):
        cache_config = DeepseekV4CacheConfig.from_model_config(self.config, self.args)
        self.req_manager = DeepseekV4ReqManager(
            self.max_req_num,
            self.max_seq_length,
            None,
            cache_config,
            mtp_step=self.args.mtp_step,
        )

    def _init_mem_manager(self):
        DeepseekV4FlashMlaFp8SparseAttBackend.get_swa_prefill_workspace(self)
        cache_config = self.req_manager.cache_config
        self.mem_manager = DeepseekV4MemoryManager(
            self.max_total_token_num,
            dtype=self.data_type,
            head_num=1,
            head_dim=cache_config.head_dim,
            layer_num=cache_config.layer_num,
            mem_fraction=self.mem_fraction,
            cache_config=cache_config,
        )
        self.req_manager.bind_mem_manager(self.mem_manager)
        return

    def _init_att_backend(self):
        args = get_env_start_args()
        if args.llm_kv_type == "None":
            args.llm_kv_type = "fp8kv_dsa"
        # TODO: 支持其他 kv type
        if args.llm_kv_type != "fp8kv_dsa":
            raise RuntimeError("DeepSeek-V4 requires llm_kv_type=fp8kv_dsa for packed FlashMLA sparse attention")
        self.prefill_att_backend = get_nsa_prefill_att_backend_class(index=0, backend_map=DSV4_NSA_BACKENDS)(model=self)
        self.decode_att_backend = get_nsa_decode_att_backend_class(index=0, backend_map=DSV4_NSA_BACKENDS)(model=self)

        tp_q_head_num = self.prefill_att_backend.tp_q_head_num
        padded_q_head_num = self.prefill_att_backend.padded_q_head_num
        if not self.is_mtp_draft_model:
            # Drafts share this buffer after the main model has captured its CUDA graphs.
            self.dsv4_workspace.init_flashmla_prefill_q(
                tp_q_head_num=tp_q_head_num,
                padded_q_head_num=padded_q_head_num,
                head_dim=self.config["head_dim"],
                dtype=self.data_type,
            )
        for layer_infer in self.layers_infer:
            layer_infer.flashmla_q_head_num_ = padded_q_head_num
        return

    def _init_custom(self):
        self._init_to_get_rotary()
        self.dsv4_workspace = DeepseekV4Workspace(self)
        self.dsv4_workspace.init_persistent_scratch(self)
        prefill_aux_stream = None
        if os.getenv("LIGHTLLM_DSV4_PREFILL_OVERLAP", "1") == "1" and not self.args.enable_prefill_microbatch_overlap:
            prefill_aux_stream = torch.cuda.Stream()
        for layer in self.layers_infer:
            layer.dsv4_prefill_aux_stream = prefill_aux_stream
        dist_group_manager.new_deepep_group(
            n_routed_experts=self.config["n_routed_experts"],
            hidden_size=self.config["hidden_size"],
            expert_quant_method_names=dist_group_manager.get_moe_quant_methods(self.trans_layers_weight),
            num_experts_per_tok=self.config["num_experts_per_tok"],
            moe_intermediate_size=self.config["moe_intermediate_size"],
        )
        self.moe_shared_stream = torch.cuda.Stream() if dist_group_manager.ep_decode_use_v2 else None
        for layer in self.layers_infer:
            layer.moe_shared_stream = self.moe_shared_stream
        return

    def _init_hidden_collector(self):
        if not self.is_mtp_draft_model and self.mtp_manager.args.mtp_mode == "dspark":
            self.hidden_collector_prototype = DeepseekV4LayerHiddenCollector(self)
        else:
            super()._init_hidden_collector()
            if isinstance(self.hidden_collector_prototype, LayerHiddenCollector):
                self.hidden_collector_prototype = DeepseekV4LayerHiddenCollector(self)

    def _init_cudagraph(self):
        if self.args.run_mode == "prefill":
            self.graph = None
        else:
            super()._init_cudagraph()

    def _init_prefill_cuda_graph(self):
        if self.args.run_mode == "decode":
            self.prefill_graph = None
        else:
            super()._init_prefill_cuda_graph()

    def _autotune_warmup(self):
        # Decode tunes GENERAL kernels with its padded graph rows instead of synthetic prefill requests.
        if self.args.run_mode != "decode":
            super()._autotune_warmup()

    def _kernel_warmup(self):
        super()._kernel_warmup()
        layers = getattr(self, "trans_layers_weight", None)
        if self.args.run_mode != "prefill" or not layers or not hasattr(self, "batch_max_tokens"):
            return
        layer0 = layers[0]
        if not hasattr(layer0, "hc_attn_fn_"):
            return
        from lightllm.common.basemodel.triton_kernel.mhc.pre_norm import (
            mhc_pre_norm_warmup_lengths,
            warmup_mhc_pre_norm,
        )
        from lightllm.utils.dist_utils import get_current_rank_in_node, get_node_world_size

        kwargs = dict(
            max_tokens=self.batch_max_tokens,
            fn=layer0.hc_attn_fn_.weight,
            scale=layer0.hc_attn_scale_.weight,
            base=layer0.hc_attn_base_.weight,
            norm_weight=layer0.attn_norm_.weight,
            streams=self.config["hc_mult"],
            rms_eps=self.config.get("rms_norm_eps", 1e-6),
            norm_eps=self.config.get("rms_norm_eps", 1e-6),
            hc_eps=self.config["hc_eps"],
            sinkhorn_iters=self.config["hc_sinkhorn_iters"],
            shifted=self.uses_shifted_mhc,
            dtype=getattr(self, "data_type", None),
        )
        all_lengths = mhc_pre_norm_warmup_lengths(self.batch_max_tokens)
        from lightllm.distributed.communication_op import dist_group_manager

        node_world_size = get_node_world_size() if torch.distributed.is_initialized() else 1
        if node_world_size > 1 and getattr(dist_group_manager, "node_gloo_group", None) is not None:
            rank_in_node = get_current_rank_in_node()
            mine = all_lengths[rank_in_node::node_world_size]
            rest = [t for i, t in enumerate(all_lengths) if i % node_world_size != rank_in_node]
            self._run_node_local_sharded_warmup(
                lambda: warmup_mhc_pre_norm(lengths=mine, **kwargs),
                lambda: warmup_mhc_pre_norm(lengths=rest, **kwargs),
                "mHC pre-norm kernel warmup",
            )
        else:
            warmup_mhc_pre_norm(lengths=all_lengths, **kwargs)
        logger.info(
            "Warmed mHC pre-norm kernels across %s lengths through %s tokens (shifted=%s)",
            len(all_lengths),
            self.batch_max_tokens,
            self.uses_shifted_mhc,
        )

    def _check_max_len_infer(self):
        if self.args.run_mode != "decode":
            super()._check_max_len_infer()

    def _init_to_get_rotary(self):
        # Interleaved (GPT-J) rope. Build complex64 freqs_cis tables (_freqs_cis_*) following the
        # gemma4 two-variant convention; the fused CUDA Q/K kernels consume them directly, while
        # _cos_cached_*/_sin_cached_* are .real/.imag views of the same storage for the inverse
        # rope and compressor paths.
        # Pure sliding-window layers use unscaled rope_theta. Compressed layers use
        # compress_rope_theta with YaRN for both local SWA and compressed attention.
        # Kept fp32 for accuracy (the apply upcasts anyway).
        cfg = self.config
        rs = cfg.get("rope_scaling", {}) or {}
        dim = cfg["qk_rope_head_dim"]
        # Served length includes the MTP margin; YaRN uses the checkpoint maximum.
        max_seq = self.max_seq_length
        freq_exponents = torch.arange(0, dim, 2, dtype=torch.float32, device="cuda") / dim
        positions = torch.arange(max_seq, dtype=torch.float32, device="cuda")

        rope_type = rs.get("rope_type", rs.get("type", "default"))
        orig_max = rs.get("original_max_position_embeddings", 0)

        def build_inv_freq(base):
            freqs = 1.0 / (base ** freq_exponents)
            if rope_type == "yarn" and orig_max > 0:
                beta_fast = rs.get("beta_fast", 32)
                beta_slow = rs.get("beta_slow", 1)
                factor = rs.get("factor", 1)
                if factor is None:
                    factor = cfg["max_position_embeddings"] / orig_max
                low, high = find_correction_range(beta_fast, beta_slow, dim, base, orig_max)
                smooth = 1 - linear_ramp_mask(low, high, dim // 2).cuda()
                freqs = freqs / factor * (1 - smooth) + freqs * smooth
            return freqs

        sliding_freqs = 1.0 / (cfg["rope_theta"] ** freq_exponents)
        f = torch.outer(positions, sliding_freqs)  # [max_seq, dim//2]
        self._freqs_cis_sliding = torch.complex(f.cos(), f.sin())

        compress_freqs = build_inv_freq(cfg["compress_rope_theta"])
        f = torch.outer(positions, compress_freqs)  # [max_seq, dim//2]
        self._freqs_cis_compress = torch.complex(f.cos(), f.sin())
        self._cos_cached_sliding = self._freqs_cis_sliding.real
        self._sin_cached_sliding = self._freqs_cis_sliding.imag
        self._cos_cached_compress = self._freqs_cis_compress.real
        self._sin_cached_compress = self._freqs_cis_compress.imag
        # Each layer uses exactly one rope variant; wire its table once here (layers are already
        # built: _init_infer_layer runs before _init_custom) instead of relaying via infer_state.
        # The compressor needs the full compress tables (entry rope positions != token positions).
        for layer in self.layers_infer:
            layer.freqs_cis = self._freqs_cis_compress if layer.compress_ratio else self._freqs_cis_sliding
            layer.cos_compress_table = self._cos_cached_compress
            layer.sin_compress_table = self._sin_cached_compress
            # the indexer-Q fused kernel (compress rope) needs the complex compress freqs table.
            layer.index_infer.freqs_cis = self._freqs_cis_compress
        return


class DeepseekV4VisionTpPartModel(DeepseekV4TpPartModel):
    has_vision = True
    has_bidirectional_image_attention = True
