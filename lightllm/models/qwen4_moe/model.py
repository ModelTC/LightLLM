import torch

from lightllm.common.attention.state.bounded_att.ple import PLEState, PLEStateConfig
from lightllm.common.basemodel.infer_struct import GraphMode
from lightllm.common.basemodel.layer_weights.meta_weights.engram import EngramPrefetch
from lightllm.common.rope import get_rotary_dim, resolve_rope_params
from lightllm.models.qwen3_5_moe.model import Qwen3_5MOETpPartModel
from lightllm.utils.torch_dtype_utils import get_torch_dtype
from .engram_hasher import Qwen4EngramHasher
from .infer_struct import Qwen4MoeInferStateInfo
from .layer_infer.post_layer_infer import Qwen4MoePostLayerInfer
from .layer_infer.pre_layer_infer import Qwen4MoePreLayerInfer
from .layer_infer.transformer_layer_infer import Qwen4MoeTransformerLayerInfer
from .layer_weights.pre_and_post_layer_weight import Qwen4MoePreAndPostLayerWeight
from .layer_weights.transformer_layer_weight import Qwen4MoeTransformerLayerWeight


class Qwen4MoeTpPartModel(Qwen3_5MOETpPartModel):
    pre_and_post_weight_class = Qwen4MoePreAndPostLayerWeight
    transformer_weight_class = Qwen4MoeTransformerLayerWeight
    pre_layer_infer_class = Qwen4MoePreLayerInfer
    post_layer_infer_class = Qwen4MoePostLayerInfer
    transformer_layer_infer_class = Qwen4MoeTransformerLayerInfer
    infer_state_class = Qwen4MoeInferStateInfo

    @classmethod
    def normalize_model_config(cls, model_config):
        config = super().normalize_model_config(model_config)
        config.setdefault("split_ngram_parts", 512)
        for name in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
            if name in model_config:
                config[name] = model_config[name]

        interval = config["full_attention_interval"]
        config["layer_types"] = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(config["num_hidden_layers"])
        ]
        config["ple_layer_ids"] = sorted(set(config.get("ple_layer_ids", ())))
        return config

    def _init_some_value(self):
        super()._init_some_value()
        self.qsa_rope = next(layer.rope for layer in self.layers_infer if not layer.is_linear_attention_layer)

    def _verify_params(self):
        super()._verify_params()
        args = self.args
        compress_ratio = self.config["indexer_compress_ratio"]
        assert self.data_type in (torch.float16, torch.bfloat16), "Qwen4-MoE requires FP16 or BF16 model dtype"
        assert args.llm_kv_type in (
            "None",
            "fp8kv_spt",
            "fp8kv_sph",
        ), "QSA supports native or calibrated FP8 KV storage"
        assert (
            args.page_size == 1 or args.page_size % compress_ratio == 0
        ), "QSA compact cache pages must align to the indexer compression ratio"
        assert (
            args.linear_att_hash_page_size % compress_ratio == 0
        ), "QSA prefix-cache pages must align to the indexer compression ratio"

    @classmethod
    def create_full_att_states(cls, model_config, args, model_logical_layer_ids, tp_rank=0, tp_world_size=1):
        from lightllm.common.attention.state.full_att.qsa import (
            FP8PerHeadQSAAttentionConfig,
            FP8PerHeadQSAFullAttentionState,
            FP8PerTensorQSAAttentionConfig,
            FP8PerTensorQSAFullAttentionState,
            QSAAttentionConfig,
            QSAFullAttentionState,
        )

        config = cls.normalize_model_config(model_config)
        layers = tuple(
            (layer,) for layer, kind in zip(model_logical_layer_ids, config["layer_types"]) if kind == "full_attention"
        )
        if not layers:
            return []
        dtype = get_torch_dtype(args.data_type)
        pool_slot_stride = config["indexer_compress_ratio"] if args.page_size > 1 else 1
        if args.llm_kv_type == "fp8kv_spt":
            return [
                FP8PerTensorQSAFullAttentionState(
                    layout_config=FP8PerTensorQSAAttentionConfig(
                        logical_layer_groups=layers,
                        global_head_num=config["num_key_value_heads"],
                        head_dim=config["head_dim"],
                        indexer_dtype=dtype,
                        indexer_dim=config["indexer_head_dim"],
                        pool_slot_stride=pool_slot_stride,
                        tp_rank=tp_rank,
                        tp_world_size=tp_world_size,
                    ),
                    page_size=args.page_size,
                )
            ]
        if args.llm_kv_type == "fp8kv_sph":
            return [
                FP8PerHeadQSAFullAttentionState(
                    layout_config=FP8PerHeadQSAAttentionConfig(
                        logical_layer_groups=layers,
                        global_head_num=config["num_key_value_heads"],
                        head_dim=config["head_dim"],
                        indexer_dtype=dtype,
                        indexer_dim=config["indexer_head_dim"],
                        pool_slot_stride=pool_slot_stride,
                        tp_rank=tp_rank,
                        tp_world_size=tp_world_size,
                    ),
                    page_size=args.page_size,
                )
            ]
        if args.llm_kv_type == "None":
            return [
                QSAFullAttentionState(
                    layout_config=QSAAttentionConfig(
                        logical_layer_groups=layers,
                        global_head_num=config["num_key_value_heads"],
                        head_dim=config["head_dim"],
                        dtype=dtype,
                        indexer_dim=config["indexer_head_dim"],
                        pool_slot_stride=pool_slot_stride,
                        tp_rank=tp_rank,
                        tp_world_size=tp_world_size,
                    ),
                    page_size=args.page_size,
                )
            ]
        raise ValueError(
            f"--llm_kv_type {args.llm_kv_type!r} has no QSA KV cache layout; "
            "choose from ('None', 'fp8kv_spt', 'fp8kv_sph')"
        )

    @classmethod
    def create_bounded_att_states(
        cls, model_config, args, model_logical_layer_ids, request_capacity=1, tp_rank=0, tp_world_size=1, device="meta"
    ):
        config = cls.normalize_model_config(model_config)
        states = super().create_bounded_att_states(
            config, args, model_logical_layer_ids, request_capacity, tp_rank, tp_world_size, device
        )
        qsa_layers = tuple(
            layer for layer, kind in zip(model_logical_layer_ids, config["layer_types"]) if kind == "full_attention"
        )
        if qsa_layers:
            from lightllm.common.attention.state.bounded_att.window_compressor import (
                WindowCompressorStateConfig,
                create_window_compressor_state,
            )

            compress_ratio = config["indexer_compress_ratio"]
            rope_params = resolve_rope_params(config, layer_type="full_attention")
            rotary_dim = get_rotary_dim(rope_params, head_dim=config["head_dim"])
            states.append(
                create_window_compressor_state(
                    config=WindowCompressorStateConfig(
                        logical_layer_ids=qsa_layers,
                        window_size=compress_ratio,
                        compress_stride=compress_ratio,
                        # Each row stores the raw indexer key, cos and sin.
                        state_dim=config["indexer_head_dim"] + 2 * rotary_dim,
                        target="indexer",
                        dtype=get_torch_dtype(args.data_type),
                        tp_rank=tp_rank,
                        tp_world_size=tp_world_size,
                    ),
                    request_capacity=request_capacity,
                    mtp_step=args.mtp_step,
                    device=device,
                )
            )
        layers = tuple(model_logical_layer_ids[layer - 1] for layer in config.get("ple_layer_ids", []))
        if not layers:
            return states

        states.append(
            PLEState(
                PLEStateConfig(
                    logical_layer_ids=layers,
                    conv_history_len=(config["ple_conv_kernel_size"] - 1) * config["ngram_size"],
                    conv_channels=config["hc_count"] * config["hidden_size"],
                    conv_dtype=get_torch_dtype(args.data_type),
                    tp_rank=tp_rank,
                ),
                request_capacity,
                args.mtp_step,
                device,
            )
        )
        return states

    def _init_engram(self):
        self.engram_hasher = self.engram_prefetch = None
        layers = [weight for weight in self.trans_layers_weight if weight.ngram_embedding is not None]
        if not layers:
            return

        allocator = self.att_state_manager.full_att_allocator
        self.engram_hasher = Qwen4EngramHasher(self.config, layers, allocator.size + allocator.page_size)
        self.token_lookback_depth = self.config["ngram_size"] - 1
        offloaded = [(weight.layer_num_, weight.ngram_embedding) for weight in layers if weight.ngram_embedding.offload]
        self.engram_prefetch = EngramPrefetch(offloaded) if offloaded else None

    def init_runtime(self):
        self._init_engram()
        super().init_runtime()

    def _create_inferstate(self, model_input, microbatch_index=0, graph_mode: GraphMode = GraphMode.EAGER):
        if self.engram_hasher is not None and model_input.token_lookback:
            self.engram_hasher.restore_token_history(model_input.token_lookback, self.req_manager.req_to_token_indexs)
        return super()._create_inferstate(model_input, microbatch_index, graph_mode=graph_mode)
