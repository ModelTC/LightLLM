from __future__ import annotations

from typing import TYPE_CHECKING

from transformers import PreTrainedTokenizerFast

from lightllm.common.basemodel.infer_struct import GraphMode
from lightllm.common.basemodel.layer_weights.meta_weights.engram import EngramPrefetch
from lightllm.distributed.communication_op import dist_group_manager
from lightllm.models.deepseek_v4.config import create_swa_config
from lightllm.common.basemodel.hidden_collector import LayerHiddenCollector
from lightllm.common.basemodel.triton_kernel.mhc import hc_contract
from lightllm.models.deepseek_v4.model import DeepseekV4LayerHiddenCollector, DeepseekV4TpPartModel
from lightllm.models.deepseek_v4.swa_prefill_workspace import SwaPrefillBuffer
from lightllm.models.deepseek_v4.workspace import DeepseekV4Workspace
from .config import create_compressed_configs, create_compressor_configs
from .engram_hasher import EngramHasher
from .infer_struct import DeepseekV41InferStateInfo
from .layer_infer.post_layer_infer import DeepseekV41PostLayerInfer
from .layer_infer.transformer_layer_infer import DeepseekV41TransformerLayerInfer
from .layer_weights.transformer_layer_weight import DeepseekV41TransformerLayerWeight
from .layer_weights.pre_and_post_layer_weight import DeepseekV41PreAndPostLayerWeight
from .layer_weights.vision_pre_and_post_layer_weight import DeepseekV41VisionPreAndPostLayerWeight
from .layer_weights.vision_transformer_layer_weight import DeepseekV41VisionTransformerLayerWeight

if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.common.attention.state.bounded_att.base_state import BoundedAttentionState
    from lightllm.common.attention.state.full_att.base_state import FullAttentionState
    from lightllm.server.core.objs.start_args_type import StartArgs


class DeepseekV41LayerHiddenCollector(DeepseekV4LayerHiddenCollector):
    """V4.1 DSpark consumes the residual streams entering each selected layer."""

    def _load_layer_ids(self):
        layer_ids = super()._load_layer_ids()
        assert min(layer_ids) > 0, "V4.1 DSpark target layers must follow a transformer layer"
        return frozenset(layer - 1 for layer in layer_ids)

    def add(self, layer_index, hidden):
        if layer_index not in self.layer_ids:
            return
        # A layer's completed streams are the next layer's input; ignore the shifted pre-mix.
        streams = hidden[0] if isinstance(hidden, tuple) else hidden
        LayerHiddenCollector.add(self, layer_index, hc_contract(streams, self.model.config["hc_mult"]))


class DeepseekV41TpPartModel(DeepseekV4TpPartModel):
    # The last FFN supplies the head mixing coefficients.
    pre_and_post_weight_class = DeepseekV41PreAndPostLayerWeight
    transformer_weight_class = DeepseekV41TransformerLayerWeight
    transformer_layer_infer_class = DeepseekV41TransformerLayerInfer
    post_layer_infer_class = DeepseekV41PostLayerInfer
    infer_state_class = DeepseekV41InferStateInfo

    @classmethod
    def normalize_model_config(cls, model_config):
        config = super().normalize_model_config(model_config)
        config.update({key: value for key, value in model_config.items() if key != "text_config"})
        config["num_hash_layers"] = 0
        config["vision_n_layers"] = (config.get("vision_config") or {}).get("num_hidden_layers", 0)
        config.setdefault("expert_dtype", config.get("quantization_config", {}).get("expert_dtype"))
        return config

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict[str, object],
        args: StartArgs | EasyDict,
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list[FullAttentionState]:
        from lightllm.common.attention.state.full_att.compressed_att.create_compressed_att_state import (
            create_compressed_att_state,
        )

        assert args.llm_kv_type in ("None", "fp8kv_dsa"), f"unsupported V4.1 KV encoding: {args.llm_kv_type}"
        return [
            create_compressed_att_state(config=config, page_size=args.page_size, device="meta")
            for config in create_compressed_configs(model_config, model_logical_layer_ids, tp_rank, tp_world_size)
        ]

    @classmethod
    def create_bounded_att_states(
        cls,
        model_config: dict[str, object],
        args: StartArgs | EasyDict,
        model_logical_layer_ids: tuple[int, ...],
        request_capacity: int = 1,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        device: str = "meta",
    ) -> list[BoundedAttentionState]:
        from lightllm.common.attention.state.bounded_att import (
            create_sliding_window_state,
            create_window_compressor_state,
        )

        swa_config = create_swa_config(model_config, model_logical_layer_ids, tp_rank, tp_world_size)
        compressor_configs = create_compressor_configs(model_config, model_logical_layer_ids, tp_rank, tp_world_size)
        states = [
            create_sliding_window_state(
                config=swa_config, request_capacity=request_capacity, mtp_step=args.mtp_step, device=device
            )
        ]
        for config in compressor_configs:
            states.append(
                create_window_compressor_state(
                    config=config, request_capacity=request_capacity, mtp_step=args.mtp_step, device=device
                )
            )
        return states

    def _filter_hf_weight_keys(self, keys):
        if not self.args.enable_ep_moe or self.is_mtp_draft_model:
            return keys
        owners = {
            layer.experts.weight_prefix: set(layer.experts.local_logic_expert_ids_list)
            for layer in self.trans_layers_weight
        }
        local_keys = []
        for key in keys:
            prefix, separator, remainder = key.partition(".experts.")
            owned = owners.get(prefix + ".experts") if separator else None
            expert = remainder.partition(".")[0]
            if owned is None or not expert.isdigit() or int(expert) in owned:
                local_keys.append(key)
        return local_keys

    def _verify_params(self):
        super()._verify_params()
        if self.args.mtp_mode not in (None, "dspark"):
            raise ValueError("DeepSeek-V4.1 supports only DSpark speculative decoding")
        if (
            self.enable_tpsp_mix_mode
            or self.args.enable_prefill_microbatch_overlap
            or self.args.enable_decode_microbatch_overlap
        ):
            raise ValueError("DeepSeek-V4.1 does not support TP-SP or microbatch overlap")
        if self.args.enable_prefill_cudagraph:
            raise ValueError("DeepSeek-V4.1 requires eager prefill")
        assert self.config["candidate_block_size"] == 8, "the V4.1 indexer selects blocks of eight keys"

    def _init_custom(self):
        # V4.1 uses this workspace for FlashMLA Q. Its C1/C2 compressors need neither V4 scratch buffer.
        self.dsv4_workspace = DeepseekV4Workspace(self)
        self.swa_prefill_buffer = SwaPrefillBuffer(self)
        dist_group_manager.new_deepep_group(
            n_routed_experts=self.config["n_routed_experts"],
            hidden_size=self.config["hidden_size"],
            expert_quant_method_names=dist_group_manager.get_moe_quant_methods(self.trans_layers_weight),
            num_experts_per_tok=self.config["num_experts_per_tok"],
            moe_intermediate_size=self.config["moe_intermediate_size"],
        )

    def _init_hidden_collector(self):
        if not self.is_mtp_draft_model and self.args.mtp_mode == "dspark":
            self.hidden_collector_prototype = DeepseekV41LayerHiddenCollector(self)
        else:
            super()._init_hidden_collector()

    def init_runtime(self):
        if self.is_mtp_draft_model:
            return super().init_runtime()
        # History uses the same physical token slots as full attention, including the HOLD page.
        allocator = self.att_state_manager.full_att_allocator
        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.weight_dir_)
        self.engram_hasher = EngramHasher(
            self.config, tokenizer, num_kv_token_slots=allocator.size + allocator.page_size
        )
        self.token_lookback_depth = self.engram_hasher.max_ngram_size - 1
        layers = [
            (layer, self.trans_layers_weight[layer].engram_embed_) for layer in sorted(self.config["engram_layer_ids"])
        ]
        self.engram_prefetch = EngramPrefetch(layers) if layers else None
        super().init_runtime()

    def _create_inferstate(self, model_input, microbatch_index=0, graph_mode: GraphMode = GraphMode.EAGER):
        if not self.is_mtp_draft_model and model_input.token_lookback:
            self.engram_hasher.restore_token_history(model_input.token_lookback, self.req_manager.req_to_token_indexs)
        return super()._create_inferstate(model_input, microbatch_index, graph_mode=graph_mode)


class DeepseekV41VisionTpPartModel(DeepseekV41TpPartModel):
    pre_and_post_weight_class = DeepseekV41VisionPreAndPostLayerWeight
    transformer_weight_class = DeepseekV41VisionTransformerLayerWeight
    has_vision = True
