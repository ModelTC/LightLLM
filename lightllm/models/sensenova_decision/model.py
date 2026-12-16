"""SenseNova-Decision-4B model and tokenizer for LightLLM.

Stateless prefill-only multimodal decision architecture built on the Qwen3.5-4B hybrid
backbone (24 causal Gated DeltaNet layers + 8 bidirectional Full-Attention layers) with
a 255-class decision head and 4-marker BBox regression + IoU quality heads.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

from lightllm.models.qwen3_5.model import QWen3_5Tokenizer, Qwen3_5TpPartModel
from lightllm.models.qwen3_5.layer_weights.transformer_layer_weight import Qwen35TransformerLayerWeight
from lightllm.models.qwen3next.config import Qwen3NextResourceConfig
from lightllm.models.sensenova_decision.infer_struct import SenseNovaDecisionInferStateInfo
from lightllm.models.sensenova_decision.layer_infer.pre_layer_infer import (
    SenseNovaDecisionPreLayerInfer,
)
from lightllm.models.sensenova_decision.layer_infer.post_layer_infer import (
    DEFAULT_BBOX_MARKER_IDS,
    SenseNovaDecisionPostLayerInfer,
)
from lightllm.models.sensenova_decision.layer_infer.transformer_layer_infer import (
    SenseNovaDecisionTransformerLayerInfer,
)
from lightllm.models.sensenova_decision.layer_weights.pre_and_post_layer_weight import (
    DECISION_NUM_CLASSES_DEFAULT,
    SenseNovaDecisionPreAndPostLayerWeight,
)
from lightllm.models.sensenova_decision.stateless_state import StatelessFullAttentionState
from lightllm.utils.log_utils import init_logger

if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.common.attention.state.bounded_att import BoundedAttentionState
    from lightllm.common.attention.state.full_att import FullAttentionState
    from lightllm.server.core.objs.start_args_type import StartArgs

logger = init_logger(__name__)


def resolve_decision_media_bounds(model_cfg: dict, default_min: int, default_max: int) -> tuple[int, int]:
    """Extract ``image_min_pixels`` / ``image_max_pixels`` from ``decision_media`` if present."""
    media = model_cfg.get("decision_media")
    if isinstance(media, dict):
        min_px = int(media.get("image_min_pixels", default_min))
        max_px = int(media.get("image_max_pixels", default_max))
        return min_px, max_px
    return int(default_min), int(default_max)


class SenseNovaDecisionTokenizer(QWen3_5Tokenizer):
    """Multimodal tokenizer for SenseNova-Decision-4B.

    Applies ``decision_media`` min/max pixel bounds so image token counts and M-RoPE
    ``grid_thwd`` align exactly with the SenseNova-Decision-4B visual encoder contract.
    """

    def __init__(self, tokenizer=None, image_processor=None, **kwargs):
        super().__init__(tokenizer, image_processor, **kwargs)
        model_cfg = kwargs.get("model_cfg") or {}
        self.min_pixel, self.max_pixel = resolve_decision_media_bounds(
            model_cfg, self.min_pixel, self.max_pixel
        )


class SenseNovaDecisionTpPartModel(Qwen3_5TpPartModel):
    """Stateless prefill-only SenseNova-Decision-4B model in LightLLM.

    Design properties:
      - ``is_hybrid_att_model = False``: no persistent GDN/SSM cache or paged KV cache.
      - 8 Full-Attention layers run varlen bidirectional FA3 (``causal=False``) directly on Q/K/V.
      - 24 GDN layers run stateless causal ``causal_conv1d_fn`` + ``chunk_gated_delta_rule``.
      - 32 Dense MLP layers use token-wise chunking for bounded peak VRAM up to 256K context.
      - Post-layer slices readout tokens and dispatches mixed ``decision`` and ``bbox`` rows
        in the same GPU batch.
    """

    is_hybrid_att_model = False

    transformer_weight_class = Qwen35TransformerLayerWeight
    pre_and_post_weight_class = SenseNovaDecisionPreAndPostLayerWeight

    pre_layer_infer_class = SenseNovaDecisionPreLayerInfer
    transformer_layer_infer_class = SenseNovaDecisionTransformerLayerInfer
    post_layer_infer_class = SenseNovaDecisionPostLayerInfer

    infer_state_class = SenseNovaDecisionInferStateInfo

    @classmethod
    def create_bounded_att_states(
        cls,
        model_config: dict[str, object],
        args: "StartArgs | EasyDict",
        model_logical_layer_ids: tuple[int, ...],
        request_capacity: int = 1,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        device: str = "meta",
    ) -> list["BoundedAttentionState"]:
        # Stateless prefill-only GDN: zero persistent SSM/conv cache allocated.
        return []

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict[str, object],
        args: "StartArgs | EasyDict",
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list["FullAttentionState"]:
        # Zero-VRAM stateless FullAttentionState satisfies AttentionStateManager & Router
        # virtual token-index allocation while keeping GPU KV cache memory strictly 0 bytes.
        config = cls.normalize_model_config(model_config)
        cfg = Qwen3NextResourceConfig.from_model_config(config, args)
        full_layer_ids = tuple(model_logical_layer_ids[idx] for idx in cfg.get_full_att_layer_indices())
        if not full_layer_ids:
            full_layer_ids = (model_logical_layer_ids[0],)
        return [StatelessFullAttentionState(logical_layer_ids=full_layer_ids)]

    def _filter_hf_weight_keys(self, keys):
        # Skip vision encoder weights in the LLM process (loaded separately by visualserver).
        return [k for k in keys if "visual." not in k]

    def _init_config(self):
        super()._init_config()
        # Attach optional decision head contract from native-head.json if present.
        head_contract_path = os.path.join(self.weight_dir_, "native-head.json")
        if os.path.isfile(head_contract_path):
            with open(head_contract_path, "r", encoding="utf-8") as f:
                contract = json.load(f)
            self.config["decision_num_classes"] = int(contract.get("num_classes", DECISION_NUM_CLASSES_DEFAULT))
            bbox_cfg = contract.get("bbox")
            if isinstance(bbox_cfg, dict):
                self.config["decision_bbox_enabled"] = True
                if isinstance(bbox_cfg.get("marker_token_ids"), list) and len(bbox_cfg["marker_token_ids"]) == 4:
                    self.config["decision_bbox_marker_ids"] = [int(x) for x in bbox_cfg["marker_token_ids"]]
            else:
                self.config["decision_bbox_enabled"] = False
            conf_cfg = contract.get("confidence")
            if isinstance(conf_cfg, dict) and isinstance(conf_cfg.get("tasks"), dict):
                self.config["decision_bbox_confidence_enabled"] = "bbox" in conf_cfg["tasks"]
        else:
            self.config.setdefault("decision_num_classes", DECISION_NUM_CLASSES_DEFAULT)
            self.config.setdefault("decision_bbox_enabled", True)
            self.config.setdefault("decision_bbox_confidence_enabled", True)
            self.config.setdefault("decision_bbox_marker_ids", list(DEFAULT_BBOX_MARKER_IDS))

        # Decision lm_head is untied from input embeddings.
        self.config["tie_word_embeddings"] = False

    def load_weights(self, weight_dict):
        super().load_weights(weight_dict)
        if os.getenv("LIGHTLLM_DECISION_FP8_MLP_ATTN", "0") == "1":
            from lightllm.models.sensenova_decision.fp8_helper import apply_selective_fp8_mlp_attn

            apply_selective_fp8_mlp_attn(self.trans_layers_weight)

    def _init_custom(self):
        super()._init_custom()
        self.inprocess_vision_encoder = None
        # Co-locate the lightweight 334M ViT directly on the LLM GPU when external visualserver
        # is not separately enabled, avoiding inter-process IPC and CPU<->GPU embedding copies.
        use_external_visual = bool(getattr(self.args, "enable_multimodal", False))
        if self.vision_config is not None and not use_external_visual:
            from lightllm.models.sensenova_decision.vision import InProcessDecisionVisionEncoder

            self.inprocess_vision_encoder = InProcessDecisionVisionEncoder(
                weight_dir=self.weight_dir_,
                vision_config=self.vision_config,
                data_type=self.data_type,
            )
            self.pre_infer.bind_vision_encoder(self.inprocess_vision_encoder)

    def _select_mem_indexes(self, model_input):
        # Stateless prefill-only model never reads or writes paged KV cache indices.
        return None

    def _create_inferstate(self, model_input, microbatch_index=0, graph_mode=None):
        if graph_mode is None:
            infer_state = super()._create_inferstate(model_input, microbatch_index=microbatch_index)
        else:
            infer_state = super()._create_inferstate(
                model_input, microbatch_index=microbatch_index, graph_mode=graph_mode
            )
        infer_state.decision_cpu_meta = getattr(model_input, "decision_cpu_meta", None)
        return infer_state

    def _init_cudagraph(self):
        # Prefill-only model never runs decode steps; disable decode CUDA graph capture.
        self.graph = None
        return

    def _init_prefill_cuda_graph(self):
        # Keep BaseModel.prefill_graph=None so _prefill does not inject padded dummy requests;
        # DecisionPrefillCudaGraphRunner captures and replays the 32 transformer layers directly.
        self.prefill_graph = None
        self.decision_prefill_graph = None
        if os.getenv("LIGHTLLM_DECISION_DISABLE_CUDAGRAPH", "0") == "1":
            logger.info("SenseNova-Decision prefill CUDA graph disabled via LIGHTLLM_DECISION_DISABLE_CUDAGRAPH=1")
            return
        if self.tp_world_size_ != 1:
            logger.info("SenseNova-Decision prefill CUDA graph skipped for tp_world_size=%d", self.tp_world_size_)
            return
        from lightllm.models.sensenova_decision.prefill_cudagraph import DecisionPrefillCudaGraphRunner

        runner = DecisionPrefillCudaGraphRunner(self)
        runner.capture_all()
        self.decision_prefill_graph = runner

    def _prefill_layers(self, hidden, infer_state):
        runner = getattr(self, "decision_prefill_graph", None)
        if runner is not None and runner.can_run(hidden, infer_state):
            return runner.replay(hidden, infer_state)
        return (yield from super()._prefill_layers(hidden, infer_state))
