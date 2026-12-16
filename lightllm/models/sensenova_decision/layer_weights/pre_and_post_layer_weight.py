"""Pre- and post-layer weights for SenseNova-Decision-4B.

Handles both standard HF key prefixes (``model.language_model.*`` / ``lm_head.weight`` /
``bbox_head.*``) and the SenseNova-Decision release wrapper prefix (``model.model.language_model.*``
/ ``model.lm_head.weight`` / ``model.bbox_head.*``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from lightllm.common.basemodel import PreAndPostLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    EmbeddingWeight,
    NoTpGEMMANormWeight,
)


DECISION_NUM_CLASSES_DEFAULT = 255
BBOX_MARKER_COUNT = 4


@dataclass
class _MLPHeadTensors:
    norm_weight: Optional[torch.Tensor] = None
    norm_bias: Optional[torch.Tensor] = None
    in_proj_weight: Optional[torch.Tensor] = None
    in_proj_bias: Optional[torch.Tensor] = None
    out_proj_weight: Optional[torch.Tensor] = None
    out_proj_bias: Optional[torch.Tensor] = None

    def is_loaded(self) -> bool:
        return all(
            t is not None
            for t in (
                self.norm_weight,
                self.norm_bias,
                self.in_proj_weight,
                self.in_proj_bias,
                self.out_proj_weight,
                self.out_proj_bias,
            )
        )


def normalize_decision_weight_keys(weights: dict) -> None:
    """Normalize SenseNova-Decision checkpoint keys in place before layer loading.

    Transforms:
      - ``model.model.language_model.*`` -> ``model.*``
      - ``model.language_model.*``       -> ``model.*``
      - ``model.lm_head.*``              -> ``lm_head.*``
      - ``model.bbox_head.*``            -> ``bbox_head.*``
      - ``model.bbox_confidence_head.*`` -> ``bbox_confidence_head.*``
      - ``model.temporal_head.*``        -> ``temporal_head.*``
      - ``model.temporal_confidence_head.*`` -> ``temporal_confidence_head.*``
    """
    keys = list(weights.keys())
    for k in keys:
        new_k = k
        if new_k.startswith("model.model.language_model."):
            new_k = "model." + new_k[len("model.model.language_model.") :]
        elif new_k.startswith("model.language_model."):
            new_k = "model." + new_k[len("model.language_model.") :]
        elif new_k.startswith("model.lm_head."):
            new_k = new_k[len("model.") :]
        elif new_k.startswith(
            (
                "model.bbox_head.",
                "model.bbox_confidence_head.",
                "model.temporal_head.",
                "model.temporal_confidence_head.",
            )
        ):
            new_k = new_k[len("model.") :]
        if new_k != k:
            weights[new_k] = weights.pop(k)


class SenseNovaDecisionPreAndPostLayerWeight(PreAndPostLayerWeight):
    """Loads embeddings, final Gemma-style RMSNorm, 255-class decision head, and bbox heads."""

    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)
        hidden_size = network_config["hidden_size"]
        vocab_size = network_config["vocab_size"]
        self.num_classes_ = int(network_config.get("decision_num_classes", DECISION_NUM_CLASSES_DEFAULT))
        self.bbox_enabled_ = bool(network_config.get("decision_bbox_enabled", True))
        self.bbox_confidence_enabled_ = bool(network_config.get("decision_bbox_confidence_enabled", True))

        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="model.embed_tokens.weight",
            data_type=self.data_type_,
        )
        self.final_norm_weight_ = NoTpGEMMANormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )

        # Replicated across TP ranks so arbitrary num_classes (e.g. 255) never needs divisibility by TP.
        self.decision_lm_head_weight_: Optional[torch.Tensor] = None
        self.bbox_head_ = _MLPHeadTensors()
        self.bbox_confidence_head_ = _MLPHeadTensors()

    def _to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(device="cuda", dtype=self.data_type_, non_blocking=False).contiguous()

    def _load_mlp_head(self, weights: dict, prefix: str, target: _MLPHeadTensors) -> None:
        mapping = {
            f"{prefix}.norm.weight": "norm_weight",
            f"{prefix}.norm.bias": "norm_bias",
            f"{prefix}.in_proj.weight": "in_proj_weight",
            f"{prefix}.in_proj.bias": "in_proj_bias",
            f"{prefix}.out_proj.weight": "out_proj_weight",
            f"{prefix}.out_proj.bias": "out_proj_bias",
        }
        for key, attr in mapping.items():
            if key in weights:
                setattr(target, attr, self._to_device(weights[key]))

    def load_hf_weights(self, weights):
        normalize_decision_weight_keys(weights)
        super().load_hf_weights(weights)

        if "lm_head.weight" in weights:
            self.decision_lm_head_weight_ = self._to_device(weights["lm_head.weight"])
            self.num_classes_ = int(self.decision_lm_head_weight_.shape[0])

        if self.bbox_enabled_:
            self._load_mlp_head(weights, "bbox_head", self.bbox_head_)
        if self.bbox_confidence_enabled_:
            self._load_mlp_head(weights, "bbox_confidence_head", self.bbox_confidence_head_)

    def verify_load(self):
        super().verify_load()
        assert self.decision_lm_head_weight_ is not None, "Missing decision lm_head.weight"
        if self.bbox_enabled_ and not self.bbox_head_.is_loaded():
            self.bbox_enabled_ = False
        if self.bbox_confidence_enabled_ and not self.bbox_confidence_head_.is_loaded():
            self.bbox_confidence_enabled_ = False
