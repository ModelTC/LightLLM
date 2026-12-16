"""PreLayerInfer for SenseNova-Decision-4B supporting co-located in-process GPU ViT.

When ``model.inprocess_vision_encoder`` is present, visual embeddings are fetched from the
in-process GPU LRU cache (or encoded in one batched ViT forward on GPU) and scattered
directly GPU->GPU into text embeddings, completely eliminating separate visualserver IPC.
"""

from __future__ import annotations


import torch

from lightllm.models.qwen3_vl.layer_infer.pre_layer_infer import Qwen3VLMultimodalPreLayerInfer
from lightllm.models.sensenova_decision.infer_struct import SenseNovaDecisionInferStateInfo
from lightllm.models.sensenova_decision.layer_weights.pre_and_post_layer_weight import (
    SenseNovaDecisionPreAndPostLayerWeight,
)


class SenseNovaDecisionPreLayerInfer(Qwen3VLMultimodalPreLayerInfer):
    """Embedding lookup + direct GPU->GPU scatter for co-located ViT features."""

    def __init__(self, network_config):
        super().__init__(network_config)
        self.inprocess_vision_encoder = None

    def bind_vision_encoder(self, vision_encoder) -> None:
        self.inprocess_vision_encoder = vision_encoder

    def context_forward(
        self,
        input_ids: torch.Tensor,
        infer_state: SenseNovaDecisionInferStateInfo,
        layer_weight: SenseNovaDecisionPreAndPostLayerWeight,
    ) -> torch.Tensor:
        if self.inprocess_vision_encoder is None:
            # Fallback to standard LightLLM visualserver + embed_cache path when configured.
            return super().context_forward(input_ids, infer_state, layer_weight)

        multimodal_params = infer_state.multimodal_params or []
        all_images = []
        for p in multimodal_params:
            imgs = p.get("images")
            if imgs:
                all_images.extend(imgs)

        # Fast path: pure-text batch (zero multimodal overhead).
        if not all_images:
            infer_state.input_ids = input_ids
            return layer_weight.wte_weight_(input_ids=input_ids, alloc_func=self.alloc_tensor)

        # Mask out virtual image placeholder token IDs (>= vocab_size) before text embedding lookup.
        vocab_size = layer_weight.wte_weight_.vocab_size
        safe_ids = input_ids.clamp(0, vocab_size - 1)
        out = layer_weight.wte_weight_(input_ids=safe_ids, alloc_func=self.alloc_tensor)
        infer_state.input_ids = input_ids

        # Encode all uncached unique images in a single batched GPU ViT pass (cached hits are O(1) GPU lookup).
        embeds_by_md5 = self.inprocess_vision_encoder.encode_batch_images(all_images)

        # Scatter GPU visual embeddings directly into each sequence's image span(s).
        cpu_meta = getattr(infer_state, "decision_cpu_meta", None)
        if cpu_meta is not None and cpu_meta.start_locs is not None:
            start_locs = cpu_meta.start_locs
        else:
            start_locs = infer_state.b_q_start_loc.tolist()
        for batch_idx, p in enumerate(multimodal_params):
            imgs = p.get("images")
            if not imgs:
                continue
            seq_start = start_locs[batch_idx]
            for img in imgs:
                md5 = img.get("md5")
                emb = embeds_by_md5.get(md5)
                if emb is None:
                    continue
                dst_start = seq_start + int(img["start_idx"])
                token_num = int(img["token_num"])
                feat_start = int(img.get("feature_start", 0))
                out[dst_start : dst_start + token_num].copy_(emb[feat_start : feat_start + token_num])

        return out
