import os
import json
from lightllm.common.build_utils import repair_config
from lightllm.models.qwen3_moe.model import Qwen3MOEModel
from lightllm.models.qwen3_vl.layer_infer.pre_layer_infer import Qwen3VLMultimodalPreLayerInfer
from lightllm.models.qwen3_vl_moe.layer_infer.transformer_layer_infer import Qwen3VLMOETransformerLayerInfer
from lightllm.models.qwen3_vl.layer_weights.pre_and_post_layer_weight import Qwen3VLPreAndPostLayerWeight
from lightllm.models.qwen3_vl_moe.layer_weights.transformers_layer_weight import Qwen3VLMOETransformerLayerWeight
from lightllm.models.qwen3_vl.infer_struct import Qwen3VLInferStateInfo
from lightllm.common.rope import MRope, build_ropes
from lightllm.utils.envs_utils import get_rope_ntk_alpha


class Qwen3VLMOETpPartModel(Qwen3MOEModel):

    pre_layer_infer_class = Qwen3VLMultimodalPreLayerInfer
    transformer_layer_infer_class = Qwen3VLMOETransformerLayerInfer

    pre_and_post_weight_class = Qwen3VLPreAndPostLayerWeight
    transformer_weight_class = Qwen3VLMOETransformerLayerWeight

    infer_state_class = Qwen3VLInferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_rope(self, device: str = "cuda"):
        layer_types = ["full_attention"] * len(self.layers_infer)
        self.ropes = build_ropes(
            layer_types,
            self.config,
            head_dim=self.head_dim_,
            max_position=max(self.max_seq_length, self.config.get("max_position_embeddings", 0)),
            dtype=self.data_type,
            ntk_alpha=get_rope_ntk_alpha(),
            device=device,
            rope_cls=MRope,
            mrope_interleaved=True,
        )
        for layer in self.layers_infer:
            layer.rope = self.ropes["full_attention"]

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            all_config = json.load(json_file)
            self.config = all_config["text_config"]
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return
