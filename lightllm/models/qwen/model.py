import math

import torch

from .layer_infer.transformer_layer_infer import QwenTransformerLayerInfer
from .layer_weights.pre_and_post_layer_weight import QwenPreAndPostLayerWeight
from .layer_weights.transformer_layer_weight import QwenTransformerLayerWeight
from .infer_struct import QwenInferStateInfo
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.common.build_utils import repair_config
from lightllm.common.rope import resolve_rope_params
from lightllm.platform import get_device
from lightllm.utils.dist_utils import get_current_device_id


class QWenTpPartModel(LlamaTpPartModel):
    # weight class
    pre_and_post_weight_class = QwenPreAndPostLayerWeight
    transformer_weight_class = QwenTransformerLayerWeight

    # infer class
    transformer_layer_infer_class = QwenTransformerLayerInfer

    # infer state class
    infer_state_class = QwenInferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)

    def _init_config(self):
        super()._init_config()
        # rename key
        # repair_config()
        repair_config(self.config, same_names=["ffn_hidden_size", "intermediate_size"])
        repair_config(self.config, same_names=["rms_norm_eps", "layer_norm_epsilon"])

        params = resolve_rope_params(self.config)
        rope_type = params.get("rope_type") or params.get("type")
        if params.get("use_dynamic_ntk") or rope_type == "ntk_alpha_set":
            self.config["use_dynamic_ntk"] = True
            self.config["seq_length"] = params["seq_length"]
            self.config["max_position_embeddings"] = params["max_position_embeddings"]

    def _init_custom(self):
        config = self.config
        if not config.get("use_logn_attn"):
            self.logn_tensor = None
            return

        seq_length = config["seq_length"]
        lengths = torch.arange(1, config["max_seq_length"] + 1, dtype=torch.float64)
        logn = (lengths.log() / math.log(seq_length)).clamp_min(1.0)
        self.logn_tensor = logn.to(device=get_device(device=get_current_device_id()), dtype=torch.float32)
