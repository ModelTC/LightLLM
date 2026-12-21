from lightllm.models.qwen3_5_mtp.model import Qwen3_5MTPModel
from lightllm.models.qwen3_5_moe_mtp.layer_weights.transformer_layer_weight import (
    Qwen3_5MoeMTPTransformerLayerWeight,
)
from lightllm.models.qwen3_5_moe_mtp.layer_weights.pre_and_post_layer_weight import Qwen3_5MoeMTPPreAndPostLayerWeight


class Qwen3_5MoeMTPModel(Qwen3_5MTPModel):
    pre_and_post_weight_class = Qwen3_5MoeMTPPreAndPostLayerWeight
    transformer_weight_class = Qwen3_5MoeMTPTransformerLayerWeight
