from lightllm.models.qwen3_5.model import Qwen3_5TpPartModel
from lightllm.utils.log_utils import init_logger
from lightllm.models.qwen3_5_moe.layer_weights.transformer_layer_weight import (
    Qwen35MOETransformerLayerWeight,
)
from lightllm.models.qwen3_5_moe.layer_weights.pre_and_post_layer_weight import Qwen35MOEPreAndPostLayerWeight


class Qwen3_5MOETpPartModel(Qwen3_5TpPartModel):
    pre_and_post_weight_class = Qwen35MOEPreAndPostLayerWeight
    transformer_weight_class = Qwen35MOETransformerLayerWeight
