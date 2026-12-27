from lightllm.models.qwen3.layer_infer.transformer_layer_infer import Qwen3TransformerLayerInfer
from lightllm.models.qwen3.layer_weights.transformer_layer_weight import Qwen3TransformerLayerWeight
from lightllm.models.qwen3.layer_weights.pre_and_post_layer_weight import Qwen3PreAndPostLayerWeight
from lightllm.models.qwen2.model import Qwen2TpPartModel
from lightllm.utils.log_utils import init_logger


logger = init_logger(__name__)


class Qwen3TpPartModel(Qwen2TpPartModel):
    # weight class
    pre_and_post_weight_class = Qwen3PreAndPostLayerWeight
    transformer_weight_class = Qwen3TransformerLayerWeight

    # infer class
    transformer_layer_infer_class = Qwen3TransformerLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return
