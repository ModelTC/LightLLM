from lightllm.models.gpt_oss.layer_infer.transformer_layer_infer import GptOssTransformerLayerInfer
from lightllm.models.gpt_oss.layer_weights.transformer_layer_weight import GptOssTransformerLayerWeight
from lightllm.models.gpt_oss.layer_weights.pre_and_post_layer_weight import GptOssPreAndPostLayerWeight
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class GptOssTpPartModel(LlamaTpPartModel):
    # weight class
    pre_and_post_weight_class = GptOssPreAndPostLayerWeight
    transformer_weight_class = GptOssTransformerLayerWeight

    # infer class
    transformer_layer_infer_class = GptOssTransformerLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
