from lightllm.models.qwen2_reward.layer_infer.post_layer_infer import Qwen2RewardPostLayerInfer
from lightllm.models.qwen2_reward.layer_weights.pre_and_post_layer_weight import Qwen2RewardPreAndPostLayerWeight
from lightllm.models.qwen2_reward.layer_weights.transformer_layer_weight import Qwen2RewardTransformerLayerWeight
from lightllm.models.qwen2.model import Qwen2TpPartModel


class Qwen2RewardTpPartModel(Qwen2TpPartModel):
    pre_and_post_weight_class = Qwen2RewardPreAndPostLayerWeight
    transformer_weight_class = Qwen2RewardTransformerLayerWeight
    post_layer_infer_class = Qwen2RewardPostLayerInfer

    def __init__(self, kvargs):
        super().__init__(kvargs)
