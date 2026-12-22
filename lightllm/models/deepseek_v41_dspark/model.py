from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel
from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel
from .layer_infer.post_layer_infer import DeepseekV41DSparkPostLayerInfer
from .layer_infer.transformer_layer_infer import DeepseekV41DSparkTransformerLayerInfer
from .layer_weights.pre_and_post_layer_weight import DeepseekV41DSparkPreAndPostLayerWeight
from .layer_weights.transformer_layer_weight import DeepseekV41DSparkTransformerLayerWeight


class DeepseekV41DSparkModel(DeepseekV4DSparkModel, DeepseekV41TpPartModel):
    pre_and_post_weight_class = DeepseekV41DSparkPreAndPostLayerWeight
    transformer_weight_class = DeepseekV41DSparkTransformerLayerWeight
    transformer_layer_infer_class = DeepseekV41DSparkTransformerLayerInfer
    post_layer_infer_class = DeepseekV41DSparkPostLayerInfer

    @classmethod
    def normalize_model_config(cls, model_config):
        config = super().normalize_model_config(model_config)
        for key in ("n_routed_experts", "num_experts_per_tok"):
            config[key] = config.get("dspark_" + key) or config[key]
        return config
