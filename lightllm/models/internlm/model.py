from lightllm.common.basemodel import basemodel_utils
from lightllm.models.internlm.layer_weights.transformer_layer_weight import InternlmTransformerLayerWeight
from lightllm.models.internlm.layer_weights.pre_and_post_layer_weight import InternlmPreAndPostLayerWeight
from lightllm.models.llama.model import LlamaTpPartModel


class InternlmTpPartModel(LlamaTpPartModel):
    # weight class
    pre_and_post_weight_class = InternlmPreAndPostLayerWeight
    transformer_weight_class = InternlmTransformerLayerWeight

    @classmethod
    def normalize_model_config(cls, model_config: dict[str, object]) -> dict[str, object]:
        config = basemodel_utils.normalize_model_config(model_config)
        rotary = config.get("rotary") or {}
        if "base" in rotary and "rope_theta" not in config and "rotary_emb_base" not in config:
            config["rope_theta"] = rotary["base"]
        return config
