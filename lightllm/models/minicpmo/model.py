import torch

from lightllm.models.minicpmo.config import full_attention_interval
from lightllm.models.minicpmo.positions import MiniCPMOInferState
from lightllm.models.qwen3_5_moe.layer_weights.pre_and_post_layer_weight import Qwen35MOEPreAndPostLayerWeight
from lightllm.models.qwen3_5_moe.model import Qwen3_5MOETpPartModel


class MiniCPMOWeights(Qwen35MOEPreAndPostLayerWeight):
    def load_hf_weights(self, weights: dict[str, torch.Tensor]) -> None:
        # hf_load_utils passes the same shard to the pre/post loader and then to all decoder layers.
        for key in list(weights):
            if key.startswith("llm."):
                weights[key.removeprefix("llm.")] = weights.pop(key)
        super().load_hf_weights(weights=weights)


class MiniCPMOTpPartModel(Qwen3_5MOETpPartModel):
    pre_and_post_weight_class = MiniCPMOWeights
    infer_state_class = MiniCPMOInferState

    @classmethod
    def normalize_model_config(cls, model_config: dict[str, object]) -> dict[str, object]:
        config = super().normalize_model_config(model_config=model_config)
        config["full_attention_interval"] = full_attention_interval(config=config)
        return config

    def _filter_hf_weight_keys(self, keys: list[str]) -> list[str]:
        return [key for key in keys if key.startswith("llm.")]
