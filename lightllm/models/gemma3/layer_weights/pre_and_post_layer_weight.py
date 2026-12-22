from lightllm.common.basemodel import PreAndPostLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import EmbeddingWeight, LMHeadWeight, NoTpGEMMANormWeight


class Gemma3PreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)
        hidden_size = network_config["hidden_size"]
        vocab_size = network_config["vocab_size"]

        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="language_model.model.embed_tokens.weight",
            data_type=self.data_type_,
        )
        self.lm_head_weight_ = LMHeadWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="language_model.lm_head.weight",
            data_type=self.data_type_,
            embedding_weight=self.wte_weight_,
        )

        self.final_norm_weight_ = NoTpGEMMANormWeight(
            dim=hidden_size,
            weight_name="language_model.model.norm.weight",
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        # The multimodal checkpoint nests the decoder under language_model.
        for name in tuple(weights):
            if name.startswith("language_model.model.layers."):
                weights[name.removeprefix("language_model.")] = weights.pop(name)
        super().load_hf_weights(weights)
