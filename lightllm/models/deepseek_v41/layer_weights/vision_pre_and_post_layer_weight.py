from lightllm.common.basemodel import PreAndPostLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    EmbeddingWeight,
    LMHeadWeight,
    RMSNormWeight,
)


class DeepseekV41VisionPreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)

        hidden = network_config["hidden_size"]
        vocab = network_config["vocab_size"]

        # embeddings / lm_head / final norm (bf16, vocab tensor-parallel). V4.1 has no `model.` prefix
        # and does not tie embeddings (tie_word_embeddings=false).
        self.wte_weight_ = EmbeddingWeight(
            dim=hidden, vocab_size=vocab, weight_name="embed.weight", data_type=self.data_type_
        )
        self.lm_head_weight_ = LMHeadWeight(
            dim=hidden, vocab_size=vocab, weight_name="head.weight", data_type=self.data_type_
        )
        self.final_norm_weight_ = RMSNormWeight(dim=hidden, weight_name="norm.weight", data_type=self.data_type_)
