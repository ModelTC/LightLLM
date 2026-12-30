from lightllm.common.basemodel import PreAndPostLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import EmbeddingWeight, LMHeadWeight, RMSNormWeight


class InternVLPhi3PreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)

        hidden_size = network_config["hidden_size"]
        vocab_size = network_config["vocab_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="model.embed_tokens.weight",
            data_type=self.data_type_,
        )
        tie_word_embeddings = self.network_config_.get("tie_word_embeddings", False)
        self.lm_head_weight_ = LMHeadWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="lm_head.weight",
            data_type=self.data_type_,
            embedding_weight=self.wte_weight_ if tie_word_embeddings else None,
        )
        self.final_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        prefix = "language_model."
        for name in tuple(weights):
            if prefix in name:
                weights[name[len(prefix) :]] = weights[name]
        super().load_hf_weights(weights)


class InternVLInternlm2PreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)
        hidden_size = network_config["hidden_size"]
        vocab_size = network_config["vocab_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="model.tok_embeddings.weight",
            data_type=self.data_type_,
        )
        self.lm_head_weight_ = LMHeadWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="output.weight",
            data_type=self.data_type_,
        )
        self.final_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        prefix = "language_model."
        for name in tuple(weights):
            if prefix in name:
                weights[name[len(prefix) :]] = weights[name]
        super().load_hf_weights(weights)


class InternVLLlamaPreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)

        hidden_size = network_config["hidden_size"]
        vocab_size = network_config["vocab_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="model.embed_tokens.weight",
            data_type=self.data_type_,
        )
        tie_word_embeddings = self.network_config_.get("tie_word_embeddings", False)
        self.lm_head_weight_ = LMHeadWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="lm_head.weight",
            data_type=self.data_type_,
            embedding_weight=self.wte_weight_ if tie_word_embeddings else None,
        )
        self.final_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        prefix = "language_model."
        for name in tuple(weights):
            if prefix in name:
                weights[name[len(prefix) :]] = weights[name]
        super().load_hf_weights(weights)


class InternVLQwen2PreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)

        hidden_size = network_config["hidden_size"]
        vocab_size = network_config["vocab_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="model.embed_tokens.weight",
            data_type=self.data_type_,
        )
        tie_word_embeddings = self.network_config_.get("tie_word_embeddings", False)
        self.lm_head_weight_ = LMHeadWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="lm_head.weight",
            data_type=self.data_type_,
            embedding_weight=self.wte_weight_ if tie_word_embeddings else None,
        )
        self.final_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        prefix = "language_model."
        for name in tuple(weights):
            if prefix in name:
                weights[name[len(prefix) :]] = weights[name]
        super().load_hf_weights(weights)


class InternVLDeepSeek2PreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)

        hidden_size = network_config["hidden_size"]
        vocab_size = network_config["vocab_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="model.embed_tokens.weight",
            data_type=self.data_type_,
        )
        tie_word_embeddings = self.network_config_.get("tie_word_embeddings", False)
        self.lm_head_weight_ = LMHeadWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="lm_head.weight",
            data_type=self.data_type_,
            embedding_weight=self.wte_weight_ if tie_word_embeddings else None,
        )
        self.final_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        prefix = "language_model."
        for name in tuple(weights):
            if prefix in name:
                weights[name[len(prefix) :]] = weights[name]
        super().load_hf_weights(weights)


class InternVLQwen3PreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)

        hidden_size = network_config["hidden_size"]
        vocab_size = network_config["vocab_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="model.embed_tokens.weight",
            data_type=self.data_type_,
        )
        tie_word_embeddings = self.network_config_.get("tie_word_embeddings", False)
        self.lm_head_weight_ = LMHeadWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="lm_head.weight",
            data_type=self.data_type_,
            embedding_weight=self.wte_weight_ if tie_word_embeddings else None,
        )
        self.final_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        prefix = "language_model."
        for name in tuple(weights):
            if prefix in name:
                weights[name[len(prefix) :]] = weights[name]
        super().load_hf_weights(weights)


class InternVLQwen3MOEPreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)

        hidden_size = network_config["hidden_size"]
        vocab_size = network_config["vocab_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="model.embed_tokens.weight",
            data_type=self.data_type_,
        )
        tie_word_embeddings = self.network_config_.get("tie_word_embeddings", False)
        self.lm_head_weight_ = LMHeadWeight(
            dim=hidden_size,
            vocab_size=vocab_size,
            weight_name="lm_head.weight",
            data_type=self.data_type_,
            embedding_weight=self.wte_weight_ if tie_word_embeddings else None,
        )
        self.final_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        prefix = "language_model."
        for name in tuple(weights):
            if prefix in name:
                weights[name[len(prefix) :]] = weights[name]
        super().load_hf_weights(weights)
