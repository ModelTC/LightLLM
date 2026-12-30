from lightllm.common.basemodel.layer_weights.meta_weights import EmbeddingWeight, LMHeadWeight, NoTpGEMMANormWeight
from lightllm.common.basemodel.layer_weights.pre_and_post_layer_weight import PreAndPostLayerWeight
from lightllm.common.quantization import Quantcfg

from .awq_weight import LoopAWQLMHeadWeight, LoopINT4EmbeddingWeight


class SenseNovaLoopPreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)
        quantization = network_config.get("quantization_config") or {}
        embedding_awq = quantization.get("embedding")

        if quantization.get("quant_method") != "awq" or not quantization.get("lm_head") or embedding_awq is None:
            self._init_dense_weights()
            return

        embedding_config = {**quantization, **embedding_awq}
        if (
            embedding_config.get("bits"),
            embedding_config.get("layout", "row_major"),
            embedding_config.get("zero_point"),
        ) != (4, "row_major", True):
            raise ValueError("SenseNova Loop embedding requires row_major INT4 with zero points")

        if network_config.get("tie_word_embeddings", False):
            raise ValueError("SenseNova AWQ requires separately exported embedding and lm_head tensors")
        dim, vocab = network_config["hidden_size"], network_config["vocab_size"]
        self.wte_weight_ = LoopINT4EmbeddingWeight(dim, vocab, embedding_config["group_size"], data_type)
        self.lm_head_weight_ = LoopAWQLMHeadWeight(
            dim, vocab, data_type, Quantcfg(network_config).get_quant_method(0, "lm_head")
        )
        self.final_norm_weight_ = NoTpGEMMANormWeight(dim=dim, weight_name="model.norm.weight", data_type=data_type)

    def _init_dense_weights(self):
        network_config = self.network_config_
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
        self.final_norm_weight_ = NoTpGEMMANormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )

    def load_hf_weights(self, weights):
        rename_weight_keys(weights)
        super().load_hf_weights(weights)


def rename_weight_keys(weights):
    prefix = "model.language_model."
    keys = list(weights.keys())
    for k in keys:
        if prefix in k:
            weights[k.replace(prefix, "model.")] = weights.pop(k)
