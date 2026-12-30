from lightllm.common.basemodel import PreAndPostLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import EmbeddingWeight, RMSNormWeight, ROWMMWeight


class Qwen2RewardPreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)
        hidden_size = network_config["hidden_size"]
        self.wte_weight_ = EmbeddingWeight(
            dim=hidden_size,
            vocab_size=network_config["vocab_size"],
            weight_name="model.embed_tokens.weight",
            data_type=self.data_type_,
        )
        self.final_norm_weight_ = RMSNormWeight(
            dim=hidden_size,
            weight_name="model.norm.weight",
            data_type=self.data_type_,
        )
        self.score_up_weight_ = None
        self.score_down_weight_ = None
        self._pending_score_bias = None

    def _init_score_weights(self, width):
        hidden_size = self.network_config_["hidden_size"]
        self.score_up_weight_ = ROWMMWeight(
            in_dim=hidden_size,
            out_dims=[width],
            weight_names="score.0.weight",
            bias_names="score.0.bias",
            data_type=self.data_type_,
            tp_rank=0,
            tp_world_size=1,
        )
        self.score_down_weight_ = ROWMMWeight(
            in_dim=width,
            out_dims=[1],
            weight_names="score.2.weight",
            bias_names="score.2.bias",
            data_type=self.data_type_,
            tp_rank=0,
            tp_world_size=1,
        )

    def load_hf_weights(self, weights):
        # The checkpoint defines the intermediate width of the reward head.
        # Shards can arrive in any order, including the scalar bias first.
        with self.lock:
            if self.score_down_weight_ is None:
                if "score.0.weight" in weights:
                    self._init_score_weights(weights["score.0.weight"].shape[0])
                elif "score.0.bias" in weights:
                    self._init_score_weights(weights["score.0.bias"].numel())
                elif "score.2.weight" in weights:
                    self._init_score_weights(weights["score.2.weight"].shape[1])
                elif "score.2.bias" in weights:
                    self._pending_score_bias = weights["score.2.bias"].clone()
                if self.score_down_weight_ is not None and self._pending_score_bias is not None:
                    self.score_down_weight_.load_hf_weights({"score.2.bias": self._pending_score_bias})
                    self._pending_score_bias = None
        super().load_hf_weights(weights)

    def verify_load(self):
        assert self.score_down_weight_ is not None, "Missing Qwen2 reward head weights"
        super().verify_load()
