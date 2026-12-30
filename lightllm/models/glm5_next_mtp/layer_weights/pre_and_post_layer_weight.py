from lightllm.common.basemodel import PreAndPostLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import RMSNormWeight, ROWMMWeight


def add_language_model_aliases(weights: dict) -> None:
    """Expose GLM's nested language-model keys under LightLLM names."""

    prefix = "model.language_model."
    for name in list(weights):
        if name.startswith(prefix):
            weights.setdefault("model." + name[len(prefix) :], weights[name])


class Glm5NextMTPPreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config, quant_cfg):
        super().__init__(data_type, network_config)
        hidden_size = network_config["hidden_size"]
        prefix = f"model.layers.{network_config['mtp_checkpoint_layer_start']}"
        self.eh_proj_weight_ = ROWMMWeight(
            in_dim=2 * hidden_size,
            out_dims=[hidden_size],
            weight_names=f"{prefix}.eh_proj.weight",
            data_type=data_type,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self.enorm_weight_ = RMSNormWeight(dim=hidden_size, weight_name=f"{prefix}.enorm.weight", data_type=data_type)
        self.hnorm_weight_ = RMSNormWeight(dim=hidden_size, weight_name=f"{prefix}.hnorm.weight", data_type=data_type)
        self.final_norm_weight_ = RMSNormWeight(
            dim=hidden_size, weight_name=f"{prefix}.shared_head.norm.weight", data_type=data_type
        )
        self.wte_weight_ = None
        self.lm_head_weight_ = None
        # Shared with the target model and injected by the draft model.
        self.main_norm_weight_: RMSNormWeight = None

    def load_hf_weights(self, weights):
        add_language_model_aliases(weights)
        return super().load_hf_weights(weights)
