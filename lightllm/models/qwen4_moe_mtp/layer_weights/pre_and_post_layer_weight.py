from lightllm.common.basemodel import PreAndPostLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import ParameterWeight, ROWMMWeight


class Qwen4MoeMTPPreAndPostLayerWeight(PreAndPostLayerWeight):
    def __init__(self, data_type, network_config):
        super().__init__(data_type, network_config)
        hidden = network_config["hidden_size"]
        width, rank = hidden * network_config["hc_count"], network_config["hc_lowrank"]
        self.embedding_norm = ParameterWeight("mtp.pre_fc_norm_embedding.weight", data_type, (hidden,))
        self.hidden_norm = ParameterWeight("mtp.pre_fc_norm_hidden.weight", data_type, (width,))
        self.embedding_proj = ROWMMWeight(
            hidden, [hidden], "mtp.fc_embedding.weight", data_type, tp_rank=0, tp_world_size=1
        )
        self.hidden_proj = ROWMMWeight(hidden, [hidden], "mtp.fc_hidden.weight", data_type, tp_rank=0, tp_world_size=1)

        prefix = "mtp.hyper_connection_mixer"
        self.hc_mixer_norm = ParameterWeight(f"{prefix}.hc_norm.weight", data_type, (width,))
        self.hc_mixer_down = ParameterWeight(f"{prefix}.input_mix_weight_down.weight", data_type, (rank, width))
        self.hc_mixer_up = ParameterWeight(f"{prefix}.input_mix_weight_up.weight", data_type, (width, rank))
        self.wte_weight_ = self.lm_head_weight_ = None
