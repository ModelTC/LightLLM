from lightllm.models.deepseek2.model import Deepseek2TpPartModel
from lightllm.models.glm4_moe_lite.layer_infer.transformer_layer_infer import Glm4MoeLiteTransformerLayerInfer
from lightllm.models.glm4_moe_lite.layer_weights.transformer_layer_weight import Glm4MoeLiteTransformerLayerWeight
from lightllm.models.glm4_moe_lite.infer_struct import Glm4MoeLiteInferStateInfo
from lightllm.distributed.communication_op import dist_group_manager
from lightllm.utils.envs_utils import get_env_start_args


class Glm4MoeLiteTpPartModel(Deepseek2TpPartModel):

    transformer_weight_class = Glm4MoeLiteTransformerLayerWeight
    transformer_layer_infer_class = Glm4MoeLiteTransformerLayerInfer
    infer_state_class = Glm4MoeLiteInferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)

    def _init_config(self):
        super()._init_config()
        if "scoring_func" not in self.config:
            self.config["scoring_func"] = "sigmoid"

    def _init_rope(self, **kwargs):
        if not self.config.get("rope_scaling") and "rope_theta" not in self.config:
            # Unscaled GLM-4.7-Flash checkpoints may omit rope_theta; their default is 1e6, not DeepSeek's 1e4.
            kwargs.setdefault("config", dict(self.config, rope_theta=1000000.0))
        super()._init_rope(**kwargs)

    def _init_custom(self):
        dist_group_manager.new_deepep_group(
            n_routed_experts=self.config["n_routed_experts"],
            hidden_size=self.config["hidden_size"],
            expert_quant_method_names=dist_group_manager.get_moe_quant_methods(self.trans_layers_weight),
            num_experts_per_tok=self.config.get("num_experts_per_tok", 1),
            moe_intermediate_size=self.config.get("moe_intermediate_size", self.config.get("intermediate_size")),
        )
