from typing import TYPE_CHECKING
from lightllm.models.deepseek2.layer_infer.transformer_layer_infer import Deepseek2TransformerLayerInfer
from lightllm.models.deepseek2.layer_weights.transformer_layer_weight import Deepseek2TransformerLayerWeight
from lightllm.models.deepseek2.layer_weights.pre_and_post_layer_weight import Deepseek2PreAndPostLayerWeight
from lightllm.models.deepseek2.infer_struct import Deepseek2InferStateInfo
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.utils.log_utils import init_logger
from lightllm.distributed.communication_op import dist_group_manager

logger = init_logger(__name__)


if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.common.attention.state.full_att import FullAttentionState


class Deepseek2TpPartModel(LlamaTpPartModel):
    # weight class
    pre_and_post_weight_class = Deepseek2PreAndPostLayerWeight
    transformer_weight_class = Deepseek2TransformerLayerWeight

    # infer class
    transformer_layer_infer_class = Deepseek2TransformerLayerInfer

    # infer state class
    infer_state_class = Deepseek2InferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_some_value(self):
        super()._init_some_value()
        self.tp_k_head_num_ = 1
        self.tp_v_head_num_ = 0

        self.qk_nope_head_dim = self.config["qk_nope_head_dim"]
        self.qk_rope_head_dim = self.config["qk_rope_head_dim"]
        self.q_lora_rank = self.config["q_lora_rank"]
        self.kv_lora_rank = self.config["kv_lora_rank"]
        self.v_head_dim = self.config.get("v_head_dim", self.qk_nope_head_dim)
        self.head_dim_ = self.kv_lora_rank + self.qk_rope_head_dim

    def _init_custom(self):
        dist_group_manager.new_deepep_group(
            n_routed_experts=self.config["n_routed_experts"],
            hidden_size=self.config["hidden_size"],
            expert_quant_method_names=dist_group_manager.get_moe_quant_methods(self.trans_layers_weight),
            num_experts_per_tok=self.config.get("num_experts_per_tok", 1),
            moe_intermediate_size=self.config.get("moe_intermediate_size", self.config.get("intermediate_size")),
        )

    def _verify_params(self):
        return super()._verify_params()

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict[str, object],
        args: "StartArgs | EasyDict",
        *,
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list["FullAttentionState"]:
        """DeepSeek MLA 保存 latent 与 RoPE，TP 副本规则由 MLA 创建入口处理。"""
        from lightllm.common.attention.state.full_att import MLAConfig, NVFP4MLAConfig, create_mla_state
        from lightllm.utils.torch_dtype_utils import get_torch_dtype

        config = cls.normalize_model_config(model_config)
        logical_layer_groups = tuple((layer_id,) for layer_id in model_logical_layer_ids)
        if not logical_layer_groups:
            return []
        latent_dim = config["kv_lora_rank"] + config["qk_rope_head_dim"]
        latent_dtype = get_torch_dtype(args.data_type)
        if args.llm_kv_type == "nvfp4kv":
            mla_config: MLAConfig | NVFP4MLAConfig = NVFP4MLAConfig(
                logical_layer_groups=logical_layer_groups,
                latent_dim=latent_dim,
                rope_dim=config["qk_rope_head_dim"],
                latent_dtype=latent_dtype,
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            )
        elif args.llm_kv_type == "None":
            mla_config = MLAConfig(
                logical_layer_groups=logical_layer_groups,
                latent_dim=latent_dim,
                latent_dtype=latent_dtype,
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            )
        else:
            raise ValueError(
                f"{cls.__name__} requires --llm_kv_type None or nvfp4kv for dense MLA, got {args.llm_kv_type!r}"
            )
        state = create_mla_state(
            config=mla_config,
            page_size=args.page_size,
            device="meta",
        )
        return [state]
