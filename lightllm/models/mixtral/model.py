from typing import TYPE_CHECKING
import numpy as np
from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.common.rope import Rope, RopeConfig
from lightllm.utils.envs_utils import get_rope_ntk_alpha
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer
from lightllm.models.llama.layer_infer.pre_layer_infer import LlamaPreLayerInfer
from lightllm.models.llama.layer_weights.pre_and_post_layer_weight import LlamaPreAndPostLayerWeight
from lightllm.models.llama.infer_struct import LlamaInferStateInfo
from lightllm.models.mixtral.layer_infer.transformer_layer_infer import MixtralTransformerLayerInfer
from lightllm.models.mixtral.layer_weights.transformer_layer_weight import MixtralTransformerLayerWeight

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.common.attention_state.full_att import FullAttentionState


class MixtralTpPartModel(TpPartBaseModel):
    # weight class
    pre_and_post_weight_class = LlamaPreAndPostLayerWeight
    transformer_weight_class = MixtralTransformerLayerWeight

    # infer class
    pre_layer_infer_class = LlamaPreLayerInfer
    post_layer_infer_class = LlamaPostLayerInfer
    transformer_layer_infer_class = MixtralTransformerLayerInfer

    # infer state class
    infer_state_class = LlamaInferStateInfo

    def __init__(self, kvargs):
        super().__init__(kvargs)
        return

    def _init_rope(self, device: str = "cuda"):
        rope = Rope.build(
            RopeConfig.from_hf_config(
                self.config,
                head_dim=self.head_dim_,
                max_position=max(self.max_seq_length, self.config.get("max_position_embeddings", 0)),
                ntk_alpha=get_rope_ntk_alpha(),
            ),
            dtype=self.data_type,
            device=device,
        )
        self.ropes = {"full_attention": rope}
        for layer in self.layers_infer:
            layer.rope = rope

    def _init_config(self):
        super()._init_config()
        return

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
        """按本模型的全局逻辑层创建 GQA 布局，量化存储由算法入口选择。"""
        from lightllm.common.attention_state.full_att import GQAAttentionConfig, create_gqa_state
        from lightllm.utils.torch_dtype_utils import get_torch_dtype

        config = cls.normalize_model_config(model_config)
        logical_layer_groups = tuple((layer_id,) for layer_id in model_logical_layer_ids)
        if not logical_layer_groups:
            return []
        state = create_gqa_state(
            config=GQAAttentionConfig(
                logical_layer_groups=logical_layer_groups,
                global_head_num=config.get("num_key_value_heads", config["num_attention_heads"]),
                head_dim=config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]),
                dtype=get_torch_dtype(args.data_type),
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            ),
            kv_type=args.llm_kv_type,
            page_size=args.page_size,
            device="meta",
        )
        return [state]

    def _verify_params(self):
        assert self.load_way in ["HF"], "mixtral only supports HF format to load Now!"
        assert self.config["num_key_value_heads"] % self.tp_world_size_ == 0
        assert self.config["num_attention_heads"] % self.tp_world_size_ == 0
        return
