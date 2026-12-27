from typing import TYPE_CHECKING
import torch
from lightllm.models.deepseek2.model import Deepseek2TpPartModel
from lightllm.models.deepseek3_2.layer_weights.transformer_layer_weight import Deepseek3_2TransformerLayerWeight
from lightllm.models.deepseek3_2.layer_weights.pre_and_post_layer_weight import Deepseek3_2PreAndPostLayerWeight
from lightllm.models.deepseek3_2.layer_infer.transformer_layer_infer import Deepseek3_2TransformerLayerInfer


if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.common.attention.state.full_att import FullAttentionState


class Deepseek3_2TpPartModel(Deepseek2TpPartModel):
    # weight class
    pre_and_post_weight_class = Deepseek3_2PreAndPostLayerWeight
    transformer_weight_class = Deepseek3_2TransformerLayerWeight

    # infer class
    transformer_layer_infer_class = Deepseek3_2TransformerLayerInfer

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
        """DeepSeek V3.2 使用包含 indexer 字段的 packed MLA，编码由 MLA 创建入口选择。"""
        from lightllm.common.attention.state.full_att import PackedMLALogicalConfig, create_packed_mla_state

        config = cls.normalize_model_config(model_config)
        logical_layer_groups = tuple((layer_id,) for layer_id in model_logical_layer_ids)
        if not logical_layer_groups:
            return []
        if args.llm_kv_type not in ("None", "fp8kv_dsa"):
            raise ValueError(f"{cls.__name__} requires --llm_kv_type None or fp8kv_dsa, got {args.llm_kv_type!r}")
        state = create_packed_mla_state(
            config=PackedMLALogicalConfig(
                logical_layer_groups=logical_layer_groups,
                latent_dim=config["kv_lora_rank"] + config["qk_rope_head_dim"],
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
                format="packed_group128_fp8" if args.llm_kv_type == "fp8kv_dsa" else "packed_bf16",
                indexer_dim=config.get("indexer_dim", 128),
            ),
            page_size=args.page_size,
            device="meta",
        )
        return [state]
