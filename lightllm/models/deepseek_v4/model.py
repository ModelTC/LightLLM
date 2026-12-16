from __future__ import annotations

from typing import TYPE_CHECKING

from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.deepseek_v4.layer_weights.pre_and_post_layer_weight import (
    DeepseekV4PreAndPostLayerWeight,
)
from lightllm.models.deepseek_v4.layer_weights.transformer_layer_weight import (
    DeepseekV4TransformerLayerWeight,
)
from lightllm.models.deepseek_v4.layer_weights.vision_pre_and_post_layer_weight import (
    DeepseekV4VisionPreAndPostLayerWeight,
)
from lightllm.models.deepseek_v4.layer_weights.vision_transformer_layer_weight import (
    DeepseekV4VisionTransformerLayerWeight,
)
from lightllm.models.deepseek_v4.layer_infer.pre_layer_infer import (
    DeepseekV4PreLayerInfer,
)
from lightllm.models.deepseek_v4.layer_infer.post_layer_infer import (
    DeepseekV4PostLayerInfer,
)
from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import (
    DeepseekV4TransformerLayerInfer,
)
from lightllm.common.basemodel.hidden_collector import LayerHiddenCollector
from lightllm.common.basemodel.triton_kernel.mhc import hc_contract, hc_post
from lightllm.models.deepseek_v4.infer_struct import DeepseekV4InferStateInfo
from lightllm.models.deepseek_v4.swa_prefill_workspace import SwaPrefillBuffer
from lightllm.models.deepseek_v4.workspace import DeepseekV4Workspace
from lightllm.utils.envs_utils import get_env_start_args, get_redundancy_expert_num
from lightllm.utils.log_utils import init_logger
from lightllm.distributed.communication_op import dist_group_manager

if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.common.attention.state.full_att.base_state import FullAttentionState
    from lightllm.common.attention.state.bounded_att.base_state import BoundedAttentionState

logger = init_logger(__name__)


class DeepseekV4LayerHiddenCollector(LayerHiddenCollector):
    """Materialize deferred mHC streams before collecting draft-model features."""

    def _load_layer_ids(self):
        layer_ids = self.model.config.get("dspark_target_layer_ids")
        if layer_ids is None:
            return super()._load_layer_ids()
        layer_ids = frozenset(map(int, layer_ids))
        assert layer_ids and all(0 <= layer < self.layer_num for layer in layer_ids)
        return layer_ids

    def add(self, layer_index: int, hidden):
        if layer_index not in self.layer_ids:
            return
        hc_mult = self.model.config["hc_mult"]
        if isinstance(hidden, tuple):
            hidden = hc_post(*hidden, streams=hc_mult)
        super().add(layer_index=layer_index, hidden=hc_contract(hidden, hc_mult))


class DeepseekV4TpPartModel(LlamaTpPartModel):
    is_hybrid_att_model = True
    has_vision = False

    pre_and_post_weight_class = DeepseekV4PreAndPostLayerWeight
    transformer_weight_class = DeepseekV4TransformerLayerWeight

    pre_layer_infer_class = DeepseekV4PreLayerInfer
    post_layer_infer_class = DeepseekV4PostLayerInfer
    transformer_layer_infer_class = DeepseekV4TransformerLayerInfer

    infer_state_class = DeepseekV4InferStateInfo

    def _init_some_value(self):
        super()._init_some_value()
        self.first_logical_layer_id = self.layers_infer[0].layer_num_
        self.layer_compress_ratios = {layer.layer_num_: layer.compress_ratio for layer in self.layers_infer}
        self.first_c4_layer = next((i for i, ratio in self.layer_compress_ratios.items() if ratio == 4), None)
        self.has_c128_layer = 128 in self.layer_compress_ratios.values()

    def _verify_params(self):
        assert self.load_way == "HF", "only support HF format weights"
        assert self.config["num_attention_heads"] % self.tp_world_size_ == 0
        assert self.config["o_groups"] % self.tp_world_size_ == 0
        assert self.config["index_n_heads"] % self.tp_world_size_ == 0
        if self.args.enable_ep_moe:
            if self.args.enable_tpsp_mix_mode and self.tp_world_size_ > 1:
                raise ValueError("DeepSeek-V4 EP with TP-SP is not supported: FFN and mHC token layouts differ")
            if get_redundancy_expert_num():
                raise ValueError("DeepSeek-V4 preselected MoE routing does not yet support redundant experts")
        return

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict[str, object],
        args: StartArgs | EasyDict,
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list[FullAttentionState]:
        """分别创建 C4/C128 定义；逻辑索引保留原始 token 域，不提前分配存储。"""
        from lightllm.common.attention.state.full_att.compressed_att.create_compressed_att_state import (
            create_compressed_att_state,
        )
        from .config import create_attention_config

        assert args.llm_kv_type in ("None", "fp8kv_dsa", "nvfp4kv"), f"unsupported V4 KV encoding: {args.llm_kv_type}"
        config = create_attention_config(
            model_config=model_config,
            model_logical_layer_ids=model_logical_layer_ids,
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
            kv_type=args.llm_kv_type,
        )
        states = []
        for ratio in (4, 128):
            if ratio not in config.compress_ratios:
                continue
            states.append(
                create_compressed_att_state(
                    config=config.create_compressed_config(compress_ratio=ratio),
                    page_size=args.page_size,
                    device="meta",
                )
            )
        return states

    @classmethod
    def create_bounded_att_states(
        cls,
        model_config: dict[str, object],
        args: StartArgs | EasyDict,
        model_logical_layer_ids: tuple[int, ...],
        request_capacity: int = 1,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        device: str = "meta",
    ) -> list[BoundedAttentionState]:
        """创建本模型的 SWA/compressor 请求运行态，大小页容量由管理器后续确定。"""
        from lightllm.common.attention.state.bounded_att import (
            WindowCompressorStateConfig,
            create_window_compressor_state,
            create_sliding_window_state,
        )
        from .config import create_attention_config, create_swa_config

        kv_type = getattr(args, "llm_kv_type", "None")
        config = create_attention_config(
            model_config=model_config,
            model_logical_layer_ids=model_logical_layer_ids,
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
            kv_type=kv_type,
        )
        states = [
            create_sliding_window_state(
                config=create_swa_config(
                    model_config, model_logical_layer_ids, tp_rank, tp_world_size, kv_type=kv_type
                ),
                request_capacity=request_capacity,
                mtp_step=args.mtp_step,
                device=device,
            )
        ]
        # 模型决定窗口组合：CSA 使用 W8/S4，HCA 使用 W128/S128；State 本身不识别 C4/C128。
        for ratio, window_size in ((4, 8), (128, 128)):
            layers = tuple(
                layer
                for layer, compress_ratio in zip(model_logical_layer_ids, config.compress_ratios)
                if compress_ratio == ratio
            )
            if not layers:
                continue
            targets = (
                (("kv", config.head_dim), ("indexer", config.indexer_head_dim))
                if ratio == 4
                else (("kv", config.head_dim),)
            )
            for target, head_dim in targets:
                candidate_dim = head_dim * (2 if window_size > ratio else 1)
                states.append(
                    create_window_compressor_state(
                        config=WindowCompressorStateConfig(
                            logical_layer_ids=layers,
                            window_size=window_size,
                            compress_stride=ratio,
                            state_dim=2 * candidate_dim,
                            gate_offset=candidate_dim,
                            target=target,
                            tp_rank=tp_rank,
                            tp_world_size=tp_world_size,
                        ),
                        request_capacity=request_capacity,
                        mtp_step=args.mtp_step,
                        device=device,
                    )
                )
        return states

    def _init_quant(self):
        if not self.is_mtp_draft_model:
            return super()._init_quant()
        from lightllm.common.quantization import Quantcfg

        # 权重量化按 checkpoint 层号查询；draft 的资源层数仍只描述自身。
        config = dict(self.config, n_layer=len(self.config["compress_ratios"]))
        self.quant_cfg = Quantcfg(config, self.quant_type, self.quant_cfg_path, self.expert_dtype)

    def _init_att_backend(self):
        args = get_env_start_args()
        if args.llm_kv_type == "None":
            args.llm_kv_type = "fp8kv_dsa"
        if args.llm_kv_type not in ("fp8kv_dsa", "nvfp4kv"):
            raise ValueError("DeepSeek-V4 supports fp8kv_dsa or nvfp4kv")
        if not self.is_mtp_draft_model:
            # Drafts share this buffer after the main model has captured its CUDA graphs.
            self.dsv4_workspace.init_flashmla_prefill_q(
                tp_q_head_num=self.config["num_attention_heads"] // self.tp_world_size_,
                head_dim=self.config["head_dim"],
                dtype=self.data_type,
                kv_type=args.llm_kv_type,
            )
        super()._init_att_backend()

    def _init_custom(self):
        self.dsv4_workspace = DeepseekV4Workspace(self)
        self.swa_prefill_buffer = SwaPrefillBuffer(self)
        self.dsv4_workspace.init_c128_compress_scratch(self)
        if self.run_mode != "decode" and 4 in self.config["compress_ratios"]:
            self.dsv4_workspace.init_c4_prefill_aux(self)
        dist_group_manager.new_deepep_group(
            n_routed_experts=self.config["n_routed_experts"],
            hidden_size=self.config["hidden_size"],
            expert_quant_method_names=dist_group_manager.get_moe_quant_methods(self.trans_layers_weight),
            num_experts_per_tok=self.config["num_experts_per_tok"],
            moe_intermediate_size=self.config["moe_intermediate_size"],
        )
        return

    def _init_hidden_collector(self):
        if not self.is_mtp_draft_model and self.mtp_manager.args.mtp_mode == "dspark":
            self.hidden_collector_prototype = DeepseekV4LayerHiddenCollector(self)
        else:
            super()._init_hidden_collector()
            if isinstance(self.hidden_collector_prototype, LayerHiddenCollector):
                self.hidden_collector_prototype = DeepseekV4LayerHiddenCollector(self)

    def _init_prefill_cuda_graph(self):
        if self.args.run_mode == "decode":
            self.prefill_graph = None
        else:
            super()._init_prefill_cuda_graph()

    def _autotune_warmup(self):
        if self.args.run_mode != "decode":
            super()._autotune_warmup()

    def _check_max_len_infer(self):
        if self.args.run_mode != "decode":
            super()._check_max_len_infer()


class DeepseekV4VisionTpPartModel(DeepseekV4TpPartModel):
    pre_and_post_weight_class = DeepseekV4VisionPreAndPostLayerWeight
    transformer_weight_class = DeepseekV4VisionTransformerLayerWeight
    has_vision = True
