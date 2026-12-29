from __future__ import annotations
from typing import TYPE_CHECKING

import torch
import triton

from lightllm.common.attention.state.bounded_att import ConvSSMStateConfig, create_kda_state
from lightllm.common.attention.state.full_att import MLAConfig, create_mla_state
from lightllm.common.basemodel import TpPartBaseModel
from lightllm.models.glm5_next.model import Glm5NextTpPartModel
from lightllm.models.qwen2_vl.infer_struct import Qwen2VLInferStateInfo
from lightllm.models.qwen_vl.layer_infer.pre_layer_infer import LlamaMultimodalPreLayerInfer
from lightllm.utils.torch_dtype_utils import get_torch_dtype
from lightllm.utils.envs_utils import get_redundancy_expert_num
from .weights import LingLayerWeight, LingEmbeddingWeight
from .layer import LingLayer

if TYPE_CHECKING:
    from lightllm.server.core.objs.start_args_type import StartArgs


class LingInferState(Qwen2VLInferStateInfo):
    def init_some_extra_state(self, model: LingTpPartModel) -> None:
        super().init_some_extra_state(model=model)
        # Ling 的半宽频率从交替 H/W 开始，最末才放时间通道。
        positions = self.position_ids.index_select(0, model.rope_axes).T
        phases = positions.float() * model.inv_freq
        self.ling_trig = torch.cat((phases.cos(), phases.sin()), dim=-1).to(model.data_type)


class LingTpPartModel(Glm5NextTpPartModel):
    pre_and_post_weight_class = LingEmbeddingWeight
    transformer_weight_class = LingLayerWeight
    pre_layer_infer_class = LlamaMultimodalPreLayerInfer
    transformer_layer_infer_class = LingLayer
    infer_state_class = LingInferState

    @classmethod
    def normalize_model_config(cls, model_config: dict) -> dict:
        c = super().normalize_model_config(model_config=model_config)
        layout = c["layer_group_size"]
        if len(layout) != c["num_hidden_layers"] or any(v not in (0, 1) for v in layout):
            raise ValueError("Ling requires one KDA (1) or CSA (0) flag per layer")
        if not (
            c["no_kda_lora"]
            and c["kda_safe_gate"]
            and c["index_weighted_pooling"]
            and c["rope_interleave"]
            and c["indexer_rope_interleave"]
            and c["gated_attention_proj_granularity_type"] == "head_wise"
        ):
            raise ValueError("Unsupported Ling projection or attention configuration")
        if c["expert_swiglu_limit_list"] != c["share_expert_swiglu_limit_list"]:
            raise ValueError("Ling-3.3 expects shared and routed experts to have matching limits")
        c.update(
            n_routed_experts=c["num_experts"],
            n_shared_experts=c["num_shared_experts"],
            mhc=False,
            index_kpool=c["index_compress_ratio"],
            layer_types=["linear_attention" if v else "ling_csa" for v in layout],
            linear_attn_config=dict(
                num_heads=c["num_attention_heads"],
                head_dim=c["head_dim"],
                short_conv_kernel_size=c["short_conv_kernel_size"],
                gate_lower_bound=c["kda_lower_bound"],
            ),
        )
        return c

    @classmethod
    def create_bounded_att_states(
        cls,
        model_config: dict,
        args: StartArgs,
        model_logical_layer_ids: tuple[int, ...],
        request_capacity: int = 1,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        device: str = "meta",
    ) -> list:
        c = cls.normalize_model_config(model_config=model_config)
        layers = tuple(layer for i, layer in enumerate(model_logical_layer_ids) if c["layer_group_size"][i])
        if not layers:
            return []
        cfg = ConvSSMStateConfig(
            logical_layer_ids=layers,
            global_k_heads=c["num_attention_heads"],
            global_v_heads=c["num_attention_heads"],
            key_dim=c["head_dim"],
            value_dim=c["head_dim"],
            conv_width=c["short_conv_kernel_size"] - 1,
            conv_dtype=get_torch_dtype(args.data_type),
            ssm_dtype=get_torch_dtype(args.linear_att_ssm_data_type),
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
        )
        state = create_kda_state(
            config=cfg,
            request_capacity=request_capacity,
            mtp_step=args.mtp_step,
            device=device,
            ssm_state_mode=args.ssm_state_mode,
            ssm_replay_config=args.ssm_replay_config,
            gate_lower_bound=c["kda_lower_bound"],
        )
        return [state]

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict,
        args: StartArgs,
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list:
        c = cls.normalize_model_config(model_config=model_config)
        layers = tuple((layer,) for i, layer in enumerate(model_logical_layer_ids) if not c["layer_group_size"][i])
        if not layers:
            return []
        # 与 token 一起缓存原始索引 key/gate 和相位，保证任意前缀切分的池化边界一致。
        width = c["kv_lora_rank"] + 2 * (c["qk_rope_head_dim"] + c["index_head_dim"])
        cfg = MLAConfig(
            logical_layer_groups=layers,
            latent_dim=width,
            latent_dtype=get_torch_dtype(args.data_type),
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
        )
        state = create_mla_state(config=cfg, page_size=args.page_size, device="meta")
        return [state]

    def _verify_params(self) -> None:
        TpPartBaseModel._verify_params(self)
        if self.args.llm_kv_type != "None" or self.args.mtp_step or self.args.enable_tpsp_mix_mode:
            raise ValueError("Ling-3.3 uses unquantized KV and does not support MTP or mixed TP/SP")
        if "quantization_config" in self.config and not self.args.enable_ep_moe:
            block = self.config["quantization_config"]["weight_block_size"][0]
            if self.config["moe_intermediate_size"] % (block * self.tp_world_size_):
                raise ValueError("Ling FP8 expert blocks cannot split over this TP group. Set --enable_ep_moe")
        if self.args.enable_ep_moe and (self.args.dp != 1 or get_redundancy_expert_num()):
            raise ValueError("Ling EP requires one TP group without redundant experts")
        if not self.args.disable_cudagraph:
            raise ValueError("Ling CSA uses variable request boundaries. Set --disable_cudagraph")

    def _init_custom(self) -> None:
        # Local expert dispatch does not need a DeepEP communication buffer.
        triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.int8))
        dim = self.config["qk_rope_head_dim"]
        time, height, width = self.config["mrope_section"]
        assert height == width and 2 * (time + height + width) == dim
        self.rope_axes = torch.tensor([1, 2] * height + [0] * time, device="cuda")
        self.inv_freq = self.config["rope_theta"] ** (
            -torch.arange(0, dim, 2, device="cuda", dtype=torch.float32) / dim
        )
