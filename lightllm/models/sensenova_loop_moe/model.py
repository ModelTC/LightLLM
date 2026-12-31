"""展开的 SenseNova Loop MoE StateLoop 模型。"""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, ClassVar

import torch

from lightllm.common.attention.state.bounded_att import BoundedAttentionState
from lightllm.common.attention.state.bounded_att.state_loop import StateLoopState
from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from lightllm.utils.log_utils import init_logger

from .layer_infer import StateLoopDFlash2Collector, StateLoopInferStateInfo, StateLoopLayerInfer
from .weights import SecondPassRouter, StateLoopWeights, shared_core_layers

if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.server.core.objs.start_args_type import StartArgs


class SenseNovaLoopMoeTpPartModel(Qwen4MoeTpPartModel):
    """沿用 56 层的逻辑注意力布局，按 loop_spec 在两轮末尾更新状态。"""

    pre_and_post_weight_class: ClassVar[type] = StateLoopWeights
    transformer_layer_infer_class: ClassVar[type] = StateLoopLayerInfer
    infer_state_class: ClassVar[type] = StateLoopInferStateInfo

    @classmethod
    def normalize_model_config(cls, model_config: dict) -> dict:
        """验证两轮更新语义，保留展开层号，并屏蔽无 n-gram 导出残留的 PLE 配置。"""
        config = super().normalize_model_config(model_config=model_config)
        spec = model_config.get("loop_spec") or config.get("loop_spec")
        if not spec or not spec.get("stateloop"):
            raise ValueError("SenseNova Loop MoE requires loop_spec.stateloop")
        pre, core, tail = spec["prelude_layers"], spec["core_layers"], spec["coda_layers"]
        update = spec["stateloop"]
        if (
            spec["loop_passes"] != 2
            or core <= 0
            or pre < 0
            or tail < 0
            or pre + core + tail != spec["source_layers"]
            or pre + 2 * core + tail != config["num_hidden_layers"]
            or update["state_dim"] <= 0
            or update["input_dim"] != config["hidden_size"] * config["hc_count"]
            or update["update_type"] != "selective_ssm"
            or update["mixer"] != "segmented_affine_scan"
            or update["state_dtype"] != "float32"
            or update["gate_compute_dtype"] != "float32"
            or update["second_pass"] != "residual_2d"
            or update["prediction"] != "diagonal"
            or update["cache"] != "innovation_ema"
            or not update["shared_update"]
            or not update["separate_final_readout"]
        ):
            raise ValueError("Unsupported SenseNova Loop MoE two-pass StateLoop layout or update")
        config.update(
            model_type="sensenova_loop_moe",
            loop_spec=spec,
            loop_layer_ids=(pre + core - 1, pre + 2 * core - 1),
            ple_layer_ids=[],
        )
        return config

    @classmethod
    def create_bounded_att_states(
        cls,
        model_config: dict,
        args: StartArgs | EasyDict,
        model_logical_layer_ids: tuple[int, ...],
        request_capacity: int = 1,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        device: str = "meta",
    ) -> list[BoundedAttentionState]:
        """为 GDN、QSA 压缩窗口和两份独立递推状态共用同一请求及缓存页域。"""
        if args.mtp_step and args.mtp_mode not in ("dflash2", "eagle_with_att"):
            raise ValueError("SenseNova Loop MoE speculative verification requires Qwen4 DFlash2 or external Qwen4 MTP")
        config = cls.normalize_model_config(model_config=model_config)
        states = super().create_bounded_att_states(
            model_config=config,
            args=args,
            model_logical_layer_ids=model_logical_layer_ids,
            request_capacity=request_capacity,
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
            device=device,
        )
        first, second = config["loop_layer_ids"]
        states.append(
            StateLoopState(
                logical_layer_ids=(model_logical_layer_ids[first], model_logical_layer_ids[second]),
                state_dim=config["loop_spec"]["stateloop"]["state_dim"],
                request_capacity=request_capacity,
                tp_rank=tp_rank,
                device=device,
                mtp_step=args.mtp_step,
            )
        )
        return states

    def _init_hidden_collector(self) -> None:
        if self.args.mtp_mode == "dflash2":
            self.hidden_collector_prototype = StateLoopDFlash2Collector(model=self)
        else:
            super()._init_hidden_collector()

    def _init_weights(self, start_layer_index: int = 0) -> None:
        """普通 TP 共享清单中重复的权重。EP 和自定义量化保留逐层布局。"""
        self.shared_layers: dict[int, int] = {}
        if (
            not self.args.enable_ep_moe
            and self.quant_cfg.quant_type in (None, "none")
            and not self.quant_cfg_path
            and not self.expert_dtype
            and not self.weight_dict
            and not start_layer_index
        ):
            self.shared_layers = shared_core_layers(
                weight_dir=self.weight_dir_, loop_layer_ids=self.config["loop_layer_ids"]
            )
        if not self.shared_layers:
            super()._init_weights(start_layer_index=start_layer_index)
            return
        init_logger(__name__).info(f"Sharing {len(self.shared_layers)} StateLoop core layers with independent routers")
        self.pre_post_weight = self.pre_and_post_weight_class(data_type=self.data_type, network_config=self.config)
        self.trans_layers_weight = []
        for layer in range(self.config["n_layer"]):
            cls = SecondPassRouter if layer in self.shared_layers else self.transformer_weight_class
            weight = cls(
                layer_num=layer, data_type=self.data_type, network_config=self.config, quant_cfg=self.quant_cfg
            )
            self.trans_layers_weight.append(weight)

    def _filter_hf_weight_keys(self, keys: list[str]) -> list[str]:
        """避免读取展开检查点中的重复张量，仍加载每个第二轮路由器。"""
        if not self.shared_layers:
            return keys
        prefix = "model.language_model.layers."
        selected = []
        for key in keys:
            if key.startswith(prefix):
                layer, _, suffix = key[len(prefix) :].partition(".")
                if int(layer) in self.shared_layers and suffix != "mlp.gate.weight":
                    continue
            selected.append(key)
        return selected

    def load_weights(self, weight_dict: dict[str, torch.Tensor] | None) -> None:
        """加载并校验后绑定只读权重，保留路由和 MoE 采集的逻辑层号。"""
        super().load_weights(weight_dict=weight_dict)
        for layer, source in self.shared_layers.items():
            shared = copy(self.trans_layers_weight[source])
            shared.layer_num_ = layer
            shared.moe_gate = self.trans_layers_weight[layer].moe_gate
            shared.experts = copy(shared.experts)
            shared.experts.layer_num_ = layer
            self.trans_layers_weight[layer] = shared
