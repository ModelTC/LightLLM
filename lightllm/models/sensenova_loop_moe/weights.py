"""StateLoop 投影权重和展开检查点的重复层识别。"""

import json
from pathlib import Path

import torch

from lightllm.common.basemodel import TransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import ParameterWeight, ROWMMWeight
from lightllm.common.quantization import Quantcfg
from lightllm.models.qwen4_moe.layer_weights.pre_and_post_layer_weight import Qwen4MoePreAndPostLayerWeight


class StateLoopWeights(Qwen4MoePreAndPostLayerWeight):
    """两轮共用一组输入和门控投影，分别使用反馈与最终投影。"""

    def __init__(self, data_type: torch.dtype, network_config: dict) -> None:
        super().__init__(data_type=data_type, network_config=network_config)
        spec = network_config["loop_spec"]["stateloop"]
        width, dim = spec["input_dim"], spec["state_dim"]

        def parameter(name: str, shape: tuple[int, ...], dtype: torch.dtype = torch.float32) -> ParameterWeight:
            return ParameterWeight(weight_name=f"model.state_loop.{name}", data_type=dtype, weight_shape=shape)

        self.input_norm = parameter(name="input_norm", shape=(width,))
        self.state_norm = parameter(name="state_norm", shape=(dim,))
        self.w_u = parameter(name="W_u", shape=(dim, width), dtype=data_type)
        # 门控矩阵加载时转为 FP32，避免在每次前向中转换整块权重。
        self.w_delta = parameter(name="W_delta", shape=(dim, width))
        self.delta_bias = parameter(name="delta_bias", shape=(dim,))
        self.a_log = parameter(name="A_log", shape=(dim,))
        self.p_diag = parameter(name="P_diag", shape=(dim,))
        self.gamma = parameter(name="gamma", shape=(1,))
        self.w_feedback = parameter(name="W_feedback", shape=(width, dim), dtype=data_type)
        self.w_out = parameter(name="W_out", shape=(width, dim), dtype=data_type)


class SecondPassRouter(TransformerLayerWeight):
    """第二轮只加载独立路由器，其余已确认重复的张量在加载完成后共享。"""

    def __init__(self, layer_num: int, data_type: torch.dtype, network_config: dict, quant_cfg: Quantcfg) -> None:
        super().__init__(layer_num=layer_num, data_type=data_type, network_config=network_config, quant_cfg=quant_cfg)
        self.moe_gate = ROWMMWeight(
            in_dim=network_config["hidden_size"],
            out_dims=[network_config["num_experts"]],
            weight_names=f"model.layers.{layer_num}.mlp.gate.weight",
            data_type=data_type,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )


def shared_core_layers(weight_dir: str, loop_layer_ids: tuple[int, int]) -> dict[int, int]:
    """仅在导出清单覆盖两层全部非路由张量且摘要相同的情况下共享。"""
    path = Path(weight_dir)
    hashes = path / "tensor_sha256.json"
    index = path / "model.safetensors.index.json"
    if not hashes.is_file() or not index.is_file():
        return {}
    digests = json.loads(hashes.read_text())
    keys = json.loads(index.read_text())["weight_map"]
    first, second = loop_layer_ids
    layers = {}
    for layer in range(first + 1, second + 1):
        source = layer - (second - first)
        src = f"model.language_model.layers.{source}."
        dst = f"model.language_model.layers.{layer}."
        names = {k[len(src) :] for k in keys if k.startswith(src)}
        if names != {k[len(dst) :] for k in keys if k.startswith(dst)} or "mlp.gate.weight" not in names:
            continue
        names.remove("mlp.gate.weight")
        if names and all(digests.get(src + k) and digests[src + k] == digests.get(dst + k) for k in names):
            layers[layer] = source
    return layers
