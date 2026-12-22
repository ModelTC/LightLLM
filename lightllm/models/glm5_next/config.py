from __future__ import annotations

from typing import TYPE_CHECKING
import dataclasses

import torch

from lightllm.utils.torch_dtype_utils import get_torch_dtype

from lightllm.models.qwen3next.config import Qwen3NextResourceConfig

if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.common.attention.state.full_att import PackedMLALogicalConfig
    from lightllm.server.core.objs.start_args_type import StartArgs


@dataclasses.dataclass
class Glm5NextResourceConfig(Qwen3NextResourceConfig):
    """描述复制式 MLA/index KV 与 TP 分片 KDA checkpoint 的资源配置。"""

    # Indexer 池化步长，单位为原始 token；同时决定 K-pool tail 的基准 ring 长度和恢复边界。
    gate_lower_bound: float = -5.0
    index_kpool: int = 4
    # 单个 indexer key 的特征维度；原始 key/gate tail 的 channel 宽度为该值的两倍。
    index_head_dim: int = 128

    @classmethod
    def from_model_config(cls, config: dict[str, object], args: StartArgs | EasyDict) -> "Glm5NextResourceConfig":
        """从模型配置和启动参数构造 GLM5.3 Flash 资源配置。"""
        config = config.get("text_config", config)
        linear = config["linear_attn_config"]
        tp = args.tp // args.dp
        assert linear["num_heads"] % tp == 0
        layers = config["num_hidden_layers"]
        assert config["layer_types"] == [
            "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention" for i in range(layers)
        ]
        dtype = get_torch_dtype(args.data_type)
        return cls(
            tp_world_size=tp,
            full_att_all_num_kv_heads=1,
            full_att_head_dim=config["kv_lora_rank"],
            global_linear_k_heads=linear["num_heads"],
            global_linear_v_heads=linear["num_heads"],
            head_linear_k_dim=linear["head_dim"],
            head_linear_v_dim=linear["head_dim"],
            conv_kernel_size=linear["short_conv_kernel_size"],
            conv_state_dtype=dtype,
            ssm_state_dtype=get_torch_dtype(args.linear_att_ssm_data_type),
            full_attention_interval=4,
            all_layer_num=layers,
            gate_lower_bound=linear.get("gate_lower_bound", -5.0),
            index_kpool=config["index_kpool"],
            index_head_dim=config["index_head_dim"],
        )


def sparse_kv_format(kv_type: str) -> str:
    """Resolve cache storage, backend selection and model validation from one format."""
    formats = {"None": "bf16", "fp8kv_dsa": "fp8_group64_e8m0", "nvfp4kv": "nvfp4_block16"}
    if kv_type not in formats:
        raise ValueError("GLM-5.3 Flash supports unquantized KV, fp8kv_dsa, or nvfp4kv")
    return formats[kv_type]


def packed_mla_config(
    config: dict[str, object],
    args: StartArgs | EasyDict,
    logical_layer_groups: tuple[tuple[int, ...], ...],
    tp_rank: int,
    tp_world_size: int,
) -> PackedMLALogicalConfig:
    """Main and native draft use the same NoPE cache and K-pool layout."""
    from lightllm.common.attention.state.full_att import PackedMLALogicalConfig

    kv_format = sparse_kv_format(kv_type=args.llm_kv_type)
    if kv_format == "nvfp4_block16":
        if config["index_head_dim"] != 128:
            raise ValueError("GLM NVFP4 requires index_head_dim=128")
        storage_format = "packed_nvfp4"
    elif kv_format == "fp8_group64_e8m0":
        storage_format = "packed_group64_e8m0"
    else:
        storage_format = "packed_fp16" if get_torch_dtype(args.data_type) == torch.float16 else "packed_bf16"
    return PackedMLALogicalConfig(
        logical_layer_groups=logical_layer_groups,
        latent_dim=config["kv_lora_rank"],
        tp_rank=tp_rank,
        tp_world_size=tp_world_size,
        format=storage_format,
        rope_dim=0,
        indexer_pool_size=config["index_kpool"] if storage_format == "packed_nvfp4" else 1,
    )
