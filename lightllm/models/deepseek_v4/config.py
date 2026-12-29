"""Attention state and RoPE configurations for DeepSeek V4."""

from dataclasses import dataclass
from typing import ClassVar

from lightllm.common.attention.state.bounded_att.sliding_window.fp8_e8m0_swa_state import FP8E8M0SlidingWindowConfig
from lightllm.common.attention.state.bounded_att.sliding_window.nvfp4_swa_state import NVFP4SlidingWindowConfig
from lightllm.common.attention.state.full_att.compressed_att.compressed_att_state import CompressedAttentionConfig
from lightllm.common.attention.state.full_att.compressed_att.nvfp4_compressed_att_state import (
    NVFP4CompressedAttentionConfig,
)


@dataclass(frozen=True)
class DSV4AttentionConfig:
    # 当前模型拥有的逻辑层 ID，顺序对应 SWA 的物理 layer 轴；main/draft 分别创建。
    logical_layer_ids: tuple[int, ...]
    # 与 logical_layer_ids 逐项对应；0 为纯 SWA，4/128 为同时启用对应压缩器。
    compress_ratios: tuple[int, ...]
    # 未编码的共享 KV 向量宽度，包含以 BF16 存储的 RoPE 部分。
    head_dim: int
    # RoPE 特征宽度；其余特征按每 64 个元素一组编码为 FP8。
    rope_head_dim: int
    # C4 indexer key 的特征宽度；每个 key 另有一个 FP32 scale。
    indexer_head_dim: int
    # 每份可恢复 SWA 快照包含的逻辑 token 数，不包含 MTP 候选位置。
    sliding_window: int
    # 存储在各 TP rank 完整复制，只有 rank 0 向共享的 CPU/PD 区域写出。
    tp_rank: int = 0
    # 所属模型 TP 组的 rank 总数，仅描述复制关系。
    tp_world_size: int = 1

    # 压缩 KV 按原始 token 的 256-token 块存储，KV 与 indexer 不得跨块拆开。
    compressed_kv_token_alignment: ClassVar[int] = 256

    def __post_init__(self) -> None:
        assert self.logical_layer_ids and len(set(self.logical_layer_ids)) == len(self.logical_layer_ids)
        assert len(self.logical_layer_ids) == len(self.compress_ratios)
        assert all(ratio in (0, 4, 128) for ratio in self.compress_ratios)
        assert self.head_dim > self.rope_head_dim > 0 and (self.head_dim - self.rope_head_dim) % 64 == 0
        assert self.indexer_head_dim > 0 and self.sliding_window > 0
        assert 0 <= self.tp_rank < self.tp_world_size

    def create_compressed_config(self, compress_ratio: int) -> CompressedAttentionConfig:
        """按模型层组合创建一种 FP8/E8M0 压缩历史配置，供 State 创建和 backend 使用。"""
        return CompressedAttentionConfig(
            logical_layer_groups=tuple(
                (layer,)
                for layer, ratio in zip(self.logical_layer_ids, self.compress_ratios)
                if ratio == compress_ratio
            ),
            compress_ratio=compress_ratio,
            kv_dim=self.head_dim,
            rope_dim=self.rope_head_dim,
            block_token_size=self.compressed_kv_token_alignment,
            indexer_dim=self.indexer_head_dim if compress_ratio == 4 else 0,
            tp_rank=self.tp_rank,
            tp_world_size=self.tp_world_size,
        )


@dataclass(frozen=True)
class NVFP4DSV4AttentionConfig(DSV4AttentionConfig):
    """DeepSeek V4 NVFP4 注意力配置，固定 512 维共享 KV（448 维 block16 NVFP4 + 64 维 BF16 RoPE）。"""

    def __post_init__(self) -> None:
        if (self.head_dim, self.rope_head_dim) != (512, 64):
            raise ValueError("V4 NVFP4 requires 512 KV channels including 64 RoPE channels")
        super().__post_init__()

    def create_compressed_config(self, compress_ratio: int) -> NVFP4CompressedAttentionConfig:
        """按模型层组合创建一种 NVFP4 压缩历史配置，供 State 创建和 backend 使用。"""
        return NVFP4CompressedAttentionConfig(
            logical_layer_groups=tuple(
                (layer,)
                for layer, ratio in zip(self.logical_layer_ids, self.compress_ratios)
                if ratio == compress_ratio
            ),
            compress_ratio=compress_ratio,
            kv_dim=self.head_dim,
            rope_dim=self.rope_head_dim,
            block_token_size=self.compressed_kv_token_alignment,
            indexer_dim=self.indexer_head_dim if compress_ratio == 4 else 0,
            tp_rank=self.tp_rank,
            tp_world_size=self.tp_world_size,
        )


def attention_query_heads(local_heads: int, kv_type: str) -> int:
    """返回当前 CxSWA 实现要求的 query 头数（FlashMLA 补齐 64，NVFP4 用实际头数）。"""
    if kv_type == "nvfp4kv":
        return local_heads
    if kv_type in ("None", "fp8kv_dsa"):
        return ((local_heads + 63) // 64) * 64
    raise ValueError(f"unsupported V4 KV encoding: {kv_type}")


def create_swa_config(
    model_config: dict[str, object],
    model_logical_layer_ids: tuple[int, ...],
    tp_rank: int = 0,
    tp_world_size: int = 1,
    kv_type: str = "fp8kv_dsa",
) -> FP8E8M0SlidingWindowConfig | NVFP4SlidingWindowConfig:
    if kv_type == "nvfp4kv":
        config_class = NVFP4SlidingWindowConfig
    elif kv_type in ("None", "fp8kv_dsa"):
        config_class = FP8E8M0SlidingWindowConfig
    else:
        raise ValueError(f"unsupported V4 KV encoding: {kv_type}")
    return config_class(
        logical_layer_ids=model_logical_layer_ids,
        window_size=model_config["sliding_window"],
        kv_dim=model_config["head_dim"],
        rope_dim=model_config["qk_rope_head_dim"],
        tp_rank=tp_rank,
        tp_world_size=tp_world_size,
    )


def create_attention_config(
    model_config: dict[str, object],
    model_logical_layer_ids: tuple[int, ...],
    tp_rank: int = 0,
    tp_world_size: int = 1,
    kv_type: str = "fp8kv_dsa",
) -> DSV4AttentionConfig:
    if kv_type == "nvfp4kv":
        config_class = NVFP4DSV4AttentionConfig
    elif kv_type in ("None", "fp8kv_dsa"):
        config_class = DSV4AttentionConfig
    else:
        raise ValueError(f"unsupported V4 KV encoding: {kv_type}")
    ratios = model_config["compress_ratios"]
    return config_class(
        logical_layer_ids=model_logical_layer_ids,
        compress_ratios=tuple(ratios[layer] if layer < len(ratios) else 0 for layer in model_logical_layer_ids),
        head_dim=model_config["head_dim"],
        rope_head_dim=model_config["qk_rope_head_dim"],
        indexer_head_dim=model_config["index_head_dim"],
        sliding_window=model_config["sliding_window"],
        tp_rank=tp_rank,
        tp_world_size=tp_world_size,
    )


def select_rope_params(config: dict, compress: bool) -> dict:
    if not compress:
        return {"rope_theta": config["rope_theta"]}

    theta = config["compress_rope_theta"]
    scaling = config.get("rope_scaling") or {}
    rope_type = scaling.get("rope_type") or scaling.get("type")
    if rope_type != "yarn" or scaling.get("original_max_position_embeddings", 0) <= 0:
        return {"rope_theta": theta}

    # Compression uses YaRN frequencies at unit amplitude over the full RoPE slice.
    return {
        "max_position_embeddings": config["max_position_embeddings"],
        "rope_parameters": dict(scaling, rope_theta=theta, attention_factor=1.0, partial_rotary_factor=1.0),
    }
