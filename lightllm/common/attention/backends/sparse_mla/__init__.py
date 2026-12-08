"""稀疏 MLA。在 latent cache 上做吸收后的 MLA，每条 query 只读 indexer 选出的 top-k 个槽。

选出槽的 indexer 属于模型，这一族只接收已经解析好的下标。
ks、ke、lengths 和 ragged slot map 写在每步稀疏 metadata 上，DeepSeek V3.2 的 indexer 读它们。
GLM-5 自己的 nsa_metadata 仍放在 InferStateInfo 上。
"""

from dataclasses import dataclass
from typing import Optional

import torch

from .. import require_positive

# 支持的 KV cache 格式。
KV_CACHE_FORMATS = ("bf16", "fp8_ds_mla", "fp8_group64_e8m0")


@dataclass(frozen=True)
class SparseMLAAttConfig:
    """稀疏 MLA 的静态配置。attention 读压缩后的 latent cache。头数按本 rank 计。"""

    # 本 rank 的 query 头数。
    num_heads: int
    # cache 行和吸收后 query 里的 latent 通道数。latent 同时作为 value。
    kv_lora_rank: int
    # 旋转通道数。NoPE 模型（GLM-5）为 0。
    qk_rope_head_dim: int
    # softmax 的缩放系数。
    softmax_scale: float
    # 这一路 attention 的计算 dtype。
    dtype: torch.dtype
    # cache 格式。"bf16" 每个槽一行 [kv_lora_rank + qk_rope_head_dim]。
    # "fp8_ds_mla" 是 DeepSeek V3.2 的打包 FP8，每 128 通道一个 fp32 scale，旋转部分是 bf16。
    # "fp8_group64_e8m0" 是 GLM-5 的打包 NoPE，每 64 通道一个 E8M0 scale，后面跟着 indexer 字段。
    kv_cache_format: str = "bf16"
    # indexer 最多选出的 cache 槽数。实现不需要时为空。
    topk: Optional[int] = None
    # indexer 打分时每池的 key 数。选出 top-k 宽度内的整池，再加上最新的不满一池。
    kpool: int = 1
    # 为真时，每条 query 只看自己选中且位置上可见的 key。
    # 为假时，能看到自己全部被选中的 key。GLM-5 的 indexer 已经把它们限制在可见 key 里。
    causal: bool = True

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "kv_lora_rank", "kpool")
        if self.topk is not None:
            require_positive(self, "topk")
        if self.qk_rope_head_dim < 0:
            raise ValueError(f"qk_rope_head_dim must be >= 0, got {self.qk_rope_head_dim}")
        if self.kv_cache_format not in KV_CACHE_FORMATS:
            raise ValueError(f"kv_cache_format must be one of {KV_CACHE_FORMATS}, got {self.kv_cache_format!r}")


@dataclass(frozen=True)
class SparseMLAPrefillAttInputs:
    """一次稀疏 MLA prefill 的张量。"""

    # query，形状 [query_tokens, num_heads, kv_lora_rank + qk_rope_head_dim]。
    q: torch.Tensor
    # 借来的 latent cache。
    kv_cache: torch.Tensor
    # 物理 cache 槽，形状 [query_tokens, topk]。不用的位置是 -1。
    topk_cache_indices: torch.Tensor
    # "fp8_ds_mla" 用。指向拼接后的请求 key，包含已缓存前缀。不能和 topk_token_positions 互换。
    topk_ragged_indices: Optional[torch.Tensor] = None
    # "fp8_group64_e8m0" 用。相对每个请求的位置。
    topk_token_positions: Optional[torch.Tensor] = None
    # FP8 prefill 这一步新写入的全精度 KV，形状 [new_tokens, 1, kv_lora_rank + qk_rope_head_dim]。
    current_kv: Optional[torch.Tensor] = None
    # 每条 query 所属请求在拼接 key 里的起点。
    q_kv_start_loc: Optional[torch.Tensor] = None
    # FA3 FP8 prefill 预留的工作区。
    fp8_workspace: Optional[dict[str, torch.Tensor]] = None


@dataclass(frozen=True)
class SparseMLADecodeAttInputs:
    """一次稀疏 MLA decode 的张量。"""

    # latent query，形状 [rows, num_heads, kv_lora_rank]。
    q_nope: torch.Tensor
    # 旋转 query，形状 [rows, num_heads, qk_rope_head_dim]。
    q_rope: torch.Tensor
    # 借来的 latent cache。
    kv_cache: torch.Tensor
    # 选中的 cache 槽，形状 [rows, topk]。不用的位置是 -1。
    topk_cache_indices: torch.Tensor
