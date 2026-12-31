from dataclasses import dataclass

import torch

from .. import require_positive


@dataclass(frozen=True)
class MLAPrefillAttConfig:
    """MLA prefill 的静态配置。query 和 key 先展开，不走吸收后的低秩形式。

    头数按本 rank 计。prefill 和 decode 看到同一层的不同投影，所以各有一份 AttConfig。
    """

    # 本 rank 的 query 头数。key、value 与 query 头数相同。
    num_heads: int
    # query、key 里不做旋转的通道数。
    qk_nope_head_dim: int
    # query、key 里做旋转的通道数。
    qk_rope_head_dim: int
    # value 和输出的通道数。
    v_head_dim: int
    # softmax 的缩放系数。
    softmax_scale: float
    # 这一路 attention 的计算 dtype。
    dtype: torch.dtype
    # 为真时，每条 query 只能看到自己位置及之前的 key。
    # 为假时，一个请求的 query 能看到自己的全部 key，block draft 模型在块内就是这样。
    causal: bool = True

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")


@dataclass(frozen=True)
class MLAPrefillAttInputs:
    """一次 MLA prefill 的投影。按请求顺序排列，包含已经缓存的前缀。"""

    # query，形状 [query_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim]。
    q: torch.Tensor
    # 不做旋转的 key，形状 [kv_tokens, num_heads, qk_nope_head_dim]。
    k_nope: torch.Tensor
    # 各头共用的旋转 key，形状 [kv_tokens, 1, qk_rope_head_dim]。
    k_rope: torch.Tensor
    # value，形状 [kv_tokens, num_heads, v_head_dim]。
    v: torch.Tensor


@dataclass(frozen=True)
class MLADecodeAttConfig:
    """MLA decode 的静态配置。attention 读压缩后的 latent cache。

    头数按本 rank 计。吸收后的 query 与每一行 cache 对齐：前面是 latent 通道，后面是旋转通道。
    """

    # 本 rank 的 query 头数。
    num_heads: int
    # 吸收后 query 和 cache 行里的 latent 通道数。
    kv_lora_rank: int
    # 吸收后 query 和 cache 行里的旋转通道数。
    qk_rope_head_dim: int
    # softmax 的缩放系数。
    softmax_scale: float
    # 这一路 attention 的计算 dtype。
    dtype: torch.dtype
    # 投机解码一个请求有多行 query 时是否因果，行数见 AttentionBuildInfo.max_decode_rows_per_request。
    # 为假时，这些行能看到该请求的全部 key，block draft 模型就是这样。
    causal: bool = True

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "kv_lora_rank", "qk_rope_head_dim")


@dataclass(frozen=True)
class MLADecodeAttInputs:
    """吸收后的 query 行，拆成 latent 和旋转两部分。cache 归调用方所有，包含每个请求的当前 token。"""

    # latent query，形状 [rows, num_heads, kv_lora_rank]。
    q_nope: torch.Tensor
    # 旋转 query，形状 [rows, num_heads, qk_rope_head_dim]。
    q_rope: torch.Tensor
    # 借来的 cache，形状 [physical_slots, 1, kv_lora_rank + qk_rope_head_dim]。
    # NVFP4 时最后一维以字节计，依次为打包 latent、每 16 个元素的 scale 和原精度 RoPE。
    # 每行前面的 latent 同时作为 K 和 V。
    kv_cache: torch.Tensor


@dataclass(frozen=True)
class NVFP4MLAAttConfig:
    """NVFP4 稠密 MLA 的独立静态配置，prefill 与 decode 均使用吸收后的 query 读 block16 NVFP4 缓存。"""

    # 本 rank 的 query 头数。
    num_heads: int
    # 吸收后 query 和 cache 行里的 latent 通道数，须为 32 的倍数。
    kv_lora_rank: int
    # 吸收后 query 和 cache 行里的旋转通道数，须为 16 的倍数。
    qk_rope_head_dim: int
    # softmax 的缩放系数。
    softmax_scale: float
    # 这一路 attention 的计算 dtype，仅支持 FP16 / BF16。
    dtype: torch.dtype
    # 为真时启用因果掩码；prefill 支持非因果块掩码，decode 仅支持因果模式。
    causal: bool = True

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "kv_lora_rank", "qk_rope_head_dim")
        if self.kv_lora_rank % 32 or self.qk_rope_head_dim % 16 or self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("NVFP4 MLA requires aligned latent and RoPE dimensions and FP16 or BF16 computation")


@dataclass(frozen=True)
class NVFP4MLAPrefillAttInputs:
    """NVFP4 稠密 MLA prefill 独立输入：吸收后的 query、打包历史缓存及本步未量化的当前块 KV。"""

    # latent query，形状 [rows, num_heads, kv_lora_rank]。
    q_nope: torch.Tensor
    # 旋转 query，形状 [rows, num_heads, qk_rope_head_dim]。
    q_rope: torch.Tensor
    # 历史打包缓存，形状 [physical_slots, 1, packed_row_bytes]，dtype=uint8。
    kv_cache: torch.Tensor
    # 本步按查询顺序排列的原精度 latent 与 RoPE，形状 [rows, 1, kv_lora_rank + qk_rope_head_dim]，供预填充直接读取。
    current_kv: torch.Tensor
