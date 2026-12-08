"""Gated DeltaNet（GDN）线性注意力：先做因果 depthwise conv，再走 gated delta rule。

和 softmax attention 不同，GDN 不为每个请求保存 KV cache，而是保存循环状态：conv state 记下最近几次
conv 输入，每个 value 头有一块 SSM 状态矩阵。backend 原地读写这些状态；状态归调用方所有，调用方传入
每一层的视图。因此每步每层的 forward 只能跑一次。
"""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class GDNAttConfig:
    """一份 GDN attention 的静态配置，按本 rank 计。

    NativeGDNAttConfig 与 ReplayGDNAttConfig 是注册表按 SSM 布局选择的两个子类。
    """

    # 本 rank 的 query、key 头数。
    num_k_heads: int
    # 本 rank 的 value 头数，必须是 num_k_heads 的整数倍。
    num_v_heads: int
    # 每个 query、key 头的维度。
    k_head_dim: int
    # 每个 value 头的维度。
    v_head_dim: int
    # 因果 depthwise conv 的核宽。
    conv_kernel_size: int
    # conv 的激活函数名，silu 或 swish。
    activation: str
    # 这一路 attention 的计算 dtype。
    dtype: torch.dtype
    # 投机解码预留的深度。conv state 在核宽之外再留这么多列；0 表示不预留。
    state_draft_capacity: int = 0

    def __post_init__(self) -> None:
        assert self.num_k_heads > 0
        assert self.num_v_heads > 0
        assert self.k_head_dim > 0
        assert self.v_head_dim > 0
        assert self.conv_kernel_size > 0
        if self.num_v_heads % self.num_k_heads:
            raise ValueError("num_v_heads must be a multiple of num_k_heads")
        if self.state_draft_capacity < 0:
            raise ValueError("state_draft_capacity must be >= 0")


@dataclass(frozen=True)
class NativeGDNAttConfig(GDNAttConfig):
    """使用 native SSM 状态的 GDN。每个请求有 state_draft_capacity + 1 个槽。"""


@dataclass(frozen=True)
class ReplayGDNAttConfig(GDNAttConfig):
    """使用 SSM replay 状态的 GDN。每个请求一个 SSM 槽。decode 把历史追加到 replay_state。"""


@dataclass(frozen=True)
class GDNAttInputs:
    """一次 GDN attention 调用的张量。prefill 按 token 排，decode 按行排。"""

    # conv 之前的 q、k、v 拼接，形状 [tokens, 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim]。
    mixed_qkv: torch.Tensor
    # 原始 alpha 门，形状 [tokens, num_v_heads]。
    a: torch.Tensor
    # 原始 beta 门，形状 [tokens, num_v_heads]。
    b: torch.Tensor
    # 输出门，形状 [tokens, num_v_heads, v_head_dim]。decode kernel 会读它。
    z: torch.Tensor
    # depthwise conv 的权重。
    conv_weight: torch.Tensor
    # depthwise conv 的偏置；这一层没有偏置时为空。
    conv_bias: Optional[torch.Tensor]
    # gated delta rule 的 A 参数，以 log 存储。
    A_log: torch.Tensor
    # 门控的 dt 偏置。
    dt_bias: torch.Tensor
    # 按请求槽索引的 conv 状态视图。forward 原地更新。
    conv_states: torch.Tensor
    # 按请求槽索引的 SSM 状态视图。forward 原地更新。replay decode 不使用它。
    ssm_states: Optional[torch.Tensor] = None
    # SSM replay decode 用来读取并追加历史，代替 ssm_states。
    replay_state: Optional[object] = None
    # 上述状态存储中的模型层编号。
    logical_layer_id: Optional[int] = None


@dataclass(frozen=True)
class GDNPrefillMetadata:
    """打包后的 prefill。请求 i 的 token 从 cu_seqlens[i] 开始。native 和 replay 共用这一份字段。"""

    # 请求 i 的 conv 状态槽，取请求编号。
    conv_idx: torch.Tensor
    # 请求 i 的 SSM 状态槽。native 按投机行数展开后取第一槽；replay 每个请求一个槽。
    ssm_idx: torch.Tensor
    # 各请求 query token 的 int32 累积起点。
    cu_seqlens: torch.Tensor
    # 请求 i 是否带着更早的 token。为真时 conv 从已有状态接着算。
    has_initial_state: torch.Tensor
