from dataclasses import dataclass
from typing import Any, Protocol

import torch


class RmsNorm(Protocol):
    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ...


class GatedRmsNorm(Protocol):
    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        eps: float,
        z: torch.Tensor,
        out: torch.Tensor | None = None,
        group_size: int | None = None,
        norm_before_gate: bool = True,
        run_config: dict[str, Any] | None = None,
        gate_type: str = "silu",
        round_before_gate: bool = False,
    ) -> torch.Tensor:
        ...


class LayerNorm(Protocol):
    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        ...


class QkRmsNorm(Protocol):
    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        ...


class FusedQkRmsNorm(Protocol):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        eps: float = 1e-6,
        fp32_multiply: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ...


@dataclass(frozen=True)
class NormOps:
    # 标准 RMSNorm 前向算子，输入/输出最后一维为归一化维度，支持可选预分配 out
    rms_norm: RmsNorm
    # 带门控分支 z 的分组 RMSNorm 前向算子，用于 GDN/混合注意力层，支持 silu/sigmoid 门控
    gated_rms_norm: GatedRmsNorm
    # 标准 LayerNorm 前向算子，对输入最后一维按 weight/bias 与 eps 归一化
    layer_norm: LayerNorm
    # 注意力 Q/K 头的单张量 RMSNorm 前向算子
    qk_rms_norm: QkRmsNorm
    # 融合计算 Q 与 K 两个张量 RMSNorm 的前向算子，返回归一化后的 (q, k)
    fused_qk_rms_norm: FusedQkRmsNorm
