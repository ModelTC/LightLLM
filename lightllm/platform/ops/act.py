from dataclasses import dataclass
from typing import Protocol

import torch


class SiluAndMul(Protocol):
    def __call__(self, input: torch.Tensor, output: torch.Tensor) -> None:
        ...


@dataclass(frozen=True)
class ActOps:
    # 融合 SiLU 与逐元素乘法算子，输入 shape=[num_tokens, 2*inter_dim]，输出 shape=[num_tokens, inter_dim]
    silu_and_mul: SiluAndMul
