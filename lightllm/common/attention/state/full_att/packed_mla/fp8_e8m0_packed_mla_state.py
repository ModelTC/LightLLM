"""FP8/E8M0 packed MLA：448 维 FP8、64 维 BF16，并在同一行保存 indexer。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch

from .quantized_packed_mla_state import QuantizedPackedMLAConfig, QuantizedPackedMLAState


@dataclass(frozen=True)
class FP8E8M0PackedMLAConfig(QuantizedPackedMLAConfig):
    # 448 FP8 values, 64 BF16 values, 7 E8M0 scales and one alignment byte.
    KV_BYTES: ClassVar[int] = 584


class FP8E8M0PackedMLAState(QuantizedPackedMLAState):
    def get_state_type(self) -> str:
        """返回固定算法、量化分组与 scale 编码标记，用于 main/draft 的规范成员名。"""
        return "mla_packed_fp8_group64_e8m0"

    def write_full_att_kv(
        self,
        logical_layer_id: int,
        token_indices: torch.Tensor,
        kv: torch.Tensor,
    ) -> None:
        """使用固定 group64/E8M0 算子量化并写入 KV，保留 indexer 和行尾 padding。"""
        from lightllm.common.attention.state.full_att.packed_mla.fp8_e8m0_packed_mla_write import (
            write_fp8_e8m0_packed_kv,
        )

        assert token_indices.is_cuda, "token indices must reside on CUDA"
        if token_indices.numel() == 0:
            return
        write_fp8_e8m0_packed_kv(
            kv=kv,
            token_indices=token_indices,
            packed_kv=self.get_layer_view(logical_layer_id=logical_layer_id).kv,
        )
