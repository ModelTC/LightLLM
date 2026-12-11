"""NVFP4 packed MLA for a 512-channel NoPE latent and a separate FP8 indexer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch

from .quantized_packed_mla_state import QuantizedPackedMLAConfig, QuantizedPackedMLAState


@dataclass(frozen=True)
class NVFP4PackedMLAConfig(QuantizedPackedMLAConfig):
    # Two E2M1 values per byte and one E4M3 scale per 16 channels.
    KV_BYTES: ClassVar[int] = 512 // 2 + 512 // 16


class NVFP4PackedMLAState(QuantizedPackedMLAState):
    def get_state_type(self) -> str:
        return "mla_packed_nvfp4"

    def write_full_att_kv(
        self,
        logical_layer_id: int,
        token_indices: torch.Tensor,
        kv: torch.Tensor,
    ) -> None:
        from .nvfp4_packed_mla_write import write_nvfp4_packed_kv

        write_nvfp4_packed_kv(kv, token_indices, self.get_layer_view(logical_layer_id).kv)
