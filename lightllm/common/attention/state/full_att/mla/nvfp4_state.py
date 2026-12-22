"""Replicated NVFP4 MLA latent with a full-precision RoPE suffix."""

from dataclasses import dataclass

import torch

from ...utils import dtype_name
from .mla_state import MLAConfig, MLAFullAttentionState


@dataclass(frozen=True)
class NVFP4MLAConfig(MLAConfig):
    # 逻辑 latent 末尾保留原始计算精度的 RoPE 元素数，写入与读取共用。
    rope_dim: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        assert 0 < self.rope_dim < self.latent_dim and self.rope_dim % 16 == 0
        assert (self.latent_dim - self.rope_dim) % 32 == 0
        assert self.latent_dtype in (torch.bfloat16, torch.float16)


class NVFP4MLAState(MLAFullAttentionState):
    # 与普通 MLA 共享复制、迁移和分配，读写按编码后的字节行进行。
    config: NVFP4MLAConfig

    def get_state_type(self) -> str:
        return "mla_nvfp4_block16_rope_" + dtype_name(dtype=self.config.latent_dtype)

    def write_full_att_kv(self, logical_layer_id: int, token_indices: torch.Tensor, kv: torch.Tensor) -> None:
        from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4_mla import quantize_nvfp4_mla

        assert kv.dtype == self.config.latent_dtype, "MLA KV writes must match the configured computation dtype"
        quantize_nvfp4_mla(
            kv=kv,
            token_indices=token_indices,
            out=self.get_layer_view(logical_layer_id=logical_layer_id),
            rope_dim=self.config.rope_dim,
        )

    def _storage_layout(self) -> tuple[int, torch.dtype]:
        config = self.config
        packed = (config.latent_dim - config.rope_dim) // 16 * 9
        return packed + config.rope_dim * config.latent_dtype.itemsize, torch.uint8
