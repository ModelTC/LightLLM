"""GQA with block-16 E2M1 KV and dynamic E4M3 scales."""

from dataclasses import dataclass

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo

from ..gqa_noquant import GQAAttConfig


@dataclass(unsafe_hash=True)
class NVFP4AttConfig(GQAAttConfig):
    """Static GQA configuration for an NVFP4 cache with unquantized queries."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dtype not in (torch.float16, torch.bfloat16) or self.head_dim not in (16, 32, 64, 128, 256):
            raise ValueError("NVFP4 GQA requires FP16/BF16 and head_dim 16, 32, 64, 128 or 256")
        if self.has_alibi or self.has_sinks or self.bidirectional_image_spans:
            raise ValueError("NVFP4 GQA does not support ALiBi, sinks or bidirectional image spans")
        if not self.has_default_scale:
            raise ValueError("NVFP4 GQA requires the default attention scale")


class NVFP4DeviceBackend:
    """Require E4M3 CUDA conversion before registering any NVFP4 backend."""

    def __init__(self, role: str, microbatch_index: int, att_config: NVFP4AttConfig, build_info: AttentionBuildInfo):
        if (
            torch.version.hip is not None
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() < (8, 9)
        ):
            raise NotImplementedError("NVFP4 GQA requires an NVIDIA GPU with compute capability 8.9 or newer")
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
