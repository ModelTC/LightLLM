"""序列压缩 attention 历史 KV 的独立创建入口。"""

from __future__ import annotations

from lightllm.platform import DeviceLike

from .compressed_att_state import CompressedAttentionConfig, CompressedAttentionState
from .nvfp4_compressed_att_state import NVFP4CompressedAttentionConfig, NVFP4CompressedAttentionState


def create_compressed_att_state(
    config: CompressedAttentionConfig | NVFP4CompressedAttentionConfig,
    page_size: int = 256,
    device: DeviceLike | None = None,
) -> CompressedAttentionState | NVFP4CompressedAttentionState:
    """按配置类型创建序列压缩历史 KV State；不分配存储，也不创建 SWA/compressor 运行态。"""
    if isinstance(config, CompressedAttentionConfig):
        return CompressedAttentionState(layout_config=config, page_size=page_size, device=device)
    if isinstance(config, NVFP4CompressedAttentionConfig):
        return NVFP4CompressedAttentionState(layout_config=config, page_size=page_size, device=device)
    raise TypeError(f"unsupported compressed attention config: {type(config).__name__}")
