"""稠密 MLA State 的独立创建入口，按配置类型分发普通精度或 NVFP4 实现。"""

from __future__ import annotations

from lightllm.platform import DeviceLike

from .mla_state import MLAConfig, MLAFullAttentionState
from .nvfp4_state import NVFP4MLAConfig, NVFP4MLAState


def create_mla_state(
    config: MLAConfig | NVFP4MLAConfig,
    page_size: int = 1,
    device: DeviceLike | None = None,
) -> MLAFullAttentionState | NVFP4MLAState:
    """按配置类型创建不含 indexer 字段的稠密 MLA State。

    Args:
        config: 稠密 MLA 布局配置（``MLAConfig`` 或 ``NVFP4MLAConfig``）。
        page_size: 逻辑页 token 数，决定 HOLD 页大小。
        device: 目标分配设备（初始化阶段可传 ``"meta"``，默认为当前激活硬件平台活动设备）。

    Returns:
        对应编码的独立 ``FullAttentionState`` 实例（尚未分配显存存储）。
    """
    if isinstance(config, NVFP4MLAConfig):
        return NVFP4MLAState(layout_config=config, page_size=page_size, device=device)
    assert type(config) is MLAConfig, "normal MLA creation requires MLAConfig or NVFP4MLAConfig"
    return MLAFullAttentionState(layout_config=config, page_size=page_size, device=device)
