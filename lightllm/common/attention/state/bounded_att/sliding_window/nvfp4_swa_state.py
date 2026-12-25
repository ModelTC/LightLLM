"""NVFP4 编码的 packed 滑动窗口状态，末尾 RoPE 保留 BF16 精度。"""

from dataclasses import dataclass, field
from .packed_swa_state import PackedSlidingWindowConfig, PackedSlidingWindowState


@dataclass(frozen=True)
class NVFP4SlidingWindowConfig(PackedSlidingWindowConfig):
    # 本状态固定使用的非 RoPE 编码格式。
    kv_format: str = field(default="nvfp4_block16", init=False)


class NVFP4SlidingWindowState(PackedSlidingWindowState):
    pass
