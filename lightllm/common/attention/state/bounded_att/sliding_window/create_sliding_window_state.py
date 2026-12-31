"""按配置类型创建对应的滑动窗口 State。"""

from __future__ import annotations

from lightllm.platform import DeviceLike

from .fp8_e8m0_swa_state import FP8E8M0SlidingWindowConfig, FP8E8M0SlidingWindowState
from .nvfp4_swa_state import NVFP4SlidingWindowConfig, NVFP4SlidingWindowState


def create_sliding_window_state(
    config: FP8E8M0SlidingWindowConfig | NVFP4SlidingWindowConfig,
    request_capacity: int,
    mtp_step: int = 0,
    device: DeviceLike | None = None,
) -> FP8E8M0SlidingWindowState | NVFP4SlidingWindowState:
    if isinstance(config, FP8E8M0SlidingWindowConfig):
        return FP8E8M0SlidingWindowState(
            config=config, request_capacity=request_capacity, mtp_step=mtp_step, device=device
        )
    if isinstance(config, NVFP4SlidingWindowConfig):
        return NVFP4SlidingWindowState(
            config=config, request_capacity=request_capacity, mtp_step=mtp_step, device=device
        )
    raise TypeError(f"unsupported sliding window config: {type(config).__name__}")
