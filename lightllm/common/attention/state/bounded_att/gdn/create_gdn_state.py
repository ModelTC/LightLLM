"""GDN State 的统一创建入口。"""

from __future__ import annotations

from lightllm.platform import DeviceLike

from ..conv_ssm_types import ConvSSMStateConfig
from .gdn_state import GDNState


def create_gdn_state(
    config: ConvSSMStateConfig,
    request_capacity: int,
    mtp_step: int = 0,
    device: DeviceLike | None = None,
    ssm_state_mode: str = "native",
    ssm_replay_config: dict | None = None,
    gate_lower_bound: float = -5.0,
) -> GDNState:
    """创建 GDN 请求运行态。replay 模式使用独立的 ReplayGDNState。"""
    if ssm_state_mode == "replay":
        from .replay_gdn_state import ReplayGDNState

        return ReplayGDNState(
            config=config,
            request_capacity=request_capacity,
            mtp_step=mtp_step,
            device=device,
            ssm_replay_config=ssm_replay_config,
            gate_lower_bound=gate_lower_bound,
        )
    if ssm_state_mode != "native":
        raise ValueError(f"unknown GDN state mode: {ssm_state_mode}")
    return GDNState(
        config=config,
        request_capacity=request_capacity,
        mtp_step=mtp_step,
        device=device,
    )
