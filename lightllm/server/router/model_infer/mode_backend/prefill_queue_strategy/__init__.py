import os
from typing import TYPE_CHECKING

from .base import PrefillQueueStrategy
from .strategies import (
    AdaptiveHRRNPrefillStrategy,
    AdaptiveSLASRPTPrefillStrategy,
    CacheSRPTPrefillStrategy,
    FCFSStrategy,
    HRRNPrefillStrategy,
    HRRNResumePrefillStrategy,
    PromoteShortestPrefillStrategy,
    SLASRPTPrefillStrategy,
)

if TYPE_CHECKING:
    from ..base_backend import ModeBackend


# 注册新的策略时，同步更新 CLI 和 StartArgs 的可选值。
PREFILL_QUEUE_STRATEGIES = {
    "default": FCFSStrategy,
    "promote_shortest": PromoteShortestPrefillStrategy,
    "hrrn": HRRNPrefillStrategy,
    "hrrn_resume": HRRNResumePrefillStrategy,
    "adaptive_hrrn": AdaptiveHRRNPrefillStrategy,
}

# Opt-in env-activatable strategies (LIGHTLLM_PREFILL_QUEUE_STRATEGY=sla_srpt | adaptive_sla_srpt | cache_srpt).
ENV_PREFILL_QUEUE_STRATEGIES = {
    **PREFILL_QUEUE_STRATEGIES,
    "sla_srpt": SLASRPTPrefillStrategy,
    "adaptive_sla_srpt": AdaptiveSLASRPTPrefillStrategy,
    "cache_srpt": CacheSRPTPrefillStrategy,
}


def create_prefill_queue_strategy(backend: "ModeBackend") -> PrefillQueueStrategy:
    env_override = os.getenv("LIGHTLLM_PREFILL_QUEUE_STRATEGY", "").strip()
    name = env_override if env_override else backend.args.prefill_queue_strategy
    if name not in ENV_PREFILL_QUEUE_STRATEGIES:
        raise ValueError(
            f"Unknown prefill queue strategy {name!r}; choose from {', '.join(ENV_PREFILL_QUEUE_STRATEGIES)}"
        )
    return ENV_PREFILL_QUEUE_STRATEGIES[name](backend)


__all__ = [
    "PrefillQueueStrategy",
    "PREFILL_QUEUE_STRATEGIES",
    "ENV_PREFILL_QUEUE_STRATEGIES",
    "create_prefill_queue_strategy",
]
