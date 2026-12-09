"""Opt-in cluster-wide Decode node load balancers backed by shared PD node statistics."""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from lightllm.server.pd_io_struct import PD_Client_Obj

VALID_DECODE_BALANCER_MODES = ("", "importance", "dualpath", "least_reqs")


@dataclass(slots=True)
class DualPathDecodeConfig:
    """Configuration for multi-worker Decode node load balancing."""

    mode: str = "dualpath"
    kv_high_watermark: float = 0.90
    short_kv_safe_watermark: float = 0.88
    default_node_kv_capacity: int = 16_000_000
    initial_kv_mean: float = 32_768.0
    kv_mean_ema_alpha: float = 0.005
    long_req_bs_slack_min: int = 4
    long_req_bs_slack_ratio: float = 0.15
    short_req_bs_slack: int = 2


class DualPathDecodeBalancer:
    """Multi-D Decode node balancer using shared active request and KV token counts.

    Reads ``node.dispatched_req_num`` and ``node.dispatched_prompt_chars`` (storing
    active decode request count and active decode KV token load for D-nodes) populated
    from the shared ``pd_node_stats`` service across all PD master HTTP workers, and
    combines that with worker-reported ``total_token_usage_rate`` as a KV headroom floor.

    Modes:
      - ``dualpath``: 2D anti-correlation balancing (long prompts -> lowest KV within
        bounded concurrency slack; short prompts -> lowest concurrency and highest KV
        within safe KV watermark).
      - ``least_reqs``: routes to the healthy decode node with fewest active requests,
        tie-broken by lowest KV load.
    """

    def __init__(self, config: Optional[DualPathDecodeConfig] = None) -> None:
        self.config = config or DualPathDecodeConfig()
        if self.config.mode not in ("dualpath", "least_reqs"):
            raise ValueError(f"Unsupported decode balancer mode: {self.config.mode!r}")
        self.running_kv_mean: float = self.config.initial_kv_mean

    def _estimate_node_kv_capacity(self, node: PD_Client_Obj) -> float:
        start_args = getattr(node, "start_args", None)
        max_toks = None
        dp = 1
        nnodes = 1
        if isinstance(start_args, dict):
            max_toks = start_args.get("max_total_token_num")
            dp = int(start_args.get("dp", 1) or 1)
            nnodes = int(start_args.get("nnodes", 1) or 1)
        elif start_args is not None:
            max_toks = getattr(start_args, "max_total_token_num", None)
            dp = int(getattr(start_args, "dp", 1) or 1)
            nnodes = int(getattr(start_args, "nnodes", 1) or 1)
        if max_toks is not None and max_toks > 0:
            dp_in_node = max(1, max(1, dp) // max(1, nnodes))
            return float(max_toks * dp_in_node)
        return float(self.config.default_node_kv_capacity)

    def select_decode_node(self, decode_nodes: List[PD_Client_Obj], req_kv_tokens: int) -> PD_Client_Obj:
        cfg = self.config
        req_kv = max(1, int(req_kv_tokens))
        threshold = self.running_kv_mean
        self.running_kv_mean = (1.0 - cfg.kv_mean_ema_alpha) * self.running_kv_mean + cfg.kv_mean_ema_alpha * req_kv

        if len(decode_nodes) == 1:
            return decode_nodes[0]

        node_stats: List[Tuple[PD_Client_Obj, int, float, float, float]] = []
        for node in decode_nodes:
            req_count = max(0, int(getattr(node, "dispatched_req_num", 0) or 0))
            active_kv = max(0, int(getattr(node, "dispatched_prompt_chars", 0) or 0))
            usage_rate = float(getattr(node.run_status, "total_token_usage_rate", 0.0) or 0.0)
            if not math.isfinite(usage_rate) or usage_rate < 0.0:
                usage_rate = 0.0
            kv_cap = self._estimate_node_kv_capacity(node)
            # Combine shared active dispatch tracking with worker-reported usage_rate
            # so residual KV / multi-master pressure is always respected.
            kv_load = max(float(active_kv), usage_rate * kv_cap)
            node_stats.append((node, req_count, kv_load, kv_cap, usage_rate))

        # Prefer nodes below the high KV watermark to avoid KV exhaustion / re-prefill.
        healthy = [item for item in node_stats if item[4] < cfg.kv_high_watermark]
        pool = healthy if healthy else node_stats

        min_reqs = min(item[1] for item in pool)
        if cfg.mode == "least_reqs":
            candidates = [item for item in pool if item[1] == min_reqs]
            best_key = min(item[2] for item in candidates)
            tied = [item[0] for item in candidates if item[2] == best_key]
            return random.choice(tied)

        if req_kv >= threshold:
            # Long request: route to node with smallest total KV (within bounded BS slack).
            slack = max(cfg.long_req_bs_slack_min, int(cfg.long_req_bs_slack_ratio * max(min_reqs, 1)))
            candidates = [item for item in pool if item[1] <= min_reqs + slack] or pool
            best_key = min((item[2], item[1]) for item in candidates)
            tied = [item[0] for item in candidates if (item[2], item[1]) == best_key]
            return random.choice(tied)

        # Short request (DualPath anti-correlation): route to low-concurrency node with
        # HIGHEST total KV (within safe KV headroom), equalizing GEMM BS while keeping
        # low-KV nodes available for upcoming long prompts.
        candidates = [
            item
            for item in pool
            if item[1] <= min_reqs + cfg.short_req_bs_slack
            and (item[2] + req_kv) < cfg.short_kv_safe_watermark * item[3]
        ]
        if not candidates:
            candidates = [item for item in pool if item[1] == min_reqs] or pool
        best_key = min((item[1], -item[2]) for item in candidates)
        tied = [item[0] for item in candidates if (item[1], -item[2]) == best_key]
        return random.choice(tied)


def build_decode_balancer_from_env() -> Optional[DualPathDecodeBalancer]:
    """Build opt-in Decode node balancer from ``LIGHTLLM_PD_DECODE_BALANCER``."""
    raw = os.getenv("LIGHTLLM_PD_DECODE_BALANCER", "").strip().lower()
    if raw in ("", "importance"):
        return None
    if raw not in ("dualpath", "least_reqs"):
        raise ValueError(
            f"Invalid LIGHTLLM_PD_DECODE_BALANCER={raw!r}; expected one of: importance, dualpath, least_reqs"
        )
    return DualPathDecodeBalancer(DualPathDecodeConfig(mode=raw))
