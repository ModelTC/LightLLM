"""Budget-based adaptive prefill chunking using a quadratic attention + linear compute cost model.

Opt-in via ``--prefill_queue_strategy adaptive_hrrn`` (default remains ``auto`` / ``hrrn``):
- Models the step cost of prefilling ``q`` tokens at cached prefix length ``c`` as:
      cost(q, c) = q * (1 + quad_cost_per_100k * (c + 0.5 * q) / 100_000)
- Given a per-step compute budget (calibrated to a full short-context chunk), solves the
  quadratic inequality for the largest page-aligned ``q`` that fits within both the remaining
  compute budget and the hard token ceiling (respecting SM90 FlashMLA's verified <= 11,520
  safe Q-row ceiling on H200).
- Shrinks long-context continuation chunks (e.g. c=512K -> q~2560) so all DP ranks finish
  synchronized EP steps in matched wall-clock time while packing shorter / high-prefix-hit
  requests into the remaining budget.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

# Verified SM90 FlashMLA sparse prefill hard limit is 11,622 rows on H200;
# 11,520 is the largest 256-token page-aligned multiple safely below that ceiling.
SM90_FLASHMLA_MAX_SAFE_Q_ROWS = 11_520


def _read_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _read_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


@dataclass(slots=True)
class AdaptiveChunkConfig:
    """Parameters for quadratic budget-based adaptive prefill chunking."""

    # Relative quadratic attention/indexer cost per 100K cached prefix tokens.
    # Calibrated for sparse DeepSeek-V4.1 (C2/C4): at 0.10, c=0 -> 1.0x, c=500K -> ~1.5x, c=960K -> ~1.96x.
    quad_cost_per_100k: float = 0.10
    # Optional explicit per-step budget in token-equivalent units; None derives from chunked_prefill_size at c=0.
    step_budget_tokens: Optional[float] = None
    # Minimum chunk size (tokens) when shrinking a long-context request.
    min_chunk_tokens: int = 256
    # Optional hard cap on total prefill Q rows per step (<= 0 disables extra cap beyond batch_max_tokens).
    max_safe_q_rows: int = SM90_FLASHMLA_MAX_SAFE_Q_ROWS

    @classmethod
    def from_env(cls) -> "AdaptiveChunkConfig":
        budget_env = os.getenv("LIGHTLLM_ADAPTIVE_CHUNK_BUDGET_TOKENS")
        step_budget = float(budget_env) if budget_env else None
        return cls(
            quad_cost_per_100k=max(0.0, _read_env_float("LIGHTLLM_ADAPTIVE_CHUNK_QUAD_PER_100K", 0.10)),
            step_budget_tokens=step_budget,
            min_chunk_tokens=max(1, _read_env_int("LIGHTLLM_ADAPTIVE_CHUNK_MIN_TOKENS", 256)),
            max_safe_q_rows=_read_env_int("LIGHTLLM_ADAPTIVE_CHUNK_MAX_SAFE_ROWS", SM90_FLASHMLA_MAX_SAFE_Q_ROWS),
        )


class AdaptiveChunkBudgetPlanner:
    """Deterministic quadratic compute-budget solver for chunked prefill scheduling."""

    def __init__(
        self,
        chunked_prefill_size: int,
        batch_max_tokens: int,
        page_size: int = 256,
        config: Optional[AdaptiveChunkConfig] = None,
    ) -> None:
        self.config = config or AdaptiveChunkConfig.from_env()
        self.page_size = max(1, int(page_size))
        cap = int(batch_max_tokens)
        if self.config.max_safe_q_rows > 0:
            cap = min(cap, self.config.max_safe_q_rows)
        self.max_batch_tokens = max(self.page_size, cap)
        self.max_chunk_tokens = max(1, min(int(chunked_prefill_size), self.max_batch_tokens))
        self.min_chunk_tokens = min(
            self.max_chunk_tokens,
            max(self.page_size, self.config.min_chunk_tokens),
        )
        if self.config.step_budget_tokens is not None and self.config.step_budget_tokens > 0:
            self.step_budget = float(self.config.step_budget_tokens)
        else:
            self.step_budget = self.chunk_cost(self.max_chunk_tokens, 0)

    def chunk_cost(self, q_tokens: int, prefix_len: int) -> float:
        """Compute normalized step cost for ``q_tokens`` queries attending over ``prefix_len`` cached tokens."""
        if q_tokens <= 0:
            return 0.0
        c = max(0, int(prefix_len))
        q = float(q_tokens)
        gamma = self.config.quad_cost_per_100k
        if gamma <= 0.0:
            return q
        return q * (1.0 + gamma * (c + 0.5 * q) / 100_000.0)

    def solve_max_q(
        self,
        prefix_len: int,
        remaining_budget: float,
        max_q: int,
        align: Optional[int] = None,
    ) -> int:
        """Solve for the largest ``q <= max_q`` satisfying ``chunk_cost(q, prefix_len) <= remaining_budget``.

        Returns ``max_q`` unaligned if the full ``max_q`` fits (so short/final chunks complete cleanly);
        otherwise aligns the partial chunk down to ``align`` (default ``page_size``).
        """
        if max_q <= 0 or remaining_budget <= 0.0:
            return 0
        if self.chunk_cost(max_q, prefix_len) <= remaining_budget + 1e-9:
            return int(max_q)

        gamma = self.config.quad_cost_per_100k
        c = max(0, int(prefix_len))
        if gamma <= 0.0:
            q_raw = int(remaining_budget)
        else:
            # Solve: (gamma / 200_000) * q^2 + (1 + gamma * c / 100_000) * q - remaining_budget = 0
            a = gamma / 200_000.0
            b = 1.0 + gamma * c / 100_000.0
            disc = b * b + 4.0 * a * remaining_budget
            q_raw = int((-b + math.sqrt(max(0.0, disc))) / (2.0 * a))

        q_raw = min(int(max_q), max(0, q_raw))
        step = self.page_size if align is None else max(1, int(align))
        if step > 1:
            q_raw = (q_raw // step) * step
        return q_raw

    def plan_step_chunk(
        self,
        req_obj,
        remaining_tokens: int,
        remaining_budget: float,
        can_alloc_token_num: int,
        is_first_in_batch: bool,
    ) -> Tuple[Optional[Tuple[Optional[int], int, int, float]], bool]:
        """Plan one prefill request's chunk within remaining token, compute, and KV budgets.

        Returns:
            (plan, kv_exhausted):
              - plan is ``(chunk_end_or_None, token_num, alloc_token_num, step_cost)`` when scheduled,
                or ``None`` when skipped for this step.
              - kv_exhausted is True only when the request could not be scheduled due to KV
                memory capacity (so the caller can apply its existing pause logic).
        """
        full_token_num, full_alloc = req_obj.prefill_need_token_num(is_chuncked_prefill=True)
        prefix_len = max(0, int(req_obj.cur_kv_len))
        full_cost = self.chunk_cost(full_token_num, prefix_len)

        # Fast path: default chunk (including 0-token fully cached requests) fits within all budgets.
        if full_token_num <= remaining_tokens and (full_token_num == 0 or full_cost <= remaining_budget + 1e-9):
            if full_alloc <= can_alloc_token_num:
                return (None, full_token_num, full_alloc, full_cost), False
            return None, True

        if remaining_tokens <= 0 or (remaining_budget <= 0.0 and not is_first_in_batch):
            return None, False

        # Solve adaptive partial chunk size within remaining compute & token budgets.
        max_q = min(remaining_tokens, self.max_chunk_tokens, full_token_num)
        q_limit = self.solve_max_q(prefix_len, remaining_budget, max_q, align=self.page_size)

        if q_limit < self.min_chunk_tokens:
            if not is_first_in_batch:
                # Allow subsequent shorter / high-prefix-hit requests to pack into remaining budget.
                return None, False
            # Guarantee forward progress for the first request in a batch (e.g. 960K prompt).
            q_limit = min(max_q, self.min_chunk_tokens)

        fitted = req_obj.fit_prefill_chunk(q_limit, can_alloc_token_num)
        if fitted is not None:
            chunk_end, token_num, alloc_token_num = fitted
            return (chunk_end, token_num, alloc_token_num, self.chunk_cost(token_num, prefix_len)), False

        # Fallback for the first request when fit_prefill_chunk returns None (for example,
        # an atomic multimodal span larger than q_limit or KV exhaustion).
        if is_first_in_batch:
            if full_token_num <= remaining_tokens and full_alloc <= can_alloc_token_num:
                return (None, full_token_num, full_alloc, full_cost), False
            if can_alloc_token_num < self.page_size or full_alloc > can_alloc_token_num:
                return None, True

        return None, False
