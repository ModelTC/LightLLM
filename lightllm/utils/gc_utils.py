# SPDX-License-Identifier: Apache-2.0
"""vLLM-style Python GC management utilities for low-jitter serving processes.

Freezing the post-initialization heap (``gc.collect(0..2)`` + ``gc.freeze()``)
moves loaded model weights, CUDA graphs, tokenizers, and static modules into
CPython's permanent generation so subsequent Gen-2 collections skip them.
This eliminates 300ms-3.6s stop-the-world GC pauses that otherwise amplify 8x
across synchronized DP8 ranks, while keeping normal cyclic GC enabled for
dynamic request-lifetime objects.
"""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
import gc
import os
import time
from typing import Iterable, Optional, TypeVar

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_T = TypeVar("_T")

try:
    _PyObject_GC_UnTrack = ctypes.pythonapi.PyObject_GC_UnTrack
    _PyObject_GC_UnTrack.argtypes = [ctypes.py_object]
    _PyObject_GC_UnTrack.restype = None
except Exception:
    _PyObject_GC_UnTrack = None

_GC_PAUSE_LOGGER_INSTALLED = False
_GC_RECENT_PAUSE_MS = 0.0


def consume_gc_pause_ms() -> float:
    """Return and reset accumulated Gen-2 GC pause duration (ms) since last call."""
    global _GC_RECENT_PAUSE_MS
    val = _GC_RECENT_PAUSE_MS
    if val:
        _GC_RECENT_PAUSE_MS = 0.0
    return val


def gc_untrack(obj: _T) -> _T:
    """Hide an acyclic container (e.g. a list of ints) from cyclic GC traversal.

    CPython reference counting still frees the container immediately when its
    refcount drops to zero. Never call on containers that can participate in
    reference cycles.
    """
    if _PyObject_GC_UnTrack is not None and gc.is_tracked(obj):
        _PyObject_GC_UnTrack(obj)
    return obj


def untracked_list() -> list:
    """Return an empty list untracked by cyclic GC (see ``gc_untrack``)."""
    return gc_untrack([])


def untrack_long_lists(lists: Iterable[Optional[list]], min_len: int = 256) -> None:
    """Untrack lists with at least ``min_len`` elements from cyclic GC."""
    for lst in lists:
        if lst is not None and len(lst) >= min_len:
            gc_untrack(lst)


@contextmanager
def freeze_gc_for_cudagraph_capture():
    """Freeze and disable GC during bulk CUDA graph capture (vLLM pattern).

    Opt out with ``LIGHTLLM_ENABLE_CUDAGRAPH_GC=1``.
    """
    gc_was_enabled = gc.isenabled()
    gc.collect()
    should_freeze = os.getenv("LIGHTLLM_ENABLE_CUDAGRAPH_GC", "0") != "1"
    if should_freeze:
        gc.freeze()
        gc.disable()
    try:
        yield
    finally:
        if should_freeze:
            try:
                gc.unfreeze()
                gc.collect()
            finally:
                if gc_was_enabled:
                    gc.enable()
                else:
                    gc.disable()


def freeze_gc_heap(process_label: str = "process", rank: Optional[int] = None) -> int:
    """Collect all generations and freeze surviving static objects out of GC scans.

    Opt out with ``LIGHTLLM_DISABLE_GC_FREEZE=1``.
    """
    if os.getenv("LIGHTLLM_DISABLE_GC_FREEZE", "0") == "1":
        return 0
    t0 = time.perf_counter()
    gc.collect(0)
    gc.collect(1)
    gc.collect(2)
    gc.freeze()
    frozen = gc.get_freeze_count()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "gc_heap_frozen process=%s rank=%s frozen_objects=%d elapsed_ms=%.2f",
        process_label,
        -1 if rank is None else rank,
        frozen,
        elapsed_ms,
    )
    return frozen


def unfreeze_gc_heap() -> None:
    """Undo ``gc.freeze()`` (useful for in-process teardown or tests)."""
    gc.unfreeze()


def _parse_gc_threshold_env() -> Optional[tuple[int, int, int]]:
    raw = os.getenv("LIGHTLLM_GC_THRESHOLD", "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        logger.warning("Ignoring invalid LIGHTLLM_GC_THRESHOLD=%r (expected 'g0,g1,g2')", raw)
        return None
    try:
        t0, t1, t2 = (int(p) for p in parts)
    except ValueError:
        logger.warning("Ignoring non-integer LIGHTLLM_GC_THRESHOLD=%r", raw)
        return None
    if t0 <= 0 or t1 < 0 or t2 < 0:
        logger.warning("Ignoring out-of-range LIGHTLLM_GC_THRESHOLD=%r", raw)
        return None
    return (t0, t1, t2)


def attach_gc_pause_logger(
    process_label: str = "process",
    rank: Optional[int] = None,
    warn_ms: Optional[float] = None,
) -> bool:
    """Attach a zero-hot-path-overhead GC pause observer to ``gc.callbacks``.

    Logs a warning whenever a Gen-2 GC pause exceeds ``warn_ms`` (default 20ms,
    overridable via ``LIGHTLLM_GC_WARN_MS``), or logs every GC event when
    ``LIGHTLLM_GC_DEBUG=1``. Idempotent per process.
    """
    global _GC_PAUSE_LOGGER_INSTALLED
    if _GC_PAUSE_LOGGER_INSTALLED:
        return False

    debug_all = os.getenv("LIGHTLLM_GC_DEBUG", "0") == "1"
    if warn_ms is None:
        raw_warn = os.getenv("LIGHTLLM_GC_WARN_MS", "20.0").strip()
        try:
            warn_ms = max(0.0, float(raw_warn))
        except ValueError:
            warn_ms = 20.0

    rank_val = -1 if rank is None else rank
    gc_start = [0.0]

    def _gc_pause_callback(phase: str, info: dict) -> None:
        gen = int(info.get("generation", 0))
        if not debug_all and gen < 2:
            return
        if phase == "start":
            gc_start[0] = time.perf_counter()
        elif phase == "stop" and gc_start[0] > 0.0:
            global _GC_RECENT_PAUSE_MS
            elapsed_ms = (time.perf_counter() - gc_start[0]) * 1000.0
            gc_start[0] = 0.0
            if gen >= 2:
                _GC_RECENT_PAUSE_MS += elapsed_ms
            if debug_all or elapsed_ms >= warn_ms:
                logger.warning(
                    "gc_gen2_pause process=%s rank=%s gen=%d elapsed_ms=%.2f collected=%s uncollectable=%s",
                    process_label,
                    rank_val,
                    gen,
                    elapsed_ms,
                    info.get("collected", 0),
                    info.get("uncollectable", 0),
                )

    gc.callbacks.append(_gc_pause_callback)
    _GC_PAUSE_LOGGER_INSTALLED = True
    return True


def configure_process_gc(
    process_label: str,
    rank: Optional[int] = None,
    freeze: bool = True,
    default_threshold: Optional[tuple[int, int, int]] = None,
) -> int:
    """Apply vLLM-style post-init GC freeze, optional threshold tuning, and pause logging."""
    frozen = freeze_gc_heap(process_label=process_label, rank=rank) if freeze else 0
    threshold = _parse_gc_threshold_env()
    if threshold is None:
        threshold = default_threshold
    if threshold is not None:
        gc.set_threshold(*threshold)
        logger.info(
            "gc_threshold_set process=%s rank=%s threshold=%s",
            process_label,
            -1 if rank is None else rank,
            threshold,
        )
    attach_gc_pause_logger(process_label=process_label, rank=rank)
    return frozen
