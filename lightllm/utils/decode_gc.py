"""Optional one-time heap freeze for persistent decode workers."""

import gc
import os


def freeze_decode_heap(run_mode: str) -> int:
    """Skip the post-warmup heap in later cyclic collections. Leave new objects tracked."""
    if run_mode != "decode" or os.getenv("LIGHTLLM_DECODE_GC_FREEZE") != "1":
        return 0
    if gc.get_freeze_count():
        # A second initialization must not freeze objects from live requests.
        return 0
    gc.collect()
    gc.freeze()
    return gc.get_freeze_count()
