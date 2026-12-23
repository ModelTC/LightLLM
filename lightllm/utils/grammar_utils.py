import ctypes
from functools import lru_cache
import threading
import time
from typing import Optional


def create_tokenizer_info(tokenizer, vocab_size, eos_ids):
    """Use the same output vocabulary and stop tokens on HTTP and inference workers."""
    import xgrammar as xgr
    from transformers import PreTrainedTokenizerBase

    # Multimodal wrappers customize prompt encoding, not the output vocabulary.
    while not isinstance(tokenizer, PreTrainedTokenizerBase) and hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    return xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size, stop_token_ids=eos_ids)


@lru_cache(maxsize=256)
def validate_grammar(kind: str, value: str) -> None:
    """Validate request syntax without initializing an inference backend or tokenizer."""
    if not value:
        return
    import xgrammar as xgr

    if kind == "json":
        xgr.Grammar.from_json_schema(value)
    elif kind == "regex":
        xgr.Grammar.from_regex(value)
    elif kind == "grammar" and value != "json":
        xgr.Grammar.from_ebnf(value)


def maybe_malloc_trim(force: bool = False, min_interval_s: float = 10.0) -> bool:
    """Release freed glibc arena pages back to the OS after large XGrammar allocations."""
    global _last_malloc_trim_ts
    with _malloc_trim_lock:
        now = time.monotonic()
        if not force and _last_malloc_trim_ts is not None and (now - _last_malloc_trim_ts) < min_interval_s:
            return False
        fn = _load_malloc_trim()
        if fn is None:
            return False
        _last_malloc_trim_ts = now
    try:
        return bool(fn(0))
    except Exception:
        return False


# Process-wide rate limiting and libc handle for glibc arena trimming.
_malloc_trim_lock = threading.Lock()
_last_malloc_trim_ts: Optional[float] = None


@lru_cache(maxsize=1)
def _load_malloc_trim():
    try:
        libc = ctypes.CDLL("libc.so.6")
        fn = libc.malloc_trim
        fn.argtypes = [ctypes.c_size_t]
        fn.restype = ctypes.c_int
        return fn
    except Exception:
        return None
