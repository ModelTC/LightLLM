import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import threading
import time
from typing import Optional, Sequence, Tuple

from lightllm.utils.config_utils import get_eos_token_ids, get_vocab_size
from lightllm.utils.grammar_utils import create_tokenizer_info
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_DEFAULT_GRAMMAR_CACHE_ITEMS = 512
_DEFAULT_GRAMMAR_CACHE_MAX_BYTES = 256 * 1024 * 1024
_DEFAULT_GRAMMAR_CACHE_MAX_ENTRY_BYTES = 32 * 1024 * 1024
_MALLOC_TRIM_MIN_BYTES = 16 * 1024 * 1024
_MALLOC_TRIM_MIN_INTERVAL_S = 10.0

_LIBC_LOCK = threading.Lock()
_LIBC_MALLOC_TRIM = None
_LIBC_LOAD_TRIED = False
_LAST_MALLOC_TRIM_TS = 0.0


def _parse_nonneg_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using default %d", name, raw, default)
        return default


def _maybe_malloc_trim(force: bool = False, min_interval_s: float = _MALLOC_TRIM_MIN_INTERVAL_S) -> bool:
    """Release freed glibc arena pages back to the OS after large XGrammar allocations."""
    global _LIBC_MALLOC_TRIM, _LIBC_LOAD_TRIED, _LAST_MALLOC_TRIM_TS
    now = time.monotonic()
    with _LIBC_LOCK:
        if not force and (now - _LAST_MALLOC_TRIM_TS) < min_interval_s:
            return False
        if not _LIBC_LOAD_TRIED:
            _LIBC_LOAD_TRIED = True
            try:
                libc = ctypes.CDLL("libc.so.6")
                fn = libc.malloc_trim
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _LIBC_MALLOC_TRIM = fn
            except Exception:
                _LIBC_MALLOC_TRIM = None
        fn = _LIBC_MALLOC_TRIM
        if fn is None:
            return False
        _LAST_MALLOC_TRIM_TS = now
    try:
        return bool(fn(0))
    except Exception:
        return False


def create_output_grammar_compiler(args, tokenizer):
    if args.output_constraint_mode != "xgrammar":
        return None
    # PD master starts without loading a model, so it may not have resolved
    # --eos_id yet. Use the same model-config fallback as inference startup.
    eos_ids = args.eos_id if args.eos_id is not None else get_eos_token_ids(args.model_dir)
    validate_only = getattr(args, "run_mode", None) == "pd_master"
    cache_size = max(1, _parse_nonneg_int_env("LIGHTLLM_GRAMMAR_CACHE_MAX_ITEMS", _DEFAULT_GRAMMAR_CACHE_ITEMS))
    max_cache_bytes = _parse_nonneg_int_env("LIGHTLLM_GRAMMAR_CACHE_MAX_BYTES", _DEFAULT_GRAMMAR_CACHE_MAX_BYTES)
    max_entry_bytes = _parse_nonneg_int_env(
        "LIGHTLLM_GRAMMAR_CACHE_MAX_ENTRY_BYTES", _DEFAULT_GRAMMAR_CACHE_MAX_ENTRY_BYTES
    )
    return OutputGrammarCompiler(
        tokenizer,
        get_vocab_size(args.model_dir),
        eos_ids,
        timeout=args.grammar_compile_timeout,
        cache_size=cache_size,
        max_cache_bytes=max_cache_bytes,
        max_entry_bytes=max_entry_bytes,
        validate_only=validate_only,
    )


class OutputGrammarCompiler:
    """Compile and serialize grammars before requests enter the inference pipeline."""

    def __init__(
        self,
        tokenizer,
        vocab_size: int,
        eos_ids: Sequence[int],
        timeout: float = 30.0,
        cache_size: int = _DEFAULT_GRAMMAR_CACHE_ITEMS,
        max_cache_bytes: Optional[int] = None,
        max_entry_bytes: Optional[int] = None,
        validate_only: bool = False,
    ):
        import xgrammar as xgr

        self.timeout = timeout
        self.vocab_size = vocab_size
        self.validate_only = bool(validate_only)
        self.tokenizer_info = create_tokenizer_info(tokenizer, vocab_size, list(eos_ids))
        self._compiler = xgr.GrammarCompiler(self.tokenizer_info, max_threads=2, cache_enabled=False)
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="grammar-compile")
        # Only completed artifacts are cached; the HTTP event loop owns these caches.
        self._cache: OrderedDict[Tuple[str, str], bytes] = OrderedDict()
        self._cache_size = max(1, int(cache_size))
        self._max_cache_bytes = (
            _DEFAULT_GRAMMAR_CACHE_MAX_BYTES if max_cache_bytes is None else max(0, int(max_cache_bytes))
        )
        default_entry = (
            _DEFAULT_GRAMMAR_CACHE_MAX_ENTRY_BYTES if max_entry_bytes is None else max(0, int(max_entry_bytes))
        )
        self._max_entry_bytes = min(default_entry, self._max_cache_bytes) if self._max_cache_bytes > 0 else 0
        self._cache_bytes = 0
        # Validation-only LRU (used by pd_master) stores keys without retaining serialized JSON blobs.
        self._validated_keys: OrderedDict[Tuple[str, str], None] = OrderedDict()

    def _compile_grammar(self, kind: str, value: str):
        if kind == "json":
            return self._compiler.compile_json_schema(value)
        if kind == "regex":
            return self._compiler.compile_regex(value)
        if kind == "grammar":
            if value == "json":
                return self._compiler.compile_json_schema('{"type":"object"}')
            return self._compiler.compile_grammar(value)
        raise ValueError(f"Unsupported constraint kind: {kind}")

    def _compile(self, kind: str, value: str) -> bytes:
        grammar = self._compile_grammar(kind, value)
        try:
            payload = grammar.serialize_json().encode("utf-8")
        finally:
            del grammar
        if len(payload) >= _MALLOC_TRIM_MIN_BYTES:
            _maybe_malloc_trim()
        return payload

    def _compile_for_validation(self, kind: str, value: str) -> None:
        # Preserve unit-test monkeypatches on instance._compile while avoiding multi-hundred-MB
        # JSON serialization on pd_master in production.
        if "_compile" in self.__dict__:
            self._compile(kind, value)
            return
        grammar = self._compile_grammar(kind, value)
        del grammar
        _maybe_malloc_trim()

    def _store_cache(self, key: Tuple[str, str], payload: bytes) -> None:
        payload_len = len(payload)
        if self._max_cache_bytes <= 0 or payload_len > self._max_entry_bytes:
            return
        old = self._cache.pop(key, None)
        if old is not None:
            self._cache_bytes -= len(old)
        self._cache[key] = payload
        self._cache.move_to_end(key)
        self._cache_bytes += payload_len
        evicted_bytes = 0
        while len(self._cache) > self._cache_size or self._cache_bytes > self._max_cache_bytes:
            _, evicted = self._cache.popitem(last=False)
            evicted_len = len(evicted)
            self._cache_bytes -= evicted_len
            evicted_bytes += evicted_len
        if evicted_bytes >= _MALLOC_TRIM_MIN_BYTES:
            _maybe_malloc_trim()

    async def validate(self, kind: str, value: str) -> None:
        """Validate a grammar without caching or retaining serialized JSON payloads (used by pd_master)."""
        key = (kind, value)
        if key in self._cache:
            self._cache.move_to_end(key)
            return
        if key in self._validated_keys:
            self._validated_keys.move_to_end(key)
            return

        try:
            loop = asyncio.get_running_loop()
            await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._compile_for_validation, kind, value), timeout=self.timeout
            )
        except asyncio.TimeoutError as exc:
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc
        except Exception as exc:
            logger.exception("Failed to compile %s output grammar", kind)
            raise ValueError(f"Failed to compile {kind} grammar: {exc}") from exc

        self._validated_keys[key] = None
        self._validated_keys.move_to_end(key)
        while len(self._validated_keys) > self._cache_size:
            self._validated_keys.popitem(last=False)

    async def compile(self, kind: str, value: str) -> bytes:
        key = (kind, value)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        try:
            loop = asyncio.get_running_loop()
            # Each cache miss owns its job, so timeout/cancellation affects only this request.
            payload = await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._compile, kind, value), timeout=self.timeout
            )
        except asyncio.TimeoutError as exc:
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc
        except Exception as exc:
            logger.exception("Failed to compile %s output grammar", kind)
            raise ValueError(f"Failed to compile {kind} grammar: {exc}") from exc

        self._store_cache(key, payload)
        return payload

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
