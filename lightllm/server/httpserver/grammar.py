import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence, Tuple

from lightllm.utils.config_utils import get_eos_token_ids, get_vocab_size
from lightllm.utils.envs_utils import (
    get_grammar_cache_max_bytes,
    get_grammar_cache_max_entry_bytes,
    get_grammar_cache_max_items,
)
from lightllm.utils.grammar_utils import create_tokenizer_info, maybe_malloc_trim
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def create_output_grammar_compiler(args, tokenizer):
    if args.output_constraint_mode != "xgrammar":
        return None
    # PD master starts without loading a model, so it may not have resolved
    # --eos_id yet. Use the same model-config fallback as inference startup.
    eos_ids = args.eos_id if args.eos_id is not None else get_eos_token_ids(args.model_dir)
    validate_only = getattr(args, "run_mode", None) == "pd_master"
    return OutputGrammarCompiler(
        tokenizer=tokenizer,
        vocab_size=get_vocab_size(args.model_dir),
        eos_ids=eos_ids,
        timeout=args.grammar_compile_timeout,
        cache_size=get_grammar_cache_max_items(),
        max_cache_bytes=get_grammar_cache_max_bytes(),
        max_entry_bytes=get_grammar_cache_max_entry_bytes(),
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
        cache_size: int = 512,
        max_cache_bytes: int = 256 * 1024 * 1024,
        max_entry_bytes: int = 32 * 1024 * 1024,
        validate_only: bool = False,
        malloc_trim_min_bytes: int = 16 * 1024 * 1024,
        validation_trim_min_bytes: int = 4 * 1024 * 1024,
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
        self._max_cache_bytes = max(0, int(max_cache_bytes))
        self._max_entry_bytes = (
            min(max(0, int(max_entry_bytes)), self._max_cache_bytes) if self._max_cache_bytes > 0 else 0
        )
        self._malloc_trim_min_bytes = max(0, int(malloc_trim_min_bytes))
        self._validation_trim_min_bytes = max(0, int(validation_trim_min_bytes))
        self._cache_bytes = 0
        # Validation-only LRU (used by pd_master) stores keys without retaining serialized JSON blobs.
        self._validated_keys: OrderedDict[Tuple[str, str], None] = OrderedDict()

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

        if self._store_cache(key, payload):
            # Offload glibc arena trimming so the asyncio event loop never stalls on arena locks.
            loop.run_in_executor(self._executor, maybe_malloc_trim)
        return payload

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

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
        if len(payload) >= self._malloc_trim_min_bytes:
            maybe_malloc_trim()
        return payload

    def _compile_for_validation(self, kind: str, value: str) -> None:
        grammar = self._compile_grammar(kind, value)
        memory_size_bytes = grammar.memory_size_bytes
        del grammar
        if memory_size_bytes >= self._validation_trim_min_bytes:
            maybe_malloc_trim()

    def _store_cache(self, key: Tuple[str, str], payload: bytes) -> bool:
        payload_len = len(payload)
        if self._max_cache_bytes <= 0 or payload_len > self._max_entry_bytes:
            return False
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
        return evicted_bytes >= self._malloc_trim_min_bytes
