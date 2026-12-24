import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Any, Dict, Optional, Sequence

from lightllm.server.grammar_cache import (
    GrammarCache,
    GrammarMetadataClient,
    GrammarMetadataStore,
    LocalGrammarCacheClient,
)
from lightllm.server.grammar_cache.metadata_store import MetaKey
from lightllm.utils.config_utils import get_eos_token_ids, get_vocab_size
from lightllm.utils.envs_utils import (
    get_grammar_cache_max_bytes,
    get_grammar_cache_max_entry_bytes,
    get_grammar_cache_max_items,
    get_grammar_cache_max_total_shm_bytes,
    get_grammar_shm_reserve_bytes,
)
from lightllm.utils.grammar_utils import create_tokenizer_info, maybe_malloc_trim


def create_output_grammar_compiler(args: Any, tokenizer: Any) -> Optional["OutputGrammarCompiler"]:
    """Create a grammar compiler; pd_master validates locally while inference nodes share the SHM cache."""
    if args.output_constraint_mode != "xgrammar":
        return None
    # PD master starts without loading a model, so it may not have resolved
    # --eos_id yet. Use the same model-config fallback as inference startup.
    eos_ids = args.eos_id if args.eos_id is not None else get_eos_token_ids(args.model_dir)
    run_mode = getattr(args, "run_mode", None)
    validate_only = run_mode == "pd_master"
    metadata_backend = (
        GrammarMetadataClient() if (not validate_only and run_mode in ("normal", "prefill", "decode")) else None
    )
    return OutputGrammarCompiler(
        tokenizer=tokenizer,
        vocab_size=get_vocab_size(args.model_dir),
        eos_ids=eos_ids,
        timeout=args.grammar_compile_timeout,
        cache_size=get_grammar_cache_max_items(),
        max_cache_bytes=get_grammar_cache_max_bytes(),
        max_entry_bytes=get_grammar_cache_max_entry_bytes(),
        max_total_shm_bytes=get_grammar_cache_max_total_shm_bytes(),
        shm_reserve_bytes=get_grammar_shm_reserve_bytes(),
        validate_only=validate_only,
        metadata_backend=metadata_backend,
    )


class OutputGrammarCompiler:
    """Compile and serialize grammars before requests enter the inference pipeline."""

    def __init__(
        self,
        tokenizer: Any,
        vocab_size: int,
        eos_ids: Sequence[int],
        timeout: float = 30.0,
        cache_size: int = 512,
        max_cache_bytes: int = 256 * 1024 * 1024,
        max_entry_bytes: int = 32 * 1024 * 1024,
        max_total_shm_bytes: int = 512 * 1024 * 1024,
        shm_reserve_bytes: int = 256 * 1024 * 1024,
        validate_only: bool = False,
        malloc_trim_min_bytes: int = 16 * 1024 * 1024,
        validation_trim_min_bytes: int = 4 * 1024 * 1024,
        malloc_trim_interval_s: float = 10.0,
        metadata_backend: Any = None,
    ):
        import xgrammar as xgr

        self.timeout = float(timeout)
        self.vocab_size = vocab_size
        self.validate_only = bool(validate_only)
        self.tokenizer_info = create_tokenizer_info(
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            eos_ids=list(eos_ids),
        )
        self._serialization_version = xgr.get_serialization_version()
        self._compiler = None
        self._compiler_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="grammar-compile")
        assert cache_size >= 1, f"cache_size must be >= 1, got {cache_size}"
        assert max_cache_bytes >= 0, f"max_cache_bytes must be non-negative, got {max_cache_bytes}"
        assert max_entry_bytes >= 0, f"max_entry_bytes must be non-negative, got {max_entry_bytes}"
        assert malloc_trim_min_bytes >= 0, f"malloc_trim_min_bytes must be non-negative, got {malloc_trim_min_bytes}"
        assert (
            validation_trim_min_bytes >= 0
        ), f"validation_trim_min_bytes must be non-negative, got {validation_trim_min_bytes}"
        self._cache_size = int(cache_size)
        self._max_cache_bytes = int(max_cache_bytes)
        self._max_entry_bytes = min(int(max_entry_bytes), self._max_cache_bytes) if self._max_cache_bytes > 0 else 0
        self._malloc_trim_min_bytes = int(malloc_trim_min_bytes)
        self._validation_trim_min_bytes = int(validation_trim_min_bytes)
        self._malloc_trim_interval_s = float(malloc_trim_interval_s)
        self._trim_pending = False
        self._validated_keys: OrderedDict[MetaKey, None] = OrderedDict()

        if self.validate_only:
            self._meta = None
            self.metadata_store = None
            self._cache = None
        else:
            if metadata_backend is None:
                store = GrammarMetadataStore(
                    max_items=self._cache_size,
                    max_cache_bytes=max_cache_bytes,
                    max_entry_bytes=max_entry_bytes,
                    max_total_shm_bytes=max_total_shm_bytes,
                    shm_reserve_bytes=shm_reserve_bytes,
                )
                metadata_backend = LocalGrammarCacheClient(store)
            self._meta = metadata_backend
            self.metadata_store = getattr(metadata_backend, "store", None)
            self._cache = GrammarCache(backend=metadata_backend, compile_executor=self._executor, timeout=self.timeout)

    async def validate(self, kind: str, value: str) -> None:
        key = self._make_key(kind, value)
        if key in self._validated_keys:
            self._validated_keys.move_to_end(key)
            return
        loop = asyncio.get_running_loop()
        try:
            await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._compile_for_validation, kind, value),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as exc:
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed to compile {kind} grammar: {exc}") from exc
        self._validated_keys[key] = None
        self._validated_keys.move_to_end(key)
        while len(self._validated_keys) > self._cache_size:
            self._validated_keys.popitem(last=False)

    async def compile(self, kind: str, value: str) -> bytes:
        if self.validate_only or self._cache is None:
            raise ValueError("Cannot compile serialized grammar in validate_only mode")
        return await self._cache.get_or_compile(
            key=self._make_key(kind, value),
            kind=kind,
            value=value,
            compile_fn=self._compile,
            cache_enabled=self._max_cache_bytes > 0 and self._max_entry_bytes > 0,
            max_entry_bytes=self._max_entry_bytes,
            timeout=self.timeout,
        )

    async def stats(self) -> Dict[str, int]:
        if self._cache is None:
            return {"validated_keys": len(self._validated_keys)}
        return await self._cache.stats()

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._cache is not None:
            self._cache.close()

    def _make_key(self, kind: str, value: str) -> MetaKey:
        return (self._serialization_version, kind, value)

    def _get_compiler(self):
        if self._compiler is None:
            with self._compiler_lock:
                if self._compiler is None:
                    import xgrammar as xgr

                    self._compiler = xgr.GrammarCompiler(self.tokenizer_info, max_threads=2, cache_enabled=False)
        return self._compiler

    def _compile_grammar(self, kind: str, value: str):
        compiler = self._get_compiler()
        if kind == "json":
            return compiler.compile_json_schema(value)
        if kind == "regex":
            return compiler.compile_regex(value)
        if kind == "grammar":
            if value == "json":
                return compiler.compile_json_schema('{"type":"object"}')
            return compiler.compile_grammar(value)
        raise ValueError(f"Unsupported constraint kind: {kind}")

    def _compile(self, kind: str, value: str) -> bytes:
        grammar = self._compile_grammar(kind, value)
        try:
            payload = grammar.serialize_json().encode("utf-8")
        finally:
            del grammar
        if len(payload) >= self._malloc_trim_min_bytes or self._trim_pending:
            self._trim_pending = not maybe_malloc_trim(min_interval_s=self._malloc_trim_interval_s)
        return payload

    def _compile_for_validation(self, kind: str, value: str) -> None:
        grammar = self._compile_grammar(kind, value)
        memory_size_bytes = grammar.memory_size_bytes
        del grammar
        if memory_size_bytes >= self._validation_trim_min_bytes or self._trim_pending:
            self._trim_pending = not maybe_malloc_trim(min_interval_s=self._malloc_trim_interval_s)
