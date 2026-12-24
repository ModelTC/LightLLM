import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
from typing import Any, Optional, Sequence

from lightllm.server.grammar_cache import GrammarMetadataClient
from lightllm.server.grammar_cache.server import MetaKey
from lightllm.utils.config_utils import get_eos_token_ids, get_vocab_size
from lightllm.utils.envs_utils import (
    get_grammar_cache_max_entry_bytes,
    get_grammar_cache_max_total_shm_bytes,
)
from lightllm.utils.grammar_utils import create_tokenizer_info, maybe_malloc_trim
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def create_output_grammar_compiler(args: Any, tokenizer: Any) -> Optional["OutputGrammarCompiler"]:
    """创建语法编译器；``pd_master`` 仅做本地校验，推理节点共享 SHM 缓存池。"""
    if args.output_constraint_mode != "xgrammar":
        return None
    # PD master 启动时不加载模型，可能尚未解析 --eos_id；此处复用与推理启动相同的模型配置回退逻辑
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
        max_entry_bytes=get_grammar_cache_max_entry_bytes(),
        max_total_shm_bytes=get_grammar_cache_max_total_shm_bytes(),
        validate_only=validate_only,
        metadata_backend=metadata_backend,
    )


class OutputGrammarCompiler:
    """在请求进入推理流水线前编译并序列化输出语法约束。"""

    def __init__(
        self,
        tokenizer: Any,
        vocab_size: int,
        eos_ids: Sequence[int],
        timeout: float = 30.0,
        cache_size: int = 512,
        max_entry_bytes: int = 32 * 1024 * 1024,
        max_total_shm_bytes: int = 512 * 1024 * 1024,
        validate_only: bool = False,
        malloc_trim_min_bytes: int = 16 * 1024 * 1024,
        validation_trim_min_bytes: int = 4 * 1024 * 1024,
        malloc_trim_interval_s: float = 10.0,
        metadata_backend: Optional[GrammarMetadataClient] = None,
    ):
        self.timeout = float(timeout)
        self.vocab_size = vocab_size
        self.validate_only = bool(validate_only)
        self.tokenizer_info = create_tokenizer_info(
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            eos_ids=list(eos_ids),
        )
        self._compiler = None
        self._compiler_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="grammar-compile")
        assert cache_size >= 1, f"cache_size must be >= 1, got {cache_size}"
        assert max_total_shm_bytes >= 4096, f"max_total_shm_bytes must be >= 4096, got {max_total_shm_bytes}"
        assert max_entry_bytes > 0, f"max_entry_bytes must be positive, got {max_entry_bytes}"
        assert malloc_trim_min_bytes >= 0, f"malloc_trim_min_bytes must be non-negative, got {malloc_trim_min_bytes}"
        assert (
            validation_trim_min_bytes >= 0
        ), f"validation_trim_min_bytes must be non-negative, got {validation_trim_min_bytes}"
        self._cache_size = int(cache_size)
        self._max_total_shm_bytes = int(max_total_shm_bytes)
        self._max_entry_bytes = min(int(max_entry_bytes), self._max_total_shm_bytes)
        self._malloc_trim_min_bytes = int(malloc_trim_min_bytes)
        self._validation_trim_min_bytes = int(validation_trim_min_bytes)
        self._malloc_trim_interval_s = float(malloc_trim_interval_s)
        self._trim_pending = False
        self._validated_keys: OrderedDict[MetaKey, None] = OrderedDict()

        if self.validate_only:
            self._cache_client = None
        else:
            assert metadata_backend is not None, "metadata_backend is required when validate_only is False"
            self._cache_client = metadata_backend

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
        if self.validate_only or self._cache_client is None:
            raise ValueError("Cannot compile serialized grammar in validate_only mode")
        key = self._make_key(kind, value)
        entry = await asyncio.to_thread(self._cache_client.query, key)
        if entry.exists:
            try:
                return await asyncio.to_thread(self._cache_client.read, entry)
            except ValueError as exc:
                logger.warning("Grammar cache read verification failed; recompiling locally: %s", exc)

        try:
            loop = asyncio.get_running_loop()
            # 与原编译流程一致：每次未命中独立提交任务，避免单个请求超时或取消影响其他请求
            payload = await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._compile, kind, value),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as exc:
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc
        except ValueError:
            raise
        except Exception as exc:
            logger.exception("Failed to compile %s output grammar", kind)
            raise ValueError(f"Failed to compile {kind} grammar: {exc}") from exc

        if not payload:
            raise ValueError("Compiled grammar payload is empty")
        if len(payload) <= self._max_entry_bytes:
            await asyncio.to_thread(self._cache_client.write, key, payload)
        return payload

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._cache_client is not None:
            self._cache_client.close()

    def _make_key(self, kind: str, value: str) -> MetaKey:
        return (kind, hashlib.md5(value.encode("utf-8")).hexdigest())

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
