from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time
from typing import Any, Dict, Optional, Sequence, Set, Tuple

from lightllm.server.grammar_cache.client import GrammarMetadataClient
from lightllm.server.grammar_cache.metadata_store import (
    DEFAULT_MAX_CACHE_BYTES,
    DEFAULT_MAX_ENTRY_BYTES,
    DEFAULT_MAX_ITEMS,
    DEFAULT_MAX_TOTAL_SHM_BYTES,
    DEFAULT_SHM_RESERVE_BYTES,
    DEFAULT_WRITE_TIMEOUT_S,
    GrammarMetadataStore,
    MetaKey,
)
from lightllm.server.grammar_cache.types import read_artifact_bytes, write_artifact_bytes
from lightllm.utils.config_utils import get_eos_token_ids, get_vocab_size
from lightllm.utils.envs_utils import (
    get_grammar_cache_max_bytes,
    get_grammar_cache_max_entry_bytes,
    get_grammar_cache_max_items,
    get_grammar_cache_max_total_shm_bytes,
    get_grammar_cache_write_timeout_s,
    get_grammar_shm_reserve_bytes,
)
from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.grammar_utils import create_tokenizer_info, maybe_malloc_trim
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def create_output_grammar_compiler(args: Any, tokenizer: Any) -> Optional["OutputGrammarCompiler"]:
    """Create a grammar compiler backed by the RPyC metadata LRU server (or local store for 1-worker pd_master)."""
    if args.output_constraint_mode != "xgrammar":
        return None
    eos_ids = args.eos_id if args.eos_id is not None else get_eos_token_ids(args.model_dir)
    run_mode = getattr(args, "run_mode", None)
    workers = getattr(args, "httpserver_workers", 1) or 1
    validate_only = run_mode == "pd_master"
    use_remote_metadata = run_mode in ("normal", "prefill", "decode") or (run_mode == "pd_master" and workers > 1)
    metadata_backend = GrammarMetadataClient() if use_remote_metadata else None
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
        write_timeout_s=get_grammar_cache_write_timeout_s(),
        validate_only=validate_only,
        metadata_backend=metadata_backend,
    )


class OutputGrammarCompiler:
    """Compiles grammars lazily on cache misses and copies cached bytes from shared POSIX SHM."""

    def __init__(
        self,
        tokenizer: Any,
        vocab_size: int,
        eos_ids: Sequence[int],
        timeout: float = 30.0,
        cache_size: int = DEFAULT_MAX_ITEMS,
        max_cache_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
        max_total_shm_bytes: int = DEFAULT_MAX_TOTAL_SHM_BYTES,
        shm_reserve_bytes: int = DEFAULT_SHM_RESERVE_BYTES,
        write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S,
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
        self._shm_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="grammar-shm-io")
        self._bg_tasks: Set[asyncio.Task] = set()
        self._max_cache_bytes = max(0, int(max_cache_bytes))
        self._max_entry_bytes = (
            min(max(0, int(max_entry_bytes)), self._max_cache_bytes) if self._max_cache_bytes > 0 else 0
        )
        self._malloc_trim_min_bytes = max(0, int(malloc_trim_min_bytes))
        self._validation_trim_min_bytes = max(0, int(validation_trim_min_bytes))
        self._malloc_trim_interval_s = float(malloc_trim_interval_s)
        self._trim_pending = False

        self._inflight_lock = threading.Lock()
        self._inflight: Dict[MetaKey, _LocalJob] = {}
        self._local_coalesced = 0

        if metadata_backend is not None:
            self._meta = metadata_backend
            self.metadata_store = getattr(metadata_backend, "store", None)
        else:
            store = GrammarMetadataStore(
                max_items=cache_size,
                max_cache_bytes=max_cache_bytes,
                max_entry_bytes=max_entry_bytes,
                max_total_shm_bytes=max_total_shm_bytes,
                shm_reserve_bytes=shm_reserve_bytes,
                write_timeout_s=write_timeout_s,
                validate_only=validate_only,
            )
            self.metadata_store = store
            self._meta = _LocalMetadataAdapter(store)

    async def validate(self, kind: str, value: str) -> None:
        key = self._make_key(kind, value)
        deadline = time.monotonic() + self.timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s")
        try:
            if await asyncio.wait_for(self._meta.lookup_validated(key), timeout=remaining):
                return
        except asyncio.TimeoutError as exc:
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc
        await self._await_local_singleflight(key=key, kind=kind, value=value, is_validation=True, deadline=deadline)

    async def compile(self, kind: str, value: str) -> bytes:
        if self.validate_only:
            raise ValueError("Cannot compile serialized grammar in validate_only mode")

        key = self._make_key(kind, value)
        deadline = time.monotonic() + self.timeout
        if self._max_cache_bytes <= 0 or self._max_entry_bytes <= 0:
            return await self._await_local_singleflight(
                key=key, kind=kind, value=value, is_validation=False, deadline=deadline
            )
        read_retries = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s")
            try:
                status, data = await asyncio.wait_for(self._meta.lookup(key), timeout=remaining)
            except asyncio.TimeoutError as exc:
                raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc
            if status == "ready":
                entry_id, payload_len = data
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s")
                try:
                    return await asyncio.wait_for(self._read_payload(entry_id, payload_len), timeout=remaining)
                except asyncio.TimeoutError as exc:
                    raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc
                except FileNotFoundError:
                    # Rare race: entry was LRU-evicted between lookup and shm_open.
                    read_retries += 1
                    if read_retries >= _MAX_READ_RETRIES:
                        return await self._await_local_singleflight(
                            key=key, kind=kind, value=value, is_validation=False, deadline=deadline
                        )
                    continue
            if status == "writing":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s")
                hint_s = data[0] if data else _POLL_MAX_S
                await asyncio.sleep(min(remaining, max(_POLL_MIN_S, min(_POLL_MAX_S, float(hint_s)))))
                continue
            return await self._await_local_singleflight(
                key=key, kind=kind, value=value, is_validation=False, deadline=deadline
            )

    async def stats(self) -> Dict[str, int]:
        stats = dict(await self._meta.stats())
        with self._inflight_lock:
            stats["local_singleflight_coalesced"] = self._local_coalesced
        return stats

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._shm_executor.shutdown(wait=True, cancel_futures=True)
        self._meta.close()

    async def _await_local_singleflight(
        self, *, key: MetaKey, kind: str, value: str, is_validation: bool, deadline: float
    ):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s")

        loop = asyncio.get_running_loop()
        start_job = False
        with self._inflight_lock:
            job = self._inflight.get(key)
            if job is not None and job.is_validation == is_validation and job.loop is loop:
                self._local_coalesced += 1
            else:
                job = _LocalJob(is_validation=is_validation, loop=loop, future=loop.create_future())
                self._inflight[key] = job
                start_job = True

        if start_job:
            task = loop.create_task(self._run_local_job(key=key, kind=kind, value=value, job=job))
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

        try:
            return await asyncio.wait_for(asyncio.shield(job.future), timeout=remaining)
        except asyncio.TimeoutError as exc:
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc

    async def _run_local_job(self, *, key: MetaKey, kind: str, value: str, job: _LocalJob) -> None:
        loop = asyncio.get_running_loop()
        try:
            if job.is_validation:
                await loop.run_in_executor(self._executor, self._compile_for_validation, kind, value)
                try:
                    await self._meta.record_validated(key)
                except (ServerBusyError, OSError, EOFError, RuntimeError) as exc:
                    logger.warning("Skipping shared grammar validation cache update: %s", exc)
                result = None
            else:
                payload = await loop.run_in_executor(self._executor, self._compile, kind, value)
                if not payload:
                    raise ValueError("Compiled grammar payload is empty")
                if self._max_cache_bytes > 0 and len(payload) <= self._max_entry_bytes:
                    await self._try_publish_payload(key=key, payload=payload)
                result = payload
            with self._inflight_lock:
                if self._inflight.get(key) is job:
                    del self._inflight[key]
            if not job.future.done():
                job.future.set_result(result)
        except Exception as exc:
            with self._inflight_lock:
                if self._inflight.get(key) is job:
                    del self._inflight[key]
            err = exc if isinstance(exc, ValueError) else ValueError(f"Failed to compile {kind} grammar: {exc}")
            if not isinstance(exc, ValueError):
                logger.exception("Failed to compile %s output grammar", kind)
            if not job.future.done():
                job.future.set_exception(err)
        finally:
            with self._inflight_lock:
                if self._inflight.get(key) is job:
                    del self._inflight[key]
            if not job.future.done():
                job.future.cancel()

    async def _try_publish_payload(self, *, key: MetaKey, payload: bytes) -> None:
        """Best-effort publish into the shared SHM LRU; caller still returns ``payload`` if skipped."""
        loop = asyncio.get_running_loop()
        payload_len = len(payload)
        try:
            status, data = await self._meta.register_write(key, payload_len)
            if status != "write":
                return
            entry_id, write_token = data
            try:
                if payload_len >= _ASYNC_SHM_IO_THRESHOLD_BYTES:
                    await loop.run_in_executor(self._shm_executor, write_artifact_bytes, entry_id, payload)
                else:
                    write_artifact_bytes(entry_id, payload)
            except BaseException:
                try:
                    await self._meta.abort_write(entry_id, write_token)
                except Exception:
                    logger.warning("Failed to abort grammar SHM write entry_id=%d", entry_id, exc_info=True)
                raise
            commit_status, _ = await self._meta.commit_write(entry_id, write_token)
            if commit_status != "ready":
                logger.warning("Grammar SHM write expired before commit for entry_id=%d", entry_id)
        except (ServerBusyError, OSError, EOFError, ValueError, RuntimeError) as exc:
            logger.warning("Skipping shared grammar cache write: %s", exc)

    async def _read_payload(self, entry_id: int, payload_len: int) -> bytes:
        if payload_len >= _ASYNC_SHM_IO_THRESHOLD_BYTES:
            return await asyncio.get_running_loop().run_in_executor(
                self._shm_executor, read_artifact_bytes, entry_id, payload_len
            )
        return read_artifact_bytes(entry_id, payload_len)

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


# --- 本地适配器、单飞任务结构与私有默认参数 ---
_ASYNC_SHM_IO_THRESHOLD_BYTES = 1024 * 1024
_POLL_MIN_S = 0.005
_POLL_MAX_S = 0.05
_MAX_READ_RETRIES = 3


class _LocalMetadataAdapter:
    """Async adapter wrapping an in-process ``GrammarMetadataStore`` (single-worker PD master / tests)."""

    def __init__(self, store: GrammarMetadataStore, worker_id: str = "local"):
        self.store = store
        self.worker_id = worker_id

    async def lookup(self, key: MetaKey) -> Tuple[str, Optional[tuple]]:
        return self.store.lookup(key)

    async def register_write(self, key: MetaKey, payload_len: int) -> Tuple[str, Optional[tuple]]:
        return self.store.register_write(worker_id=self.worker_id, key=key, payload_len=payload_len)

    async def commit_write(self, entry_id: int, write_token: str) -> Tuple[str, Optional[tuple]]:
        return self.store.commit_write(worker_id=self.worker_id, entry_id=entry_id, write_token=write_token)

    async def abort_write(self, entry_id: int, write_token: str) -> bool:
        return self.store.abort_write(worker_id=self.worker_id, entry_id=entry_id, write_token=write_token)

    async def lookup_validated(self, key: MetaKey) -> bool:
        return self.store.lookup_validated(key)

    async def record_validated(self, key: MetaKey) -> None:
        self.store.record_validated(key)

    async def stats(self) -> Dict[str, int]:
        return self.store.stats()

    def close(self) -> None:
        self.store.shutdown()


@dataclass
class _LocalJob:
    # 是否为 pd_master 仅校验任务（True 时不序列化、不写共享 SHM，仅记录 validated key）
    is_validation: bool
    # 创建该单飞任务的 asyncio 事件循环，确保仅在同事件循环内合并等待者
    loop: asyncio.AbstractEventLoop
    # 承载编译结果或校验异常的 Future，等待者通过 asyncio.shield 共享结果并隔离取消
    future: asyncio.Future
