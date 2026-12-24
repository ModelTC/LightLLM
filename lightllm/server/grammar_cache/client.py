"""Cohesive query/read/write client and singleflight coordinator for the 4 KiB-paged grammar SHM pool."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Callable, Dict, Optional, Set, Tuple

from rpyc.utils.classic import obtain
from rpyc.utils.factory import unix_connect

from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_grammar_cache_unix_socket_address

from .metadata_store import GrammarMetadataStore, MetaKey
from .shm_pool import GrammarShmPool

logger = init_logger(__name__)

# Intra-node RPyC runs inside the trusted domain; keep one long connection with a generous timeout and fail fast.
RPC_TIMEOUT_SECONDS = 150


@dataclass
class GrammarCacheEntry:
    # 是否命中缓存条目（False 时其余字段为空或 0）
    exists: bool
    # 缓存逻辑键 (serialization_version, kind, value)，读后复核 generation 时使用
    key: Optional[MetaKey] = None
    # 该条目在 4 KiB 预分配 SHM 池中占用的页号元组，按数据顺序排列
    page_indexes: Tuple[int, ...] = ()
    # 序列化语法数据的实际总字节数（单位：字节）
    total_bytes: int = 0
    # 条目单调递增版本号（永不复用），读完后向 server 复核以防止并发驱逐覆写
    generation: int = 0


class GrammarMetadataClient:
    """Encapsulates query/read/write over one long RPyC connection and a pre-mapped grammar SHM arena."""

    def __init__(
        self,
        socket_address: Optional[bytes] = None,
        *,
        rpc_timeout_s: float = RPC_TIMEOUT_SECONDS,
    ):
        self.socket_address = socket_address if socket_address is not None else get_grammar_cache_unix_socket_address()
        self.rpc_timeout_s = float(rpc_timeout_s)
        self._lock = threading.Lock()
        self._connection = unix_connect(
            self.socket_address,
            config={"allow_pickle": False, "sync_request_timeout": self.rpc_timeout_s},
        )
        self.pool_shm_name, self.page_size = self._call("pool_info")
        self._pool: Optional[GrammarShmPool] = (
            GrammarShmPool.link(self.pool_shm_name, page_size=self.page_size) if self.pool_shm_name else None
        )

    async def query(self, key: MetaKey) -> GrammarCacheEntry:
        """Query metadata LRU and return page indexes plus monotonic generation."""
        exists, page_indexes, total_bytes, generation = await asyncio.to_thread(self._call, "query", *key)
        if not exists:
            return GrammarCacheEntry(exists=False)
        return GrammarCacheEntry(
            exists=True,
            key=key,
            page_indexes=tuple(int(p) for p in page_indexes),
            total_bytes=int(total_bytes),
            generation=int(generation),
        )

    async def read(
        self,
        entry: GrammarCacheEntry,
        shm_executor: Optional[ThreadPoolExecutor] = None,
        async_threshold_bytes: int = 1024 * 1024,
    ) -> bytes:
        """Read ``entry`` from local SHM and confirm its generation did not change; raises ``ValueError`` otherwise."""
        return await _read_entry_pages(
            pool=self._pool,
            entry=entry,
            verify_fn=lambda key, generation: asyncio.to_thread(self._call, "verify_generation", *key, generation),
            shm_executor=shm_executor,
            async_threshold_bytes=async_threshold_bytes,
        )

    async def write(
        self,
        key: MetaKey,
        payload: bytes,
        shm_executor: Optional[ThreadPoolExecutor] = None,
        async_threshold_bytes: int = 1024 * 1024,
    ) -> bool:
        """Allocate pages, write locally into SHM, and publish into the server LRU (best-effort)."""

        def _alloc(page_count: int) -> Tuple[Tuple[int, ...], int]:
            status, result = self._call("alloc_pages", page_count)
            if status == "busy":
                code, msg = result
                raise ServerBusyError(msg, status_code=int(code))
            page_indexes, generation = result
            return (tuple(int(p) for p in page_indexes), int(generation))

        return await _write_entry_pages(
            pool=self._pool,
            payload=payload,
            alloc_fn=lambda page_count: asyncio.to_thread(_alloc, page_count),
            release_fn=lambda page_indexes: asyncio.to_thread(self._call, "release_pages", page_indexes),
            publish_fn=lambda page_indexes, total, generation: asyncio.to_thread(
                self._call, "publish", *key, page_indexes, total, generation
            ),
            shm_executor=shm_executor,
            async_threshold_bytes=async_threshold_bytes,
        )

    async def stats(self) -> Dict[str, int]:
        return dict(await asyncio.to_thread(self._call, "stats"))

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                try:
                    self._pool.close(unlink=False)
                except Exception:
                    pass
                self._pool = None
            if self._connection is not None:
                try:
                    self._connection.close()
                except Exception:
                    pass
                self._connection = None

    def _call(self, method: str, *args) -> Any:
        with self._lock:
            try:
                return obtain(getattr(self._connection.root, method)(*args))
            except BaseException as exc:
                logger.exception(
                    "grammar cache rpyc call failed, method=%s, address=%r: %s",
                    method,
                    self.socket_address,
                    exc,
                )
                os._exit(1)


class LocalGrammarCacheClient:
    """In-process adapter exposing the same query/read/write API over ``GrammarMetadataStore``."""

    def __init__(self, store: GrammarMetadataStore):
        self.store = store

    async def query(self, key: MetaKey) -> GrammarCacheEntry:
        exists, page_indexes, total_bytes, generation = self.store.query(key)
        if not exists:
            return GrammarCacheEntry(exists=False)
        return GrammarCacheEntry(
            exists=True,
            key=key,
            page_indexes=page_indexes,
            total_bytes=total_bytes,
            generation=generation,
        )

    async def read(
        self,
        entry: GrammarCacheEntry,
        shm_executor: Optional[ThreadPoolExecutor] = None,
        async_threshold_bytes: int = 1024 * 1024,
    ) -> bytes:
        async def _verify(key: MetaKey, generation: int) -> bool:
            return self.store.verify_generation(key, generation)

        return await _read_entry_pages(
            pool=self.store.pool,
            entry=entry,
            verify_fn=_verify,
            shm_executor=shm_executor,
            async_threshold_bytes=async_threshold_bytes,
        )

    async def write(
        self,
        key: MetaKey,
        payload: bytes,
        shm_executor: Optional[ThreadPoolExecutor] = None,
        async_threshold_bytes: int = 1024 * 1024,
    ) -> bool:
        async def _alloc(page_count: int) -> Tuple[Tuple[int, ...], int]:
            return self.store.alloc_pages(page_count)

        async def _release(page_indexes: Tuple[int, ...]) -> None:
            self.store.release_pages(page_indexes)

        async def _publish(page_indexes: Tuple[int, ...], total: int, generation: int) -> bool:
            return self.store.publish(key=key, page_indexes=page_indexes, total_bytes=total, generation=generation)

        return await _write_entry_pages(
            pool=self.store.pool,
            payload=payload,
            alloc_fn=_alloc,
            release_fn=_release,
            publish_fn=_publish,
            shm_executor=shm_executor,
            async_threshold_bytes=async_threshold_bytes,
        )

    async def stats(self) -> Dict[str, int]:
        return self.store.stats()

    def close(self) -> None:
        self.store.shutdown()


class GrammarCache:
    """Coordinates query/read (generation-verified soft fallback), SHM I/O offloading, and local singleflight."""

    _async_shm_io_threshold_bytes = 1024 * 1024

    def __init__(self, backend: Any, compile_executor: ThreadPoolExecutor, timeout: float = 30.0):
        self.backend = backend
        self.timeout = float(timeout)
        self._compile_executor = compile_executor
        self._shm_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="grammar-shm-io")
        self._bg_tasks: Set[asyncio.Task] = set()
        self._inflight_lock = threading.Lock()
        self._inflight: Dict[MetaKey, _LocalJob] = {}
        self._local_coalesced = 0

    async def get_or_compile(
        self,
        *,
        key: MetaKey,
        kind: str,
        value: str,
        compile_fn: Callable[[str, str], bytes],
        cache_enabled: bool,
        max_entry_bytes: int,
        timeout: Optional[float] = None,
    ) -> bytes:
        effective_timeout = self.timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + effective_timeout
        if cache_enabled:
            entry = await self.backend.query(key)
            if entry.exists:
                try:
                    return await self.backend.read(
                        entry,
                        shm_executor=self._shm_executor,
                        async_threshold_bytes=self._async_shm_io_threshold_bytes,
                    )
                except ValueError as exc:
                    logger.warning("Grammar cache read verification failed; recompiling locally: %s", exc)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError(f"{kind} grammar compilation timed out after {effective_timeout:g}s")

        loop = asyncio.get_running_loop()
        start_job = False
        with self._inflight_lock:
            job = self._inflight.get(key)
            if job is not None and job.loop is loop:
                self._local_coalesced += 1
            else:
                job = _LocalJob(loop=loop, future=loop.create_future())
                self._inflight[key] = job
                start_job = True

        if start_job:
            task = loop.create_task(
                self._run_local_job(
                    key=key,
                    kind=kind,
                    value=value,
                    job=job,
                    compile_fn=compile_fn,
                    cache_enabled=cache_enabled,
                    max_entry_bytes=max_entry_bytes,
                )
            )
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

        try:
            return await asyncio.wait_for(asyncio.shield(job.future), timeout=remaining)
        except asyncio.TimeoutError as exc:
            raise ValueError(f"{kind} grammar compilation timed out after {effective_timeout:g}s") from exc

    async def stats(self) -> Dict[str, int]:
        stats = dict(await self.backend.stats())
        with self._inflight_lock:
            stats["local_singleflight_coalesced"] = self._local_coalesced
        return stats

    def close(self) -> None:
        self._shm_executor.shutdown(wait=True, cancel_futures=True)
        self.backend.close()

    async def _run_local_job(
        self,
        *,
        key: MetaKey,
        kind: str,
        value: str,
        job: _LocalJob,
        compile_fn: Callable[[str, str], bytes],
        cache_enabled: bool,
        max_entry_bytes: int,
    ) -> None:
        loop = asyncio.get_running_loop()
        try:
            payload = await loop.run_in_executor(self._compile_executor, compile_fn, kind, value)
            if not payload:
                raise ValueError("Compiled grammar payload is empty")
            if cache_enabled and len(payload) <= max_entry_bytes:
                await self.backend.write(
                    key,
                    payload,
                    shm_executor=self._shm_executor,
                    async_threshold_bytes=self._async_shm_io_threshold_bytes,
                )
            with self._inflight_lock:
                if self._inflight.get(key) is job:
                    del self._inflight[key]
            if not job.future.done():
                job.future.set_result(payload)
        except Exception as exc:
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


# --- 私有辅助函数与任务结构 ---
async def _read_entry_pages(
    *,
    pool: Optional[GrammarShmPool],
    entry: GrammarCacheEntry,
    verify_fn: Callable[[MetaKey, int], Any],
    shm_executor: Optional[ThreadPoolExecutor],
    async_threshold_bytes: int,
) -> bytes:
    if not entry.exists or entry.key is None or pool is None:
        raise ValueError("Cannot read non-existent grammar cache entry")
    payload = await _run_shm_io(
        func=pool.read,
        kwargs={
            "page_indexes": entry.page_indexes,
            "total_bytes": entry.total_bytes,
        },
        payload_len=entry.total_bytes,
        shm_executor=shm_executor,
        async_threshold_bytes=async_threshold_bytes,
    )
    if not await verify_fn(entry.key, entry.generation):
        raise ValueError(
            f"Grammar cache entry generation changed during read (key={entry.key[:2]}, gen={entry.generation})"
        )
    return payload


async def _write_entry_pages(
    *,
    pool: Optional[GrammarShmPool],
    payload: bytes,
    alloc_fn: Callable[[int], Any],
    release_fn: Callable[[Tuple[int, ...]], Any],
    publish_fn: Callable[[Tuple[int, ...], int, int], Any],
    shm_executor: Optional[ThreadPoolExecutor],
    async_threshold_bytes: int,
) -> bool:
    total_bytes = len(payload)
    if total_bytes <= 0 or pool is None:
        return False
    page_count = (total_bytes + pool.page_size - 1) // pool.page_size
    try:
        page_indexes, generation = await alloc_fn(page_count)
        if not page_indexes:
            return False
        try:
            await _run_shm_io(
                func=pool.write,
                kwargs={
                    "page_indexes": page_indexes,
                    "payload": payload,
                },
                payload_len=total_bytes,
                shm_executor=shm_executor,
                async_threshold_bytes=async_threshold_bytes,
            )
        except BaseException:
            await release_fn(page_indexes)
            raise
        return bool(await publish_fn(page_indexes, total_bytes, generation))
    except (ServerBusyError, ValueError, RuntimeError) as exc:
        logger.warning("Skipping shared grammar cache write: %s", exc)
        return False


async def _run_shm_io(
    *,
    func: Callable[..., Any],
    kwargs: Dict[str, Any],
    payload_len: int,
    shm_executor: Optional[ThreadPoolExecutor],
    async_threshold_bytes: int,
) -> Any:
    if shm_executor is not None and payload_len >= async_threshold_bytes:
        return await asyncio.get_running_loop().run_in_executor(shm_executor, lambda: func(**kwargs))
    return func(**kwargs)


@dataclass
class _LocalJob:
    # 创建该单飞任务的 asyncio 事件循环，确保仅在同事件循环内合并等待者
    loop: asyncio.AbstractEventLoop
    # 承载编译结果或异常的 Future，等待者通过 asyncio.shield 共享结果并隔离取消
    future: asyncio.Future
