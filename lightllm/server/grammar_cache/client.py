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
from lightllm.utils.shm_utils import create_or_link_shm

from .metadata_store import GrammarMetadataStore, MetaKey
from .shm_io import read_pages_with_md5, write_pages_with_md5

logger = init_logger(__name__)

# Intra-node RPyC runs inside the trusted domain; keep one long connection with a generous timeout and fail fast.
RPC_TIMEOUT_SECONDS = 150


@dataclass
class GrammarCacheEntry:
    # 是否命中缓存条目（False 时其余字段为空或 0）
    exists: bool
    # 该条目在 4 KiB 预分配 SHM 池中占用的页面索引元组，按数据顺序排列
    page_indexes: Tuple[int, ...] = ()
    # 序列化语法数据的实际总字节数（单位：字节）
    total_bytes: int = 0
    # 与 page_indexes 一一对应的每页有效数据 MD5 摘要元组（16B bytes）
    page_digests: Tuple[bytes, ...] = ()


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
        self._pool_shm = (
            create_or_link_shm(name=self.pool_shm_name, expected_size=-1, force_mode="link")
            if self.pool_shm_name
            else None
        )

    async def query(self, key: MetaKey) -> GrammarCacheEntry:
        """Query metadata LRU and return page layout plus per-page MD5 digests."""
        exists, page_indexes, total_bytes, page_digests = await asyncio.to_thread(self._call, "query", *key)
        if not exists:
            return GrammarCacheEntry(exists=False)
        return GrammarCacheEntry(
            exists=True,
            page_indexes=tuple(page_indexes),
            total_bytes=int(total_bytes),
            page_digests=tuple(page_digests),
        )

    async def read(
        self,
        entry: GrammarCacheEntry,
        shm_executor: Optional[ThreadPoolExecutor] = None,
        async_threshold_bytes: int = 1024 * 1024,
    ) -> bytes:
        """Read ``entry`` from local SHM and verify per-page MD5 digests; raises ``ValueError`` on mismatch."""
        return await _read_entry_pages(
            shm_buf=self._pool_shm.buf if self._pool_shm is not None else None,
            entry=entry,
            page_size=self.page_size,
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
        """Allocate pages, write locally with per-page MD5, and publish into the server LRU (best-effort)."""

        def _alloc(page_count: int) -> Tuple[int, ...]:
            status, pages = self._call("alloc_pages", page_count)
            if status == "busy":
                code, msg = pages
                raise ServerBusyError(msg, status_code=int(code))
            return tuple(pages)

        return await _write_entry_pages(
            shm_buf=self._pool_shm.buf if self._pool_shm is not None else None,
            page_size=self.page_size,
            payload=payload,
            alloc_fn=lambda page_count: asyncio.to_thread(_alloc, page_count),
            release_fn=lambda pages: asyncio.to_thread(self._call, "release_pages", pages),
            publish_fn=lambda pages, total, digests: asyncio.to_thread(
                self._call, "publish", *key, pages, total, digests
            ),
            shm_executor=shm_executor,
            async_threshold_bytes=async_threshold_bytes,
        )

    async def stats(self) -> Dict[str, int]:
        return dict(await asyncio.to_thread(self._call, "stats"))

    def close(self) -> None:
        with self._lock:
            if self._pool_shm is not None:
                try:
                    self._pool_shm.close()
                except Exception:
                    pass
                self._pool_shm = None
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
        exists, page_indexes, total_bytes, page_digests = self.store.query(key)
        if not exists:
            return GrammarCacheEntry(exists=False)
        return GrammarCacheEntry(
            exists=True,
            page_indexes=page_indexes,
            total_bytes=total_bytes,
            page_digests=page_digests,
        )

    async def read(
        self,
        entry: GrammarCacheEntry,
        shm_executor: Optional[ThreadPoolExecutor] = None,
        async_threshold_bytes: int = 1024 * 1024,
    ) -> bytes:
        return await _read_entry_pages(
            shm_buf=self.store.pool_buf,
            entry=entry,
            page_size=self.store.page_size,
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
        async def _alloc(page_count: int) -> Tuple[int, ...]:
            return self.store.alloc_pages(page_count)

        async def _release(pages: Tuple[int, ...]) -> None:
            self.store.release_pages(pages)

        async def _publish(pages: Tuple[int, ...], total: int, digests: Tuple[bytes, ...]) -> bool:
            return self.store.publish(key=key, page_indexes=pages, total_bytes=total, page_digests=digests)

        return await _write_entry_pages(
            shm_buf=self.store.pool_buf,
            page_size=self.store.page_size,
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
    """Coordinates query/read (soft MD5 fallback), SHM I/O offloading, and local singleflight compilation."""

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
    shm_buf: Optional[memoryview],
    entry: GrammarCacheEntry,
    page_size: int,
    shm_executor: Optional[ThreadPoolExecutor],
    async_threshold_bytes: int,
) -> bytes:
    if not entry.exists or shm_buf is None:
        raise ValueError("Cannot read non-existent grammar cache entry")
    return await _run_shm_io(
        func=read_pages_with_md5,
        kwargs={
            "shm_buf": shm_buf,
            "page_indexes": entry.page_indexes,
            "total_bytes": entry.total_bytes,
            "page_digests": entry.page_digests,
            "page_size": page_size,
        },
        payload_len=entry.total_bytes,
        shm_executor=shm_executor,
        async_threshold_bytes=async_threshold_bytes,
    )


async def _write_entry_pages(
    *,
    shm_buf: Optional[memoryview],
    page_size: int,
    payload: bytes,
    alloc_fn: Callable[[int], Any],
    release_fn: Callable[[Tuple[int, ...]], Any],
    publish_fn: Callable[[Tuple[int, ...], int, Tuple[bytes, ...]], Any],
    shm_executor: Optional[ThreadPoolExecutor],
    async_threshold_bytes: int,
) -> bool:
    total_bytes = len(payload)
    if total_bytes <= 0 or shm_buf is None:
        return False
    page_count = (total_bytes + page_size - 1) // page_size
    try:
        page_indexes = await alloc_fn(page_count)
        if not page_indexes:
            return False
        try:
            page_digests = await _run_shm_io(
                func=write_pages_with_md5,
                kwargs={
                    "shm_buf": shm_buf,
                    "page_indexes": page_indexes,
                    "payload": payload,
                    "page_size": page_size,
                },
                payload_len=total_bytes,
                shm_executor=shm_executor,
                async_threshold_bytes=async_threshold_bytes,
            )
        except BaseException:
            await release_fn(page_indexes)
            raise
        return bool(await publish_fn(page_indexes, total_bytes, page_digests))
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
