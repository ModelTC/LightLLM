"""托管 4 KiB 分页语法 SHM 池的 RPyC 元数据 LRU 服务端与内存元数据存储。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Any, Dict, Optional, Set, Tuple

import rpyc
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer

from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_grammar_cache_unix_socket_address
from lightllm.utils.shm_utils import get_service_shm_name

from .shm_pool import GrammarShmPool, ShmPageManager

logger = init_logger(__name__)

MetaKey = Tuple[str, str, str]  # (serialization_version, kind, value)


class GrammarMetadataStore:
    """基于 4 KiB 分页 SHM 池的内存 LRU 元数据存储（仅受总池容量与单条上限约束）。"""

    def __init__(
        self,
        *,
        max_total_shm_bytes: int = 512 * 1024 * 1024,
        max_entry_bytes: int = 32 * 1024 * 1024,
        page_size: int = 4096,
        pool_shm_name: str = "grammar_cache_pool",
    ):
        assert page_size >= 4096, f"page_size must be >= 4096, got {page_size}"
        assert max_total_shm_bytes >= 0, f"max_total_shm_bytes must be non-negative, got {max_total_shm_bytes}"
        assert max_entry_bytes >= 0, f"max_entry_bytes must be non-negative, got {max_entry_bytes}"
        self.page_size = int(page_size)

        self._lock = threading.RLock()
        self._resident: OrderedDict[MetaKey, _Entry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._shm_rejects = 0

        self._pool_bytes = 0
        self.pool_shm_name = ""
        self._pool: Optional[GrammarShmPool] = None
        num_pages = int(max_total_shm_bytes) // self.page_size
        if num_pages > 0 and max_entry_bytes > 0:
            self._pool_bytes = num_pages * self.page_size
            self.pool_shm_name = get_service_shm_name(pool_shm_name)
            self._pool = GrammarShmPool.create(
                pool_name=self.pool_shm_name,
                pool_bytes=self._pool_bytes,
                page_size=self.page_size,
            )

        self._page_manager = ShmPageManager(num_pages if self._pool is not None else 0)
        self._max_entry_bytes = min(int(max_entry_bytes), self._pool_bytes) if self._pool_bytes > 0 else 0

    @property
    def pool(self) -> Optional[GrammarShmPool]:
        return self._pool

    def pool_info(self) -> Tuple[str, int]:
        """返回 ``(pool_shm_name, page_size)``，供客户端启动时挂载一次。"""
        return (self.pool_shm_name, self.page_size)

    def query(self, key: MetaKey) -> Tuple[bool, Tuple[int, ...], int, int]:
        """查询 LRU 中的 ``key``，返回 ``(exists, page_indexes, total_bytes, generation)``。"""
        with self._lock:
            entry = self._resident.get(key)
            if entry is None:
                self._misses += 1
                return (False, (), 0, 0)
            self._resident.move_to_end(key)
            self._hits += 1
            return (True, entry.page_indexes, entry.total_bytes, entry.generation)

    def verify_generation(self, key: MetaKey, generation: int) -> bool:
        """在本地 SHM 读取完成后确认 ``key`` 仍驻留且单调递增 ``generation`` 未变。"""
        expected_generation = int(generation)
        with self._lock:
            entry = self._resident.get(key)
            return entry is not None and entry.generation == expected_generation

    def alloc_pages(self, page_count: int) -> Tuple[Tuple[int, ...], int]:
        """申请 ``page_count`` 个 4 KiB 页并返回 ``(page_indexes, generation)``；跳过缓存时返回 ``((), 0)``。"""
        page_count = int(page_count)
        assert page_count > 0, f"page_count must be positive, got {page_count}"
        max_entry_pages = (self._max_entry_bytes + self.page_size - 1) // self.page_size
        if self._pool_bytes <= 0 or page_count > max_entry_pages:
            return ((), 0)

        with self._lock:
            while self._resident and self._page_manager.free_count < page_count:
                _, evicted = self._resident.popitem(last=False)
                self._page_manager.release(evicted.page_indexes)
            page_indexes, generation = self._page_manager.alloc(page_count)
            if not page_indexes:
                self._shm_rejects += 1
                raise ServerBusyError(
                    f"Grammar SHM pool full: need {page_count} pages, "
                    f"{self._page_manager.free_count}/{self._page_manager.num_pages} free",
                    status_code=503,
                )
            return (page_indexes, generation)

    def publish(
        self,
        *,
        key: MetaKey,
        page_indexes: Tuple[int, ...],
        total_bytes: int,
        generation: int,
    ) -> bool:
        """将已写入的 ``page_indexes`` 及 ``alloc_pages`` 返回的 ``generation`` 发布进常驻 LRU。"""
        pages = tuple(int(p) for p in page_indexes)
        total_bytes = int(total_bytes)
        gen = int(generation)
        with self._lock:
            expected_pages = (total_bytes + self.page_size - 1) // self.page_size if total_bytes > 0 else 0
            if (
                self._pool_bytes <= 0
                or total_bytes <= 0
                or total_bytes > self._max_entry_bytes
                or len(pages) != expected_pages
            ):
                self._page_manager.release(pages)
                return False

            old = self._resident.pop(key, None)
            if old is not None:
                self._page_manager.release(old.page_indexes)
            self._resident[key] = _Entry(
                key=key,
                page_indexes=pages,
                total_bytes=total_bytes,
                generation=gen,
            )
            self._resident.move_to_end(key)
            return True

    def release_pages(self, page_indexes: Tuple[int, ...]) -> None:
        """将未发布的页面归还到空闲页栈（写失败或客户端断连清理）。"""
        with self._lock:
            self._page_manager.release(page_indexes)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "resident_items": len(self._resident),
                "resident_bytes": sum(entry.total_bytes for entry in self._resident.values()),
                "shm_rejects": self._shm_rejects,
                "free_pages": self._page_manager.free_count,
                "total_pages": self._page_manager.num_pages,
                "page_size": self.page_size,
            }

    def shutdown(self) -> None:
        with self._lock:
            self._resident.clear()
            self._page_manager.clear()
            self._pool = None
            self.pool_shm_name = ""
            self._pool_bytes = 0


@rpyc.service
class GrammarMetadataService(rpyc.Service):
    """暴露元数据查询、页申请、发布与断连回收的 RPyC RPC 门面。"""

    def __init__(self, store: GrammarMetadataStore):
        self.store = store
        self._pages_lock = threading.Lock()
        self._uncommitted_pages: Set[int] = set()
        self._disconnected = False

    def on_disconnect(self, conn: Any) -> None:
        """连接断开时立即归还该连接尚未发布的页面。"""
        with self._pages_lock:
            self._disconnected = True
            pending = tuple(self._uncommitted_pages)
            self._uncommitted_pages.clear()
        if pending:
            self.store.release_pages(pending)

    @rpyc.exposed
    def pool_info(self) -> Tuple[str, int]:
        return self.store.pool_info()

    @rpyc.exposed
    def query(self, version: str, kind: str, value: str):
        version, kind, value = obtain((version, kind, value))
        return self.store.query((version, kind, value))

    @rpyc.exposed
    def verify_generation(self, version: str, kind: str, value: str, generation: int) -> bool:
        version, kind, value, generation = obtain((version, kind, value, generation))
        return self.store.verify_generation((version, kind, value), int(generation))

    @rpyc.exposed
    def alloc_pages(self, page_count: int):
        page_count = int(obtain(page_count))
        try:
            page_indexes, generation = self.store.alloc_pages(page_count)
        except ServerBusyError as exc:
            return ("busy", (int(exc.status_code), exc.message))
        if page_indexes:
            with self._pages_lock:
                disconnected = self._disconnected
                if not disconnected:
                    self._uncommitted_pages.update(page_indexes)
            if disconnected:
                self.store.release_pages(page_indexes)
                return ("ok", ((), 0))
        return ("ok", (page_indexes, generation))

    @rpyc.exposed
    def publish(self, version: str, kind: str, value: str, page_indexes, total_bytes: int, generation: int) -> bool:
        version, kind, value, page_indexes, total_bytes, generation = obtain(
            (version, kind, value, page_indexes, total_bytes, generation)
        )
        pages = tuple(int(p) for p in page_indexes)
        with self._pages_lock:
            self._uncommitted_pages.difference_update(pages)
        return self.store.publish(
            key=(version, kind, value),
            page_indexes=pages,
            total_bytes=int(total_bytes),
            generation=int(generation),
        )

    @rpyc.exposed
    def release_pages(self, page_indexes) -> None:
        pages = tuple(int(p) for p in obtain(page_indexes))
        with self._pages_lock:
            owned = tuple(p for p in pages if p in self._uncommitted_pages)
            self._uncommitted_pages.difference_update(owned)
        if owned:
            self.store.release_pages(owned)

    @rpyc.exposed
    def stats(self):
        return tuple(sorted(self.store.stats().items()))


class GrammarMetadataServer:
    """通过抽象 Unix socket 托管 ``GrammarMetadataService``。"""

    def __init__(self, store: GrammarMetadataStore, socket_address: Optional[bytes] = None):
        self.store = store
        self.socket_address = socket_address if socket_address is not None else get_grammar_cache_unix_socket_address()
        self._server: Optional[ThreadedServer] = None

    def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None
        self.store.shutdown()

    def _build_server(self) -> None:
        if self._server is not None:
            return
        store = self.store

        # 每个连接实例化独立服务对象，确保 on_disconnect 只回收该客户端自己的未发布页面
        class _ConnectionGrammarMetadataService(GrammarMetadataService):
            def __init__(self) -> None:
                super().__init__(store=store)

        self._server = ThreadedServer(
            _ConnectionGrammarMetadataService,
            socket_path=self.socket_address,
            protocol_config={"allow_pickle": False},
        )
        # 在回报就绪前先调用 listen()，避免启动阶段客户端连接与 accept 初始化发生竞态
        self._server._listen()
        logger.info("GrammarMetadataServer listening (pool=%s)", self.store.pool_shm_name)


def start_grammar_cache_server(args: Any, pipe_writer: Any) -> None:
    """由 ``process_manager.start_submodule_processes`` 拉起的独立进程入口。"""
    import setproctitle

    from lightllm.utils.envs_utils import (
        get_grammar_cache_max_entry_bytes,
        get_grammar_cache_max_total_shm_bytes,
        get_unique_server_name,
    )
    from lightllm.utils.graceful_utils import graceful_registry
    from lightllm.utils.process_check import start_parent_check_thread

    _ = args
    start_parent_check_thread()
    graceful_registry("start_grammar_cache_server")
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::grammar_cache_server")

    # 纯元数据服务不导入 xgrammar，也不加载 tokenizer；
    # 生命周期由启动器（graceful_registry）统一管理，不在信号处理器中直接关闭 RPyC
    store = GrammarMetadataStore(
        max_total_shm_bytes=get_grammar_cache_max_total_shm_bytes(),
        max_entry_bytes=get_grammar_cache_max_entry_bytes(),
    )
    server = GrammarMetadataServer(store)
    server._build_server()
    pipe_writer.send("init ok")
    try:
        server._server.start()
    finally:
        server.close()


@dataclass
class _Entry:
    # 缓存逻辑键 (serialization_version, kind, value)，用于在 resident LRU 中索引
    key: MetaKey
    # 该条目在 4 KiB 预分配 SHM 池中占用的页号元组，按数据顺序排列
    page_indexes: Tuple[int, ...]
    # 序列化 JSON UTF-8 实际总字节数（单位：字节）
    total_bytes: int
    # alloc_pages 分配的单调递增版本号（永不复用），用于读后复核防止并发驱逐覆写撕裂
    generation: int
