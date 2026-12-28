"""托管 4 KiB 分页语法 SHM 池的单例 RPyC 元数据 LRU 服务端。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import pickle
import threading
from typing import Any, Optional, Tuple

import rpyc
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer

from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_grammar_cache_unix_socket_address
from lightllm.utils.shm_utils import get_service_shm_name

from .shm_pool import GrammarShmPool, ShmPageManager

logger = init_logger(__name__)

MetaKey = Tuple[str, str]  # (kind, value_sha256)


@rpyc.service
class GrammarMetadataService(rpyc.Service):
    """基于 4 KiB 分页 SHM 池的单例 RPyC 元数据 LRU 服务（内部信任域，不处理断连回收）。"""

    def __init__(
        self,
        *,
        max_total_shm_bytes: int = 512 * 1024 * 1024,
        max_entry_bytes: int = 32 * 1024 * 1024,
        page_size: int = 4096,
        pool_shm_name: str = "grammar_cache_pool",
    ):
        assert page_size >= 4096, f"page_size must be >= 4096, got {page_size}"
        assert max_entry_bytes > 0, f"max_entry_bytes must be positive, got {max_entry_bytes}"
        self.page_size = int(page_size)
        num_pages = int(max_total_shm_bytes) // self.page_size
        assert num_pages > 0, f"max_total_shm_bytes must be >= page_size ({self.page_size}), got {max_total_shm_bytes}"

        self._lock = threading.RLock()
        self._resident: OrderedDict[MetaKey, _Entry] = OrderedDict()
        self._resident_pages = 0
        self._next_alloc_mark_id = 1

        self._pool_bytes = num_pages * self.page_size
        self.pool_shm_name = get_service_shm_name(pool_shm_name)
        self._pool = GrammarShmPool.create(
            pool_name=self.pool_shm_name,
            pool_bytes=self._pool_bytes,
            page_size=self.page_size,
        )
        self._page_manager = ShmPageManager(num_pages)
        self._max_entry_bytes = min(int(max_entry_bytes), self._pool_bytes)

    @property
    def pool(self) -> GrammarShmPool:
        return self._pool

    @rpyc.exposed
    def pool_info(self) -> Tuple[str, int]:
        """返回 ``(pool_shm_name, page_size)``，供客户端启动时挂载一次。"""
        return (self.pool_shm_name, self.page_size)

    @rpyc.exposed
    def query(self, kind: str, value_sha256: str) -> Tuple[bool, bytes, int, int]:
        """查询 LRU 中的 ``(kind, value_sha256)``，返回 ``(exists, packed_pages, total_bytes, alloc_mark_id)``。"""
        key = obtain((kind, value_sha256))
        with self._lock:
            entry = self._resident.get(key)
            if entry is None:
                return (False, b"", 0, 0)
            self._resident.move_to_end(key)
            return (
                True,
                pickle.dumps(entry.page_indexes, protocol=pickle.HIGHEST_PROTOCOL),
                entry.total_bytes,
                entry.alloc_mark_id,
            )

    @rpyc.exposed
    def verify_alloc_mark_id(self, kind: str, value_sha256: str, alloc_mark_id: int) -> bool:
        """在本地 SHM 读取完成后确认 ``(kind, value_sha256)`` 仍驻留且单调递增 ``alloc_mark_id`` 未变。"""
        kind, value_sha256, alloc_mark_id = obtain((kind, value_sha256, alloc_mark_id))
        expected_id = int(alloc_mark_id)
        with self._lock:
            entry = self._resident.get((kind, value_sha256))
            return entry is not None and entry.alloc_mark_id == expected_id

    @rpyc.exposed
    def alloc_pages(self, kind: str, value_sha256: str, total_bytes: int) -> Tuple[str, bytes, int]:
        """按 ``(kind, value_sha256)`` 与 ``total_bytes`` 申请 4 KiB 页。

        返回 ``("ok", packed_pages, alloc_mark_id)`` 或 ``("fail", b"", 0)``（已驻留/超限/空间不足时返回 ``fail``）。
        """
        kind, value_sha256, total_bytes = obtain((kind, value_sha256, total_bytes))
        total_bytes = int(total_bytes)
        if total_bytes <= 0 or total_bytes > self._max_entry_bytes:
            return ("fail", b"", 0)
        page_count = (total_bytes + self.page_size - 1) // self.page_size
        key = (kind, value_sha256)

        with self._lock:
            if key in self._resident:
                self._resident.move_to_end(key)
                return ("fail", b"", 0)
            if self._page_manager.free_count + self._resident_pages < page_count:
                return ("fail", b"", 0)
            while self._resident and self._page_manager.free_count < page_count:
                _, evicted = self._resident.popitem(last=False)
                self._resident_pages -= len(evicted.page_indexes)
                self._page_manager.release(evicted.page_indexes)
            page_indexes = self._page_manager.alloc(page_count)
            if not page_indexes:
                return ("fail", b"", 0)
            alloc_mark_id = self._next_alloc_mark_id
            self._next_alloc_mark_id += 1
            return ("ok", pickle.dumps(page_indexes, protocol=pickle.HIGHEST_PROTOCOL), alloc_mark_id)

    @rpyc.exposed
    def publish(
        self,
        kind: str,
        value_sha256: str,
        packed_pages: bytes,
        total_bytes: int,
        alloc_mark_id: int,
    ) -> bool:
        """将已写入的 ``packed_pages`` 及 ``alloc_pages`` 返回的 ``alloc_mark_id`` 发布进常驻 LRU。"""
        kind, value_sha256, packed_pages, total_bytes, alloc_mark_id = obtain(
            (kind, value_sha256, packed_pages, total_bytes, alloc_mark_id)
        )
        pages = pickle.loads(packed_pages) if packed_pages else ()
        total_bytes = int(total_bytes)
        mark_id = int(alloc_mark_id)
        with self._lock:
            if total_bytes <= 0 or total_bytes > self._max_entry_bytes:
                self._page_manager.release(pages)
                return False
            expected_pages = (total_bytes + self.page_size - 1) // self.page_size
            if len(pages) != expected_pages:
                self._page_manager.release(pages)
                return False

            key = (kind, value_sha256)
            if key in self._resident:
                # 同 key 对应不可变语法产物，保留既有常驻条目与 alloc_mark_id，避免打断在途读者复核
                self._page_manager.release(pages)
                self._resident.move_to_end(key)
                return True
            self._resident[key] = _Entry(
                page_indexes=pages,
                total_bytes=total_bytes,
                alloc_mark_id=mark_id,
            )
            self._resident_pages += len(pages)
            return True

    def create_server(self, socket_address: Optional[bytes] = None) -> ThreadedServer:
        """创建并开始监听绑定当前单例服务的抽象 Unix socket RPyC 服务端。"""
        addr = socket_address if socket_address is not None else get_grammar_cache_unix_socket_address()
        server = ThreadedServer(
            self,
            socket_path=addr,
            protocol_config={"allow_pickle": False},
        )
        # 在回报就绪前先调用 listen()，避免启动阶段客户端连接与 accept 初始化发生竞态
        server._listen()
        logger.info("GrammarMetadataService listening (pool=%s)", self.pool_shm_name)
        return server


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
    service = GrammarMetadataService(
        max_total_shm_bytes=get_grammar_cache_max_total_shm_bytes(),
        max_entry_bytes=get_grammar_cache_max_entry_bytes(),
    )
    server = service.create_server()
    pipe_writer.send("init ok")
    try:
        server.start()
    finally:
        server.close()


@dataclass
class _Entry:
    # 该条目在 4 KiB 预分配 SHM 池中占用的页号元组，供 query 序列化返回与淘汰归还空闲页栈使用
    page_indexes: Tuple[int, ...]
    # 序列化 JSON UTF-8 实际总字节数（单位：字节）
    total_bytes: int
    # alloc_pages 分配的单调递增标记 ID（永不复用），用于读后复核防止并发驱逐覆写撕裂
    alloc_mark_id: int
