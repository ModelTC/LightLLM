"""托管 4 KiB 分页语法 SHM 池的 RPyC 元数据 LRU 服务端。"""

import threading
from typing import Any, Optional, Set, Tuple

import rpyc
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer

from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_grammar_cache_unix_socket_address

from .metadata_store import GrammarMetadataStore

logger = init_logger(__name__)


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
        get_grammar_cache_max_bytes,
        get_grammar_cache_max_entry_bytes,
        get_grammar_cache_max_items,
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
        max_items=get_grammar_cache_max_items(),
        max_cache_bytes=get_grammar_cache_max_bytes(),
        max_entry_bytes=get_grammar_cache_max_entry_bytes(),
        max_total_shm_bytes=get_grammar_cache_max_total_shm_bytes(),
    )
    server = GrammarMetadataServer(store)
    server._build_server()
    pipe_writer.send("init ok")
    try:
        server._server.start()
    finally:
        server.close()
