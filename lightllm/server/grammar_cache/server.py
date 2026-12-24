"""RPyC metadata LRU server hosting the pre-allocated 4 KiB-paged grammar SHM arena."""

import threading
from typing import Any, Optional, Set, Tuple

import rpyc
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer

from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_grammar_cache_unix_socket_address

from .metadata_store import GrammarMetadataStore
from .page_manager import compress_page_runs, iter_pages

logger = init_logger(__name__)


@rpyc.service
class GrammarMetadataService(rpyc.Service):
    """RPyC RPC facade exposing metadata query, page allocation, publish, and disconnect cleanup."""

    def __init__(self, store: GrammarMetadataStore):
        self.store = store
        self._pages_lock = threading.Lock()
        self._uncommitted_pages: Set[int] = set()
        self._disconnected = False

    def on_disconnect(self, conn: Any) -> None:
        """Immediately return any unpublished pages owned by this connection when it disconnects."""
        with self._pages_lock:
            self._disconnected = True
            pending = tuple(self._uncommitted_pages)
            self._uncommitted_pages.clear()
        if pending:
            self.store.release_pages(compress_page_runs(pending))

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
            page_runs, generation = self.store.alloc_pages(page_count)
        except ServerBusyError as exc:
            return ("busy", (int(exc.status_code), exc.message))
        if page_runs:
            pages = list(iter_pages(page_runs))
            with self._pages_lock:
                disconnected = self._disconnected
                if not disconnected:
                    self._uncommitted_pages.update(pages)
            if disconnected:
                self.store.release_pages(page_runs)
                return ("ok", ((), 0))
        return ("ok", (page_runs, generation))

    @rpyc.exposed
    def publish(self, version: str, kind: str, value: str, page_runs, total_bytes: int, generation: int) -> bool:
        version, kind, value, page_runs, total_bytes, generation = obtain(
            (version, kind, value, page_runs, total_bytes, generation)
        )
        runs = tuple((int(start), int(count)) for start, count in page_runs)
        with self._pages_lock:
            self._uncommitted_pages.difference_update(iter_pages(runs))
        return self.store.publish(
            key=(version, kind, value),
            page_runs=runs,
            total_bytes=int(total_bytes),
            generation=int(generation),
        )

    @rpyc.exposed
    def release_pages(self, page_runs) -> None:
        runs = tuple((int(start), int(count)) for start, count in obtain(page_runs))
        with self._pages_lock:
            owned = [p for p in iter_pages(runs) if p in self._uncommitted_pages]
            self._uncommitted_pages.difference_update(owned)
        if owned:
            self.store.release_pages(compress_page_runs(owned))

    @rpyc.exposed
    def stats(self):
        return tuple(sorted(self.store.stats().items()))


class GrammarMetadataServer:
    """Hosts ``GrammarMetadataService`` over an abstract Unix socket."""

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

        # Instantiate one service per connection so on_disconnect only releases that client's unpublished pages.
        class _ConnectionGrammarMetadataService(GrammarMetadataService):
            def __init__(self) -> None:
                super().__init__(store=store)

        self._server = ThreadedServer(
            _ConnectionGrammarMetadataService,
            socket_path=self.socket_address,
            protocol_config={"allow_pickle": False},
        )
        # Call listen() before signalling readiness so clients connecting at startup cannot race with accept setup.
        self._server._listen()
        logger.info("GrammarMetadataServer listening (pool=%s)", self.store.pool_shm_name)


def start_grammar_cache_server(args: Any, pipe_writer: Any) -> None:
    """Process entrypoint launched by ``process_manager.start_submodule_processes``."""
    import setproctitle

    from lightllm.utils.envs_utils import (
        get_grammar_cache_max_bytes,
        get_grammar_cache_max_entry_bytes,
        get_grammar_cache_max_items,
        get_grammar_cache_max_total_shm_bytes,
        get_grammar_shm_reserve_bytes,
        get_unique_server_name,
    )
    from lightllm.utils.graceful_utils import graceful_registry
    from lightllm.utils.process_check import start_parent_check_thread

    _ = args
    start_parent_check_thread()
    graceful_registry("start_grammar_cache_server")
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::grammar_cache_server")

    # Metadata-only service never imports xgrammar or loads the tokenizer.
    # Lifecycle is governed by the launcher (via graceful_registry) rather than closing RPyC inside a signal handler.
    store = GrammarMetadataStore(
        max_items=get_grammar_cache_max_items(),
        max_cache_bytes=get_grammar_cache_max_bytes(),
        max_entry_bytes=get_grammar_cache_max_entry_bytes(),
        max_total_shm_bytes=get_grammar_cache_max_total_shm_bytes(),
        shm_reserve_bytes=get_grammar_shm_reserve_bytes(),
    )
    server = GrammarMetadataServer(store)
    server._build_server()
    pipe_writer.send("init ok")
    try:
        server._server.start()
    finally:
        server.close()
