"""RPyC metadata LRU server for shared XGrammar POSIX SHM artifacts."""

import threading
from typing import Any, Optional, Set, Tuple

import rpyc
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer

from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_grammar_cache_unix_socket_address

from .metadata_store import GrammarMetadataStore, create_grammar_metadata_store

logger = init_logger(__name__)


@rpyc.service
class GrammarMetadataService(rpyc.Service):
    """RPyC RPC facade delegating metadata ops to ``GrammarMetadataStore`` with disconnect lease cleanup."""

    def __init__(self, store: GrammarMetadataStore):
        self.store = store
        self._writes_lock = threading.Lock()
        self._active_writes: Set[Tuple[str, int, str]] = set()
        self._disconnected = False

    def on_disconnect(self, conn: Any) -> None:
        """Reclaim any uncommitted SHM writes owned by this connection immediately on disconnect."""
        with self._writes_lock:
            self._disconnected = True
            pending = list(self._active_writes)
            self._active_writes.clear()
        for worker_id, entry_id, write_token in pending:
            self.store.abort_write(worker_id=worker_id, entry_id=entry_id, write_token=write_token)

    @rpyc.exposed
    def lookup(self, version: str, kind: str, value: str):
        version, kind, value = obtain((version, kind, value))
        return self.store.lookup((version, kind, value))

    @rpyc.exposed
    def register_write(self, worker_id: str, version: str, kind: str, value: str, payload_len: int):
        worker_id, version, kind, value, payload_len = obtain((worker_id, version, kind, value, payload_len))
        try:
            status, data = self.store.register_write(
                worker_id=worker_id, key=(version, kind, value), payload_len=int(payload_len)
            )
        except ServerBusyError as exc:
            return ("busy", (int(exc.status_code), exc.message))
        if status == "write" and data is not None:
            entry_id, write_token = data
            with self._writes_lock:
                disconnected = self._disconnected
                if not disconnected:
                    self._active_writes.add((worker_id, int(entry_id), write_token))
            if disconnected:
                self.store.abort_write(worker_id=worker_id, entry_id=int(entry_id), write_token=write_token)
                return ("expired", None)
        return (status, data)

    @rpyc.exposed
    def commit_write(self, worker_id: str, entry_id: int, write_token: str):
        worker_id, entry_id, write_token = obtain((worker_id, entry_id, write_token))
        lease = (worker_id, int(entry_id), write_token)
        with self._writes_lock:
            self._active_writes.discard(lease)
        return self.store.commit_write(worker_id=worker_id, entry_id=lease[1], write_token=write_token)

    @rpyc.exposed
    def abort_write(self, worker_id: str, entry_id: int, write_token: str) -> bool:
        worker_id, entry_id, write_token = obtain((worker_id, entry_id, write_token))
        lease = (worker_id, int(entry_id), write_token)
        with self._writes_lock:
            self._active_writes.discard(lease)
        return self.store.abort_write(worker_id=worker_id, entry_id=lease[1], write_token=write_token)

    @rpyc.exposed
    def lookup_validated(self, version: str, kind: str, value: str) -> bool:
        version, kind, value = obtain((version, kind, value))
        return self.store.lookup_validated((version, kind, value))

    @rpyc.exposed
    def record_validated(self, version: str, kind: str, value: str) -> None:
        version, kind, value = obtain((version, kind, value))
        self.store.record_validated((version, kind, value))

    @rpyc.exposed
    def stats(self):
        return tuple(sorted(self.store.stats().items()))


class GrammarMetadataServer:
    """Hosts ``GrammarMetadataService`` over an abstract Unix socket with a write-timeout reaper."""

    def __init__(
        self,
        store: GrammarMetadataStore,
        socket_address: Optional[bytes] = None,
        *,
        reap_interval_s: Optional[float] = None,
    ):
        self.store = store
        self.socket_address = socket_address if socket_address is not None else get_grammar_cache_unix_socket_address()
        default_reap = min(5.0, max(0.05, store.write_timeout_s / 4.0))
        self.reap_interval_s = default_reap if reap_interval_s is None else max(0.02, float(reap_interval_s))
        self._stop_event = threading.Event()
        self._reaper_thread: Optional[threading.Thread] = None
        self._server: Optional[ThreadedServer] = None

    def close(self) -> None:
        self._stop_event.set()
        if self._reaper_thread is not None:
            self._reaper_thread.join(timeout=2.0)
            self._reaper_thread = None
        if self._server is not None:
            self._server.close()
            self._server = None
        self.store.shutdown()

    def _build_server(self) -> None:
        if self._server is not None:
            return
        store = self.store

        # Instantiate one service per connection so on_disconnect only aborts that client's leases.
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
        logger.info("GrammarMetadataServer listening (validate_only=%s)", self.store.validate_only)

    def _start_reaper(self) -> None:
        if self._reaper_thread is not None:
            return

        def _reap_loop() -> None:
            while not self._stop_event.wait(self.reap_interval_s):
                try:
                    self.store.sweep_expired_writes()
                except Exception:
                    logger.exception("Grammar SHM write-timeout reaper failed")

        self._reaper_thread = threading.Thread(target=_reap_loop, name="grammar-shm-reaper", daemon=True)
        self._reaper_thread.start()


def start_grammar_cache_server(args: Any, pipe_writer: Any) -> None:
    """Process entrypoint launched by ``process_manager.start_submodule_processes``."""
    import setproctitle

    from lightllm.utils.envs_utils import get_unique_server_name
    from lightllm.utils.graceful_utils import graceful_registry
    from lightllm.utils.process_check import start_parent_check_thread

    start_parent_check_thread()
    graceful_registry("start_grammar_cache_server")
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::grammar_cache_server")

    # Metadata-only service never imports xgrammar or loads the tokenizer.
    # Lifecycle is governed by the launcher (via graceful_registry) rather than closing RPyC inside a signal handler.
    server = GrammarMetadataServer(create_grammar_metadata_store(args))
    server._build_server()
    server._start_reaper()
    pipe_writer.send("init ok")
    try:
        server._server.start()
    finally:
        server.close()
