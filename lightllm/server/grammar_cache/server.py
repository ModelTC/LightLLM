"""RPyC metadata LRU server for shared XGrammar POSIX SHM artifacts."""

import signal
import threading
from typing import Any, Optional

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
    """Stateless RPyC RPC facade delegating microsecond metadata ops to ``GrammarMetadataStore``."""

    def __init__(self, store: GrammarMetadataStore):
        self.store = store

    @rpyc.exposed
    def lookup(self, version: str, kind: str, value: str):
        version, kind, value = obtain((version, kind, value))
        return self.store.lookup((version, kind, value))

    @rpyc.exposed
    def register_write(self, worker_id: str, version: str, kind: str, value: str, payload_len: int):
        worker_id, version, kind, value, payload_len = obtain((worker_id, version, kind, value, payload_len))
        try:
            return self.store.register_write(
                worker_id=worker_id, key=(version, kind, value), payload_len=int(payload_len)
            )
        except ServerBusyError as exc:
            return ("busy", (int(exc.status_code), exc.message))

    @rpyc.exposed
    def commit_write(self, worker_id: str, entry_id: int, write_token: str):
        worker_id, entry_id, write_token = obtain((worker_id, entry_id, write_token))
        return self.store.commit_write(worker_id=worker_id, entry_id=int(entry_id), write_token=write_token)

    @rpyc.exposed
    def abort_write(self, worker_id: str, entry_id: int, write_token: str) -> bool:
        worker_id, entry_id, write_token = obtain((worker_id, entry_id, write_token))
        return self.store.abort_write(worker_id=worker_id, entry_id=int(entry_id), write_token=write_token)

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

    def start_background(self) -> None:
        self._build_server()
        self._start_reaper()
        threading.Thread(target=self._server.start, name="grammar-meta-rpyc", daemon=True).start()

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
        self._server = ThreadedServer(
            GrammarMetadataService(self.store),
            socket_path=self.socket_address,
            protocol_config={"allow_pickle": False},
        )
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
    server = GrammarMetadataServer(create_grammar_metadata_store(args))

    def _handle_signal(signum: int, frame: Any) -> None:
        if server._server is not None:
            server._server.close()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handle_signal)

    server._build_server()
    server._start_reaper()
    pipe_writer.send("init ok")
    try:
        server._server.start()
    finally:
        server.close()
