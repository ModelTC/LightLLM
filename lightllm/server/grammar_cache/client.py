"""Minimal RPyC client for the node-wide ``GrammarMetadataServer`` (``allow_pickle=False``)."""

import asyncio
import os
import threading
from typing import Dict, Optional, Tuple
import uuid

from rpyc.utils.classic import obtain
from rpyc.utils.factory import unix_connect

from lightllm.utils.error_utils import ServerBusyError
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_grammar_cache_unix_socket_address

from .metadata_store import MetaKey

logger = init_logger(__name__)

# Intra-node RPyC runs inside the trusted domain; use a generous timeout and fail fast on transport errors.
RPC_TIMEOUT_SECONDS = 150


class GrammarMetadataClient:
    """Thread-safe async-friendly RPyC client for grammar LRU metadata and SHM write registration."""

    def __init__(
        self,
        socket_address: Optional[bytes] = None,
        *,
        worker_id: Optional[str] = None,
        rpc_timeout_s: float = RPC_TIMEOUT_SECONDS,
    ):
        self.socket_address = socket_address if socket_address is not None else get_grammar_cache_unix_socket_address()
        self.worker_id = worker_id or f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.rpc_timeout_s = float(rpc_timeout_s)
        self._lock = threading.Lock()
        self._connection = None

    async def lookup(self, key: MetaKey) -> Tuple[str, Optional[tuple]]:
        return await asyncio.to_thread(self._call, "lookup", *key)

    async def register_write(self, key: MetaKey, payload_len: int) -> Tuple[str, Optional[tuple]]:
        status, data = await asyncio.to_thread(self._call, "register_write", self.worker_id, *key, int(payload_len))
        if status == "busy":
            code, msg = data
            raise ServerBusyError(msg, status_code=int(code))
        return (status, data)

    async def commit_write(self, entry_id: int, write_token: str) -> Tuple[str, Optional[tuple]]:
        return await asyncio.to_thread(self._call, "commit_write", self.worker_id, int(entry_id), write_token)

    async def abort_write(self, entry_id: int, write_token: str) -> bool:
        return bool(await asyncio.to_thread(self._call, "abort_write", self.worker_id, int(entry_id), write_token))

    async def lookup_validated(self, key: MetaKey) -> bool:
        return bool(await asyncio.to_thread(self._call, "lookup_validated", *key))

    async def record_validated(self, key: MetaKey) -> None:
        await asyncio.to_thread(self._call, "record_validated", *key)

    async def stats(self) -> Dict[str, int]:
        return dict(await asyncio.to_thread(self._call, "stats"))

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                try:
                    self._connection.close()
                except Exception:
                    pass
                self._connection = None

    def _call(self, method: str, *args):
        with self._lock:
            try:
                if self._connection is None or self._connection.closed:
                    self._connection = unix_connect(
                        self.socket_address,
                        config={"allow_pickle": False, "sync_request_timeout": self.rpc_timeout_s},
                    )
                return obtain(getattr(self._connection.root, method)(*args))
            except Exception as exc:
                logger.exception(
                    "grammar cache rpyc call failed, method=%s, address=%r: %s",
                    method,
                    self.socket_address,
                    exc,
                )
                os._exit(1)
