"""Worker-side access to PD node dispatch statistics."""

import asyncio
import threading
import time

from rpyc.utils.classic import obtain
from rpyc.utils.factory import unix_connect

from lightllm.server.pd_io_struct import PD_Client_Obj
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_pd_master_unix_socket_address
from ..async_utils import await_cancellation_safe

RPC_TIMEOUT_SECONDS = 5
RECONNECT_COOLDOWN_SECONDS = 1.0
ERROR_LOG_INTERVAL_SECONDS = 30.0
logger = init_logger(__name__)


class LocalPDNodeStats:
    """Keep dispatch statistics on the worker's node objects."""

    async def update_dispatched_info(self, p_nodes: list[PD_Client_Obj]) -> None:
        return

    async def add_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        p_node.dispatched_prompt_chars += chars
        p_node.dispatched_req_num += req_num

    async def sub_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        p_node.dispatched_prompt_chars = max(0, p_node.dispatched_prompt_chars - chars)
        p_node.dispatched_req_num = max(0, p_node.dispatched_req_num - req_num)


class RemotePDNodeStats:
    """Share dispatch statistics between PD master workers through RPyC."""

    def __init__(self):
        self.socket_path = get_pd_master_unix_socket_address("pd_node_stats")
        self.lock = threading.Lock()
        self.async_lock = asyncio.Lock()
        self.connection = None
        self._next_reconnect_time = 0.0
        self._last_error_log_time = 0.0
        self._suppressed_error_count = 0
        self._connect_locked()

    def _connect_locked(self) -> None:
        conn = None
        try:
            conn = unix_connect(
                self.socket_path,
                config={
                    "sync_request_timeout": RPC_TIMEOUT_SECONDS,
                    "allow_pickle": True,
                },
            )
        except Exception:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            self._next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
            raise
        self.connection = conn
        self._next_reconnect_time = 0.0

    def _ensure_connected_locked(self) -> None:
        if self.connection is not None:
            return
        now = time.monotonic()
        if now < self._next_reconnect_time:
            raise ConnectionError("Shared PD node statistics reconnect backoff active")
        self._connect_locked()

    def _reset_connection_locked(self) -> None:
        conn = self.connection
        self.connection = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _log_rpc_error_rate_limited(self, op_name: str, exc: Exception) -> None:
        now = time.monotonic()
        with self.lock:
            if self._last_error_log_time == 0.0 or (now - self._last_error_log_time) >= ERROR_LOG_INTERVAL_SECONDS:
                suppressed = self._suppressed_error_count
                self._suppressed_error_count = 0
                self._last_error_log_time = now
            else:
                self._suppressed_error_count += 1
                return
        logger.warning(
            "Shared PD node statistics RPC %s failed (%s: %s); falling back gracefully and resetting connection "
            "(suppressed=%d)",
            op_name,
            type(exc).__name__,
            exc,
            suppressed,
        )

    async def update_dispatched_info(self, p_nodes: list[PD_Client_Obj]) -> None:
        p_nodes = list(p_nodes)
        result = await self._run_rpc(
            "get_dispatched_info",
            self._get_dispatched_info,
            None,
            tuple(node.connection_key for node in p_nodes),
        )
        if result is None:
            return
        if len(result) != len(p_nodes):
            raise RuntimeError("Shared PD node statistics returned an invalid result")
        for node, dispatched_info in zip(p_nodes, result):
            node.dispatched_prompt_chars, node.dispatched_req_num = dispatched_info

    async def add_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        await self._run_rpc(
            "add_dispatched_info",
            self._add_dispatched_info,
            None,
            p_node.connection_key,
            chars,
            req_num,
        )

    async def sub_dispatched_info(self, p_node: PD_Client_Obj, chars: int, req_num: int) -> None:
        await self._run_rpc(
            "sub_dispatched_info",
            self._sub_dispatched_info,
            None,
            p_node.connection_key,
            chars,
            req_num,
        )

    async def _run_rpc(self, op_name: str, operation, fallback, *args):
        async def run_serialized():
            async with self.async_lock:
                return await asyncio.to_thread(operation, *args)

        try:
            # 从等待异步锁开始保护整个操作，调用者取消只能在 RPC 完成后生效。
            return await await_cancellation_safe(run_serialized())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # 瞬时 RPyC 超时或断连不应终止整个 pd_master；重置连接并按冷却期重连。
            self._log_rpc_error_rate_limited(op_name, exc)
            with self.lock:
                self._reset_connection_locked()
                self._next_reconnect_time = time.monotonic() + RECONNECT_COOLDOWN_SECONDS
            return fallback

    def _get_dispatched_info(self, connection_keys: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
        with self.lock:
            self._ensure_connected_locked()
            return obtain(self.connection.root.get_dispatched_info(connection_keys))

    def _add_dispatched_info(self, connection_key: str, chars: int, req_num: int) -> None:
        with self.lock:
            self._ensure_connected_locked()
            obtain(self.connection.root.add_dispatched_info(connection_key, chars, req_num))

    def _sub_dispatched_info(self, connection_key: str, chars: int, req_num: int) -> None:
        with self.lock:
            self._ensure_connected_locked()
            obtain(self.connection.root.sub_dispatched_info(connection_key, chars, req_num))


def create_pd_node_stats_client():
    if get_env_start_args().httpserver_workers > 1:
        return RemotePDNodeStats()
    return LocalPDNodeStats()
