"""PD separation control-plane WebSocket APIs.

供 prefill / decode 节点与 pd_master 通信：
  - ``/pd_register``：P/D 节点注册与请求转发
  - ``/kv_move_status``：decode 节点上报 KV 传输状态

路由在模块级 ``router`` 上注册，由 ``api_http`` ``include_router`` 挂载。
``g_objs`` 在 handler 内懒导入，避免与 api_http 循环依赖。
"""

import asyncio
import pickle
import time

import ujson as json
from anyio import fail_after
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from lightllm.server.pd_io_struct import ObjType
from lightllm.utils.envs_utils import get_lightllm_websocket_max_message_size
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

router = APIRouter()


_PD_HEARTBEAT_TIMEOUT = 30
_PD_HEARTBEAT_INTERVAL = 15
_SAMPLE_INTERVAL = 1
_SLOW_SAMPLE_INTERVAL = 1.5
_RECENT_DELAY_WINDOW = 5


class PDHeartbeatMonitor:
    """One monotonic scheduling sample per second for all registrations on this worker."""

    def __init__(self):
        self.last_sample = time.monotonic()
        self.last_stall_end = float("-inf")
        self.last_slow_sample = float("-inf")

    async def run(self):
        while True:
            await asyncio.sleep(_SAMPLE_INTERVAL)
            now = time.monotonic()
            elapsed = now - self.last_sample
            if elapsed >= _SLOW_SAMPLE_INTERVAL:
                self.last_slow_sample = now
            # A peer normally sends at least once every 15 seconds.
            if elapsed >= _PD_HEARTBEAT_INTERVAL:
                self.last_stall_end = now
            self.last_sample = now

    def recently_delayed(self):
        now = time.monotonic()
        return now - self.last_slow_sample < _RECENT_DELAY_WINDOW or now - self.last_sample >= _SLOW_SAMPLE_INTERVAL

    def stalled_since(self, started):
        # The receive deadline can run before the overdue sampler on the same loop turn.
        return (
            self.last_stall_end > started or time.monotonic() - max(started, self.last_sample) >= _PD_HEARTBEAT_INTERVAL
        )


async def _receive_pd_frame(websocket, monitor):
    # Keep a single reader and avoid creating a task for every token frame.
    started = time.monotonic()
    try:
        with fail_after(_PD_HEARTBEAT_TIMEOUT):
            return await websocket.receive_bytes()
    except TimeoutError:
        if not monitor.stalled_since(started):
            raise
    # Local scheduling delay made the deadline inconclusive. Give the same socket
    # one fresh read; even repeated local stalls cannot extend it indefinitely.
    logger.warning("PD registration read timed out during local event loop lag, rechecking %s", websocket.client)
    with fail_after(_PD_HEARTBEAT_TIMEOUT):
        return await websocket.receive_bytes()


@router.websocket("/pd_register")
async def register_and_keep_alive(websocket: WebSocket):
    from .api_http import g_objs

    await websocket.accept()
    websocket._receive_bytes_max_size = get_lightllm_websocket_max_message_size()
    client_ip, client_port = websocket.client
    logger.info(f"Client connected from IP: {client_ip}, Port: {client_port}")
    regist_json = json.loads(await websocket.receive_text())
    logger.info(f"received regist_json {regist_json}")
    pd_client = await g_objs.httpserver_manager.register_pd(regist_json, websocket)

    try:
        while True:
            try:
                data = await _receive_pd_frame(websocket, g_objs.pd_heartbeat_monitor)
            except TimeoutError:
                logger.warning(f"client {regist_json} heartbeat timed out after {_PD_HEARTBEAT_TIMEOUT} seconds")
                try:
                    await websocket.close(code=1011, reason="PD heartbeat timed out")
                except Exception:
                    logger.debug("failed to close timed-out client %s", regist_json, exc_info=True)
                break
            obj = pickle.loads(data)
            if isinstance(obj, tuple) and obj and obj[0] == ObjType.HEARTBEAT:
                if len(obj) == 2:
                    g_objs.httpserver_manager.pd_manager.update_transfer_availability(pd_client, obj[1])
                continue
            await g_objs.httpserver_manager.put_to_handle_queue(obj)

    except WebSocketDisconnect as e:
        logger.info(f"client {regist_json} disconnected: {str(e)}")
    except Exception:
        logger.exception("PD registration failed for %s", regist_json)
    finally:
        logger.error(f"client {regist_json} removed")
        await g_objs.httpserver_manager.remove_pd(pd_client)
    return


@router.websocket("/kv_move_status")
async def kv_move_status(websocket: WebSocket):
    from .api_http import g_objs

    await websocket.accept()
    client_ip, client_port = websocket.client
    logger.info(f"kv_move_status Client connected from IP: {client_ip}, Port: {client_port}")
    try:
        while True:
            data = await websocket.receive_bytes()
            upkv_status = pickle.loads(data)
            logger.info(f"received upkv_status {upkv_status} from {(client_ip, client_port)}")
            await g_objs.httpserver_manager.update_req_status(upkv_status)
    except (WebSocketDisconnect, Exception, RuntimeError) as e:
        logger.error(f"kv_move_status client {(client_ip, client_port)} has error {str(e)}")
        logger.exception(str(e))
    return
