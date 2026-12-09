"""PD separation control-plane WebSocket APIs.

供 prefill / decode 节点与 pd_master 通信：
  - ``/pd_register``：P/D 节点注册与请求转发
  - ``/kv_move_status``：decode 节点上报 KV 传输状态

路由在模块级 ``router`` 上注册，由 ``api_http`` ``include_router`` 挂载。
``g_objs`` 在 handler 内懒导入，避免与 api_http 循环依赖。
"""

import pickle

import ujson as json
from anyio import fail_after
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from lightllm.server.pd_io_struct import ObjType
from lightllm.utils.envs_utils import get_lightllm_websocket_max_message_size
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

router = APIRouter()

_PD_READ_TIMEOUT = 30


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
            # Avoid creating a new Task per message so queued PD token packs
            # can be drained without extra event-loop scheduling.
            try:
                with fail_after(_PD_READ_TIMEOUT) as scope:
                    data = await websocket.receive_bytes()
            except TimeoutError:
                lag = g_objs.pd_heartbeat_lag
                if (
                    not scope.cancel_called
                    or lag is None
                    or not lag.stalled_during(scope.deadline - _PD_READ_TIMEOUT)
                ):
                    raise
                logger.warning("PD read timeout during local event-loop stall, retrying once: %s", websocket.client)
                with fail_after(_PD_READ_TIMEOUT):
                    data = await websocket.receive_bytes()
            obj = pickle.loads(data)
            if isinstance(obj, tuple) and obj and obj[0] == ObjType.HEARTBEAT:
                if len(obj) == 2:
                    g_objs.httpserver_manager.pd_manager.update_transfer_availability(pd_client, obj[1])
                continue
            await g_objs.httpserver_manager.put_to_handle_queue(obj)

    except TimeoutError:
        logger.warning(f"client {regist_json} heartbeat timed out after {_PD_READ_TIMEOUT} seconds")
        try:
            await websocket.close(code=1011, reason="PD heartbeat timed out")
        except Exception:
            logger.debug(f"failed to close timed-out client {regist_json}", exc_info=True)
    except WebSocketDisconnect as e:
        logger.info(f"client {regist_json} disconnected: {str(e)}")
    except Exception as e:
        logger.error(f"client {regist_json} has error {str(e)}")
        logger.exception(str(e))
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
            logger.debug(f"received upkv_status {upkv_status} from {(client_ip, client_port)}")
            await g_objs.httpserver_manager.update_req_status(upkv_status)
    except (WebSocketDisconnect, Exception, RuntimeError) as e:
        logger.error(f"kv_move_status client {(client_ip, client_port)} has error {str(e)}")
        logger.exception(str(e))
    return
