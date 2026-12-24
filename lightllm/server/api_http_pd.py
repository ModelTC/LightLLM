"""PD separation control-plane WebSocket APIs.

供 prefill / decode 节点与 pd_master 通信：
  - ``/pd_register``：P/D 节点注册，接收请求，回传 token 和 prompt id。
  - ``/pd_report``：接收 Decode 的 KV 握手，以及 Prefill 最后一段被调度时的 prompt 上报。不注册节点，不下发请求。

路由在模块级 ``router`` 上注册，由 ``api_http`` ``include_router`` 挂载。
``g_objs`` 在 handler 内懒导入，避免与 api_http 循环依赖。
"""

import asyncio
import hmac
import pickle

import ujson as json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from lightllm.server.pd_io_struct import ObjType
from lightllm.utils.envs_utils import get_lightllm_websocket_max_message_size, get_pd_register_token
from lightllm.utils.log_utils import init_logger
from lightllm.utils.websocket_utils import PD_HEARTBEAT_TIMEOUT_SECONDS, set_pd_websocket_write_buffer

logger = init_logger(__name__)

router = APIRouter()


@router.websocket("/pd_register")
async def register_and_keep_alive(websocket: WebSocket):
    from .api_http import g_objs

    try:
        expected = f"Bearer {get_pd_register_token()}".encode("utf-8")
    except ValueError:
        await websocket.close(code=1008, reason="PD registration unauthorized")
        return
    authorization = websocket.headers.get("authorization", "").encode("utf-8")
    if not hmac.compare_digest(authorization, expected):
        await websocket.close(code=1008, reason="PD registration unauthorized")
        return

    await websocket.accept()
    set_pd_websocket_write_buffer(websocket=websocket)
    websocket._receive_bytes_max_size = get_lightllm_websocket_max_message_size()
    client_ip, client_port = websocket.client
    logger.info(f"Client connected from IP: {client_ip}, Port: {client_port}")
    try:
        regist_json = json.loads(await websocket.receive_text())
        pd_client = await g_objs.httpserver_manager.register_pd(regist_json, websocket)
    except (ValueError, TypeError, KeyError, AssertionError):
        await websocket.close(code=1008, reason="PD registration rejected")
        return

    try:
        while True:
            data = await asyncio.wait_for(websocket.receive_bytes(), timeout=PD_HEARTBEAT_TIMEOUT_SECONDS)
            obj = pickle.loads(data)
            if isinstance(obj, tuple) and obj and obj[0] == ObjType.HEARTBEAT:
                continue
            await g_objs.httpserver_manager.put_to_handle_queue(obj)

    except asyncio.TimeoutError:
        logger.warning(f"client {regist_json} heartbeat timed out after {PD_HEARTBEAT_TIMEOUT_SECONDS} seconds")
        try:
            await websocket.close(code=1011, reason="PD heartbeat timed out")
        except BaseException:
            logger.debug(f"failed to close timed-out client {regist_json}", exc_info=True)
    except WebSocketDisconnect as e:
        logger.info(f"client {regist_json} disconnected: {str(e)}")
    except BaseException as e:
        logger.error(f"client {regist_json} has error {str(e)}")
        logger.exception(str(e))
    finally:
        logger.error(f"client {regist_json} removed")
        await g_objs.httpserver_manager.remove_pd(pd_client=pd_client, websocket=websocket)
    return


@router.websocket("/pd_report")
async def receive_pd_report(websocket: WebSocket):
    """pd_report 进程上报 KV 握手、prefill 最后一段的 prompt ids，或读槽失败时的生成错误。这条连接不注册节点，也不下发请求。"""
    from .api_http import g_objs

    await websocket.accept()
    set_pd_websocket_write_buffer(websocket=websocket)
    websocket._receive_bytes_max_size = get_lightllm_websocket_max_message_size()
    client_ip, client_port = websocket.client
    logger.info(f"pd_report Client connected from IP: {client_ip}, Port: {client_port}")
    try:
        # 协议层 Ping 由 Hypercorn 直接回 Pong，不会进到这里。空闲时没有业务包是正常的。
        while True:
            data = await websocket.receive_bytes()
            obj = pickle.loads(data)
            if isinstance(obj, tuple) and obj and obj[0] == ObjType.PD_UPLOAD_KV_STATUS:
                await g_objs.httpserver_manager.update_req_status(obj[1])
                continue
            if isinstance(obj, tuple) and obj and obj[0] == ObjType.PD_PF_PREFILL_PROMPT_IDS:
                g_objs.httpserver_manager.record_pf_prefill_prompt_ids(reported=obj[1])
                continue
            if isinstance(obj, tuple) and obj and obj[0] == ObjType.PD_UPLOAD_GENERATE_ERROR:
                await g_objs.httpserver_manager.put_to_handle_queue(obj=obj)
                continue
            logger.error(f"pd report {(client_ip, client_port)} dropped unexpected object {obj}")
    except WebSocketDisconnect as exc:
        logger.info(f"pd report {(client_ip, client_port)} disconnected: {exc}")
    except BaseException as exc:
        logger.exception(f"pd report {(client_ip, client_port)} failed: {exc}")
    return
