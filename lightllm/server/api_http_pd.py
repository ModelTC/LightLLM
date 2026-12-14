"""PD separation control-plane WebSocket APIs.

供 prefill / decode 节点与 pd_master 通信：
  - ``/pd_register``：P/D 节点注册，接收请求，回传 token 和 prompt id。
  - ``/pd_report``：接收 Decode 的 KV 握手，以及 Prefill 最后一段被调度时的 prompt 上报。不注册节点，不下发请求。

路由在模块级 ``router`` 上注册，由 ``api_http`` ``include_router`` 挂载。
``g_objs`` 在 handler 内懒导入，避免与 api_http 循环依赖。
"""

import ujson as json
from anyio import fail_after
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from lightllm.server.pd_io_struct import ObjType, format_pd_regist_summary
from lightllm.utils.envs_utils import get_lightllm_websocket_max_message_size
from lightllm.utils.log_utils import init_logger
from lightllm.utils.pd_wire_codec import (
    get_pd_wire_max_frame_bytes,
    is_pd_control_authorized,
    pd_wire_loads,
)
from lightllm.utils.websocket_utils import set_pd_websocket_write_buffer

logger = init_logger(__name__)

router = APIRouter()

_PD_READ_TIMEOUT = 30


@router.websocket("/pd_register")
async def register_and_keep_alive(websocket: WebSocket):
    from .api_http import g_objs

    if not is_pd_control_authorized(getattr(websocket, "headers", None), getattr(g_objs, "args", None)):
        await websocket.close(code=1008, reason="Unauthorized")
        return

    await websocket.accept()
    set_pd_websocket_write_buffer(websocket=websocket)
    websocket._receive_bytes_max_size = get_pd_wire_max_frame_bytes()
    client_ip, client_port = websocket.client
    logger.info(f"Client connected from IP: {client_ip}, Port: {client_port}")
    regist_json = json.loads(await websocket.receive_text())
    if isinstance(regist_json, dict) and isinstance(regist_json.get("start_args"), dict):
        regist_json["start_args"].pop("api_key", None)
    client_summary = format_pd_regist_summary(regist_json)
    logger.info(f"received registration: {client_summary}")
    logger.debug(f"received regist_json {regist_json}")
    pd_client = await g_objs.httpserver_manager.register_pd(regist_json, websocket)

    clean_disconnect = False
    try:
        while True:
            # Avoid creating a new Task per message so queued PD token packs
            # can be drained without extra event-loop scheduling.
            try:
                with fail_after(_PD_READ_TIMEOUT) as scope:
                    data = await websocket.receive_bytes()
            except TimeoutError:
                lag = getattr(g_objs, "pd_heartbeat_lag", None)
                if (
                    not scope.cancel_called
                    or lag is None
                    or not lag.stalled_during(scope.deadline - _PD_READ_TIMEOUT)
                ):
                    raise
                logger.warning("PD read timeout during local event-loop stall, retrying once: %s", websocket.client)
                with fail_after(_PD_READ_TIMEOUT):
                    data = await websocket.receive_bytes()
            obj = pd_wire_loads(data)
            if not isinstance(obj, tuple) or not obj:
                raise ValueError(f"Malformed non-tuple PD wire envelope: {type(obj).__name__}")
            if obj[0] == ObjType.HEARTBEAT:
                if len(obj) >= 2 and obj[1] is not None:
                    g_objs.httpserver_manager.pd_manager.update_node_load_info(
                        obj[1],
                        expected_pd_client=pd_client,
                        websocket=websocket,
                    )
                continue
            if obj[0] == ObjType.TOKEN_PACKS:
                if len(obj) < 3:
                    raise ValueError("Malformed TOKEN_PACKS frame")
                if obj[2] is not None:
                    pd_manager = getattr(g_objs.httpserver_manager, "pd_manager", None)
                    if pd_manager is not None:
                        pd_manager.update_node_load_info(
                            obj[2],
                            expected_pd_client=pd_client,
                            websocket=websocket,
                        )
                        obj = (obj[0], obj[1], None)
                    elif isinstance(obj[2], dict):
                        reported_key = obj[2].get("connection_key")
                        expected_key = getattr(pd_client, "connection_key", None)
                        if expected_key is not None and reported_key is not None and reported_key != expected_key:
                            obj = (obj[0], obj[1], None)
            put_with_sender = getattr(g_objs.httpserver_manager, "put_to_handle_queue_with_sender", None)
            if callable(put_with_sender):
                await put_with_sender(obj, pd_client, websocket)
            else:
                await g_objs.httpserver_manager.put_to_handle_queue(obj)

    except TimeoutError:
        logger.warning(f"client ({client_summary}) heartbeat timed out after {_PD_READ_TIMEOUT} seconds")
        try:
            await websocket.close(code=1011, reason="PD heartbeat timed out")
        except Exception:
            logger.debug(f"failed to close timed-out client ({client_summary})", exc_info=True)
    except WebSocketDisconnect as e:
        clean_disconnect = True
        logger.info(f"client ({client_summary}) disconnected: {str(e)}")
    except Exception as e:
        logger.error(f"client ({client_summary}) has error {str(e)}")
        logger.exception(str(e))
    finally:
        if clean_disconnect:
            logger.info(f"client ({client_summary}) removed")
        else:
            logger.warning(f"client ({client_summary}) removed")
        await g_objs.httpserver_manager.remove_pd(pd_client=pd_client, websocket=websocket)
    return


@router.websocket("/pd_report")
async def receive_pd_report(websocket: WebSocket):
    """pd_report 进程上报 KV 握手、prefill 最后一段的 prompt ids，或读槽失败时的生成错误。这条连接不注册节点，也不下发请求。"""
    from .api_http import g_objs

    if not is_pd_control_authorized(getattr(websocket, "headers", None), getattr(g_objs, "args", None)):
        await websocket.close(code=1008, reason="Unauthorized")
        return

    await websocket.accept()
    set_pd_websocket_write_buffer(websocket=websocket)
    websocket._receive_bytes_max_size = get_pd_wire_max_frame_bytes()
    client_ip, client_port = websocket.client
    logger.info(f"pd_report Client connected from IP: {client_ip}, Port: {client_port}")
    try:
        # 协议层 Ping 由 Hypercorn 直接回 Pong，不会进到这里。空闲时没有业务包是正常的。
        while True:
            data = await websocket.receive_bytes()
            obj = pd_wire_loads(
                data,
                allowed_obj_types={
                    ObjType.PD_UPLOAD_KV_STATUS,
                    ObjType.PD_PF_PREFILL_PROMPT_IDS,
                    ObjType.PD_UPLOAD_GENERATE_ERROR,
                },
            )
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
