import asyncio
import inspect
import websockets
import ujson as json
import socket
import httpx
import base64
import weakref
import os
import signal
import sys
import uuid
from typing import Dict, Optional, Union, List
from websockets import ClientConnection
from lightllm.server.pd_io_struct import NodeRole, ObjType, SwitchRole
from lightllm.server.httpserver.async_queue import AsyncQueue
from lightllm.utils.net_utils import get_hostname_ip, format_host_port
from lightllm.utils.log_utils import LogThrottle, init_logger
from lightllm.utils.envs_utils import get_lightllm_websocket_max_message_size
from lightllm.utils.pd_wire_codec import (
    PDWirePayloadTooLargeError,
    get_pd_control_auth_headers,
    get_pd_wire_max_frame_bytes,
    pd_wire_dumps,
    pd_wire_loads,
    resolve_pd_control_auth_token,
)
from lightllm.utils.websocket_utils import PD_WEBSOCKET_WRITE_LIMIT, websocket_message_exceeds_limit
from lightllm.server.httpserver.manager import HttpServerManager
from ..pd_io_struct import PD_Client_Obj, PD_Master_Obj, format_pd_regist_summary
from lightllm.server.core.objs import StartArgs
from lightllm.server.core.objs import SamplingParams
from lightllm.utils.error_utils import PDPrefillNodeStopGenToken, ServerBusyError
from lightllm.utils.shm_port_args import get_shm_port_args

logger = init_logger(__name__)

_TRANSIENT_WS_ERRORS = (OSError, TimeoutError, websockets.exceptions.WebSocketException)
_TRANSIENT_HTTP_ERRORS = (OSError, TimeoutError, httpx.HTTPError)
_PD_DISCOVERY_ERROR_THROTTLE = LogThrottle(interval_sec=60.0)


def _summarize_master_objs(id_to_pd_master_obj: Optional[Dict[int, PD_Master_Obj]]) -> str:
    if id_to_pd_master_obj is None:
        return "None"
    items = [obj.host_ip_port for _, obj in sorted(id_to_pd_master_obj.items())]
    count = len(items)
    if count <= 4:
        return f"count={count} endpoints={items}"
    return f"count={count} endpoints=[{items[0]}, {items[1]}, ..., {items[-1]}]"


def _format_exc_brief(exc: BaseException) -> str:
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


async def timer_log(manager: HttpServerManager):
    while True:
        await asyncio.sleep(30)
        manager.first_time_costs.print_log("mean first cost")
        manager.per_token_costs.print_log("mean per token cost")
    return


async def pd_handle_loop(manager: HttpServerManager, dp_index: Optional[int] = None):
    if manager.args.host in ["127.0.0.1", "localhost"]:
        logger.error("pd mode must specify host ip, not use 127.0.0.1 or localhost")
        # kill father process to trigger graceful exit, avoid orphan process
        os.kill(os.getppid(), signal.SIGINT)
        sys.exit(-1)

    if manager.args.host in ["0.0.0.0"]:
        manager.host_ip = get_hostname_ip()
    else:
        manager.host_ip = manager.args.host

    id_to_handle_task: Dict[int, asyncio.Task] = {}
    last_master_endpoints: Optional[Dict[int, str]] = None

    while True:
        try:
            id_to_pd_master_obj = await _get_pd_master_objs(manager.args)
            if id_to_pd_master_obj is not None:
                current_endpoints = {node_id: obj.host_ip_port for node_id, obj in id_to_pd_master_obj.items()}
                if current_endpoints != last_master_endpoints:
                    logger.info(f"pd_master_objs updated: {_summarize_master_objs(id_to_pd_master_obj)}")
                    last_master_endpoints = current_endpoints
                else:
                    logger.debug(f"get pd_master_objs ({_summarize_master_objs(id_to_pd_master_obj)})")

                for node_id, pd_master_obj in list(id_to_handle_task.items()):
                    if node_id not in id_to_pd_master_obj:
                        id_to_handle_task[node_id].cancel()
                        id_to_handle_task.pop(node_id, None)
                        logger.info(f"pd_handle_task {pd_master_obj} cancelled")

                for node_id, pd_master_obj in id_to_pd_master_obj.items():
                    if node_id not in id_to_handle_task:
                        id_to_handle_task[node_id] = asyncio.create_task(
                            _pd_handle_task(manager, pd_master_obj, dp_index)
                        )

            await asyncio.sleep(30)

        except Exception as e:
            logger.exception(str(e))
            await asyncio.sleep(10)


def _resolve_auth_api_key(args) -> Optional[str]:
    return resolve_pd_control_auth_token(args)


def _ws_auth_connect_kwargs(api_key: Optional[str]) -> dict:
    if not api_key:
        return {}
    headers = {"Authorization": f"Bearer {api_key}", "X-PD-Wire-Secret": api_key}
    params = inspect.signature(websockets.connect).parameters
    if "additional_headers" in params:
        return {"additional_headers": headers}
    if "extra_headers" in params:
        return {"extra_headers": headers}
    return {}


async def _pd_handle_task(manager: HttpServerManager, pd_master_obj: PD_Master_Obj, dp_index: Optional[int] = None):
    """
    pd_handle_loop 主要负责与 pd master 进行注册连接，然后接收pd master发来的请求，然后
    将推理结果转发给 pd master进行处理。
    """
    # 创建转发队列
    forwarding_queue = AsyncQueue()
    auth_kwargs = _ws_auth_connect_kwargs(_resolve_auth_api_key(manager.args))
    err_throttle = LogThrottle(interval_sec=60.0)
    consecutive_failures = 0

    while True:
        forwarding_tokens_task = None
        heartbeat_task = None
        generation_tasks: Dict[int, asyncio.Task] = {}
        switching = False
        try:
            uri = f"ws://{pd_master_obj.host_ip_port}/pd_register"
            async with websockets.connect(
                uri,
                # Compression runs on the event loop and stalls heartbeats for large prompts.
                compression=None,
                max_size=get_pd_wire_max_frame_bytes(),
                write_limit=PD_WEBSOCKET_WRITE_LIMIT,
                max_queue=(2048 * 1024, 2048 * 1023),  # 关键修改
                # 下方应用层心跳已负责存活检测，禁用协议层 keepalive，避免繁忙连接被误断。
                ping_interval=None,
                **auth_kwargs,
            ) as websocket:

                sock = websocket.transport.get_extra_info("socket")
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

                args_dict = vars(manager.args).copy()
                args_dict.pop("api_key", None)
                args_dict["host"] = manager.host_ip
                if os.getenv("LIGHTLLM_PD_SWING") == "1":
                    args_dict.update(pd_swing=True, pd_role_epoch=getattr(manager, "role_epoch", 0))
                if manager.pd_mode.is_P():
                    args_dict["pd_prefill_accepts_int64_array"] = True
                    args_dict["pd_prefill_supports_pure_text_pretokenized_forward"] = bool(
                        getattr(getattr(manager, "tokenizer", None), "supports_pure_text_pretokenized_forward", False)
                    )
                # 发送注册信息
                regist_json = {
                    "node_id": manager.args.pd_node_id,
                    "client_ip_port": format_host_port(manager.host_ip, get_shm_port_args().port),
                    "mode": manager.pd_mode.value,
                    "start_args": args_dict,
                    "dp_index": dp_index,
                    "connection_id": uuid.uuid4().hex,
                }

                await websocket.send(json.dumps(regist_json))
                regist_summary = format_pd_regist_summary(regist_json)
                if consecutive_failures > 0:
                    logger.info(
                        f"Reconnected to pd_master {pd_master_obj.host_ip_port} after {consecutive_failures} "
                        f"failed attempt(s); sent registration ({regist_summary})"
                    )
                    consecutive_failures = 0
                    err_throttle.clear()
                else:
                    logger.info(
                        f"Connected to pd_master {pd_master_obj.host_ip_port}; sent registration ({regist_summary})"
                    )
                logger.debug(f"Sent registration JSON: {regist_json}")

                # 转发任务
                forwarding_tokens_task = asyncio.create_task(
                    _up_tokens_to_pd_master(forwarding_queue, websocket, dp_index)
                )
                heartbeat_task = asyncio.create_task(_send_heartbeat_to_pd_master(websocket, dp_index=dp_index))

                def _abort_ws_on_bg_failure(done_task: asyncio.Task) -> None:
                    if done_task.cancelled():
                        return
                    exc = done_task.exception()
                    if exc is not None:
                        logger.error("PD background task failed; closing WebSocket to trigger reconnect: %s", exc)
                        close_fn = getattr(websocket, "close", None)
                        if callable(close_fn):
                            asyncio.create_task(close_fn())

                forwarding_tokens_task.add_done_callback(_abort_ws_on_bg_failure)
                heartbeat_task.add_done_callback(_abort_ws_on_bg_failure)

                group_req_id_to_event: Dict[int, asyncio.Event] = weakref.WeakValueDictionary()
                decode_kv_ready_events: Dict[int, asyncio.Event] = weakref.WeakValueDictionary()
                # 接收 pd master 发来的请求，并推理后，将生成的token转发回pd master。
                while True:
                    recv_bytes = await websocket.recv()
                    obj = pd_wire_loads(recv_bytes)
                    if obj[0] == ObjType.PD_SWITCH_ROLE:
                        _, role, epoch = obj
                        if (not args_dict.get("pd_swing") or epoch != args_dict["pd_role_epoch"] + 1
                                or role not in ("prefill", "decode") or role == manager.pd_mode.value):
                            continue
                        switching = True
                        for _ in range(500):
                            if not generation_tasks and manager.shm_req_manager.is_idle():
                                manager.send_to_router.send_pyobj(SwitchRole(role, epoch))
                                manager.role_epoch = epoch
                                manager.pd_mode = NodeRole(role)
                                manager.args.run_mode = role
                                from lightllm.utils.envs_utils import get_env_start_args

                                get_env_start_args().run_mode = role
                                break
                            await asyncio.sleep(0.01)
                        # Re-register the actual role, including after a failed drain.
                        break
                    if obj[0] == ObjType.PD_PF_PREFILL_REQ:
                        from lightllm.server.httpserver.pd_pf_prefill_node import (
                            run_pd_pf_prefill_request,
                        )

                        prompt, sampling_params, multimodal_params = obj[1]
                        if dp_index is not None:
                            sampling_params.suggested_dp_index = dp_index
                        group_req_id = sampling_params.group_request_id
                        decode_kv_ready_event = asyncio.Event()
                        decode_kv_ready_events[group_req_id] = decode_kv_ready_event
                        generation_task = asyncio.create_task(
                            run_pd_pf_prefill_request(
                                manager=manager,
                                prompt=prompt,
                                sampling_params=sampling_params,
                                multimodal_params=multimodal_params,
                                forwarding_queue=forwarding_queue,
                                pd_upload_websocket=websocket,
                                decode_kv_ready_event=decode_kv_ready_event,
                            )
                        )
                        generation_tasks[group_req_id] = generation_task

                        def remove_prefill_first_task(task: asyncio.Task, request_id: int = group_req_id):
                            if generation_tasks.get(request_id) is task:
                                generation_tasks.pop(request_id, None)

                        generation_task.add_done_callback(remove_prefill_first_task)
                    elif obj[0] == ObjType.PD_PF_DECODE_KV_READY:
                        from lightllm.server.httpserver.pd_pf_prefill_node import (
                            write_prefill_first_decode_node_info,
                        )

                        _, ready_group_req_id, decode_node_info = obj
                        write_prefill_first_decode_node_info(
                            manager=manager,
                            group_request_id=ready_group_req_id,
                            decode_node_info=decode_node_info,
                        )
                        decode_kv_ready_event = decode_kv_ready_events.pop(ready_group_req_id, None)
                        if decode_kv_ready_event is None:
                            logger.error(f"error in find decode_kv_ready_event, info: {obj}")
                            continue
                        decode_kv_ready_event.decode_node_info = decode_node_info
                        decode_kv_ready_event.set()
                    elif obj[0] == ObjType.REQ:
                        prompt, sampling_params, multimodal_params = obj[1]
                        if dp_index is not None:
                            if sampling_params.suggested_dp_index != -1:
                                logger.warning(
                                    f"group_request_id={sampling_params.group_request_id}: "
                                    f"suggested_dp_index={sampling_params.suggested_dp_index} is unexpected "
                                    f"in DP split connection mode; overriding with connection dp_index={dp_index}"
                                )
                            # 连接对应固定的本地 DP rank，master 无需感知请求的 rank 分配。
                            sampling_params.suggested_dp_index = dp_index
                        group_req_id = sampling_params.group_request_id
                        pd_event = asyncio.Event()
                        group_req_id_to_event[group_req_id] = pd_event
                        generation_task = asyncio.create_task(
                            _pd_process_generate(
                                manager=manager,
                                prompt=prompt,
                                sampling_params=sampling_params,
                                multimodal_params=multimodal_params,
                                forwarding_queue=forwarding_queue,
                                pd_upload_websocket=websocket,
                                pd_event=pd_event,
                            )
                        )
                        generation_tasks[group_req_id] = generation_task

                        def remove_generation_task(task: asyncio.Task, request_id: int = group_req_id):
                            if generation_tasks.get(request_id) is task:
                                generation_tasks.pop(request_id, None)

                        generation_task.add_done_callback(remove_generation_task)
                    elif obj[0] == ObjType.ABORT:
                        group_req_id = obj[1]
                        generation_task = generation_tasks.get(group_req_id)
                        if generation_task is not None and not generation_task.done():
                            generation_task.cancel()
                        if not (await manager.abort(group_req_id)):

                            async def delayed_abort_task(group_req_id, retry_count):
                                for _ in range(retry_count):
                                    await asyncio.sleep(5.0)
                                    if await manager.abort(group_req_id):
                                        break

                            asyncio.create_task(delayed_abort_task(group_req_id=group_req_id, retry_count=4))

                    elif obj[0] == ObjType.PD_REQ_DECODE_NODE_INFO:
                        _, group_req_id, decode_node_info = obj
                        pd_event = group_req_id_to_event.pop(group_req_id, None)
                        if pd_event is None:
                            logger.error(f"error in find pd_event, info: {obj}")
                            continue
                        pd_event.decode_node_info = decode_node_info
                        pd_event.set()
                    else:
                        logger.error(f"recevie error obj {str(obj)}")

        except asyncio.CancelledError:
            # 如果任务被取消，则退出循环
            logger.warning(f"pd_handle_task {pd_master_obj} cancelled")
            return

        except _TRANSIENT_WS_ERRORS as e:
            consecutive_failures += 1
            err_brief = _format_exc_brief(e)
            should_log, suppressed = err_throttle.allow(err_brief)
            if should_log:
                suffix = f" (suppressed {suppressed} similar retries)" if suppressed else ""
                logger.warning(
                    f"connection to pd_master {pd_master_obj.host_ip_port} failed "
                    f"(attempt={consecutive_failures}): {err_brief}{suffix}"
                )
            logger.debug("connection to pd_master %s traceback", pd_master_obj.host_ip_port, exc_info=True)
        except Exception as e:
            consecutive_failures += 1
            logger.error(f"connection to pd_master {pd_master_obj.host_ip_port} has unexpected error: {e}")
            logger.exception(str(e))
        finally:
            # 结束回调会把已完成的任务移出 generation_tasks，先记下还在跑的请求。
            request_ids = list(generation_tasks)
            child_tasks = [task for task in (forwarding_tokens_task, heartbeat_task) if task is not None]
            child_tasks.extend(generation_tasks.values())
            for task in child_tasks:
                task.cancel()
            if child_tasks:
                await asyncio.gather(*child_tasks, return_exceptions=True)
            for request_id in request_ids:
                await manager.abort(request_id)

        await asyncio.sleep(0.2 if switching else 10)
        await forwarding_queue.get_all_data()
        logger.debug(f"reconnecting to pd_master {pd_master_obj.host_ip_port}")


async def _get_pd_master_objs(args: StartArgs) -> Optional[Dict[int, PD_Master_Obj]]:
    """通过 config server 发现节点，未配置时查询指定 master 的 worker 端口。"""
    use_config_server = args.config_server_host is not None and args.config_server_port is not None
    ports = get_shm_port_args()

    async def get_from_config_server(client, endpoint):
        auth_headers = get_pd_control_auth_headers(args)
        req_kwargs = {"headers": auth_headers} if auth_headers else {}
        response = await client.get(f"http://{endpoint}/registered_objects", **req_kwargs)
        if response.status_code != 200:
            logger.error(f"get pd_master_objs error {response.status_code}")
            return None
        base64data = response.json()["data"]
        return pd_wire_loads(base64.b64decode(base64data))

    async def get_from_pd_master(client):
        endpoint = format_host_port(args.pd_master_ip, ports.pd_master_port)
        auth_headers = get_pd_control_auth_headers(args)
        req_kwargs = {"headers": auth_headers} if auth_headers else {}
        response = await client.get(f"http://{endpoint}/get_server_info", **req_kwargs)
        response.raise_for_status()
        info = response.json()
        if info["run_mode"] != "pd_master":
            raise ValueError(f"{endpoint} is not a PD master")

        worker_count = info["httpserver_workers"]
        if worker_count == 1:
            # 单 worker 可能通过端口映射或代理对外暴露。保留已经成功访问的
            # endpoint，只从响应中读取节点 ID，避免改连进程内部监听端口。
            node_id = info["pd_node_id"]
            return {node_id: PD_Master_Obj(node_id=node_id, host_ip_port=endpoint)}

        if worker_count > 1:
            # 本机多 worker 使用监听端口作为节点 ID，可由端口列表直接构建连接表。
            return {
                worker_port: PD_Master_Obj(
                    node_id=worker_port,
                    host_ip_port=format_host_port(args.pd_master_ip, worker_port),
                )
                for worker_port in info["pd_master_multi_ports"]
            }

        raise ValueError(f"{endpoint} returned invalid httpserver_workers={worker_count}")

    endpoint = (
        format_host_port(args.config_server_host, ports.config_server_port)
        if use_config_server
        else format_host_port(args.pd_master_ip, ports.pd_master_port)
    )
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            if use_config_server:
                result = await get_from_config_server(client, endpoint)
            else:
                result = await get_from_pd_master(client)
        _PD_DISCOVERY_ERROR_THROTTLE.reset_prefix(endpoint)
        return result
    except _TRANSIENT_HTTP_ERRORS as e:
        err_brief = _format_exc_brief(e)
        should_log, suppressed = _PD_DISCOVERY_ERROR_THROTTLE.allow((endpoint, err_brief))
        if should_log:
            suffix = f" (suppressed {suppressed} similar retries)" if suppressed else ""
            logger.warning(f"failed to fetch pd_master_objs from {endpoint}: {err_brief}{suffix}")
        logger.debug("fetch pd_master_objs from %s traceback", endpoint, exc_info=True)
        await asyncio.sleep(10)
        return None
    except Exception as e:
        logger.exception(str(e))
        await asyncio.sleep(10)
        return None


# 触发推理的task
async def _pd_process_generate(
    manager: HttpServerManager,
    prompt: Union[str, List[int]],
    sampling_params: SamplingParams,
    multimodal_params: Dict,
    forwarding_queue: AsyncQueue,
    pd_upload_websocket: ClientConnection,
    pd_event: asyncio.Event,
):
    try:
        async for sub_req_id, request_output, metadata, finish_status in manager.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            multimodal_params=multimodal_params,
            request=None,
            pd_upload_websocket=pd_upload_websocket,
            pd_event=pd_event,
        ):
            metadata["node_mode"] = manager.args.run_mode
            await forwarding_queue.put((sub_req_id, request_output, metadata, finish_status))
    except PDPrefillNodeStopGenToken as e:
        logger.debug(f"pd prefill node stop gen token for group_request_id {e.group_request_id}")
    except ServerBusyError as e:
        group_request_id = sampling_params.group_request_id
        logger.warning(f"pd node rejected request {group_request_id}: {e.message}")
        try:
            await pd_upload_websocket.send(pd_wire_dumps((ObjType.PD_UPLOAD_SERVER_BUSY, group_request_id, e.message)))
        except Exception:
            logger.exception(f"report pd node request rejection failed, group_request_id: {group_request_id}")
    except asyncio.CancelledError:
        # PD master 主动 abort 或连接断开清理任务时会走取消路径，不需要反向重复上报。
        pass
    except BaseException as e:
        group_request_id = sampling_params.group_request_id
        logger.exception(f"pd node generate request {group_request_id} failed: {str(e)}")
        try:
            # 本地生成在任意阶段失败后，及时通知 PD master 终止对应请求，避免 master
            # 只能依赖 prefill/decode 阶段的超时才能发现异常。
            await pd_upload_websocket.send(
                pd_wire_dumps((ObjType.PD_UPLOAD_GENERATE_ERROR, group_request_id, f"{type(e).__name__}: {str(e)}"))
            )
        except Exception:
            logger.exception(f"report pd node generate error failed, group_request_id: {group_request_id}")


# 转发token的task
PD_TOKEN_PACK_MAX_ITEMS = 256


async def _up_tokens_to_pd_master(
    forwarding_queue: AsyncQueue, websocket: ClientConnection, dp_index: Optional[int] = None
):
    from lightllm.utils.envs_utils import get_env_start_args
    is_decode = get_env_start_args().run_mode == "decode"
    while True:
        handle_list = await forwarding_queue.wait_to_get_all_data()

        if handle_list:
            load_info: dict = _get_load_info(dp_index)
            if not is_decode or len(handle_list) <= PD_TOKEN_PACK_MAX_ITEMS:
                await _send_token_packs(websocket=websocket, handle_list=handle_list, load_info=load_info)
                continue
            for begin in range(0, len(handle_list), PD_TOKEN_PACK_MAX_ITEMS):
                token_pack = handle_list[begin : begin + PD_TOKEN_PACK_MAX_ITEMS]
                await _send_token_packs(websocket=websocket, handle_list=token_pack, load_info=load_info)
                if begin + PD_TOKEN_PACK_MAX_ITEMS < len(handle_list):
                    await asyncio.sleep(0)


async def _send_token_packs(websocket: ClientConnection, handle_list: list, load_info: dict) -> None:
    try:
        payload = pd_wire_dumps((ObjType.TOKEN_PACKS, handle_list, load_info))
    except PDWirePayloadTooLargeError:
        if len(handle_list) > 1:
            midpoint = len(handle_list) // 2
            await _send_token_packs(websocket=websocket, handle_list=handle_list[:midpoint], load_info=load_info)
            await _send_token_packs(websocket=websocket, handle_list=handle_list[midpoint:], load_info=load_info)
            return
        raise
    if len(handle_list) > 1 and websocket_message_exceeds_limit(payload=payload):
        midpoint = len(handle_list) // 2
        await _send_token_packs(websocket=websocket, handle_list=handle_list[:midpoint], load_info=load_info)
        await _send_token_packs(websocket=websocket, handle_list=handle_list[midpoint:], load_info=load_info)
    else:
        await websocket.send(payload)


async def _send_heartbeat_to_pd_master(websocket: ClientConnection, dp_index: Optional[int] = None):
    heartbeat_interval_seconds = max(1.0, float(os.getenv("LIGHTLLM_PD_HEARTBEAT_INTERVAL_SECONDS", "5")))
    while True:
        load_info = _try_get_load_info(dp_index)
        if load_info is not None:
            await websocket.send(pd_wire_dumps((ObjType.HEARTBEAT, load_info)))
        else:
            await websocket.send(pd_wire_dumps((ObjType.HEARTBEAT,)))
        await asyncio.sleep(heartbeat_interval_seconds)


def _try_get_load_info(dp_index: Optional[int] = None) -> Optional[dict]:
    from lightllm.server.api_http import g_objs

    if g_objs.shared_token_load is None or g_objs.httpserver_manager is None:
        return None
    if getattr(g_objs.httpserver_manager, "host_ip", None) is None:
        return None
    try:
        return _get_load_info(dp_index)
    except Exception:
        logger.debug("Failed to collect live load_info for PD heartbeat", exc_info=True)
        return None


# 获取节点负载信息
def _get_load_info(dp_index: Optional[int] = None) -> dict:

    from lightllm.server.api_http import g_objs

    assert g_objs.shared_token_load is not None, "shared_token_load is not initialized"
    args = g_objs.args
    dp_size_in_node = max(1, args.dp // args.nnodes)

    # 获取当前每个 dp 的负载，数值含义为当前的 token 总容量使用率， 上报给 PD_Master 用于做
    # 调度决策。
    current_load = [
        float(g_objs.shared_token_load.get_dynamic_max_load(dp_index)) for dp_index in range(dp_size_in_node)
    ]
    # 拆分连接只上报对应 rank 的负载；普通连接仍上报节点平均负载。
    mean_node_load = sum(current_load) / len(current_load) if dp_index is None else current_load[dp_index]
    load_info = {
        "total_token_usage_rate": mean_node_load,
        "connection_key": PD_Client_Obj.make_connection_key(
            format_host_port(g_objs.httpserver_manager.host_ip, get_shm_port_args().port), dp_index
        ),
    }
    return load_info
