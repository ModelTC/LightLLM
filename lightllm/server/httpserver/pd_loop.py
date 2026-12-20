from lightllm.server import ttft_probe as probe
import asyncio
import pickle
import websockets
import ujson as json
import socket
import httpx
import base64
import os
import signal
import sys
import uuid
from typing import Dict, Optional, Union, List
from websockets import ClientConnection
from lightllm.server.pd_io_struct import (
    NodeRole,
    ObjType,
    PD_COMPACT_TOKEN_INFO_LEN,
    build_pd_compact_token_info,
)
from lightllm.server.httpserver.async_queue import AsyncQueue
from lightllm.utils.net_utils import get_hostname_ip, format_host_port
from lightllm.utils.log_utils import init_logger
from lightllm.utils.envs_utils import get_lightllm_websocket_max_message_size
from lightllm.server.httpserver.manager import HttpServerManager
from ..pd_io_struct import PD_Client_Obj, PD_Master_Obj
from lightllm.server.core.objs import StartArgs
from lightllm.server.core.objs import SamplingParams
from lightllm.utils.error_utils import PDPrefillNodeStopGenToken, PDTransportUnavailableError, ServerBusyError
from lightllm.utils.shm_port_args import get_shm_port_args

logger = init_logger(__name__)

_PD_CHILD_TASK_CLEANUP_TIMEOUT_SECONDS = 5
_PD_RECONNECT_DELAY_SECONDS = 10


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

    while True:
        try:
            id_to_pd_master_obj = await _get_pd_master_objs(manager.args)
            logger.info(f"get pd_master_objs {id_to_pd_master_obj}")

            if id_to_pd_master_obj is not None:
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


async def _pd_handle_task(manager: HttpServerManager, pd_master_obj: PD_Master_Obj, dp_index: Optional[int] = None):
    """
    pd_handle_loop 主要负责与 pd master 进行注册连接，然后接收pd master发来的请求，然后
    将推理结果转发给 pd master进行处理。
    """
    while True:
        # 转发队列属于当前连接，避免超时未退出的旧请求在重连后上报过期 token。
        forwarding_queue = AsyncQueue()
        forwarding_tokens_task = None
        heartbeat_task = None
        generation_tasks: Dict[int, asyncio.Task] = {}
        try:
            uri = f"ws://{pd_master_obj.host_ip_port}/pd_register"
            # Large PD frames otherwise compress inline on the same loop as heartbeats and token delivery.
            async with websockets.connect(
                uri,
                compression=None,
                max_size=get_lightllm_websocket_max_message_size(),
                max_queue=(2048 * 1024, 2048 * 1023),  # 关键修改
                # 下方应用层心跳已负责存活检测，禁用协议层 keepalive，避免繁忙连接被误断。
                ping_interval=None,
            ) as websocket:

                sock = websocket.transport.get_extra_info("socket")
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

                args_dict = vars(manager.args).copy()
                args_dict["host"] = manager.host_ip
                args_dict["text_ids_ack_v1"] = True
                args_dict["supports_pure_text_pretokenized_forward"] = bool(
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
                logger.info(f"Sent registration JSON: {regist_json}")

                # 转发任务
                forwarding_tokens_task = asyncio.create_task(
                    _up_tokens_to_pd_master(forwarding_queue, websocket, dp_index)
                )
                heartbeat_reporter = _PDHeartbeatReporter(websocket, manager.transfer_status)
                heartbeat_task = asyncio.create_task(heartbeat_reporter.run())

                group_req_id_to_event: Dict[int, asyncio.Event] = {}
                # 接收 pd master 发来的请求，并推理后，将生成的token转发回pd master。
                while True:
                    recv_bytes = await websocket.recv()
                    obj = pickle.loads(recv_bytes)
                    if obj[0] == ObjType.REQ:
                        prompt, sampling_params, multimodal_params = obj[1]
                        if probe.ROOT:
                            probe.mark(
                                sampling_params.group_request_id, manager.args.run_mode + "_recv", len(recv_bytes)
                            )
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
                        manager.begin_pd_request_registration(group_req_id)
                        generation_task = asyncio.create_task(
                            _pd_process_generate(
                                manager=manager,
                                prompt=prompt,
                                sampling_params=sampling_params,
                                multimodal_params=multimodal_params,
                                forwarding_queue=forwarding_queue,
                                pd_upload_websocket=websocket,
                                pd_event=pd_event,
                                heartbeat_reporter=heartbeat_reporter,
                            )
                        )
                        generation_tasks[group_req_id] = generation_task

                        def remove_generation_task(
                            task: asyncio.Task,
                            request_id: int = group_req_id,
                            tasks=generation_tasks,
                            events=group_req_id_to_event,
                        ):
                            if tasks.get(request_id) is task:
                                tasks.pop(request_id, None)
                                events.pop(request_id, None)
                                # task 可能在首次运行前被取消，此时协程内的 finally 不会执行。
                                manager.cancel_pd_request_registration(request_id)

                        generation_task.add_done_callback(remove_generation_task)
                    elif obj[0] == ObjType.ABORT:
                        group_req_id = obj[1]
                        logger.warning(f"recv cmd aborted req id {group_req_id}")
                        group_req_id_to_event.pop(group_req_id, None)
                        generation_task = generation_tasks.get(group_req_id)
                        if generation_task is not None and not generation_task.done():
                            generation_task.cancel()
                        await manager.abort(group_req_id)

                    elif obj[0] == ObjType.PD_BIND_DECODE_NODE_INFO:
                        _, group_req_id, decode_node_info = obj
                        # The connection owns the generation task until transfer completion.
                        probe.mark(group_req_id, "bind_recv")
                        # Drop a duplicate or late binding after cancellation / disconnect.
                        if group_req_id_to_event.pop(group_req_id, None) is None:
                            continue
                        status = manager.req_id_to_out_inf.get(group_req_id)
                        if status is None:
                            continue
                        (req,) = status.group_req_objs.shm_req_objs  # Master sends each choice as a separate attempt.
                        try:
                            assert group_req_id == req.request_id == decode_node_info.request_id
                            assert req.sample_params.pd_master_node_id.get() == pd_master_obj.node_id
                            assert decode_node_info.pd_master_node_id == pd_master_obj.node_id
                            payload = pickle.dumps(decode_node_info)
                            with manager.shm_req_manager.get_req_lock_by_index(req.index_in_shm_mem):
                                # set() copies the payload before publishing its length.
                                req.sample_params.pd_kv_trans_params.set(payload)
                        except Exception as exc:
                            await websocket.send(
                                pickle.dumps(
                                    (ObjType.PD_UPLOAD_GENERATE_ERROR, group_req_id, f"Late bind failed: {exc}")
                                )
                            )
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

        except Exception as e:
            logger.error("connetion to pd_master has error")
            logger.exception(str(e))
        finally:
            # Cancel the connection's requests even if their generators cannot exit promptly.
            # abort() also defers cancellation for requests that have not registered shm_req yet.
            for group_req_id in generation_tasks:
                await manager.abort(group_req_id)
            child_tasks = [task for task in (forwarding_tokens_task, heartbeat_task) if task is not None]
            child_tasks.extend(generation_tasks.values())
            for task in child_tasks:
                task.cancel()
            if child_tasks:
                done_tasks, pending_tasks = await asyncio.wait(
                    child_tasks, timeout=_PD_CHILD_TASK_CLEANUP_TIMEOUT_SECONDS
                )
                if done_tasks:
                    await asyncio.gather(*done_tasks, return_exceptions=True)
                if pending_tasks:
                    logger.warning(
                        "timed out after %s seconds cleaning up %s PD child task(s); reconnecting",
                        _PD_CHILD_TASK_CLEANUP_TIMEOUT_SECONDS,
                        len(pending_tasks),
                    )
                    for task in pending_tasks:
                        task.cancel()

        await asyncio.sleep(_PD_RECONNECT_DELAY_SECONDS)
        logger.info("reconnection to pd_master")


async def _get_pd_master_objs(args: StartArgs) -> Optional[Dict[int, PD_Master_Obj]]:
    """通过 config server 发现节点，未配置时查询指定 master 的 worker 端口。"""
    use_config_server = args.config_server_host is not None and args.config_server_port is not None
    ports = get_shm_port_args()

    async def get_from_config_server(client, endpoint):
        response = await client.get(f"http://{endpoint}/registered_objects")
        if response.status_code != 200:
            logger.error(f"get pd_master_objs error {response.status_code}")
            return None
        base64data = response.json()["data"]
        return pickle.loads(base64.b64decode(base64data))

    async def get_from_pd_master(client):
        endpoint = format_host_port(args.pd_master_ip, ports.pd_master_port)
        response = await client.get(f"http://{endpoint}/get_server_info")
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

    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            if use_config_server:
                endpoint = format_host_port(args.config_server_host, ports.config_server_port)
                return await get_from_config_server(client, endpoint)
            else:
                return await get_from_pd_master(client)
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
    heartbeat_reporter: "_PDHeartbeatReporter",
):
    return_output_logprobs = getattr(sampling_params, "return_output_logprobs", True)
    try:
        async for sub_req_id, request_output, metadata, finish_status in manager.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            multimodal_params=multimodal_params,
            request=None,
            pd_upload_websocket=pd_upload_websocket,
            pd_event=pd_event,
        ):
            metadata.pop("prompt_ids", None)
            if not return_output_logprobs:
                for key in ("logprob", "cumlogprob", "special", "logprobs"):
                    metadata.pop(key, None)
            if metadata.get("count_output_tokens") == 1:
                metadata["node_mode"] = manager.args.run_mode
            if not return_output_logprobs:
                compact_token_info = build_pd_compact_token_info(sub_req_id, request_output, metadata, finish_status)
                if compact_token_info is not None:
                    await forwarding_queue.put(compact_token_info)
                    continue
            await forwarding_queue.put((sub_req_id, request_output, metadata, finish_status))
    except PDPrefillNodeStopGenToken as e:
        logger.debug(f"pd prefill node stop gen token for group_request_id {e.group_request_id}")
    except ServerBusyError as e:
        group_request_id = sampling_params.group_request_id
        logger.warning(f"pd node rejected request {group_request_id}: {e.message}")
        try:
            if isinstance(e, PDTransportUnavailableError):
                await heartbeat_reporter.report(False)
            await pd_upload_websocket.send(pickle.dumps((ObjType.PD_UPLOAD_SERVER_BUSY, group_request_id, e.message)))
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
                pickle.dumps((ObjType.PD_UPLOAD_GENERATE_ERROR, group_request_id, f"{type(e).__name__}: {str(e)}"))
            )
        except Exception:
            logger.exception(f"report pd node generate error failed, group_request_id: {group_request_id}")
    finally:
        manager.cancel_pd_request_registration(sampling_params.group_request_id)


# 转发token的task
async def _up_tokens_to_pd_master(
    forwarding_queue: AsyncQueue, websocket: ClientConnection, dp_index: Optional[int] = None
):
    max_message_size = get_lightllm_websocket_max_message_size()
    event_loop = asyncio.get_running_loop()
    next_queue_metric_time = 0.0

    while True:
        await forwarding_queue.wait_to_ready()
        queue_duration = forwarding_queue.oldest_age()
        handle_list = await forwarding_queue.get_all_data()

        if handle_list:
            now = event_loop.time()
            if now >= next_queue_metric_time:
                from lightllm.server.api_http import g_objs

                g_objs.httpserver_manager.metric_client.histogram_observe(
                    "lightllm_pd_forward_queue_duration", queue_duration
                )
                next_queue_metric_time = now + 1.0
            load_info: dict = _get_load_info(dp_index)
            pending_handle_lists = []
            group_start = 0
            group_is_compact = len(handle_list[0]) == PD_COMPACT_TOKEN_INFO_LEN
            for index in range(1, len(handle_list)):
                item_is_compact = len(handle_list[index]) == PD_COMPACT_TOKEN_INFO_LEN
                if item_is_compact != group_is_compact:
                    pending_handle_lists.append(handle_list[group_start:index])
                    group_start = index
                    group_is_compact = item_is_compact
            pending_handle_lists.append(handle_list[group_start:])
            pending_handle_lists.reverse()
            while pending_handle_lists:
                token_list = pending_handle_lists.pop()
                obj_type = (
                    ObjType.TOKEN_PACKS_COMPACT
                    if len(token_list[0]) == PD_COMPACT_TOKEN_INFO_LEN
                    else ObjType.TOKEN_PACKS
                )
                payload = pickle.dumps((obj_type, token_list, load_info))
                if len(payload) <= max_message_size:
                    await websocket.send(payload)
                    continue

                if len(token_list) == 1:
                    raise ValueError(
                        f"single PD token pack is {len(payload)} bytes, exceeding websocket limit "
                        f"{max_message_size}"
                    )

                split_index = len(token_list) // 2
                logger.warning(
                    f"PD token pack is {len(payload)} bytes with {len(token_list)} items, exceeding websocket "
                    f"limit {max_message_size}; splitting it"
                )
                # 栈后进先出，先压后半段，保持 token 的原始发送顺序。
                pending_handle_lists.extend((token_list[split_index:], token_list[:split_index]))


class _PDHeartbeatReporter:
    """One connection owns both immediate and periodic availability reports."""

    def __init__(self, websocket: ClientConnection, transfer_status):
        self.websocket = websocket
        self.transfer_status = transfer_status
        self.last_available = None
        self.last_sent = 0.0
        self.send_lock = asyncio.Lock()

    async def report(self, available=None):
        async with self.send_lock:
            if available is None:
                available = self.transfer_status is None or self.transfer_status.is_available()
            now = asyncio.get_running_loop().time()
            if available != self.last_available or now - self.last_sent >= 15:
                try:
                    await self.websocket.send(pickle.dumps((ObjType.HEARTBEAT, available)))
                except BaseException:
                    # The frame may be written before send() finishes draining.
                    # Cancellation/failure leaves delivery unknown, so re-report
                    # current state at the next periodic check.
                    self.last_available = None
                    raise
                self.last_available = available
                self.last_sent = now

    async def run(self):
        while True:
            await self.report()
            await asyncio.sleep(1)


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
