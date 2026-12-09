"""推理进程把上报推到这里，这里再写给目标 PD Master 的 /pd_report。

Decode 上报 KV 握手。Prefill 在最后一段被调度时上报 prompt，让 decode 开始占页。
"""

import asyncio
import inspect
import os
import socket
from multiprocessing.connection import Connection
from typing import Dict

import numpy as np
import setproctitle

from lightllm.server.core.objs import StartArgs
from lightllm.server.pd_io_struct import (
    ObjType,
    PDUpKVStatus,
    PdPfPrefillPromptIds,
    PdPfPrefillPromptIdsRef,
    PD_Master_Obj,
)
from lightllm.utils.shm_utils import create_or_link_shm
from lightllm.server.pd_report.ipc import ReportIpc
from lightllm.utils.envs_utils import get_lightllm_websocket_max_message_size, get_unique_server_name
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_pd_report_ipc_address
from lightllm.utils.pd_wire_codec import _HMAC_HEADER_LEN, pd_wire_dumps
from lightllm.utils.process_check import start_parent_check_thread
from lightllm.utils.websocket_utils import PD_WEBSOCKET_WRITE_LIMIT

logger = init_logger(__name__)


def start_pd_report_process(args: StartArgs, pipe_writer: Connection) -> None:
    start_parent_check_thread(parent_pid=os.getppid())
    graceful_registry(inspect.currentframe().f_code.co_name)
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::pd_report")
    pull = ReportIpc.Pull(address=get_pd_report_ipc_address())
    pull.bind()
    pipe_writer.send("init ok")
    asyncio.run(PdReportManager(args=args, pull=pull).run())


class PdReportManager:
    """把本机推理进程的上报转到对应 PD Master 的 /pd_report。

    本地 ZMQ PULL 收到上报后，按它自己的 pd_master_node_id 放进该 Master 的发送队列。
    每个 Master 一条 websocket，断线只重连这一条，不碰其他 Master。
    """

    def __init__(self, args: StartArgs, pull: ReportIpc.Pull) -> None:
        """记下启动参数、本地 PULL，以及每个 Master 的发送队列和连接任务。

        _queues 的 key 是 pd_master_node_id。上报比连接更早到时，先建好队列把握手留住。
        队列在对应的 _serve_master 任务里被消费。短暂断连后，优先补发没写成功的上报。
        """
        self._args = args
        self._pull = pull
        self._queues: Dict[int, asyncio.Queue] = {}
        self._tasks: Dict[int, asyncio.Task] = {}
        logger.info("pd report manager created")

    async def run(self) -> None:
        """同时跑收包和 Master 发现。本协程结束时停掉这两边并关闭 PULL。

        收包任务一直从本地 ZMQ 取上报。发现循环按当前 Master 列表建连或取消连接。
        发现循环被取消后，这里取消收包和全部 Master 连接，等它们退出，再关闭 PULL。
        """
        logger.info("pd report manager started")
        recv_task = asyncio.create_task(self._recv_reports())
        try:
            await self._watch_masters()
        finally:
            logger.info("pd report manager stopping")
            recv_task.cancel()
            for task in self._tasks.values():
                task.cancel()
            await asyncio.gather(recv_task, *self._tasks.values(), return_exceptions=True)
            self._pull.close()
            logger.info("pd report manager stopped")

    async def _recv_reports(self) -> None:
        """从本地 PULL 收上报，按 pd_master_node_id 放进对应发送队列。

        Decode 的是 PDUpKVStatus。Prefill 最后一段先给槽位，这里从共享内存读出 prompt 再上报。
        读槽失败时上报生成错误，Master 结束这条请求并释放两端资源。收到别的对象，说明本机通道坏了，
        记日志后退出进程。目标 Master 还没有队列时先建一个，上报留在里面，等连接建立后由发送循环写出。
        收包或反序列化失败由 PULL 记日志并退出进程。本循环被取消时，CancelledError 继续向外抛。
        """
        logger.info("pd report recv loop started")
        while True:
            status = await self._pull.recv()
            if isinstance(status, PDUpKVStatus):
                master_id = status.pd_master_node_id
                item = (ObjType.PD_UPLOAD_KV_STATUS, status)
            elif isinstance(status, PdPfPrefillPromptIdsRef):
                try:
                    prompt_ids = self._read_prefill_prompt_ids(shm_index=status.shm_index, input_len=status.input_len)
                except BaseException as exc:
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    logger.exception(
                        f"pd report read prefill prompt failed, shm_index={status.shm_index}, "
                        f"input_len={status.input_len}: {exc}"
                    )
                    # 读槽失败交给 Master。请求循环醒来后 abort，prefill 和 decode 都会放开占用的资源。
                    master_id = status.pd_master_node_id
                    item = (
                        ObjType.PD_UPLOAD_GENERATE_ERROR,
                        status.group_request_id,
                        f"{type(exc).__name__}: {exc}",
                    )
                else:
                    reported = PdPfPrefillPromptIds(
                        group_request_id=status.group_request_id,
                        pd_master_node_id=status.pd_master_node_id,
                        prompt_ids=prompt_ids,
                    )
                    master_id = reported.pd_master_node_id
                    item = (ObjType.PD_PF_PREFILL_PROMPT_IDS, reported)
            elif isinstance(status, PdPfPrefillPromptIds):
                master_id = status.pd_master_node_id
                item = (ObjType.PD_PF_PREFILL_PROMPT_IDS, status)
            else:
                logger.error(f"pd report dropped malformed local message {status!r}")
                os._exit(1)
            queue = self._queues.get(master_id)
            # 连接可能还没建立。先备好队列把这条握手留住，等 _serve_master 连上再发。
            if queue is None:
                queue = asyncio.Queue()
                self._queues[master_id] = queue
                logger.info(f"pd report create queue for master {master_id}, send after it connects")

                async def drop_if_absent(master_id: int, queue: asyncio.Queue) -> None:
                    # 给发现结果 3 分钟。到时这个 master 还没有连接任务，说明它不会来了，清掉自己的队列。
                    await asyncio.sleep(3 * 60)
                    if master_id not in self._tasks and self._queues.get(master_id) is queue:
                        logger.info(f"pd report drop stale queue for master {master_id}")
                        self._queues.pop(master_id, None)

                asyncio.create_task(drop_if_absent(master_id=master_id, queue=queue))
            queue.put_nowait(item)

    async def _watch_masters(self) -> None:
        """每 30 秒按当前 PD Master 列表对齐连接。

        列表里已经没有的 Master，取消它的连接任务，并摘掉它的发送队列。新出现的 Master 复用已经有的发送队列，
        没有再新建，然后启动 _serve_master。已经在连的 Master 保持原任务和原队列，不重新建连。
        查询失败记日志，10 秒后再查。本循环被取消时，CancelledError 继续向外抛。
        """
        from lightllm.server.httpserver.pd_loop import _get_pd_master_objs

        logger.info("pd report master watch started")
        while True:
            try:
                masters = await _get_pd_master_objs(self._args)
                if masters is not None:
                    for node_id in list(self._tasks):
                        if node_id not in masters:
                            logger.info(f"pd report master {node_id} left, cancel connection and drop queue")
                            self._tasks.pop(node_id).cancel()
                            # 马上摘掉队列，离开后的旧队列不再接收新上报。
                            # 连接任务要等事件循环才真正结束，结束时还会按队列身份再核对一次。
                            self._queues.pop(node_id, None)
                    for node_id, master in masters.items():
                        if node_id in self._tasks:
                            continue
                        logger.info(f"pd report start master {node_id} {master.host_ip_port}")
                        # 复用上报提前建好的队列，连上后发出积压的握手。换成新的空队列会把这些握手丢掉。
                        queue = self._queues.get(node_id)
                        if queue is None:
                            queue = asyncio.Queue()
                            self._queues[node_id] = queue
                        self._tasks[node_id] = asyncio.create_task(self._serve_master(master=master, outgoing=queue))
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                logger.info("pd report master watch stopped")
                raise
            except Exception as exc:
                logger.exception(f"pd report discovery failed: {exc}")
                await asyncio.sleep(10)

    async def _serve_master(self, master: PD_Master_Obj, outgoing: asyncio.Queue) -> None:
        """维持到一个 PD Master /pd_report 的 websocket，并把发送队列里的内容写出去。

        连上后打开 TCP_NODELAY。存活靠协议层 Ping：每 60 秒发一次，60 秒等不到 Pong 就断开。
        连接失败后等 10 秒再重连，优先重发上次没写成功的报告。有积压时连续 12 次连接或发送失败，
        就清空这个 Master 的待发报告。任务结束时只删除自己使用的队列。
        """
        import websockets
        from lightllm.server.httpserver.pd_loop import _ws_auth_connect_kwargs
        from lightllm.utils.pd_wire_codec import resolve_pd_control_auth_token

        uri = f"ws://{master.host_ip_port}/pd_report"
        auth_kwargs = _ws_auth_connect_kwargs(resolve_pd_control_auth_token(self._args))

        logger.info(f"pd report serve master {master.node_id} {uri}")
        pending = None
        consecutive_failures = 0
        try:
            while True:
                try:
                    async with websockets.connect(
                        uri=uri,
                        compression=None,
                        ping_interval=60,
                        ping_timeout=60,
                        max_size=get_lightllm_websocket_max_message_size() + _HMAC_HEADER_LEN,
                        write_limit=PD_WEBSOCKET_WRITE_LIMIT,
                        **auth_kwargs,
                    ) as websocket:
                        logger.info(f"pd report connected master {master.node_id} {uri}")
                        sock = websocket.transport.get_extra_info("socket")
                        if sock is not None:
                            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        while True:
                            if pending is None:
                                pending = await outgoing.get()
                            await websocket.send(pd_wire_dumps(pending))
                            pending = None
                            consecutive_failures = 0
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    logger.exception(f"pd report master {master.node_id} failed: {exc}")
                    pending, consecutive_failures = self._handle_master_failure(
                        master.node_id, outgoing, pending, consecutive_failures
                    )
                logger.info(f"pd report reconnect master {master.node_id} in 10s")
                await asyncio.sleep(10)
        finally:
            logger.info(f"pd report stopped master {master.node_id}")
            # 发现循环可能已经摘掉这把队列，空档里的新上报会再建一把。
            # 只删除仍然是自己这把的队列，避免把新建的那把删掉。
            if self._queues.get(master.node_id) is outgoing:
                self._queues.pop(master.node_id, None)

    @staticmethod
    def _handle_master_failure(
        master_id: int, outgoing: asyncio.Queue, pending: tuple | None, consecutive_failures: int
    ) -> tuple[tuple | None, int]:
        """返回下次重连要补发的报告和连续失败次数。达到上限时清空该 Master 的积压。"""
        max_consecutive_failures = 12
        if pending is None and outgoing.empty():
            return None, consecutive_failures

        consecutive_failures += 1
        if consecutive_failures < max_consecutive_failures:
            return pending, consecutive_failures

        def get_group_request_id(report: tuple) -> int:
            report_type, payload, *_ = report
            match report_type:
                case ObjType.PD_UPLOAD_GENERATE_ERROR:
                    return payload
                case ObjType.PD_UPLOAD_KV_STATUS | ObjType.PD_PF_PREFILL_PROMPT_IDS:
                    return payload.group_request_id
                case _:
                    error_info = f"unexpected pd report type: {report_type}"
                    logger.error(f"{error_info}, master_id={master_id}")
                    raise ValueError(error_info)

        group_request_ids = []
        if pending is not None:
            group_request_ids.append(get_group_request_id(pending))
        while not outgoing.empty():
            group_request_ids.append(get_group_request_id(outgoing.get_nowait()))

        logger.warning(
            f"pd report dropped {len(group_request_ids)} reports for master {master_id} "
            f"after {consecutive_failures} consecutive failures, group_request_ids={group_request_ids}"
        )
        return None, 0

    def _read_prefill_prompt_ids(self, shm_index: int, input_len: int) -> np.ndarray:
        """从 prefill 请求槽的 prompt 共享内存拷出 input_len 个 token。"""
        if shm_index < 0 or input_len < 0:
            raise ValueError(f"invalid prefill prompt ref shm_index={shm_index}, input_len={input_len}")
        shm = create_or_link_shm(name=f"shm_prompts_{shm_index}", expected_size=-1, force_mode="link")
        try:
            itemsize = np.dtype(np.int64).itemsize
            if input_len * itemsize > shm.size:
                raise ValueError(
                    f"prefill prompt ref exceeds shared memory, shm_index={shm_index}, "
                    f"input_len={input_len}, size={shm.size}"
                )
            token_count = shm.size // itemsize
            view = np.ndarray(shape=(token_count,), dtype=np.int64, buffer=shm.buf)
            return view[:input_len].copy()
        finally:
            shm.close()
