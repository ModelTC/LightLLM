import math
import os
import torch
import time
import inspect
import threading
import setproctitle
import torch.multiprocessing as mp
import queue
import pickle
from typing import List, Dict, Union, Optional
from lightllm.utils.log_utils import init_logger
from lightllm.common.attention_state import AttentionStateManager
from lightllm.server.router.model_infer.shared_att_resources_utils import load_att_resources
from lightllm.server.router.model_infer.mode_backend.pd.resource_io import allocate_transfer_buffer, copy_page
from lightllm.server.pd_io_struct import (
    PDChunckedTransTask,
    PDChunckedTransTaskGroup,
    PDAbortReq,
    PDDecodeNodeInfo,
    PDUpKVStatus,
    get_pd_transfer_timeout_secs,
)
from lightllm.server.pd_report.ipc import ReportIpc
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.server.core.objs import StartArgs
from ..kv_transporter import create_kv_transporter
from ..nixl_kv_transporter import configure_nixl_pix_hca
from lightllm.utils.gc_utils import configure_process_gc
from lightllm.utils.error_utils import log_exception
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.process_check import install_fatal_thread_excepthook, start_parent_check_thread

logger = init_logger(__name__)
DEFAULT_PD_TRANS_TIMEOUT_CHECK_INTERVAL_SEC = 0.5
DEFAULT_PD_DECODE_PAGE_QUARANTINE_COOLDOWN_MARGIN_SEC = 30.0


def _parse_timeout_check_interval_sec() -> float:
    raw = os.getenv("LIGHTLLM_PD_TRANS_TIMEOUT_CHECK_INTERVAL_SEC", "").strip()
    if not raw:
        return DEFAULT_PD_TRANS_TIMEOUT_CHECK_INTERVAL_SEC
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"LIGHTLLM_PD_TRANS_TIMEOUT_CHECK_INTERVAL_SEC must be a finite non-negative float, got {raw!r}"
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"LIGHTLLM_PD_TRANS_TIMEOUT_CHECK_INTERVAL_SEC must be a finite non-negative float, got {raw!r}"
        )
    return value


def _parse_page_quarantine_cooldown_sec() -> float:
    raw = os.getenv("LIGHTLLM_PD_DECODE_PAGE_QUARANTINE_COOLDOWN_SEC", "").strip()
    if not raw:
        prefill_timeout = get_pd_transfer_timeout_secs(is_prefill=True)
        return float(prefill_timeout) + DEFAULT_PD_DECODE_PAGE_QUARANTINE_COOLDOWN_MARGIN_SEC
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"LIGHTLLM_PD_DECODE_PAGE_QUARANTINE_COOLDOWN_SEC must be a finite positive float (> 0), got {raw!r}"
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"LIGHTLLM_PD_DECODE_PAGE_QUARANTINE_COOLDOWN_SEC must be a finite positive float (> 0), got {raw!r}"
        )
    return value


def start_decode_trans_process(
    args,
    device_id,
    task_in_queue: mp.Queue,
    task_out_queue: mp.Queue,
):
    proc = mp.Process(target=_init_env, args=(args, device_id, task_in_queue, task_out_queue))
    proc.start()
    assert proc.is_alive()
    logger.info(f"prefill trans kv process for device: {device_id} started!")
    return proc


def _init_env(
    args: StartArgs,
    device_id: int,
    task_in_queue: mp.Queue,
    task_out_queue: mp.Queue,
):
    install_fatal_thread_excepthook()
    start_parent_check_thread()
    import lightllm.utils.rpyc_fix_utils as _

    import os

    # -------------------------------------------------------------------------
    # 问题背景（PD NIXL + 同卡多进程）：
    #   decode 物理 GPU 上至少有两个独立 CUDA 进程：model_infer（解码推理）与
    #   decode_trans（把 prefill 侧 KV page 拷入 decode KV cache）。
    #   lm_eval batch=64 时会在短时间内并发大量 read_page；拷贝在 copy_cuda_stream
    #   上排队，而推理在另一进程的 stream 上执行，彼此无法 cudaStreamWaitEvent
    #   协调。日志里的 read_page_gpu_time（event 差值）会把「等 GPU 时间片 /
    #   与推理争抢 SM」算进去，出现数十秒级毛刺，但并不代表单次 memcpy 真那么慢。
    #
    # 解决思路：依赖 NVIDIA MPS（Multi-Process Service）在同一 GPU 上多进程
    #   共享上下文并做客户端级调度；在子进程 import torch / 创建 CUDA 上下文
    #   **之前**设置下列环境变量（故必须放在本函数最前）。
    #
    # CUDA_MPS_CLIENT_PRIORITY="0"：
    #   MPS 下数值越小优先级越高。decode 侧 KV 拷贝处于 decode 关键路径（须先
    #   落盘 KV 才能出首 token），故给 trans 进程最高优先级，减轻被同卡推理
    #   饿死导致的排队放大。须集群已启动 nvidia-cuda-mps-control / mps-server，
    #   否则该变量不生效。 启动 mps 的命令为 nvidia-cuda-mps-control -d
    # -------------------------------------------------------------------------
    os.environ["CUDA_MPS_CLIENT_PRIORITY"] = "0"
    mps_sm_cap = os.getenv("LIGHTLLM_DECODE_TRANS_MPS_ACTIVE_THREAD_PERCENTAGE", "").strip()
    if mps_sm_cap:
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = mps_sm_cap

    torch.backends.cudnn.enabled = False
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::decode_trans:Device{device_id}")

    try:
        node_world_size = args.tp // args.nnodes
        from lightllm.server.router.model_infer.model_rpc import pin_process_to_numa_socket

        pin_process_to_numa_socket(local_index=device_id, node_world_size=node_world_size, role="trans")
        torch.cuda.set_device(device_id)
        graceful_registry(inspect.currentframe().f_code.co_name)

        task_out_queue.put("proc_start")

        # 从共享内存读取所有 rank 的 attention 资源
        resource_managers: List[AttentionStateManager] = [
            load_att_resources(rank, kind="pd")[0] for rank in range(node_world_size)
        ]

        task_out_queue.put("get_resources_ok")

        manager = _DecodeTransModule(
            args=args,
            device_id=device_id,
            task_in_queue=task_in_queue,
            task_out_queue=task_out_queue,
            resource_managers=resource_managers,
        )
        assert manager is not None
        task_out_queue.put("module_ready")

        while True:
            time.sleep(100)

    except Exception as e:
        task_out_queue.put("init_failed")
        logger.exception(str(e))
        logger.error(f"Fatal error happened in kv trans process: {e}")
        pass


class _DecodeTransModule:
    def __init__(
        self,
        args: StartArgs,
        device_id: int,
        task_in_queue: mp.Queue,
        task_out_queue: mp.Queue,
        resource_managers: List[AttentionStateManager],
    ):
        self.args = args
        self.dp_world_size = self.args.tp // self.args.dp
        self.device_id = device_id
        self.task_in_queue = task_in_queue
        self.task_out_queue = task_out_queue
        self.resource_managers = resource_managers
        # 本机 PUSH 到 pd_report。第一次发送时才 connect。
        self.pd_report_push = ReportIpc.Push()
        kv_move_buffer = allocate_transfer_buffer(
            self.resource_managers[device_id], self.args.pd_kv_page_num, device=f"cuda:{device_id}"
        )
        self.kv_move_buffer = kv_move_buffer
        self.copy_cuda_stream = torch.cuda.Stream(priority=-1)
        pd_operator = self.resource_managers[device_id].get_pd_operator()
        pd_page_kind_payload_bytes = {}
        for kind in ("kv", "att_state"):
            payload_bytes = pd_operator.get_pd_page_kind_payload_bytes(kind)
            if payload_bytes > 0:
                pd_page_kind_payload_bytes[kind] = payload_bytes
        configure_nixl_pix_hca(device_id)
        self.transporter = create_kv_transporter(
            args=self.args,
            node_id=self.args.pd_node_id,
            tp_idx=device_id,
            kv_move_buffer=kv_move_buffer,
            pd_page_kind_payload_bytes=pd_page_kind_payload_bytes,
        )
        self._poll_active_sleep_sec = max(0.0, float(os.getenv("LIGHTLLM_PD_TRANS_POLL_INTERVAL_SEC", "0.0002")))
        self._timeout_check_interval_sec = _parse_timeout_check_interval_sec()
        self._decode_transfer_timeout_secs = get_pd_transfer_timeout_secs(is_prefill=False)
        self._page_quarantine_cooldown_sec = _parse_page_quarantine_cooldown_sec()
        # Fail closed by default: keep advertised NIXL pages + inbound-write refs quarantined until
        # explicit DONE or peer_write_quiesced ACK unless operator opts into cooldown-only recovery.
        self._quarantine_require_ack = os.getenv("LIGHTLLM_PD_QUARANTINE_REQUIRE_ACK", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        self._quarantine_lock = threading.Lock()
        # dst_page_index -> (task_key, release_monotonic_deadline, optional_xfer_handle, prefill_agent_name)
        self._quarantined_pages: Dict[int, tuple[str, float, object, Optional[str]]] = {}
        # task_key -> dst_page_index (enables immediate page release when a late WRITE done/quiesced error arrives)
        self._quarantined_keys: Dict[str, int] = {}
        self.recv_task_group_queue = queue.Queue()
        self.waiting_dict_lock = threading.Lock()
        self.waiting_dict: Dict[str, PDChunckedTransTask] = {}
        # Tasks that received WRITE REQUEST and are queued in request_page_task_queue
        # waiting for a free dst_page_index (protected by self.waiting_dict_lock).
        self._queued_page_tasks: Dict[str, PDChunckedTransTask] = {}
        self.request_page_task_queue = queue.Queue()
        self.ready_page_task_queue = queue.Queue()
        self.success_queue = queue.Queue()
        self.failed_queue = queue.Queue()

        self.page_index_queue = queue.Queue()
        for page_index in range(self.args.pd_kv_page_num):
            self.page_index_queue.put(page_index)

        # warmup 预先加载一次kv 数据到 mem manager，避免第一次拷贝时出现卡顿。
        self._warmup()
        configure_process_gc(process_label="decode_trans", rank=device_id)

        for func in [
            self.recv_task_loop,
            self.dispatch_task_loop,
            self.accept_peer_task_loop,
            self.request_page_loop,
            self.read_page_to_mems_loop,
            self.success_loop,
            self.fail_loop,
        ]:
            threading.Thread(target=func, daemon=True).start()
        return

    def _warmup(self):
        for dp_index in range(self.args.dp // self.args.nnodes):
            with torch.cuda.stream(stream=self.copy_cuda_stream):
                cpu_token_indices = torch.tensor([0], dtype=torch.long, device="cpu")
                token_indices = cpu_token_indices.cuda(device=self.kv_move_buffer.device, non_blocking=True)
                copy_page(
                    node_att_managers=self.resource_managers,
                    pd_page_buffers=self.kv_move_buffer,
                    write_to_pd_page=False,
                    token_indices=token_indices,
                    pd_page_index=0,
                    dp_rank_in_node=dp_index,
                    tp_world_size=self.dp_world_size,
                )
                torch.cuda.current_stream().synchronize()
        return

    @log_exception
    def recv_task_loop(self):
        while True:
            obj: Union[PDChunckedTransTaskGroup, PDAbortReq] = self.task_in_queue.get()
            if isinstance(obj, PDChunckedTransTaskGroup):
                self.recv_task_group_queue.put(obj)
            elif isinstance(obj, PDAbortReq):
                self._abort(request_id=obj.request_id)
            else:
                assert False, f"recv error obj {obj}"

    def _get_queued_page_tasks(self) -> Dict[str, PDChunckedTransTask]:
        queued = getattr(self, "_queued_page_tasks", None)
        if queued is None:
            queued = {}
            self._queued_page_tasks = queued
        return queued

    def _is_queued_task_cancelled_locked(self, key: str, trans_task: PDChunckedTransTask) -> bool:
        if getattr(trans_task, "_queued_cancelled", False):
            return True
        if getattr(trans_task, "_queued_for_page", False):
            return self._get_queued_page_tasks().get(key) is not trans_task
        return False

    def _abort(self, request_id: int, error_info: str = "aborted req"):
        aborted_tasks = []
        with self.waiting_dict_lock:
            for key, trans_task in list(self.waiting_dict.items()):
                if trans_task.request_id == request_id and trans_task.dst_page_index is None:
                    # 对于 已经分配了page index 的任务，不能直接失败，需要两边走完正常流程再失败，不然可能
                    # 出现复杂的异步协同问题。
                    aborted_tasks.append(self.waiting_dict.pop(key))
            queued_page_tasks = self._get_queued_page_tasks()
            for key, trans_task in list(queued_page_tasks.items()):
                if trans_task.request_id == request_id:
                    popped = queued_page_tasks.pop(key)
                    popped._queued_cancelled = True
                    aborted_tasks.append(popped)

        for trans_task in aborted_tasks:
            trans_task.error_info = error_info
            self.failed_queue.put(trans_task)
        return

    @log_exception
    def dispatch_task_loop(self):
        while True:
            trans_task_group: PDChunckedTransTaskGroup = self.recv_task_group_queue.get()

            with self.waiting_dict_lock:
                shared_time_out_mark = _SharedTimeOutMark()
                for task in trans_task_group.task_list:
                    task.shared_time_out_mark = shared_time_out_mark
                    if task.need_transfer_page():
                        self.waiting_dict[task.get_key()] = task
                    else:
                        task.start_trans_time = time.time()
                        self.success_queue.put((None, None, task))

            # 任务已经进 waiting_dict，这时才把 KV 握手交给本机 httpserver。
            self._push_up_kv_status(task=trans_task_group.task_list[0])

    def _push_up_kv_status(self, task: PDChunckedTransTask) -> None:
        # Prefill 拿到端点就会来写，所以必须晚于 waiting_dict 插入。
        decode_node_info = PDDecodeNodeInfo(
            decode_node_id=self.args.pd_node_id,
            pd_master_node_id=task.pd_master_node_id,
            agent_name=self.transporter.agent_name,
            agent_metadata=self.transporter.agent_metadata,
            num_pages=self.transporter.num_pages,
            page_reg_desc=self.transporter.local_page_mem_desc,
            request_id=task.request_id,
            ready_kv_len=task.start_kv_index,
        )
        up_status = PDUpKVStatus(
            group_request_id=task.request_id,
            pd_master_node_id=task.pd_master_node_id,
            pd_kv_trans_params=pickle.dumps(decode_node_info),
        )
        # 送给本机 pd_report，由它按状态上的 pd_master_node_id 写到对应 Master 的 /pd_report。
        self.pd_report_push.send(message=up_status)

    def _handle_peer_notify(self, notify_obj: PDChunckedTransTask) -> None:
        # 请求有错误
        if notify_obj.error_info is not None:
            err_key = notify_obj.get_key()
            peer_quiesced = bool(getattr(notify_obj, "peer_write_quiesced", False))
            # 直接清理掉所有的相关请求。
            with self.waiting_dict_lock:
                local_trans_task = self.waiting_dict.get(err_key)
                if local_trans_task is not None and getattr(local_trans_task, "_ready_send_in_progress", False):
                    prev = getattr(local_trans_task, "_deferred_peer_error", None)
                    prev_quiesced = prev[1] if prev is not None else False
                    local_trans_task._deferred_peer_error = (
                        notify_obj.error_info,
                        prev_quiesced or peer_quiesced,
                    )
                    handled_task = local_trans_task
                else:
                    local_trans_task = self.waiting_dict.pop(err_key, None)
                    if local_trans_task is None:
                        local_trans_task = self._get_queued_page_tasks().pop(err_key, None)
                        if local_trans_task is not None:
                            local_trans_task._queued_cancelled = True
                    handled_task = local_trans_task
                    if local_trans_task is not None:
                        local_trans_task.error_info = notify_obj.error_info
                        if peer_quiesced:
                            local_trans_task.peer_write_quiesced = True
                        # Publish quarantine atomically with removal from waiting_dict so a
                        # subsequent late DONE/error notify cannot race ahead of fail_loop.
                        self._quarantine_or_recycle_page(local_trans_task)
                        self.failed_queue.put(local_trans_task)

            if handled_task is None and peer_quiesced:
                if self._release_quarantined_page_for_key(err_key):
                    logger.info(
                        "released quarantined dst_page after peer_write_quiesced error notify: "
                        f"{notify_obj.to_str()}"
                    )

            # For two-sided matched transports (NCCL), coordinate peer communicator reset
            # on Decode when Prefill reports an abort/unmatched-READY error.
            peer_name = (
                handled_task.prefill_agent_name
                if handled_task is not None and handled_task.prefill_agent_name
                else notify_obj.prefill_agent_name
            )
            self._reset_matched_peer_if_needed(
                peer_name, f"prefill error notify req={notify_obj.request_id}"
            )

            self._abort(
                request_id=notify_obj.request_id,
                error_info=notify_obj.error_info,
            )
            return

        # 到了请求页面的阶段
        remote_trans_task = notify_obj
        if remote_trans_task.write_stage == "request":
            req_key = remote_trans_task.get_key()
            with self.waiting_dict_lock:
                local_trans_task = self.waiting_dict.pop(req_key, None)
                if local_trans_task is not None:
                    local_trans_task.shared_time_out_mark.update()
                    local_trans_task.prefill_agent_name = remote_trans_task.prefill_agent_name
                    local_trans_task.prefill_agent_metadata = remote_trans_task.prefill_agent_metadata
                    local_trans_task.prefill_num_pages = remote_trans_task.prefill_num_pages
                    local_trans_task.prefill_page_reg_desc = remote_trans_task.prefill_page_reg_desc
                    local_trans_task._queued_for_page = True
                    local_trans_task._queued_cancelled = False
                    self._get_queued_page_tasks()[req_key] = local_trans_task
                    self.request_page_task_queue.put(local_trans_task)
            if local_trans_task is not None:
                if self.args.pd_detail_log:
                    logger.debug(f"recv WRITE request from prefill: {remote_trans_task.to_str()}")
            else:
                # This does not necessarily mean the WRITE protocol state is corrupted.
                # A common benign case is: decode has already received an abort for this
                # request and removed its waiting task, while prefill's NIXL WRITE request
                # notify arrives later. Keep the original cleanup/error path so true
                # missing-task bugs are still visible, but make the log explicit enough
                # to avoid misclassifying abort-after-cleanup as a transfer failure.
                logger.warning(
                    "can not find waiting WRITE task for request notify, "
                    "possibly because request was already aborted and cleaned on decode side: "
                    f"{remote_trans_task.to_str()}"
                )
                # 发一个error信息回去给 prefill 节点，让其可以知道这边有问题了，它可以选择其他清理掉请求。
                remote_trans_task.error_info = "can not find waiting WRITE task for request notify"
                self.transporter.send_error_info_to_prefill_node(trans_task=remote_trans_task)

            return

        # prefill 写完数据到了 done 阶段
        if remote_trans_task.write_stage == "done":
            done_key = remote_trans_task.get_key()
            with self.waiting_dict_lock:
                local_trans_task = self.waiting_dict.pop(done_key, None)
            if local_trans_task is not None:
                local_trans_task._write_done_received = True
                local_trans_task.shared_time_out_mark.update()
                local_trans_task.first_gen_token_id = remote_trans_task.first_gen_token_id
                local_trans_task.first_gen_token_logprob = remote_trans_task.first_gen_token_logprob
                self.ready_page_task_queue.put(local_trans_task)
                if self.args.pd_detail_log:
                    logger.debug(f"recv WRITE done from prefill: {remote_trans_task.to_str()}")
            elif self._release_quarantined_page_for_key(done_key):
                logger.info(
                    "released quarantined dst_page after late WRITE done notify: "
                    f"{remote_trans_task.to_str()}"
                )
            else:
                # Same race as the WRITE request stage: decode may have cleaned the
                # waiting task because the request was aborted, then a late done notify
                # arrives from prefill. Preserve the original error path, but make the
                # diagnostic tell future readers this can be abort-related noise.
                logger.warning(
                    "can not find waiting WRITE task for done notify, "
                    "possibly because request was already aborted and cleaned on decode side: "
                    f"{remote_trans_task.to_str()}"
                )
                # 发一个error信息回去给 prefill 节点，让其可以知道这边有问题了，它可以选择其他清理掉请求。
                remote_trans_task.error_info = "can not find waiting WRITE task for done notify"
                self.transporter.send_error_info_to_prefill_node(trans_task=remote_trans_task)
            return

    @log_exception
    def accept_peer_task_loop(
        self,
    ):
        torch.cuda.set_device(self.device_id)
        timeout_check_interval = getattr(self, "_timeout_check_interval_sec", None)
        if timeout_check_interval is None:
            timeout_check_interval = _parse_timeout_check_interval_sec()
        next_timeout_check = 0.0
        while True:
            # notify update
            try:
                notifies_dict = self.transporter.get_new_notifs()
            except BaseException as e:
                logger.error(f"get new notifies failed: {str(e)}")
                logger.exception(str(e))
                notifies_dict = {}

            if notifies_dict:
                for remote_agent_name, _notify_list in notifies_dict.items():
                    for notify in _notify_list:
                        try:
                            notify_obj = pickle.loads(notify)
                        except:
                            notify_obj = None

                        if not isinstance(notify_obj, PDChunckedTransTask):
                            continue

                        self._handle_peer_notify(notify_obj)

            now_monotonic = time.monotonic()
            if now_monotonic >= next_timeout_check:
                self._check_tasks_time_out()
                self._drain_quarantined_pages(now_monotonic)
                next_timeout_check = now_monotonic + timeout_check_interval
            if not notifies_dict:
                poll_sleep = getattr(self, "_poll_active_sleep_sec", 0.0002)
                time.sleep(poll_sleep if (self.waiting_dict or self._get_queued_page_tasks()) else 0.001)

    def _check_tasks_time_out(self):
        with self.waiting_dict_lock:
            timeout_tasks = []
            for key, trans_task in list(self.waiting_dict.items()):
                if getattr(trans_task, "_ready_send_in_progress", False):
                    continue
                if trans_task.shared_time_out_mark.time_out(trans_task):
                    popped = self.waiting_dict.pop(key)
                    # Publish quarantine atomically with removal from waiting_dict so a late
                    # DONE notify arriving before fail_loop runs always finds and releases it.
                    self._quarantine_or_recycle_page(popped)
                    timeout_tasks.append(popped)
            queued_page_tasks = self._get_queued_page_tasks()
            for key, trans_task in list(queued_page_tasks.items()):
                if trans_task.shared_time_out_mark.time_out(trans_task):
                    popped = queued_page_tasks.pop(key)
                    popped._queued_cancelled = True
                    timeout_tasks.append(popped)

        reset_peers = set()
        for trans_task in timeout_tasks:
            if (
                trans_task.prefill_agent_name
                and trans_task.prefill_agent_name not in reset_peers
                and (getattr(trans_task, "_ready_sent", False) or trans_task.xfer_handle is not None)
            ):
                reset_peers.add(trans_task.prefill_agent_name)
                self._reset_matched_peer_if_needed(
                    trans_task.prefill_agent_name,
                    f"decode timeout req={trans_task.request_id}",
                )
            trans_task.error_info = "time out in accept_peer_task_loop"
            self.failed_queue.put(trans_task)
        return

    def _is_matched_two_sided_transport(self) -> bool:
        transporter = getattr(self, "transporter", None)
        if transporter is None:
            return False
        return bool(
            getattr(transporter, "requires_matched_send", False)
            or type(transporter).__name__ == "NcclKVTransporter"
        )

    def _reset_matched_peer_if_needed(self, peer_name: Optional[str], reason: str) -> None:
        """Tear down/reset a matched two-sided (NCCL) peer communicator on Decode to stay paired with Prefill."""
        if not peer_name or not self._is_matched_two_sided_transport():
            return
        transporter = getattr(self, "transporter", None)
        if transporter is None or not hasattr(transporter, "remove_remote_agent"):
            return
        logger.warning(
            f"Resetting Decode two-sided matched peer communicator peer={peer_name} ({reason}) "
            f"to stay synchronized with Prefill"
        )
        try:
            transporter.remove_remote_agent(peer_name=peer_name)
        except BaseException as e:
            logger.warning(f"Failed resetting Decode matched peer {peer_name}: {e}")

    def _is_xfer_handle_still_running(self, xfer_handle) -> bool:
        if xfer_handle is None:
            return False
        try:
            if hasattr(xfer_handle, "check_status"):
                return xfer_handle.check_status() == "PROC"
            transporter = getattr(self, "transporter", None)
            if transporter is not None and hasattr(transporter, "check_handle_status"):
                return transporter.check_handle_status(xfer_handle) == "PROC"
        except BaseException:
            return False
        return False

    def _acquire_inbound_write_ref(self, task_key: str) -> None:
        transporter = getattr(self, "transporter", None)
        if transporter is not None and hasattr(transporter, "acquire_inbound_write_ref"):
            transporter.acquire_inbound_write_ref(task_key)

    def _release_inbound_write_ref(self, task_key: str) -> None:
        transporter = getattr(self, "transporter", None)
        if transporter is not None and hasattr(transporter, "release_inbound_write_ref"):
            transporter.release_inbound_write_ref(task_key)

    def _fence_unresponsive_peer(self, peer_name: Optional[str]) -> bool:
        """Fence an unresponsive peer; fail closed unless native removal explicitly returns True."""
        if not peer_name:
            return False
        transporter = getattr(self, "transporter", None)
        if transporter is None:
            return False
        try:
            if hasattr(transporter, "fence_remote_agent"):
                return transporter.fence_remote_agent(peer_name) is True
            if hasattr(transporter, "remove_remote_agent"):
                return transporter.remove_remote_agent(peer_name) is True
            return False
        except BaseException as e:
            logger.warning(f"Failed fencing unresponsive prefill peer {peer_name}: {e}")
            return False

    def _quarantine_or_recycle_page(
        self, trans_task: PDChunckedTransTask, had_local_xfer_handle: bool = False
    ) -> bool:
        page_index = trans_task.dst_page_index
        if page_index is None:
            return False
        trans_task.dst_page_index = None
        task_key = trans_task.get_key()
        cooldown_sec = getattr(self, "_page_quarantine_cooldown_sec", 0.0)
        xfer_handle = trans_task.xfer_handle
        local_recv_running = self._is_xfer_handle_still_running(xfer_handle)
        nixl_exposed = (
            xfer_handle is None
            and not had_local_xfer_handle
            and getattr(trans_task, "_ready_sent", False)
            and not getattr(trans_task, "_write_done_received", False)
            and not getattr(trans_task, "peer_write_quiesced", False)
        )
        needs_quarantine = local_recv_running or nixl_exposed
        if not needs_quarantine:
            self._release_inbound_write_ref(task_key)
            self.page_index_queue.put(page_index)
            return False
        release_at = time.monotonic() + max(cooldown_sec, 0.0)
        quarantine_lock = getattr(self, "_quarantine_lock", None)
        if quarantine_lock is None:
            quarantine_lock = threading.Lock()
            self._quarantine_lock = quarantine_lock
        quarantined_pages = getattr(self, "_quarantined_pages", None)
        if quarantined_pages is None:
            quarantined_pages = {}
            self._quarantined_pages = quarantined_pages
        quarantined_keys = getattr(self, "_quarantined_keys", None)
        if quarantined_keys is None:
            quarantined_keys = {}
            self._quarantined_keys = quarantined_keys
        with quarantine_lock:
            quarantined_pages[page_index] = (
                task_key,
                release_at,
                xfer_handle if local_recv_running else None,
                trans_task.prefill_agent_name,
            )
            quarantined_keys[task_key] = page_index
        logger.warning(
            f"Quarantined decode dst_page_index={page_index} for task={task_key} "
            f"(local_recv_running={local_recv_running}, cooldown={cooldown_sec:.1f}s)"
        )
        return local_recv_running

    def _release_quarantined_page_for_key(self, task_key: str) -> bool:
        quarantine_lock = getattr(self, "_quarantine_lock", None)
        if quarantine_lock is None:
            return False
        page_index = None
        local_handle = None
        with quarantine_lock:
            candidate_page = self._quarantined_keys.get(task_key)
            if candidate_page is not None:
                entry = self._quarantined_pages.get(candidate_page)
                # For local NCCL receives, never recycle while the local recv stream is still running.
                if entry is not None and entry[2] is not None and self._is_xfer_handle_still_running(entry[2]):
                    return False
                local_handle = entry[2] if entry is not None else None
                self._quarantined_keys.pop(task_key, None)
                self._quarantined_pages.pop(candidate_page, None)
                page_index = candidate_page
        if page_index is not None:
            transporter = getattr(self, "transporter", None)
            if local_handle is not None and transporter is not None and hasattr(transporter, "release_xfer_handle"):
                transporter.release_xfer_handle(local_handle)
            self._release_inbound_write_ref(task_key)
            self.page_index_queue.put(page_index)
            return True
        return False

    def _drain_quarantined_pages(self, now_monotonic: Optional[float] = None) -> List[int]:
        quarantine_lock = getattr(self, "_quarantine_lock", None)
        if quarantine_lock is None:
            return []
        if now_monotonic is None:
            now_monotonic = time.monotonic()
        require_ack = getattr(self, "_quarantine_require_ack", True)
        released_entries: List[tuple[int, str, object]] = []
        nixl_candidates: List[tuple[int, str, Optional[str]]] = []
        with quarantine_lock:
            for page_index, entry in list(self._quarantined_pages.items()):
                task_key, release_at, local_handle = entry[0], entry[1], entry[2]
                peer_name = entry[3] if len(entry) > 3 else None
                if local_handle is not None:
                    # NCCL local receive handle: release only once local recv completes or errors.
                    if self._is_xfer_handle_still_running(local_handle):
                        continue
                    self._quarantined_pages.pop(page_index, None)
                    if self._quarantined_keys.get(task_key) == page_index:
                        self._quarantined_keys.pop(task_key, None)
                    released_entries.append((page_index, task_key, local_handle))
                else:
                    if require_ack or now_monotonic < release_at:
                        continue
                    # Do NOT pop unquiesced NIXL pages until peer fencing succeeds.
                    nixl_candidates.append((page_index, task_key, peer_name))

        if nixl_candidates:
            fenced_ok: Dict[Optional[str], bool] = {}
            for _, _, peer_name in nixl_candidates:
                if peer_name in fenced_ok:
                    continue
                if peer_name:
                    logger.warning(
                        f"Quarantine cooldown expired without DONE/quiescence ACK for peer={peer_name}; "
                        f"fencing remote agent before recovering decode page(s)"
                    )
                ok = self._fence_unresponsive_peer(peer_name)
                fenced_ok[peer_name] = ok
                if not ok:
                    logger.warning(
                        f"Peer fence deferred/failed for peer={peer_name}; keeping decode page(s) and "
                        f"inbound-write ref quarantined for retry"
                    )
            with quarantine_lock:
                for page_index, task_key, peer_name in nixl_candidates:
                    if not fenced_ok.get(peer_name, False):
                        continue
                    cur_entry = self._quarantined_pages.get(page_index)
                    if cur_entry is None or cur_entry[0] != task_key:
                        continue
                    self._quarantined_pages.pop(page_index, None)
                    if self._quarantined_keys.get(task_key) == page_index:
                        self._quarantined_keys.pop(task_key, None)
                    released_entries.append((page_index, task_key, None))

        released_pages: List[int] = []
        transporter = getattr(self, "transporter", None)
        for page_index, task_key, local_handle in released_entries:
            if local_handle is not None and transporter is not None and hasattr(transporter, "release_xfer_handle"):
                transporter.release_xfer_handle(local_handle)
            self._release_inbound_write_ref(task_key)
            self.page_index_queue.put(page_index)
            released_pages.append(page_index)
        if released_pages:
            logger.info(f"Released {len(released_pages)} quarantined decode page(s) after cooldown: {released_pages}")
        return released_pages

    def _process_request_page_task(self, dst_page_index: int, trans_task: PDChunckedTransTask) -> bool:
        key = trans_task.get_key()
        acquire_err = None
        removed_task = None
        with self.waiting_dict_lock:
            if self._is_queued_task_cancelled_locked(key, trans_task):
                self.page_index_queue.put(dst_page_index)
                return False
            queued_page_tasks = self._get_queued_page_tasks()
            if queued_page_tasks.get(key) is trans_task:
                queued_page_tasks.pop(key, None)
            trans_task._queued_for_page = False
            trans_task.dst_page_index = dst_page_index
            trans_task.start_trans_time = time.time()
            trans_task._ready_sent = False
            trans_task._write_done_received = False
            trans_task._ready_send_in_progress = False
            trans_task._deferred_peer_error = None
            try:
                self._acquire_inbound_write_ref(key)
            except BaseException as e:
                # Failed before inserting into waiting_dict or advertising READY (e.g. shutting down).
                self._quarantine_or_recycle_page(trans_task)
                removed_task = trans_task
                acquire_err = e
            else:
                trans_task._ready_sent = True
                trans_task._ready_send_in_progress = True
                self.waiting_dict[key] = trans_task

        if removed_task is not None:
            logger.error(f"send write ready task to prefill node failed: {trans_task.to_str()}")
            logger.exception(str(acquire_err))
            self.transporter.remove_remote_agent(peer_name=removed_task.prefill_agent_name)
            removed_task.error_info = f"send write ready task to prefill node failed: {str(acquire_err)}"
            self.failed_queue.put(removed_task)
            return False

        try:
            self.transporter.send_write_ready_task_to_prefill_node(trans_task=trans_task)
        except BaseException as e:
            with self.waiting_dict_lock:
                trans_task._ready_send_in_progress = False
                deferred_err = getattr(trans_task, "_deferred_peer_error", None)
                trans_task._deferred_peer_error = None
                existing = self.waiting_dict.get(key)
                if existing is trans_task and (existing.xfer_handle is None or deferred_err is not None):
                    removed_task = self.waiting_dict.pop(key, None)
                    if removed_task is not None:
                        if deferred_err is not None and deferred_err[1]:
                            removed_task.peer_write_quiesced = True
                        self._quarantine_or_recycle_page(removed_task)
                else:
                    removed_task = None
            logger.error(f"send write ready task to prefill node failed: {trans_task.to_str()}")
            logger.exception(str(e))
            if removed_task is not None:
                self.transporter.remove_remote_agent(peer_name=removed_task.prefill_agent_name)
                removed_task.error_info = f"send write ready task to prefill node failed: {str(e)}"
                self.failed_queue.put(removed_task)
            return False

        with self.waiting_dict_lock:
            trans_task._ready_send_in_progress = False
            deferred_err = getattr(trans_task, "_deferred_peer_error", None)
            if deferred_err is not None:
                trans_task._deferred_peer_error = None
                existing = self.waiting_dict.get(key)
                if existing is trans_task:
                    deferred_task = self.waiting_dict.pop(key, None)
                    if deferred_task is not None:
                        deferred_task.error_info = deferred_err[0]
                        if deferred_err[1]:
                            deferred_task.peer_write_quiesced = True
                        self._quarantine_or_recycle_page(deferred_task)
                        self.failed_queue.put(deferred_task)
                        return False
        return True

    @log_exception
    def request_page_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.request_page_task_queue.get()
            key = trans_task.get_key()
            with self.waiting_dict_lock:
                if self._is_queued_task_cancelled_locked(key, trans_task):
                    continue
            dst_page_index = self.page_index_queue.get()
            self._process_request_page_task(dst_page_index=dst_page_index, trans_task=trans_task)

        return

    @log_exception
    def read_page_to_mems_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.ready_page_task_queue.get()
            if trans_task.xfer_handle is not None:
                # 只有 NCCL 接收端会创建本地 Xfer 句柄；NIXL 的远端 WRITE 完成通知
                # 已代表其写入完成，不经过这里的本地 CUDA event 轮询。
                # P 的 done 不代表 D 本地接收已完成；统一轮询传输状态，
                # 直到接收 event 完成后，独立搬运流才读取 PD 页。
                while True:
                    status = self.transporter.check_task_status(trans_task=trans_task)
                    if status == "PROC":
                        time.sleep(getattr(self, "_poll_active_sleep_sec", 0.0002) or 0.0002)
                        continue
                    if status != "DONE":
                        trans_task.error_info = trans_task.xfer_handle.error_info
                        self.failed_queue.put(trans_task)
                    break
                if status != "DONE":
                    continue
            copy_start_event = torch.cuda.Event(enable_timing=True)
            copy_end_event = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream=self.copy_cuda_stream):
                copy_start_event.record(self.copy_cuda_stream)
                # 只有 KV 页使用 token 索引；att_state 直接按请求槽位搬运运行态。
                token_indices = None
                if trans_task.page_kind == "kv":
                    cpu_token_indices = torch.tensor(trans_task.mem_indexes, dtype=torch.long, device="cpu")
                    # 索引上传和后续页拷贝使用同一流，保证执行顺序。
                    token_indices = cpu_token_indices.cuda(device=self.kv_move_buffer.device, non_blocking=True)
                copy_page(
                    node_att_managers=self.resource_managers,
                    pd_page_buffers=self.kv_move_buffer,
                    write_to_pd_page=False,
                    token_indices=token_indices,
                    pd_page_index=trans_task.dst_page_index,
                    dp_rank_in_node=trans_task.decode_dp_index,
                    tp_world_size=self.dp_world_size,
                    task_kind=trans_task.page_kind,
                    req_idx=trans_task.req_idx,
                    state_token_len=trans_task.end_kv_index if trans_task.page_kind == "att_state" else None,
                )
                copy_end_event.record(self.copy_cuda_stream)
            self.success_queue.put((copy_end_event, copy_start_event, trans_task))

    @log_exception
    def success_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            copy_end_event, copy_start_event, trans_task = self.success_queue.get()
            trans_task: PDChunckedTransTask = trans_task
            copy_end_event: Optional[torch.cuda.Event] = copy_end_event
            copy_start_event: Optional[torch.cuda.Event] = copy_start_event
            read_page_gpu_time_ms = -1.0
            if copy_end_event is not None:
                copy_end_event.synchronize()
                read_page_gpu_time_ms = copy_start_event.elapsed_time(copy_end_event)

            if trans_task.dst_page_index is not None:
                self._release_inbound_write_ref(trans_task.get_key())
                self.page_index_queue.put(trans_task.dst_page_index)

            if trans_task.xfer_handle is not None:
                self.transporter.release_xfer_handle(trans_task.xfer_handle)

            ret = trans_task.createRetObj()
            self.task_out_queue.put(ret)

            if self.args.pd_detail_log:
                if trans_task.start_trans_time is not None:
                    logger.debug(
                        f"trans task ret success:{ret} cost time: {trans_task.transfer_time()} s "
                        f"read_page_gpu_time: {read_page_gpu_time_ms:.3f} ms"
                    )
                else:
                    logger.debug(f"trans task ret success:{ret}")

    @log_exception
    def fail_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.failed_queue.get()
            had_xfer_handle = trans_task.xfer_handle is not None

            # Release quiescent transfer handles before recycling pages so an in-flight handle
            # never references a recycled page; if a local recv handle is still PROC, keep it
            # alive for _quarantine_or_recycle_page to pin the page until completion.
            if trans_task.xfer_handle is not None and not self._is_xfer_handle_still_running(trans_task.xfer_handle):
                self.transporter.release_xfer_handle(trans_task.xfer_handle)
                trans_task.xfer_handle = None

            # Quarantine exposed NIXL pages or still-running local recv pages until safe cooldown/completion.
            quarantined_local_handle = self._quarantine_or_recycle_page(
                trans_task, had_local_xfer_handle=had_xfer_handle
            )

            if (
                not quarantined_local_handle
                and trans_task.xfer_handle is not None
                and not self._is_xfer_handle_still_running(trans_task.xfer_handle)
            ):
                self.transporter.release_xfer_handle(trans_task.xfer_handle)
                trans_task.xfer_handle = None

            ret = trans_task.createRetObj()
            self.task_out_queue.put(ret)
            if trans_task.error_info != "aborted req" or self.args.pd_detail_log:
                logger.warning(f"trans task ret fail:{ret}")

            if trans_task.error_info is not None:
                if trans_task.prefill_agent_name and (
                    getattr(trans_task, "_ready_sent", False) or had_xfer_handle
                ):
                    self._reset_matched_peer_if_needed(
                        trans_task.prefill_agent_name,
                        f"decode fail_loop req={trans_task.request_id}",
                    )
                # 提前终结所有有问题的属于同一个请求的任务。
                self._abort(
                    request_id=trans_task.request_id,
                    error_info=trans_task.error_info,
                )
                self.transporter.send_error_info_to_prefill_node(trans_task=trans_task)


class _SharedTimeOutMark:
    """Pending pages share request progress; active pages keep their own deadline."""

    def __init__(self):
        self.update()

    def update(self):
        self.time_mark = time.time()

    def time_out(self, task: PDChunckedTransTask) -> bool:
        if task.start_trans_time is not None:
            return task.time_out()
        return time.time() - self.time_mark > task.time_out_secs
