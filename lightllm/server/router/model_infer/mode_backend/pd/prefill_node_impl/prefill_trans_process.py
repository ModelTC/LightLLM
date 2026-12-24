import torch
import logging
import time
import inspect
import threading
import setproctitle
import torch.multiprocessing as mp
import queue
import pickle
import copy
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union
from lightllm.utils.log_utils import init_logger
from lightllm.common.kv_cache_mem_manager import MemoryManager
from lightllm.server.pd_io_struct import PDAbortReq, PDChunckedTransTask, PDTransferStatus
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.server.core.objs import StartArgs
from ..kv_transporter import create_kv_transporter
from lightllm.utils.error_utils import log_exception
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.dist_utils import set_current_device_id
from lightllm.utils.process_check import install_fatal_thread_excepthook, start_parent_check_thread


logger = init_logger(__name__)


def start_prefill_trans_process(
    args,
    device_id,
    task_in_queue: mp.Queue,
    task_out_queue: mp.Queue,
    up_status_in_queue: Optional[mp.SimpleQueue] = None,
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
    module_ready = False
    install_fatal_thread_excepthook()
    start_parent_check_thread()
    import lightllm.utils.rpyc_fix_utils as _

    import os

    # prefill source-side page copy and UCX progress are on the request critical path.
    os.environ["CUDA_MPS_CLIENT_PRIORITY"] = "0"

    torch.backends.cudnn.enabled = False
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::prefill_trans:Device{device_id}")

    try:
        set_current_device_id(device_id)
        torch.cuda.set_device(device_id)
        graceful_registry(inspect.currentframe().f_code.co_name)
        task_out_queue.put("proc_start")

        # 从共享内存读取所有rank的mem_manager
        node_world_size = args.tp // args.nnodes
        mem_managers: List[MemoryManager] = [
            MemoryManager.loads_from_shm(rank_in_node=rank) for rank in range(node_world_size)
        ]

        task_out_queue.put("get_mem_managers_ok")

        manager = _PrefillTransModule(
            args=args,
            device_id=device_id,
            task_in_queue=task_in_queue,
            task_out_queue=task_out_queue,
            mem_managers=mem_managers,
        )
        assert manager is not None
        task_out_queue.put("module_ready")
        module_ready = True

        while True:
            time.sleep(100)

    except Exception as e:
        if not module_ready:
            task_out_queue.put("init_failed")
        logger.exception(str(e))
        logger.error(f"Fatal error happened in kv trans process: {e}")
        pass


@dataclass
class _WriteRecovery:
    original: PDChunckedTransTask
    fence: PDChunckedTransTask
    next_check_time: float = 0.0
    deadline: float = 0.0
    post_confirmed: bool = False
    attempts: int = 0
    retired_handles: List[object] = field(default_factory=list)


class _PrefillTransModule:
    def __init__(
        self,
        args: StartArgs,
        device_id: int,
        task_in_queue: mp.Queue,
        task_out_queue: mp.Queue,
        mem_managers: List[MemoryManager],
    ) -> None:
        self.args = args
        self.dp_world_size = self.args.tp // self.args.dp
        self.device_id = device_id
        self.task_in_queue = task_in_queue
        self.task_out_queue = task_out_queue
        self.mem_managers = mem_managers

        cur_mem_manager: MemoryManager = self.mem_managers[device_id]
        kv_move_buffer = cur_mem_manager.alloc_paged_kv_move_buffer(
            page_num=self.args.pd_kv_page_num, page_size=self.args.pd_kv_page_size
        )
        self.copy_cuda_stream = torch.cuda.Stream(priority=-1)
        self.transporter = create_kv_transporter(
            args=self.args,
            node_id=self.args.pd_node_id,
            tp_idx=device_id,
            kv_move_buffer=kv_move_buffer,
        )
        self.waiting_dict_lock = threading.Lock()
        self.waiting_dict: Dict[str, PDChunckedTransTask] = {}
        self.use_write_quiescence = args.pd_trans_mode == "nixl"
        self.quarantined_tasks: Dict[str, PDChunckedTransTask] = {}
        self.write_recoveries: Dict[str, _WriteRecovery] = {}
        if self.use_write_quiescence:
            self.transfer_status = PDTransferStatus(args)
            self.transfer_status.set_quarantined_pages(device_id, 0)

        self.local_copy_kv_queue = queue.Queue()
        self.ready_transfer_queue = queue.Queue()
        self.write_peer_kv_queue = queue.Queue()
        self.success_queue = queue.Queue()
        self.failed_queue = queue.Queue()

        self.page_index_queue = queue.Queue()
        for page_index in range(self.args.pd_kv_page_num):
            self.page_index_queue.put(page_index)

        # warmup 预先执行一次 kv 写入 page buffer，避免第一次拷贝时出现卡顿。
        self._warmup()

        for func in [
            self.recv_task_loop,
            self.local_copy_kv_loop,
            self.ready_transfer_loop,
            self.accept_decode_write_task_loop,
            self.write_peer_kv_loop,
            self.update_task_status_loop,
            self.success_loop,
            self.fail_loop,
        ]:
            threading.Thread(target=func, daemon=True).start()
        return

    def _warmup(self):
        cur_mem = self.mem_managers[self.device_id]
        for dp_index in range(self.args.dp // self.args.nnodes):
            with torch.cuda.stream(stream=self.copy_cuda_stream):
                cur_mem.write_mem_to_page_kv_move_buffer(
                    mem_indexes=[0],
                    page_index=0,
                    dp_index=dp_index,
                    mem_managers=self.mem_managers,
                    dp_world_size=self.dp_world_size,
                )
                torch.cuda.current_stream().synchronize()
        if hasattr(cur_mem, "warmup_pd_trans"):
            cur_mem.warmup_pd_trans(self.mem_managers)
        return

    def _fail_waiting_task_locked(self, task: PDChunckedTransTask, error_info: str, uncertain=False):
        if self.waiting_dict.get(task.get_key()) is not task:
            return
        assert not task.write_submitting
        self.waiting_dict.pop(task.get_key())
        task.error_info = error_info
        task.write_uncertain |= uncertain
        if task.write_submitted and not task.write_quiesced:
            self.quarantined_tasks[task.get_key()] = task
            self.transfer_status.set_quarantined_pages(self.device_id, len(self.quarantined_tasks))
            if task.write_uncertain:
                self._queue_write_recovery_locked(task)
        else:
            task.write_quiesced = True
        self.failed_queue.put(task)

    def _queue_write_recovery_locked(self, task: PDChunckedTransTask):
        if task.get_key() in self.write_recoveries:
            return
        fence = copy.copy(task)
        fence.xfer_handle = None
        fence.write_submitted = False
        fence.write_submitting = True
        fence.write_uncertain = False
        recovery = _WriteRecovery(task, fence)
        self.write_recoveries[task.get_key()] = recovery
        # Creating a NIXL handle on a different thread can select a different UCX
        # worker/endpoint. The original WRITE thread must issue this fence.
        self.write_peer_kv_queue.put(recovery)

    def _update_write_recovery_locked(self, task: PDChunckedTransTask):
        recovery = self.write_recoveries[task.get_key()]
        fence = recovery.fence
        if fence.write_submitting or fence.write_uncertain or time.monotonic() < recovery.next_check_time:
            return
        recovery.next_check_time = time.monotonic() + 1.0
        try:
            if not fence.write_quiesced:
                if recovery.post_confirmed:
                    status = self.transporter.check_task_status(fence)
                    if status == "DONE":
                        fence.write_quiesced = True
                    elif status in ("PROC", "UNKNOWN") and time.monotonic() < recovery.deadline:
                        return
                    else:
                        recovery.post_confirmed = False
                        if status in ("PROC", "UNKNOWN"):
                            logger.warning(f"WRITE recovery fence timed out; retaining handle: {task.get_key()}")
                if not fence.write_quiesced:
                    # An unposted, prepared handle can also report DONE. Only a
                    # fence whose native post returned PROC/DONE provides proof.
                    # Keep every possibly submitted handle until a later fence
                    # drains the endpoint; cap retries to bound retained handles.
                    if recovery.attempts >= 3:
                        fence.write_uncertain = True
                        logger.error(f"WRITE recovery exhausted; pages remain quarantined: {task.get_key()}")
                        return
                    if fence.xfer_handle is not None:
                        recovery.retired_handles.append(fence.xfer_handle)
                        fence.xfer_handle = None
                    fence.write_submitted = False
                    fence.write_submitting = True
                    self.write_peer_kv_queue.put(recovery)
                    return
            if fence.xfer_handle is not None:
                self.transporter.release_xfer_handle(fence.xfer_handle)
                fence.xfer_handle = None
            while recovery.retired_handles:
                self.transporter.release_xfer_handle(recovery.retired_handles[-1])
                recovery.retired_handles.pop()
            self._release_source_page(task)
            task.write_quiesced = True
            self.quarantined_tasks.pop(task.get_key())
            self.write_recoveries.pop(task.get_key())
            self.transfer_status.set_quarantined_pages(self.device_id, len(self.quarantined_tasks))
            self.transporter.send_error_info_to_decode_node(trans_task=task)
            logger.warning(f"WRITE recovery fence completed; staging page reclaimed: {task.get_key()}")
        except Exception:
            logger.exception(f"WRITE recovery check failed; pages remain quarantined: {task.get_key()}")

    def _handle_stop_request(self, notify: PDChunckedTransTask):
        key = notify.get_key()
        with self.waiting_dict_lock:
            task = self.waiting_dict.get(key) or self.quarantined_tasks.get(key)
            if task is not None:
                if task.write_id is not None and task.write_id != notify.write_id:
                    return
                # STOP 可能先于 READY 到达；保存 D 的分配身份供停止确认使用。
                if task.write_id is None:
                    task.write_id = notify.write_id
                    task.dst_page_index = notify.dst_page_index
        if task is None:
            # 所有提交阶段都保留在 waiting/quarantined 中；缺失意味着不会再提交该任务。
            stopped = copy.copy(notify)
            stopped.write_quiesced = True
            self.transporter.send_error_info_to_decode_node(trans_task=stopped)
        self._abort(request_id=notify.request_id, error_info=notify.error_info)

    def _abort(self, request_id: int, error_info: str = "aborted req"):
        aborted_tasks = []
        with self.waiting_dict_lock:
            for key, trans_task in list(self.waiting_dict.items()):
                if trans_task.request_id == request_id and trans_task.write_stage == "prepare":
                    # The preparation thread still owns the page, possibly with a copy in flight.
                    trans_task.error_info = error_info
                    continue
                if self.use_write_quiescence:
                    if trans_task.request_id == request_id:
                        trans_task.error_info = error_info
                        if not trans_task.write_submitting and not trans_task.write_submitted:
                            self._fail_waiting_task_locked(trans_task, error_info)
                    continue
                if trans_task.request_id == request_id and trans_task.xfer_handle is None:
                    # 已经提交给底层 transporter 的异步传输不能直接失败，
                    # 否则 fail_loop 可能在传输静默前归还 source page，导致脏数据。
                    aborted_tasks.append(self.waiting_dict.pop(key))

        for trans_task in aborted_tasks:
            trans_task.error_info = error_info
            self.failed_queue.put(trans_task)
        return

    @log_exception
    def recv_task_loop(self):
        torch.cuda.set_device(self.device_id)

        while True:
            obj: Union[PDChunckedTransTask, PDAbortReq] = self.task_in_queue.get()
            if isinstance(obj, PDAbortReq):
                # Infer 层已经终止该请求，将 abort 命令下传到 P 节点的
                # KV 传输层，尽快结束尚在等待的传输任务。
                self._abort(request_id=obj.request_id)
                continue

            assert isinstance(obj, PDChunckedTransTask), f"unsupported prefill transfer task type: {type(obj)}"

            trans_task = obj
            with self.waiting_dict_lock:
                trans_task.write_stage = "prepare"
                self.waiting_dict[trans_task.get_key()] = trans_task
            # Keep consuming control messages even when every source page is busy.
            self.local_copy_kv_queue.put(trans_task)

    @log_exception
    def local_copy_kv_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.local_copy_kv_queue.get()

            while trans_task.error_info is None:
                if trans_task.time_out():
                    trans_task.error_info = "time out preparing source page"
                    break
                if self.use_write_quiescence and len(self.quarantined_tasks) >= self.args.pd_kv_page_num:
                    trans_task.error_info = "all source transfer pages quarantined; transport recovery required"
                    break
                try:
                    trans_task.src_page_index = self.page_index_queue.get(timeout=1.0)
                    break
                except queue.Empty:
                    pass

            if trans_task.error_info is not None:
                with self.waiting_dict_lock:
                    self._fail_waiting_task_locked(trans_task, trans_task.error_info)
                continue

            # 将kv 数据拷贝到 page 上，然后传输给 decode node，让其进行读取。
            with torch.cuda.stream(stream=self.copy_cuda_stream):
                cur_mem = self.mem_managers[self.device_id]
                trans_task.transfer_nbytes = cur_mem.write_mem_to_page_kv_move_buffer(
                    trans_task.mem_indexes,
                    page_index=trans_task.src_page_index,
                    dp_index=trans_task.prefill_dp_index,
                    mem_managers=self.mem_managers,
                    dp_world_size=self.dp_world_size,
                    page_kind=trans_task.page_kind,
                    req_idx=trans_task.req_idx,
                    **(
                        {"checkpoint": (trans_task.checkpoint_page_kind, trans_task.checkpoint_buffer_id)}
                        if trans_task.checkpoint_len
                        else {}
                    ),
                )
                sync_event = torch.cuda.Event()
                sync_event.record()

            self.ready_transfer_queue.put((sync_event, trans_task))
        return

    @log_exception
    def ready_transfer_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            sync_event, trans_task = self.ready_transfer_queue.get()
            trans_task: PDChunckedTransTask = trans_task
            sync_event: torch.cuda.Event = sync_event
            sync_event.synchronize()
            key = trans_task.get_key()
            try:
                with self.waiting_dict_lock:
                    if trans_task.error_info is not None:
                        self._fail_waiting_task_locked(trans_task, trans_task.error_info)
                        continue
                    trans_task.write_stage = "request"
                self.transporter.send_write_request_task_to_decode_node(trans_task)
                logger.debug(f"send WRITE request to decode: {key}")
            except BaseException as e:
                logger.error(f"send WRITE request to decode failed: {trans_task.to_str()}")
                logger.exception(str(e))
                with self.waiting_dict_lock:
                    # 超时/abort 可能已接管任务，或 ready 通知已推动任务进入 WRITE 阶段。
                    if self.waiting_dict.get(key) is not trans_task or trans_task.xfer_handle is not None:
                        continue
                    if self.use_write_quiescence:
                        if not trans_task.write_submitting:
                            self._fail_waiting_task_locked(trans_task, f"send WRITE request failed: {e}")
                        continue
                    self.waiting_dict.pop(key)
                trans_task.error_info = f"send WRITE request to decode failed: {str(e)}"
                self.transporter.remove_remote_agent(peer_name=trans_task.decode_agent_name)
                self.failed_queue.put(trans_task)
                continue
        return

    @log_exception
    def accept_decode_write_task_loop(self):
        while True:
            try:
                notifies_dict = self.transporter.get_new_notifs()
            except BaseException as e:
                logger.error(f"get new notifies failed: {str(e)}")
                logger.exception(str(e))
                notifies_dict = {}

            if notifies_dict:
                for _, _notify_list in notifies_dict.items():
                    for notify in _notify_list:
                        try:
                            notify_obj = pickle.loads(notify)
                        except BaseException:
                            notify_obj = None

                        if not isinstance(notify_obj, PDChunckedTransTask):
                            continue

                        if notify_obj.error_info is not None:
                            logger.warning(f"recv WRITE error from decode: {notify_obj.to_str()}")
                            if self.use_write_quiescence:
                                self._handle_stop_request(notify_obj)
                            else:
                                self._abort(request_id=notify_obj.request_id, error_info=notify_obj.error_info)
                            continue

                        if notify_obj.write_stage == "ready":
                            key = notify_obj.get_key()
                            with self.waiting_dict_lock:
                                if self.use_write_quiescence:
                                    trans_task = self.waiting_dict.get(key)
                                    if trans_task is not None:
                                        if trans_task.write_id is not None:
                                            continue
                                        trans_task.write_id = notify_obj.write_id
                                        trans_task.dst_page_index = notify_obj.dst_page_index
                                        self.write_peer_kv_queue.put(trans_task)
                                else:
                                    trans_task = self.waiting_dict.pop(key, None)
                                    if trans_task is not None:
                                        trans_task.dst_page_index = notify_obj.dst_page_index
                                        self.write_peer_kv_queue.put(trans_task)
                            if trans_task is not None:
                                logger.debug(
                                    f"recv WRITE ready from decode request_id={trans_task.request_id} "
                                    f"kv=[{trans_task.start_kv_index},{trans_task.end_kv_index}) "
                                    f"srcpage={trans_task.src_page_index} dstpage={trans_task.dst_page_index}"
                                )
                            else:
                                logger.warning(
                                    f"can not find pending WRITE request for ready notify: {notify_obj.to_str()}"
                                )
                                # 发一个error信息回去给 decode 节点，让其可以知道这边有问题了，它可以选择其他清理掉请求。
                                notify_obj.error_info = "can not find pending WRITE request for ready notify"
                                if self.use_write_quiescence:
                                    self._handle_stop_request(notify_obj)
                                else:
                                    self.transporter.send_error_info_to_decode_node(trans_task=notify_obj)
                            continue
                        else:
                            logger.error(f"ignore unknown WRITE notify stage: {notify_obj.to_str()}")
                            continue

            self._check_tasks_time_out()

            if not notifies_dict:
                time.sleep(0.001)
        return

    def _check_tasks_time_out(self):
        with self.waiting_dict_lock:
            timeout_tasks = []
            for key, trans_task in list(self.waiting_dict.items()):
                if trans_task.write_stage == "prepare":
                    if trans_task.error_info is None and trans_task.time_out():
                        trans_task.error_info = "time out preparing source page"
                    continue
                if self.use_write_quiescence:
                    # 已提交的任务由 status 线程推进，不能在此将 IN_PROG 当作静默。
                    if not trans_task.write_submitting and not trans_task.write_submitted and trans_task.time_out():
                        self._fail_waiting_task_locked(trans_task, "time out waiting decode WRITE ready")
                    continue
                if trans_task.time_out():
                    timeout_tasks.append(self.waiting_dict.pop(key))

        for trans_task in timeout_tasks:
            trans_task.error_info = "time out waiting decode WRITE ready"
            self.failed_queue.put(trans_task)
        return

    @log_exception
    def write_peer_kv_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task = self.write_peer_kv_queue.get()
            if isinstance(trans_task, _WriteRecovery):
                recovery = trans_task
                try:
                    recovery.attempts += 1
                    recovery.deadline = time.monotonic() + recovery.original.transfer_time_out_secs
                    status = self.transporter.start_write_fence(recovery.original, recovery.fence)
                    recovery.post_confirmed = status in ("PROC", "DONE")
                except Exception:
                    logger.exception(f"WRITE recovery submission failed: {recovery.original.get_key()}")
                finally:
                    with self.waiting_dict_lock:
                        recovery.fence.write_submitting = False
                continue
            trans_task: PDChunckedTransTask = trans_task

            if self.use_write_quiescence:
                with self.waiting_dict_lock:
                    if self.waiting_dict.get(trans_task.get_key()) is not trans_task:
                        continue
                    trans_task.write_submitting = True
            try:
                xfer_handle = self.transporter.write_blocks_paged(trans_task=trans_task)
                trans_task.xfer_handle = xfer_handle
                trans_task.start_trans_time = time.time()
                with self.waiting_dict_lock:
                    trans_task.write_submitting = False
                    self.waiting_dict[trans_task.get_key()] = trans_task
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("start WRITE to decode node: %s", trans_task.to_str())
                continue
            except BaseException as e:
                logger.error(f"write_blocks_paged failed: {trans_task.to_str()}")
                logger.exception(str(e))
                if self.use_write_quiescence:
                    with self.waiting_dict_lock:
                        trans_task.write_submitting = False
                        self._fail_waiting_task_locked(
                            trans_task, f"write_blocks_paged failed: {e}", uncertain=trans_task.write_submitted
                        )
                    continue
                self.transporter.remove_remote_agent(peer_name=trans_task.decode_agent_name)
                trans_task.error_info = f"write_blocks_paged failed: {str(e)}"
                self.failed_queue.put(trans_task)
                continue
        return

    @log_exception
    def update_task_status_loop(
        self,
    ):
        while True:
            if len(self.waiting_dict) == 0 and not self.quarantined_tasks:
                time.sleep(0.001)
                continue

            self._update_task_status_once()
            time.sleep(0.001)

    def _update_task_status_once(self):
        completed_tasks = []
        with self.waiting_dict_lock:
            tasks = list(self.waiting_dict.values())
            if self.use_write_quiescence:
                tasks.extend(self.quarantined_tasks.values())
            for trans_task in tasks:
                if self.use_write_quiescence:
                    if trans_task.write_submitting:
                        continue
                    if trans_task.write_uncertain:
                        self._update_write_recovery_locked(trans_task)
                        continue
                if trans_task.xfer_handle is None:
                    continue

                # A native NIXL error must fail this task without terminating the
                # status thread and stranding every transfer queued behind it.
                try:
                    ret = self.transporter.check_task_status(trans_task=trans_task)
                except BaseException as e:
                    if self.use_write_quiescence:
                        trans_task.write_uncertain = True
                        self._fail_waiting_task_locked(trans_task, f"check transfer status failed: {e}", uncertain=True)
                        self._queue_write_recovery_locked(trans_task)
                        continue
                    failed_task = self.waiting_dict.pop(trans_task.get_key(), None)
                    if failed_task is not None:
                        logger.exception(f"check transfer status failed: {failed_task.to_str()}")
                        failed_task.error_info = f"check transfer status failed: {str(e)}"
                        self.failed_queue.put(failed_task)
                    continue

                if self.use_write_quiescence:
                    retired = self.quarantined_tasks.get(trans_task.get_key()) is trans_task
                    if retired:
                        if ret == "DONE":
                            trans_task.write_quiesced = True
                            self.quarantined_tasks.pop(trans_task.get_key())
                            self._release_source_page(trans_task)
                            self.transfer_status.set_quarantined_pages(self.device_id, len(self.quarantined_tasks))
                            self.transporter.send_error_info_to_decode_node(trans_task=trans_task)
                        elif ret in ("ERR", "UNKNOWN"):
                            # Preserve the failed handle; only a fresh fence can
                            # provide a new, independent quiescence proof.
                            trans_task.write_uncertain = True
                            self._queue_write_recovery_locked(trans_task)
                        continue
                    if ret == "DONE":
                        trans_task.write_quiesced = True
                        if trans_task.error_info is not None:
                            self._fail_waiting_task_locked(trans_task, trans_task.error_info)
                            continue
                    elif ret in ("ERR", "UNKNOWN") or trans_task.time_out():
                        self._fail_waiting_task_locked(
                            trans_task,
                            {"ERR": "xfer error", "UNKNOWN": "xfer state query failed"}.get(ret, "time out in WRITE"),
                            uncertain=ret in ("ERR", "UNKNOWN"),
                        )
                        continue

                if ret == "DONE":
                    completed_task = self.waiting_dict.pop(trans_task.get_key(), None)
                    if completed_task is None:
                        continue
                    completed_tasks.append(completed_task)
                elif ret == "ERR":
                    failed_task = self.waiting_dict.pop(trans_task.get_key(), None)
                    if failed_task is not None:
                        failed_task.error_info = "xfer error"
                        self.failed_queue.put(failed_task)
                elif trans_task.time_out():
                    failed_task = self.waiting_dict.pop(trans_task.get_key(), None)
                    if failed_task is not None:
                        failed_task.error_info = "time out in update_task_status_loop"
                        self.failed_queue.put(failed_task)

        # Removed tasks are owned here until success/failure is queued. Native
        # telemetry and peer DONE notification no longer block task registration.
        for completed_task in completed_tasks:
            if self.transporter.capture_telemetry:
                try:
                    telem = self.transporter.nixl_agent.get_xfer_telemetry(completed_task.xfer_handle)
                    total_us = telem.xferDuration
                    post_us = telem.postDuration
                    backend_us = telem.xferDuration - telem.postDuration
                    nixl_backend = self.transporter.nixl_agent.query_xfer_backend(completed_task.xfer_handle)
                    logger.debug(
                        f"write trans task request_id={completed_task.request_id} "
                        f"kv=[{completed_task.start_kv_index},{completed_task.end_kv_index}) "
                        f"src_page={completed_task.src_page_index} "
                        f"dst_page={completed_task.dst_page_index} "
                        f"xfer time: {total_us:.3f} us, "
                        f"post time: {post_us:.3f} us, backend time: {backend_us:.3f} us, "
                        f"nixl_backend: {nixl_backend}, total_bytes: {telem.totalBytes}"
                    )
                except BaseException:
                    logger.exception(f"get transfer telemetry failed: {completed_task.to_str()}")

            try:
                self.transporter.send_write_done_task_to_decode_node(completed_task)
            except BaseException as e:
                logger.exception(f"send WRITE done nixl notify failed: {completed_task.to_str()}")
                completed_task.error_info = f"send WRITE done nixl notify failed: {str(e)}"
                self.failed_queue.put(completed_task)
                continue

            logger.debug(
                f"send WRITE done nixl notify "
                f"request_id={completed_task.request_id} "
                f"kv=[{completed_task.start_kv_index},{completed_task.end_kv_index}) "
                f"src_page={completed_task.src_page_index} dst_page={completed_task.dst_page_index}"
            )
            self.success_queue.put(completed_task)

    def _release_source_page(self, task: PDChunckedTransTask):
        if task.xfer_handle is not None:
            self.transporter.release_xfer_handle(task.xfer_handle)
            task.xfer_handle = None
        if task.src_page_index is not None:
            page = task.src_page_index
            task.src_page_index = None
            self.page_index_queue.put(page)

    @log_exception
    def success_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.success_queue.get()
            # DONE 已包含远端完成保证；先释放 handle 再归还源页。
            self._release_source_page(trans_task)

            ret = trans_task.createRetObj()
            ret.first_gen_token_id = None
            ret.first_gen_token_logprob = None
            self.task_out_queue.put(ret)

            if logger.isEnabledFor(logging.DEBUG):
                if trans_task.start_trans_time is not None:
                    logger.debug("trans task ret success:%s cost time: %ss", ret, trans_task.transfer_time())
                else:
                    logger.debug("trans task ret success:%s", ret)

    @log_exception
    def fail_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.failed_queue.get()

            if self.use_write_quiescence:
                # 与 status 对隔离任务的迟到 DONE 清理互斥，防止页面/handle 释放两次。
                with self.waiting_dict_lock:
                    if not trans_task.write_submitted:
                        assert not trans_task.write_submitting
                        trans_task.write_quiesced = True
                    if trans_task.write_quiesced:
                        self._release_source_page(trans_task)
                    else:
                        logger.error(f"quarantine source page; WRITE quiescence unconfirmed: {trans_task.to_str()}")
            else:
                self._release_source_page(trans_task)

            ret = trans_task.createRetObj()
            self.task_out_queue.put(ret)
            logger.warning(f"trans task ret fail:{ret}")

            if trans_task.error_info is not None:
                self._abort(request_id=trans_task.request_id, error_info=trans_task.error_info)
                self.transporter.send_error_info_to_decode_node(trans_task=trans_task)
