import torch
import logging
import time
import inspect
import threading
import setproctitle
import torch.multiprocessing as mp
import queue
import pickle
import uuid
import heapq
import itertools
from typing import List, Dict, Union, Optional
from lightllm.utils.log_utils import init_logger
from lightllm.common.kv_cache_mem_manager import MemoryManager
from lightllm.server.pd_io_struct import (
    PDChunckedTransTask,
    PDChunckedTransTaskGroup,
    PDUpKVStatus,
    PDAbortReq,
    PDTransferStatus,
)
from lightllm.server.pd_io_struct import PDDecodeNodeInfo
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.server.core.objs import StartArgs
from ..kv_transporter import create_kv_transporter
from lightllm.utils.error_utils import log_exception
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.dist_utils import set_current_device_id
from lightllm.utils.process_check import install_fatal_thread_excepthook, start_parent_check_thread

logger = init_logger(__name__)


def start_decode_trans_process(
    args,
    device_id,
    task_in_queue: mp.Queue,
    task_out_queue: mp.Queue,
    up_status_in_queue: Optional[mp.SimpleQueue],
):
    proc = mp.Process(target=_init_env, args=(args, device_id, task_in_queue, task_out_queue, up_status_in_queue))
    proc.start()
    assert proc.is_alive()
    logger.info(f"prefill trans kv process for device: {device_id} started!")
    return proc


def _init_env(
    args: StartArgs,
    device_id: int,
    task_in_queue: mp.Queue,
    task_out_queue: mp.Queue,
    up_status_in_queue: Optional[mp.SimpleQueue],
):
    module_ready = False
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

    torch.backends.cudnn.enabled = False
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::decode_trans:Device{device_id}")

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

        manager = _DecodeTransModule(
            args=args,
            device_id=device_id,
            task_in_queue=task_in_queue,
            task_out_queue=task_out_queue,
            mem_managers=mem_managers,
            up_status_in_queue=up_status_in_queue,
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


class _DecodeTransModule:
    def __init__(
        self,
        args: StartArgs,
        device_id: int,
        task_in_queue: mp.Queue,
        task_out_queue: mp.Queue,
        mem_managers: List[MemoryManager],
        up_status_in_queue: Optional[mp.SimpleQueue],
    ):
        self.args = args
        self.dp_world_size = self.args.tp // self.args.dp
        self.device_id = device_id
        self.task_in_queue = task_in_queue
        self.task_out_queue = task_out_queue
        self.mem_managers = mem_managers
        self.up_status_in_queue = up_status_in_queue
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
        self.recv_task_group_queue = queue.Queue()
        self.waiting_dict_lock = threading.Lock()
        self.waiting_dict = _WaitingTasks()
        self.use_write_quiescence = args.pd_trans_mode == "nixl"
        self.quarantined_tasks: Dict[str, PDChunckedTransTask] = {}
        if self.use_write_quiescence:
            self.transfer_status = PDTransferStatus(args)
            self.transfer_status.set_quarantined_pages(device_id, 0)
        self.last_stop_retry_time = 0.0
        self.request_page_task_queue = queue.Queue()
        self.ready_page_task_queue = queue.Queue()
        self.success_queue = queue.Queue()
        self.failed_queue = queue.Queue()

        self.page_index_queue = queue.Queue()
        for page_index in range(self.args.pd_kv_page_num):
            self.page_index_queue.put(page_index)

        # warmup 预先加载一次kv 数据到 mem manager，避免第一次拷贝时出现卡顿。
        self._warmup()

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
        cur_mem = self.mem_managers[self.device_id]
        for dp_index in range(self.args.dp // self.args.nnodes):
            with torch.cuda.stream(stream=self.copy_cuda_stream):
                cur_mem.read_page_kv_move_buffer_to_mem(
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

    @log_exception
    def recv_task_loop(self):
        while True:
            obj: Union[PDChunckedTransTaskGroup, PDAbortReq] = self.task_in_queue.get()
            if isinstance(obj, (PDChunckedTransTaskGroup, PDAbortReq)):
                # Keep the producer's group-before-abort order through dispatch as well.
                # Aborting here can miss a group that is still waiting in this queue.
                self.recv_task_group_queue.put(obj)
            else:
                assert False, f"recv error obj {obj}"

    def _fail_waiting_task_locked(self, task: PDChunckedTransTask, error_info: str):
        if self.waiting_dict.get(task.get_key()) is not task:
            return
        self.waiting_dict.pop(task.get_key())
        task.error_info = error_info
        if task.dst_page_index is not None:
            assert task.write_id is not None
            # 与移出 waiting_dict 原子交接，DONE/STOPPED 不能落在两张表之间。
            self.quarantined_tasks[task.write_id] = task
            self.transfer_status.set_quarantined_pages(self.device_id, len(self.quarantined_tasks))
        self.failed_queue.put(task)

    def _confirm_write_quiesced(self, notify: PDChunckedTransTask):
        if not notify.write_quiesced:
            return False
        with self.waiting_dict_lock:
            task = self.quarantined_tasks.get(notify.write_id)
            if (
                task is None
                or task.get_key() != notify.get_key()
                or task.dst_page_index != notify.dst_page_index
                or task.prefill_agent_name != notify.prefill_agent_name
            ):
                return False
            self.quarantined_tasks.pop(notify.write_id)
            task.write_quiesced = True
            page = task.dst_page_index
            task.dst_page_index = None
            self.page_index_queue.put(page)
            self.transfer_status.set_quarantined_pages(self.device_id, len(self.quarantined_tasks))
        return True

    def _abort(self, request_id: int, error_info: str = "aborted req"):
        with self.waiting_dict_lock:
            # Activated WRITEs already own a destination page. Let their normal
            # completion or quiescence path return it.
            aborted_tasks = self.waiting_dict.pop_pending_for_request(request_id)

        for trans_task in aborted_tasks:
            trans_task.error_info = error_info
            self.failed_queue.put(trans_task)
        return

    @log_exception
    def dispatch_task_loop(self):
        while True:
            trans_task_group: Union[PDChunckedTransTaskGroup, PDAbortReq] = self.recv_task_group_queue.get()
            if isinstance(trans_task_group, PDAbortReq):
                self._abort(request_id=trans_task_group.request_id)
                continue

            with self.waiting_dict_lock:
                shared_time_out_mark = _SharedTimeOutMark()
                for task in trans_task_group.task_list:
                    task.shared_time_out_mark = shared_time_out_mark
                    if task.need_transfer_page():
                        self.waiting_dict[task.get_key()] = task
                    else:
                        task.start_trans_time = time.time()
                        self.success_queue.put((None, None, task))

            # up status
            task = trans_task_group.task_list[0]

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

            self.up_status_in_queue.put(up_status)

    def _get_waiting_task_for_notify(self, notify_task: PDChunckedTransTask):
        with self.waiting_dict_lock:
            local_trans_task = self.waiting_dict.get(notify_task.get_key())
            if local_trans_task is None:
                return None
            if notify_task.write_stage == "request" and local_trans_task.write_stage is not None:
                return None
            if self.use_write_quiescence:
                if notify_task.write_stage == "done" and (
                    local_trans_task.write_id is None
                    or notify_task.write_id != local_trans_task.write_id
                    or notify_task.dst_page_index != local_trans_task.dst_page_index
                ):
                    return None
            if notify_task.write_stage == "request":
                # Keep queued page requests visible to cancellation and idle timeout.
                local_trans_task.write_stage = "request"
            local_trans_task.shared_time_out_mark.update()
            self.waiting_dict.refresh(local_trans_task)
            if notify_task.write_stage != "request":
                self.waiting_dict.pop(notify_task.get_key())

            return local_trans_task

    @log_exception
    def accept_peer_task_loop(
        self,
    ):
        torch.cuda.set_device(self.device_id)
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

                        if self.use_write_quiescence:
                            if self._confirm_write_quiesced(notify_obj):
                                continue
                            # 旧确认只能作用于旧分配，不能终结同一 task key 下的新分配。
                            if notify_obj.write_stage in ("done", "stopped") and notify_obj.write_id is not None:
                                with self.waiting_dict_lock:
                                    current = self.waiting_dict.get(notify_obj.get_key())
                                    if current is None or current.write_id != notify_obj.write_id:
                                        continue

                        # 请求有错误
                        if notify_obj.error_info is not None:
                            with self.waiting_dict_lock:
                                if self.use_write_quiescence:
                                    local_trans_task = self.waiting_dict.get(notify_obj.get_key())
                                    if local_trans_task is not None:
                                        self._fail_waiting_task_locked(local_trans_task, notify_obj.error_info)
                                else:
                                    local_trans_task = self.waiting_dict.pop(notify_obj.get_key(), None)
                                if local_trans_task is not None and not self.use_write_quiescence:
                                    local_trans_task.error_info = notify_obj.error_info
                                    # TODO: 这里设置 12 秒超时后会立即将任务放入 failed_queue，
                                    # fail_loop 会直接归还任务占用的 page，因此该超时时间实际不会再被检查。
                                    # 如果底层异步传输尚未结束，page 可能被新任务提前复用，导致脏数据。
                                    # 后续需要在确认传输已经静默（DONE/ERR）后再回收 page。
                                    local_trans_task.transfer_time_out_secs = 12
                                    self.failed_queue.put(local_trans_task)

                            if self.use_write_quiescence:
                                self._confirm_write_quiesced(notify_obj)
                            self._abort(
                                request_id=notify_obj.request_id,
                                error_info=notify_obj.error_info,
                            )
                            continue

                        # 到了请求页面的阶段
                        remote_trans_task = notify_obj
                        if remote_trans_task.write_stage == "request":
                            local_trans_task = self._get_waiting_task_for_notify(remote_trans_task)
                            if local_trans_task is not None:
                                local_trans_task.transfer_nbytes = remote_trans_task.transfer_nbytes
                                local_trans_task.checkpoint_len = remote_trans_task.checkpoint_len
                                local_trans_task.prefill_agent_name = remote_trans_task.prefill_agent_name
                                local_trans_task.prefill_agent_metadata = remote_trans_task.prefill_agent_metadata
                                local_trans_task.prefill_num_pages = remote_trans_task.prefill_num_pages
                                local_trans_task.prefill_page_reg_desc = remote_trans_task.prefill_page_reg_desc
                                self.request_page_task_queue.put(local_trans_task)
                                if logger.isEnabledFor(logging.DEBUG):
                                    logger.debug("recv WRITE request from prefill: %s", remote_trans_task.to_str())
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

                            continue

                        # prefill 写完数据到了 done 阶段
                        if remote_trans_task.write_stage == "done":
                            local_trans_task = self._get_waiting_task_for_notify(remote_trans_task)
                            if local_trans_task is not None:
                                local_trans_task.first_gen_token_id = remote_trans_task.first_gen_token_id
                                local_trans_task.first_gen_token_logprob = remote_trans_task.first_gen_token_logprob
                                self.ready_page_task_queue.put(local_trans_task)
                                if logger.isEnabledFor(logging.DEBUG):
                                    logger.debug("recv WRITE done from prefill: %s", remote_trans_task.to_str())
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
                            continue

            self._check_tasks_time_out()
            if not notifies_dict:
                time.sleep(0.001)

    def _check_tasks_time_out(self):
        with self.waiting_dict_lock:
            timeout_tasks = []
            now = time.time()
            for trans_task in self.waiting_dict.expired(now):
                if self.use_write_quiescence:
                    self._fail_waiting_task_locked(trans_task, "time out in accept_peer_task_loop")
                else:
                    timeout_tasks.append(self.waiting_dict.pop(trans_task.get_key()))

        for trans_task in timeout_tasks:
            trans_task.error_info = "time out in accept_peer_task_loop"
            self.failed_queue.put(trans_task)
        if self.use_write_quiescence and self.quarantined_tasks and now - self.last_stop_retry_time >= 1.0:
            self.last_stop_retry_time = now
            with self.waiting_dict_lock:
                stopped_tasks = list(self.quarantined_tasks.values())
            for task in stopped_tasks:
                self.transporter.send_error_info_to_prefill_node(trans_task=task)
        return

    @log_exception
    def request_page_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.request_page_task_queue.get()
            key = trans_task.get_key()
            dst_page_index = None
            while True:
                with self.waiting_dict_lock:
                    if self.waiting_dict.get(key) is not trans_task:
                        break
                    if self.use_write_quiescence and len(self.quarantined_tasks) >= self.args.pd_kv_page_num:
                        self._fail_waiting_task_locked(
                            trans_task, "all destination transfer pages quarantined; transport recovery required"
                        )
                        break
                try:
                    dst_page_index = self.page_index_queue.get(timeout=1.0)
                    break
                except queue.Empty:
                    pass
            if dst_page_index is None:
                continue
            try:
                with self.waiting_dict_lock:
                    if self.waiting_dict.get(key) is not trans_task:
                        self.page_index_queue.put(dst_page_index)
                        continue
                    trans_task.dst_page_index = dst_page_index
                    if self.use_write_quiescence:
                        trans_task.write_id = uuid.uuid4().hex
                    trans_task.start_trans_time = time.time()
                    self.waiting_dict.activate(trans_task)
                self.transporter.send_write_ready_task_to_prefill_node(trans_task=trans_task)
            except BaseException as e:
                logger.error(f"send write ready task to prefill node failed: {trans_task.to_str()}")
                logger.exception(str(e))
                with self.waiting_dict_lock:
                    # 超时或 done 通知已取走的任务由对应线程处理，不能重复失败。
                    if self.waiting_dict.get(key) is not trans_task:
                        continue
                    if self.use_write_quiescence:
                        self._fail_waiting_task_locked(trans_task, f"send write ready failed: {e}")
                        continue
                    self.waiting_dict.pop(key)
                self.transporter.remove_remote_agent(peer_name=trans_task.prefill_agent_name)
                trans_task.error_info = f"send write ready task to prefill node failed: {str(e)}"
                self.failed_queue.put(trans_task)
                continue

        return

    @log_exception
    def read_page_to_mems_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.ready_page_task_queue.get()
            log_copy_time = logger.isEnabledFor(logging.DEBUG)
            copy_start_event = torch.cuda.Event(enable_timing=True) if log_copy_time else None
            copy_end_event = torch.cuda.Event(enable_timing=log_copy_time)
            with torch.cuda.stream(stream=self.copy_cuda_stream):
                if copy_start_event is not None:
                    copy_start_event.record(self.copy_cuda_stream)
                cur_mem = self.mem_managers[self.device_id]
                cur_mem.read_page_kv_move_buffer_to_mem(
                    trans_task.mem_indexes,
                    page_index=trans_task.dst_page_index,
                    dp_index=trans_task.decode_dp_index,
                    mem_managers=self.mem_managers,
                    dp_world_size=self.dp_world_size,
                    page_kind=trans_task.page_kind,
                    req_idx=trans_task.req_idx,
                    **(
                        {"checkpoint": (trans_task.checkpoint_page_kind, trans_task.checkpoint_buffer_id)}
                        if trans_task.checkpoint_len and trans_task.checkpoint_buffer_id is not None
                        else {}
                    ),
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
            if copy_end_event is not None:
                copy_end_event.synchronize()

            if trans_task.dst_page_index is not None:
                self.page_index_queue.put(trans_task.dst_page_index)

            if trans_task.xfer_handle is not None:
                self.transporter.release_xfer_handle(trans_task.xfer_handle)

            ret = trans_task.createRetObj()
            self.task_out_queue.put(ret)

            if logger.isEnabledFor(logging.DEBUG):
                if trans_task.start_trans_time is not None:
                    read_page_gpu_time_ms = (
                        copy_start_event.elapsed_time(copy_end_event) if copy_start_event is not None else -1.0
                    )
                    logger.debug(
                        "trans task ret success:%s cost time: %s s read_page_gpu_time: %.3f ms",
                        ret,
                        trans_task.transfer_time(),
                        read_page_gpu_time_ms,
                    )
                else:
                    logger.debug("trans task ret success:%s", ret)

    @log_exception
    def fail_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.failed_queue.get()

            # NIXL WRITE 的 handle 在 P；本地失败不能证明目的页已无人写入。
            if trans_task.dst_page_index is not None:
                if not self.use_write_quiescence:
                    self.page_index_queue.put(trans_task.dst_page_index)
                else:
                    logger.error(f"quarantine destination page; waiting for P confirmation: {trans_task.to_str()}")

            if trans_task.xfer_handle is not None:
                self.transporter.release_xfer_handle(trans_task.xfer_handle)

            ret = trans_task.createRetObj()
            self.task_out_queue.put(ret)
            logger.warning(f"trans task ret fail:{ret}")

            if trans_task.error_info is not None:
                # 提前终结所有有问题的属于同一个请求的任务。
                self._abort(
                    request_id=trans_task.request_id,
                    error_info=trans_task.error_info,
                )
                self.transporter.send_error_info_to_prefill_node(trans_task=trans_task)


class _SharedTimeOutMark:
    """Pending-page idle timeout starts at first progress; active pages keep their own deadline."""

    def __init__(self):
        self.time_mark: Optional[float] = None

    def update(self):
        self.time_mark = time.time()

    def time_out(self, task: PDChunckedTransTask) -> bool:
        if task.start_trans_time is not None:
            return task.time_out()
        return self.time_mark is not None and time.time() - self.time_mark > task.time_out_secs


class _WaitingTasks(dict):
    """Own waiting-page membership and its request-idle / active-WRITE deadlines.

    All operations use the caller's waiting_dict_lock. Only one idle event is
    queued per request; progress is checked lazily when that event becomes due.
    """

    def __init__(self, tasks=()):
        super().__init__()
        self.pending = {}
        self.active = {}
        self.scheduled = set()
        self.deadlines = []
        self.sequence = itertools.count()
        for task in tasks:
            self[task.get_key()] = task

    def __setitem__(self, key, task):
        if key in self:
            self.pop(key)
        super().__setitem__(key, task)
        self.pending.setdefault(task.shared_time_out_mark, {})[key] = task
        if task.start_trans_time is not None:
            self.activate(task)
        else:
            self.refresh(task)

    def _push(self, deadline, owner):
        heapq.heappush(self.deadlines, (deadline, next(self.sequence), owner))

    def refresh(self, task):
        mark = task.shared_time_out_mark
        if mark in self.pending and mark.time_mark is not None and mark not in self.scheduled:
            self.scheduled.add(mark)
            self._push(mark.time_mark + task.time_out_secs, mark)

    def _remove_pending(self, task):
        mark = task.shared_time_out_mark
        pages = self.pending.get(mark)
        if pages is not None:
            pages.pop(task.get_key(), None)
            if not pages:
                self.pending.pop(mark)
                self.scheduled.discard(mark)

    def activate(self, task):
        self._remove_pending(task)
        self.active[task.get_key()] = task
        self._push(task.start_trans_time + task.transfer_time_out_secs, task)

    def pop_pending_for_request(self, request_id: int) -> List[PDChunckedTransTask]:
        # Dispatch assigns one shared timeout mark to the entire request's page group.
        for pages in self.pending.values():
            if next(iter(pages.values())).request_id == request_id:
                return [self.pop(key) for key in list(pages)]
        return []

    def pop(self, key, *default):
        task = super().pop(key, *default)
        if task is not None:
            self._remove_pending(task)
            self.active.pop(key, None)
        # Bound lazy cancelled entries, including their references to page metadata.
        if len(self.deadlines) > 2 * (len(self.pending) + len(self.active)) + 64:
            self.deadlines = [entry for entry in self.deadlines if self._current(entry[2])]
            heapq.heapify(self.deadlines)
        return task

    def _current(self, owner):
        if isinstance(owner, _SharedTimeOutMark):
            return owner in self.pending
        return self.active.get(owner.get_key()) is owner

    def expired(self, now):
        expired = []
        while self.deadlines and self.deadlines[0][0] < now:
            _, _, owner = heapq.heappop(self.deadlines)
            if not self._current(owner):
                continue
            if isinstance(owner, _SharedTimeOutMark):
                pages = self.pending[owner]
                deadline = owner.time_mark + next(iter(pages.values())).time_out_secs
                if deadline >= now:
                    self._push(deadline, owner)
                else:
                    expired.extend(pages.values())
                    self.scheduled.discard(owner)
            else:
                expired.append(owner)
        return expired
