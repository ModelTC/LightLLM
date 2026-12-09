import os
import torch
import time
import inspect
import threading
import setproctitle
import torch.multiprocessing as mp
import queue
import pickle
from typing import List, Dict, Optional, Union
from lightllm.utils.log_utils import init_logger
from lightllm.common.attention_state import AttentionStateManager
from lightllm.server.router.model_infer.shared_att_resources_utils import load_att_resources
from lightllm.server.router.model_infer.mode_backend.pd.resource_io import allocate_transfer_buffer, copy_page
from lightllm.server.pd_io_struct import PDAbortReq, PDChunckedTransTask
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.server.core.objs import StartArgs
from ..kv_transporter import create_kv_transporter
from ..nixl_kv_transporter import configure_nixl_pix_hca
from lightllm.utils.gc_utils import configure_process_gc
from lightllm.utils.error_utils import log_exception
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.process_check import install_fatal_thread_excepthook, start_parent_check_thread


logger = init_logger(__name__)


class _SharedXferHandle:
    """Ref-counted wrapper for a batched NIXL RDMA handle shared by multiple page tasks."""

    __slots__ = ("raw_handle", "_lock", "_remaining", "_released", "_deferred_pages")

    def __init__(self, raw_handle, refcount: int) -> None:
        self.raw_handle = raw_handle
        self._lock = threading.Lock()
        self._remaining = int(refcount)
        self._released = False
        self._deferred_pages: List[int] = []

    def release_once_when_last(self, release_fn, deferred_page_index: Optional[int] = None) -> List[int]:
        should_release = False
        with self._lock:
            if deferred_page_index is not None:
                self._deferred_pages.append(deferred_page_index)
            if self._remaining > 0:
                self._remaining -= 1
            if self._remaining == 0 and not self._released:
                should_release = True
        if not should_release:
            return []
        release_fn(self.raw_handle)
        with self._lock:
            self._released = True
            pages_to_recycle = self._deferred_pages
            self._deferred_pages = []
        return pages_to_recycle


def start_prefill_trans_process(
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

    # prefill source-side page copy and UCX progress are on the request critical path.
    os.environ["CUDA_MPS_CLIENT_PRIORITY"] = "0"

    torch.backends.cudnn.enabled = False
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::prefill_trans:Device{device_id}")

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

        manager = _PrefillTransModule(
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


class _PrefillTransModule:
    def __init__(
        self,
        args: StartArgs,
        device_id: int,
        task_in_queue: mp.Queue,
        task_out_queue: mp.Queue,
        resource_managers: List[AttentionStateManager],
    ) -> None:
        self.args = args
        self.dp_world_size = self.args.tp // self.args.dp
        self.device_id = device_id
        self.task_in_queue = task_in_queue
        self.task_out_queue = task_out_queue
        self.resource_managers = resource_managers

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
        self._write_batch_max = max(1, int(os.getenv("LIGHTLLM_NIXL_WRITE_BATCH_MAX", "16")))
        self._poll_active_sleep_sec = max(0.0, float(os.getenv("LIGHTLLM_PD_TRANS_POLL_INTERVAL_SEC", "0.0002")))
        self.waiting_dict_lock = threading.Lock()
        self.waiting_dict: Dict[str, PDChunckedTransTask] = {}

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
        configure_process_gc(process_label="prefill_trans", rank=device_id)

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

    def _get_local_replica_rank(self, dp_rank_in_node: int) -> Optional[int]:
        from lightllm.models.deepseek_v41.prefill_cp import is_deepseek_v41_prefill_cp_enabled

        if not is_deepseek_v41_prefill_cp_enabled(self.args, dp_world_size=self.dp_world_size):
            return None
        group_start = dp_rank_in_node * self.dp_world_size
        if group_start <= self.device_id < group_start + self.dp_world_size:
            return self.device_id - group_start
        return None

    def _warmup(self):
        for dp_index in range(self.args.dp // self.args.nnodes):
            with torch.cuda.stream(stream=self.copy_cuda_stream):
                cpu_token_indices = torch.tensor([0], dtype=torch.long, device="cpu")
                token_indices = cpu_token_indices.cuda(device=self.kv_move_buffer.device, non_blocking=True)
                copy_page(
                    node_att_managers=self.resource_managers,
                    pd_page_buffers=self.kv_move_buffer,
                    write_to_pd_page=True,
                    token_indices=token_indices,
                    pd_page_index=0,
                    dp_rank_in_node=dp_index,
                    tp_world_size=self.dp_world_size,
                    prefer_local_replica_rank=self._get_local_replica_rank(dp_index),
                )
                torch.cuda.current_stream().synchronize()
        return

    def _abort(self, request_id: int, error_info: str = "aborted req"):
        aborted_tasks = []
        with self.waiting_dict_lock:
            for key, trans_task in list(self.waiting_dict.items()):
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

            page_index = self.page_index_queue.get()
            trans_task = obj
            trans_task.src_page_index = page_index

            # 初次校验 time out
            if trans_task.time_out():
                trans_task.error_info = "time out in recv_task_loop"
                self.failed_queue.put(trans_task)
            else:
                self.local_copy_kv_queue.put(trans_task)

    @log_exception
    def local_copy_kv_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.local_copy_kv_queue.get()

            # 将kv 数据拷贝到 page 上，然后传输给 decode node，让其进行读取。
            with torch.cuda.stream(stream=self.copy_cuda_stream):
                # 只有 KV 页使用 token 索引；att_state 直接按请求槽位搬运运行态。
                token_indices = None
                if trans_task.page_kind == "kv":
                    cpu_token_indices = torch.tensor(trans_task.mem_indexes, dtype=torch.long, device="cpu")
                    # 索引上传和后续页拷贝使用同一流，保证执行顺序。
                    token_indices = cpu_token_indices.cuda(device=self.kv_move_buffer.device, non_blocking=True)
                copy_page(
                    node_att_managers=self.resource_managers,
                    pd_page_buffers=self.kv_move_buffer,
                    write_to_pd_page=True,
                    token_indices=token_indices,
                    pd_page_index=trans_task.src_page_index,
                    dp_rank_in_node=trans_task.prefill_dp_index,
                    tp_world_size=self.dp_world_size,
                    task_kind=trans_task.page_kind,
                    req_idx=trans_task.req_idx,
                    state_token_len=trans_task.end_kv_index if trans_task.page_kind == "att_state" else None,
                    prefer_local_replica_rank=self._get_local_replica_rank(trans_task.prefill_dp_index),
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
                    self.waiting_dict[key] = trans_task
                self.transporter.send_write_request_task_to_decode_node(trans_task)
                if self.args.pd_detail_log:
                    logger.debug(f"send WRITE request to decode: {key}")
            except BaseException as e:
                with self.waiting_dict_lock:
                    existing = self.waiting_dict.get(key)
                    if existing is trans_task and existing.xfer_handle is None:
                        removed_task = self.waiting_dict.pop(key, None)
                    else:
                        removed_task = None
                logger.error(f"send WRITE request to decode failed: {trans_task.to_str()}")
                logger.exception(str(e))
                if removed_task is not None:
                    self.transporter.remove_remote_agent(peer_name=removed_task.decode_agent_name)
                    removed_task.error_info = f"send WRITE request to decode failed: {str(e)}"
                    self.failed_queue.put(removed_task)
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
                            self._abort(request_id=notify_obj.request_id, error_info=notify_obj.error_info)
                            continue

                        if notify_obj.write_stage == "ready":
                            key = notify_obj.get_key()
                            with self.waiting_dict_lock:
                                trans_task = self.waiting_dict.pop(key, None)
                            if trans_task is not None:
                                trans_task.dst_page_index = notify_obj.dst_page_index
                                self.write_peer_kv_queue.put(trans_task)
                                if self.args.pd_detail_log:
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
                                self.transporter.send_error_info_to_decode_node(trans_task=notify_obj)
                            continue
                        else:
                            logger.error(f"ignore unknown WRITE notify stage: {notify_obj.to_str()}")
                            continue

            self._check_tasks_time_out()

            if not notifies_dict:
                time.sleep(self._poll_active_sleep_sec if self.waiting_dict else 0.001)
        return

    def _check_tasks_time_out(self):
        with self.waiting_dict_lock:
            timeout_tasks = []
            for key, trans_task in list(self.waiting_dict.items()):
                if trans_task.time_out():
                    timeout_tasks.append(self.waiting_dict.pop(key))

        for trans_task in timeout_tasks:
            trans_task.error_info = "time out waiting decode WRITE ready"
            self.failed_queue.put(trans_task)
        return

    def _release_task_xfer_handle(
        self,
        trans_task: PDChunckedTransTask,
        defer_page_recycle: bool = False,
    ) -> List[int]:
        handle = trans_task.xfer_handle
        if handle is None:
            if defer_page_recycle and trans_task.src_page_index is not None:
                return [trans_task.src_page_index]
            return []
        trans_task.xfer_handle = None
        if isinstance(handle, _SharedXferHandle):
            deferred = trans_task.src_page_index if defer_page_recycle else None
            return handle.release_once_when_last(self.transporter.release_xfer_handle, deferred_page_index=deferred)
        self.transporter.release_xfer_handle(handle)
        if defer_page_recycle and trans_task.src_page_index is not None:
            return [trans_task.src_page_index]
        return []

    def _submit_write_group(self, group: List[PDChunckedTransTask]) -> None:
        use_batch = len(group) > 1 and hasattr(self.transporter, "write_blocks_paged_batch")
        try:
            if use_batch:
                raw_handle = self.transporter.write_blocks_paged_batch(group)
                shared_handle = _SharedXferHandle(raw_handle, refcount=len(group))
                now = time.time()
                with self.waiting_dict_lock:
                    for task in group:
                        task.xfer_handle = shared_handle
                        task.start_trans_time = now
                        self.waiting_dict[task.get_key()] = task
                if self.args.pd_detail_log:
                    logger.debug(
                        f"start batched WRITE ({len(group)} pages) to decode={group[0].decode_agent_name} "
                        f"kind={group[0].page_kind}"
                    )
            else:
                for trans_task in group:
                    xfer_handle = self.transporter.write_blocks_paged(trans_task=trans_task)
                    trans_task.xfer_handle = xfer_handle
                    trans_task.start_trans_time = time.time()
                    with self.waiting_dict_lock:
                        self.waiting_dict[trans_task.get_key()] = trans_task
                    if self.args.pd_detail_log:
                        logger.debug(f"start WRITE to decode node: {trans_task.to_str()}")
        except BaseException as e:
            logger.error(f"write_blocks_paged failed for {len(group)} task(s): {group[0].to_str()}")
            logger.exception(str(e))
            self.transporter.remove_remote_agent(peer_name=group[0].decode_agent_name)
            for trans_task in group:
                if trans_task.xfer_handle is None:
                    trans_task.error_info = f"write_blocks_paged failed: {str(e)}"
                    self.failed_queue.put(trans_task)

    @log_exception
    def write_peer_kv_loop(self):
        torch.cuda.set_device(self.device_id)
        max_batch = getattr(self, "_write_batch_max", 16)
        can_batch = max_batch > 1 and hasattr(self.transporter, "write_blocks_paged_batch")
        while True:
            first_task: PDChunckedTransTask = self.write_peer_kv_queue.get()
            if not can_batch:
                # Preserve strict FIFO ordering for non-batched / NCCL transports.
                self._submit_write_group([first_task])
                continue

            drained: List[PDChunckedTransTask] = [first_task]
            while len(drained) < max_batch:
                try:
                    drained.append(self.write_peer_kv_queue.get_nowait())
                except queue.Empty:
                    break

            # Group ready pages by (decode_agent_name, page_kind) preserving FIFO arrival order.
            groups: Dict[tuple, List[PDChunckedTransTask]] = {}
            for task in drained:
                gkey = (task.decode_agent_name, task.page_kind)
                if gkey not in groups:
                    groups[gkey] = [task]
                else:
                    groups[gkey].append(task)

            for group in groups.values():
                self._submit_write_group(group)
        return

    @log_exception
    def update_task_status_loop(
        self,
    ):
        poll_sleep = getattr(self, "_poll_active_sleep_sec", 0.0002)
        while True:
            if len(self.waiting_dict) == 0:
                time.sleep(0.001)
                continue

            self._update_task_status_once()
            time.sleep(poll_sleep if poll_sleep > 0 else 0.0002)

    def _update_task_status_once(self):
        checked_handles: Dict[int, tuple] = {}
        with self.waiting_dict_lock:
            tasks = list(self.waiting_dict.values())
            for trans_task in tasks:
                if trans_task.xfer_handle is None:
                    continue

                is_shared = isinstance(trans_task.xfer_handle, _SharedXferHandle)
                raw_handle = trans_task.xfer_handle.raw_handle if is_shared else trans_task.xfer_handle
                handle_key = id(trans_task.xfer_handle) if is_shared else id(raw_handle)

                # A native NIXL error must fail this task without terminating the
                # status thread and stranding every transfer queued behind it.
                if handle_key in checked_handles:
                    ret, exc = checked_handles[handle_key]
                else:
                    try:
                        if is_shared and hasattr(self.transporter, "check_handle_status"):
                            ret = self.transporter.check_handle_status(raw_handle, task_desc=trans_task.to_str())
                        else:
                            ret = self.transporter.check_task_status(trans_task=trans_task)
                        exc = None
                    except BaseException as e:
                        ret = None
                        exc = e
                    checked_handles[handle_key] = (ret, exc)

                if exc is not None:
                    failed_task = self.waiting_dict.pop(trans_task.get_key(), None)
                    if failed_task is not None:
                        logger.exception(f"check transfer status failed: {failed_task.to_str()}")
                        failed_task.error_info = f"check transfer status failed: {str(exc)}"
                        self.failed_queue.put(failed_task)
                    continue

                if ret == "DONE":
                    completed_task = self.waiting_dict.pop(trans_task.get_key(), None)
                    if completed_task is None:
                        continue
                    if getattr(self.transporter, "capture_telemetry", False):
                        try:
                            telem = self.transporter.nixl_agent.get_xfer_telemetry(raw_handle)
                            total_us = telem.xferDuration
                            post_us = telem.postDuration
                            backend_us = telem.xferDuration - telem.postDuration
                            nixl_backend = self.transporter.nixl_agent.query_xfer_backend(raw_handle)
                            if self.args.pd_detail_log:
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
                        logger.exception(f"send WRITE done PD notify failed: {completed_task.to_str()}")
                        completed_task.error_info = f"send WRITE done PD notify failed: {str(e)}"
                        self.failed_queue.put(completed_task)
                        continue

                    if self.args.pd_detail_log:
                        logger.debug(
                            f"send WRITE done PD notify "
                            f"request_id={completed_task.request_id} "
                            f"kv=[{completed_task.start_kv_index},{completed_task.end_kv_index}) "
                            f"src_page={completed_task.src_page_index} dst_page={completed_task.dst_page_index}"
                        )
                    self.success_queue.put(completed_task)
                elif ret == "ERR":
                    failed_task = self.waiting_dict.pop(trans_task.get_key(), None)
                    if failed_task is not None:
                        failed_task.error_info = "xfer error"
                        self.failed_queue.put(failed_task)
                elif trans_task.time_out():
                    if is_shared:
                        # Fail all tasks sharing this timed-out RDMA handle together so
                        # the native handle is cancelled/released before any source page
                        # in the batch can be returned to page_index_queue.
                        shared_obj = trans_task.xfer_handle
                        batch_keys = [
                            k for k, t in list(self.waiting_dict.items()) if t.xfer_handle is shared_obj
                        ]
                        for bkey in batch_keys:
                            failed_task = self.waiting_dict.pop(bkey, None)
                            if failed_task is not None:
                                failed_task.error_info = "time out in update_task_status_loop"
                                self.failed_queue.put(failed_task)
                    else:
                        failed_task = self.waiting_dict.pop(trans_task.get_key(), None)
                        if failed_task is not None:
                            failed_task.error_info = "time out in update_task_status_loop"
                            self.failed_queue.put(failed_task)

    @log_exception
    def success_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.success_queue.get()
            # 写回后，回收页面；同时回收同批中因失败延后归还的源页面。
            if trans_task.src_page_index is not None:
                self.page_index_queue.put(trans_task.src_page_index)
            for deferred_page_idx in self._release_task_xfer_handle(trans_task):
                self.page_index_queue.put(deferred_page_idx)

            ret = trans_task.createRetObj()
            ret.first_gen_token_id = None
            ret.first_gen_token_logprob = None
            self.task_out_queue.put(ret)

            if self.args.pd_detail_log:
                if trans_task.start_trans_time is not None:
                    logger.debug(f"trans task ret success:{ret} cost time: {trans_task.transfer_time()}s")
                else:
                    logger.debug(f"trans task ret success:{ret}")

    @log_exception
    def fail_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.failed_queue.get()

            # Defer source page recycling until the native transfer handle is released
            # (for batched handles, after the last task in the batch finishes) so no page
            # can be reused while an RDMA write handle is still alive.
            for page_idx in self._release_task_xfer_handle(trans_task, defer_page_recycle=True):
                self.page_index_queue.put(page_idx)

            ret = trans_task.createRetObj()
            self.task_out_queue.put(ret)
            logger.warning(f"trans task ret fail:{ret}")

            if trans_task.error_info is not None:
                self._abort(request_id=trans_task.request_id, error_info=trans_task.error_info)
                self.transporter.send_error_info_to_decode_node(trans_task=trans_task)
