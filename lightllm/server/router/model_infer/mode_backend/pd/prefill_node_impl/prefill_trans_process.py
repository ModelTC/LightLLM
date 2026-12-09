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
from lightllm.server.pd_io_struct import PDAbortReq, PDChunckedTransTask, get_pd_transfer_timeout_secs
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

    __slots__ = ("raw_handle", "_lock", "_remaining", "_released", "_deferred_pages", "_failed_tasks")

    def __init__(self, raw_handle, refcount: int) -> None:
        self.raw_handle = raw_handle
        self._lock = threading.Lock()
        self._remaining = int(refcount)
        self._released = False
        self._deferred_pages: List[int] = []
        self._failed_tasks: List[PDChunckedTransTask] = []

    def consume_task(
        self,
        deferred_page_index: Optional[int] = None,
        failed_task: Optional[PDChunckedTransTask] = None,
    ):
        """Decrement refcount; when last task arrives, transfer handle + deferred pages/tasks to caller."""
        with self._lock:
            if deferred_page_index is not None:
                self._deferred_pages.append(deferred_page_index)
            if failed_task is not None:
                self._failed_tasks.append(failed_task)
            if self._remaining > 0:
                self._remaining -= 1
            if self._remaining == 0 and not self._released:
                self._released = True
                pages = self._deferred_pages
                failed_tasks = self._failed_tasks
                self._deferred_pages = []
                self._failed_tasks = []
                return True, pages, failed_tasks
            return False, [], []

    def release_once_when_last(self, release_fn, deferred_page_index: Optional[int] = None) -> List[int]:
        is_last, pages, _ = self.consume_task(deferred_page_index=deferred_page_index)
        if not is_last:
            return []
        release_fn(self.raw_handle)
        return pages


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
        # request_id -> monotonic expiry deadline so tasks already dequeued into
        # write_peer_kv_queue cannot submit stale RDMA WRITEs after an abort.
        self._aborted_request_ids: Dict[int, float] = {}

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

    def _get_abort_tombstone_ttl_sec(self) -> float:
        override = getattr(self, "_abort_tombstone_ttl_sec", None)
        if override is not None:
            return float(override)
        raw = os.getenv("LIGHTLLM_PD_ABORT_TOMBSTONE_TTL_SEC", "").strip()
        if raw:
            val = float(raw)
            if val > 0.0:
                return val
        try:
            prefill_timeout = float(get_pd_transfer_timeout_secs(is_prefill=True))
        except BaseException:
            prefill_timeout = 66.0
        return max(300.0, prefill_timeout * 2.0 + 60.0)

    def _inc_active_req_task_locked(self, request_id: int) -> None:
        counts = getattr(self, "_active_req_task_counts", None)
        if counts is None:
            counts = {}
            self._active_req_task_counts = counts
        counts[request_id] = counts.get(request_id, 0) + 1

    def _dec_active_req_task(self, request_id: int) -> None:
        counts = getattr(self, "_active_req_task_counts", None)
        if not counts:
            return
        with self.waiting_dict_lock:
            cur = counts.get(request_id, 0)
            if cur <= 1:
                counts.pop(request_id, None)
            else:
                counts[request_id] = cur - 1

    def _record_aborted_request_locked(self, request_id: int) -> None:
        aborted = getattr(self, "_aborted_request_ids", None)
        if aborted is None:
            aborted = {}
            self._aborted_request_ids = aborted
        counts = getattr(self, "_active_req_task_counts", None) or {}
        now = time.monotonic()
        # Prune expired tombstones lazily only after no active tasks for that request_id remain.
        if len(aborted) > 256:
            for req_id, exp in list(aborted.items()):
                if exp <= now and counts.get(req_id, 0) <= 0:
                    aborted.pop(req_id, None)
        aborted[request_id] = now + self._get_abort_tombstone_ttl_sec()

    def _is_request_aborted_locked(self, request_id: int) -> bool:
        aborted = getattr(self, "_aborted_request_ids", None)
        if not aborted:
            return False
        exp = aborted.get(request_id)
        if exp is None:
            return False
        counts = getattr(self, "_active_req_task_counts", None) or {}
        if counts.get(request_id, 0) > 0:
            # Keep cancellation active as long as any task for this request_id is still queued/in-flight.
            return True
        if exp <= time.monotonic():
            aborted.pop(request_id, None)
            return False
        return True

    def _reset_matched_peer_if_needed(self, peer_name: Optional[str], reason: str) -> None:
        """Tear down/reset a matched two-sided (NCCL) peer communicator after an unmatched REQUEST/READY."""
        if not peer_name or not self._is_matched_two_sided_transport():
            return
        logger.warning(
            f"Resetting two-sided matched peer communicator peer={peer_name} ({reason}) "
            f"to prevent ordered send/recv stream desynchronization"
        )
        try:
            self.transporter.remove_remote_agent(peer_name=peer_name)
        except BaseException as e:
            logger.warning(f"Failed resetting matched peer {peer_name}: {e}")

    def _abort(self, request_id: int, error_info: str = "aborted req"):
        aborted_tasks = []
        with self.waiting_dict_lock:
            self._record_aborted_request_locked(request_id)
            for key, trans_task in list(self.waiting_dict.items()):
                if trans_task.request_id == request_id and trans_task.xfer_handle is None:
                    # 已经提交给底层 transporter 的异步传输不能直接失败，
                    # 否则 fail_loop 可能在传输静默前归还 source page，导致脏数据。
                    aborted_tasks.append(self.waiting_dict.pop(key))

        reset_peers = set()
        for trans_task in aborted_tasks:
            if getattr(trans_task, "_request_sent", False) and trans_task.decode_agent_name not in reset_peers:
                reset_peers.add(trans_task.decode_agent_name)
                self._reset_matched_peer_if_needed(trans_task.decode_agent_name, f"abort req={request_id} after REQUEST")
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
            with self.waiting_dict_lock:
                self._inc_active_req_task_locked(trans_task.request_id)
                already_aborted = self._is_request_aborted_locked(trans_task.request_id)

            # 初次校验 abort / time out
            if already_aborted:
                trans_task.error_info = "aborted req in recv_task_loop"
                trans_task.peer_write_quiesced = True
                self.failed_queue.put(trans_task)
            elif trans_task.time_out():
                trans_task.error_info = "time out in recv_task_loop"
                trans_task.peer_write_quiesced = True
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

    def _dispatch_ready_transfer_task(self, trans_task: PDChunckedTransTask) -> None:
        key = trans_task.get_key()
        with self.waiting_dict_lock:
            if self._is_request_aborted_locked(trans_task.request_id):
                trans_task.error_info = "aborted req before REQUEST"
                trans_task.peer_write_quiesced = True
                self.failed_queue.put(trans_task)
                return
            if trans_task.time_out():
                trans_task.error_info = "time out before REQUEST"
                trans_task.peer_write_quiesced = True
                self.failed_queue.put(trans_task)
                return
            # Set _request_sent atomically inside waiting_dict_lock so _abort never races with REQUEST.
            trans_task._request_sent = True
            self.waiting_dict[key] = trans_task
        try:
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
                removed_task.peer_write_quiesced = True
                self.failed_queue.put(removed_task)

    @log_exception
    def ready_transfer_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            sync_event, trans_task = self.ready_transfer_queue.get()
            trans_task: PDChunckedTransTask = trans_task
            sync_event: torch.cuda.Event = sync_event
            sync_event.synchronize()
            self._dispatch_ready_transfer_task(trans_task)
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
                                req_aborted = (
                                    trans_task is not None and self._is_request_aborted_locked(trans_task.request_id)
                                )
                            if trans_task is not None:
                                trans_task.dst_page_index = notify_obj.dst_page_index
                                # Preserve an existing start_trans_time so a delayed READY cannot reset
                                # an aging transfer deadline; only initialize if not yet started.
                                if trans_task.start_trans_time is None:
                                    trans_task.start_trans_time = time.time()
                                if req_aborted and not self._is_matched_two_sided_transport():
                                    trans_task.error_info = "aborted req on READY arrival"
                                    trans_task.peer_write_quiesced = True
                                    self.failed_queue.put(trans_task)
                                else:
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
                                # For matched two-sided transports (NCCL), Decode already posted recv before
                                # sending READY; reset the peer communicator before notifying error.
                                self._reset_matched_peer_if_needed(
                                    notify_obj.decode_agent_name,
                                    f"unmatched READY for req={notify_obj.request_id}",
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
                if trans_task.xfer_handle is None and trans_task.time_out():
                    timeout_tasks.append(self.waiting_dict.pop(key))

        reset_peers = set()
        for trans_task in timeout_tasks:
            if getattr(trans_task, "_request_sent", False) and trans_task.decode_agent_name not in reset_peers:
                reset_peers.add(trans_task.decode_agent_name)
                self._reset_matched_peer_if_needed(
                    trans_task.decode_agent_name,
                    f"timeout waiting READY req={trans_task.request_id}",
                )
            trans_task.error_info = "time out waiting decode WRITE ready"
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

    def _get_deferred_cleanups(self):
        lock = getattr(self, "_deferred_cleanups_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._deferred_cleanups_lock = lock
        cleanups = getattr(self, "_deferred_handle_cleanups", None)
        if cleanups is None:
            cleanups = []
            self._deferred_handle_cleanups = cleanups
        return lock, cleanups

    def _is_raw_handle_still_running(self, raw_handle) -> bool:
        if raw_handle is None:
            return False
        try:
            if hasattr(raw_handle, "check_status"):
                return raw_handle.check_status() == "PROC"
            transporter = getattr(self, "transporter", None)
            if transporter is not None and hasattr(transporter, "check_handle_status"):
                return transporter.check_handle_status(raw_handle) == "PROC"
        except BaseException:
            return False
        return False

    def _get_proc_escalation_sec(self) -> float:
        override = getattr(self, "_deferred_proc_escalation_sec", None)
        if override is not None:
            return max(0.0, float(override))
        raw = os.getenv("LIGHTLLM_PD_PREFILL_PROC_ESCALATION_SEC", "").strip()
        if raw:
            val = float(raw)
            if val > 0.0:
                return val
        try:
            prefill_timeout = float(get_pd_transfer_timeout_secs(is_prefill=True))
        except BaseException:
            prefill_timeout = 66.0
        return max(30.0, prefill_timeout)

    def _try_release_raw_handle_or_defer(
        self,
        raw_handle,
        pages: List[int],
        failed_tasks: List[PDChunckedTransTask],
        check_running: bool = True,
        peer_name: Optional[str] = None,
    ) -> bool:
        """Release a native handle if quiescent; otherwise defer handle + pages + quiescence ACKs."""
        if peer_name is None and failed_tasks:
            peer_name = failed_tasks[0].decode_agent_name
        if check_running and self._is_raw_handle_still_running(raw_handle):
            now = time.monotonic()
            lock, cleanups = self._get_deferred_cleanups()
            with lock:
                cleanups.append(
                    {
                        "raw_handle": raw_handle,
                        "pages": list(pages),
                        "failed_tasks": list(failed_tasks),
                        "peer_name": peer_name,
                        "deferred_at": now,
                        "next_escalate_at": now + self._get_proc_escalation_sec(),
                    }
                )
            logger.warning(
                f"Deferred prefill handle cleanup because transfer is still PROC "
                f"(peer={peer_name}, pages={pages}, failed_tasks={len(failed_tasks)})"
            )
            return False

        try:
            self.transporter.release_xfer_handle(raw_handle)
            return True
        except BaseException as e:
            now = time.monotonic()
            lock, cleanups = self._get_deferred_cleanups()
            with lock:
                cleanups.append(
                    {
                        "raw_handle": raw_handle,
                        "pages": list(pages),
                        "failed_tasks": list(failed_tasks),
                        "peer_name": peer_name,
                        "deferred_at": now,
                        "next_escalate_at": now + self._get_proc_escalation_sec(),
                    }
                )
            logger.error(
                f"Prefill release_xfer_handle failed; deferring handle and {len(pages)} source page(s): {e}"
            )
            logger.exception(str(e))
            return False

    def _send_quiescence_acks(self, tasks: List[PDChunckedTransTask]) -> None:
        for task in tasks:
            task.peer_write_quiesced = True
            if task.error_info is None:
                task.error_info = "xfer quiesced"
            try:
                self.transporter.send_error_info_to_decode_node(trans_task=task)
            except BaseException as e:
                logger.warning(f"Failed sending peer_write_quiesced ACK for {task.to_str()}: {e}")

    def _drain_deferred_handle_cleanups(self, now_monotonic: Optional[float] = None) -> int:
        lock, cleanups = self._get_deferred_cleanups()
        with lock:
            if not cleanups:
                return 0
            pending = list(cleanups)
            cleanups.clear()

        if now_monotonic is None:
            now_monotonic = time.monotonic()
        escalation_sec = self._get_proc_escalation_sec()
        still_pending = []
        drained_count = 0
        for entry in pending:
            raw_handle = entry["raw_handle"]
            if self._is_raw_handle_still_running(raw_handle):
                deferred_at = entry.get("deferred_at", now_monotonic)
                next_escalate_at = entry.get("next_escalate_at", deferred_at + escalation_sec)
                if now_monotonic >= next_escalate_at:
                    elapsed = now_monotonic - deferred_at
                    entry["next_escalate_at"] = now_monotonic + max(escalation_sec, 0.01)
                    peer_name = entry.get("peer_name")
                    logger.error(
                        f"Prefill handle stayed PROC for {elapsed:.1f}s (threshold={escalation_sec:.1f}s, "
                        f"peer={peer_name}, pages={entry['pages']}); escalating to cancel/peer reset"
                    )
                    if peer_name and hasattr(self.transporter, "remove_remote_agent"):
                        try:
                            self.transporter.remove_remote_agent(peer_name=peer_name)
                        except BaseException as e:
                            logger.warning(f"Escalation remove_remote_agent({peer_name}) raised: {e}")
                    if not self._is_matched_two_sided_transport():
                        # For NIXL, native release_xfer_handle cancels and destroys the handle.
                        # Finalize once immediately upon success (never re-query or double-free);
                        # retain and retry with backoff if native release raises.
                        try:
                            self.transporter.release_xfer_handle(raw_handle)
                        except BaseException as e:
                            logger.warning(f"Escalation release_xfer_handle raised (will retry): {e}")
                            still_pending.append(entry)
                            continue
                        drained_count += 1
                        for page_idx in entry["pages"]:
                            self.page_index_queue.put(page_idx)
                        self._send_quiescence_acks(entry["failed_tasks"])
                        continue
                still_pending.append(entry)
                continue
            try:
                self.transporter.release_xfer_handle(raw_handle)
            except BaseException as e:
                logger.warning(f"Retry release_xfer_handle still failing; keeping deferred: {e}")
                still_pending.append(entry)
                continue

            drained_count += 1
            for page_idx in entry["pages"]:
                self.page_index_queue.put(page_idx)
            self._send_quiescence_acks(entry["failed_tasks"])

        if still_pending:
            with lock:
                cleanups.extend(still_pending)
        return drained_count

    def _release_task_xfer_handle_safe(
        self,
        trans_task: PDChunckedTransTask,
        defer_page_recycle: bool = True,
        is_failed_task: bool = False,
        check_running: bool = True,
    ):
        """Release or defer a task's transfer handle without letting exceptions kill worker threads.

        Returns (released_ok, pages_to_recycle, quiesced_sibling_tasks).
        """
        handle = trans_task.xfer_handle
        page_idx = trans_task.src_page_index if defer_page_recycle else None
        if handle is None:
            pages = [page_idx] if page_idx is not None else []
            return True, pages, []

        trans_task.xfer_handle = None
        if isinstance(handle, _SharedXferHandle):
            is_last, pages, failed_tasks = handle.consume_task(
                deferred_page_index=page_idx,
                failed_task=trans_task if is_failed_task else None,
            )
            if not is_last:
                return False, [], []
            raw_handle = handle.raw_handle
            siblings = [t for t in failed_tasks if t is not trans_task]
        else:
            raw_handle = handle
            pages = [page_idx] if page_idx is not None else []
            failed_tasks = [trans_task] if is_failed_task else []
            siblings = []

        if self._try_release_raw_handle_or_defer(
            raw_handle=raw_handle,
            pages=pages,
            failed_tasks=failed_tasks,
            check_running=check_running,
            peer_name=trans_task.decode_agent_name,
        ):
            return True, pages, siblings
        return False, [], []

    def _release_task_xfer_handle(
        self,
        trans_task: PDChunckedTransTask,
        defer_page_recycle: bool = False,
    ) -> List[int]:
        released_ok, pages, _ = self._release_task_xfer_handle_safe(
            trans_task,
            defer_page_recycle=defer_page_recycle,
            is_failed_task=False,
            check_running=False,
        )
        return pages if released_ok else []

    def _submit_write_group(self, group: List[PDChunckedTransTask]) -> None:
        # For one-sided transports (NIXL), filter out tasks aborted or expired while waiting in
        # write_peer_kv_queue BEFORE submitting native RDMA WRITEs to Decode's dst_page_index.
        # For two-sided matched transports (NCCL), Decode has already posted a matching recv before
        # sending READY, so skipping the send would desynchronize the ordered NCCL stream.
        if not self._is_matched_two_sided_transport():
            live_group: List[PDChunckedTransTask] = []
            with self.waiting_dict_lock:
                for task in group:
                    if self._is_request_aborted_locked(task.request_id):
                        task.error_info = "aborted req before RDMA submit"
                        task.peer_write_quiesced = True
                        self.failed_queue.put(task)
                    elif task.time_out():
                        task.error_info = "time out before RDMA submit"
                        task.peer_write_quiesced = True
                        self.failed_queue.put(task)
                    else:
                        live_group.append(task)
            if not live_group:
                return
            group = live_group
        use_batch = len(group) > 1 and hasattr(self.transporter, "write_blocks_paged_batch")
        try:
            if use_batch:
                raw_handle = self.transporter.write_blocks_paged_batch(group)
                shared_handle = _SharedXferHandle(raw_handle, refcount=len(group))
                now = time.time()
                with self.waiting_dict_lock:
                    for task in group:
                        task.xfer_handle = shared_handle
                        if task.start_trans_time is None:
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
                    if trans_task.start_trans_time is None:
                        trans_task.start_trans_time = time.time()
                    with self.waiting_dict_lock:
                        self.waiting_dict[trans_task.get_key()] = trans_task
                    if self.args.pd_detail_log:
                        logger.debug(f"start WRITE to decode node: {trans_task.to_str()}")
        except BaseException as e:
            logger.error(f"write_blocks_paged failed for {len(group)} task(s): {group[0].to_str()}")
            logger.exception(str(e))
            self.transporter.remove_remote_agent(peer_name=group[0].decode_agent_name)
            unresolved_handle = getattr(e, "xfer_handle", None)
            unassigned = [t for t in group if t.xfer_handle is None]
            if unresolved_handle is not None and unassigned:
                # Native submission AND cleanup release both failed: keep source pages and Decode
                # destination pages quarantined (peer_write_quiesced=False) until deferred release succeeds.
                attached_handle = (
                    _SharedXferHandle(unresolved_handle, refcount=len(unassigned))
                    if len(unassigned) > 1
                    else unresolved_handle
                )
                for trans_task in unassigned:
                    trans_task.xfer_handle = attached_handle
                    trans_task.error_info = f"write_blocks_paged failed (unresolved handle): {str(e)}"
                    trans_task.peer_write_quiesced = False
                    self.failed_queue.put(trans_task)
            else:
                for trans_task in unassigned:
                    trans_task.error_info = f"write_blocks_paged failed: {str(e)}"
                    trans_task.peer_write_quiesced = True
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
            self._drain_deferred_handle_cleanups()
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

    def _process_success_task(self, trans_task: PDChunckedTransTask) -> None:
        # Recycle source pages only once the native handle is released; if native release fails,
        # keep handle + pages in _deferred_handle_cleanups instead of crashing the worker thread.
        released_ok, released_pages, quiesced_siblings = self._release_task_xfer_handle_safe(
            trans_task,
            defer_page_recycle=True,
            is_failed_task=False,
            check_running=False,
        )
        if released_ok:
            for page_idx in released_pages:
                self.page_index_queue.put(page_idx)
            if quiesced_siblings:
                self._send_quiescence_acks(quiesced_siblings)

        ret = trans_task.createRetObj()
        ret.first_gen_token_id = None
        ret.first_gen_token_logprob = None
        self.task_out_queue.put(ret)
        self._dec_active_req_task(trans_task.request_id)

        if self.args.pd_detail_log:
            if trans_task.start_trans_time is not None:
                logger.debug(f"trans task ret success:{ret} cost time: {trans_task.transfer_time()}s")
            else:
                logger.debug(f"trans task ret success:{ret}")

    @log_exception
    def success_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.success_queue.get()
            self._process_success_task(trans_task)

    def _process_fail_task(self, trans_task: PDChunckedTransTask) -> None:
        # Defer source page recycling until the native transfer handle is quiescent and released
        # (including PROC NCCL sends and failed NIXL handle releases) so no page can be reused
        # while a transfer still references it.
        released_ok, released_pages, quiesced_siblings = self._release_task_xfer_handle_safe(
            trans_task,
            defer_page_recycle=True,
            is_failed_task=True,
            check_running=True,
        )
        if released_ok:
            for page_idx in released_pages:
                self.page_index_queue.put(page_idx)
            trans_task.peer_write_quiesced = True
        else:
            trans_task.peer_write_quiesced = False

        ret = trans_task.createRetObj()
        self.task_out_queue.put(ret)
        logger.warning(f"trans task ret fail:{ret}")

        if trans_task.error_info is not None:
            self._abort(request_id=trans_task.request_id, error_info=trans_task.error_info)
            try:
                self.transporter.send_error_info_to_decode_node(trans_task=trans_task)
            except BaseException as e:
                logger.warning(f"send_error_info_to_decode_node failed for {trans_task.to_str()}: {e}")

        if released_ok and quiesced_siblings:
            self._send_quiescence_acks(quiesced_siblings)
        self._dec_active_req_task(trans_task.request_id)

    @log_exception
    def fail_loop(self):
        torch.cuda.set_device(self.device_id)
        while True:
            trans_task: PDChunckedTransTask = self.failed_queue.get()
            self._process_fail_task(trans_task)
