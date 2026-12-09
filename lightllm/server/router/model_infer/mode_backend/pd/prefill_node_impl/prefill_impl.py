import numpy as np
import torch
import torch.multiprocessing as mp
from typing import List
from lightllm.distributed.communication_op import broadcast
from lightllm.server.core.objs import FinishStatus
from lightllm.server.router.model_infer.infer_batch import InferReq
from lightllm.server.pd_io_struct import (
    PDAbortReq,
    PDChunckedTransTask,
    get_pd_transfer_timeout_secs,
)
from lightllm.utils.device_utils import kv_trans_use_p2p
from lightllm.utils.dist_utils import create_new_group_for_current_dp
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.chunked_prefill.impl import ChunkedPrefillBackend
from ..helper import get_pd_kv_wait_timeout_secs

logger = init_logger(__name__)


class PDChunkedPrefillForPrefillNode(ChunkedPrefillBackend):
    def __init__(self, info_queue: mp.Queue) -> None:
        super().__init__()
        self.support_overlap = get_env_start_args().enable_prefill_overlap
        self.info_queue: mp.Queue = info_queue
        self.classed_req_no_decode = True
        self.pd_prefill_chunked_handle_func = self._prefill_chuncked_handle_func

    def init_custom(self):
        assert kv_trans_use_p2p()
        # Validate PD KV timeout env configuration at startup rather than mid-request.
        self._pd_kv_wait_timeout_secs = get_pd_kv_wait_timeout_secs(is_prefill=True)
        if self.dp_world_size > 1:
            self._pd_decode_kv_ready_tensor = torch.empty(1, dtype=torch.int32, device="cuda")
            self._pd_decode_kv_ready_group = create_new_group_for_current_dp("nccl")
        return

    def _mark_prefill_transfer_failed(self, req_obj: InferReq) -> None:
        if req_obj.infer_aborted or req_obj.finish_status.is_finished():
            return
        req_obj.finish_status.set_status(FinishStatus.FINISHED_ERROR)
        if self.is_master_in_dp:
            published_output_len = int(getattr(req_obj.shm_req, "shm_cur_output_len", req_obj.cur_output_len))
            req_obj.shm_req.mark_simulated_finished(
                FinishStatus.FINISHED_ERROR,
                output_len=published_output_len,
            )
            logger.error(
                f"req_id: {req_obj.req_id} forced to finished on prefill "
                f"(reason={req_obj.finish_status.get_finish_reason()}), kv transfer error"
            )

    def _filter_not_ready_reqs(self, req_ids: List[int]) -> List[InferReq]:
        """
        将错误请求从 req_ids 中过滤出来, 然后让 _get_classed_reqs 进行处理。 该函数
        主要用于在 nixl pd 分离模式下, 由子类继承重载, prefill 和 decode 节点过滤 kv 传输错误，或者 kv
        传输没有完成的请求。
        """
        # 先确认 CPU load/offload 已完成，再处理 PD 状态，包括取消和资源回收。
        # DP 后端通过显式转调复用此方法，因此直接调用共同基类。
        ready_reqs = ModeBackend._filter_not_ready_reqs(self, req_ids)
        ans_list: List[InferReq] = []
        for req_obj in ready_reqs:
            # P 节点的推理请求收到 abort 或已有 KV 传输任务失败后，主动通知 KV 传输层停止该请求
            # 尚未完成的传输任务，避免继续计算剩余 chunk 或等待后续页超时。
            pd_transfer_failed = req_obj.pd_task_failed_num > 0
            pd_abort_req_send_count = getattr(req_obj, "pd_abort_req_send_count", 0)
            if (
                self.is_master_in_dp
                and (req_obj.infer_aborted or pd_transfer_failed)
                and req_obj.pd_task_num != 0
                and pd_abort_req_send_count < 6
            ):
                self.info_queue.put(PDAbortReq(request_id=req_obj.req_id, device_id=req_obj.pd_trans_device_id))
                req_obj.pd_abort_req_send_count = pd_abort_req_send_count + 1

            # Publish FINISHED_ERROR immediately upon detecting transfer failure so Master can
            # fail fast and abort Decode without waiting for sibling pages to drain, while still
            # withholding req_obj from ans_list until all submitted tasks finish so KV/shm stay safe.
            if pd_transfer_failed:
                PDChunkedPrefillForPrefillNode._mark_prefill_transfer_failed(self, req_obj)

            prefill_finished = req_obj.shm_req.input_len <= req_obj.cur_kv_len
            if prefill_finished:
                # 等待所有传输任务都已经完成。
                if req_obj.pd_task_num == (req_obj.pd_task_failed_num + req_obj.pd_task_success_num):
                    ans_list.append(req_obj)
            else:
                infer_aborted = getattr(req_obj, "infer_aborted", False)
                wait_pause = getattr(req_obj, "wait_pause", False)
                if infer_aborted or pd_transfer_failed or wait_pause:
                    # Do not release or pause a request while PD RDMA transfer tasks are in flight,
                    # or while a healthy wait_pause request has unsubmitted overlap pages awaiting _post_handle.
                    # Aborted/failed requests never submit new pages in _normal_prefill_chuncked_handle_func,
                    # so only wait for already-submitted inflight tasks on abort/failure to avoid stranding.
                    has_inflight_pd = req_obj.pd_task_num != (req_obj.pd_task_failed_num + req_obj.pd_task_success_num)
                    has_unsubmitted_overlap_pages = (
                        wait_pause
                        and not infer_aborted
                        and not pd_transfer_failed
                        and not req_obj.sampling_param.shm_param.pd_prefill_first
                        and (req_obj.cur_kv_len - req_obj.pd_trans_kv_start_index) >= self.args.pd_kv_page_size
                    )
                    if not has_inflight_pd and not has_unsubmitted_overlap_pages:
                        ans_list.append(req_obj)
                    else:
                        continue
                else:
                    ans_list.append(req_obj)

        # 上面先按老路径收齐可以结束的请求。挂着 pd_wait_decode_kv_info_ready 表示还在等
        # decode 端点，这里再把它们留在推理进程里。没挂这个属性的请求不需要等。
        # 已经 abort 的不再拦，留在名单里走后面的结束路径释放 KV。
        ready_list: List[InferReq] = []
        for req_obj in ans_list:
            prefill_finished = req_obj.shm_req.input_len <= req_obj.cur_kv_len
            waiting_decode_kv_info = (
                prefill_finished
                and req_obj.sampling_param.shm_param.pd_prefill_first
                and hasattr(req_obj, "pd_wait_decode_kv_info_ready")
            )
            if waiting_decode_kv_info and not req_obj.infer_aborted:
                continue
            ready_list.append(req_obj)
        return ready_list

    def _prefill_chuncked_handle_func(
        self, req_obj: InferReq, next_token_id: int, next_token_prob: float, output_len: int
    ):
        """在每一步 chuncked prefill 后，按模式选择传输处理。"""
        if req_obj.sampling_param.shm_param.pd_prefill_first:
            self._pf_prefill_chuncked_handle_func(
                req_obj=req_obj,
                next_token_id=next_token_id,
                next_token_prob=next_token_prob,
                output_len=output_len,
            )
            return
        self._normal_prefill_chuncked_handle_func(
            req_obj=req_obj,
            next_token_id=next_token_id,
            next_token_prob=next_token_prob,
            output_len=output_len,
        )
        return

    def _normal_prefill_chuncked_handle_func(
        self, req_obj: InferReq, next_token_id: int, next_token_prob: float, output_len: int
    ) -> None:
        """老路径边算边传，把已经算完的页交给 kv move。"""
        assert req_obj.cur_kv_len <= req_obj.shm_req.input_len
        if getattr(req_obj, "infer_aborted", False):
            return
        if getattr(req_obj, "pd_task_failed_num", 0) > 0:
            # 在 overlap 模式下，前一块失败可能在最后一块 _pre_post_handle 之后、_post_handle 发布首 token
            # 之前到达。先锁定 FINISHED_ERROR（按实际已发布输出长度 shm_cur_output_len 写模拟结束），
            # 使 InferReqUpdatePack.handle 跳过正常首 token 发布，避免向客户端吐出成功首 token。
            PDChunkedPrefillForPrefillNode._mark_prefill_transfer_failed(self, req_obj)
            return
        input_len = req_obj.shm_req.input_len
        page_size = self.args.pd_kv_page_size
        assert page_size % self.args.page_size == 0, "pd_kv_page_size must be divisible by page_size"
        prefill_finished = req_obj.cur_kv_len == input_len
        trans_task_list: List[PDChunckedTransTask] = []
        while req_obj.pd_trans_kv_start_index < req_obj.cur_kv_len:
            cur_page_size = min(page_size, req_obj.cur_kv_len - req_obj.pd_trans_kv_start_index)
            # 生成页面传输任务， 放入kv move manager 的处理队列中
            if cur_page_size == page_size or prefill_finished:
                trans_task = self._create_pd_trans_task(
                    req_obj=req_obj,
                    kv_start_index=req_obj.pd_trans_kv_start_index,
                    kv_end_index=req_obj.pd_trans_kv_start_index + cur_page_size,
                )
                req_obj.pd_trans_kv_start_index += cur_page_size
                trans_task_list.append(trans_task)
            else:
                break

        if prefill_finished and len(trans_task_list) != 0 and output_len == 1:
            if g_infer_context.is_hybrid_att_model:
                # 混合注意力模型除 KV 外，还需传输 prefill 完成时的请求运行态 buffer（如 linear attention 的 conv/SSM 状态）。
                trans_task_list.append(
                    self._create_pd_trans_task(
                        req_obj=req_obj,
                        kv_start_index=input_len,
                        kv_end_index=input_len,
                        page_kind="att_state",
                    )
                )
            trans_task_list[-1].first_gen_token_id = next_token_id
            trans_task_list[-1].first_gen_token_logprob = next_token_prob

        if trans_task_list:
            req_obj.pd_resume_processed_tokens = (
                None if prefill_finished else getattr(self, "processed_prefill_tokens", 0)
            )

        if self.is_master_in_dp:
            for trans_task in trans_task_list:
                self.info_queue.put(trans_task)
        return

    def _pf_prefill_chuncked_handle_func(
        self, req_obj: InferReq, next_token_id: int, next_token_prob: float, output_len: int
    ) -> None:
        """PD 分离的 Prefill 先推理模式的请求不算边传。算完后把建传输任务的闭包挂到等待属性上。

        端点若已经写入共享内存，本 DP 组的 master 读 ``data_len`` 并广播给同组其他 rank，
        大家一起建传输任务。否则仍挂闭包，等 Router 的通知。
        """
        prefill_finished = req_obj.cur_kv_len == req_obj.shm_req.input_len
        req_obj.pd_resume_processed_tokens = (
            None if prefill_finished else getattr(self, "processed_prefill_tokens", 0)
        )
        if not prefill_finished or output_len < 1:
            return
        if hasattr(req_obj, "pd_wait_decode_kv_info_ready"):
            return
        if self._prefill_first_decode_kv_is_ready(req_obj=req_obj):
            if not req_obj.infer_aborted:
                from ..helper import submit_prefill_first_tasks_if_ready

                submit_prefill_first_tasks_if_ready(
                    backend=self,
                    req_obj=req_obj,
                    next_token_id=next_token_id,
                    next_token_logprob=next_token_prob,
                )
            return

        def wait_decode_kv_info_ready(backend, req_obj: InferReq) -> None:
            from ..helper import submit_prefill_first_tasks_if_ready

            submit_prefill_first_tasks_if_ready(
                backend=backend,
                req_obj=req_obj,
                next_token_id=next_token_id,
                next_token_logprob=next_token_prob,
            )
            return

        req_obj.pd_wait_decode_kv_info_ready = wait_decode_kv_info_ready
        return

    def _prefill_first_decode_kv_is_ready(self, req_obj: InferReq) -> bool:
        """本 DP 组的 master 读共享内存，再把结果广播给同组其他 rank。"""
        if self.dp_world_size == 1:
            return req_obj.sampling_param.shm_param.pd_kv_trans_params.data_len > 0
        if self.is_master_in_dp:
            ready = req_obj.sampling_param.shm_param.pd_kv_trans_params.data_len > 0
            self._pd_decode_kv_ready_tensor.fill_(int(ready))
        broadcast(
            tensor=self._pd_decode_kv_ready_tensor,
            src=self.global_rank - self.rank_in_dp,
            group=self._pd_decode_kv_ready_group,
            async_op=False,
        )
        return bool(self._pd_decode_kv_ready_tensor.item())

    def _on_pf_decode_kv_ready(self, req_id: int) -> None:
        """Router 通知 decode KV 已就绪。调用等待闭包建传输任务，然后去掉这个属性。"""
        req_obj: InferReq = g_infer_context.requests_mapping.get(req_id)
        if req_obj is None or not hasattr(req_obj, "pd_wait_decode_kv_info_ready"):
            return
        if not req_obj.infer_aborted:
            req_obj.pd_wait_decode_kv_info_ready(backend=self, req_obj=req_obj)
        delattr(req_obj, "pd_wait_decode_kv_info_ready")
        return

    def _create_pd_trans_task(
        self,
        req_obj: InferReq,
        kv_start_index: int,
        kv_end_index: int,
        page_kind: str = "kv",
    ) -> PDChunckedTransTask:
        # 确定传输设备
        if req_obj.pd_trans_device_id == -1:
            from lightllm.models.deepseek_v41.prefill_cp import is_deepseek_v41_prefill_cp_enabled

            if is_deepseek_v41_prefill_cp_enabled(self.args, self.dp_world_size):
                group_base = self.dp_rank_in_node * self.dp_world_size
                if not hasattr(self, "pd_iter_cp_offset"):
                    self.pd_iter_cp_offset = 0
                req_obj.pd_trans_device_id = group_base + self.pd_iter_cp_offset
                self.pd_iter_cp_offset = (self.pd_iter_cp_offset + 1) % self.dp_world_size
            else:
                if not hasattr(self, "pd_iter_device_id"):
                    self.pd_iter_device_id = 0
                req_obj.pd_trans_device_id = self.pd_iter_device_id
                self.pd_iter_device_id = (self.pd_iter_device_id + 1) % self.node_world_size

        pd_decode_node_info = req_obj.sampling_param.pd_decode_node
        if page_kind == "kv":
            mem_indexes = req_obj.token_index.get_cpu_token_indexes(kv_start_index, kv_end_index).numpy()
            req_idx = None
        elif page_kind == "att_state":
            mem_indexes = np.empty(shape=0, dtype=np.int32)
            req_idx = req_obj.req_idx
        else:
            raise ValueError(f"unknown PD trans page kind {page_kind}")
        trans_task = PDChunckedTransTask(
            request_id=req_obj.req_id,
            start_kv_index=kv_start_index,
            end_kv_index=kv_end_index,
            time_out_secs=get_pd_kv_wait_timeout_secs(is_prefill=True),
            pd_master_node_id=req_obj.sampling_param.pd_master_node_id,
            prefill_dp_index=self.dp_rank_in_node,
            decode_dp_index=None,
            src_device_id=req_obj.pd_trans_device_id,
            dst_device_id=None,
            mem_indexes=mem_indexes,
            prefill_agent_name=None,
            prefill_agent_metadata=None,
            prefill_num_pages=None,
            prefill_page_reg_desc=None,
            decode_agent_name=pd_decode_node_info.agent_name,
            decode_agent_metadata=pd_decode_node_info.agent_metadata,
            decode_num_pages=pd_decode_node_info.num_pages,
            decode_page_reg_desc=pd_decode_node_info.page_reg_desc,
            first_gen_token_id=None,
            first_gen_token_logprob=None,
            transfer_time_out_secs=get_pd_transfer_timeout_secs(is_prefill=True),
            page_kind=page_kind,
            req_idx=req_idx,
        )
        req_obj.pd_task_num += 1
        return trans_task
