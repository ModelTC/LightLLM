from lightllm.server import ttft_probe as probe
import torch.multiprocessing as mp
import time
import pickle
from typing import List, Tuple, Union
from numpy import ndarray
from lightllm.server.core.objs import FinishStatus
from lightllm.server.router.model_infer.infer_batch import InferReq, InferReqUpdatePack
from lightllm.server.pd_io_struct import (
    PDAbortReq,
    PDAllocationReady,
    PDChunckedTransTask,
    PDDecodeAllocationPolicy,
    PDDecodeNodeInfo,
)
from lightllm.utils.log_utils import init_logger
from lightllm.server.router.pd_kv_stage import stage_blocks
from lightllm.utils.device_utils import kv_trans_use_p2p
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.server.router.model_infer.mode_backend.chunked_prefill.impl import ChunkedPrefillBackend

logger = init_logger(__name__)


class PDChunkedPrefillForPrefillNode(ChunkedPrefillBackend):
    def __init__(self, info_queue: mp.Queue) -> None:
        super().__init__()
        self.support_overlap = False
        self.info_queue: mp.Queue = info_queue
        self.classed_req_no_decode = True
        self.pd_prefill_chunked_handle_func = self._prefill_chuncked_handle_func

    def init_custom(self):
        assert kv_trans_use_p2p()
        return

    def _filter_not_ready_reqs(self, req_ids: List[int]) -> List[InferReq]:
        """
        将错误请求从 req_ids 中过滤出来, 然后让 _get_classed_reqs 进行处理。 该函数
        主要用于在 nixl pd 分离模式下, 由子类继承重载, prefill 和 decode 节点过滤 kv 传输错误，或者 kv
        传输没有完成的请求。
        """
        ans_list: List[InferReq] = []
        for request_id in req_ids:
            req_obj: InferReq = g_infer_context.requests_mapping[request_id]

            # P 节点的推理请求收到 abort 后，主动通知 KV 传输层停止该请求
            # 尚未完成的传输任务，避免只能等待 D 节点上报错误或传输超时。
            pd_abort_req_send_count = getattr(req_obj, "pd_abort_req_send_count", 0)
            if (
                self.is_master_in_dp
                and req_obj.infer_aborted
                and req_obj.pd_task_num != 0
                and pd_abort_req_send_count < 6
            ):
                self.info_queue.put(PDAbortReq(request_id=req_obj.req_id, device_id=req_obj.pd_trans_device_id))
                req_obj.pd_abort_req_send_count = pd_abort_req_send_count + 1

            prefill_finished = req_obj.shm_req.input_len <= req_obj.cur_kv_len
            if (
                prefill_finished
                and req_obj.pd_defer_token_publication
                and not req_obj.infer_aborted
                and req_obj.sampling_param.pd_decode_node is None
            ):
                if self._pd_bind_ready(req_obj):
                    self._consume_pd_bind(req_obj)
                continue
            if prefill_finished or req_obj.infer_aborted or req_obj.wait_pause:
                # Source pages must stay resident until each submitted task has retired.
                if req_obj.pd_task_num != req_obj.pd_task_failed_num + req_obj.pd_task_success_num:
                    continue
                if prefill_finished and req_obj.pd_defer_token_publication:
                    if req_obj.infer_aborted:
                        req_obj.finish_status.set_status(FinishStatus.FINISHED_ABORTED)
                    elif req_obj.pd_task_failed_num:
                        req_obj.finish_status.set_status(FinishStatus.FINISHED_ERROR)
                    if self.is_master_in_dp:
                        InferReqUpdatePack(req_obj, req_obj.cur_output_len).publish_output()
                    req_obj.pd_defer_token_publication = False
                if self.is_master_in_dp and prefill_finished:
                    req_obj.shm_req.pd_delivery_kv_bytes = -1
            elif stage_blocks(req_obj):
                continue
            ans_list.append(req_obj)
        return ans_list

    def _notify_pd_allocation_ready(self, req_obj: InferReq):
        if self.is_master_in_dp and not req_obj.pd_allocation_ready_sent:
            shm = req_obj.shm_req
            probe.mark(req_obj.req_id, "allocation_ready")
            usage = None
            if shm.sample_params.pd_decode_allocation_policy == PDDecodeAllocationPolicy.LAST_CHUNK:
                # Cache hits are fixed before the last chunk. Match the HTTP usage
                # breakdown without changing the prompt-ids wire format.
                mm = req_obj.multimodal_params or {}
                usage = (
                    shm.prompt_cache_len + shm.cpu_prompt_cache_len + shm.disk_prompt_cache_len,
                    shm.input_len,
                    sum(img.get("token_num") or 0 for img in mm.get("images", ())),
                    sum(audio.get("token_num") or 0 for audio in mm.get("audios", ())),
                )
            self.info_queue.put(
                PDAllocationReady(
                    req_obj.req_id,
                    req_obj.sampling_param.pd_master_node_id,
                    time.monotonic() + shm.sample_params.pd_ready_timeout_seconds,
                    first_token_usage=usage,
                )
            )
            req_obj.pd_allocation_ready_sent = True

    def _before_pd_prefill(self, prefill_reqs: List[InferReq]):
        for req in prefill_reqs:
            if req.shm_req.sample_params.pd_decode_allocation_policy == PDDecodeAllocationPolicy.LAST_CHUNK:
                if req.get_chuncked_input_token_len() == req.shm_req.input_len:
                    self._notify_pd_allocation_ready(req)

    def _pd_bind_ready(self, req_obj: InferReq) -> bool:
        if self.pd_bind_snapshot is not None:
            return bool(self.pd_bind_snapshot[req_obj.shm_index])
        return req_obj.shm_req.sample_params.pd_kv_trans_params.data_len > 0

    def _consume_pd_bind(self, req):
        with self.shm_req_manager.get_req_lock_by_index(req.shm_index):
            payload = req.shm_req.sample_params.pd_kv_trans_params.get()
        info = pickle.loads(payload)
        if info.request_id == req.req_id and info.pd_master_node_id == req.sampling_param.pd_master_node_id:
            self._bind_pd_decode_node(req, info)
            probe.mark(req.req_id, "bind_used")

    def _bind_pd_decode_node(self, req_obj: InferReq, info: PDDecodeNodeInfo):
        if req_obj.sampling_param.pd_decode_node is not None or req_obj.infer_aborted:
            return
        assert req_obj.pd_defer_token_publication and req_obj.cur_kv_len == req_obj.shm_req.input_len
        assert 0 <= info.ready_kv_len < req_obj.cur_kv_len
        req_obj.sampling_param.pd_decode_node = info
        req_obj.pd_trans_kv_start_index = info.ready_kv_len

        end = req_obj.shm_req.input_len
        token = int(req_obj.shm_req.shm_prompt_ids.arr[end])
        logprob = float(req_obj.shm_req.shm_logprobs.arr["logprob"][end])
        self._submit_ready_pages(req_obj, token, logprob, 1)

    def _prefill_chuncked_handle_func(
        self, req_obj: InferReq, next_token_id: int, next_token_prob: float, output_len: int
    ):
        """
        在每一步chuncked prefill 后，尝试生成chuncked 传输任务，发个 kv_move_manager 进行处理。
        """

        assert req_obj.cur_kv_len <= req_obj.shm_req.input_len
        probe.mark(req_obj.req_id, "chunk_end", req_obj.cur_kv_len)
        input_len = req_obj.shm_req.input_len
        page_size = self.args.pd_kv_page_size
        assert page_size % self.args.page_size == 0, "pd_kv_page_size must be divisible by page_size"
        prefill_finished = req_obj.cur_kv_len == input_len
        policy = req_obj.shm_req.sample_params.pd_decode_allocation_policy
        if policy != PDDecodeAllocationPolicy.EARLY:
            req_obj.pd_resume_processed_tokens = None if prefill_finished else self.processed_prefill_tokens
            if prefill_finished:
                req_obj.pd_defer_token_publication = True
                if policy == PDDecodeAllocationPolicy.PREFILL_COMPLETE:
                    self._notify_pd_allocation_ready(req_obj)
            return
        self._submit_ready_pages(req_obj, next_token_id, next_token_prob, output_len)

    def _submit_ready_pages(self, req_obj, next_token_id, next_token_prob, output_len):
        input_len = req_obj.shm_req.input_len
        page_size = self.args.pd_kv_page_size
        prefill_finished = req_obj.cur_kv_len == input_len
        start_index = req_obj.pd_trans_kv_start_index
        end_index = req_obj.cur_kv_len
        if not prefill_finished:
            end_index = start_index + (end_index - start_index) // page_size * page_size
        if start_index >= end_index:
            return

        # Keep the copied indices in their native dtype through the local IPC queues.
        mem_indexes = (
            self.model.req_manager.req_to_token_indexs[req_obj.req_idx, start_index:end_index].detach().cpu().numpy()
        )
        trans_task_list: List[PDChunckedTransTask] = []
        for page_start in range(start_index, end_index, page_size):
            page_end = min(page_start + page_size, end_index)
            trans_task_list.append(
                self._create_pd_trans_task(
                    req_obj=req_obj,
                    mem_indexes=mem_indexes[page_start - start_index : page_end - start_index],
                    kv_start_index=page_start,
                    kv_end_index=page_end,
                )
            )
            req_obj.pd_trans_kv_start_index = page_end

        if prefill_finished and output_len == 1:
            if g_infer_context.is_hybrid_att_model:
                # 混合注意力模型除 KV 外，还需传输 prefill 完成时的请求运行态 buffer（如 linear attention 的 conv/SSM 状态）。
                trans_task_list.append(
                    self._create_pd_trans_task(
                        req_obj=req_obj,
                        mem_indexes=[],
                        kv_start_index=input_len,
                        kv_end_index=input_len,
                        page_kind="att_state",
                    )
                )
            trans_task_list[-1].first_gen_token_id = next_token_id
            trans_task_list[-1].first_gen_token_logprob = next_token_prob

        if self.is_master_in_dp:
            for trans_task in trans_task_list:
                self.info_queue.put(trans_task)
        if req_obj.shm_req.sample_params.pd_decode_allocation_policy == PDDecodeAllocationPolicy.EARLY:
            req_obj.pd_resume_processed_tokens = None if prefill_finished else self.processed_prefill_tokens
        return

    def _create_pd_trans_task(
        self,
        req_obj: InferReq,
        mem_indexes: Union[List[int], ndarray],
        kv_start_index: int,
        kv_end_index: int,
        page_kind: str = "kv",
    ) -> PDChunckedTransTask:
        # 确定传输设备
        if req_obj.pd_trans_device_id == -1:
            if not hasattr(self, "pd_iter_device_id"):
                self.pd_iter_device_id = 0
            req_obj.pd_trans_device_id = self.pd_iter_device_id
            self.pd_iter_device_id = (self.pd_iter_device_id + 1) % self.node_world_size

        pd_decode_node_info = req_obj.sampling_param.pd_decode_node
        if page_kind == "kv":
            req_idx = None
        elif page_kind == "att_state":
            req_idx = req_obj.req_idx
        else:
            raise ValueError(f"unknown PD trans page kind {page_kind}")
        trans_task = PDChunckedTransTask(
            request_id=req_obj.req_id,
            start_kv_index=kv_start_index,
            end_kv_index=kv_end_index,
            time_out_secs=182,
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
            page_kind=page_kind,
            req_idx=req_idx,
        )
        if page_kind == "att_state" and self.is_deepseek_v4:
            if req_obj.tail_small_page_buffer_id is not None:
                trans_task.checkpoint_buffer_id = req_obj.tail_small_page_buffer_id
                trans_task.checkpoint_page_kind = "small"
            elif req_obj.hybrid_cache_len in req_obj.hybrid_len_to_big_page_id:
                trans_task.checkpoint_buffer_id = req_obj.hybrid_len_to_big_page_id[req_obj.hybrid_cache_len]
                trans_task.checkpoint_page_kind = "big"
            elif req_obj.shared_kv_node is not None and (
                req_obj.shared_kv_node.node_prefix_total_len == req_obj.hybrid_cache_len
            ):
                node = req_obj.shared_kv_node
                trans_task.checkpoint_page_kind = "big" if node.is_big_page_node() else "small"
                trans_task.checkpoint_buffer_id = (
                    node.big_page_buffer_idx if node.is_big_page_node() else node.small_page_buffer_idx
                )
            if trans_task.checkpoint_buffer_id is not None:
                trans_task.checkpoint_len = req_obj.hybrid_cache_len
        req_obj.pd_task_num += 1
        return trans_task
