import os
import time
import numpy as np
import torch.multiprocessing as mp
from lightllm.server.pd_io_struct import (
    PDAbortReq,
    PDChunckedTransTask,
    PDChunckedTransTaskGroup,
    get_pd_transfer_timeout_secs,
)
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.mode_backend.chunked_prefill.impl import ChunkedPrefillBackend
from typing import List, Tuple
from lightllm.server.router.model_infer.infer_batch import g_infer_context, InferReq
from lightllm.server.core.objs import FinishStatus
from lightllm.server.core.objs.req import should_skip_decode_hybrid_prefix_cache
from lightllm.utils.dist_utils import get_global_rank
from lightllm.utils.log_utils import init_logger
from lightllm.utils.device_utils import kv_trans_use_p2p
from lightllm.utils.profiler import PDDecodeHandoffTimeLog
from ..helper import get_pd_kv_wait_timeout_secs

logger = init_logger(__name__)


class PDDecodeNode(ChunkedPrefillBackend):
    def __init__(self, info_queue: mp.Queue) -> None:
        super().__init__()
        self.info_queue: mp.Queue = info_queue
        self.classed_req_strict_prefill = False

    def init_custom(self):
        assert kv_trans_use_p2p()
        # Validate PD KV timeout env configuration at startup rather than mid-request.
        self._pd_kv_wait_timeout_secs = get_pd_kv_wait_timeout_secs(is_prefill=False)

        if int(os.getenv("LIGHTLLM_D_DECODE_TIMELOG_EVERY", "0")) > 0:
            self.pd_decode_handoff_timelog = PDDecodeHandoffTimeLog(rank=get_global_rank())
        # TODO 如何支持不支持 P2P的场景
        return

    def _init_reqs(self, reqs: List[Tuple]):
        """
        替换请求初始化操作，替换为 Decode 节点独有的一些特殊初始化流程
        """
        if self.dp_size_in_node != 1:
            dp_rank_in_node = self.dp_rank_in_node
            reqs = [req for req in reqs if req[3] == dp_rank_in_node]

        init_prefix_cache = not should_skip_decode_hybrid_prefix_cache(
            self.args,
            g_infer_context.is_hybrid_att_model,
        )
        uninit_reqs = g_infer_context.add_reqs(reqs, init_prefix_cache=init_prefix_cache)
        # 匹配radix cache，并更新一些资源的管理。
        req_ids = [e[0] for e in reqs]
        if self.args.enable_cpu_cache:
            # 先完成 CPU 前缀恢复，再续接原有 PD 初始化；miss / 跳过加载也会立即回调。
            for req_obj in uninit_reqs:
                req_obj.cpu_cache_load_finished_callback = self._init_pd_receive_tasks
            self._load_cpu_cache_to_reqs(req_ids)
        else:
            for req_obj in uninit_reqs:
                self._init_pd_receive_tasks(req_obj)

        return req_ids

    def _init_pd_receive_tasks(self, req_obj: InferReq):
        """前缀恢复完成后，为该请求建立 PD 接收任务，包括完全命中时的握手。"""
        # 异步加载期间请求可能已被取消或结束，不再提交接收任务。
        if req_obj.infer_aborted or req_obj.filter_mark:
            return
        if req_obj.finish_status.is_finished():
            return

        prefill_first = req_obj.sampling_param.shm_param.pd_prefill_first
        needs_receive = prefill_first or req_obj.cur_kv_len < req_obj.shm_req.input_len - 1
        # H2D 可能跨调度轮次。提交前重新检查容量，不能依赖入队时的预算。
        if needs_receive and req_obj.kv_cache_alloc_need(req_obj.shm_req.input_len) > (
            g_infer_context.get_can_alloc_token_num()
        ):
            req_obj.finished_by_pd_decode_capacity = True
            req_obj.filter_mark = True
            logger.info(f"force early finish for PD decode req_id={req_obj.req_id} before KV receive: capacity")
            return

        handoff_tl = getattr(self, "pd_decode_handoff_timelog", None)
        t_alloc = time.perf_counter() if handoff_tl is not None else 0.0
        if prefill_first:
            self._pf_decode_node_gen_trans_tasks(req_obj=req_obj)
        else:
            self._normal_decode_node_gen_trans_tasks(req_obj=req_obj)
        if handoff_tl is not None:
            now = time.perf_counter()
            alloc_ms = (now - t_alloc) * 1000.0
            handoff_tl.record_kv_alloc(alloc_ms)
            req_obj._pd_kv_alloc_ms = alloc_ms
            req_obj._pd_kv_enqueue_ts = now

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
            # D 节点的请求未结束时会反复进入该过滤逻辑，最多发送 6 次
            # PDAbortReq，既提高 abort 消息被传输层处理的概率，也避免持续重复发送。
            pd_abort_req_send_count = getattr(req_obj, "pd_abort_req_send_count", 0)
            if (
                self.is_master_in_dp
                and req_obj.infer_aborted
                and req_obj.pd_task_num != 0
                and pd_abort_req_send_count < 6
            ):
                self.info_queue.put(PDAbortReq(request_id=req_obj.req_id, device_id=req_obj.pd_trans_device_id))
                req_obj.pd_abort_req_send_count = pd_abort_req_send_count + 1

            if req_obj.pd_task_num != (req_obj.pd_task_failed_num + req_obj.pd_task_success_num):
                continue

            handoff_tl = getattr(self, "pd_decode_handoff_timelog", None)
            if handoff_tl is not None:
                enqueue_ts = getattr(req_obj, "_pd_kv_enqueue_ts", None)
                if enqueue_ts is not None:
                    now = time.perf_counter()
                    nixl_ms = (now - enqueue_ts) * 1000.0
                    handoff_tl.record_nixl_trans(nixl_ms)
                    req_obj._pd_nixl_trans_ms = nixl_ms
                    req_obj._pd_kv_enqueue_ts = None
                    if req_obj.pd_task_failed_num == 0:
                        req_obj._pd_kv_ready_ts = now

            if req_obj.pd_task_failed_num > 0:
                # KV 传输失败：强制补 finish token 并结束。
                # abort 优先标 ABORTED；纯传输错误标 ERROR（不再误用 STOP）。
                if not req_obj.finish_status.is_finished():
                    finish_status = (
                        FinishStatus.FINISHED_ABORTED if req_obj.infer_aborted else FinishStatus.FINISHED_ERROR
                    )
                    req_obj.finish_status.set_status(finish_status)
                    if self.is_master_in_dp:
                        # 内部统一在已有输出末尾追加 EOS 作为 finish token。
                        req_obj.shm_req.mark_simulated_finished(
                            finish_status,
                            output_len=req_obj.cur_output_len,
                        )
                        logger.error(
                            f"req_id: {req_obj.req_id} forced to finished "
                            f"(reason={req_obj.finish_status.get_finish_reason()}), kv transfer error"
                        )

                # 只有原共享前缀仍是可信 KV，失败尾部不能参与缓存插入。
                # 保留 hold_kv_len 和索引状态，后续统一释放流程会回收全部持有的尾页。
                old_prefix_len = 0 if req_obj.shared_kv_node is None else req_obj.shared_kv_node.node_prefix_total_len
                req_obj.cur_kv_len = old_prefix_len
                if self.is_master_in_dp:
                    req_obj.shm_req.shm_cur_kv_len = req_obj.cur_kv_len

            ans_list.append(req_obj)
        return ans_list

    def _normal_decode_node_gen_trans_tasks(self, req_obj: InferReq):
        """
        decode node 生成所有的传输任务对象。
        """
        group = PDChunckedTransTaskGroup()
        input_len = req_obj.shm_req.input_len
        # 当 decode 节点不能匹配足够的kv的时候，才进行真实的 kv 传输。
        if input_len - req_obj.cur_kv_len > 1:
            trans_page_size = self.args.pd_kv_page_size
            assert trans_page_size % self.args.page_size == 0, "pd_kv_page_size must be divisible by page_size"
            req_obj.pd_trans_kv_start_index = req_obj.cur_kv_len
            assert req_obj.hold_kv_len == req_obj.cur_kv_len
            need_mem_size = req_obj.kv_cache_alloc_need(input_len)
            mem_indexes = req_obj.alloc_kv_mem(need_mem_size)
            assert mem_indexes is not None
            # 传输只覆盖真实 KV；最后一个模型页面中尚未使用的部分继续留在请求索引里。
            # 各传输页共享本请求的快照，异步队列无需持有分配器的整块 pinned 内存。
            mem_indexes = mem_indexes.numpy()[: input_len - req_obj.cur_kv_len].copy()

            while req_obj.pd_trans_kv_start_index < input_len:
                cur_page_size = min(trans_page_size, input_len - req_obj.pd_trans_kv_start_index)
                # 生成页面传输任务， 放入kv move manager 的处理队列中
                start_index = req_obj.pd_trans_kv_start_index
                end_index = req_obj.pd_trans_kv_start_index + cur_page_size
                page_mem_indexes = mem_indexes[start_index - req_obj.cur_kv_len : end_index - req_obj.cur_kv_len]
                self._create_pd_trans_task(
                    req_obj=req_obj,
                    mem_indexes=page_mem_indexes,
                    kv_start_index=start_index,
                    kv_end_index=end_index,
                    group=group,
                )
                # update
                req_obj.pd_trans_kv_start_index += cur_page_size

            req_obj.cur_kv_len += len(mem_indexes)
            assert req_obj.cur_kv_len == input_len

            # 混合注意力模型还需接收请求运行态 buffer（如 linear attention 的 conv/SSM 状态）。
            # 通过本地 req_idx 定位运行态 buffer 的恢复位置。
            if g_infer_context.is_hybrid_att_model:
                self._create_pd_trans_task(
                    req_obj=req_obj,
                    mem_indexes=np.empty(shape=0, dtype=np.int32),
                    kv_start_index=input_len,
                    kv_end_index=input_len,
                    group=group,
                    page_kind="att_state",
                )
        else:
            assert req_obj.cur_kv_len == input_len - 1

        if not group.task_list:
            # 没有实际传输页时，仍要放一个 0 长度的 trans task。
            # 传输进程收到任务后，才会经 pd_report 向 pd master 上报 upkv_status。
            # 缺了这个任务，握手不会发出，推理流程走不完。
            self._create_pd_trans_task(
                req_obj=req_obj,
                mem_indexes=np.empty(shape=0, dtype=np.int32),
                kv_start_index=req_obj.cur_kv_len,
                kv_end_index=req_obj.cur_kv_len,
                group=group,
            )

        if self.is_master_in_dp:
            self.info_queue.put(group)
        return

    def _pf_decode_node_gen_trans_tasks(self, req_obj: InferReq) -> None:
        """PD 分离的 Prefill 先推理模式里，decode 为未命中区间建真实传输页。

        老路径在缺口只剩一个 token 时改走 0 长度任务。这里始终把 `[ready_kv_len, input_len)` 建成页，
        满匹配也包含最后一个 token。
        """
        from ..helper import iter_kv_spans

        input_len = req_obj.shm_req.input_len
        ready_kv_len = req_obj.cur_kv_len
        assert input_len - ready_kv_len >= 1, (
            f"prefill-first decode expect at least one token to receive, "
            f"request_id={req_obj.req_id} ready_kv_len={ready_kv_len} input_len={input_len}"
        )

        page_size = self.args.pd_kv_page_size
        assert page_size % self.args.page_size == 0, "pd_kv_page_size must be divisible by page_size"

        req_obj.pd_trans_kv_start_index = ready_kv_len
        assert req_obj.hold_kv_len == req_obj.cur_kv_len, (
            f"prefill-first decode hold_kv_len {req_obj.hold_kv_len} != cur_kv_len {req_obj.cur_kv_len}, "
            f"request_id={req_obj.req_id}"
        )
        need_mem_size = req_obj.kv_cache_alloc_need(input_len)
        mem_indexes = req_obj.alloc_kv_mem(need_mem_size)
        assert mem_indexes is not None, f"prefill-first decode failed to allocate kv, request_id={req_obj.req_id}"
        mem_indexes = mem_indexes.numpy()[: input_len - ready_kv_len].copy()

        group = PDChunckedTransTaskGroup()
        for span_start, span_end in iter_kv_spans(start=ready_kv_len, end=input_len, page_size=page_size):
            page_mem_indexes = mem_indexes[span_start - ready_kv_len : span_end - ready_kv_len]
            self._create_pd_trans_task(
                req_obj=req_obj,
                mem_indexes=page_mem_indexes,
                kv_start_index=span_start,
                kv_end_index=span_end,
                group=group,
            )

        req_obj.cur_kv_len += len(mem_indexes)
        assert req_obj.cur_kv_len == input_len, (
            f"prefill-first decode kv len {req_obj.cur_kv_len} != input_len {input_len}, "
            f"request_id={req_obj.req_id}"
        )

        if g_infer_context.is_hybrid_att_model:
            self._create_pd_trans_task(
                req_obj=req_obj,
                mem_indexes=np.empty(shape=0, dtype=np.int32),
                kv_start_index=input_len,
                kv_end_index=input_len,
                group=group,
                page_kind="att_state",
            )

        if self.is_master_in_dp:
            self.info_queue.put(group)
        return

    def _create_pd_trans_task(
        self,
        req_obj: InferReq,
        mem_indexes: np.ndarray,
        kv_start_index: int,
        kv_end_index: int,
        group: PDChunckedTransTaskGroup,
        page_kind: str = "kv",
    ):
        # 确定传输设备
        if req_obj.pd_trans_device_id == -1:
            dp_world_size = getattr(self, "dp_world_size", self.node_world_size)
            group_base = (self.dp_rank_in_node * dp_world_size) % self.node_world_size
            local_only = os.getenv("LIGHTLLM_PD_DECODE_LOCAL_TRANS_DEVICE", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            if local_only and 0 < dp_world_size < self.node_world_size:
                if not hasattr(self, "pd_iter_local_offset"):
                    self.pd_iter_local_offset = 0
                req_obj.pd_trans_device_id = (group_base + self.pd_iter_local_offset) % self.node_world_size
                self.pd_iter_local_offset = (self.pd_iter_local_offset + 1) % dp_world_size
            else:
                if not hasattr(self, "pd_iter_device_id"):
                    # Offset initial cursor by local DP rank so all DP ranks do not lockstep onto GPU 0.
                    self.pd_iter_device_id = group_base
                req_obj.pd_trans_device_id = self.pd_iter_device_id
                # only self.is_master_in_dp will be used.
                self.pd_iter_device_id = (self.pd_iter_device_id + 1) % self.node_world_size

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
            time_out_secs=get_pd_kv_wait_timeout_secs(is_prefill=False),
            pd_master_node_id=req_obj.sampling_param.pd_master_node_id,
            prefill_dp_index=None,
            decode_dp_index=self.dp_rank_in_node,
            src_device_id=None,
            dst_device_id=req_obj.pd_trans_device_id,
            mem_indexes=mem_indexes,
            prefill_agent_name=None,
            prefill_agent_metadata=None,
            prefill_num_pages=None,
            prefill_page_reg_desc=None,
            decode_agent_name=None,
            decode_agent_metadata=None,
            decode_num_pages=None,
            decode_page_reg_desc=None,
            first_gen_token_id=None,
            first_gen_token_logprob=None,
            transfer_time_out_secs=get_pd_transfer_timeout_secs(is_prefill=False),
            page_kind=page_kind,
            req_idx=req_idx,
        )
        group.task_list.append(trans_task)
        req_obj.pd_task_num += 1
        return
