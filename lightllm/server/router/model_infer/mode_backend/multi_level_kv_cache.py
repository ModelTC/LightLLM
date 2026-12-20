from lightllm.server import ttft_probe as probe
import threading
import torch.distributed as dist
import torch
import dataclasses
import bisect
from functools import lru_cache
from typing import Optional, List, Deque
from collections import deque
from lightllm.server.multi_level_kv_cache import CacheTier
from lightllm.utils.config_utils import is_hybrid_att_model
from lightllm.utils.envs_utils import get_env_start_args, get_dsv4_cpu_cache_max_pages_per_task
from ..infer_batch import InferReq
from lightllm.utils.dist_utils import create_new_group_for_current_dp
from lightllm.common.basemodel.triton_kernel.kv_cache_offload import offload_gpu_kv_to_cpu, load_cpu_kv_to_gpu
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.utils.log_utils import init_logger
from lightllm.utils.multimodal_chunk_utils import clamp_mm_cache_len

logger = init_logger(__name__)


class MultiLevelKvCacheModule(object):
    def __init__(self, backend):
        self.args = get_env_start_args()
        assert self.args.cpu_cache_token_page_size % self.args.page_size == 0
        from .base_backend import ModeBackend

        self.backend: ModeBackend = backend
        self.gloo_group = create_new_group_for_current_dp("gloo")
        self.filter_group = create_new_group_for_current_dp("gloo")
        self.init_sync_group = create_new_group_for_current_dp("nccl")
        dist.barrier(group=self.init_sync_group)
        self.offload_sync_group = create_new_group_for_current_dp("nccl")
        dist.barrier(group=self.offload_sync_group)
        self.offload_sync_tensor = torch.empty((1,), dtype=torch.int32, device="cuda")

        self.page_index_buffer = torch.empty((1024 * 1024 * 4,), dtype=torch.int32, device="cuda")
        self.page_ready_buffer = torch.empty((1024 * 1024 * 4,), dtype=torch.bool, device="cuda")

        self.cpu_cache_handle_queue: Deque[TransTask] = deque()
        self.cpu_cache_client = backend.cpu_cache_client
        self.cpu_cache_client.wait_registration()
        if backend.is_deepseek_v4:
            self.dsv4_sessions = {}
            self.dsv4_store_tasks = deque()
            self.dsv4_staging_slots = [Dsv4StagingSlot(), Dsv4StagingSlot()]
            self.dsv4_max_pages_per_task = get_dsv4_cpu_cache_max_pages_per_task()
            assert self.dsv4_max_pages_per_task > 0

    @lru_cache()
    def need_sync_compute_stream(self) -> bool:
        """
        fa3 在 offload 和 load kv cache 的时候，需要等待计算流完成，否则可能会概率崩溃。
        """

        model = self.backend.model
        att_backends = [
            model.prefill_att_backend,
            model.decode_att_backend,
            model.prefill_att_backend1,
            model.decode_att_backend1,
        ]
        for att_backend in att_backends:
            if att_backend is not None and "fa3" in att_backend.__class__.__name__.lower():
                logger.info("MultiLevelKvCacheModule: need sync compute stream for fa3 backend.")
                return True
        logger.info("MultiLevelKvCacheModule: no need sync compute stream.")
        return False

    def _match_dsv4_cpu_tail(self, req, full_end, next_end, idle_tokens):
        # A longer turn can extend a previous turn whose final CPU page was partial.
        # Search only within the first missing page, with a restorable checkpoint at every hit.
        granularity = self.args.linear_att_hash_page_size
        if (
            self.args.disable_linear_att_small_page_cpu_cache
            or req.mm_input_spans
            or req.sampling_param.disable_prompt_cache
            or full_end % self.args.cpu_cache_token_page_size
            or granularity < 128
            or granularity % self.args.page_size
        ):
            return None
        last = min(next_end - 1, req.shm_req.input_len - 1, req.cur_kv_len + idle_tokens) // granularity
        first = max(full_end // granularity + 1, (req.cur_kv_len + 128 + granularity - 1) // granularity)
        if last < first:
            return None
        keys = req.shm_req.hybrid_token_hash_list.get_range(first - 1, last)
        self.cpu_cache_client.lock.acquire_sleep1ms()
        try:
            for offset in reversed(range(len(keys))):
                page, _ = self.cpu_cache_client.query_one_page(keys[offset])
                if page is not None:
                    return (first + offset) * granularity, page
        finally:
            self.cpu_cache_client.lock.release()
        return None

    def load_cpu_cache_to_reqs(self, reqs: List[InferReq]):
        idle_token_num = g_infer_context.get_can_alloc_token_num()
        all_page_list = []
        is_master_in_dp = self.backend.is_master_in_dp
        for req in reqs:
            page_list = req.shm_req.cpu_cache_match_page_indexes.get_all()
            if self.backend.is_deepseek_v4 and is_master_in_dp:
                self.dsv4_sessions[req.req_id] = Dsv4CpuCacheSession(
                    request_id=req.req_id,
                    next_page_index=len(page_list),
                    leased_pages=list(page_list),
                    token_num=(req.shm_req.token_hash_page_len_list.get_all()[len(page_list) - 1] if page_list else 0),
                    disk_offload_enable=self.args.enable_disk_cache,
                )
            # 需要返回 prompt logprobs 的请求不应加载 cpu cache：
            # 命中后会复用缓存 kv、跳过推理，拿不到对应 logprobs。
            # match 侧通常已跳过；这里仍要 deref 已 match 的 page，避免引用泄漏。
            if req.sampling_param.shm_param.prompt_logprobs >= 0:
                if is_master_in_dp:
                    req.shm_req.cpu_prompt_cache_len = 0
                all_page_list.extend(page_list)
                continue

            page_len_list = req.shm_req.token_hash_page_len_list.get_all()
            assert len(page_list) <= len(page_len_list)

            matched_page_num = len(page_list)
            original_match_tokens = page_len_list[matched_page_num - 1] if matched_page_num else 0
            # CPU 和 disk 命中统一在恢复前裁剪；图片内部的 KV 可以保留，但不能作为恢复终点。
            while matched_page_num:
                match_tokens = page_len_list[matched_page_num - 1]
                cache_len = clamp_mm_cache_len(match_tokens, req.mm_input_spans)
                if cache_len == match_tokens:
                    break
                matched_page_num = bisect.bisect_right(page_len_list, cache_len, hi=matched_page_num)
            match_tokens = page_len_list[matched_page_num - 1] if matched_page_num else 0

            # 更新命中的 cpu kv cache 长度, 减去radix cache和disk cache的部分.
            if is_master_in_dp:
                req.shm_req.disk_prompt_cache_len = max(
                    0, req.shm_req.disk_prompt_cache_len - (original_match_tokens - match_tokens)
                )

            if (
                matched_page_num < len(page_len_list)
                and matched_page_num == len(page_list)
                and self.backend.is_deepseek_v4
                and self.backend.dp_world_size == 1
                and self.args.run_mode == "prefill"
                and req.shm_req.input_len >= 256
            ):
                tail = self._match_dsv4_cpu_tail(req, match_tokens, page_len_list[matched_page_num], idle_token_num)
                if tail is not None:
                    match_tokens, page = tail
                    # Only the load uses this partial page. The canonical store chain must still
                    # write the complete page at this index when the extended turn reaches its end.
                    self.dsv4_sessions[req.req_id].extra_load_page = page
                    page_list = [*page_list, page]
                    page_len_list = [*page_len_list[:matched_page_num], match_tokens]
                    matched_page_num += 1

            if is_master_in_dp:
                req.shm_req.cpu_prompt_cache_len = max(
                    0, match_tokens - req.cur_kv_len - req.shm_req.disk_prompt_cache_len
                )

            need_token_num = match_tokens - req.cur_kv_len
            # 多匹配了一定数量的token同时请求长度大于一定的长度，才进行复制操作，不然操作效率不高，代价过高
            if need_token_num >= 128 and req.shm_req.input_len >= 256:
                assert req.cur_kv_len % self.args.page_size == 0
                assert match_tokens % self.args.page_size == 0
                assert need_token_num % self.args.page_size == 0
                assert req.hold_kv_len == req.cur_kv_len
                if need_token_num <= idle_token_num:
                    # 计算需要加载的页面（只加载未匹配的部分）
                    ready_page_num = bisect.bisect_right(page_len_list, req.cur_kv_len)
                    assert ready_page_num <= matched_page_num
                    need_pages = page_list[ready_page_num:matched_page_num]

                    self.backend._alloc_req_kv_mem(req, need_token_num)

                    if self.need_sync_compute_stream():
                        # TODO fa3 现在必须使用同步模式, 未来需要移除
                        torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())
                        # g_infer_context.get_overlap_stream().synchronize()

                    mem_manager = self.backend.model.mem_manager
                    req_manager = self.backend.model.req_manager

                    page_indexes_cuda = torch.tensor(need_pages, dtype=torch.int32, device="cpu").cuda(
                        non_blocking=True
                    )
                    # Include the GPU-resident beginning of the first page to restore its checkpoint.
                    page_start = page_len_list[ready_page_num - 1] if ready_page_num else 0
                    mem_indexes_cuda = req_manager.req_to_token_indexs[req.req_idx, page_start:match_tokens]

                    # 更新 req 状态。
                    idle_token_num -= need_token_num
                    req.cur_kv_len = req.cur_kv_len + need_token_num

                    probe.mark(req.req_id, "h2d_start")
                    timed = self.backend.is_deepseek_v4 and is_master_in_dp and probe.sampled(req.req_id)
                    if timed:
                        load_start = probe.gpu_stamp()
                    checkpoint_leases = mem_manager.operator.load_cpu_cache_to_gpu(
                        mem_indexes=mem_indexes_cuda,
                        page_indexes=page_indexes_cuda,
                        cpu_cache_client=self.cpu_cache_client,
                        req=req,
                    )
                    if self.backend.is_deepseek_v4:
                        if timed:
                            load_event = probe.gpu_stamp()
                            req._ttft_load = (load_start, load_event)
                        else:
                            load_event = torch.cuda.Event()
                            load_event.record()
                        for pool, page_ids in checkpoint_leases:
                            pool.retain_state_cache_until_event(page_ids, load_event)
                        if is_master_in_dp:
                            self.dsv4_sessions[req.req_id].load_event = load_event
                            probe.mark(req.req_id, "h2d_submit", need_token_num)

                if not self.backend.is_deepseek_v4:
                    torch.cuda.current_stream().synchronize()

                if self.backend.is_master_in_dp:
                    req.shm_req.shm_cur_kv_len = req.cur_kv_len

            all_page_list.extend(page_list)

        # Synchronize the TP ranks before the master can release shared CPU pages.
        if self.backend.dp_world_size > 1:
            dist.barrier(group=self.init_sync_group)

        if self.backend.is_master_in_dp and not self.backend.is_deepseek_v4:
            self.cpu_cache_client.lock.acquire_sleep1ms()
            self.cpu_cache_client.deref_pages(page_list=all_page_list)
            self.cpu_cache_client.lock.release()
        return

    def _poll_dsv4_store_tasks(self, wait_for_one=False):
        if wait_for_one:
            self.dsv4_store_tasks[0].store_event.synchronize()
        while self.dsv4_store_tasks and self.dsv4_store_tasks[0].store_event.query():
            task = self.dsv4_store_tasks.popleft()
            self.cpu_cache_client.lock.acquire_sleep1ms()
            try:
                self.cpu_cache_client.update_pages_status_to_ready(page_list=task.owner_pages, deref=False)
            finally:
                self.cpu_cache_client.lock.release()
            task.slot.in_use = False
            for session in task.sessions:
                session.pending_tasks -= 1

        for req_id, session in list(self.dsv4_sessions.items()):
            if session.extra_load_page is not None:
                if session.load_event is None or not session.load_event.query():
                    continue
                self.cpu_cache_client.lock.acquire_sleep1ms()
                try:
                    self.cpu_cache_client.deref_pages([session.extra_load_page])
                    session.extra_load_page = None
                finally:
                    self.cpu_cache_client.lock.release()
            if not session.closing or session.pending_tasks:
                continue
            if session.load_event is not None and not session.load_event.query():
                continue
            self.cpu_cache_client.lock.acquire_sleep1ms()
            try:
                if session.disk_offload_enable and session.leased_pages:
                    # Disk groups must be a complete root-to-tail hash chain. A
                    # page owned by another in-flight store may not be ready yet.
                    if not self.cpu_cache_client.check_allpages_ready(session.leased_pages):
                        continue
                    self.cpu_cache_client.update_pages_status_to_ready(
                        session.leased_pages,
                        deref=True,
                        disk_offload_enable=True,
                        token_num_in_page_list=session.token_num,
                    )
                else:
                    self.cpu_cache_client.deref_pages(list(reversed(session.leased_pages)))
            finally:
                self.cpu_cache_client.lock.release()
            del self.dsv4_sessions[req_id]

    def store_completed_prefill_pages(self, reqs, producer_stream):
        """Snapshot completed V4 pages while request KV/checkpoints are still owned."""
        mem_manager = self.backend.model.mem_manager
        req_manager = self.backend.model.req_manager
        page_tokens = self.args.cpu_cache_token_page_size
        store_pages = []
        closing_sessions = {}
        pending = []
        for req in reqs:
            session = self.dsv4_sessions.get(req.req_id)
            if session is None or session.closing:
                continue
            if req.shm_req.group_req_id != req.shm_req.request_id:
                session.closing = True
                continue
            page_lens = req.shm_req.token_hash_page_len_list.get_all()
            target = bisect.bisect_right(page_lens, req.cur_kv_len)
            target = self._handle_hybrid_att_last_page(req, target, page_lens)
            start = session.next_page_index
            if target <= start:
                # A complete CPU hit still owns match references until its load event completes.
                if start == len(page_lens):
                    closing_sessions[session.request_id] = session
                continue
            hashes = req.shm_req.token_hash_list
            pending.append((req, session, page_lens, hashes.get_range(start, target), hashes.size))

        allocations = []
        if pending:
            self.cpu_cache_client.lock.acquire_sleep1ms()
            try:
                for _, _, _, hash_keys, _ in pending:
                    allocations.append(
                        self.cpu_cache_client.allocate_pages(
                            hash_keys, disk_offload_enable=False, return_ownership=True
                        )
                    )
            finally:
                self.cpu_cache_client.lock.release()

        # The acquired CPU page references keep the pages live while we build local copy descriptors.
        for (req, session, page_lens, _, hash_count), (pages, owners) in zip(pending, allocations):
            shared_ids = ()
            shared_node = req.shared_kv_node
            if shared_node is not None and page_lens[session.next_page_index] <= shared_node.node_prefix_total_len:
                shared_ids = g_infer_context.radix_cache.get_big_page_ids_by_node(shared_node)
            for index, (cpu_page, owner) in enumerate(zip(pages, owners), session.next_page_index):
                if cpu_page == -1:
                    closing_sessions[session.request_id] = session
                    break
                session.leased_pages.append(cpu_page)
                session.next_page_index += 1
                session.token_num = page_lens[index]
                if not owner:
                    continue
                end = page_lens[index]
                if end % page_tokens:
                    pool, checkpoint_id = req_manager.small_page_buffers, req.tail_small_page_buffer_id
                else:
                    pool = mem_manager.big_page_buffers
                    checkpoint_id = shared_ids[index] if index < len(shared_ids) else req.hybrid_len_to_big_page_id[end]
                store_pages.append(
                    Dsv4StorePage(
                        session=session,
                        cpu_page_index=cpu_page,
                        source_mem_indexes=req_manager.req_to_token_indexs[req.req_idx, index * page_tokens : end],
                        checkpoint_pool=pool,
                        checkpoint_id=checkpoint_id,
                    )
                )
            if session.next_page_index == hash_count:
                closing_sessions[session.request_id] = session

        for start in range(0, len(store_pages), self.dsv4_max_pages_per_task):
            self._submit_dsv4_store_batch(store_pages[start : start + self.dsv4_max_pages_per_task], producer_stream)
        for session in closing_sessions.values():
            session.closing = True

    def _submit_dsv4_store_batch(self, pages, producer_stream):
        self._poll_dsv4_store_tasks()
        slot = next((slot for slot in self.dsv4_staging_slots if not slot.in_use), None)
        if slot is None:
            self._poll_dsv4_store_tasks(wait_for_one=True)
            slot = next(slot for slot in self.dsv4_staging_slots if not slot.in_use)
        page_num = len(pages)
        mem_manager = self.backend.model.mem_manager
        page_bytes = self.cpu_cache_client.cpu_kv_cache_tensor[0].numel()
        with torch.cuda.stream(producer_stream):
            if slot.buffer is None or len(slot.buffer) < page_num:
                slot.buffer = torch.empty((page_num, page_bytes), dtype=torch.uint8, device="cuda")
            source_indexes = []
            state_ids = []
            for page in pages:
                indexes = page.source_mem_indexes
                if len(indexes) < self.args.cpu_cache_token_page_size:
                    # A final small page occupies a full CPU page, but only its
                    # real token slots may be read from the request table.
                    indexes = torch.cat(
                        [indexes, indexes.new_full((self.args.cpu_cache_token_page_size - len(indexes),), -1)]
                    )
                source_indexes.append(indexes)
                if page.checkpoint_pool is mem_manager.big_page_buffers:
                    state_ids.append(page.checkpoint_id)
                else:
                    state_ids.append(-page.checkpoint_id - 1)
            staging = slot.buffer[:page_num]
            state_ids_cuda = torch.tensor(state_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
            mem_manager.operator.pack_cpu_cache_pages(
                torch.cat(source_indexes),
                state_ids_cuda,
                staging,
                self.backend.model.req_manager.small_page_buffers.buffer,
            )
            pack_event = torch.cuda.Event()
            pack_event.record()
        # The request still owns every source here. Once packed, only staging
        # remains live through the longer staging-to-CPU copy.
        for page in pages:
            page.checkpoint_pool.retain_state_cache_until_event([page.checkpoint_id], pack_event)
        torch.cuda.current_stream().wait_event(pack_event)
        cpu_stream = g_infer_context.get_cpu_kv_cache_stream()
        with torch.cuda.stream(cpu_stream):
            cpu_stream.wait_event(pack_event)
            mem_manager.operator.scatter_packed_cpu_cache_pages(
                staging,
                torch.tensor([page.cpu_page_index for page in pages], dtype=torch.int32, pin_memory=True).cuda(
                    non_blocking=True
                ),
                self.cpu_cache_client,
            )
            store_event = torch.cuda.Event()
            store_event.record()
        slot.in_use = True
        sessions = list({page.session.request_id: page.session for page in pages}.values())
        for session in sessions:
            session.pending_tasks += 1
        self.dsv4_store_tasks.append(
            Dsv4StoreTask(
                owner_pages=[page.cpu_page_index for page in pages],
                sessions=sessions,
                slot=slot,
                store_event=store_event,
            )
        )

    def offload_finished_reqs_to_cpu_cache(self, finished_reqs: List[InferReq]) -> List[InferReq]:
        """
        将满足cpu kv cache 卸载条件的请求进行处理, 并返回真的满足退出条件的请求list。
        """
        if self.backend.is_deepseek_v4:
            if self.backend.is_master_in_dp:
                for req in finished_reqs:
                    session = self.dsv4_sessions.get(req.req_id)
                    if session is not None:
                        session.closing = True
                self._poll_dsv4_store_tasks()
            # GPU sources have been packed on the producer stream. The independent
            # staging-to-host copy owns its pages, not the finished request.
            return finished_reqs

        # 如果开启了cpu cache，将达到finished状态的请求开启将gpu kv cache 卸载到 cpu cache中的操作。
        # 当 kv cache 卸载完成后，才会进行请求的真实退出操作。
        true_finished_reqs = []
        cpu_stream = g_infer_context.get_cpu_kv_cache_stream()
        for req in finished_reqs:
            if CacheTier.CPU not in req.cache_tiers:
                true_finished_reqs.append(req)
                continue

            # 只有 group_req_id 和 request_id 相同的请求才会被卸载到 cpu cache 中。
            # 这个限制是为了兼容 diverse 模式下的请求处理, 只有主请求才 offload kv 到 cpu
            # cache 中
            if req.shm_req.group_req_id != req.shm_req.request_id:
                true_finished_reqs.append(req)
                continue

            # 过滤不适合进行 kv 卸载到 cpu cache 的请求。
            if g_infer_context.is_hybrid_att_model:
                offload_limit_size = self.args.linear_att_hash_page_size
            else:
                offload_limit_size = self.args.cpu_cache_token_page_size

            if req.cur_kv_len < offload_limit_size or req.shm_req.input_len <= offload_limit_size:
                true_finished_reqs.append(req)
                continue

            # 如果请求已经完成了 cpu cache 的任务，则满足了退出条件
            if req.cpu_cache_task_status.is_finished():
                true_finished_reqs.append(req)
                continue

            # 如果请求已经发起过卸载任务且正在卸载过程中，则在当前轮不进行处理
            if req.cpu_cache_task_status.is_running():
                continue

            assert req.cpu_cache_task_status.is_not_started()

            if self.need_sync_compute_stream():
                # TODO fa3 现在必须使用同步模式, 未来需要移除, 必须等待 overlap stream 上的计算任务完成，不然会崩溃
                g_infer_context.get_overlap_stream().synchronize()

            # 发起将请求的 kv cache 卸载到 cpu cache 中的任务
            trans_task = self._start_kv_cache_offload_task(req=req, cpu_kv_cache_stream=cpu_stream)

            # 根据是否成功创建了卸载任务，决定是否将请求加入到处理队列中
            if trans_task is not None:
                self.cpu_cache_handle_queue.append(trans_task)
            else:
                true_finished_reqs.append(req)

        if self.need_sync_compute_stream():
            # TODO fa3 现在必须使用同步模式, 未来需要移除
            cpu_stream.synchronize()

        return true_finished_reqs

    def _start_kv_cache_offload_task(
        self, req: InferReq, cpu_kv_cache_stream: torch.cuda.Stream
    ) -> Optional["TransTask"]:
        assert CacheTier.CPU in req.cache_tiers
        disk_offload_enable = CacheTier.DISK in req.cache_tiers
        with torch.cuda.stream(cpu_kv_cache_stream):
            # 综合考虑后只对prompt做缓存管理，不包含decode内容，这里与radix cache不一致
            token_hash_list = req.shm_req.token_hash_list.get_all()
            page_len_list = req.shm_req.token_hash_page_len_list.get_all()
            assert len(token_hash_list) == len(page_len_list)

            if self.backend.is_master_in_dp:

                find_index = bisect.bisect_right(page_len_list, req.cur_kv_len)
                move_block_size = find_index

                # hybrid 模型的最后一个页面可能是碎页，需判断该碎页是否满足卸载条件。
                move_block_size = self._handle_hybrid_att_last_page(
                    req=req, move_block_size=move_block_size, page_len_list=page_len_list
                )

                if move_block_size == 0:
                    dist.broadcast_object_list([0], group=self.gloo_group, group_src=0)
                    req.cpu_cache_task_status = InferReq._CpuCacheTaskStatus.FINISHED
                    return None

                try:
                    self.cpu_cache_client.lock.acquire_sleep1ms()
                    page_list, ready_list = self.cpu_cache_client.allocate_pages(
                        token_hash_list[:move_block_size],
                        disk_offload_enable=disk_offload_enable,
                    )
                finally:
                    self.cpu_cache_client.lock.release()

                item_size = len(page_list)
                if item_size == 0:
                    dist.broadcast_object_list([0], group=self.gloo_group, group_src=0)
                    req.cpu_cache_task_status = InferReq._CpuCacheTaskStatus.FINISHED
                    return None

                broadcast_data = {"item_size": item_size, "page_list": page_list, "ready_list": ready_list}
                dist.broadcast_object_list([broadcast_data], group=self.gloo_group, group_src=0)
            else:
                recv_list = [None]
                dist.broadcast_object_list(recv_list, group=self.gloo_group, group_src=0)
                if isinstance(recv_list[0], int) and recv_list[0] == 0:
                    req.cpu_cache_task_status = InferReq._CpuCacheTaskStatus.FINISHED
                    return None
                broadcast_data = recv_list[0]
                item_size = broadcast_data["item_size"]
                page_list = broadcast_data["page_list"]
                ready_list = broadcast_data["ready_list"]

            page_indexes = torch.tensor(page_list, dtype=torch.int32, device="cpu", pin_memory=True)
            page_readies = torch.tensor(ready_list, dtype=torch.bool, device="cpu", pin_memory=True)
            assert len(page_indexes) <= self.page_index_buffer.shape[0]
            cuda_page_indexes = self.page_index_buffer[: len(page_indexes)]
            cuda_page_readies = self.page_ready_buffer[: len(page_readies)]
            cuda_page_indexes.copy_(page_indexes, non_blocking=True)
            cuda_page_readies.copy_(page_readies, non_blocking=True)

            move_token_num = page_len_list[item_size - 1]
            assert req.cur_kv_len >= move_token_num
            token_indexes = self.backend.model.req_manager.req_to_token_indexs[req.req_idx, 0:move_token_num]

            mem_manager = self.backend.model.mem_manager

            mem_manager.operator.offload_gpu_kv_to_cpu_cache(
                mem_indexes=token_indexes,
                page_indexes=cuda_page_indexes,
                page_readies=cuda_page_readies,
                cpu_cache_client=self.cpu_cache_client,
                req=req,
            )

            # 这个操作只是为了在offload 对应的cuda stream中，同步标记下对应的kv cache offload 操作已经完成，
            if self.backend.dp_world_size > 1:
                dist.all_reduce(self.offload_sync_tensor, op=dist.ReduceOp.MAX, group=self.offload_sync_group)

            sync_event = torch.cuda.Event()
            sync_event.record()
            req.cpu_cache_task_status = InferReq._CpuCacheTaskStatus.RUNNING
            trans_task = TransTask(
                move_token_num=move_token_num,
                page_indexes=page_indexes,
                page_readies=page_readies,
                req_obj=req,
                sync_event=sync_event,
            )

        return trans_task

    def _handle_hybrid_att_last_page(self, req: InferReq, move_block_size: int, page_len_list: List[int]) -> int:
        if not g_infer_context.is_hybrid_att_model:
            return move_block_size

        if move_block_size == 0:
            return 0

        if move_block_size == len(page_len_list):
            tail_len = page_len_list[move_block_size - 1]
            if tail_len % self.args.cpu_cache_token_page_size != 0:
                # 全局关闭了碎页的cpu cache 存储功能。
                if self.args.disable_linear_att_small_page_cpu_cache:
                    return move_block_size - 1
                # 说明是碎页，碎页需要判定是否满足cpu cache 的offload条件。
                if req.tail_small_page_buffer_id is None:
                    return move_block_size - 1
        return move_block_size

    def update_cpu_cache_task_states(self):
        if self.backend.is_deepseek_v4:
            self._poll_dsv4_store_tasks()
            return

        if self.backend.is_master_in_dp:
            trans_ok_tasks = []
            while len(self.cpu_cache_handle_queue) != 0:
                task: TransTask = self.cpu_cache_handle_queue.popleft()
                if task.sync_event.query():
                    trans_ok_tasks.append(task)
                else:
                    self.cpu_cache_handle_queue.appendleft(task)
                    break
            item_size = len(trans_ok_tasks)
            dist.broadcast_object_list([item_size], group=self.filter_group, group_src=0)
        else:
            recv_list = [None]
            dist.broadcast_object_list(recv_list, group=self.filter_group, group_src=0)
            item_size = recv_list[0]
            trans_ok_tasks: List[TransTask] = [self.cpu_cache_handle_queue.popleft() for _ in range(item_size)]

        if item_size > 0:
            page_array_list = [task.page_indexes.tolist() for task in trans_ok_tasks]
            move_token_nums = [task.move_token_num for task in trans_ok_tasks]
            if self.backend.is_master_in_dp:
                self.cpu_cache_client.lock.acquire_sleep1ms()
                # 分组update，避免不同请求的page交叉，导致disk cache hash不一致
                for task, pages, move_token_num in zip(trans_ok_tasks, page_array_list, move_token_nums):
                    self.cpu_cache_client.update_pages_status_to_ready(
                        page_list=pages,
                        deref=True,
                        disk_offload_enable=CacheTier.DISK in task.req_obj.cache_tiers,
                        token_num_in_page_list=move_token_num,
                    )
                self.cpu_cache_client.lock.release()
            for task in trans_ok_tasks:
                task.req_obj.cpu_cache_task_status = InferReq._CpuCacheTaskStatus.FINISHED
        return


@dataclasses.dataclass
class Dsv4CpuCacheSession:
    request_id: int
    next_page_index: int = 0
    leased_pages: List[int] = dataclasses.field(default_factory=list)
    token_num: int = 0
    pending_tasks: int = 0
    closing: bool = False
    disk_offload_enable: bool = False
    load_event: Optional[torch.cuda.Event] = None
    extra_load_page: Optional[int] = None


@dataclasses.dataclass
class Dsv4StagingSlot:
    buffer: Optional[torch.Tensor] = None
    in_use: bool = False


@dataclasses.dataclass
class Dsv4StorePage:
    session: Dsv4CpuCacheSession
    cpu_page_index: int
    source_mem_indexes: torch.Tensor
    checkpoint_pool: object
    checkpoint_id: int


@dataclasses.dataclass
class Dsv4StoreTask:
    owner_pages: List[int]
    sessions: list
    slot: Dsv4StagingSlot
    store_event: torch.cuda.Event


@dataclasses.dataclass
class TransTask:
    move_token_num: int
    page_indexes: torch.Tensor
    page_readies: torch.Tensor
    req_obj: InferReq
    sync_event: torch.cuda.Event
