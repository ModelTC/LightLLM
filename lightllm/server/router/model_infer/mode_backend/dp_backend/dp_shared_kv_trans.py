# 该文件用于提供在数据dp并行的推理模式下，共享kv cache trans相关的功能函数模块
import numpy as np
import dataclasses
from collections import defaultdict
import torch
from typing import List, Optional, Sequence, Tuple
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.dist_utils import get_dp_rank_in_node
from lightllm.server.core.objs.shm_array import ShmArray
from ...infer_batch import InferReq
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.utils.log_utils import init_logger
import torch.distributed as dist

logger = init_logger(__name__)


class DPKVSharedMoudle:
    _KV_LEN_INDEX = 0
    _REQ_IDX_INDEX = 1

    def __init__(self, max_req_num: int, dp_size_in_node: int, backend):
        from .impl import DPChunkedPrefillBackend

        self.backend: DPChunkedPrefillBackend = backend
        self.max_req_num = max_req_num

        self.big_page_tokens = (
            backend.args.linear_att_hash_page_size * backend.args.linear_att_page_block_num
            if backend.is_hybrid_att_model
            else 0
        )
        max_big_pages = backend.args.max_req_total_len // self.big_page_tokens if self.big_page_tokens else 0
        # 原共享信息只保存 KV 长度和请求槽位，大页列表使用独立共享数组。
        self.shared_req_infos = ShmArray(
            name="dp_shared_req_infos",
            shape=(self.max_req_num, dp_size_in_node, 2),
            dtype=np.int64,
        )
        self.shared_req_infos.create_shm()
        self.dp_size_in_node = dp_size_in_node
        self.node_world_size = int(getattr(backend, "node_world_size", dp_size_in_node) or dp_size_in_node)
        self.shared_req_big_page_ids: ShmArray | None = None
        self.shared_probe_kv_lens: ShmArray | None = None
        self.shared_probe_status: ShmArray | None = None
        self.shared_phase2_status: ShmArray | None = None
        self.shared_phase2_accept: ShmArray | None = None
        if max_big_pages:
            # 第 i 项对应前缀长度 (i + 1) * big_page_tokens，未使用位置填 -1。
            self.shared_req_big_page_ids = ShmArray(
                name="dp_shared_req_big_page_ids",
                shape=(self.max_req_num, dp_size_in_node, max_big_pages),
                dtype=np.int64,
            )
            self.shared_req_big_page_ids.create_shm()
            # Dedicated Phase-1 probe storage so Phase-2 materialization never overwrites
            # the decision matrix while slower peer ranks are still reading it.
            self.shared_probe_kv_lens = ShmArray(
                name="dp_shared_probe_kv_lens",
                shape=(self.max_req_num, dp_size_in_node),
                dtype=np.int64,
            )
            self.shared_probe_kv_lens.create_shm()
            # Per-rank Phase-1 status:
            # [dp_rank_in_node, free_req_slots, free_big_pages, error_flag, can_alloc_tokens].
            self.shared_probe_status = ShmArray(
                name="dp_shared_probe_status",
                shape=(self.node_world_size, 5),
                dtype=np.int64,
            )
            self.shared_probe_status.create_shm()
            # Dedicated Phase-2 error and per-candidate shard acceptance arrays.
            self.shared_phase2_status = ShmArray(
                name="dp_shared_phase2_status",
                shape=(self.node_world_size,),
                dtype=np.int64,
            )
            self.shared_phase2_status.create_shm()
            self.shared_phase2_accept = ShmArray(
                name="dp_shared_phase2_accept",
                shape=(self.max_req_num, self.node_world_size),
                dtype=np.int64,
            )
            self.shared_phase2_accept.create_shm()
        self.dp_rank_in_node = get_dp_rank_in_node()
        assert get_env_start_args().diverse_mode is False

    def sync_node_barrier(self) -> None:
        """Synchronize all local ranks using the lock-free SHM barrier when available."""
        shm_coll = getattr(self.backend, "_shm_dp_kv_trans", None)
        if shm_coll is not None:
            shm_coll.barrier()
        else:
            gloo_group = getattr(self.backend, "node_gloo_group", None)
            dist.barrier(group=gloo_group if gloo_group is not None else self.backend.node_nccl_group)

    def publish_phase1_probe(
        self,
        probed_kv_lens: Optional[Sequence[int]],
        *,
        rank_in_node: int,
        free_req_slots: int,
        free_big_pages: int,
        error_flag: int,
        can_alloc_tokens: int = 1 << 30,
    ) -> None:
        """Write Phase-1 probe lengths (DP masters) and per-rank capacity/error status."""
        if self.backend.is_master_in_dp and probed_kv_lens is not None:
            col = self.shared_probe_kv_lens.arr[: len(probed_kv_lens), self.dp_rank_in_node]
            col[:] = probed_kv_lens
        row = self.shared_probe_status.arr[rank_in_node]
        row[0] = self.dp_rank_in_node
        row[1] = int(free_req_slots)
        row[2] = int(free_big_pages)
        row[3] = int(error_flag)
        if row.shape[0] > 4:
            row[4] = int(can_alloc_tokens)

    def select_phase1_candidates(
        self,
        reqs: Sequence[Tuple],
    ) -> Tuple[int, List[Tuple[int, Tuple, int, int]]]:
        """Deterministically select cross-DP transfer candidates after the Phase-1 barrier.

        Returns ``(max_error_flag, candidates)`` where each candidate is
        ``(batch_req_index, req_tuple, owner_dp, src_dp)``. Budgets source request slots,
        destination big-page slots, and page-rounded destination full-attention tokens
        cumulatively across all shards of each DP replica.
        """
        status_rows = self.shared_probe_status.arr[: self.node_world_size]
        max_error = int(status_rows[:, 3].max()) if self.node_world_size > 0 else 0
        if max_error != 0:
            return max_error, []

        has_tok_col = status_rows.shape[1] > 4
        dp_free_slots: dict[int, int] = {}
        dp_free_big_pages: dict[int, int] = {}
        dp_can_alloc_tokens: dict[int, int] = {}
        for r in range(self.node_world_size):
            r_dp = int(status_rows[r, 0])
            r_slots = int(status_rows[r, 1])
            r_big = int(status_rows[r, 2])
            r_toks = int(status_rows[r, 4]) if has_tok_col else (1 << 30)
            prev_s = dp_free_slots.get(r_dp)
            dp_free_slots[r_dp] = r_slots if prev_s is None else min(prev_s, r_slots)
            prev_b = dp_free_big_pages.get(r_dp)
            dp_free_big_pages[r_dp] = r_big if prev_b is None else min(prev_b, r_big)
            prev_t = dp_can_alloc_tokens.get(r_dp)
            dp_can_alloc_tokens[r_dp] = r_toks if prev_t is None else min(prev_t, r_toks)

        page_size = int(getattr(getattr(self.backend, "args", None), "page_size", 1) or 1)
        probe_lens = self.shared_probe_kv_lens.arr[: len(reqs), :]
        candidates: List[Tuple[int, Tuple, int, int]] = []
        for req_index, req_tuple in enumerate(reqs):
            owner_dp = int(req_tuple[3])
            row = probe_lens[req_index]
            if (row < 0).any():
                continue
            owner_len = int(row[owner_dp])
            owner_hold = ((owner_len + page_size - 1) // page_size) * page_size
            avail_owner_big = dp_free_big_pages.get(owner_dp, 0)
            avail_owner_toks = dp_can_alloc_tokens.get(owner_dp, 1 << 30)
            best_src_dp = -1
            best_len = owner_len
            best_need_big = 0
            best_need_toks = 0
            # Pick the longest feasible peer (with deterministic lowest-DP tie breaking)
            # instead of abandoning the request if the single longest peer is out of slots
            # or exceeds the owner's available token / big-page budget.
            for peer_dp in range(self.dp_size_in_node):
                if peer_dp == owner_dp:
                    continue
                peer_len = int(row[peer_dp])
                if peer_len <= best_len:
                    continue
                if dp_free_slots.get(peer_dp, 0) < 1:
                    continue
                need_big_pages = (
                    max(0, (peer_len // self.big_page_tokens) - (owner_len // self.big_page_tokens))
                    if self.big_page_tokens > 0
                    else 0
                )
                if need_big_pages > avail_owner_big:
                    continue
                target_hold = ((peer_len + page_size - 1) // page_size) * page_size
                need_tokens = max(0, target_hold - owner_hold)
                if need_tokens > avail_owner_toks:
                    continue
                best_src_dp = peer_dp
                best_len = peer_len
                best_need_big = need_big_pages
                best_need_toks = need_tokens
            if best_src_dp < 0:
                continue
            dp_free_slots[best_src_dp] -= 1
            dp_free_big_pages[owner_dp] = avail_owner_big - best_need_big
            dp_can_alloc_tokens[owner_dp] = avail_owner_toks - best_need_toks
            candidates.append((req_index, req_tuple, owner_dp, best_src_dp))
        return 0, candidates

    def fill_candidate_reqs_info(self, cand_reqs: Sequence[Optional[InferReq]]) -> None:
        """Publish materialized Phase-2 descriptors for selected candidates only."""
        if not self.backend.is_master_in_dp:
            return
        for c_idx, req in enumerate(cand_reqs):
            row = self.shared_req_infos.arr[c_idx, self.dp_rank_in_node]
            if req is None:
                row[self._KV_LEN_INDEX] = 0
                row[self._REQ_IDX_INDEX] = -1
                continue
            row[self._KV_LEN_INDEX] = req.cur_kv_len
            row[self._REQ_IDX_INDEX] = req.req_idx
            if self.shared_req_big_page_ids is None:
                continue
            page_ids = self.shared_req_big_page_ids.arr[c_idx, self.dp_rank_in_node]
            page_ids.fill(-1)
            if req.shared_kv_node is not None:
                shared_pages = g_infer_context.radix_cache.get_big_page_ids_by_node(req.shared_kv_node)
                page_ids[: len(shared_pages)] = shared_pages
            for token_len, page_id in req.hybrid_len_to_big_page_id.items():
                if token_len <= req.cur_kv_len:
                    page_ids[token_len // self.big_page_tokens - 1] = page_id

    def vote_phase2_candidate_acceptance(
        self,
        cand_reqs: Sequence[Optional[InferReq]],
        candidates: Sequence[Tuple[int, Tuple, int, int]],
        *,
        rank_in_node: int,
    ) -> List[bool]:
        """Agree across every shard on which Phase-2 candidates can be accepted before mutating owners."""
        num_cands = len(candidates)
        accept_col = self.shared_phase2_accept.arr[:num_cands, rank_in_node]
        accept_col[:] = 0
        try:
            rem_can_alloc_tokens = g_infer_context.get_can_alloc_token_num()
            big_alloc = getattr(
                getattr(getattr(self.backend, "model", None), "att_state_manager", None),
                "bounded_att_big_page_allocator",
                None,
            )
            rem_free_big_pages = int(big_alloc.free_count) if big_alloc is not None else (1 << 30)

            for c_idx, (_, _, owner_dp, src_dp) in enumerate(candidates):
                if src_dp == self.dp_rank_in_node:
                    # Every source shard (master and TP/CP siblings) must verify that its local
                    # materialization matches the descriptor published by its DP master so a
                    # destination shard never reads unpopulated GPU table slots or mismatched pages.
                    src_req = cand_reqs[c_idx]
                    src_info = self.shared_req_infos.arr[c_idx, src_dp]
                    adv_len = int(src_info[self._KV_LEN_INDEX])
                    adv_req_idx = int(src_info[self._REQ_IDX_INDEX])
                    ok = (
                        src_req is not None
                        and adv_req_idx >= 0
                        and int(src_req.cur_kv_len) == adv_len
                        and int(src_req.req_idx) == adv_req_idx
                    )
                    if (
                        ok
                        and self.backend.is_hybrid_att_model
                        and self.big_page_tokens > 0
                        and self.shared_req_big_page_ids is not None
                    ):
                        num_pages = adv_len // self.big_page_tokens
                        if num_pages > 0:
                            adv_pages = self.shared_req_big_page_ids.arr[c_idx, src_dp]
                            local_pages = [-1] * num_pages
                            if src_req.shared_kv_node is not None:
                                shared_pages = g_infer_context.radix_cache.get_big_page_ids_by_node(
                                    src_req.shared_kv_node
                                )
                                for p_idx, pid in enumerate(shared_pages):
                                    if p_idx < num_pages:
                                        local_pages[p_idx] = int(pid)
                            for token_len, pid in src_req.hybrid_len_to_big_page_id.items():
                                if token_len <= src_req.cur_kv_len:
                                    p_idx = token_len // self.big_page_tokens - 1
                                    if 0 <= p_idx < num_pages:
                                        local_pages[p_idx] = int(pid)
                            ok = all(
                                int(adv_pages[i]) == local_pages[i] and local_pages[i] >= 0 for i in range(num_pages)
                            )
                    accept_col[c_idx] = 1 if ok else 0
                    continue
                if owner_dp != self.dp_rank_in_node:
                    accept_col[c_idx] = 1
                    continue
                req = cand_reqs[c_idx]
                if req is None or req.hold_kv_len != req.cur_kv_len:
                    accept_col[c_idx] = 0
                    continue
                src_info = self.shared_req_infos.arr[c_idx, src_dp]
                actual_src_len = int(src_info[self._KV_LEN_INDEX])
                actual_src_req_idx = int(src_info[self._REQ_IDX_INDEX])
                trans_size = min(actual_src_len, req.get_cur_total_len() - 1) - req.cur_kv_len
                if trans_size <= 0 or actual_src_req_idx < 0:
                    accept_col[c_idx] = 0
                    continue
                target_kv_len = req.cur_kv_len + trans_size
                alloc_token_num = req.kv_cache_alloc_need(target_kv_len)
                if alloc_token_num > rem_can_alloc_tokens:
                    accept_col[c_idx] = 0
                    continue
                need_big_pages = 0
                if self.backend.is_hybrid_att_model and self.big_page_tokens > 0:
                    first_page = req.cur_kv_len // self.big_page_tokens
                    end_page = target_kv_len // self.big_page_tokens
                    need_big_pages = max(0, end_page - first_page)
                    if need_big_pages > rem_free_big_pages:
                        accept_col[c_idx] = 0
                        continue
                    if need_big_pages > 0:
                        if self.shared_req_big_page_ids is None:
                            accept_col[c_idx] = 0
                            continue
                        src_pages = self.shared_req_big_page_ids.arr[c_idx, src_dp, first_page:end_page]
                        if (src_pages < 0).any():
                            accept_col[c_idx] = 0
                            continue
                accept_col[c_idx] = 1
                rem_can_alloc_tokens -= alloc_token_num
                rem_free_big_pages -= need_big_pages
        except BaseException as exc:
            # Never skip the barrier on local validation error: clear all votes to reject
            # so every rank exits Phase 2 cleanly in lockstep.
            accept_col[:] = 0
            logger.warning("Phase-2 acceptance validation failed on rank_in_node=%s: %r", rank_in_node, exc)

        self.sync_node_barrier()
        accept_mat = self.shared_phase2_accept.arr[:num_cands, : self.node_world_size]
        return [bool((accept_mat[c_idx] == 1).all()) for c_idx in range(num_cands)]

    def build_accepted_kv_trans_tasks(
        self,
        cand_reqs: Sequence[Optional[InferReq]],
        candidates: Sequence[Tuple[int, Tuple, int, int]],
        agreed_accept: Sequence[bool],
        staged_allocs: Optional[List[Tuple[InferReq, int, Optional[torch.Tensor], List[int]]]] = None,
    ) -> List["TransTask"]:
        """Allocate owner KV/big pages and build TransTasks strictly for shard-agreed accepted candidates.

        When ``staged_allocs`` is provided, appends ``(req, prev_hold_kv_len, full_mem_indexes, dst_big_page_ids)``
        as each allocation is acquired so callers can roll back completely on any partial or peer failure.
        """
        trans_tasks: List[TransTask] = []
        for c_idx, ((_, _, owner_dp, src_dp), accepted) in enumerate(zip(candidates, agreed_accept)):
            if not accepted or owner_dp != self.dp_rank_in_node:
                continue
            req = cand_reqs[c_idx]
            assert req is not None and req.hold_kv_len == req.cur_kv_len
            src_info = self.shared_req_infos.arr[c_idx, src_dp]
            actual_src_len = int(src_info[self._KV_LEN_INDEX])
            src_req_idx = int(src_info[self._REQ_IDX_INDEX])
            trans_size = min(actual_src_len, req.get_cur_total_len() - 1) - req.cur_kv_len
            assert trans_size > 0 and src_req_idx >= 0
            target_kv_len = req.cur_kv_len + trans_size
            alloc_token_num = req.kv_cache_alloc_need(target_kv_len)
            src_big_page_ids, dst_big_page_ids = [], []
            if self.backend.is_hybrid_att_model and self.big_page_tokens > 0:
                first_page = req.cur_kv_len // self.big_page_tokens
                end_page = target_kv_len // self.big_page_tokens
                if end_page > first_page:
                    src_big_page_ids = self.shared_req_big_page_ids.arr[
                        c_idx, src_dp, first_page:end_page
                    ].tolist()
                    assert all(page_id >= 0 for page_id in src_big_page_ids), "DP source is missing prefix big pages"
            prev_hold_kv_len = req.hold_kv_len
            full_mem_indexes = req.alloc_kv_mem(alloc_token_num)
            if full_mem_indexes is None:
                raise RuntimeError(f"DP fetch token allocation failed for req_id={req.req_id} need={alloc_token_num}")
            entry = (req, prev_hold_kv_len, full_mem_indexes, dst_big_page_ids)
            if staged_allocs is not None:
                staged_allocs.append(entry)
            if src_big_page_ids:
                allocator = self.backend.model.att_state_manager.bounded_att_big_page_allocator
                allocated_pages = allocator.alloc(len(src_big_page_ids))
                if allocated_pages is None:
                    raise RuntimeError(
                        f"DP fetch big page allocation failed for req_id={req.req_id} need={len(src_big_page_ids)}"
                    )
                dst_big_page_ids.extend(allocated_pages)
            dst_token_indices = full_mem_indexes[:trans_size]
            src_token_indices = self.backend.dp_req_to_token_indices[src_dp][
                src_req_idx, req.cur_kv_len : target_kv_len
            ]
            trans_tasks.append(
                TransTask(
                    dst_req=req,
                    src_dp_rank=src_dp,
                    src_req_idx=src_req_idx,
                    src_token_indices=src_token_indices,
                    dst_token_indices=dst_token_indices,
                    src_big_page_ids=src_big_page_ids,
                    dst_big_page_ids=dst_big_page_ids,
                )
            )
        return trans_tasks

    def rollback_staged_kv_trans_allocs(
        self,
        staged_allocs: Sequence[Tuple[InferReq, int, Optional[torch.Tensor], Sequence[int]]],
    ) -> None:
        """Restore owner hold/index lengths and release all staged token and big-page allocations."""
        for req, prev_hold_kv_len, full_mem_indexes, dst_big_page_ids in reversed(staged_allocs):
            req.hold_kv_len = prev_hold_kv_len
            if getattr(req, "token_index", None) is not None:
                req.token_index.token_index_len = prev_hold_kv_len
                req.token_index.gpu_index_submitted_len = min(
                    req.token_index.gpu_index_submitted_len, prev_hold_kv_len
                )
            if full_mem_indexes is not None and full_mem_indexes.numel() > 0:
                g_infer_context.att_state_manager.full_att_allocator.free(full_mem_indexes)
            if dst_big_page_ids:
                allocator = self.backend.model.att_state_manager.bounded_att_big_page_allocator
                free_front = getattr(allocator, "free_front", allocator.free)
                free_front(list(dst_big_page_ids))

    def fill_reqs_info(self, reqs: List[InferReq]) -> None:
        """发布每个请求的 KV 长度、请求槽位及完整有序大页列表到节点共享 CPU 内存。

        GPU 索引上传与 NCCL 屏障延迟到节点级 Gloo 投票确认存在跨 DP 传输任务后再执行，
        避免无传输的请求到达批次在默认流上强行同步 overlap_stream。
        """
        if self.backend.is_master_in_dp:
            for req_index, req in enumerate(reqs):
                row = self.shared_req_infos.arr[req_index, self.dp_rank_in_node]
                row[self._KV_LEN_INDEX] = req.cur_kv_len
                row[self._REQ_IDX_INDEX] = req.req_idx
                if self.shared_req_big_page_ids is None:
                    continue
                page_ids = self.shared_req_big_page_ids.arr[req_index, self.dp_rank_in_node]
                page_ids.fill(-1)  # 批次复用共享行时，清除上次较长请求留下的页 ID。
                # radix 页按路径从根到叶排列；请求持有的页按其前缀长度放到对应位置。
                if req.shared_kv_node is not None:
                    shared_pages = g_infer_context.radix_cache.get_big_page_ids_by_node(req.shared_kv_node)
                    page_ids[: len(shared_pages)] = shared_pages
                for token_len, page_id in req.hybrid_len_to_big_page_id.items():
                    if token_len <= req.cur_kv_len:
                        page_ids[token_len // self.big_page_tokens - 1] = page_id
        return

    def build_shared_kv_trans_tasks(
        self,
        reqs: List[InferReq],
        req_dp_ranks: List[int],
    ) -> List["TransTask"]:
        """
        构建共享kv交换信息
        """
        shm_coll = getattr(self.backend, "_shm_dp_kv_trans", None)
        if shm_coll is not None:
            shm_coll.barrier()
        else:
            gloo_group = getattr(self.backend, "node_gloo_group", None)
            dist.barrier(group=gloo_group if gloo_group is not None else self.backend.node_nccl_group)

        trans_tasks: List[TransTask] = []
        available_lens = self.shared_req_infos.arr[0 : len(reqs), :, self._KV_LEN_INDEX]
        max_available_kv_lens = np.max(available_lens, axis=1)
        # 为本 DP 负责的请求选择可用前缀最长的来源。
        for req_index, req, max_available_kv_len, req_dp_rank in zip(
            list(range(len(reqs))),
            reqs,
            max_available_kv_lens,
            req_dp_ranks,
        ):
            # 当前请求是本 dp_rank 负责的
            is_local_dp_request = req_dp_rank == self.dp_rank_in_node
            if is_local_dp_request:
                backend_args = getattr(self.backend, "args", None)
                if getattr(backend_args, "enable_return_routed_experts", False) or getattr(
                    backend_args, "enable_prompt_logprobs", False
                ):
                    continue
                from lightllm.common.basemodel.logprobs_manager import PromptLogprobsCaptureManager

                try:
                    prompt_logprobs_mgr = PromptLogprobsCaptureManager.get_instance()
                except KeyError:
                    prompt_logprobs_mgr = PromptLogprobsCaptureManager._instance
                if prompt_logprobs_mgr is not None and prompt_logprobs_mgr.is_buffer_initialized():
                    continue
                shm_req = getattr(req, "shm_req", None)
                elig_fn = getattr(g_infer_context, "is_shm_req_cross_dp_fetch_eligible", None)
                if shm_req is not None and callable(elig_fn) and not elig_fn(shm_req):
                    continue
            # 计算需要传输的 kv 长度， 不能超过 req.get_cur_total_len() - 1
            trans_size = min(max_available_kv_len, req.get_cur_total_len() - 1) - req.cur_kv_len
            target_kv_len = req.cur_kv_len + trans_size
            alloc_token_num = req.kv_cache_alloc_need(target_kv_len) if trans_size > 0 else 0

            if is_local_dp_request and trans_size > 0 and alloc_token_num <= g_infer_context.get_can_alloc_token_num():
                assert req.hold_kv_len == req.cur_kv_len
                src_dp_rank = int(available_lens[req_index].argmax())
                src_info = self.shared_req_infos.arr[req_index, src_dp_rank]
                src_req_idx = int(src_info[self._REQ_IDX_INDEX])
                src_big_page_ids, dst_big_page_ids = [], []
                if self.backend.is_hybrid_att_model and self.big_page_tokens > 0 and self.shared_req_big_page_ids is not None:
                    # 只复制新增前缀跨过的完整大页，已有前缀页继续使用本地引用。
                    first_page = req.cur_kv_len // self.big_page_tokens
                    end_page = target_kv_len // self.big_page_tokens
                    if end_page > first_page:
                        src_big_page_ids = self.shared_req_big_page_ids.arr[
                            req_index, src_dp_rank, first_page:end_page
                        ].tolist()
                        assert all(
                            page_id >= 0 for page_id in src_big_page_ids
                        ), "DP source is missing prefix big pages"
                dst_token_indices = req.alloc_kv_mem(alloc_token_num)
                assert dst_token_indices is not None
                if src_big_page_ids:
                    allocator = self.backend.model.att_state_manager.bounded_att_big_page_allocator
                    dst_big_page_ids = allocator.alloc(len(src_big_page_ids))
                    assert dst_big_page_ids is not None, "DP fetch big page allocation must succeed"
                # 只搬运有效 KV；页尾预留槽位已写入请求表，不参与本次传输。
                dst_token_indices = dst_token_indices[:trans_size]
                src_token_indices = self.backend.dp_req_to_token_indices[src_dp_rank][
                    src_req_idx, req.cur_kv_len : target_kv_len
                ]
                trans_tasks.append(
                    TransTask(
                        dst_req=req,
                        src_dp_rank=src_dp_rank,
                        src_req_idx=src_req_idx,
                        src_token_indices=src_token_indices,
                        dst_token_indices=dst_token_indices,
                        src_big_page_ids=src_big_page_ids,
                        dst_big_page_ids=dst_big_page_ids,
                    )
                )

        return trans_tasks

    def prepare_kv_trans_batches(
        self,
        trans_tasks: List["TransTask"],
    ) -> List[Tuple[int, List["TransTask"], torch.Tensor, torch.Tensor]]:
        """Group tasks and pre-allocate local buffers before the pre-copy collective.

        Remote IPC ``src_token_indices`` views must not be read or concatenated here
        because peer ranks' async H2D uploads are only guaranteed visible after
        ``dist.barrier(group=node_nccl_group)``. For multi-task batches, only the
        contiguous output buffer is pre-allocated here so OOM/allocation failures still
        coordinate clean rollback before entering NCCL; the actual remote read/concat
        into that buffer happens inside ``kv_trans()`` after the barrier.
        """
        tasks_by_dp = defaultdict(list)
        for task in trans_tasks:
            tasks_by_dp[task.src_dp_rank].append(task)
        prepared: List[Tuple[int, List["TransTask"], torch.Tensor, torch.Tensor]] = []
        use_cuda = torch.cuda.is_available()
        for src_dp_rank, tasks in tasks_by_dp.items():
            # 单任务保留零拷贝视图；多任务仅在屏障前预分配本地缓冲区，避免提前读取远端 IPC 索引。
            if len(tasks) == 1:
                src_token_indices = tasks[0].src_token_indices
                dst_token_indices = tasks[0].dst_token_indices
            else:
                total_src_tokens = sum(task.src_token_indices.numel() for task in tasks)
                src_device = (
                    torch.device("cuda", torch.cuda.current_device())
                    if (use_cuda and tasks[0].src_token_indices.is_cuda)
                    else tasks[0].src_token_indices.device
                )
                src_token_indices = torch.empty(
                    (total_src_tokens,),
                    dtype=tasks[0].src_token_indices.dtype,
                    device=src_device,
                )
                dst_token_indices = torch.cat([task.dst_token_indices for task in tasks])
            if use_cuda:
                dst_token_indices = dst_token_indices.to(device="cuda", non_blocking=True)
            prepared.append((src_dp_rank, tasks, src_token_indices, dst_token_indices))
        return prepared

    def kv_trans(
        self,
        trans_tasks: List["TransTask"],
        prepared_batches: Optional[List[Tuple[int, List["TransTask"], torch.Tensor, torch.Tensor]]] = None,
    ) -> None:
        target = self.backend.model.att_state_manager
        if prepared_batches is None:
            prepared_batches = self.prepare_kv_trans_batches(trans_tasks)
        copy_exc: Optional[BaseException] = None
        try:
            for src_dp_rank, tasks, src_token_indices, dst_token_indices in prepared_batches:
                if len(tasks) > 1:
                    offset = 0
                    for task in tasks:
                        length = task.src_token_indices.numel()
                        if length > 0:
                            src_token_indices[offset : offset + length].copy_(
                                task.src_token_indices, non_blocking=True
                            )
                            offset += length
                target.get_dp_shared_operator().copy_from_dp(
                    remote_att_manager=self.backend.dp_att_state_managers[src_dp_rank],
                    src_token_indices=src_token_indices,
                    dst_token_indices=dst_token_indices,
                    src_big_page_ids=[page for task in tasks for page in task.src_big_page_ids],
                    dst_big_page_ids=[page for task in tasks for page in task.dst_big_page_ids],
                    src_req_indices=[task.src_req_idx for task in tasks],
                    dst_req_indices=[task.dst_req.req_idx for task in tasks],
                )
        except BaseException as exc:
            copy_exc = exc
        # Source requests may be released on other ranks immediately afterwards.
        # All ranks participate even if local copy_from_dp raised, preventing collective hang.
        dist.barrier(group=self.backend.node_nccl_group)
        if copy_exc is not None:
            raise copy_exc

        for task in trans_tasks:
            req = task.dst_req
            # 复制完成后，才把目标大页发布为请求持有的快照；后续 radix 插入或释放沿用此表。
            if task.dst_big_page_ids:
                first_page_end = (req.cur_kv_len // self.big_page_tokens + 1) * self.big_page_tokens
                for page_offset, page_id in enumerate(task.dst_big_page_ids):
                    token_len = first_page_end + page_offset * self.big_page_tokens
                    req.hybrid_len_to_big_page_id[token_len] = page_id
            req.cur_kv_len += len(task.dst_token_indices)
            assert req.cur_kv_len <= req.hold_kv_len
            if self.backend.is_master_in_dp:
                req.shm_req.shm_cur_kv_len = req.cur_kv_len
                prev_prompt_cache_len = int(getattr(req.shm_req, "prompt_cache_len", 0) or 0)
                if req.cur_kv_len > prev_prompt_cache_len:
                    req.shm_req.prompt_cache_len = req.cur_kv_len


@dataclasses.dataclass
class TransTask:
    dst_req: InferReq  # 本 DP 接收前缀的请求，持有目标请求槽位和新分配的资源。
    src_dp_rank: int  # 来源 DP 在当前节点内的编号。
    src_req_idx: int  # 远端请求槽位，用于复制 prefill 基准运行态。
    src_token_indices: torch.Tensor  # 来源 CUDA 请求表中的有效 KV 索引。
    dst_token_indices: torch.Tensor  # allocator 返回的目标 CPU int32 索引，提交时转到 CUDA。
    src_big_page_ids: List[int]  # 按前缀长度递增排列的源大页槽位。
    dst_big_page_ids: List[int]  # 与源列表一一配对的新分配目标大页槽位。
