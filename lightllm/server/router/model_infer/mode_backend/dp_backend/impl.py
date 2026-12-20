import bisect
import copy
import gc
import os
import threading
from contextlib import nullcontext
from dataclasses import dataclass
import numpy as np
import torch
import time
from typing import List, Optional, Tuple
from lightllm.distributed.shm_collectives import (
    HierarchicalDpCollective,
    create_service_shm_collective,
    get_multinode_dp_sync_backend,
    is_shm_node_collectives_enabled,
)
from lightllm.common.basemodel.triton_kernel.mtp_utils import gen_b_req_mtp_start_loc
from lightllm.common.basemodel.triton_kernel.dynamic_mtp_utils import (
    prepare_dynamic_mtp_model_input,
    stage_next_dspark_target_rows_dynamic,
)
from lightllm.models.deepseek_v4_dspark.runtime_utils import forbid_cuda_sync
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.common.basemodel.batch_objs import ModelOutput, ModelInput
from lightllm.server.router.model_infer.infer_batch import g_infer_context, InferReq
from lightllm.server.router.model_infer.mode_backend.generic_post_process import sample
from lightllm.server.router.model_infer.mode_backend.pre import (
    prepare_prefill_inputs,
    prepare_decode_inputs,
    overlap_prepare_prefill_inputs,
    overlap_prepare_decode_inputs,
)
from lightllm.server.router.model_infer.mode_backend.overlap_events import OverlapEventPack
from lightllm.utils.dist_utils import get_current_device_id
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.server.router.model_infer.pin_mem_manager import AsyncPinnedCpuTensor, g_pin_mem_manager
from lightllm.server.router.model_infer.mtp_speculative.engine import SpecEngine
from lightllm.server.router.model_infer.mtp_speculative.dp_overlap_engine import DPOverlapSpecEngine
from lightllm.server.router.model_infer.mtp_speculative.planner import DSparkPlanner, SpecDecodePlan
from lightllm.server.router.model_infer.mtp_speculative import utils as mtp_utils
from .control_state import DPControlState


def _to_cuda_pinned_decode_input(model_input: ModelInput, key_prefix: str) -> None:
    """Move CPU decode metadata to CUDA through pinned memory for true async H2D DMA."""
    batch_size = getattr(model_input, "batch_size", 0)
    if batch_size <= 0:
        if hasattr(model_input, "to_cuda"):
            model_input.to_cuda()
        return
    i32_fields = (
        getattr(model_input, "b_req_idx", None),
        getattr(model_input, "b_seq_len", None),
        getattr(model_input, "b_mtp_index", None),
        getattr(model_input, "b_position_delta", None),
        getattr(model_input, "b_shared_seq_len", None),
    )
    if all(field is not None and field.device.type == "cpu" and field.dtype == torch.int32 for field in i32_fields):
        pin_i32 = g_pin_mem_manager.alloc_pin_tensor(f"{key_prefix}_i32", 5 * batch_size, torch.int32).view(
            5, batch_size
        )
        for idx, field in enumerate(i32_fields):
            pin_i32[idx].copy_(field)
        (
            model_input.b_req_idx,
            model_input.b_seq_len,
            model_input.b_mtp_index,
            model_input.b_position_delta,
            model_input.b_shared_seq_len,
        ) = pin_i32.cuda(non_blocking=True).unbind(0)
    radix_ids = getattr(model_input, "b_shared_radix_node_id", None)
    if radix_ids is not None and radix_ids.device.type == "cpu":
        pin_i64 = g_pin_mem_manager.alloc_pin_tensor(f"{key_prefix}_radix", batch_size, torch.int64)
        pin_i64.copy_(radix_ids)
        model_input.b_shared_radix_node_id = pin_i64.cuda(non_blocking=True)
    if hasattr(model_input, "to_cuda"):
        model_input.to_cuda()


@dataclass
class QueuedDSparkTarget:
    requests: List[InferReq]
    model_input: ModelInput
    model_output: ModelOutput
    timing_events: Optional[dict[str, torch.cuda.Event]]
    timing_start: Optional[float]
    spec_plan: Optional[SpecDecodePlan] = None
    selected_row_mask_cpu: Optional[AsyncPinnedCpuTensor] = None
    run_reqs: Optional[List[InferReq]] = None
    planner_timing_events: Optional[Tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = None
    executed_batch_size: Optional[int] = None
    planned_q: Optional[int] = None
    replay_bucket: Optional[int] = None
    used_cudagraph: Optional[bool] = None
    executed_req_num: Optional[int] = None
    live_rows: Optional[int] = None


class DPChunkedPrefillBackend(ModeBackend):
    def __init__(self) -> None:
        super().__init__()

        # 用于控制每一步是执行prefill 和 decode 还是跳过
        self.control_state_machine = DPControlState(backend=self)

        # 在 mtp 模式下切换绑定的prefill 和 decode 函数
        spec_mode = get_env_start_args().mtp_mode
        if spec_mode is not None:
            if spec_mode in ("dflash", "dflash2"):
                raise NotImplementedError("DP backend does not support DFlash/DFlash2 parallel block drafting yet.")
            if spec_mode == "dspark" and (
                self.enable_prefill_microbatch_overlap or self.enable_decode_microbatch_overlap
            ):
                raise NotImplementedError("DP DSpark does not support prefill/decode microbatch overlap yet.")
            if self.enable_prefill_microbatch_overlap:
                self.prefill = self.prefill_overlap_mtp
            else:
                self.prefill = self.prefill_mtp
            if self.enable_decode_microbatch_overlap:
                self.decode = self.decode_overlap_mtp
            else:
                self.decode = self.decode_mtp
        else:
            if self.enable_prefill_microbatch_overlap:
                self.prefill = self.prefill_overlap
            else:
                self.prefill = self.prefill_normal

            if self.enable_decode_microbatch_overlap:
                self.decode = self.decode_overlap
            else:
                self.decode = self.decode_normal

        self.classed_req_strict_prefill = False
        self.queue_dspark_target = False
        self.queued_dspark_target: Optional[QueuedDSparkTarget] = None
        self.dspark_eos_ids: Optional[torch.Tensor] = None
        self._shm_init_lock = threading.Lock()
        self._shm_init_gate = threading.Event()
        self._shm_init_gate.set()
        self._shm_collectives_initialized = False
        self._shm_node_io = None
        self._shm_dp_kv_trans = None
        self._shm_yoco_phase = None
        self._shm_dp_control = None
        self._shm_decoder_sync = None
        self._shm_dspark_plan = None
        self._shm_node_io_buf = np.zeros(2, dtype=np.int64)
        self._shm_dp_control_buf = np.zeros(5, dtype=np.int64)
        self._shm_kv_trans_vote_buf = np.zeros(1, dtype=np.int64)
        self._last_prefill_global_has_decoder: Optional[bool] = None
        return

    def init_model(self, kvargs):
        """Validate SHM env upfront and initialize SHM collectives synchronously before infer loops run."""
        # Validate SHM / multi-node dp_sync envs before spawning daemon threads.
        is_shm_node_collectives_enabled()
        get_multinode_dp_sync_backend()
        self._shm_init_gate.clear()
        try:
            super().init_model(kvargs)
            self._ensure_shm_collectives()
        except BaseException:
            self.inference_stopped.set()
            raise
        finally:
            self._shm_init_gate.set()

    @staticmethod
    def _agree_shm_startup(
        *,
        sync_group,
        rank: int,
        local_enabled: bool,
    ) -> Tuple[bool, Optional[str]]:
        """Agree across all ranks on SHM enablement (all_reduce MIN) and a rank-0 generation nonce."""
        import torch.distributed as dist

        if sync_group is None or not dist.is_available() or not dist.is_initialized():
            return local_enabled, None

        flag = torch.tensor([1 if local_enabled else 0], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=sync_group)
        if not bool(flag.item()):
            return False, None

        nonce_box: List[Optional[str]] = [f"{os.getpid()}_{time.monotonic_ns()}" if rank == 0 else None]
        dist.broadcast_object_list(nonce_box, src=0, group=sync_group)
        nonce = nonce_box[0]
        if not nonce:
            return False, None
        return True, str(nonce)

    def _ensure_shm_collectives(self) -> None:
        """Lazily initialize single-node `/dev/shm` collectives once across both infer_loop threads."""
        if getattr(self, "_shm_collectives_initialized", False):
            return
        lock = getattr(self, "_shm_init_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._shm_init_lock = lock
        with lock:
            if getattr(self, "_shm_collectives_initialized", False):
                return
            nnodes = int(getattr(self, "nnodes", 1))
            dp_size_in_node = int(getattr(self, "dp_size_in_node", 1))
            world_size = int(getattr(self, "node_world_size", 1))
            rank = int(getattr(self, "rank_in_node", 0))
            if nnodes > 1:
                self._ensure_multinode_shm_collectives_locked()
                return
            if nnodes != 1 or dp_size_in_node <= 1 or world_size <= 1:
                self._shm_collectives_initialized = True
                return

            local_enabled = is_shm_node_collectives_enabled() and bool(os.getenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID"))
            from lightllm.distributed import dist_group_manager

            sync_group = getattr(dist_group_manager, "dp_control_group", None)
            if sync_group is None:
                sync_group = getattr(self, "node_gloo_group", None)
            agreed_enabled, generation = self._agree_shm_startup(
                sync_group=sync_group,
                rank=rank,
                local_enabled=local_enabled,
            )
            if not agreed_enabled:
                self._shm_collectives_initialized = True
                return

            created = []
            try:
                def _make(name: str, max_elems: int):
                    coll = create_service_shm_collective(
                        name=name,
                        rank=rank,
                        world_size=world_size,
                        nnodes=nnodes,
                        dp_size_in_node=dp_size_in_node,
                        max_elems=max_elems,
                        generation=generation,
                    )
                    if coll is not None:
                        created.append(coll)
                    return coll

                node_io = _make("node_io", max_elems=4)
                if node_io is None:
                    self._shm_collectives_initialized = True
                    return

                dp_control = _make("dp_control", max_elems=8)
                dp_kv_trans = None
                cross_dp_rematch_coll = None
                if getattr(getattr(self, "args", None), "enable_dp_prompt_cache_fetch", False):
                    dp_kv_trans = _make("dp_kv_trans", max_elems=4)
                    want_xrem = bool(getattr(self, "enable_prefill_cross_dp_rematch", False))
                    xrem_agreed = want_xrem
                    if sync_group is not None:
                        import torch.distributed as dist

                        if dist.is_available() and dist.is_initialized():
                            xrem_flag = torch.tensor([1 if want_xrem else 0], dtype=torch.int32, device="cpu")
                            dist.all_reduce(xrem_flag, op=dist.ReduceOp.MIN, group=sync_group)
                            xrem_agreed = bool(xrem_flag.item())
                            self.enable_prefill_cross_dp_rematch = xrem_agreed
                    if xrem_agreed:
                        max_cands = getattr(self, "_CROSS_DP_MAX_CANDIDATES_PER_DP", 8)
                        cross_dp_max_elems = max(64, 4 + 4 * max_cands, 2 + dp_size_in_node * max_cands)
                        has_sync_dist = False
                        if sync_group is not None:
                            import torch.distributed as dist

                            has_sync_dist = dist.is_available() and dist.is_initialized()
                        if has_sync_dist:
                            # Rank 0 creates first and broadcasts status so peers never stall on attach timeout.
                            rank0_ok = torch.zeros(1, dtype=torch.int64, device="cpu")
                            if rank == 0:
                                try:
                                    cross_dp_rematch_coll = _make("cross_dp_rematch", max_elems=cross_dp_max_elems)
                                except Exception:
                                    cross_dp_rematch_coll = None
                                rank0_ok[0] = 1 if cross_dp_rematch_coll is not None else 0
                            dist.broadcast(rank0_ok, src=0, group=sync_group)
                            if rank != 0 and int(rank0_ok[0].item()) == 1:
                                try:
                                    cross_dp_rematch_coll = _make("cross_dp_rematch", max_elems=cross_dp_max_elems)
                                except Exception:
                                    cross_dp_rematch_coll = None
                            attach_vote = torch.tensor(
                                [
                                    1 if cross_dp_rematch_coll is not None else 0,
                                    int(cross_dp_rematch_coll.max_elems) if cross_dp_rematch_coll is not None else 0,
                                ],
                                dtype=torch.int64,
                                device="cpu",
                            )
                            dist.all_reduce(attach_vote, op=dist.ReduceOp.MIN, group=sync_group)
                            min_ok = int(attach_vote[0].item())
                            min_cap = int(attach_vote[1].item())
                            if min_ok == 0 or min_cap < cross_dp_max_elems:
                                if cross_dp_rematch_coll is not None:
                                    try:
                                        created.remove(cross_dp_rematch_coll)
                                    except ValueError:
                                        pass
                                    try:
                                        cross_dp_rematch_coll.close(unlink=cross_dp_rematch_coll._is_creator)
                                    except Exception:
                                        pass
                                    cross_dp_rematch_coll = None
                        else:
                            try:
                                cross_dp_rematch_coll = _make("cross_dp_rematch", max_elems=cross_dp_max_elems)
                            except Exception:
                                cross_dp_rematch_coll = None

                yoco_phase = None
                yoco_batcher = getattr(self, "yoco_phase_batcher", None)
                if yoco_batcher is not None:
                    yoco_phase = _make("yoco_phase", max_elems=8)

                decoder_sync = None
                model = getattr(self, "model", None)
                if model is not None and getattr(self, "run_mode", None) in ("prefill", "normal"):
                    decoder_sync = _make("decoder_sync", max_elems=4)

                dspark_plan = None
                planner = getattr(getattr(self, "spec_engine", None), "planner", None)
                if isinstance(planner, DSparkPlanner):
                    dspark_plan = _make("dspark_plan", max_elems=8)

                tp_sched = None
                dp_world_size = int(getattr(self, "dp_world_size", 1) or 1)
                if dp_world_size > 1:
                    rank_in_dp = int(getattr(self, "rank_in_dp", rank % dp_world_size))
                    dp_rank_in_node = int(getattr(self, "dp_rank_in_node", rank // dp_world_size))
                    tp_sched = create_service_shm_collective(
                        name=f"tp_sched_dp{dp_rank_in_node}",
                        rank=rank_in_dp,
                        world_size=dp_world_size,
                        nnodes=nnodes,
                        dp_size_in_node=dp_size_in_node,
                        max_elems=32,
                        generation=generation,
                        require_dp=False,
                    )
                    if tp_sched is not None:
                        created.append(tp_sched)
            except BaseException:
                for coll in created:
                    try:
                        coll.close(unlink=coll._is_creator)
                    except Exception:
                        pass
                raise

            self._shm_node_io = node_io
            self._shm_dp_control = dp_control
            self._shm_dp_kv_trans = dp_kv_trans
            self._shm_cross_dp_rematch = cross_dp_rematch_coll
            self._shm_yoco_phase = yoco_phase
            self._shm_decoder_sync = decoder_sync
            self._shm_dspark_plan = dspark_plan
            self._shm_tp_sched = tp_sched

            if yoco_batcher is not None and yoco_phase is not None:
                yoco_batcher._shm_collective = yoco_phase
            if model is not None and decoder_sync is not None:
                model._shm_dp_control = decoder_sync
            if isinstance(planner, DSparkPlanner) and dspark_plan is not None:
                self._bind_dspark_planner_shm(planner, dspark_plan)

            self._shm_collectives_initialized = True
            if rank == 0:
                active_names = [c.name for c in created]
                logger = getattr(self, "logger", None)
                if logger is not None:
                    logger.info(
                        "Enabled single-node ShmNodeCollective groups "
                        "(world_size=%d, dp_size_in_node=%d, generation=%s, groups=%s)",
                        world_size,
                        dp_size_in_node,
                        generation,
                        active_names,
                    )

    @staticmethod
    def _agree_multinode_shm_startup(
        *,
        sync_group,
        global_rank: int,
        local_enabled: bool,
        local_backend_code: int,
    ) -> Tuple[bool, int, Optional[str]]:
        """Agree across all global ranks on hierarchical SHM enablement, inter-node backend, and nonce."""
        import torch.distributed as dist

        if sync_group is None or not dist.is_available() or not dist.is_initialized():
            return local_enabled, local_backend_code, None

        vote = torch.tensor(
            [1 if local_enabled else 0, int(local_backend_code) if local_enabled else 0],
            dtype=torch.int32,
            device="cpu",
        )
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=sync_group)
        agreed_enabled = bool(vote[0].item())
        agreed_backend_code = int(vote[1].item())
        if not agreed_enabled or agreed_backend_code <= 0:
            return False, 0, None

        nonce_box: List[Optional[str]] = [f"{os.getpid()}_{time.monotonic_ns()}" if global_rank == 0 else None]
        dist.broadcast_object_list(nonce_box, src=0, group=sync_group)
        nonce = nonce_box[0]
        if not nonce:
            return False, 0, None
        return True, agreed_backend_code, str(nonce)

    def _ensure_multinode_shm_collectives_locked(self) -> None:
        """Initialize node-local SHM + hierarchical multi-node SHM+NCCL/Gloo collectives (caller holds lock)."""
        nnodes = int(getattr(self, "nnodes", 1))
        node_world_size = int(getattr(self, "node_world_size", 1))
        rank_in_node = int(getattr(self, "rank_in_node", 0))
        dp_size = int(getattr(self, "dp_size", 1))
        dp_size_in_node = int(getattr(self, "dp_size_in_node", 1))
        global_world_size = int(getattr(self, "global_world_size", nnodes * node_world_size))
        global_rank = int(getattr(self, "global_rank", rank_in_node))
        node_rank = int(
            getattr(getattr(self, "args", None), "node_rank", global_rank // max(1, node_world_size))
        )

        if nnodes <= 1 or dp_size <= 1 or node_world_size <= 1 or global_world_size != nnodes * node_world_size:
            self._shm_collectives_initialized = True
            return

        backend_pref = get_multinode_dp_sync_backend()
        local_enabled = (
            is_shm_node_collectives_enabled()
            and backend_pref != "disable"
            and bool(os.getenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID"))
        )

        from lightllm.distributed import dist_group_manager

        sync_group = getattr(dist_group_manager, "dp_control_group", None)
        if sync_group is None:
            self._shm_collectives_initialized = True
            return

        nccl_pg = getattr(dist_group_manager, "inter_node_dp_control_nccl_group", None)
        gloo_pg = getattr(dist_group_manager, "inter_node_dp_control_gloo_group", None)
        nccl_stream = getattr(dist_group_manager, "inter_node_dp_control_stream", None)
        leader_ranks = list(
            getattr(dist_group_manager, "inter_node_dp_control_leader_ranks", None)
            or [i * node_world_size for i in range(nnodes)]
        )

        if not local_enabled:
            local_backend_code = 0
        elif rank_in_node == 0:
            if backend_pref == "nccl" and nccl_pg is not None:
                local_backend_code = 2
            elif gloo_pg is not None:
                local_backend_code = 1
            else:
                local_backend_code = 0
        else:
            local_backend_code = 2 if backend_pref == "nccl" else 1

        agreed_enabled, agreed_backend_code, generation = self._agree_multinode_shm_startup(
            sync_group=sync_group,
            global_rank=global_rank,
            local_enabled=local_enabled,
            local_backend_code=local_backend_code,
        )
        if not agreed_enabled or agreed_backend_code <= 0:
            self._shm_collectives_initialized = True
            return

        inter_backend = "nccl" if agreed_backend_code == 2 else "gloo"
        inter_group = nccl_pg if inter_backend == "nccl" else gloo_pg
        inter_stream = nccl_stream if inter_backend == "nccl" else None

        created = []
        try:
            def _make_local(name: str, max_elems: int):
                coll = create_service_shm_collective(
                    name=name,
                    rank=rank_in_node,
                    world_size=node_world_size,
                    nnodes=nnodes,
                    dp_size_in_node=dp_size_in_node,
                    max_elems=max_elems,
                    generation=generation,
                    require_dp=False,
                    allow_multinode_local=True,
                )
                if coll is not None:
                    created.append(coll)
                return coll

            def _make_hier(name: str, max_elems: int):
                local_shm = create_service_shm_collective(
                    name=name,
                    rank=rank_in_node,
                    world_size=node_world_size,
                    nnodes=nnodes,
                    dp_size_in_node=dp_size_in_node,
                    max_elems=max_elems,
                    generation=generation,
                    require_dp=False,
                    allow_multinode_local=True,
                )
                if local_shm is None:
                    return None
                try:
                    hier = HierarchicalDpCollective(
                        local_shm,
                        nnodes=nnodes,
                        node_rank=node_rank,
                        inter_node_group=inter_group,
                        inter_node_backend=inter_backend,
                        nccl_stream=inter_stream,
                        leader_ranks=leader_ranks,
                    )
                except BaseException:
                    try:
                        local_shm.close(unlink=local_shm._is_creator)
                    except Exception:
                        pass
                    raise
                created.append(hier)
                return hier

            node_io = _make_local("node_io", max_elems=4)
            if node_io is None:
                self._shm_collectives_initialized = True
                return

            hier_elems = max(16, global_world_size * 4)
            dp_control = _make_hier("dp_control", max_elems=hier_elems)

            dp_kv_trans = None
            cross_dp_rematch_coll = None
            if getattr(getattr(self, "args", None), "enable_dp_prompt_cache_fetch", False) and dp_size_in_node > 1:
                dp_kv_trans = _make_local("dp_kv_trans", max_elems=4)
                want_xrem = bool(getattr(self, "enable_prefill_cross_dp_rematch", False))
                node_sync_group = getattr(self, "node_gloo_group", None)
                xrem_agreed = want_xrem
                has_node_dist = False
                if node_sync_group is not None:
                    import torch.distributed as dist

                    has_node_dist = dist.is_available() and dist.is_initialized()
                if has_node_dist:
                    xrem_flag = torch.tensor([1 if want_xrem else 0], dtype=torch.int32, device="cpu")
                    dist.all_reduce(xrem_flag, op=dist.ReduceOp.MIN, group=node_sync_group)
                    xrem_agreed = bool(xrem_flag.item())
                    self.enable_prefill_cross_dp_rematch = xrem_agreed
                if xrem_agreed:
                    max_cands = getattr(self, "_CROSS_DP_MAX_CANDIDATES_PER_DP", 8)
                    cross_dp_max_elems = max(64, 4 + 4 * max_cands, 2 + dp_size_in_node * max_cands)
                    if has_node_dist:
                        node_src_rank = node_rank * node_world_size
                        rank0_ok = torch.zeros(1, dtype=torch.int64, device="cpu")
                        if rank_in_node == 0:
                            try:
                                cross_dp_rematch_coll = _make_local("cross_dp_rematch", max_elems=cross_dp_max_elems)
                            except Exception:
                                cross_dp_rematch_coll = None
                            rank0_ok[0] = 1 if cross_dp_rematch_coll is not None else 0
                        dist.broadcast(rank0_ok, src=node_src_rank, group=node_sync_group)
                        if rank_in_node != 0 and int(rank0_ok[0].item()) == 1:
                            try:
                                cross_dp_rematch_coll = _make_local("cross_dp_rematch", max_elems=cross_dp_max_elems)
                            except Exception:
                                cross_dp_rematch_coll = None
                        attach_vote = torch.tensor(
                            [
                                1 if cross_dp_rematch_coll is not None else 0,
                                int(cross_dp_rematch_coll.max_elems) if cross_dp_rematch_coll is not None else 0,
                            ],
                            dtype=torch.int64,
                            device="cpu",
                        )
                        dist.all_reduce(attach_vote, op=dist.ReduceOp.MIN, group=node_sync_group)
                        if int(attach_vote[0].item()) == 0 or int(attach_vote[1].item()) < cross_dp_max_elems:
                            if cross_dp_rematch_coll is not None:
                                try:
                                    created.remove(cross_dp_rematch_coll)
                                except ValueError:
                                    pass
                                try:
                                    cross_dp_rematch_coll.close(unlink=cross_dp_rematch_coll._is_creator)
                                except Exception:
                                    pass
                                cross_dp_rematch_coll = None
                    else:
                        try:
                            cross_dp_rematch_coll = _make_local("cross_dp_rematch", max_elems=cross_dp_max_elems)
                        except Exception:
                            cross_dp_rematch_coll = None

            yoco_phase = None
            yoco_batcher = getattr(self, "yoco_phase_batcher", None)
            if yoco_batcher is not None:
                yoco_phase = _make_hier("yoco_phase", max_elems=hier_elems)

            decoder_sync = None
            model = getattr(self, "model", None)
            if model is not None and getattr(self, "run_mode", None) in ("prefill", "normal"):
                decoder_sync = _make_hier("decoder_sync", max_elems=8)

            dspark_plan = None
            planner = getattr(getattr(self, "spec_engine", None), "planner", None)
            if isinstance(planner, DSparkPlanner):
                dspark_plan = _make_hier("dspark_plan", max_elems=max(64, global_world_size * 4))

            tp_sched = None
            dp_world_size = int(getattr(self, "dp_world_size", 1) or 1)
            if 1 < dp_world_size <= node_world_size:
                rank_in_dp = int(getattr(self, "rank_in_dp", rank_in_node % dp_world_size))
                dp_rank_in_node = int(getattr(self, "dp_rank_in_node", rank_in_node // dp_world_size))
                tp_sched = create_service_shm_collective(
                    name=f"tp_sched_dp{dp_rank_in_node}",
                    rank=rank_in_dp,
                    world_size=dp_world_size,
                    nnodes=nnodes,
                    dp_size_in_node=dp_size_in_node,
                    max_elems=32,
                    generation=generation,
                    require_dp=False,
                    allow_multinode_local=True,
                )
                if tp_sched is not None:
                    created.append(tp_sched)
        except BaseException:
            for coll in created:
                try:
                    coll.close(unlink=coll._is_creator)
                except Exception:
                    pass
            raise

        self._shm_node_io = node_io
        self._shm_dp_control = dp_control
        self._shm_dp_kv_trans = dp_kv_trans
        self._shm_cross_dp_rematch = cross_dp_rematch_coll
        self._shm_yoco_phase = yoco_phase
        self._shm_decoder_sync = decoder_sync
        self._shm_dspark_plan = dspark_plan
        self._shm_tp_sched = tp_sched

        if yoco_batcher is not None and yoco_phase is not None:
            yoco_batcher._shm_collective = yoco_phase
        if model is not None and decoder_sync is not None:
            model._shm_dp_control = decoder_sync
        if isinstance(planner, DSparkPlanner) and dspark_plan is not None:
            self._bind_dspark_planner_shm(planner, dspark_plan)

        self._shm_collectives_initialized = True
        if global_rank == 0:
            active_names = [c.name for c in created]
            logger = getattr(self, "logger", None)
            if logger is not None:
                logger.info(
                    "Enabled hierarchical multi-node SHM+%s collectives "
                    "(nnodes=%d, node_world_size=%d, global_world_size=%d, generation=%s, groups=%s)",
                    inter_backend.upper(),
                    nnodes,
                    node_world_size,
                    global_world_size,
                    generation,
                    active_names,
                )

    @staticmethod
    def _bind_dspark_planner_shm(planner: DSparkPlanner, shm_coll) -> None:
        """Route DSparkPlanner int64/float64 DP sync collectives through lock-free SHM or HierarchicalDpCollective."""
        if not hasattr(planner, "_orig_shm_dp_sync_methods"):
            planner._orig_shm_dp_sync_methods = (
                planner.__dict__.get("_dp_sync_max_free_fill"),
                planner.__dict__.get("_dp_sync_simple"),
                planner.__dict__.get("_dp_sync_complex"),
            )
        planner._dp_sync_collective = shm_coll
        max_fill_buf = np.zeros(1, dtype=np.int64)
        simple_in = np.zeros(2, dtype=np.int64)
        simple_out = np.empty((shm_coll.world_size, 2), dtype=np.int64)
        bounds_buf = np.zeros(3, dtype=np.float64)

        def _shm_dp_sync_max_free_fill(*, group, local_bucket: int) -> int:
            if group is None:
                return int(local_bucket)
            max_fill_buf[0] = int(local_bucket)
            shm_coll.all_reduce_int64(max_fill_buf, op="max", out=max_fill_buf)
            return int(max_fill_buf[0])

        def _shm_dp_sync_simple(*, group, curve: List[int], local_best_q: int, req_num: int) -> int:
            simple_in[0] = int(local_best_q)
            simple_in[1] = int(req_num)
            shm_coll.all_gather_int64(simple_in, out=simple_out)
            choices = sorted(int(simple_out[r, 0]) for r in range(shm_coll.world_size))
            max_num_seqs = max(int(simple_out[r, 1]) for r in range(shm_coll.world_size))
            upper_median = choices[len(choices) // 2]
            minimum_q = max(upper_median, max_num_seqs)
            idx = bisect.bisect_left(curve, minimum_q)
            if idx < len(curve):
                return curve[idx]
            return minimum_q

        def _shm_dp_sync_complex(
            *,
            group,
            curve: List[int],
            local_best_q: int,
            req_num: int,
            expected: List[float],
            times: List[float],
        ) -> int:
            from lightllm.server.router.model_infer.mtp_speculative.planner.dspark import (
                _select_best_throughput_index,
            )

            bounds_buf[0] = -float(local_best_q)
            bounds_buf[1] = float(local_best_q)
            bounds_buf[2] = float(req_num)
            shm_coll.all_reduce_float64(bounds_buf, op="max", out=bounds_buf)
            min_best_q = int(round(-float(bounds_buf[0])))
            max_q = int(round(float(bounds_buf[1])))
            max_num_seqs = int(round(float(bounds_buf[2])))
            min_q = max(min_best_q, max_num_seqs)

            first = bisect.bisect_left(curve, min_q)
            last = bisect.bisect_right(curve, max_q)
            if first >= last:
                return max(max_q, min_q)
            if last - first == 1:
                return curve[first]

            max_chunk = max(1, int(shm_coll.max_elems))
            exp_list: List[float] = []
            time_list: List[float] = []
            for start in range(first, last, max_chunk):
                end = min(last, start + max_chunk)
                exp_list.extend(shm_coll.all_reduce_float64(expected[start:end], op="sum").tolist())
                time_list.extend(shm_coll.all_reduce_float64(times[start:end], op="max").tolist())
            best_offset = _select_best_throughput_index(exp_list, time_list)
            return curve[first + best_offset]

        planner._dp_sync_max_free_fill = _shm_dp_sync_max_free_fill
        planner._dp_sync_simple = _shm_dp_sync_simple
        planner._dp_sync_complex = _shm_dp_sync_complex

    def close_shm_collectives(self) -> None:
        """Close all attached SHM collectives and restore planner methods (rank 0 unlinks its own inode)."""
        host_l2 = getattr(self, "host_prefix_l2", None)
        if host_l2 is not None:
            try:
                host_l2.close()
            except Exception:
                pass
            self.host_prefix_l2 = None
        planner = getattr(getattr(self, "spec_engine", None), "planner", None)
        if planner is not None:
            planner._dp_sync_collective = None
        if planner is not None and hasattr(planner, "_orig_shm_dp_sync_methods"):
            orig_methods = planner._orig_shm_dp_sync_methods
            orig_max_fill = orig_methods[0]
            orig_simple = orig_methods[1]
            orig_complex = orig_methods[2] if len(orig_methods) > 2 else None
            if orig_max_fill is None:
                planner.__dict__.pop("_dp_sync_max_free_fill", None)
            else:
                planner._dp_sync_max_free_fill = orig_max_fill
            if orig_simple is None:
                planner.__dict__.pop("_dp_sync_simple", None)
            else:
                planner._dp_sync_simple = orig_simple
            if orig_complex is None:
                planner.__dict__.pop("_dp_sync_complex", None)
            else:
                planner._dp_sync_complex = orig_complex
            delattr(planner, "_orig_shm_dp_sync_methods")
        for attr in (
            "_shm_node_io",
            "_shm_dp_kv_trans",
            "_shm_cross_dp_rematch",
            "_shm_yoco_phase",
            "_shm_dp_control",
            "_shm_decoder_sync",
            "_shm_dspark_plan",
            "_shm_tp_sched",
        ):
            coll = getattr(self, attr, None)
            if coll is not None:
                try:
                    coll.close(unlink=coll._is_creator)
                except Exception:
                    pass
                setattr(self, attr, None)
        yoco_batcher = getattr(self, "yoco_phase_batcher", None)
        if yoco_batcher is not None:
            yoco_batcher._shm_collective = None
        model = getattr(self, "model", None)
        if model is not None:
            model._shm_dp_control = None
            model._prefetched_prefill_global_has_decoder = None
        self._shm_collectives_initialized = False

    def _try_read_new_reqs_normal(self):
        shm_io = getattr(self, "_shm_node_io", None)
        if shm_io is None:
            return super()._try_read_new_reqs_normal()

        tl = getattr(self, "prefill_timelog", None)
        t_start = time.perf_counter() if tl is not None else 0.0
        init_reqs_ms = 0.0
        cross_dp_rematch_ms = 0.0
        pd_kv_wait_ms = 0.0

        cross_dp_shm = getattr(self, "_cross_dp_epoch_shm", None)
        cross_dp_enabled = (
            getattr(self, "enable_prefill_cross_dp_rematch", False)
            and cross_dp_shm is not None
            and getattr(self, "dp_kv_shared_module", None) is not None
            and getattr(self, "dp_size_in_node", 1) > 1
            and getattr(g_infer_context, "is_hybrid_att_model", False)
            and g_infer_context.radix_cache is not None
        )
        # Publish newly-completed big-page prefixes before cross-DP epoch checks when cross-DP
        # rematch is active; otherwise defer to arrival batches with peer fetch enabled (or
        # _get_classed_reqs), avoiding a duplicate full-queue scan on normal no-arrival steps.
        progressive_published = False
        if cross_dp_enabled and getattr(self, "enable_prefill_progressive_radix_publish", False):
            self._progressive_publish_ready_reqs()
            progressive_published = True
        if cross_dp_enabled and self.is_master_in_dp:
            t_xscan = time.perf_counter() if tl is not None else 0.0
            cross_dp_shm.arr[self.dp_rank_in_node, 0] = getattr(g_infer_context, "radix_cache_insert_epoch", 0)
            cross_dp_shm.arr[self.dp_rank_in_node, 1] = self._count_unstarted_cross_dp_candidates()
            if tl is not None:
                cross_dp_rematch_ms += (time.perf_counter() - t_xscan) * 1000.0

        buf = getattr(self, "_shm_node_io_buf", None)
        if buf is None:
            buf = np.zeros(2, dtype=np.int64)
            self._shm_node_io_buf = buf

        if self.is_master_in_node:
            flags = 1 if self.shm_reqs_io_buffer.is_ready() else 0
            if cross_dp_enabled:
                t_xgate = time.perf_counter() if tl is not None else 0.0
                if self._should_trigger_cross_dp_rematch(cross_dp_shm):
                    flags |= 2
                if tl is not None:
                    cross_dp_rematch_ms += (time.perf_counter() - t_xgate) * 1000.0
            buf[0] = flags
            buf[1] = 1 if (self.is_pd_mode and self.shm_pd_trans_io_buffer.claim_ready()) else 0

        # Fuse reqs_ready/cross_dp_rematch flags + pd_trans_ready into one lock-free single-node SHM broadcast.
        shm_io.broadcast_int64(buf, src=0, out=buf)
        broadcast_flags = int(buf[0])
        reqs_ready = bool(broadcast_flags & 1)
        cross_dp_rematch = bool(broadcast_flags & 2) and cross_dp_enabled
        pd_trans_ready = bool(buf[1])
        node_bcast = getattr(self, "node_broadcast_tensor", None)
        if node_bcast is not None:
            node_bcast.fill_((1 if pd_trans_ready else 0) if self.is_pd_mode else broadcast_flags)

        if reqs_ready:
            if not progressive_published and getattr(self, "enable_prefill_progressive_radix_publish", False):
                self._progressive_publish_ready_reqs()
            t_init = time.perf_counter() if tl is not None else 0.0
            self._read_reqs_buffer_and_init_reqs()
            if tl is not None:
                init_reqs_ms = (time.perf_counter() - t_init) * 1000.0

        if cross_dp_rematch:
            self._cross_dp_global_epoch += 1
            t_xrem = time.perf_counter() if tl is not None else 0.0
            self._run_cross_dp_rematch()
            if tl is not None:
                cross_dp_rematch_ms += (time.perf_counter() - t_xrem) * 1000.0

        if self.is_pd_mode and pd_trans_ready:
            t_pd = time.perf_counter() if tl is not None else 0.0
            self._read_pd_trans_io_buffer_and_update_req_status()
            if tl is not None:
                pd_kv_wait_ms = (time.perf_counter() - t_pd) * 1000.0

        if tl is not None:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            if init_reqs_ms > 0.0:
                tl.record_phase("init_reqs_ms", init_reqs_ms)
            if cross_dp_rematch_ms > 0.0:
                tl.record_phase("cross_dp_rematch_ms", cross_dp_rematch_ms)
            if pd_kv_wait_ms > 0.0:
                tl.record_phase("pd_kv_wait_ms", pd_kv_wait_ms)
            router_wait_ms = max(0.0, total_ms - init_reqs_ms - cross_dp_rematch_ms - pd_kv_wait_ms)
            tl.record_phase("router_wait_ms", router_wait_ms)
        return

    def _compute_local_prefill_has_decoder(self, prefill_reqs: List[InferReq]) -> bool:
        """Compute whether this rank's prefill batch needs decoder layers (matches generic_pre_process)."""
        model = getattr(self, "model", None)
        if model is not None and getattr(model, "return_all_prompt_logics", False):
            return True
        if not prefill_reqs:
            return False
        if getattr(self, "disable_chunked_prefill", False):
            return True
        for req in prefill_reqs:
            if req.get_chuncked_input_token_len() >= req.get_cur_total_len():
                return True
        return False

    def _dp_all_reduce_req_presence(
        self, prefill_reqs: List[InferReq], decode_reqs: List[InferReq], allow_early_target: bool = False
    ) -> tuple[bool, bool, bool]:
        """All-reduce DP step control flags, fusing prefill local_has_decoder when SHM is active."""
        shm_ctrl = getattr(self, "_shm_dp_control", None)
        if shm_ctrl is None:
            self._last_prefill_global_has_decoder = None
            return super()._dp_all_reduce_req_presence(
                prefill_reqs=prefill_reqs,
                decode_reqs=decode_reqs,
                allow_early_target=allow_early_target,
            )

        buf = getattr(self, "_shm_dp_control_buf", None)
        if buf is None:
            buf = np.zeros(5, dtype=np.int64)
            self._shm_dp_control_buf = buf

        local_has_decoder = self._compute_local_prefill_has_decoder(prefill_reqs)
        buf[0] = 1 if prefill_reqs else 0
        buf[1] = 1 if decode_reqs else 0
        buf[2] = 1 if self.shutdown_requested.is_set() else 0
        buf[3] = 0 if allow_early_target else 1
        buf[4] = 1 if local_has_decoder else 0
        shm_ctrl.all_reduce_int64(buf, op="max", out=buf)

        dp_ctrl_tensor = getattr(self, "dp_control_tensor", None)
        if dp_ctrl_tensor is not None:
            dp_ctrl_tensor[0] = int(buf[0])
            dp_ctrl_tensor[1] = int(buf[1])
            dp_ctrl_tensor[2] = int(buf[2])
            dp_ctrl_tensor[3] = int(buf[3])
        self._last_prefill_global_has_decoder = bool(buf[4])
        return bool(buf[0]), bool(buf[1]), not bool(buf[3])

    def init_spec_engine(self):
        engine_kwargs = dict(
            backend=self,
            spec_mode=self.args.mtp_mode,
            enable_dynmaic_mtp=self.args.mtp_dynamic_verify,
        )
        # 非 overlap DP 与普通后端复用同一个 SpecEngine。
        self.spec_engine = SpecEngine(
            backend=self,
            spec_mode=self.args.mtp_mode,
            enable_dynmaic_mtp=self.args.mtp_dynamic_verify,
        )

        self.dp_overlap_spec_engine = None
        if self.enable_prefill_microbatch_overlap or self.enable_decode_microbatch_overlap:
            self.dp_overlap_spec_engine = DPOverlapSpecEngine(
                **engine_kwargs,
                common_engine=self.spec_engine,
            )
        self.prefill_draft_engine = (
            self.dp_overlap_spec_engine if self.enable_prefill_microbatch_overlap else self.spec_engine
        )
        self.decode_draft_engine = (
            self.dp_overlap_spec_engine if self.enable_decode_microbatch_overlap else self.spec_engine
        )
        if (
            getattr(self, "run_mode", None) in ("decode", "normal")
            and self.args.mtp_mode == "dspark"
            and not self.enable_decode_microbatch_overlap
            and not getattr(self.args, "enable_prefill_eplb", False)
            and not getattr(self.args, "enable_prefill_decode_mixed", False)
            and os.getenv("LIGHTLLM_DSPARK_QUEUE_NEXT_TARGET") == "1"
        ):
            self._enable_dspark_target_queue()
        run_mode = getattr(self, "run_mode", None)
        if run_mode == "decode":
            self._configure_decode_gc()
        elif run_mode == "prefill":
            self._configure_prefill_gc()
        return

    def _configure_decode_gc(self) -> None:
        from lightllm.utils.gc_utils import configure_process_gc

        configure_process_gc(
            process_label="model_infer_decode",
            rank=getattr(self, "global_rank", None),
            freeze=(os.getenv("LIGHTLLM_DISABLE_GC_FREEZE", "0") != "1"),
        )
        self._decode_gc_cb_installed = True

    def _configure_prefill_gc(self) -> None:
        from lightllm.utils.gc_utils import configure_process_gc

        configure_process_gc(
            process_label="model_infer_prefill",
            rank=getattr(self, "global_rank", None),
            freeze=(os.getenv("LIGHTLLM_DISABLE_GC_FREEZE", "0") != "1"),
        )
        self._prefill_gc_cb_installed = True

    def _enable_dspark_target_queue(self):
        from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel

        if self.args.mtp_mode != "dspark":
            raise ValueError("Early target submission requires DSpark speculative mode")
        if not isinstance(self.model, DeepseekV41TpPartModel) or self.model.graph is None:
            raise ValueError("Early target submission requires DeepSeek-V4.1 CUDA graphs")
        if self.args.enable_prefill_eplb or self.args.enable_prefill_decode_mixed:
            raise ValueError("Early target submission requires separate prefill and fixed expert placement")
        self.queue_dspark_target = True
        self.dspark_eos_ids = torch.tensor(self.eos_id, dtype=torch.int64, device="cuda")

    def _run_two_phase_cross_dp_kv_fetch(
        self,
        reqs: List[Tuple],
        current_dp_reqs: List[Tuple],
    ) -> None:
        """Two-phase probe-then-materialize cross-DP KV fetch for hybrid attention models.

        Phase 1 materializes only this DP replica's owned requests and runs a zero-alloc
        read-only radix probe for foreign requests, publishing to dedicated Phase-1 SHM arrays.
        When no request has a strictly longer peer prefix (96-98% of steps), exits after a single
        SHM barrier with zero foreign InferReq allocations, SHM mmaps, CUDA kernels, or _filter calls.
        Phase 2 materializes only the selected source requests on their winning source DP replicas,
        coordinates errors and per-shard owner acceptance before mutating any owner, and executes
        kv_trans strictly for shard-agreed transfers.
        """
        import torch.distributed as dist

        dp_mod = self.dp_kv_shared_module
        dp_rank_in_node = self.dp_rank_in_node
        rank_in_node = int(getattr(self, "rank_in_node", dp_rank_in_node))
        fenced_overlap = False
        if current_dp_reqs and self.support_overlap and torch.cuda.is_available():
            torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())
            fenced_overlap = True

        owner_error: Optional[BaseException] = None
        probe_error: Optional[BaseException] = None
        local_by_id = {}
        try:
            local_infer_reqs = g_infer_context.add_reqs(current_dp_reqs, init_prefix_cache=True) if current_dp_reqs else []
            local_by_id = {req.req_id: req for req in local_infer_reqs}
        except BaseException as exc:
            owner_error = exc

        probed_lens: Optional[List[int]] = None
        if owner_error is None and getattr(self, "is_master_in_dp", True):
            probed_lens = []
            try:
                for req_tuple in reqs:
                    r_id, r_index, multimodal_params, owner_dp = req_tuple
                    if owner_dp == dp_rank_in_node:
                        req_obj = local_by_id[r_id]
                        if g_infer_context.is_shm_req_cross_dp_fetch_eligible(req_obj.shm_req):
                            probed_lens.append(int(req_obj.cur_kv_len))
                        else:
                            probed_lens.append(-1)
                    else:
                        probed_len, eligible = g_infer_context.probe_hybrid_prefix_len_fast(r_index, multimodal_params)
                        probed_lens.append(int(probed_len) if eligible else -1)
            except Exception as exc:
                probe_error = exc
                probed_lens = [0] * len(reqs)

        req_mgr = getattr(g_infer_context, "req_manager", None)
        req_pool = getattr(req_mgr, "req_list", None) if req_mgr is not None else None
        free_req_slots = int(req_pool.can_alloc_size) if req_pool is not None else 0
        att_mgr = getattr(g_infer_context, "att_state_manager", None)
        big_alloc = getattr(att_mgr, "bounded_att_big_page_allocator", None) if att_mgr is not None else None
        free_big_pages = int(big_alloc.free_count) if big_alloc is not None else (1 << 30)
        can_alloc_fn = getattr(g_infer_context, "get_can_alloc_token_num", None)
        can_alloc_tokens = (
            int(can_alloc_fn()) if (att_mgr is not None and callable(can_alloc_fn)) else (1 << 30)
        )
        error_flag = 2 if owner_error is not None else (1 if probe_error is not None else 0)

        dp_mod.publish_phase1_probe(
            probed_lens,
            rank_in_node=rank_in_node,
            free_req_slots=free_req_slots,
            free_big_pages=free_big_pages,
            error_flag=error_flag,
            can_alloc_tokens=can_alloc_tokens,
        )
        dp_mod.sync_node_barrier()

        max_error, candidates = dp_mod.select_phase1_candidates(reqs)
        if max_error == 2:
            if local_by_id:
                g_infer_context._filter(
                    finished_request_ids=list(local_by_id.keys()),
                    modify_shm_finish_state=False,
                )
            if owner_error is not None:
                raise owner_error
            raise RuntimeError("Peer DP rank failed owner request admission during two-phase _init_reqs")
        if max_error != 0:
            if probe_error is not None:
                self.logger.warning(
                    "Skipping cross-DP initial fetch after foreign probe error: %r",
                    probe_error,
                )
            return
        if not candidates:
            return

        # Phase 2: materialize ONLY winning source candidates on their source DP replicas.
        temp_src_req_ids: List[int] = []
        cand_reqs: List[Optional[InferReq]] = []
        phase2_error: Optional[Exception] = None
        try:
            need_src_materialize = any(src_dp == dp_rank_in_node for _, _, _, src_dp in candidates)
            if need_src_materialize and not fenced_overlap and self.support_overlap and torch.cuda.is_available():
                torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())
                fenced_overlap = True

            try:
                for _, req_tuple, owner_dp, src_dp in candidates:
                    r_id = req_tuple[0]
                    if owner_dp == dp_rank_in_node:
                        cand_reqs.append(local_by_id[r_id])
                    elif src_dp == dp_rank_in_node:
                        added = g_infer_context.add_reqs([req_tuple], init_prefix_cache=True)
                        temp_src_req_ids.append(r_id)
                        cand_reqs.append(added[0])
                    else:
                        cand_reqs.append(None)
                dp_mod.fill_candidate_reqs_info(cand_reqs)
            except Exception as exc:
                phase2_error = exc

            dp_mod.shared_phase2_status.arr[rank_in_node] = 1 if phase2_error is not None else 0
            dp_mod.sync_node_barrier()

            if bool((dp_mod.shared_phase2_status.arr[: dp_mod.node_world_size] != 0).any()):
                if phase2_error is not None:
                    self.logger.warning(
                        "Skipping cross-DP initial fetch after Phase-2 source/descriptor error: %r",
                        phase2_error,
                    )
                return

            agreed_accept = dp_mod.vote_phase2_candidate_acceptance(
                cand_reqs,
                candidates,
                rank_in_node=rank_in_node,
            )
            if not any(agreed_accept):
                return

            staged_allocs: List = []
            transfer_tasks: List = []
            prepared_batches = None
            stage_error: Optional[Exception] = None
            try:
                transfer_tasks = dp_mod.build_accepted_kv_trans_tasks(
                    cand_reqs,
                    candidates,
                    agreed_accept,
                    staged_allocs=staged_allocs,
                )
                participating_reqs = [
                    req for req, accepted in zip(cand_reqs, agreed_accept) if accepted and req is not None
                ]
                if participating_reqs:
                    self._copy_req_token_indexes_to_gpu(participating_reqs)
                # Pre-allocate local index buffers and stage local dst_token_indices before the
                # rollback barrier; remote IPC src_token_indices are only read inside kv_trans()
                # after dist.barrier(group=self.node_nccl_group).
                if transfer_tasks and hasattr(dp_mod, "prepare_kv_trans_batches"):
                    prepared_batches = dp_mod.prepare_kv_trans_batches(transfer_tasks)
            except Exception as exc:
                stage_error = exc

            dp_mod.shared_phase2_status.arr[rank_in_node] = 1 if stage_error is not None else 0
            dp_mod.sync_node_barrier()

            if bool((dp_mod.shared_phase2_status.arr[: dp_mod.node_world_size] != 0).any()):
                if staged_allocs:
                    dp_mod.rollback_staged_kv_trans_allocs(staged_allocs)
                if stage_error is not None:
                    self.logger.warning(
                        "Skipping cross-DP initial fetch after Phase-2 staging/upload error: %r",
                        stage_error,
                    )
                return

            if self.support_overlap and torch.cuda.is_available():
                torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())
            dist.barrier(group=self.node_nccl_group)
            kv_trans_t0 = (
                time.perf_counter()
                if (transfer_tasks and getattr(self, "prefill_timelog", None) is not None)
                else 0.0
            )
            kv_trans_committed = False
            try:
                import inspect

                if prepared_batches is not None and "prepared_batches" in inspect.signature(dp_mod.kv_trans).parameters:
                    dp_mod.kv_trans(trans_tasks=transfer_tasks, prepared_batches=prepared_batches)
                else:
                    dp_mod.kv_trans(trans_tasks=transfer_tasks)
                kv_trans_committed = True
            finally:
                if self.support_overlap and torch.cuda.is_available():
                    g_infer_context.get_overlap_stream().wait_stream(torch.cuda.current_stream())
                if not kv_trans_committed and staged_allocs:
                    dp_mod.rollback_staged_kv_trans_allocs(staged_allocs)
            if transfer_tasks and getattr(self, "prefill_timelog", None) is not None:
                self.prefill_timelog.record_kv_trans((time.perf_counter() - kv_trans_t0) * 1000.0)
        finally:
            if temp_src_req_ids:
                g_infer_context._filter(
                    finished_request_ids=temp_src_req_ids,
                    modify_shm_finish_state=False,
                )

    def _init_reqs(self, reqs: List[Tuple]):
        if not self.args.enable_dp_prompt_cache_fetch:
            return super()._init_reqs(reqs)

        dp_rank_in_node = self.dp_rank_in_node
        current_dp_reqs = [req for req in reqs if req[3] == dp_rank_in_node]
        other_dp_reqs = [req for req in reqs if req[3] != dp_rank_in_node]

        dp_mod = getattr(self, "dp_kv_shared_module", None)
        max_chunk = int(getattr(dp_mod, "max_req_num", 0) or 0) if dp_mod is not None else 0
        can_two_phase = (
            getattr(g_infer_context, "is_hybrid_att_model", False)
            and getattr(g_infer_context, "radix_cache", None) is not None
            and getattr(g_infer_context, "shm_req_manager", None) is not None
            and dp_mod is not None
            and getattr(dp_mod, "shared_probe_kv_lens", None) is not None
            and getattr(dp_mod, "shared_probe_status", None) is not None
            and getattr(dp_mod, "shared_phase2_status", None) is not None
            and getattr(dp_mod, "shared_phase2_accept", None) is not None
            and max_chunk > 0
        )
        if can_two_phase:
            admitted_local_ids: List[int] = []
            try:
                for start in range(0, len(reqs), max_chunk):
                    chunk = reqs[start : start + max_chunk]
                    chunk_local = [r for r in chunk if r[3] == dp_rank_in_node]
                    self._run_two_phase_cross_dp_kv_fetch(reqs=chunk, current_dp_reqs=chunk_local)
                    admitted_local_ids.extend(e[0] for e in chunk_local)
            except BaseException:
                if admitted_local_ids:
                    g_infer_context._filter(
                        finished_request_ids=admitted_local_ids,
                        modify_shm_finish_state=False,
                    )
                raise
            req_ids = [e[0] for e in current_dp_reqs]
            if self.args.enable_cpu_cache:
                self._load_cpu_cache_to_reqs(req_ids=req_ids)
            return req_ids

        if self.support_overlap and torch.cuda.is_available():
            # Ensure local prefix-cache restore_state on default_stream waits for prior
            # save_hybrid_state_to_cache on overlap_stream.
            torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())
        infer_reqs = g_infer_context.add_reqs(reqs, init_prefix_cache=True)
        req_dp_ranks = [req[3] for req in reqs]
        self.dp_kv_shared_module.fill_reqs_info(reqs=infer_reqs)
        transfer_tasks = self.dp_kv_shared_module.build_shared_kv_trans_tasks(
            reqs=infer_reqs, req_dp_ranks=req_dp_ranks
        )
        import torch.distributed as dist

        shm_kv = getattr(self, "_shm_dp_kv_trans", None)
        if shm_kv is not None:
            vote_buf = getattr(self, "_shm_kv_trans_vote_buf", None)
            if vote_buf is None:
                vote_buf = np.zeros(1, dtype=np.int64)
                self._shm_kv_trans_vote_buf = vote_buf
            vote_buf[0] = 1 if transfer_tasks else 0
            shm_kv.all_reduce_int64(vote_buf, op="max", out=vote_buf)
            has_any_transfer = bool(vote_buf[0])
        else:
            gloo_group = getattr(self, "node_gloo_group", None)
            if gloo_group is not None:
                vote = getattr(self, "_dp_kv_trans_vote_tensor", None)
                if vote is None:
                    vote = torch.zeros(1, dtype=torch.int32, device="cpu")
                    self._dp_kv_trans_vote_tensor = vote
                vote[0] = 1 if transfer_tasks else 0
                dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=gloo_group)
                has_any_transfer = bool(vote.item())
            else:
                has_any_transfer = True

        if has_any_transfer:
            # Publish GPU req-to-token indices on default stream and fence every peer GPU's
            # overlap_stream before any rank starts cross-GPU P2P reads in kv_trans.
            self._copy_req_token_indexes_to_gpu(infer_reqs)
            if self.support_overlap and torch.cuda.is_available():
                torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())
            dist.barrier(group=self.node_nccl_group)
            kv_trans_t0 = (
                time.perf_counter()
                if (transfer_tasks and getattr(self, "prefill_timelog", None) is not None)
                else 0.0
            )
            self.dp_kv_shared_module.kv_trans(trans_tasks=transfer_tasks)
            if self.support_overlap and torch.cuda.is_available():
                g_infer_context.get_overlap_stream().wait_stream(torch.cuda.current_stream())
            if transfer_tasks and getattr(self, "prefill_timelog", None) is not None:
                self.prefill_timelog.record_kv_trans((time.perf_counter() - kv_trans_t0) * 1000.0)

        # other_dp_reqs 只是为本 DP 做完 prefix cache / KV 拉取后的临时本地对象，
        # 真正推理仍在其归属 DP 上进行。这里仅清理本 DP 的 InferReq 与 KV 引用，
        # 不能写 shm_infer_released / final token metadata，否则会误把归属 DP
        # 上尚未结束的请求标记为已完成。所以设置 modify_shm_finish_state 为 False。
        g_infer_context._filter(
            finished_request_ids=[req[0] for req in other_dp_reqs],
            modify_shm_finish_state=False,
        )

        req_ids = [e[0] for e in current_dp_reqs]

        if self.args.enable_cpu_cache:
            self._load_cpu_cache_to_reqs(req_ids=req_ids)

        return req_ids

    def _poll_eplb_manager(self) -> None:
        eplb_manager = getattr(self.model, "eplb_manager", None)
        if eplb_manager is None:
            return
        if self.support_overlap and (eplb_manager.in_flight or eplb_manager.evaluation_in_flight):
            g_infer_context.get_overlap_stream().synchronize()
        eplb_manager.poll()

    def infer_loop(self):
        torch.cuda.set_device(get_current_device_id())
        init_gate = getattr(self, "_shm_init_gate", None)
        if init_gate is not None:
            init_gate.wait()
        if self.inference_stopped.is_set():
            return
        self._ensure_shm_collectives()
        timelog = getattr(self, "decode_timelog", None)
        try:
            while True:
                event_pack = self.overlap_event_manager.get_overlap_event_pack()
                if not self.support_overlap:
                    event_pack._close_overlap()

                if timelog is not None:
                    timelog.reset_cpu_phases()
                    t_phase = time.perf_counter()
                prefill_tl = getattr(self, "prefill_timelog", None)
                t_ovlp = time.perf_counter() if prefill_tl is not None else 0.0
                event_pack.wait_to_forward()
                if timelog is not None:
                    timelog.add_cpu_phase("router_wait_ms", (time.perf_counter() - t_phase) * 1000.0)
                if prefill_tl is not None:
                    prefill_tl.record_phase("overlap_wait_ms", (time.perf_counter() - t_ovlp) * 1000.0)

                if self.inference_stopped.is_set():
                    # Release the preceding thread's final handoff without issuing
                    # another collective or submitting more GPU work.
                    event_pack.notify_post_handle_event.set()
                    event_pack.notify_pre_post_handle_event.set()
                    return

                queued_target = self.queued_dspark_target
                self.queued_dspark_target = None
                leased_req_indices = frozenset()
                if self.queue_dspark_target:
                    # Wait for the previous publication before reading or
                    # classifying requests so the next step sees finalized lengths.
                    if timelog is not None:
                        t_phase = time.perf_counter()
                    event_pack.notify_post_handle_and_wait_pre_post_handle()
                    if timelog is not None:
                        timelog.add_cpu_phase("router_wait_ms", (time.perf_counter() - t_phase) * 1000.0)
                if queued_target is not None:
                    leased_req_indices = frozenset(req.req_idx for req in queued_target.requests)

                # EPLB polling performs collectives and may commit weights, so keep all ranks ordered before normal
                # collectives/forward.
                if timelog is not None:
                    t_phase = time.perf_counter()
                self._poll_eplb_manager()

                self._try_read_new_reqs()
                if timelog is not None:
                    timelog.add_cpu_phase("init_reqs_ms", (time.perf_counter() - t_phase) * 1000.0)

                yoco_phase_batcher = getattr(self, "yoco_phase_batcher", None)
                yoco_phase_select_fn = None
                pack_finals_on_decoder = False
                if yoco_phase_batcher is not None:
                    from lightllm.distributed import dist_group_manager

                    pack_finals_on_decoder = bool(getattr(yoco_phase_batcher, "pack_finals_on_decoder", False))

                    def _select_yoco_phase(post_ready_reqs, deferred_ids):
                        local_stats = yoco_phase_batcher.summarize_local_ready_reqs(
                            None,
                            (),
                            no_decode=self.classed_req_no_decode,
                            strict_prefill=self.classed_req_strict_prefill,
                            batch_max_tokens=getattr(self, "batch_max_tokens", None),
                            ready_reqs=post_ready_reqs,
                            deferred_req_ids=deferred_ids,
                        )
                        t_yoco = time.perf_counter() if prefill_tl is not None else 0.0
                        enc_only = yoco_phase_batcher.select_encoder_only_weighted(
                            local_stats=local_stats,
                            dp_control_group=dist_group_manager.dp_control_group,
                            is_master_in_dp=self.is_master_in_dp,
                        )
                        barrier_ms = (time.perf_counter() - t_yoco) * 1000.0 if prefill_tl is not None else 0.0
                        if prefill_tl is not None:
                            prefill_tl.record_phase("dp_barrier_ms", barrier_ms)
                        return enc_only, barrier_ms

                    yoco_phase_select_fn = _select_yoco_phase

                if timelog is not None:
                    t_phase = time.perf_counter()
                prefill_reqs, decode_reqs, prefill_tokens = self._get_classed_reqs(
                    no_decode=self.classed_req_no_decode,
                    strict_prefill=self.classed_req_strict_prefill,
                    recover_paused=self.control_state_machine.try_recover_paused_reqs(),
                    leased_req_indices=leased_req_indices,
                    yoco_phase_select_fn=yoco_phase_select_fn,
                    pack_finals_on_decoder=pack_finals_on_decoder,
                )

                is_dynamic_queue = self.queue_dspark_target and getattr(
                    getattr(self, "args", None), "mtp_dynamic_verify", False
                )
                next_spec_plan = None
                if is_dynamic_queue:
                    width = self.args.mtp_step + 1
                    next_spec_plan = self.spec_engine.planner.plan_next_queued(
                        decode_reqs=decode_reqs,
                        origin_batch_size=len(decode_reqs) * width,
                    )
                    reservations, local_queue_veto = self._plan_next_dspark_kv(
                        decode_reqs,
                        planned_rows=next_spec_plan.dynamic_batch_size,
                    )
                else:
                    reservations, local_queue_veto = (
                        self._plan_next_dspark_kv(decode_reqs) if self.queue_dspark_target else (None, None)
                    )
                t_bar = time.perf_counter() if prefill_tl is not None else 0.0
                has_prefill, has_decode, allow_early_target = self._dp_all_reduce_req_presence(
                    prefill_reqs=prefill_reqs, decode_reqs=decode_reqs, allow_early_target=reservations is not None
                )
                if prefill_tl is not None:
                    prefill_tl.record_phase("dp_barrier_ms", (time.perf_counter() - t_bar) * 1000.0)

                stop = bool(self.dp_control_tensor[2])
                queue_next = allow_early_target and has_decode and not (stop or has_prefill)
                if self.queue_dspark_target and timelog is not None and has_decode:
                    if queue_next:
                        decision = "queued"
                    elif stop:
                        decision = "shutdown"
                    elif has_prefill:
                        decision = "prefill"
                    else:
                        decision = local_queue_veto or "peer_veto"
                    counts = timelog.dspark_queue_decisions
                    counts[decision] = counts.get(decision, 0) + 1
                if queue_next:
                    for req, tokens in zip(decode_reqs, reservations):
                        if tokens:
                            req.alloc_kv_mem(tokens)
                if timelog is not None:
                    timelog.add_cpu_phase("dp_sync_ms", (time.perf_counter() - t_phase) * 1000.0)
                if queued_target is not None:
                    # Consume the same pending graph on every rank. A prefill
                    # decision or shutdown prevents issuing its successor.
                    self.control_state_machine.select_run_way(has_prefill=False, has_decode=True)
                    next_reqs = decode_reqs if queue_next else None
                    g_infer_context.get_overlap_stream().wait_stream(torch.cuda.current_stream())
                    pending_reqs = self._compact_queued_dspark_target(queued_target)
                    if is_dynamic_queue:
                        self.decode_mtp(
                            event_pack,
                            pending_reqs,
                            queued_target=queued_target,
                            next_reqs=next_reqs,
                            next_spec_plan=next_spec_plan if queue_next else None,
                        )
                    else:
                        self.decode_mtp(event_pack, pending_reqs, queued_target=queued_target, next_reqs=next_reqs)
                    continue

                if stop:
                    # Carry stop to every rank in the existing control collective.
                    self.inference_stopped.set()
                    event_pack.notify_forward_event.set()
                    event_pack.notify_pre_post_handle()
                    return

                run_way = self.control_state_machine.select_run_way(
                    has_prefill=has_prefill,
                    has_decode=has_decode,
                )

                if run_way.is_prefill():
                    # 进行一次流同步，保证 _try_read_new_reqs 中的一些算子操作，必然已经完成。
                    # 防止后续的推理流程读取到显存中可能存在错误的数据。
                    g_infer_context.get_overlap_stream().wait_stream(torch.cuda.current_stream())
                    self.processed_prefill_tokens += prefill_tokens
                    prefill_timelog = getattr(self, "prefill_timelog", None)
                    model = getattr(self, "model", None)
                    fused_has_decoder = (
                        self._last_prefill_global_has_decoder
                        if (
                            getattr(self, "_last_prefill_global_has_decoder", None) is not None
                            and getattr(self, "dp_size", 1) > 1
                            and getattr(getattr(self, "args", None), "enable_ep_moe", False)
                            and not getattr(self, "enable_prefill_microbatch_overlap", False)
                            and model is not None
                        )
                        else None
                    )
                    prefill_kwargs = {}
                    if fused_has_decoder is not None:
                        # Scoped strictly to model.forward() inside prefill_* (before
                        # notify_forward_and_wait_post_handle) so the overlap thread
                        # can never clear a successor batch's prefetched decoder vote.
                        prefill_kwargs["prefetched_global_has_decoder"] = fused_has_decoder
                    if prefill_timelog is not None:
                        from lightllm.distributed import dist_group_manager

                        timelog_ctx = prefill_timelog.begin(
                            local_tokens=prefill_tokens,
                            dp_control_group=dist_group_manager.dp_control_group,
                            shm_collective=getattr(self, "_shm_dp_control", None),
                        )
                        self.prefill(
                            event_pack=event_pack,
                            prefill_reqs=prefill_reqs,
                            timelog_ctx=timelog_ctx,
                            **prefill_kwargs,
                        )
                    else:
                        self.prefill(
                            event_pack=event_pack,
                            prefill_reqs=prefill_reqs,
                            **prefill_kwargs,
                        )
                    continue
                elif run_way.is_decode():
                    # 进行一次流同步，保证 _try_read_new_reqs 中的一些算子操作，必然已经完成。
                    # 防止后续的推理流程读取到显存中可能存在错误的数据。
                    g_infer_context.get_overlap_stream().wait_stream(torch.cuda.current_stream())
                    if queue_next:
                        if is_dynamic_queue:
                            self.decode_mtp(
                                event_pack=event_pack,
                                decode_reqs=decode_reqs,
                                next_reqs=decode_reqs,
                                next_spec_plan=next_spec_plan,
                            )
                        else:
                            self.decode_mtp(
                                event_pack=event_pack,
                                decode_reqs=decode_reqs,
                                next_reqs=decode_reqs,
                            )
                    else:
                        self.decode(
                            event_pack=event_pack,
                            decode_reqs=decode_reqs,
                        )
                    continue
                elif run_way.is_pass():
                    t_pass_ovlp = time.perf_counter() if prefill_tl is not None else 0.0
                    if not self.queue_dspark_target:
                        event_pack.notify_post_handle_and_wait_pre_post_handle()
                    event_pack.notify_forward_and_wait_post_handle()
                    event_pack.notify_pre_post_handle()
                    if prefill_tl is not None:
                        prefill_tl.record_phase("overlap_wait_ms", (time.perf_counter() - t_pass_ovlp) * 1000.0)
                    # 没有请求时少占 CPU；还有请求时短睡，避免挡住下一轮调度。
                    has_queued_reqs = len(g_infer_context.infer_req_ids) > 0
                    sleep_seconds = 0.001 if has_queued_reqs else 0.02
                    t_sleep = time.perf_counter() if prefill_tl is not None else 0.0
                    time.sleep(sleep_seconds)
                    if prefill_tl is not None:
                        prefill_tl.record_phase(
                            "pd_kv_wait_ms" if has_queued_reqs else "router_wait_ms",
                            (time.perf_counter() - t_sleep) * 1000.0,
                        )
                    continue

        except BaseException as e:
            self.logger.exception(str(e))
            raise e

    def _read_prefill_radix_stats(self) -> dict:
        """Pure-CPU O(1) radix/allocator/L2 snapshot for PrefillTimeLog (zero GPU syncs)."""
        radix_free_toks = None
        radix_cached_toks = None
        radix_evicted_total = None
        att_mgr = getattr(g_infer_context, "att_state_manager", None)
        allocator = getattr(att_mgr, "full_att_allocator", None) if att_mgr is not None else None
        if allocator is not None:
            free_sz = getattr(allocator, "can_use_mem_size", None)
            if free_sz is not None:
                radix_free_toks = int(free_sz)
        radix_cache = getattr(g_infer_context, "radix_cache", None)
        if radix_cache is not None:
            get_total = getattr(radix_cache, "get_tree_total_tokens_num", None)
            if callable(get_total):
                radix_cached_toks = int(get_total())
            evicted = getattr(radix_cache, "evicted_tokens_total", None)
            if evicted is not None:
                radix_evicted_total = int(evicted)
        l2_stats = None
        host_l2 = getattr(self, "host_prefix_l2", None)
        if host_l2 is not None:
            get_snap = getattr(host_l2, "get_telemetry_snapshot", None)
            if callable(get_snap):
                l2_stats = get_snap()
        return {
            "radix_free_toks": radix_free_toks,
            "radix_cached_toks": radix_cached_toks,
            "radix_evicted_total": radix_evicted_total,
            "l2_stats": l2_stats,
        }

    def _forward_prefill_with_fused_decoder_vote(
        self,
        model_input: ModelInput,
        prefetched_global_has_decoder: Optional[bool],
    ) -> ModelOutput:
        """Run model.forward() with a token-stamped prefetched decoder vote, cleared before overlap handoff."""
        if prefetched_global_has_decoder is None:
            return self.model.forward(model_input)
        stamped = (object(), bool(prefetched_global_has_decoder))
        self.model._prefetched_prefill_global_has_decoder = stamped
        try:
            return self.model.forward(model_input)
        finally:
            if getattr(self.model, "_prefetched_prefill_global_has_decoder", None) is stamped:
                self.model._prefetched_prefill_global_has_decoder = None

    def prefill_normal(
        self,
        event_pack: OverlapEventPack,
        prefill_reqs: List[InferReq],
        timelog_ctx=None,
        prefetched_global_has_decoder: Optional[bool] = None,
    ):
        tl = self.prefill_timelog
        t_prep = time.perf_counter() if tl is not None else 0.0
        model_input, run_reqs = prepare_prefill_inputs(prefill_reqs, is_chuncked_mode=not self.disable_chunked_prefill)
        if tl is not None:
            tl.record_phase("prepare_ms", (time.perf_counter() - t_prep) * 1000.0, ctx=timelog_ctx)
        run_reqs_num = len(run_reqs)
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if tl is not None:
                tl.mark("round_start", ctx=timelog_ctx)
                tl.mark("forward_start", ctx=timelog_ctx)
            model_output = self._forward_prefill_with_fused_decoder_vote(
                model_input, prefetched_global_has_decoder
            )
            # Capture step-local skip_decoder BEFORE overlap handoff so the successor
            # thread's forward cannot overwrite _last_prefill_skip_decoder before tl.finish().
            step_skip_decoder = bool(getattr(self.model, "_last_prefill_skip_decoder", False))
            if tl is not None:
                tl.mark("forward_end", ctx=timelog_ctx)
            self._capture_prompt_logprobs_if_needed(model_input, run_reqs, model_output.prompt_logics)

        # 第二阶段
        t_ovlp = time.perf_counter() if tl is not None else 0.0
        event_pack.notify_post_handle_and_wait_pre_post_handle()
        if tl is not None:
            tl.record_phase("overlap_wait_ms", (time.perf_counter() - t_ovlp) * 1000.0, ctx=timelog_ctx)

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if run_reqs_num > 0:
                (
                    _,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                    output_topk_logprobs,
                ) = self._sample_and_scatter_token(
                    logits=model_output.logits,
                    b_req_idx=model_input.b_req_idx,
                    b_mtp_index=model_input.b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=True,
                    b_prefill_has_output_cpu=model_input.b_prefill_has_output_cpu,
                )
                g_infer_context.save_hybrid_state_to_cache(
                    b_req_idx=model_input.b_req_idx,
                    reqs=run_reqs,
                )
                self._sync_prefill_cp_replica_writes(model_output.logits.device)
                if tl is not None:
                    tl.mark("round_end", ctx=timelog_ctx)
                sync_event = torch.cuda.Event()
                sync_event.record()
            elif tl is not None:
                tl.mark("round_end", ctx=timelog_ctx)

        if run_reqs_num > 0:
            t_pre_post = time.perf_counter() if tl is not None else 0.0
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=not self.disable_chunked_prefill)
            if tl is not None:
                tl.record_phase("post_handle_ms", (time.perf_counter() - t_pre_post) * 1000.0, ctx=timelog_ctx)

            # 第三阶段
            t_ovlp2 = time.perf_counter() if tl is not None else 0.0
            event_pack.notify_forward_and_wait_post_handle()
            if tl is not None:
                tl.record_phase("overlap_wait_ms", (time.perf_counter() - t_ovlp2) * 1000.0, ctx=timelog_ctx)
            sync_event.synchronize()
            if tl is not None:
                tl.finish(
                    requests=run_reqs_num,
                    skip_decoder=step_skip_decoder,
                    ctx=timelog_ctx,
                    **self._read_prefill_radix_stats(),
                )
            t_post = time.perf_counter() if tl is not None else 0.0
            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                output_topk_logprobs=output_topk_logprobs,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=self.pd_prefill_chunked_handle_func,
            )
            if tl is not None:
                tl.record_phase("post_handle_ms", (time.perf_counter() - t_post) * 1000.0)
            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            if tl is not None:
                tl.finish(
                    requests=0,
                    skip_decoder=step_skip_decoder,
                    ctx=timelog_ctx,
                    **self._read_prefill_radix_stats(),
                )
            event_pack.notify_pre_post_handle()
        return

    def decode_normal(self, event_pack: OverlapEventPack, decode_reqs: List[InferReq]):
        model_input, run_reqs = prepare_decode_inputs(req_objs=decode_reqs)
        model_input: ModelInput = model_input
        run_reqs_num = len(run_reqs)
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output = self.model.forward(model_input)

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if run_reqs_num > 0:
                (
                    _,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                    output_topk_logprobs,
                ) = self._sample_and_scatter_token(
                    logits=model_output.logits,
                    b_req_idx=model_input.b_req_idx,
                    b_mtp_index=model_input.b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=False,
                )
                sync_event = torch.cuda.Event()
                sync_event.record()

        if run_reqs_num > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=False)

            # 第三阶段
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                output_topk_logprobs=output_topk_logprobs,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
            )

            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def prefill_overlap(self, event_pack: OverlapEventPack, prefill_reqs: List[InferReq], timelog_ctx=None):
        (
            model_input0,
            run_reqs0,
            model_input1,
            run_reqs1,
        ) = overlap_prepare_prefill_inputs(prefill_reqs)

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output0, model_output1 = self.model.microbatch_overlap_prefill(model_input0, model_input1)
            self._capture_prompt_logprobs_if_needed(model_input0, run_reqs0, model_output0.prompt_logics)
            self._capture_prompt_logprobs_if_needed(model_input1, run_reqs1, model_output1.prompt_logics)
            logits0 = model_output0.logits
            logits1 = model_output1.logits

            req_num0, req_num1 = len(run_reqs0), len(run_reqs1)
            logits = torch.empty((req_num0 + req_num1, logits0.shape[1]), dtype=logits0.dtype, device=logits0.device)
            logits[0:req_num0, :].copy_(logits0, non_blocking=True)
            logits[req_num0 : req_num0 + req_num1, :].copy_(logits1, non_blocking=True)

            run_reqs = run_reqs0 + run_reqs1
            b_has_out_cpu = model_input0.b_prefill_has_output_cpu + model_input1.b_prefill_has_output_cpu
            b_mtp_index = torch.cat((model_input0.b_mtp_index, model_input1.b_mtp_index), dim=0)
            b_req_idx = torch.cat((model_input0.b_req_idx, model_input1.b_req_idx), dim=0)

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if req_num0 + req_num1 > 0:
                (
                    _,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                    output_topk_logprobs,
                ) = self._sample_and_scatter_token(
                    logits=logits,
                    b_req_idx=b_req_idx,
                    b_mtp_index=b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=True,
                    b_prefill_has_output_cpu=b_has_out_cpu,
                )

                if g_infer_context.is_hybrid_att_model:
                    g_infer_context.save_hybrid_state_to_cache(b_req_idx=b_req_idx, reqs=run_reqs)
                self._sync_prefill_cp_replica_writes(logits.device)

                sync_event = torch.cuda.Event()
                sync_event.record()

        if req_num0 + req_num1 > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=not self.disable_chunked_prefill)

            # 第三阶段
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()

            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                output_topk_logprobs=output_topk_logprobs,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=self.pd_prefill_chunked_handle_func,
            )
            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def decode_overlap(self, event_pack: OverlapEventPack, decode_reqs: List[InferReq]):
        model_input0, run_reqs0, _, model_input1, run_reqs1, _ = overlap_prepare_decode_inputs(req_objs=decode_reqs)
        run_reqs = run_reqs0 + run_reqs1
        req_num0, req_num1 = len(run_reqs0), len(run_reqs1)

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output0, model_output1 = self.model.microbatch_overlap_decode(model_input0, model_input1)

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if req_num0 + req_num1 > 0:
                logits = torch.cat((model_output0.logits, model_output1.logits), dim=0)
                b_req_idx = torch.cat((model_input0.b_req_idx, model_input1.b_req_idx), dim=0)
                b_mtp_index = torch.cat((model_input0.b_mtp_index, model_input1.b_mtp_index), dim=0)
                (
                    _,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                    output_topk_logprobs,
                ) = self._sample_and_scatter_token(
                    logits=logits,
                    b_req_idx=b_req_idx,
                    b_mtp_index=b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=False,
                )
                sync_event = torch.cuda.Event()
                sync_event.record()

        if req_num0 + req_num1 > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=False)

            # 第三阶段
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                output_topk_logprobs=output_topk_logprobs,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
            )

            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def prefill_mtp(
        self,
        event_pack: OverlapEventPack,
        prefill_reqs: List[InferReq],
        timelog_ctx=None,
        prefetched_global_has_decoder: Optional[bool] = None,
    ):
        tl = self.prefill_timelog
        # main model prefill
        t_prep = time.perf_counter() if tl is not None else 0.0
        model_input, run_reqs = prepare_prefill_inputs(
            prefill_reqs,
            is_chuncked_mode=not self.disable_chunked_prefill,
        )
        if tl is not None:
            tl.record_phase("prepare_ms", (time.perf_counter() - t_prep) * 1000.0, ctx=timelog_ctx)
        req_num = len(run_reqs)
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if tl is not None:
                tl.mark("round_start", ctx=timelog_ctx)
                tl.mark("forward_start", ctx=timelog_ctx)
            model_output: ModelOutput = self._forward_prefill_with_fused_decoder_vote(
                model_input, prefetched_global_has_decoder
            )
            # Capture step-local skip_decoder BEFORE overlap handoff so the successor
            # thread's forward cannot overwrite _last_prefill_skip_decoder before tl.finish().
            step_skip_decoder = bool(getattr(self.model, "_last_prefill_skip_decoder", False))
            if tl is not None:
                tl.mark("forward_end", ctx=timelog_ctx)
            b_has_out_cpu = model_input.b_prefill_has_output_cpu
            self._capture_prompt_logprobs_if_needed(model_input, run_reqs, model_output.prompt_logics)
            b_req_idx = model_input.b_req_idx
            b_mtp_index = model_input.b_mtp_index

        # 第二阶段
        t_ovlp = time.perf_counter() if tl is not None else 0.0
        event_pack.notify_post_handle_and_wait_pre_post_handle()
        if tl is not None:
            tl.record_phase("overlap_wait_ms", (time.perf_counter() - t_ovlp) * 1000.0, ctx=timelog_ctx)

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if req_num > 0:
                (
                    next_token_ids,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                    output_topk_logprobs,
                ) = self._sample_and_scatter_token(
                    logits=model_output.logits,
                    b_req_idx=b_req_idx,
                    b_mtp_index=b_mtp_index,
                    run_reqs=run_reqs,
                    is_prefill=True,
                    b_prefill_has_output_cpu=b_has_out_cpu,
                )
            else:
                next_token_ids = torch.empty((0,), dtype=torch.int64, device=model_input.b_req_idx.device)

            # BaseModel 已负责空 batch 的内部 padding，这里直接把真实 target
            # 输出交给与非 DP 路径相同的 SpecEngine。
            if tl is not None:
                tl.mark("dspark_start", ctx=timelog_ctx)
            self.spec_engine.fill_draft_model_kv_state(
                target_model_input=model_input,
                target_model_output=model_output,
                target_next_token_ids=next_token_ids,
            )
            if tl is not None:
                tl.mark("dspark_end", ctx=timelog_ctx)
            if req_num > 0:
                g_infer_context.save_hybrid_state_to_cache(b_req_idx=b_req_idx, reqs=run_reqs)
                self._sync_prefill_cp_replica_writes(model_output.logits.device)

            if tl is not None:
                tl.mark("round_end", ctx=timelog_ctx)
            sync_event = torch.cuda.Event()
            sync_event.record()

        if req_num > 0:
            t_pre_post = time.perf_counter() if tl is not None else 0.0
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=not self.disable_chunked_prefill)
            if tl is not None:
                tl.record_phase("post_handle_ms", (time.perf_counter() - t_pre_post) * 1000.0, ctx=timelog_ctx)

            # 第三阶段
            t_ovlp2 = time.perf_counter() if tl is not None else 0.0
            event_pack.notify_forward_and_wait_post_handle()
            if tl is not None:
                tl.record_phase("overlap_wait_ms", (time.perf_counter() - t_ovlp2) * 1000.0, ctx=timelog_ctx)
            sync_event.synchronize()
            if tl is not None:
                tl.finish(
                    requests=req_num,
                    skip_decoder=step_skip_decoder,
                    ctx=timelog_ctx,
                    **self._read_prefill_radix_stats(),
                )

            t_post = time.perf_counter() if tl is not None else 0.0
            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                output_topk_logprobs=output_topk_logprobs,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=self.pd_prefill_chunked_handle_func,
            )
            if tl is not None:
                tl.record_phase("post_handle_ms", (time.perf_counter() - t_post) * 1000.0)

            # 第四阶段
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            if tl is not None:
                sync_event.synchronize()
                tl.finish(
                    requests=0,
                    skip_decoder=step_skip_decoder,
                    ctx=timelog_ctx,
                )
            event_pack.notify_pre_post_handle()
        return

    def _resolve_replay_bucket(
        self, executed_rows: int, max_kv_seq_len: Optional[int] = None
    ) -> Tuple[int, bool]:
        """Match BaseModel's decode padding + CUDA graph eligibility gate (basemodel.py:776-788)."""
        rows = max(1, int(executed_rows))
        model = getattr(self, "model", None)
        align_fn = getattr(model, "_align_decode_batch_size", None)
        aligned = int(align_fn(rows)) if callable(align_fn) else rows
        graph = getattr(model, "graph", None)
        if graph is None:
            return aligned, False
        can_run_fn = getattr(graph, "can_run", None)
        if callable(can_run_fn):
            infer_max_kv = max(2, int(max_kv_seq_len)) if max_kv_seq_len is not None else 2
            if not can_run_fn(aligned, infer_max_kv):
                return aligned, False
        find_fn = getattr(graph, "find_closest_graph_batch_size", None)
        if callable(find_fn):
            bucket = find_fn(aligned)
            if bucket is not None:
                return int(bucket), True
        return aligned, False

    def _can_queue_stop_sequence_req(self, req: InferReq) -> bool:
        """Allow ZOS queueing for stop_sequences in PD decode when radix insert is off.

        In PD decode without radix insertion (including hybrid decode requests that
        have no pending radix pages), finished requests never snapshot SWA/KV into a
        shared cache, leased_req_indices defers KV release until the queued target
        graph completes, and _compact_queued_dspark_target drops finished rows before
        sampling or proposing.
        """
        if getattr(self, "run_mode", None) != "decode":
            return False
        if getattr(g_infer_context, "radix_cache", None) is None:
            return True
        if getattr(req, "skip_radix_cache", False):
            return True
        if (
            getattr(g_infer_context, "is_hybrid_att_model", False)
            and getattr(req, "hybrid_cache_len", 0) == 0
            and getattr(req, "tail_small_page_buffer_id", None) is None
        ):
            return True
        from lightllm.server.multi_level_kv_cache import CacheTier

        return CacheTier.GPU not in getattr(req, "cache_tiers", (CacheTier.GPU,))

    def _plan_next_dspark_kv(
        self, decode_reqs: List[InferReq], planned_rows: Optional[int] = None
    ) -> tuple[Optional[List[int]], Optional[str]]:
        """Return the extra KV reservation for two rounds or the reason this rank vetoed it."""
        width = self.args.mtp_step + 1
        graph = self.model.graph
        target_rows = len(decode_reqs) * width if planned_rows is None else int(planned_rows)
        rows = self.model._align_decode_batch_size(max(1, target_rows))
        reserve = 2 * width + self.draft_models[0].block_size
        max_kv_len = 2
        allocations = []
        if self.extra_post_req_handle_func is not None:
            return None, "post_handle"
        delta = getattr(self, "decode_delta", None)
        if delta is not None and any(delta.crosses(req, 2 * width) for req in decode_reqs):
            return None, "post_handle"
        for req in decode_reqs:
            if req.mtp_step + 1 != width:
                return None, "verify_width"
            if req.stop_sequences and not self._can_queue_stop_sequence_req(req):
                return None, "stop_sequences"
            kv_end = req.cur_kv_len + reserve
            if kv_end > self.model.req_manager.req_to_token_indexs.shape[1]:
                return None, "sequence_capacity"
            max_kv_len = max(max_kv_len, req.cur_kv_len + 2 * width)
            alloc_need_fn = getattr(req, "kv_cache_alloc_need", None) or getattr(req, "_kv_cache_alloc_need")
            allocations.append(alloc_need_fn(kv_end))
        if not graph.can_run(rows, max_kv_len):
            return None, "graph_limits"
        if graph.need_capture(rows):
            return None, "graph_not_captured"
        if sum(allocations) > g_infer_context.get_can_alloc_token_num():
            return None, "kv_capacity"
        return allocations, None

    def _queue_next_dspark_target(
        self,
        next_input: ModelInput,
        next_reqs: List[InferReq],
        source_groups: List[int],
        accept_len: torch.Tensor,
        sampled: torch.Tensor,
        source_start_loc: Optional[torch.Tensor] = None,
        next_spec_plan: Optional[SpecDecodePlan] = None,
    ) -> QueuedDSparkTarget:
        width = self.args.mtp_step + 1
        metadata_cpu = g_pin_mem_manager.alloc_pin_tensor(
            key="dspark_next_target_metadata", size=3 * len(next_reqs), dtype=torch.int32
        ).view(3, len(next_reqs))
        metadata = metadata_cpu.numpy()
        metadata[0] = [req.sampling_param.shm_param.max_new_tokens - req.cur_output_len for req in next_reqs]
        metadata[1] = [not req.sampling_param.shm_param.ignore_eos for req in next_reqs]
        metadata[2] = source_groups
        remaining, eos_enabled, sources = metadata_cpu.cuda(non_blocking=True).unbind(0)
        _to_cuda_pinned_decode_input(next_input, key_prefix="dspark_next_target")
        (
            next_input.b_req_idx,
            next_input.b_seq_len,
            next_input.b_mtp_index,
            next_input.b_position_delta,
            next_input.b_shared_seq_len,
            next_input.b_shared_radix_node_id,
            next_input.input_ids,
        ) = stage_next_dspark_target_rows_dynamic(
            (
                next_input.b_req_idx,
                next_input.b_seq_len,
                next_input.b_mtp_index,
                next_input.b_position_delta,
                next_input.b_shared_seq_len,
                next_input.b_shared_radix_node_id,
            ),
            accept_len,
            sampled,
            remaining,
            eos_enabled,
            self.dspark_eos_ids,
            self.model.req_manager.req_sampling_params_manager.req_to_next_token_ids,
            width,
            self.model.req_manager.HOLD_REQUEST_ID,
            source_groups=sources,
            source_start_loc=source_start_loc,
        )
        if next_input.batch_size:
            next_input.max_kv_seq_len += width
        next_input.total_token_num += width * next_input.batch_size

        selected_row_mask_cpu = None
        if next_spec_plan is not None and next_spec_plan.dynamic_batch_size < next_input.batch_size:
            next_input, selected_row_mask = prepare_dynamic_mtp_model_input(
                model_input=next_input,
                req_num=len(next_reqs),
                dynamic_batch_size=next_spec_plan.dynamic_batch_size,
                req_to_next_token_scores=(
                    self.model.req_manager.req_sampling_params_manager.req_to_next_token_scores
                ),
                pre_draft_step=next_spec_plan.pre_draft_step,
                hold_req_id=self.model.req_manager.HOLD_REQUEST_ID,
            )
            selected_row_mask_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor_with_event(
                key="queued_selected_row_mask",
                gpu_tensor=selected_row_mask,
            )

        timing_events = None
        timing_start = None
        planner_timing_events = None
        timelog = getattr(self, "decode_timelog", None)
        if timelog is not None and self.control_state_machine.step_count % timelog.every == 0:
            timing_start = time.perf_counter()
            timing_events = {
                name: torch.cuda.Event(enable_timing=True) for name in ("round_start", "target_start", "target_end")
            }
            timing_events["round_start"].record()
            timing_events["target_start"].record()
        elif (
            isinstance(getattr(self.spec_engine, "planner", None), DSparkPlanner)
            and getattr(
                self.spec_engine.planner,
                "needs_runtime_timing",
                self.spec_engine.planner.enable_adaptive_cost,
            )
            and self.control_state_machine.step_count % 8 == 0
        ):
            p_round_start = torch.cuda.Event(enable_timing=True)
            p_target_start = torch.cuda.Event(enable_timing=True)
            p_target_end = torch.cuda.Event(enable_timing=True)
            p_round_start.record()
            p_target_start.record()
            planner_timing_events = (p_round_start, p_target_start, p_target_end)
        executed_batch_size = int(next_input.batch_size)
        planned_q = int(next_spec_plan.dynamic_batch_size) if next_spec_plan is not None else executed_batch_size
        replay_bucket, used_cudagraph = self._resolve_replay_bucket(
            executed_batch_size, getattr(next_input, "max_kv_seq_len", None)
        )
        profiler = getattr(self, "profiler", None)
        with profiler.phase("dspark.target_verify_queued") if profiler is not None else nullcontext():
            output = self.model.forward(next_input)
        if timing_events is not None:
            timing_events["target_end"].record()
        elif planner_timing_events is not None:
            planner_timing_events[2].record()
        return QueuedDSparkTarget(
            next_reqs,
            next_input,
            output,
            timing_events,
            timing_start,
            spec_plan=next_spec_plan,
            selected_row_mask_cpu=selected_row_mask_cpu,
            planner_timing_events=planner_timing_events,
            executed_batch_size=executed_batch_size,
            planned_q=planned_q,
            replay_bucket=replay_bucket,
            used_cudagraph=used_cudagraph,
            executed_req_num=len(next_reqs),
        )

    def _compact_queued_dspark_target(self, queued: QueuedDSparkTarget) -> List[InferReq]:
        """Discard parked or aborted requests before sampling the queued output."""
        if queued.executed_batch_size is None:
            queued.executed_batch_size = int(queued.model_input.batch_size)
        if queued.executed_req_num is None:
            queued.executed_req_num = len(queued.requests)
        if queued.planned_q is None:
            queued.planned_q = (
                int(queued.spec_plan.dynamic_batch_size)
                if queued.spec_plan is not None
                else int(queued.executed_batch_size)
            )
        if queued.replay_bucket is None or queued.used_cudagraph is None:
            bucket, used_cg = self._resolve_replay_bucket(
                queued.executed_batch_size, getattr(queued.model_input, "max_kv_seq_len", None)
            )
            if queued.replay_bucket is None:
                queued.replay_bucket = bucket
            if queued.used_cudagraph is None:
                queued.used_cudagraph = used_cg
        timelog = getattr(self, "decode_timelog", None)
        t_start = time.perf_counter() if timelog is not None else 0.0
        wait_ms = 0.0
        width = self.args.mtp_step + 1
        if queued.selected_row_mask_cpu is not None:
            t_wait = time.perf_counter() if timelog is not None else 0.0
            queued.selected_row_mask_cpu.wait()
            if timelog is not None:
                wait_ms = (time.perf_counter() - t_wait) * 1000.0
                timelog.add_cpu_phase("kv_wait_ms", wait_ms)
            mask_list = queued.selected_row_mask_cpu.tensor.tolist()
            req_row_counts = [sum(mask_list[i * width : (i + 1) * width]) for i in range(len(queued.requests))]
            req_offsets = []
            running = 0
            for count in req_row_counts:
                req_offsets.append(running)
                running += count
        else:
            req_row_counts = [width] * len(queued.requests)
            req_offsets = [i * width for i in range(len(queued.requests))]

        live_requests = [
            (i, req)
            for i, req in enumerate(queued.requests)
            if not (req.infer_aborted or req.finish_status.is_finished())
        ]
        queued.run_reqs = [req for i, req in live_requests for _ in range(req_row_counts[i])]
        if queued.selected_row_mask_cpu is not None or len(live_requests) != len(queued.requests):
            queued.model_input.multimodal_params = [
                req.multimodal_params if hasattr(req, "multimodal_params") else {"images": [], "audios": []}
                for req in queued.run_reqs
            ]
        if len(live_requests) == len(queued.requests):
            queued.live_rows = int(queued.model_input.batch_size)
            if timelog is not None:
                timelog.add_cpu_phase("prepare_ms", max(0.0, (time.perf_counter() - t_start) * 1000.0 - wait_ms))
            return queued.requests
        rows = [req_offsets[i] + pos for i, _ in live_requests for pos in range(req_row_counts[i])]
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            selected = g_pin_mem_manager.gen_from_list(
                key="dspark_next_target_live_rows", data=rows, dtype=torch.int64
            ).cuda(non_blocking=True)
            next_input = queued.model_input
            next_input.batch_size = len(rows)
            queued.live_rows = len(rows)
            for field in (
                "b_req_idx",
                "b_seq_len",
                "b_mtp_index",
                "b_position_delta",
                "b_shared_seq_len",
                "b_shared_radix_node_id",
                "input_ids",
            ):
                setattr(next_input, field, getattr(next_input, field).index_select(0, selected))
            output = copy.copy(queued.model_output)
            output.logits = output.logits.index_select(0, selected)
            if getattr(output, "logits_token_ids", None) is not None:
                output.logits_token_ids = output.logits_token_ids.index_select(0, selected)
            output.mtp_collector = copy.copy(output.mtp_collector)
            output.mtp_collector.spec_hidden = output.mtp_collector.spec_hidden.index_select(0, selected)
            queued.model_output = output
        if timelog is not None:
            timelog.add_cpu_phase("prepare_ms", max(0.0, (time.perf_counter() - t_start) * 1000.0 - wait_ms))
        return [req for _, req in live_requests]

    def decode_mtp(
        self,
        event_pack: OverlapEventPack,
        decode_reqs: List[InferReq],
        queued_target: Optional[QueuedDSparkTarget] = None,
        next_reqs: Optional[List[InferReq]] = None,
        next_spec_plan: Optional[SpecDecodePlan] = None,
    ):
        """复用普通 SpecEngine 执行 DP speculative draft-and-verify。"""

        timelog = getattr(self, "decode_timelog", None)
        handoff_tl = getattr(self, "pd_decode_handoff_timelog", None)
        if handoff_tl is not None and decode_reqs:
            now_q = time.perf_counter()
            for req in decode_reqs:
                ready_ts = getattr(req, "_pd_kv_ready_ts", None)
                if ready_ts is not None:
                    q_wait_ms = (now_q - ready_ts) * 1000.0
                    handoff_tl.record_decode_queue_wait(q_wait_ms)
                    req._pd_kv_ready_ts = None
                    handoff_tl.maybe_log_slow_handoff(
                        req_id=req.req_id,
                        input_len=getattr(getattr(req, "shm_req", None), "input_len", 0),
                        kv_pages=getattr(req, "pd_task_num", 0),
                        kv_alloc_wait_ms=getattr(req, "_pd_kv_alloc_ms", 0.0),
                        nixl_trans_ms=getattr(req, "_pd_nixl_trans_ms", 0.0),
                        decode_queue_wait_ms=q_wait_ms,
                        out_of_order_att_state=getattr(req, "_pd_out_of_order_att_state", False),
                    )
        if timelog is not None:
            timelog.begin()
            if queued_target is not None:
                timelog.active = queued_target.timing_events is not None
                timelog.wall_start = queued_target.timing_start
                if queued_target.timing_start is not None:
                    timelog.add_cpu_phase("queued_wait_ms", (time.perf_counter() - queued_target.timing_start) * 1000.0)
        if timelog is not None:
            t_prep = time.perf_counter()
        if queued_target is None:
            model_input, run_reqs = prepare_decode_inputs(req_objs=decode_reqs)
        else:
            model_input = queued_target.model_input
            run_reqs = (
                queued_target.run_reqs
                if queued_target.run_reqs is not None
                else [req for req in decode_reqs for _ in range(1 + req.mtp_step)]
            )
        spec_engine = self.spec_engine
        req_num = len(decode_reqs)
        if next_reqs is not None:
            next_input, _ = prepare_decode_inputs(req_objs=next_reqs)
            source_by_slot = {req.req_idx: i for i, req in enumerate(decode_reqs)}
            source_groups = [source_by_slot.get(req.req_idx, -1) for req in next_reqs]
        if timelog is not None:
            timelog.add_cpu_phase("prepare_ms", (time.perf_counter() - t_prep) * 1000.0)

        previous_timing_events = None
        planner_target_events: Optional[
            Tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]
        ] = None
        planner = getattr(spec_engine, "planner", None)
        is_dspark_planner = isinstance(planner, DSparkPlanner) and getattr(
            planner, "needs_runtime_timing", planner.enable_adaptive_cost
        )
        timelog_active = timelog is not None and timelog.active
        record_planner_timing = (
            is_dspark_planner
            and not timelog_active
            and queued_target is None
            and (self.control_state_machine.step_count % 8 == 0)
        )
        profiler = getattr(self, "profiler", None)
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if queued_target is None:
                if timelog_active:
                    timelog.mark("round_start")
                elif record_planner_timing:
                    p_round_start = torch.cuda.Event(enable_timing=True)
                    p_target_start = torch.cuda.Event(enable_timing=True)
                    p_target_end = torch.cuda.Event(enable_timing=True)
                    p_round_end = torch.cuda.Event(enable_timing=True)
                    p_round_start.record()
                    planner_target_events = (p_round_start, p_target_start, p_target_end, p_round_end)
                spec_plan = spec_engine.plan_decode(
                    model_input=model_input,
                    decode_reqs=decode_reqs,
                )
                with forbid_cuda_sync():
                    _to_cuda_pinned_decode_input(model_input, key_prefix="decode_cur_input")
                    model_input, async_selected_row_mask_cpu = spec_engine.prepare_decode_model_input(
                        model_input=model_input,
                        req_num=req_num,
                        plan=spec_plan,
                    )
                    if timelog_active:
                        timelog.mark("target_start")
                    elif planner_target_events is not None:
                        planner_target_events[1].record()
                    with profiler.phase("dspark.target_verify") if profiler is not None else nullcontext():
                        model_output = self.model.forward(model_input)
                    if timelog_active:
                        timelog.mark("target_end")
                    elif planner_target_events is not None:
                        planner_target_events[2].record()
            else:
                spec_plan = (
                    queued_target.spec_plan
                    if queued_target.spec_plan is not None
                    else SpecDecodePlan(
                        origin_batch_size=model_input.batch_size,
                        dynamic_batch_size=model_input.batch_size,
                        draft_step=self.args.mtp_step,
                        pre_draft_step=self.args.mtp_step,
                    )
                )
                async_selected_row_mask_cpu = None
                model_output = queued_target.model_output
                if queued_target.timing_events is not None:
                    previous_timing_events = timelog.events.copy()
                    timelog.events.update(queued_target.timing_events)
                elif queued_target.planner_timing_events is not None:
                    p_round_start, p_target_start, p_target_end = queued_target.planner_timing_events
                    planner_target_events = (
                        p_round_start,
                        p_target_start,
                        p_target_end,
                        torch.cuda.Event(enable_timing=True),
                    )

            if async_selected_row_mask_cpu is not None:
                if timelog is not None:
                    t_wait = time.perf_counter()
                async_selected_row_mask_cpu.wait()
                if timelog is not None:
                    timelog.add_cpu_phase("kv_wait_ms", (time.perf_counter() - t_wait) * 1000.0)
                selected_rows = async_selected_row_mask_cpu.tensor.tolist()
                run_reqs = [req for req, selected in zip(run_reqs, selected_rows) if selected]

        live_rows = int(model_input.batch_size)
        executed_rows = (
            int(queued_target.executed_batch_size)
            if (queued_target is not None and queued_target.executed_batch_size is not None)
            else live_rows
        )
        planned_q = (
            int(queued_target.planned_q)
            if (queued_target is not None and queued_target.planned_q is not None)
            else int(spec_plan.dynamic_batch_size)
        )
        if queued_target is not None and queued_target.replay_bucket is not None:
            replay_bucket = int(queued_target.replay_bucket)
            used_cudagraph = True if queued_target.used_cudagraph is None else bool(queued_target.used_cudagraph)
        else:
            replay_bucket, used_cudagraph = self._resolve_replay_bucket(
                executed_rows, getattr(model_input, "max_kv_seq_len", None)
            )
        executed_req_num = (
            int(queued_target.executed_req_num)
            if (queued_target is not None and queued_target.executed_req_num is not None)
            else req_num
        )

        # 第二阶段: The queued path already waited for publication at the start of this round.
        if not getattr(self, "queue_dspark_target", False):
            if timelog is not None:
                t_wait = time.perf_counter()
            event_pack.notify_post_handle_and_wait_pre_post_handle()
            if timelog is not None:
                timelog.add_cpu_phase("router_wait_ms", (time.perf_counter() - t_wait) * 1000.0)

        with torch.cuda.stream(g_infer_context.get_overlap_stream()), forbid_cuda_sync():
            mtp_accept_len_cpu = None
            output_topk_logprobs = []
            if req_num > 0:
                sample_ret = sample(
                    model_output.logits,
                    run_reqs,
                    self.eos_id,
                    b_mtp_index=model_input.b_mtp_index,
                )
                if len(sample_ret) == 3:
                    next_token_ids, next_token_logprobs, output_topk_logprobs = sample_ret
                else:
                    next_token_ids, next_token_logprobs = sample_ret
                next_token_ranks = self._get_next_token_ranks(model_output.logits, next_token_ids)

                b_req_mtp_start_loc = gen_b_req_mtp_start_loc(
                    b_mtp_index=model_input.b_mtp_index,
                    num_reqs=req_num,
                )

                mtp_accept_len, accepted_index = mtp_utils.verify_mtp_tokens(
                    backend=self,
                    next_token_ids=next_token_ids,
                    b_req_idx=model_input.b_req_idx,
                    b_req_mtp_start_loc=b_req_mtp_start_loc,
                    b_mtp_index=model_input.b_mtp_index,
                )
                accepted_index_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                    key="accepted_index",
                    gpu_tensor=accepted_index,
                )
                mtp_accept_len_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                    key="mtp_accept_len",
                    gpu_tensor=mtp_accept_len,
                )
                (
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                ) = self._async_copy_next_token_infos_to_pin_mem(
                    next_token_ids=next_token_ids,
                    next_token_logprobs=next_token_logprobs,
                    next_token_ranks=next_token_ranks,
                )
                if any(getattr(req, "need_out_token_id_statistics", True) for req in decode_reqs):
                    g_infer_context.req_sampling_manager.update_reqs_out_token_counter_gpu(
                        b_req_idx=model_input.b_req_idx,
                        next_token_ids=next_token_ids,
                        mask=accepted_index == 1,
                    )
            else:
                next_token_ids = torch.empty(
                    (0,),
                    dtype=torch.int64,
                    device=model_input.b_req_idx.device,
                )
                b_req_mtp_start_loc = torch.empty(
                    (0,),
                    dtype=torch.int32,
                    device=model_input.b_req_idx.device,
                )
                mtp_accept_len = torch.empty_like(b_req_mtp_start_loc)

            verify_event = torch.cuda.Event()
            verify_event.record()

            proposal = spec_engine.propose_next(
                target_model_input=model_input,
                target_model_output=model_output,
                target_next_token_ids=next_token_ids,
                b_req_mtp_start_loc=b_req_mtp_start_loc,
                draft_step=spec_plan.draft_step,
                accept_len=mtp_accept_len,
            )
            if req_num > 0:
                mtp_utils.scatter_mtp_next_tokens(
                    backend=self,
                    proposal=proposal,
                    target_next_token_ids=next_token_ids,
                    b_req_mtp_start_loc=b_req_mtp_start_loc,
                    b_req_idx=model_input.b_req_idx,
                    mtp_accept_len=mtp_accept_len,
                )

            if timelog_active:
                timelog.mark("round_end")
            elif planner_target_events is not None:
                planner_target_events[3].record()
            sync_event = torch.cuda.Event()
            sync_event.record()
            if next_reqs is not None:
                if timelog is not None:
                    t_prep = time.perf_counter()
                self.queued_dspark_target = self._queue_next_dspark_target(
                    next_input,
                    next_reqs,
                    source_groups,
                    mtp_accept_len,
                    next_token_ids,
                    source_start_loc=b_req_mtp_start_loc,
                    next_spec_plan=next_spec_plan,
                )
                if timelog is not None:
                    timelog.add_cpu_phase("prepare_ms", (time.perf_counter() - t_prep) * 1000.0)

        if req_num > 0:
            if spec_plan.skip_verify_sync:
                verify_ok_reqs = run_reqs
            else:
                if timelog is not None:
                    t_wait = time.perf_counter()
                verify_event.synchronize()
                if timelog is not None:
                    timelog.add_cpu_phase("kv_wait_ms", (time.perf_counter() - t_wait) * 1000.0)
                verify_ok_reqs = [req for req, accepted in zip(run_reqs, accepted_index_cpu.tolist()) if accepted]

            if timelog is not None:
                t_post = time.perf_counter()
            update_packs = self._pre_post_handle(verify_ok_reqs, is_chuncked_mode=False)
            if timelog is not None:
                timelog.add_cpu_phase("post_handle_ms", (time.perf_counter() - t_post) * 1000.0)

        # 第三阶段
        if timelog is not None:
            t_ipc = time.perf_counter()
        event_pack.notify_forward_and_wait_post_handle()
        if timelog is not None:
            t_sync = time.perf_counter()
            timelog.add_cpu_phase("ipc_send_ms", (t_sync - t_ipc) * 1000.0)

        # Stage CPU-only post-handle slices while draft/propose_next runs on GPU;
        # keep actual token publication strictly after sync_event.synchronize().
        staged_post = None
        if req_num > 0 and not spec_plan.skip_verify_sync:
            select_mask = accepted_index_cpu.to(dtype=torch.bool)
            post_kwargs = {}
            if output_topk_logprobs:
                post_kwargs["output_topk_logprobs"] = [
                    row for row, keep in zip(output_topk_logprobs, select_mask.tolist()) if keep
                ]
            staged_post = (
                next_token_ids_cpu[select_mask],
                next_token_logprobs_cpu[select_mask],
                next_token_ranks_cpu[select_mask],
                post_kwargs,
            )

        sync_event.synchronize()
        if timelog is not None:
            timelog.add_cpu_phase("kv_wait_ms", (time.perf_counter() - t_sync) * 1000.0)

        if is_dspark_planner and executed_rows > 0:
            try:
                if timelog is not None and timelog.active and "target_start" in timelog.events and "target_end" in timelog.events:
                    target_ms = timelog.events["target_start"].elapsed_time(timelog.events["target_end"])
                    round_ms = timelog.events["round_start"].elapsed_time(timelog.events["round_end"])
                    draft_ms = (
                        timelog.events["kv_commit_start"].elapsed_time(timelog.events["kv_commit_end"])
                        + timelog.events["draft_start"].elapsed_time(timelog.events["draft_end"])
                    )
                    spec_engine.planner.update_runtime(
                        req_num=req_num,
                        verify_batch_size=executed_rows,
                        target_ms=target_ms,
                        overhead_ms=max(0.0, round_ms - target_ms - draft_ms) if req_num > 0 else None,
                        replay_bucket=replay_bucket,
                        live_rows=live_rows,
                        planned_q=planned_q,
                        used_cudagraph=used_cudagraph,
                    )
                elif planner_target_events is not None:
                    p_round_start, p_target_start, p_target_end, p_round_end = planner_target_events
                    target_ms = p_target_start.elapsed_time(p_target_end)
                    round_ms = p_round_start.elapsed_time(p_round_end)
                    # KV commit and draft run on post-compaction surviving requests (req_num / live_rows).
                    draft_est_ms = (
                        spec_engine.planner._get_draft_cost_ms(
                            req_num=req_num,
                            verify_batch_size=live_rows,
                            draft_step=spec_plan.draft_step,
                        )
                        if req_num > 0
                        else 0.0
                    )
                    spec_engine.planner.update_runtime(
                        req_num=req_num,
                        verify_batch_size=executed_rows,
                        target_ms=target_ms,
                        overhead_ms=max(0.0, round_ms - target_ms - draft_est_ms) if req_num > 0 else None,
                        replay_bucket=replay_bucket,
                        live_rows=live_rows,
                        planned_q=planned_q,
                        used_cudagraph=used_cudagraph,
                    )
            except RuntimeError as exc:
                if "Both events must be completed before calculating elapsed time" not in str(exc):
                    raise

        if req_num > 0:
            if timelog is not None:
                t_post = time.perf_counter()
            spec_engine.update_planner_statics(
                plan=spec_plan,
                proposal=proposal,
                req_num=req_num,
                accept_lengths_cpu=mtp_accept_len_cpu,
            )
            mtp_utils.record_request_mtp_metrics(
                backend=self,
                decode_reqs=decode_reqs,
                accept_lengths_cpu=mtp_accept_len_cpu,
                verify_run_reqs=run_reqs,
            )
            if staged_post is not None:
                sel_ids, sel_logprobs, sel_ranks, post_kwargs = staged_post
            else:
                select_mask = accepted_index_cpu.to(dtype=torch.bool)
                post_kwargs = {}
                if output_topk_logprobs:
                    post_kwargs["output_topk_logprobs"] = [
                        row for row, keep in zip(output_topk_logprobs, select_mask.tolist()) if keep
                    ]
                sel_ids = next_token_ids_cpu[select_mask]
                sel_logprobs = next_token_logprobs_cpu[select_mask]
                sel_ranks = next_token_ranks_cpu[select_mask]
            self._post_handle(
                run_reqs=verify_ok_reqs,
                next_token_ids=sel_ids,
                next_token_logprobs=sel_logprobs,
                next_token_ranks=sel_ranks,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
                **post_kwargs,
            )
            if timelog is not None:
                timelog.add_cpu_phase("post_handle_ms", (time.perf_counter() - t_post) * 1000.0)

        # 第四阶段
        if timelog is not None:
            t_ipc = time.perf_counter()
        event_pack.notify_pre_post_handle()
        timelog_sampled = timelog is not None and timelog.active
        accepted_tokens = sum(mtp_accept_len_cpu.tolist()) if (req_num and timelog_sampled) else 0
        committed_tokens = accepted_tokens if (timelog_sampled or req_num == 0) else None
        self._last_decode_telemetry = {
            "planned_q": planned_q,
            "executed_rows": executed_rows,
            "replay_bucket": replay_bucket,
            "used_cudagraph": used_cudagraph,
            "live_rows": live_rows,
            "hold_rows": max(0, replay_bucket - live_rows),
            "executed_reqs": executed_req_num,
            "live_reqs": req_num,
            "committed_tokens": committed_tokens,
        }
        if timelog is not None:
            timelog.add_cpu_phase("ipc_send_ms", (time.perf_counter() - t_ipc) * 1000.0)
            timelog.finish(
                requests=req_num,
                verify_rows=executed_rows,
                accepted_tokens=accepted_tokens,
                free_kv_tokens=g_infer_context.get_can_alloc_token_num(),
            )
        if previous_timing_events is not None:
            timelog.events.update(previous_timing_events)
        return

    def prefill_overlap_mtp(self, event_pack: OverlapEventPack, prefill_reqs: List[InferReq], timelog_ctx=None):
        (
            model_input0,
            run_reqs0,
            model_input1,
            run_reqs1,
        ) = overlap_prepare_prefill_inputs(prefill_reqs)
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            model_output0, model_output1 = self.model.microbatch_overlap_prefill(model_input0, model_input1)
            self._capture_prompt_logprobs_if_needed(model_input0, run_reqs0, model_output0.prompt_logics)
            self._capture_prompt_logprobs_if_needed(model_input1, run_reqs1, model_output1.prompt_logics)
            logits0 = model_output0.logits
            logits1 = model_output1.logits
            req_num0, req_num1 = len(run_reqs0), len(run_reqs1)
            req_num = req_num0 + req_num1
            logits = torch.empty(
                (req_num0 + req_num1, logits0.shape[1]),
                dtype=logits0.dtype,
                device=logits0.device,
            )
            logits[0:req_num0, :].copy_(logits0, non_blocking=True)
            logits[req_num0 : (req_num0 + req_num1), :].copy_(logits1, non_blocking=True)

            run_reqs = run_reqs0 + run_reqs1
            b_has_out_cpu = model_input0.b_prefill_has_output_cpu + model_input1.b_prefill_has_output_cpu
            b_mtp_index = torch.cat((model_input0.b_mtp_index, model_input1.b_mtp_index), dim=0)
            b_req_idx = torch.cat((model_input0.b_req_idx, model_input1.b_req_idx), dim=0)

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if req_num > 0:
                (
                    next_token_ids,
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                    output_topk_logprobs,
                ) = self._sample_and_scatter_token(
                    logits=logits,
                    run_reqs=run_reqs,
                    b_req_idx=b_req_idx,
                    b_mtp_index=b_mtp_index,
                    is_prefill=True,
                    b_prefill_has_output_cpu=b_has_out_cpu,
                )
            else:
                next_token_ids = torch.empty((0,), dtype=torch.int64, device=logits.device)

            target_next_token_ids_gpu0 = next_token_ids[:req_num0]
            target_next_token_ids_gpu1 = next_token_ids[req_num0:]

            self.prefill_draft_engine.fill_draft_model_kv_state_overlap(
                target_model_input0=model_input0,
                target_model_output0=model_output0,
                target_next_token_ids0=target_next_token_ids_gpu0,
                target_model_input1=model_input1,
                target_model_output1=model_output1,
                target_next_token_ids1=target_next_token_ids_gpu1,
            )

            if req_num > 0 and g_infer_context.is_hybrid_att_model:
                g_infer_context.save_hybrid_state_to_cache(b_req_idx=b_req_idx, reqs=run_reqs)
            if req_num > 0:
                self._sync_prefill_cp_replica_writes(logits.device)

            sync_event = torch.cuda.Event()
            sync_event.record()

        if req_num > 0:
            update_packs = self._pre_post_handle(run_reqs, is_chuncked_mode=not self.disable_chunked_prefill)

            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()

            self._post_handle(
                run_reqs=run_reqs,
                next_token_ids=next_token_ids_cpu,
                next_token_logprobs=next_token_logprobs_cpu,
                next_token_ranks=next_token_ranks_cpu,
                output_topk_logprobs=output_topk_logprobs,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=self.pd_prefill_chunked_handle_func,
            )
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            event_pack.notify_pre_post_handle()
        return

    def decode_overlap_mtp(self, event_pack: OverlapEventPack, decode_reqs: List[InferReq]):
        (
            model_input0,
            run_reqs0,
            decode_reqs0,
            model_input1,
            run_reqs1,
            decode_reqs1,
        ) = overlap_prepare_decode_inputs(req_objs=decode_reqs)
        real_request_num0 = len(decode_reqs0)
        real_request_num1 = len(decode_reqs1)
        req_num = real_request_num0 + real_request_num1
        spec_engine = self.decode_draft_engine
        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            spec_plan = spec_engine.plan_decode(
                model_input0=model_input0,
                model_input1=model_input1,
                decode_reqs=decode_reqs,
            )
            (
                model_input0,
                selected_row_mask_cpu0,
                model_input1,
                selected_row_mask_cpu1,
            ) = spec_engine.prepare_decode_model_inputs(
                model_input0=model_input0,
                req_num0=real_request_num0,
                model_input1=model_input1,
                req_num1=real_request_num1,
                plan=spec_plan,
            )
            model_output0, model_output1 = self.model.microbatch_overlap_decode(model_input0, model_input1)

            if selected_row_mask_cpu0 is not None:
                selected_row_mask_cpu0.wait()
                selected_rows0 = selected_row_mask_cpu0.tensor.tolist()
                run_reqs0 = [req for req, selected in zip(run_reqs0, selected_rows0) if selected]
            if selected_row_mask_cpu1 is not None:
                selected_row_mask_cpu1.wait()
                selected_rows1 = selected_row_mask_cpu1.tensor.tolist()
                run_reqs1 = [req for req, selected in zip(run_reqs1, selected_rows1) if selected]

            verify_row_num0 = model_input0.batch_size
            verify_row_num1 = model_input1.batch_size
            verify_row_num = verify_row_num0 + verify_row_num1
            logits0 = model_output0.logits
            logits1 = model_output1.logits
            run_reqs = run_reqs0 + run_reqs1

        # 第二阶段
        event_pack.notify_post_handle_and_wait_pre_post_handle()

        with torch.cuda.stream(g_infer_context.get_overlap_stream()):
            if req_num > 0:
                assert len(run_reqs) == verify_row_num
                logits = torch.empty(
                    (verify_row_num, logits0.shape[1]),
                    dtype=logits0.dtype,
                    device=logits0.device,
                )
                logits[:verify_row_num0, :].copy_(logits0, non_blocking=True)
                logits[verify_row_num0:, :].copy_(logits1, non_blocking=True)
                b_mtp_index = torch.cat((model_input0.b_mtp_index, model_input1.b_mtp_index), dim=0)
                next_token_ids, next_token_logprobs, output_topk_logprobs = sample(
                    logits, run_reqs, self.eos_id, b_mtp_index=b_mtp_index
                )
                next_token_ranks = self._get_next_token_ranks(logits, next_token_ids)
                (
                    next_token_ids_cpu,
                    next_token_logprobs_cpu,
                    next_token_ranks_cpu,
                ) = self._async_copy_next_token_infos_to_pin_mem(next_token_ids, next_token_logprobs, next_token_ranks)

                b_req_idx = torch.cat((model_input0.b_req_idx, model_input1.b_req_idx), dim=0)
                b_req_mtp_start_loc = gen_b_req_mtp_start_loc(
                    b_mtp_index=b_mtp_index,
                    num_reqs=req_num,
                )
                mtp_accept_len, accepted_index = mtp_utils.verify_mtp_tokens(
                    backend=self,
                    next_token_ids=next_token_ids,
                    b_req_idx=b_req_idx,
                    b_req_mtp_start_loc=b_req_mtp_start_loc,
                    b_mtp_index=b_mtp_index,
                )
                mtp_accept_len0 = mtp_accept_len[:real_request_num0]
                mtp_accept_len1 = mtp_accept_len[real_request_num0:]
                accepted_index_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                    key="accepted_index",
                    gpu_tensor=accepted_index,
                )
                mtp_accept_len_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                    key="mtp_accept_len",
                    gpu_tensor=mtp_accept_len,
                )
                accepted_index_cpu0 = accepted_index_cpu[:verify_row_num0]
                accepted_index_cpu1 = accepted_index_cpu[verify_row_num0:]
                mtp_accept_len_cpu0 = mtp_accept_len_cpu[:real_request_num0]
                mtp_accept_len_cpu1 = mtp_accept_len_cpu[real_request_num0:]
            else:
                b_req_idx = torch.empty((0,), dtype=torch.int32, device=model_input0.b_req_idx.device)
                mtp_accept_len = torch.empty((0,), dtype=torch.int32, device=model_input0.b_req_idx.device)
                mtp_accept_len0 = mtp_accept_len
                mtp_accept_len1 = mtp_accept_len
                b_req_mtp_start_loc = torch.empty((0,), dtype=torch.int32, device=model_input0.b_req_idx.device)
                next_token_ids = torch.empty((0,), dtype=torch.int64, device=model_input0.b_req_idx.device)
            verify_event = torch.cuda.Event()
            verify_event.record()

            target_next_token_ids0 = next_token_ids[:verify_row_num0]
            target_next_token_ids1 = next_token_ids[verify_row_num0:]
            proposal = self.decode_draft_engine.propose_next_overlap(
                target_model_input0=model_input0,
                target_model_output0=model_output0,
                target_next_token_ids0=target_next_token_ids0,
                accept_len0=mtp_accept_len0,
                target_model_input1=model_input1,
                target_model_output1=model_output1,
                target_next_token_ids1=target_next_token_ids1,
                accept_len1=mtp_accept_len1,
                draft_step=spec_plan.draft_step,
            )
            if req_num > 0:
                mtp_utils.scatter_mtp_next_tokens(
                    backend=self,
                    proposal=proposal,
                    target_next_token_ids=next_token_ids,
                    b_req_mtp_start_loc=b_req_mtp_start_loc,
                    b_req_idx=b_req_idx,
                    mtp_accept_len=mtp_accept_len,
                )

            if req_num > 0:
                g_infer_context.req_sampling_manager.update_reqs_out_token_counter_gpu(
                    b_req_idx=b_req_idx,
                    next_token_ids=next_token_ids,
                    mask=accepted_index == 1,
                )
            sync_event = torch.cuda.Event()
            sync_event.record()

        if req_num > 0:
            verify_event.synchronize()
            mtp_utils.record_request_mtp_metrics(
                backend=self,
                decode_reqs=decode_reqs0,
                accept_lengths_cpu=mtp_accept_len_cpu0,
                verify_run_reqs=run_reqs0,
            )
            mtp_utils.record_request_mtp_metrics(
                backend=self,
                decode_reqs=decode_reqs1,
                accept_lengths_cpu=mtp_accept_len_cpu1,
                verify_run_reqs=run_reqs1,
            )
            verify_ok_reqs0 = [req for req, accepted in zip(run_reqs0, accepted_index_cpu0.tolist()) if accepted]
            verify_ok_reqs1 = [req for req, accepted in zip(run_reqs1, accepted_index_cpu1.tolist()) if accepted]
            verify_ok_reqs = verify_ok_reqs0 + verify_ok_reqs1
            update_packs = self._pre_post_handle(verify_ok_reqs, is_chuncked_mode=False)

            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            spec_engine.update_planner_statics(
                plan=spec_plan,
                proposal=proposal,
                req_num=req_num,
                accept_lengths_cpu=mtp_accept_len_cpu,
            )
            select_mask = accepted_index_cpu.to(dtype=torch.bool)
            output_topk_logprobs = [row for row, keep in zip(output_topk_logprobs, select_mask.tolist()) if keep]
            self._post_handle(
                run_reqs=verify_ok_reqs,
                next_token_ids=next_token_ids_cpu[select_mask],
                next_token_logprobs=next_token_logprobs_cpu[select_mask],
                next_token_ranks=next_token_ranks_cpu[select_mask],
                output_topk_logprobs=output_topk_logprobs,
                run_reqs_update_packs=update_packs,
                extra_post_req_handle_func=self.extra_post_req_handle_func,
            )
            event_pack.notify_pre_post_handle()
        else:
            event_pack.notify_forward_and_wait_post_handle()
            sync_event.synchronize()
            event_pack.notify_pre_post_handle()
        return
