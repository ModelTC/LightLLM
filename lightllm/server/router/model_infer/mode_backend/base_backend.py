import atexit
import os
import weakref
import numpy as np
import torch
import time
import threading
import torch.distributed as dist
from typing import List, Tuple, Callable, Optional
from transformers.configuration_utils import PretrainedConfig
from lightllm.utils.config_utils import is_hybrid_att_model
from lightllm.utils.infer_utils import set_random_seed
from lightllm.utils.log_utils import init_logger
from lightllm.models import get_draft_model_class, get_model
from lightllm.server.router.model_infer.infer_batch import (
    InferReq,
    InferReqUpdatePack,
    get_req_hybrid_block_hashs,
)
from lightllm.server.router.model_infer.req_token_index import ReqTokenIndex
from lightllm.server.router.token_load import TokenLoad
from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.expert_parallel_state import (
    disable_eplb_model_init,
)
from lightllm.common.cuda_wrapper import cuda_memcpy_pinned_h2d_batch_async
from lightllm.common.basemodel.logprobs_manager import PromptLogprobsCaptureManager
from lightllm.common.basemodel.moe_route_info_manager import MoeRouteInfoManager
from lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache import HybridAttPagedRadixCache
from lightllm.server.router.dynamic_prompt.radix_cache import RadixCache
from lightllm.common.basemodel.batch_objs import ModelOutput, ModelInput
from lightllm.utils.dist_utils import init_distributed_env
from lightllm.server.core.objs import ShmReqManager, StartArgs
from lightllm.server.core.objs.io_objs import AbortedReqCmd, PdPfDecodeKvReadyCmd
from lightllm.server.embed_cache.utils import MULTIMODAL_TOKEN_ID_START
from lightllm.server.pd_io_struct import PdPfPrefillPromptIdsRef, SwitchRole
from lightllm.server.pd_report.ipc import ReportIpc
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.server.router.model_infer.pin_mem_manager import g_pin_mem_manager
from lightllm.utils.dist_utils import get_global_rank, get_global_world_size, get_dp_size
from lightllm.utils.dist_utils import get_dp_world_size, get_global_dp_rank, get_current_rank_in_dp
from lightllm.utils.dist_utils import get_current_device_id, get_current_rank_in_node, get_node_world_size
from lightllm.utils.dist_utils import (
    get_dp_rank_in_node,
    create_new_group_for_current_dp,
    create_new_group_for_current_node,
)
from lightllm.utils.envs_utils import (
    get_env_start_args,
    enable_radix_tree_timer_merge,
    get_radix_tree_merge_update_delta,
)
from lightllm.distributed import dist_group_manager
from lightllm.distributed.communication_op import (
    all_gather_into_tensor,
    all_reduce,
    broadcast,
)
from lightllm.server.core.objs.shm_objs_io_buffer import ShmObjsIOBuffer
from lightllm.server.router.model_infer.mode_backend.overlap_events import OverlapEventManager, OverlapEventPack
from lightllm.server.router.model_infer.mode_backend.generic_post_process import TopkLogprobRows, sample
from lightllm.common.basemodel.triton_kernel.gather_token_id import scatter_token
from lightllm.server.pd_io_struct import PDChunckedTransTaskRet
from lightllm.server.multi_level_kv_cache import (
    CacheTier,
    create_cache_placement_controller,
)
from .prefill_queue_strategy import create_prefill_queue_strategy
from .multi_level_kv_cache import MultiLevelKvCacheModule
from lightllm.utils.profiler import ProcessProfiler, ProfilerCmd, DecodeTimeLog, PrefillTimeLog


class ModeBackend:
    def __init__(self) -> None:
        self.shm_req_manager = ShmReqManager()

        self.overlap_event_manager = OverlapEventManager()
        # Backend-specific scheduling; output constraints preserve overlap.
        self.support_overlap = True

        # extra_post_req_handle_func 用于添加请求InferReq的状态变化中添加额外的后处理信息，主要是状态机相关的调整等。
        self.extra_post_req_handle_func: Optional[Callable[[InferReq, int, float], None]] = None

        self.enable_decode_microbatch_overlap = get_env_start_args().enable_decode_microbatch_overlap
        self.enable_prefill_microbatch_overlap = get_env_start_args().enable_prefill_microbatch_overlap
        self.spec_engine = None
        self.decode_timelog = None
        self.prefill_timelog = None
        self.yoco_phase_batcher = None

        # 控制 _get_classed_reqs 分类的参数变量，不同的 backend 具有可能需要不同的分类运行条件。
        self.classed_req_no_decode = False
        self.classed_req_strict_prefill = True
        self.shutdown_requested = threading.Event()
        self.inference_stopped = threading.Event()

        # pd mode callback func
        self.pd_prefill_chunked_handle_func: Optional[Callable[[InferReq, int, float, int], None]] = None

        # counter
        self._radix_tree_merge_counter: int = 0
        self._enable_radix_tree_timer_merge: bool = enable_radix_tree_timer_merge()
        self._radix_tree_merge_update_delta: int = get_radix_tree_merge_update_delta()
        # 已提交执行的 prefill token 总数，作为 HRRN 与墙上时间无关的 aging 轴。
        self.processed_prefill_tokens: int = 0
        self.enable_prefill_inflight_coalesce: bool = (
            os.getenv("LIGHTLLM_PREFILL_INFLIGHT_COALESCE", "0").strip() == "1"
        )
        self.prefill_coalesce_min_tokens: int = max(
            512, int(os.getenv("LIGHTLLM_PREFILL_COALESCE_MIN_TOKENS", "4096") or "4096")
        )
        self.prefill_coalesce_max_wait_s: float = max(
            0.0, float(os.getenv("LIGHTLLM_PREFILL_COALESCE_MAX_WAIT_S", "15.0") or "15.0")
        )
        raw_coal_hard = os.getenv("LIGHTLLM_PREFILL_COALESCE_HARD_MAX_WAIT_S", "").strip()
        if raw_coal_hard:
            hard_val = float(raw_coal_hard)
            if hard_val < 0.0:
                raise ValueError(f"LIGHTLLM_PREFILL_COALESCE_HARD_MAX_WAIT_S must be >= 0, got {raw_coal_hard!r}")
            self.prefill_coalesce_hard_max_wait_s: float = hard_val
        else:
            self.prefill_coalesce_hard_max_wait_s: float = (
                max(self.prefill_coalesce_max_wait_s * 6.0, 90.0) if self.prefill_coalesce_max_wait_s > 0.0 else 0.0
            )
        raw_partial_first_min = os.getenv("LIGHTLLM_PREFILL_PARTIAL_FIRST_MIN_TOKENS", "").strip()
        if raw_partial_first_min:
            pf_min = int(raw_partial_first_min)
            if pf_min < 0:
                raise ValueError(
                    f"LIGHTLLM_PREFILL_PARTIAL_FIRST_MIN_TOKENS must be >= 0, got {raw_partial_first_min!r}"
                )
            self.prefill_partial_first_min_tokens: Optional[int] = pf_min
        else:
            self.prefill_partial_first_min_tokens: Optional[int] = None
        self.enable_prefill_progressive_radix_publish: bool = (
            os.getenv("LIGHTLLM_PREFILL_PROGRESSIVE_RADIX_PUBLISH", "0").strip() == "1"
        )
        self.prefill_progressive_publish_tokens: int = max(
            512, int(os.getenv("LIGHTLLM_PREFILL_PROGRESSIVE_PUBLISH_TOKENS", "16384") or "16384")
        )
        # Decoupled from LIGHTLLM_PREFILL_PROGRESSIVE_RADIX_PUBLISH: default OFF so local 16K
        # progressive publish + local rematch run without per-step cross-DP rematch overhead.
        raw_cross_dp_rematch = os.getenv("LIGHTLLM_PREFILL_CROSS_DP_REMATCH", "0").strip().lower()
        self.enable_prefill_cross_dp_rematch: bool = raw_cross_dp_rematch in ("1", "true", "yes", "on")
        self.prefill_cross_dp_rematch_min_steps: int = max(
            1, int(os.getenv("LIGHTLLM_PREFILL_CROSS_DP_REMATCH_MIN_STEPS", "8") or "8")
        )
        self.prefill_cross_dp_rematch_min_epoch_delta: int = max(
            1, int(os.getenv("LIGHTLLM_PREFILL_CROSS_DP_REMATCH_MIN_EPOCH_DELTA", "1") or "1")
        )
        self._cross_dp_epoch_shm = None
        self._last_cross_dp_epoch_sum: int = 0
        self._cross_dp_global_epoch: int = 0
        self._cross_dp_scan_cursor: int = 0
        self._cross_dp_rematch_step_counter: int = 0
        self._cross_dp_last_rematch_step: int = -self.prefill_cross_dp_rematch_min_steps
        self._shm_cross_dp_rematch = None
        self.host_prefix_l2 = None
        self.tp_sched_gloo_group = None
        self._shm_tp_sched = None
        self._shm_tp_sched_ts_buf = np.zeros(1, dtype=np.int64)
        self._shm_tp_sched_cp_guard_buf = np.zeros(8, dtype=np.int64)
        pass

    def init_model(self, kvargs):
        self.args: StartArgs = kvargs.get("args", None)
        assert self.args is not None
        # p d 分离模式下会有特殊的一些初始化, 所以需要传递
        # 模式参数到模型的初始化过程中进行控制
        self.run_mode = self.args.run_mode
        self.is_multimodal = False
        self.nnodes = self.args.nnodes
        self.node_rank = self.args.node_rank
        self.world_size = kvargs["world_size"]
        self.dp_size = self.args.dp
        # dp_size_in_node 计算兼容多机纯tp的运行模式，这时候 1 // 2 == 0, 需要兼容
        self.dp_size_in_node = max(1, self.dp_size // self.nnodes)
        self.load_way = kvargs["load_way"]
        self.disable_chunked_prefill = self.args.disable_chunked_prefill
        self.chunked_prefill_size = self.args.chunked_prefill_size
        self.use_dynamic_prompt_cache = not self.args.disable_dynamic_prompt_cache
        self.batch_max_tokens = self.args.batch_max_tokens
        self.eos_id: List[int] = kvargs.get("eos_id", [2])
        self.disable_cudagraph = self.args.disable_cudagraph
        self.is_multinode_tp = self.args.nnodes > 1 and self.args.dp == 1
        self.is_pd_mode = self.run_mode in ["prefill", "decode"]
        self.is_pd_decode_mode = self.run_mode == "decode"

        self.logger = init_logger(__name__)

        self.weight_dir = kvargs["weight_dir"]
        max_total_token_num = kvargs["max_total_token_num"]

        init_distributed_env(kvargs)
        self.init_rank_infos()
        group_size = (
            2 if (self.args.enable_decode_microbatch_overlap or self.args.enable_prefill_microbatch_overlap) else 1
        )
        dist_group_manager.create_groups(group_size=group_size)  # set the default group

        self.shared_token_load = TokenLoad("shared_token_load", self.dp_size_in_node)

        if self.args.enable_multimodal:
            g_infer_context.init_cpu_embed_cache_client()

        model_cfg, _ = PretrainedConfig.get_config_dict(self.weight_dir)

        model_kvargs = {
            "weight_dir": self.weight_dir,
            "max_total_token_num": max_total_token_num,
            "load_way": self.load_way,
            "max_req_num": kvargs.get("max_req_num", 1000),
            "max_seq_length": kvargs.get("max_seq_length", 1024 * 5),
            "return_all_prompt_logics": self.args.enable_prompt_logprobs,
            "disable_chunked_prefill": self.disable_chunked_prefill,
            "data_type": kvargs.get("data_type", "float16"),
            "graph_max_batch_size": kvargs.get("graph_max_batch_size", 16),
            "graph_max_len_in_batch": kvargs.get("graph_max_len_in_batch", 8196),
            "disable_cudagraph": kvargs.get("disable_cudagraph", False),
            "mem_fraction": kvargs.get("mem_fraction", 0.9),
            "batch_max_tokens": kvargs.get("batch_max_tokens", None),
            "quant_type": kvargs.get("quant_type", None),
            "quant_cfg": kvargs.get("quant_cfg", None),
            "expert_dtype": kvargs.get("expert_dtype", None),
            "run_mode": "normal" if os.getenv("LIGHTLLM_PD_SWING") == "1" else self.run_mode,
        }
        self.model, self.is_multimodal = get_model(model_cfg, model_kvargs)
        self.model: TpPartBaseModel = self.model  # for easy typing
        self.draft_models = []
        if self.args.mtp_mode is not None:
            self.init_mtp_draft_model(model_kvargs)
        from lightllm.utils.envs_utils import set_model_init_status
        from lightllm.utils.torch_memory_saver_utils import MemoryTag
        from lightllm.common.attention_state import AttentionStateManager
        from lightllm.common.req_manager import ReqManager

        models = (self.model, *self.draft_models)
        assert all(getattr(item, "att_state_manager", None) is None for item in models), "resources already initialized"
        assert all(
            item.max_req_num == self.model.max_req_num for item in models
        ), "models must share the request domain"
        # main/draft 共用请求映射；按所有模型的最大需求分配，再逐模型绑定。
        max_seq_len = max(item.get_req_manager_max_seq_len() for item in models)
        with self.model.torch_memory_saver.region(tag=MemoryTag.KV_CACHE):
            req_manager = ReqManager(max_request_num=self.model.max_req_num, max_sequence_length=max_seq_len)
        for item in models:
            item.bind_req_manager(req_manager=req_manager)
        for item in models:
            item.prepare_attention_states()
        manager: AttentionStateManager = self.model.att_state_manager
        assert all(item.att_state_manager is manager for item in models), "models must share one resource manager"
        with self.model.torch_memory_saver.region(tag=MemoryTag.KV_CACHE):
            manager.finish_state_registration()
            manager.load_full_att_calibration(args=self.model.args)
            extra_reserved_bytes = sum(
                sum(item._get_post_profile_memory_reservations().values()) for item in models
            )
            manager.initialize_storage(
                self.model.args,
                token_capacity=self.model.max_total_token_num,
                mem_fraction=self.model.mem_fraction,
                extra_reserved_bytes=extra_reserved_bytes,
            )
        for item in models:
            item.init_runtime()
        torch.cuda.empty_cache()
        set_model_init_status(True)
        set_random_seed(2147483647)
        # 请求侧按模型配置生成 Hybrid 哈希，必须与推理侧选择的缓存路径一致。
        self.is_hybrid_att_model = bool(self.model.att_state_manager.get_bounded_attention_states())
        configured_hybrid = is_hybrid_att_model(self.args.model_dir)
        assert self.is_hybrid_att_model == configured_hybrid, (
            f"Hybrid attention mismatch for {self.args.model_dir}: "
            f"config={configured_hybrid}, registered bounded attention states={self.is_hybrid_att_model}"
        )

        if not self.use_dynamic_prompt_cache:
            self.radix_cache = None
        else:
            if self.is_hybrid_att_model:
                self.radix_cache = HybridAttPagedRadixCache(
                    total_token_num=self.model.att_state_manager.full_att_allocator.size,
                    rank_in_node=self.rank_in_node,
                    hash_page_size=self.args.linear_att_hash_page_size,
                    big_page_num=self.args.linear_att_page_block_num,
                    att_state_manager=self.model.att_state_manager,
                )
            else:
                self.radix_cache = RadixCache(
                    total_token_num=self.model.att_state_manager.full_att_allocator.size,
                    rank_in_node=self.rank_in_node,
                    att_state_manager=self.model.att_state_manager,
                    page_size=self.args.page_size,
                )

        self.logger.info(f"loaded model class {self.model.__class__}")

        cache_placement_controller = create_cache_placement_controller(
            args=self.args,
            radix_cache=self.radix_cache,
        )

        g_infer_context.register(
            backend=self,
            req_manager=self.model.req_manager,
            radix_cache=self.radix_cache,
            shm_req_manager=self.shm_req_manager,
            vocab_size=self.model.vocab_size,
            cache_placement_controller=cache_placement_controller,
            token_lookback_depth=getattr(self.model, "token_lookback_depth", 0),
        )
        from lightllm.common.kv_cache.host_prefix_l2 import HostPrefixL2Manager

        # 初始化 dp 模式使用的通信 tensor, 对于非dp模式，不会使用到
        if self.dp_size > 1:
            self.dp_control_tensor = torch.zeros(4, dtype=torch.int32, device="cpu", requires_grad=False)
            self.dp_reduce_tensor = torch.tensor([0], dtype=torch.int32, device="cuda", requires_grad=False)

        # 用于协同读取 ShmObjsIOBuffer 中的请求信息的通信tensor和通信组对象。
        self.node_broadcast_tensor = torch.zeros(1, dtype=torch.int32, device="cpu", requires_grad=False)
        self.node_gloo_group = create_new_group_for_current_node("gloo")
        self.node_nccl_group = create_new_group_for_current_node("nccl")
        self.tp_sched_gloo_group = create_new_group_for_current_dp("gloo") if self.dp_world_size > 1 else None
        if self.dp_world_size > 1 and self.dp_size_in_node == 1 and self.nnodes == 1:
            self._init_single_dp_tp_sched_shm()

        self.host_prefix_l2 = HostPrefixL2Manager.maybe_create(self)
        self.decode_delta = None
        delta_enabled = os.getenv("LIGHTLLM_CLUSTER_L2_DECODE_DELTA") == "1" and self.is_pd_decode_mode
        if os.getenv("LIGHTLLM_CLUSTER_L2_NODES") and (not self.is_pd_decode_mode or delta_enabled):
            if not getattr(self.host_prefix_l2, "cluster", None):
                raise RuntimeError("Cluster L2 requires an active node-shared HostPrefixL2 manager on every rank")
            if self.host_prefix_l2.big_page_tokens != int(os.getenv("LIGHTLLM_CLUSTER_L2_PAGE_TOKENS", "8192")):
                raise ValueError("Inconsistent cluster L2 and hybrid page sizes")
        if delta_enabled:
            from lightllm.common.kv_cache.decode_delta import DecodeDelta

            self.decode_delta = DecodeDelta(self.host_prefix_l2)

        prefill_timelog_every = int(os.getenv("LIGHTLLM_P_PREFILL_TIMELOG_EVERY", "0"))
        if prefill_timelog_every > 0 and self.run_mode in ("prefill", "normal"):
            self.prefill_timelog = PrefillTimeLog(
                every=prefill_timelog_every,
                rank=get_global_rank(),
                dp_size=self.dp_size,
            )
        from lightllm.server.router.model_infer.mode_backend.yoco_phase_batcher import create_yoco_phase_batcher

        self.yoco_phase_batcher = create_yoco_phase_batcher(self)

        # 用于在多节点tp模式下协同读取 ShmObjsIOBuffer 中的请求信息的通信tensor和通信组对象。
        if self.is_multinode_tp:
            self.multinode_tp_gather_item_tensor = torch.tensor([0], dtype=torch.int32, device="cuda")
            self.multinode_tp_all_gather_tensor = torch.tensor(
                [0 for _ in range(self.global_world_size)], dtype=torch.int32, device="cuda", requires_grad=False
            )
            self.multinode_tp_nccl_group = dist.new_group(
                [rank for rank in range(self.global_world_size)], backend="nccl"
            )

        if self.args.run_mode in ["prefill", "decode"] or self.args.enable_dp_prompt_cache_fetch:
            from lightllm.server.router.model_infer.shared_att_resources_utils import publish_att_resources

            # PD 和 DP 使用独立导出，避免 PD 读者收到大小页池或 DP 读者丢失页池。
            if self.args.run_mode in ("prefill", "decode"):
                publish_att_resources(
                    self.model.att_state_manager,
                    self.model.req_manager.req_to_token_indexs,
                    kind="pd",
                    reader_count=self.node_world_size * (2 if os.getenv("LIGHTLLM_PD_SWING") == "1" else 1),
                )
            if self.args.enable_dp_prompt_cache_fetch:
                publish_att_resources(
                    self.model.att_state_manager,
                    self.model.req_manager.req_to_token_indexs,
                    kind="dp",
                    reader_count=self.dp_size_in_node - 1,
                )
            dist.barrier(group=self.node_nccl_group)

        # 同一 DP 组内只需主 rank 初始化真实的 capture buffer 并执行后续相关操作；
        # 非主 rank 不需要分配 buffer，避免重复占用内存。
        if self.is_master_in_dp:
            # Capture 只保存 allocator 管理的真实 KV 槽位，HOLD 页对应的 padding 写入由 kernel 过滤。
            kv_cache_size = self.model.att_state_manager.full_att_allocator.size
            if self.args.enable_prompt_logprobs:
                mgr = PromptLogprobsCaptureManager.get_instance()
                if mgr is not None:
                    mgr.init_capture_buffer(kv_cache_size=kv_cache_size)
            if self.args.enable_return_routed_experts:
                mgr = MoeRouteInfoManager.get_instance()
                if mgr is not None:
                    mgr.init_capture_buffer(kv_cache_size=kv_cache_size)

        self.init_custom()

        if self.args.enable_dp_prompt_cache_fetch:
            self.init_dp_kv_shared()

        self.shm_reqs_io_buffer = ShmObjsIOBuffer()
        # 只会在 pd pd 模式下才会使用，用于上传分块传输任务是否成功。
        self.shm_pd_trans_io_buffer = ShmObjsIOBuffer(tail_str="pd")

        if self.args.mtp_mode is not None:
            self.init_spec_engine()

        if self.args.enable_cpu_cache:
            self.multi_level_cache_module = MultiLevelKvCacheModule(self)

        prof_name = f"lightllm-model_backend-node{self.node_rank}_dev{get_current_device_id()}"
        prof_mode = self.args.enable_profiling
        self.profiler = ProcessProfiler(mode=prof_mode, name=prof_name, use_multi_thread=True) if prof_mode else None
        timelog_every = int(os.getenv("LIGHTLLM_D_DECODE_TIMELOG_EVERY", "0"))
        if timelog_every:
            if (
                self.run_mode not in ("decode", "normal")
                or self.args.mtp_mode != "dspark"
                or self.dp_size <= 1
                or self.enable_decode_microbatch_overlap
            ):
                raise ValueError("Decode timelog requires non-overlap DP DSpark decode")
            self.decode_timelog = DecodeTimeLog(every=timelog_every, rank=get_global_rank())

        if self.args.enable_prefill_eplb:
            from lightllm.server.router.model_infer.mode_backend.eplb_manager import EPLBManager

            self.model.eplb_manager = EPLBManager(self.model)
            dist.barrier()

        # 策略可能读取模型、缓存管理器和 rank 等全局调度状态，因此在 backend 完成初始化后再创建。
        self.prefill_queue_strategy = create_prefill_queue_strategy(self)

        # vLLM-style post-init GC freeze + Gen-2 pause observer (eliminates DP8 GC stalls).
        from lightllm.utils.gc_utils import configure_process_gc

        configure_process_gc(
            process_label=f"model_infer_{getattr(self, 'run_mode', 'unknown')}",
            rank=getattr(self, "global_rank", None),
        )

        # 启动infer_loop_thread, 启动两个线程进行推理，对于具备双batch推理折叠得场景
        # 可以降低 cpu overhead，大幅提升gpu得使用率。
        self.infer_loop_thread = threading.Thread(target=self.infer_loop, daemon=True)
        self.infer_loop_thread.start()
        self.infer_loop_thread1 = threading.Thread(target=self.infer_loop, daemon=True)
        self.infer_loop_thread1.start()
        return

    def init_custom(self):
        pass

    def init_dp_kv_shared(self):
        from lightllm.server.router.model_infer.mode_backend.dp_backend.dp_shared_kv_trans import DPKVSharedMoudle
        from lightllm.server.router.model_infer.shared_att_resources_utils import load_att_resources

        torch.cuda.set_device(get_current_device_id())

        self.dp_kv_shared_module = DPKVSharedMoudle(
            max_req_num=self.args.running_max_req_size,
            dp_size_in_node=self.dp_size_in_node,
            backend=self,
        )
        if self.dp_size_in_node > 1:
            local_xrem = bool(getattr(self, "enable_prefill_cross_dp_rematch", False))
            gloo_group = getattr(self, "node_gloo_group", None)
            if gloo_group is not None and dist.is_available() and dist.is_initialized():
                xrem_flag = torch.tensor([1 if local_xrem else 0], dtype=torch.int32, device="cpu")
                dist.all_reduce(xrem_flag, op=dist.ReduceOp.MIN, group=gloo_group)
                self.enable_prefill_cross_dp_rematch = bool(xrem_flag.item())

        if self.dp_size_in_node > 1 and getattr(self, "enable_prefill_cross_dp_rematch", False):
            from lightllm.server.core.objs.shm_array import ShmArray

            self._cross_dp_epoch_shm = ShmArray(
                name="dp_radix_publish_epoch",
                shape=(self.dp_size_in_node, 2),
                dtype=np.int64,
            )
            self._cross_dp_epoch_shm.create_shm()
            if self.is_master_in_node:
                self._cross_dp_epoch_shm.arr.fill(0)

        # 每个 DP 只保留对应 TP 分片，统一以节点内 DP rank 索引。
        self.dp_att_state_managers = {}
        self.dp_req_to_token_indices = {}
        # 取节点内的 TP 起点，兼容单个 TP 组跨节点、rank_in_dp 超过本节点 rank 范围的情况。
        for dp_rank, rank_idx in enumerate(
            range(self.rank_in_node % self.dp_world_size, self.node_world_size, self.dp_world_size)
        ):
            if rank_idx != self.rank_in_node:
                att_state_manager, req_to_token_indices = load_att_resources(rank_idx, kind="dp")
                att_state_manager.get_dp_shared_operator().register_page_pools_pin_memory()
            else:
                att_state_manager = self.model.att_state_manager
                req_to_token_indices = self.model.req_manager.req_to_token_indexs
            self.dp_att_state_managers[dp_rank] = att_state_manager
            self.dp_req_to_token_indices[dp_rank] = req_to_token_indices
        return

    def get_max_total_token_num(self):
        return self.model.att_state_manager.full_att_allocator.size

    def infer_loop(self):
        raise NotImplementedError()

    def prefill(self, event_pack: OverlapEventPack, prefill_reqs: List[InferReq]):
        raise NotImplementedError()

    def decode(self, event_pack: OverlapEventPack, decode_reqs: List[InferReq]):
        raise NotImplementedError()

    def init_mtp_draft_model(self, main_kvargs: dict):
        self.max_draft_step = self.args.mtp_step
        self.draft_models = []
        spec_mode = self.args.mtp_mode
        is_chained_draft = spec_mode in ("vanilla_with_att", "vanilla_no_att")

        draft_model_count = self.max_draft_step if is_chained_draft else 1
        from lightllm.common.attention_state.utils import MAX_DRAFT_MODELS

        assert 0 < draft_model_count <= MAX_DRAFT_MODELS, "at most 36 draft models are supported"
        draft_model_dirs = self.args.mtp_draft_model_dir
        assert draft_model_dirs is not None
        assert len(draft_model_dirs) >= draft_model_count

        for i in range(draft_model_count):
            draft_model_cfg, _ = PretrainedConfig.get_config_dict(draft_model_dirs[i])
            draft_model_kvargs = {
                "weight_dir": draft_model_dirs[i],
                "max_total_token_num": main_kvargs["max_total_token_num"],
                "load_way": main_kvargs["load_way"],
                "max_req_num": main_kvargs.get("max_req_num", 1000),
                "max_seq_length": main_kvargs.get("max_seq_length", 1024 * 5),
                "return_all_prompt_logics": False,
                "disable_chunked_prefill": self.disable_chunked_prefill,
                "data_type": main_kvargs.get("data_type", "float16"),
                "graph_max_batch_size": main_kvargs["graph_max_batch_size"],
                "graph_max_len_in_batch": main_kvargs.get("graph_max_len_in_batch", 8196),
                "disable_cudagraph": main_kvargs.get("disable_cudagraph", False),
                "mem_fraction": main_kvargs["mem_fraction"],
                "batch_max_tokens": main_kvargs.get("batch_max_tokens", None),
                "quant_type": main_kvargs.get("quant_type", None),
                "quant_cfg": main_kvargs.get("quant_cfg", None),
                "expert_dtype": main_kvargs.get("expert_dtype", None),
                "run_mode": "normal",
                "main_model": self.model,
                "mtp_previous_draft_models": self.draft_models.copy(),
            }

            draft_model_class = get_draft_model_class(
                model_cfg=draft_model_cfg,
                spec_mode=spec_mode,
            )
            with disable_eplb_model_init():
                draft_model = draft_model_class(draft_model_kvargs)
            self.draft_models.append(draft_model)

            self.logger.info(f"loaded speculative draft model class {self.draft_models[i].__class__}")
        return

    def _async_copy_next_token_infos_to_pin_mem(
        self,
        next_token_ids: torch.Tensor,
        next_token_logprobs: torch.Tensor,
        next_token_ranks: torch.Tensor,
    ):
        """
        把 next token id / logprobs / ranks 异步拷到 pinned memory，
        供后续 post_handle 读取。ranks 始终有值（不需要时为常量 -1）。
        """
        next_token_ids_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
            key="next_token_ids",
            gpu_tensor=next_token_ids,
        )
        next_token_logprobs_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
            key="next_token_logprobs",
            gpu_tensor=next_token_logprobs,
        )
        # 仅 enable_rl 需要真实 rank；否则跳过 D2H，返回常量 -1。
        if self.args.enable_rl:
            next_token_ranks_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(
                key="next_token_ranks",
                gpu_tensor=next_token_ranks,
            )
        else:
            next_token_ranks_cpu = g_pin_mem_manager.get_const_cpu_tensor(
                key="next_token_ranks",
                shape=next_token_ids_cpu.shape,
                fill_value=-1,
                dtype=torch.int32,
            )
        return next_token_ids_cpu, next_token_logprobs_cpu, next_token_ranks_cpu

    def _get_next_token_ranks(self, logits: torch.Tensor, next_token_ids: torch.Tensor) -> torch.Tensor:
        """计算（或占位）每个 next token 在 vocab 上的 1-based rank（GPU tensor）。

        仅 ``--enable_rl`` 时做真实 rank；否则返回 GPU 常量 ``-1``，避免 O(batch * vocab) 比较。
        下游 async_copy 在同样条件下会忽略该返回值。
        """
        if not self.args.enable_rl:
            return g_pin_mem_manager.get_const_gpu_tensor(
                key="next_token_ranks",
                shape=next_token_ids.shape,
                fill_value=-1,
                dtype=torch.int32,
            )
        selected_logits = logits.gather(1, next_token_ids.long().view(-1, 1))
        return (logits > selected_logits).sum(dim=-1, dtype=torch.int32) + 1

    def _capture_prompt_logprobs_if_needed(
        self,
        model_input: ModelInput,
        run_reqs: List[InferReq],
        prompt_logits: Optional[torch.Tensor],
    ) -> None:
        # 仅在开启 return_all_prompt_logics（如 enable_prompt_logprobs）且存在完整的
        # prefill logits 时，才需要捕获每个 prompt token 的 logprobs 信息。此时用于采样
        # 的 logits 已经只对应每个请求最后一个位置，无需再处理。
        if not self.model.return_all_prompt_logics or prompt_logits is None:
            return

        mgr = PromptLogprobsCaptureManager.get_instance()
        mem_indexes = self.model._select_mem_indexes(model_input)

        start_loc = 0
        for req_obj in run_reqs:
            q_len, _ = req_obj.prefill_need_token_num(is_chuncked_prefill=not self.disable_chunked_prefill)
            topk = req_obj.sampling_param.shm_param.prompt_logprobs
            capture_count = min(q_len, req_obj.shm_req.input_len - req_obj.cur_kv_len - 1)
            if capture_count > 0 and topk == 0 and self.is_master_in_dp:
                # prompt_logprobs=0 返回真实命中的 prompt token，
                # rank 必须基于全 vocab 计算，不能用 top-k 列表位置替代。
                logit_rows = prompt_logits[start_loc : start_loc + capture_count]
                target_start = req_obj.cur_kv_len + 1
                target_end = target_start + capture_count
                target_token_ids = torch.tensor(
                    req_obj.shm_req.shm_prompt_ids.arr[target_start:target_end].copy(),
                    dtype=torch.long,
                    device=logit_rows.device,
                )
                target_logits = logit_rows.gather(1, target_token_ids.long().view(-1, 1)).view(-1)
                logprobs = target_logits.float() - torch.logsumexp(logit_rows.float(), dim=-1)
                ranks = (logit_rows > target_logits.view(-1, 1)).sum(dim=-1, dtype=torch.int32) + 1
                req_obj.prompt_selected_logprobs.add_chunk(target_start, target_end, logprobs, ranks)
            elif capture_count > 0 and topk > 0 and mgr is not None and mgr.is_buffer_initialized():
                logit_rows = prompt_logits[start_loc : start_loc + capture_count]
                log_normalizer = torch.logsumexp(logit_rows.float(), dim=-1)
                valid_topk = min(topk, logit_rows.shape[-1])
                top_logits, top_token_ids = logit_rows.topk(valid_topk, dim=-1)
                top_token_ids = top_token_ids.to(torch.int32)
                top_logprobs = top_logits.float() - log_normalizer.view(-1, 1)
                if valid_topk < topk:
                    padding = (0, topk - valid_topk)
                    top_token_ids = torch.nn.functional.pad(top_token_ids, padding, value=-1)
                    top_logprobs = torch.nn.functional.pad(top_logprobs, padding, value=float("-inf"))
                mgr.capture(
                    mem_indexes=mem_indexes[start_loc : start_loc + capture_count],
                    top_token_ids=top_token_ids,
                    top_logprobs=top_logprobs,
                )
            start_loc += q_len
        return

    def _try_read_new_reqs(self):
        if self.is_multinode_tp:
            self._try_read_new_reqs_multinode_tp()
        else:
            self._try_read_new_reqs_normal()

        # on each loop thread
        if self.profiler is not None:
            self.profiler.multi_thread_helper()
        return

    def _try_read_new_reqs_normal(self):
        tl = getattr(self, "prefill_timelog", None)
        t_start = time.perf_counter() if tl is not None else 0.0
        init_reqs_ms = 0.0
        cross_dp_rematch_ms = 0.0
        pd_kv_wait_ms = 0.0

        # Publish newly-completed big-page prefixes before broadcasting cross-DP epoch flags
        # so peer DP ranks see advanced epochs immediately with zero extra Gloo collectives.
        if getattr(self, "enable_prefill_progressive_radix_publish", False):
            self._progressive_publish_ready_reqs()

        cross_dp_shm = getattr(self, "_cross_dp_epoch_shm", None)
        cross_dp_enabled = (
            getattr(self, "enable_prefill_cross_dp_rematch", False)
            and cross_dp_shm is not None
            and getattr(self, "dp_kv_shared_module", None) is not None
            and getattr(self, "dp_size_in_node", 1) > 1
            and getattr(g_infer_context, "is_hybrid_att_model", False)
            and g_infer_context.radix_cache is not None
        )
        if cross_dp_enabled and self.is_master_in_dp:
            t_xscan = time.perf_counter() if tl is not None else 0.0
            cross_dp_shm.arr[self.dp_rank_in_node, 0] = getattr(g_infer_context, "radix_cache_insert_epoch", 0)
            cross_dp_shm.arr[self.dp_rank_in_node, 1] = self._count_unstarted_cross_dp_candidates()
            if tl is not None:
                cross_dp_rematch_ms += (time.perf_counter() - t_xscan) * 1000.0

        if self.is_master_in_node:
            flags = 1 if self.shm_reqs_io_buffer.is_ready() else 0
            if cross_dp_enabled:
                t_xgate = time.perf_counter() if tl is not None else 0.0
                if self._should_trigger_cross_dp_rematch(cross_dp_shm):
                    flags |= 2
                if tl is not None:
                    cross_dp_rematch_ms += (time.perf_counter() - t_xgate) * 1000.0
            self.node_broadcast_tensor.fill_(flags)

        src_rank_id = self.args.node_rank * self.node_world_size
        broadcast(self.node_broadcast_tensor, src=src_rank_id, group=self.node_gloo_group, async_op=False)
        broadcast_flags = int(self.node_broadcast_tensor.item())
        if broadcast_flags & 1:
            t_init = time.perf_counter() if tl is not None else 0.0
            self._read_reqs_buffer_and_init_reqs()
            if tl is not None:
                init_reqs_ms = (time.perf_counter() - t_init) * 1000.0
        if (broadcast_flags & 2) and cross_dp_enabled:
            self._cross_dp_global_epoch += 1
            t_xrem = time.perf_counter() if tl is not None else 0.0
            self._run_cross_dp_rematch()
            if tl is not None:
                cross_dp_rematch_ms += (time.perf_counter() - t_xrem) * 1000.0

        # pd mode 从 shm_pd_trans_io_buffer 读取分块传输的完成进度。
        if self.is_pd_mode:
            if self.is_master_in_node:
                if self.shm_pd_trans_io_buffer.claim_ready():
                    self.node_broadcast_tensor.fill_(1)
                else:
                    self.node_broadcast_tensor.fill_(0)

            src_rank_id = self.args.node_rank * self.node_world_size
            broadcast(self.node_broadcast_tensor, src=src_rank_id, group=self.node_gloo_group, async_op=False)
            new_buffer_is_ready = self.node_broadcast_tensor.item()
            if new_buffer_is_ready:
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

    def _try_read_new_reqs_multinode_tp(self):
        """
        多节点tp模式下,需要协调所有rank的行为同步。
        """
        if self.shm_reqs_io_buffer.is_ready():
            self.multinode_tp_gather_item_tensor.fill_(1)
        else:
            self.multinode_tp_gather_item_tensor.fill_(0)
        all_gather_into_tensor(
            self.multinode_tp_all_gather_tensor,
            self.multinode_tp_gather_item_tensor,
            group=self.multinode_tp_nccl_group,
            async_op=False,
        )
        new_buffer_is_readys = self.multinode_tp_all_gather_tensor.detach().cpu().numpy()
        new_buffer_is_ready = np.all(new_buffer_is_readys == 1)

        if new_buffer_is_ready:
            self._read_reqs_buffer_and_init_reqs()

        assert self.is_pd_mode is False
        return

    def _read_reqs_buffer_and_init_reqs(self):
        cmds: List = self.shm_reqs_io_buffer.read_obj()
        self.shm_reqs_io_buffer.sub_state()
        if cmds:
            init_reqs = []
            for obj in cmds:
                if isinstance(obj, tuple):
                    init_reqs.append(obj)
                elif isinstance(obj, AbortedReqCmd):
                    if obj.req_id in g_infer_context.requests_mapping:
                        req: InferReq = g_infer_context.requests_mapping[obj.req_id]
                        req.infer_aborted = True
                elif isinstance(obj, PdPfDecodeKvReadyCmd):
                    self._on_pf_decode_kv_ready(req_id=obj.req_id)
                elif isinstance(obj, SwitchRole):
                    self.switch_role(obj.mode, obj.epoch)
                elif isinstance(obj, ProfilerCmd):
                    if self.profiler is not None:
                        self.profiler.cmd(obj)
                else:
                    assert False, f"error type {type(obj)}"
            if init_reqs:
                self._init_reqs(reqs=init_reqs)
        return

    def _on_pf_decode_kv_ready(self, req_id: int) -> None:
        """PD 分离的 Prefill 先推理模式才处理这条命令。其他模式收到时忽略。"""
        return

    def _read_pd_trans_io_buffer_and_update_req_status(self):
        cmds: List[PDChunckedTransTaskRet] = self.shm_pd_trans_io_buffer.read_obj()
        self.shm_pd_trans_io_buffer.sub_state()
        if cmds:
            for obj in cmds:
                if obj.request_id in g_infer_context.requests_mapping:
                    req: InferReq = g_infer_context.requests_mapping[obj.request_id]
                    if obj.has_error:
                        req.pd_task_failed_num += 1
                    else:
                        req.pd_task_success_num += 1
                        # pd decode 节点需要预填充 prefill 节点发送过来的产生的首token信息，以使
                        # 推理过程可以继续。若携带首 token 的任务（如小包 att_state）早于 KV 页到达，
                        # 先暂存，待该请求全部 PD 任务成功后再统一发布首 token，避免提前拉长 t1_to_t2_ms
                        # 或在后续 KV 页失败时误发首 token。
                        if self.is_pd_decode_mode:
                            if obj.first_gen_token_id is not None:
                                req._pending_first_gen_token = (obj.first_gen_token_id, obj.first_gen_token_logprob)
                                pd_task_num_chk = getattr(req, "pd_task_num", 0)
                                if pd_task_num_chk > 0 and req.pd_task_success_num < pd_task_num_chk:
                                    req._pd_out_of_order_att_state = True
                            ModeBackend._maybe_publish_pending_first_gen_token(self, req)
        return

    def _maybe_publish_pending_first_gen_token(self, req: InferReq) -> None:
        """Publish buffered PD first_gen_token_id once all KV tasks succeeded AND async grammar is ready."""
        pending_first = getattr(req, "_pending_first_gen_token", None)
        if pending_first is None:
            return
        pd_task_num = getattr(req, "pd_task_num", 0)
        pd_task_failed_num = getattr(req, "pd_task_failed_num", 0)
        if pd_task_num > 0 and not (req.pd_task_success_num == pd_task_num and pd_task_failed_num == 0):
            return
        if getattr(req, "_grammar_sync_pending", False):
            return
        if hasattr(req, "is_output_constraint_ready") and not req.is_output_constraint_ready():
            return
        first_gen_token_id, first_gen_token_logprob = pending_first
        req._pending_first_gen_token = None
        assert req.cur_output_len == 0
        req.cur_output_len += 1
        req_to_next_token_ids = self.model.req_manager.req_sampling_params_manager.req_to_next_token_ids
        req_to_next_token_ids[req.req_idx, 0:1].fill_(first_gen_token_id)
        # TODO: 低优先级，补齐 P 首 token 的 repetition/frequency/presence 输出计数。
        # 历史路径漏计该 token，可能与 D 本地产生首 token 的完整命中路径采样不一致；
        # 本次仅记录，保持现有采样行为，后续单独处理。
        InferReqUpdatePack(req_obj=req, output_len=req.cur_output_len).handle(
            next_token_id=first_gen_token_id,
            next_token_logprob=first_gen_token_logprob,
            next_token_rank=-1,
            eos_ids=self.eos_id,
            is_master_in_dp=self.is_master_in_dp,
        )

    # 一些可以复用的通用功能函数
    def _init_reqs(self, reqs: List[Tuple]):
        """
        init_req_obj 参数用于控制是否对请求对象的进行全量初始化，如果设置为True
        在 g_infer_context.add_reqs 函数中，会进行全量初始化，包括其 kv 信息等，
        如果设置为 False，则请求对象只是创建了基础信息，需要延迟到合适的时机调用
        请求对象的完整初始化，设计这个接口的用途是用于某些追求高性能场景的cpu gpu
        折叠，降低cpu 的overhead。
        """
        if self.dp_size_in_node != 1:
            dp_rank_in_node = self.dp_rank_in_node
            reqs = [req for req in reqs if req[3] == dp_rank_in_node]
        if self.support_overlap and torch.cuda.is_available():
            # Ensure local prefix-cache restore_state on default_stream waits for prior
            # save_hybrid_state_to_cache on overlap_stream.
            torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())
        g_infer_context.add_reqs(reqs)
        req_ids = [e[0] for e in reqs]

        if self.args.enable_cpu_cache:
            self._load_cpu_cache_to_reqs(req_ids=req_ids)

        return req_ids

    def _load_cpu_cache_to_reqs(self, req_ids):
        req_objs: List[InferReq] = [g_infer_context.requests_mapping[req_id] for req_id in req_ids]
        self.multi_level_cache_module.load_cpu_cache_to_reqs(reqs=req_objs)
        return

    def _sync_prefill_cp_replica_writes(self, device: torch.device) -> None:
        """Stream-order all CP replicas before rank 0's sync_event releases PD transfers."""
        model = getattr(self, "model", None)
        if not getattr(model, "enable_prefill_cp", False) or device.type != "cuda":
            return
        if not getattr(dist_group_manager, "groups", None):
            return
        sync_buf = getattr(self, "_cp_replica_sync_buf", None)
        if sync_buf is None or sync_buf.device != device:
            sync_buf = torch.zeros((1,), dtype=torch.int32, device=device)
            self._cp_replica_sync_buf = sync_buf
        all_reduce(sync_buf, group=dist_group_manager.get_default_group(), async_op=False)

    def close_shm_collectives(self) -> None:
        """Close and unlink any attached single-DP SHM scheduling collective and HostPrefixL2."""
        host_l2 = getattr(self, "host_prefix_l2", None)
        if host_l2 is not None:
            try:
                host_l2.close()
            except Exception:
                pass
            self.host_prefix_l2 = None
        coll = getattr(self, "_shm_tp_sched", None)
        if coll is not None:
            try:
                coll.close(unlink=coll._is_creator)
            except Exception:
                pass
            self._shm_tp_sched = None

    def _register_tp_sched_shm_cleanup(self) -> None:
        if getattr(self, "_tp_sched_atexit_registered", False):
            return
        self._tp_sched_atexit_registered = True
        self_ref = weakref.ref(self)

        def _cleanup_on_exit() -> None:
            backend = self_ref()
            if backend is not None:
                backend.close_shm_collectives()

        atexit.register(_cleanup_on_exit)

    def _init_single_dp_tp_sched_shm(self) -> None:
        """Create lock-free single-node SHM collective for single-DP TP/CP>1 scheduling sync."""
        from lightllm.distributed.shm_collectives import (
            _resolve_shm_dir,
            create_service_shm_collective,
            is_shm_node_collectives_enabled,
        )

        if self._shm_tp_sched is not None or self.dp_world_size <= 1 or self.nnodes != 1:
            return
        sync_group = self.tp_sched_gloo_group or self.node_gloo_group
        if sync_group is None or not dist.is_available() or not dist.is_initialized():
            return
        local_enabled = is_shm_node_collectives_enabled() and bool(os.getenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID"))
        flag = torch.tensor([1 if local_enabled else 0], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=sync_group)
        if not bool(flag.item()):
            return

        src_rank = self.global_rank - self.rank_in_dp
        coll = None
        meta_box: List[Optional[Tuple[str, str]]] = [None]
        if self.rank_in_dp == 0:
            generation = f"{os.getpid()}_{time.monotonic_ns()}"
            shm_dir = _resolve_shm_dir()
            try:
                coll = create_service_shm_collective(
                    name=f"tp_sched_dp{self.dp_rank_in_node}",
                    rank=0,
                    world_size=self.dp_world_size,
                    nnodes=self.nnodes,
                    dp_size_in_node=self.dp_size_in_node,
                    max_elems=32,
                    generation=generation,
                    shm_dir=shm_dir,
                    require_dp=False,
                )
            except Exception:
                log = getattr(self, "logger", None)
                if log is not None:
                    log.warning(
                        "Rank %d failed to create single-DP SHM tp_sched collective; falling back to Gloo",
                        self.global_rank,
                        exc_info=True,
                    )
                coll = None
            if coll is not None:
                meta_box[0] = (generation, shm_dir)

        dist.broadcast_object_list(meta_box, src=src_rank, group=sync_group)
        meta = meta_box[0]
        if meta is None:
            self._shm_tp_sched = None
            return

        generation, shm_dir = meta
        if self.rank_in_dp != 0:
            try:
                coll = create_service_shm_collective(
                    name=f"tp_sched_dp{self.dp_rank_in_node}",
                    rank=self.rank_in_dp,
                    world_size=self.dp_world_size,
                    nnodes=self.nnodes,
                    dp_size_in_node=self.dp_size_in_node,
                    max_elems=32,
                    generation=str(generation),
                    shm_dir=str(shm_dir),
                    require_dp=False,
                )
            except Exception:
                log = getattr(self, "logger", None)
                if log is not None:
                    log.warning(
                        "Rank %d failed to attach single-DP SHM tp_sched collective; falling back to Gloo",
                        self.global_rank,
                        exc_info=True,
                    )
                coll = None

        ok_flag = torch.tensor([1 if coll is not None else 0], dtype=torch.int32, device="cpu")
        dist.all_reduce(ok_flag, op=dist.ReduceOp.MIN, group=sync_group)
        if not bool(ok_flag.item()):
            if coll is not None:
                try:
                    coll.close(unlink=coll._is_creator)
                except Exception:
                    pass
            self._shm_tp_sched = None
            return

        self._shm_tp_sched = coll
        self._register_tp_sched_shm_cleanup()

    def _get_tp_sched_fallback_group(self):
        tp_gloo = getattr(self, "tp_sched_gloo_group", None)
        if tp_gloo is not None:
            return tp_gloo
        if not dist.is_available() or not dist.is_initialized():
            return None
        if len(dist_group_manager) > 0:
            default_group = dist_group_manager.get_default_group()
            dev_group = getattr(default_group, "device_group", None)
            if dev_group is not None:
                return dev_group
        return getattr(dist_group_manager, "dp_control_group", None)

    def _sync_tp_monotonic_now(self, now: Optional[float] = None) -> float:
        """Return a monotonic timestamp identical across all TP/CP ranks in this DP replica."""
        local_now = time.monotonic() if now is None else float(now)
        dp_world_size = int(getattr(self, "dp_world_size", 1) or 1)
        if dp_world_size <= 1:
            return local_now
        shm_tp = getattr(self, "_shm_tp_sched", None)
        if shm_tp is not None:
            buf = getattr(self, "_shm_tp_sched_ts_buf", None)
            if buf is None:
                buf = np.zeros(1, dtype=np.int64)
                self._shm_tp_sched_ts_buf = buf
            buf.view(np.float64)[0] = local_now
            shm_tp.broadcast_int64(buf, src=0, out=buf)
            return float(buf.view(np.float64)[0])
        sync_group = self._get_tp_sched_fallback_group()
        if sync_group is None:
            return local_now
        backend_name = dist.get_backend(sync_group)
        device = "cuda" if backend_name == "nccl" and torch.cuda.is_available() else "cpu"
        ts = torch.tensor([local_now], dtype=torch.float64, device=device)
        dist.all_reduce(ts, op=dist.ReduceOp.MAX, group=sync_group)
        return float(ts.item())

    def _sync_tp_all_reduce_min_int64(self, values: List[int]) -> List[int]:
        """Element-wise MIN across all TP/CP ranks in this DP replica."""
        if not values:
            return []
        dp_world_size = int(getattr(self, "dp_world_size", 1) or 1)
        if dp_world_size <= 1:
            return [int(v) for v in values]
        shm_tp = getattr(self, "_shm_tp_sched", None)
        if shm_tp is not None:
            max_elems = max(1, int(shm_tp.max_elems))
            arr = np.asarray(values, dtype=np.int64)
            out = np.empty_like(arr)
            for start in range(0, arr.shape[0], max_elems):
                end = min(start + max_elems, arr.shape[0])
                shm_tp.all_reduce_int64(arr[start:end], op="min", out=out[start:end])
            return [int(v) for v in out.tolist()]
        sync_group = self._get_tp_sched_fallback_group()
        if sync_group is None:
            return [int(v) for v in values]
        backend_name = dist.get_backend(sync_group)
        device = "cuda" if backend_name == "nccl" and torch.cuda.is_available() else "cpu"
        tensor = torch.tensor(values, dtype=torch.int64, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=sync_group)
        return [int(v) for v in tensor.tolist()]

    def _is_prefill_cp_lockstep_guard_enabled(self) -> bool:
        cached = getattr(self, "_cp_lockstep_guard_enabled", None)
        if cached is not None:
            return cached
        raw_env = os.getenv("LIGHTLLM_PREFILL_CP_LOCKSTEP_GUARD", "1").strip().lower()
        if raw_env in ("0", "false", "no", "off"):
            enabled = False
        else:
            dp_world_size = int(getattr(self, "dp_world_size", 1) or 1)
            if dp_world_size <= 1:
                enabled = False
            else:
                from lightllm.models.deepseek_v41.prefill_cp import is_deepseek_v41_prefill_cp_enabled

                enabled = bool(
                    is_deepseek_v41_prefill_cp_enabled(getattr(self, "args", None), dp_world_size=dp_world_size)
                )
        self._cp_lockstep_guard_enabled = enabled
        return enabled

    @staticmethod
    def _compute_cp_batch_signature(prefill_reqs: List[InferReq], *, disable_chunked_prefill: bool = False) -> int:
        """Compute a deterministic 62-bit rolling signature of the selected prefill batch."""
        mask = (1 << 62) - 1
        sig = 1469598103934665603 & mask
        for req in prefill_reqs:
            chunk_end = getattr(req, "prefill_chunk_end", None)
            chunk_val = -1 if chunk_end is None else int(chunk_end)
            if disable_chunked_prefill:
                is_final = 1
            else:
                is_final = int(req.get_chuncked_input_token_len() >= req.get_cur_total_len())
            for field in (int(req.req_id), int(req.cur_kv_len), chunk_val, is_final):
                sig = ((sig * 1099511628211) ^ (field & mask)) & mask
        return sig

    def _assert_cp_batch_lockstep(self, prefill_reqs: List[InferReq], prefill_tokens: int) -> None:
        """Fail fast on CPU if CP ranks within a DP replica ever diverge on batch selection."""
        if not self._is_prefill_cp_lockstep_guard_enabled():
            return
        shm_tp = getattr(self, "_shm_tp_sched", None)
        tp_gloo = getattr(self, "tp_sched_gloo_group", None)
        if shm_tp is None and tp_gloo is None:
            return

        num_reqs = len(prefill_reqs)
        tokens = int(prefill_tokens)
        disable_chunked = bool(getattr(self, "disable_chunked_prefill", False))
        if hasattr(self, "_compute_local_prefill_has_decoder"):
            has_decoder = 1 if self._compute_local_prefill_has_decoder(prefill_reqs) else 0
        else:
            has_decoder = (
                1
                if prefill_reqs
                and (
                    disable_chunked
                    or any(req.get_chuncked_input_token_len() >= req.get_cur_total_len() for req in prefill_reqs)
                )
                else 0
            )
        sig = self._compute_cp_batch_signature(prefill_reqs, disable_chunked_prefill=disable_chunked)
        vec = (num_reqs, -num_reqs, tokens, -tokens, has_decoder, -has_decoder, sig, -sig)

        if shm_tp is not None:
            buf = getattr(self, "_shm_tp_sched_cp_guard_buf", None)
            if buf is None:
                buf = np.zeros(8, dtype=np.int64)
                self._shm_tp_sched_cp_guard_buf = buf
            buf[:] = vec
            shm_tp.all_reduce_int64(buf, op="max", out=buf)
            reduced = buf.tolist()
        else:
            tensor = torch.tensor(vec, dtype=torch.int64, device="cpu")
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=tp_gloo)
            reduced = tensor.tolist()

        if (
            reduced[0] != -reduced[1]
            or reduced[2] != -reduced[3]
            or reduced[4] != -reduced[5]
            or reduced[6] != -reduced[7]
        ):
            req_ids = [int(r.req_id) for r in prefill_reqs]
            raise RuntimeError(
                "Prefill CP intra-DP scheduling divergence detected before forward "
                f"(dp_rank={getattr(self, 'dp_rank_in_node', 0)}, "
                f"cp_rank={getattr(self, 'rank_in_dp', 0)}/{getattr(self, 'dp_world_size', 1)}): "
                f"local=(reqs={num_reqs}, tokens={tokens}, has_decoder={has_decoder}, sig={sig}, req_ids={req_ids}), "
                f"group_range=(reqs=[{-reduced[1]},{reduced[0]}], tokens=[{-reduced[3]},{reduced[2]}], "
                f"has_decoder=[{-reduced[5]},{reduced[4]}], sig=[{-reduced[7]},{reduced[6]}])"
            )

    def _filter_not_ready_reqs(self, req_ids: List[int]) -> List[InferReq]:
        """
        将错误请求从 req_ids 中过滤出来, 然后让 _get_classed_reqs 进行处理。 该函数
        主要用于在 pd 分离模式下, 由子类继承重载, prefill 和 decode 节点过滤 kv 传输错误，或者 kv
        传输没有完成的请求。开启 cpu cache 时，load 或 offload 仍在进行的请求也尚未就绪。
        """
        reqs = [g_infer_context.requests_mapping[request_id] for request_id in req_ids]
        is_pd_decode = getattr(self, "is_pd_decode_mode", False)
        dp_world_size = int(getattr(self, "dp_world_size", 1) or 1)
        if dp_world_size > 1:
            sync_reqs = [req for req in reqs if getattr(req, "_grammar_sync_pending", False)]
            if sync_reqs:
                # Pack (ready_flag, healthy_flag) per request so ONE MIN all-reduce agrees on both:
                # - all_ready = (agreed[2*i] == 1)
                # - any_error = (agreed[2*i + 1] == 0)
                local_flags: List[int] = []
                for req in sync_reqs:
                    is_ready = req.is_output_constraint_ready()
                    constraint = getattr(req, "output_constraint", None) if is_ready else None
                    has_error = is_ready and constraint is not None and getattr(constraint, "error", None) is not None
                    local_flags.append(1 if is_ready else 0)
                    local_flags.append(0 if has_error else 1)
                agreed_flags = self._sync_tp_all_reduce_min_int64(local_flags)
                for idx, req in enumerate(sync_reqs):
                    all_ready = bool(agreed_flags[2 * idx])
                    any_error = not bool(agreed_flags[2 * idx + 1])
                    if all_ready:
                        if any_error:
                            constraint = getattr(req, "output_constraint", None)
                            peer_err = "Peer rank failed to initialize output grammar asynchronously"
                            if constraint is None:
                                from lightllm.server.router.model_infer.structured_output.state import ConstraintState

                                req.output_constraint = ConstraintState(
                                    matcher=None,
                                    in_reasoning=False,
                                    error=peer_err,
                                )
                            elif getattr(constraint, "error", None) is None:
                                constraint.matcher = None
                                constraint.error = peer_err
                        req._grammar_sync_pending = False
        ready_reqs = []
        for req in reqs:
            if getattr(req, "_grammar_sync_pending", False) or not req.is_output_constraint_ready():
                continue
            if is_pd_decode and getattr(req, "_pending_first_gen_token", None) is not None:
                ModeBackend._maybe_publish_pending_first_gen_token(self, req)
            if self.args.enable_cpu_cache and (
                req.cpu_cache_load_task_status.is_running() or req.cpu_cache_offload_task_status.is_running()
            ):
                continue
            ready_reqs.append(req)
        return ready_reqs

    def _timer_merge_radix_tree(self):
        self._radix_tree_merge_counter += 1
        if (
            self._enable_radix_tree_timer_merge
            and (self._radix_tree_merge_counter % self._radix_tree_merge_update_delta == 0)
            and self.radix_cache is not None
        ):
            start = time.time()
            self.radix_cache.merge_unreferenced_nodes()
            self.logger.info(
                f"radix tree merge_unreferenced_nodes cost time {time.time() - start} s in rank {self.global_rank}"
            )
        return

    @staticmethod
    def _is_decode_req(req: InferReq, no_decode: bool, strict_prefill: bool) -> bool:
        """判断请求在当前调度轮次中是否按 decode 请求处理。"""
        if no_decode:
            return False

        is_decode = req.cur_kv_len + 1 == req.get_cur_total_len()
        if not is_decode:
            return False

        if req.cur_output_len == 0:
            # The decode embedding only accepts text. A cached/chunked prompt may end in an image or audio slot.
            if strict_prefill or req.shm_req.shm_prompt_ids.arr[req.cur_kv_len] >= MULTIMODAL_TOKEN_ID_START:
                return False

        return True

    _COALESCE_BLOCK_LADDER = (7, 15, 31, 63, 95, 127, 191, 255, 383, 511, 767, 1023)

    def _progressive_publish_ready_reqs(
        self,
        ready_reqs: Optional[List[InferReq]] = None,
        leased_req_indices=frozenset(),
    ) -> int:
        """Progressively publish completed 16K big-page prefixes of in-flight hybrid requests."""
        if (
            not getattr(self, "enable_prefill_progressive_radix_publish", False)
            or not getattr(g_infer_context, "is_hybrid_att_model", False)
            or g_infer_context.radix_cache is None
        ):
            return 0
        if ready_reqs is None:
            req_ids = g_infer_context.infer_req_ids
            if not req_ids:
                return 0
            ready_reqs = [
                g_infer_context.requests_mapping[rid]
                for rid in req_ids
                if rid in g_infer_context.requests_mapping
            ]
        interval = getattr(self, "prefill_progressive_publish_tokens", 16384)
        published_toks = 0
        for req_obj in ready_reqs:
            if req_obj.req_idx in leased_req_indices:
                continue
            published_toks += g_infer_context.progressive_publish_hybrid_prefix(
                req_obj, publish_interval_tokens=interval
            )
        return published_toks

    def _is_eligible_cross_dp_rematch_req(self, req_obj: InferReq, min_epoch_exclusive: int) -> bool:
        if (
            getattr(req_obj, "_prefill_started", False)
            or req_obj.filter_mark
            or req_obj.infer_aborted
            or req_obj.finish_status.is_finished()
            or req_obj.wait_pause
            or req_obj.paused
            or req_obj.is_slave_req()
            or req_obj.sampling_param.disable_prompt_cache
            or getattr(req_obj, "skip_radix_cache", False)
            or req_obj.mm_input_spans
            or req_obj.tail_small_page_buffer_id is not None
            or req_obj.hold_kv_len != req_obj.cur_kv_len
            or req_obj.cur_kv_len >= req_obj.shm_req.input_len - 1
            or not req_obj.cpu_cache_load_task_status.is_not_started()
            or not req_obj.cpu_cache_offload_task_status.is_not_started()
            or (req_obj.shared_kv_node is not None and not req_obj.shared_kv_node.is_big_page_node())
            or getattr(req_obj, "_cross_dp_rematch_epoch", -1) >= min_epoch_exclusive
        ):
            return False
        # Exclude requests requiring per-slot prompt logprobs or routed-expert captures, since
        # cross-DP KV transfer copies attention state only and does not copy capture buffers.
        shm_param = getattr(req_obj.sampling_param, "shm_param", None)
        if shm_param is not None:
            if getattr(shm_param, "prompt_logprobs", -1) >= 0:
                return False
            if getattr(shm_param, "return_routed_experts", False):
                return False
        if getattr(getattr(self, "args", None), "enable_return_routed_experts", False):
            return False
        return True

    def _collect_unstarted_cross_dp_candidates(self, max_candidates: int = 8) -> List[Tuple[int, int, int, int]]:
        """Return up to ``max_candidates`` local unstarted requests eligible for cross-DP rematch.

        Uses a rotating cursor across ``infer_req_ids`` so earlier queued misses never starve
        later requests in the queue.
        """
        req_ids = g_infer_context.infer_req_ids
        if not req_ids or not getattr(g_infer_context, "is_hybrid_att_model", False):
            return []
        cur_global_epoch = getattr(self, "_cross_dp_global_epoch", 0)
        n = len(req_ids)
        start = getattr(self, "_cross_dp_scan_cursor", 0) % n
        candidates: List[Tuple[int, int, int, int]] = []
        visited = 0
        for offset in range(n):
            idx = (start + offset) % n
            visited = offset + 1
            req_obj = g_infer_context.requests_mapping.get(req_ids[idx])
            if req_obj is None:
                continue
            if not self._is_eligible_cross_dp_rematch_req(req_obj, cur_global_epoch):
                continue
            candidates.append((req_obj.req_id, req_obj.shm_index, self.dp_rank_in_node, req_obj.cur_kv_len))
            if len(candidates) >= max_candidates:
                break
        self._cross_dp_scan_cursor = (start + visited) % n
        return candidates

    def _count_unstarted_cross_dp_candidates(self) -> int:
        # Use next epoch (+1) so candidates checked at the previous global epoch are eligible when
        # a new peer publish advances epoch_sum.
        if not g_infer_context.infer_req_ids:
            return 0
        next_epoch = getattr(self, "_cross_dp_global_epoch", 0) + 1
        count = 0
        for req_id in g_infer_context.infer_req_ids:
            req_obj = g_infer_context.requests_mapping.get(req_id)
            if req_obj is not None and self._is_eligible_cross_dp_rematch_req(req_obj, next_epoch):
                count += 1
        return count

    _CROSS_DP_MAX_CANDIDATES_PER_DP: int = 8

    def _should_trigger_cross_dp_rematch(self, cross_dp_shm) -> bool:
        """Master-in-node cadence and epoch-delta gate for lockstep cross-DP rematch."""
        step_counter = getattr(self, "_cross_dp_rematch_step_counter", 0) + 1
        self._cross_dp_rematch_step_counter = step_counter
        epoch_sum = int(cross_dp_shm.arr[:, 0].sum())
        unstarted_sum = int(cross_dp_shm.arr[:, 1].sum())
        last_epoch = getattr(self, "_last_cross_dp_epoch_sum", 0)
        epoch_delta = epoch_sum - last_epoch
        if epoch_delta <= 0 or unstarted_sum <= 0:
            return False
        min_steps = max(1, int(getattr(self, "prefill_cross_dp_rematch_min_steps", 1)))
        min_epoch_delta = max(1, int(getattr(self, "prefill_cross_dp_rematch_min_epoch_delta", 1)))
        last_step = getattr(self, "_cross_dp_last_rematch_step", -min_steps)
        if (step_counter - last_step) < min_steps:
            return False
        if epoch_delta < min_epoch_delta:
            return False
        self._cross_dp_pending_prev_epoch_sum = last_epoch
        self._last_cross_dp_epoch_sum = epoch_sum
        self._cross_dp_last_rematch_step = step_counter
        return True

    def _run_cross_dp_rematch(self) -> int:
        """Lockstep cross-DP rematch for unstarted requests when any peer DP rank advances radix epoch.

        Uses lock-free single-node SHM collectives when available (falling back to Gloo otherwise),
        read-only probes peer radix caches first (zero req_manager allocs or NCCL traffic on miss),
        and only materializes temporary foreign InferReqs for verified prefix upgrades bounded by
        every rank's free req_manager slots.
        """
        from lightllm.server.multimodal_params import MultimodalParams

        shm_rematch = getattr(self, "_shm_cross_dp_rematch", None)
        gloo_group = getattr(self, "node_gloo_group", None)
        if (shm_rematch is None and gloo_group is None) or getattr(self, "dp_kv_shared_module", None) is None:
            return 0

        max_cands = self._CROSS_DP_MAX_CANDIDATES_PER_DP
        local_candidates = (
            self._collect_unstarted_cross_dp_candidates(max_candidates=max_cands) if self.is_master_in_dp else []
        )
        req_list = getattr(g_infer_context.req_manager, "req_list", None)
        free_slots = int(req_list.can_alloc_size) if req_list is not None else 0
        big_alloc = getattr(g_infer_context.att_state_manager, "bounded_att_big_page_allocator", None)
        free_big_pages = int(big_alloc.free_count) if big_alloc is not None else 0

        world_size = getattr(self, "node_world_size", None)
        if world_size is None:
            world_size = shm_rematch.world_size if shm_rematch is not None else dist.get_world_size(group=gloo_group)

        pass1_len = 4 + 4 * max_cands
        use_shm = (
            shm_rematch is not None
            and shm_rematch.world_size == world_size
            and pass1_len <= shm_rematch.max_elems
        )

        # Track minimum free big-page checkpoint slots per DP rank (minimum across TP ranks in each DP group).
        dp_free_big_pages: dict[int, int] = {}
        all_candidates: List[Tuple[int, int, int, int]] = []
        seen_req_ids = set()

        if use_shm:
            send1 = getattr(self, "_shm_cross_dp_pass1_send", None)
            if send1 is None or send1.shape != (pass1_len,):
                send1 = np.zeros(pass1_len, dtype=np.int64)
                self._shm_cross_dp_pass1_send = send1
            else:
                send1.fill(0)
            out1 = getattr(self, "_shm_cross_dp_pass1_out", None)
            if out1 is None or out1.shape != (world_size, pass1_len):
                out1 = np.empty((world_size, pass1_len), dtype=np.int64)
                self._shm_cross_dp_pass1_out = out1

            n_local = min(len(local_candidates), max_cands)
            send1[0] = free_slots
            send1[1] = int(self.dp_rank_in_node)
            send1[2] = free_big_pages
            send1[3] = n_local
            for i in range(n_local):
                req_id, shm_index, owner_dp, cur_kv_len = local_candidates[i]
                base = 4 + 4 * i
                send1[base] = int(req_id)
                send1[base + 1] = int(shm_index)
                send1[base + 2] = int(owner_dp)
                send1[base + 3] = int(cur_kv_len)

            shm_rematch.all_gather_int64(send1, out=out1)
            min_free_slots = int(out1[:, 0].min()) if world_size > 0 else 0
            for r in range(world_size):
                entry_dp = int(out1[r, 1])
                entry_big_free = int(out1[r, 2])
                prev_big = dp_free_big_pages.get(entry_dp)
                dp_free_big_pages[entry_dp] = entry_big_free if prev_big is None else min(prev_big, entry_big_free)
                n_cands_r = min(max(0, int(out1[r, 3])), max_cands)
                for i in range(n_cands_r):
                    base = 4 + 4 * i
                    cand = (
                        int(out1[r, base]),
                        int(out1[r, base + 1]),
                        int(out1[r, base + 2]),
                        int(out1[r, base + 3]),
                    )
                    if cand[0] not in seen_req_ids:
                        seen_req_ids.add(cand[0])
                        all_candidates.append(cand)
        else:
            if gloo_group is None:
                return 0
            gathered = [None] * world_size
            dist.all_gather_object(
                gathered,
                (local_candidates, free_slots, self.dp_rank_in_node, free_big_pages),
                group=gloo_group,
            )
            min_free_slots = min((entry[1] for entry in gathered if entry is not None), default=0)
            for entry in gathered:
                if not entry:
                    continue
                cands, _, entry_dp, entry_big_free = entry
                prev_big = dp_free_big_pages.get(entry_dp)
                dp_free_big_pages[entry_dp] = entry_big_free if prev_big is None else min(prev_big, entry_big_free)
                for cand in cands:
                    if cand[0] not in seen_req_ids:
                        seen_req_ids.add(cand[0])
                        all_candidates.append(cand)

        if not all_candidates or min_free_slots <= 0:
            # When min_free_slots == 0, do NOT mark candidates checked at this epoch AND restore
            # the master's previous epoch watermark (keeping _cross_dp_last_rematch_step so we
            # retry cleanly after the cadence interval once slots free up).
            if all_candidates and min_free_slots <= 0 and getattr(self, "is_master_in_node", False):
                prev_ep = getattr(self, "_cross_dp_pending_prev_epoch_sum", None)
                if prev_ep is not None:
                    self._last_cross_dp_epoch_sum = prev_ep
            return 0

        # Mark advertised local candidates as checked for this global epoch now that slots exist.
        cur_global_epoch = getattr(self, "_cross_dp_global_epoch", 0)
        for req_id, _, owner_dp, _ in all_candidates:
            if owner_dp == self.dp_rank_in_node:
                req_obj = g_infer_context.requests_mapping.get(req_id)
                if req_obj is not None:
                    req_obj._cross_dp_rematch_epoch = cur_global_epoch

        # Read-only probe on every foreign candidate (no GPU allocs, no refcount mutation).
        # Keep non-master TP/CP ranks probing in lockstep so radix LRU timestamps stay identical.
        # Catch local probe failures so all ranks still enter Pass 2 gather and abort together.
        local_probe_lens: List[int] = []
        local_probe_error: Optional[Exception] = None
        try:
            for req_id, shm_index, owner_dp, cur_kv_len in all_candidates:
                if owner_dp == self.dp_rank_in_node:
                    local_probe_lens.append(cur_kv_len)
                    continue
                shm_req = self.shm_req_manager.get_req_obj_by_index(shm_index)
                try:
                    shm_req.link_prompt_ids_shm_array()
                    probed = g_infer_context.probe_hybrid_prefix_len(shm_req, shm_req.input_len, ())
                finally:
                    self.shm_req_manager.put_back_req_obj(shm_req)
                local_probe_lens.append(probed)
        except Exception as exc:
            local_probe_error = exc
            local_probe_lens = [0] * len(all_candidates)

        pass2_len = 2 + len(all_candidates)
        any_probe_error = local_probe_error is not None
        if use_shm and pass2_len <= shm_rematch.max_elems:
            send2 = getattr(self, "_shm_cross_dp_pass2_send", None)
            if send2 is None or send2.shape[0] < pass2_len:
                send2 = np.zeros(max(pass2_len, shm_rematch.max_elems), dtype=np.int64)
                self._shm_cross_dp_pass2_send = send2
            out2 = getattr(self, "_shm_cross_dp_pass2_out", None)
            if out2 is None or out2.shape != (world_size, shm_rematch.max_elems):
                out2 = np.empty((world_size, shm_rematch.max_elems), dtype=np.int64)
                self._shm_cross_dp_pass2_out = out2
            send2_view = send2[:pass2_len]
            out2_view = out2[:, :pass2_len]
            send2_view[0] = -1 if local_probe_error is not None else (1 if self.is_master_in_dp else 0)
            send2_view[1] = int(self.dp_rank_in_node)
            if self.is_master_in_dp and local_probe_error is None:
                send2_view[2:] = local_probe_lens
            else:
                send2_view[2:] = 0
            shm_rematch.all_gather_int64(send2_view, out=out2_view)
            any_probe_error = any(int(out2_view[r, 0]) < 0 for r in range(world_size))
            probe_gathered = [
                (int(out2_view[r, 1]), out2_view[r, 2:].tolist()) if int(out2_view[r, 0]) > 0 else None
                for r in range(world_size)
            ]
        else:
            if gloo_group is None:
                if local_probe_error is not None:
                    raise local_probe_error
                return 0
            probe_gathered = [None] * world_size
            send_obj = (
                ("ERROR", str(local_probe_error))
                if local_probe_error is not None
                else ((self.dp_rank_in_node, local_probe_lens) if self.is_master_in_dp else None)
            )
            dist.all_gather_object(probe_gathered, send_obj, group=gloo_group)
            any_probe_error = any(
                isinstance(item, tuple) and len(item) == 2 and item[0] == "ERROR" for item in probe_gathered
            )

        if any_probe_error:
            _log = getattr(self, "logger", None)
            if _log is not None:
                _log.warning(
                    "Skipping cross-DP rematch round after probe error (local_error=%r)",
                    local_probe_error,
                )
            return 0

        # Select winning candidates where a peer DP rank has a strictly longer usable prefix
        # AND the destination DP rank has sufficient big-page checkpoint slots to receive them.
        hash_page_size = self.args.linear_att_hash_page_size
        big_page_tokens = hash_page_size * getattr(self.args, "linear_att_page_block_num", 16)
        winners: List[Tuple[int, int, int, int, int]] = []  # (req_id, shm_index, owner_dp, cur_kv_len, best_src_dp)
        for idx, (req_id, shm_index, owner_dp, cur_kv_len) in enumerate(all_candidates):
            best_len = cur_kv_len
            best_src_dp = owner_dp
            for item in probe_gathered:
                if item is None:
                    continue
                peer_dp, lens = item
                if peer_dp == owner_dp:
                    continue
                if lens[idx] > best_len:
                    best_len = lens[idx]
                    best_src_dp = peer_dp
            if best_src_dp != owner_dp and best_len > cur_kv_len:
                need_big_pages = (
                    max(0, (best_len // big_page_tokens) - (cur_kv_len // big_page_tokens))
                    if big_page_tokens > 0
                    else 0
                )
                avail_big = dp_free_big_pages.get(owner_dp, 0)
                if need_big_pages > avail_big:
                    continue
                dp_free_big_pages[owner_dp] = avail_big - need_big_pages
                winners.append((req_id, shm_index, owner_dp, cur_kv_len, best_src_dp))

        if not winners:
            return 0

        # Clamp to min_free_slots so temporary foreign InferReq allocations never exhaust req_manager.
        winners = winners[:min_free_slots]

        if self.support_overlap and torch.cuda.is_available():
            torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())

        batch_reqs: List[InferReq] = []
        winner_owner_dps: List[int] = []
        temp_foreign_req_ids: List[int] = []
        upgraded_count = 0
        shm_vote = getattr(self, "_shm_dp_kv_trans", None) or (shm_rematch if use_shm else None)
        try:
            local_add_error: Optional[Exception] = None
            cur_req_id = None
            cur_owner_dp = None
            try:
                for req_id, shm_index, owner_dp, _, best_src_dp in winners:
                    cur_req_id = req_id
                    cur_owner_dp = owner_dp
                    winner_owner_dps.append(owner_dp)
                    if owner_dp == self.dp_rank_in_node:
                        batch_reqs.append(g_infer_context.requests_mapping[req_id])
                    else:
                        temp_reqs = g_infer_context.add_reqs(
                            [(req_id, shm_index, MultimodalParams(), owner_dp)],
                            init_prefix_cache=(self.dp_rank_in_node == best_src_dp),
                        )
                        temp_foreign_req_ids.append(req_id)
                        batch_reqs.append(temp_reqs[0])
            except Exception as exc:
                local_add_error = exc
                if (
                    cur_req_id is not None
                    and cur_owner_dp != self.dp_rank_in_node
                    and g_infer_context.requests_mapping.get(cur_req_id) is not None
                    and cur_req_id not in temp_foreign_req_ids
                ):
                    temp_foreign_req_ids.append(cur_req_id)

            # Coordinate add_reqs health across all ranks before entering build_shared_kv_trans_tasks
            # so a single-rank allocation failure never strands peers inside the transfer barrier.
            any_add_error = local_add_error is not None
            if shm_vote is not None:
                err_buf = getattr(self, "_shm_kv_trans_vote_buf", None)
                if err_buf is None:
                    err_buf = np.zeros(1, dtype=np.int64)
                    self._shm_kv_trans_vote_buf = err_buf
                err_buf[0] = 1 if any_add_error else 0
                shm_vote.all_reduce_int64(err_buf, op="max", out=err_buf)
                any_add_error = bool(err_buf[0])
            elif gloo_group is not None and dist.is_available() and dist.is_initialized():
                err_t = getattr(self, "_dp_kv_trans_vote_tensor", None)
                if err_t is None:
                    err_t = torch.zeros(1, dtype=torch.int32, device="cpu")
                    self._dp_kv_trans_vote_tensor = err_t
                err_t[0] = 1 if any_add_error else 0
                dist.all_reduce(err_t, op=dist.ReduceOp.MAX, group=gloo_group)
                any_add_error = bool(err_t.item())

            if any_add_error:
                _log = getattr(self, "logger", None)
                if _log is not None:
                    _log.warning(
                        "Skipping cross-DP rematch round after foreign add_reqs error (local_error=%r)",
                        local_add_error,
                    )
                return 0

            self.dp_kv_shared_module.fill_reqs_info(reqs=batch_reqs)
            transfer_tasks = self.dp_kv_shared_module.build_shared_kv_trans_tasks(
                reqs=batch_reqs, req_dp_ranks=winner_owner_dps
            )
            if shm_vote is not None:
                vote_buf = getattr(self, "_shm_kv_trans_vote_buf", None)
                if vote_buf is None:
                    vote_buf = np.zeros(1, dtype=np.int64)
                    self._shm_kv_trans_vote_buf = vote_buf
                vote_buf[0] = 1 if transfer_tasks else 0
                shm_vote.all_reduce_int64(vote_buf, op="max", out=vote_buf)
                has_any_transfer = bool(vote_buf[0])
            else:
                vote = getattr(self, "_dp_kv_trans_vote_tensor", None)
                if vote is None:
                    vote = torch.zeros(1, dtype=torch.int32, device="cpu")
                    self._dp_kv_trans_vote_tensor = vote
                vote[0] = 1 if transfer_tasks else 0
                dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=gloo_group)
                has_any_transfer = bool(vote.item())
            if has_any_transfer:
                self._copy_req_token_indexes_to_gpu(batch_reqs)
                if self.support_overlap and torch.cuda.is_available():
                    g_infer_context.get_overlap_stream().synchronize()
                dist.barrier(group=self.node_nccl_group)
                self.dp_kv_shared_module.kv_trans(trans_tasks=transfer_tasks)
                for task in transfer_tasks:
                    dst_req = task.dst_req
                    if self.is_master_in_dp:
                        dst_req.shm_req.prompt_cache_len = dst_req.cur_kv_len
                    if hasattr(dst_req, "uncached_prefill_tokens"):
                        delattr(dst_req, "uncached_prefill_tokens")
                    upgraded_count += 1
        finally:
            if temp_foreign_req_ids:
                g_infer_context._filter(
                    finished_request_ids=temp_foreign_req_ids,
                    modify_shm_finish_state=False,
                )
        return upgraded_count

    def _rematch_unstarted_prefill_reqs(self, ready_reqs: List[InferReq], leased_req_indices) -> float:
        """Layer 2A: re-match unstarted requests after new radix insertions, BEFORE HRRN & KV budget snapshot."""
        if (
            not getattr(self, "enable_prefill_inflight_coalesce", False)
            and getattr(self, "host_prefix_l2", None) is None
        ):
            return 0.0
        if g_infer_context.radix_cache is None:
            return 0.0
        tl = getattr(self, "prefill_timelog", None)
        t0 = time.perf_counter() if tl is not None else 0.0
        rematch_hits = 0
        rematch_saved_toks = 0
        cur_epoch = getattr(g_infer_context, "radix_cache_insert_epoch", 0)
        host_l2 = getattr(self, "host_prefix_l2", None)
        fenced_overlap = False
        for req_obj in ready_reqs:
            if (
                getattr(req_obj, "_prefill_started", False)
                or req_obj.filter_mark
                or req_obj.infer_aborted
                or req_obj.finish_status.is_finished()
                or req_obj.wait_pause
                or req_obj.paused
                or req_obj.is_slave_req()
                or req_obj.req_idx in leased_req_indices
                or not req_obj.cpu_cache_load_task_status.is_not_started()
                or not req_obj.cpu_cache_offload_task_status.is_not_started()
                or (
                    host_l2 is not None
                    and not host_l2.is_cp_mode
                    and host_l2.is_req_waiting_restore_readonly(req_obj.req_id)
                )
            ):
                continue
            if getattr(req_obj, "_radix_match_epoch", cur_epoch) == cur_epoch:
                continue
            if not fenced_overlap and getattr(self, "support_overlap", False) and torch.cuda.is_available():
                torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())
                fenced_overlap = True
            prev_kv_len = req_obj.cur_kv_len if tl is not None else 0
            upgraded = g_infer_context.try_rematch_unstarted_req(req_obj)
            if tl is not None and upgraded:
                rematch_hits += 1
                rematch_saved_toks += max(0, req_obj.cur_kv_len - prev_kv_len)
        if tl is not None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tl.record_phase("rematch_ms", elapsed_ms)
            if rematch_hits > 0:
                tl.record_s1(rematch_hits=rematch_hits, rematch_saved_toks=rematch_saved_toks)
            return elapsed_ms
        return 0.0

    def _build_inflight_leader_index(self, ready_reqs: List[InferReq]):
        """Layer 2B: index active in-flight prefill leaders on this DP rank using existing hybrid block hashes.

        Ranks candidates by ``(0 if started else 1, queue_pos)`` in the already-reordered
        ``ready_reqs`` list so unstarted leaders always match scheduler dispatch priority
        (preventing priority inversion when CacheSRPT/HRRN promotes an overdue request whose
        ``req_id`` is larger than a later-arriving duplicate).
        """
        if (
            not getattr(self, "enable_prefill_inflight_coalesce", False)
            or not getattr(g_infer_context, "is_hybrid_att_model", False)
            or getattr(self, "disable_chunked_prefill", False)
        ):
            return None
        min_tokens = getattr(self, "prefill_coalesce_min_tokens", 4096)
        hash_page_size = self.args.linear_att_hash_page_size
        host_l2 = getattr(self, "host_prefix_l2", None)
        leader_index = {}
        for queue_pos, req_obj in enumerate(ready_reqs):
            req_obj._coalesce_queue_pos = queue_pos
            if (
                req_obj.filter_mark
                or req_obj.infer_aborted
                or req_obj.finish_status.is_finished()
                or req_obj.wait_pause
                or req_obj.paused
                or req_obj.is_slave_req()
                or getattr(getattr(req_obj, "sampling_param", None), "disable_prompt_cache", False)
                or getattr(req_obj, "skip_radix_cache", False)
                or (host_l2 is not None and host_l2.is_req_waiting_restore_readonly(req_obj.req_id))
            ):
                continue
            input_len = req_obj.shm_req.input_len
            if input_len < min_tokens or req_obj.cur_kv_len >= input_len:
                continue
            block_hashs = get_req_hybrid_block_hashs(req_obj)
            if not block_hashs:
                continue
            rem_tokens = input_len - req_obj.cur_kv_len
            started = getattr(req_obj, "_prefill_started", False)
            cand_rank = (0 if started else 1, queue_pos)
            n_blks = len(block_hashs)
            for blk_idx in self._COALESCE_BLOCK_LADDER:
                if blk_idx >= n_blks:
                    break
                if (blk_idx + 1) * hash_page_size < min_tokens:
                    continue
                key = (blk_idx, block_hashs[blk_idx])
                prev = leader_index.get(key)
                if prev is None or cand_rank < prev[0]:
                    leader_index[key] = (cand_rank, req_obj, rem_tokens, started, queue_pos)
        return leader_index if leader_index else None

    def _should_defer_coalesced_follower(self, req_obj: InferReq, leader_index, now: float) -> bool:
        """Return True iff deferring an unstarted follower behind an active leader strictly improves TTFT safely.

        Timer invariants:
        - While the chosen leader is still unstarted (queued behind shorter requests), defer the
          follower WITHOUT burning its coalesce stall timer; the stall timer starts only once the
          leader is admitted (either already started or admitted in the current scheduling pass).
        - Once waiting behind a started leader, renew the stall timer (``max_wait_s``) only when
          the follower's own usable cached prefix advances (``cur_kv_len > _coalesce_last_kv_len``),
          subject to a hard absolute cap (``prefill_coalesce_hard_max_wait_s``) and latched expiry
          per leader so a stalled leader can never starve or recapture a timed-out follower.
        """
        req_obj._coalesce_pending_leader_id = None
        if (
            leader_index is None
            or getattr(req_obj, "_prefill_started", False)
            or getattr(getattr(req_obj, "sampling_param", None), "disable_prompt_cache", False)
            or getattr(req_obj, "skip_radix_cache", False)
        ):
            return False
        min_tokens = getattr(self, "prefill_coalesce_min_tokens", 4096)
        input_len = req_obj.shm_req.input_len
        if input_len < min_tokens or req_obj.cur_kv_len >= input_len:
            return False
        block_hashs = get_req_hybrid_block_hashs(req_obj)
        if not block_hashs:
            return False
        hash_page_size = self.args.linear_att_hash_page_size
        follower_unc = input_len - req_obj.cur_kv_len
        follower_pos = getattr(req_obj, "_coalesce_queue_pos", None)
        expired_leader_id = getattr(req_obj, "_coalesce_expired_leader_id", None)
        n_blks = len(block_hashs)
        matched_leader_req = None
        matched_leader_started = False
        progressive_publish = getattr(self, "enable_prefill_progressive_radix_publish", False)
        big_page_num = getattr(self.args, "linear_att_page_block_num", 16)
        big_page_tokens = hash_page_size * big_page_num
        raw_stride = max(big_page_tokens, getattr(self, "prefill_progressive_publish_tokens", 16384))
        publish_stride = max(big_page_tokens, (raw_stride // big_page_tokens) * big_page_tokens)
        for blk_idx in reversed(self._COALESCE_BLOCK_LADDER):
            if blk_idx >= n_blks:
                continue
            matched_toks = (blk_idx + 1) * hash_page_size
            if matched_toks < min_tokens or matched_toks <= req_obj.cur_kv_len:
                continue
            entry = leader_index.get((blk_idx, block_hashs[blk_idx]))
            if entry is None:
                continue
            if len(entry) >= 5:
                _, leader_req, leader_rem, leader_started, leader_pos = entry
            else:
                _, leader_req, leader_rem, leader_started = entry
                leader_pos = None
            if leader_req.req_id == req_obj.req_id or leader_req.req_id == expired_leader_id:
                continue
            if progressive_publish and not getattr(leader_req, "_progressive_publish_blocked", False):
                # Align shared publishable boundary with infer_batch.progressive_publish_hybrid_prefix's
                # `publish_len >= shared_kv_len + interval` trigger so followers match the exact
                # next mid-prefill publication offset from the leader's current shared_kv_node.
                leader_shared_node = getattr(leader_req, "shared_kv_node", None)
                leader_shared = leader_shared_node.node_prefix_total_len if leader_shared_node is not None else 0
                if matched_toks >= leader_shared:
                    shared_pub_boundary = (
                        leader_shared + ((matched_toks - leader_shared) // publish_stride) * publish_stride
                    )
                else:
                    shared_pub_boundary = 0
                if shared_pub_boundary > req_obj.cur_kv_len and shared_pub_boundary > leader_req.cur_kv_len:
                    leader_wait = shared_pub_boundary - leader_req.cur_kv_len
                else:
                    leader_wait = leader_rem
            else:
                leader_wait = leader_rem
            if leader_started:
                if leader_wait < follower_unc:
                    matched_leader_req = leader_req
                    matched_leader_started = True
                    break
            else:
                ahead = (
                    (leader_pos < follower_pos)
                    if (leader_pos is not None and follower_pos is not None)
                    else (leader_req.req_id < req_obj.req_id)
                )
                if ahead and leader_wait <= follower_unc:
                    matched_leader_req = leader_req
                    matched_leader_started = False
                    break
        if matched_leader_req is None:
            return False
        max_wait_s = getattr(self, "prefill_coalesce_max_wait_s", 15.0)
        if max_wait_s <= 0.0:
            return False
        hard_max_wait_s = getattr(self, "prefill_coalesce_hard_max_wait_s", None)
        if hard_max_wait_s is None:
            hard_max_wait_s = max(max_wait_s * 6.0, 90.0)
        first_t = getattr(req_obj, "_coalesce_first_start_time", None)
        if first_t is not None and hard_max_wait_s > 0.0 and (now - first_t) >= hard_max_wait_s:
            # Follower already started waiting behind a prior leader and reached the hard deadline;
            # never bypass hard_max_wait_s even if the replacement leader is currently queued.
            req_obj._coalesce_expired_leader_id = matched_leader_req.req_id
            return False
        if not matched_leader_started:
            # Leader is still queued behind other work: defer follower without burning max_wait_s.
            # If the leader is admitted later in this same tick, the admission loop stamps _coalesce_start_time.
            req_obj._coalesce_pending_leader_id = matched_leader_req.req_id
            return True
        start_t = getattr(req_obj, "_coalesce_start_time", None)
        last_kv = getattr(req_obj, "_coalesce_last_kv_len", None)
        if start_t is None:
            req_obj._coalesce_start_time = now
            if first_t is None:
                req_obj._coalesce_first_start_time = now
            req_obj._coalesce_last_kv_len = req_obj.cur_kv_len
            return True
        if first_t is None:
            req_obj._coalesce_first_start_time = start_t
            first_t = start_t
        if last_kv is not None and req_obj.cur_kv_len > last_kv:
            # Follower's usable cached prefix strictly advanced via rematch: renew stall timer.
            req_obj._coalesce_start_time = now
            req_obj._coalesce_last_kv_len = req_obj.cur_kv_len
            start_t = now
        elif last_kv is None:
            req_obj._coalesce_last_kv_len = req_obj.cur_kv_len
        stall_ok = (now - start_t) < max_wait_s
        hard_ok = hard_max_wait_s <= 0.0 or (now - first_t) < hard_max_wait_s
        if stall_ok and hard_ok:
            return True
        req_obj._coalesce_expired_leader_id = matched_leader_req.req_id
        return False

    def _get_classed_reqs(
        self,
        req_ids: List[int] = None,
        no_decode: bool = False,
        strict_prefill: bool = False,
        recover_paused: bool = False,
        leased_req_indices: frozenset[int] = frozenset(),
        encoder_only_prefill: bool = False,
        yoco_phase_select_fn=None,
        pack_finals_on_decoder: bool = False,
    ) -> Tuple[List[InferReq], List[InferReq], int]:
        """按队列策略选择本轮可执行的请求，并为其分配 KV cache。

        Args:
            req_ids: 待处理的请求 ID；为 None 时使用推理上下文中的全部请求。
            no_decode: 为 True 时，所有请求均按 prefill 处理，返回的 decode_reqs 为空。
                用于 PD Prefill 节点，确保缓存命中后仅剩一个 token 的 prompt 仍执行 prefill。
            strict_prefill: 为 True 时，满足 decode 判定但位于 prompt 边界
                （cur_kv_len + 1 == input_len）的请求仍按 prefill 处理；
                为 False 时，末尾为文本 token 的请求按 decode 处理。no_decode=True 时优先遵循 no_decode。
            recover_paused: 是否在本轮请求选择完成后尝试恢复已暂停的请求。
                恢复后的请求从后续调度轮次开始参与选择。

        Returns:
            (prefill_reqs, decode_reqs, prefill_tokens)：本轮选出的 prefill 请求、
            decode 请求，以及 prefill batch 需要计算的 token 数。启用 prefill/decode
            混合执行且预算允许时，decode 请求会并入 prefill_reqs，decode_reqs 为空，
            prefill_tokens 包含并入的 decode token。该计数仅表示本轮选中的工作量，
            是否执行由调用方决定，不代表后端累计已提交的 prefill token 数。

        等待暂停、已暂停和已结束的请求在函数内部处理，不作为返回值。
        函数会更新请求状态，并处理结束请求的释放、资源不足请求的暂停及可选的暂停恢复；
        overlap 模式下，部分结束请求会延迟到后续轮次清理。
        """
        # 定期对 radix cache 进行 merge，防止查询插入的操作效率下降
        self._timer_merge_radix_tree()

        if self.args.enable_cpu_cache and len(g_infer_context.infer_req_ids) > 0:
            self.multi_level_cache_module.update_cpu_cache_load_task_states()
            self.multi_level_cache_module.update_cpu_cache_offload_task_states()

        # Advance in-process Host-DRAM L2 restores and spills BEFORE empty-queue early return
        # so pinned HBM refs and staging ring slots always drain promptly.
        # F6: defer spill launches until AFTER maybe_start_restores (single per-step budget)
        # so foreground restores always get first dibs on staging ring slots.
        host_l2 = getattr(self, "host_prefix_l2", None)
        if host_l2 is not None:
            host_l2.poll_transfers(g_infer_context, launch_spills=False)

        if req_ids is None:
            req_ids = g_infer_context.infer_req_ids

        if len(req_ids) == 0:
            if host_l2 is not None:
                if host_l2.is_cp_mode:
                    host_l2.maybe_start_restores([], g_infer_context, leased_req_indices=leased_req_indices)
                else:
                    host_l2.launch_spills(g_infer_context)
            if yoco_phase_select_fn is not None:
                # Empty DP/CP replicas must still participate in the single lockstep phase vote.
                yoco_phase_select_fn([], frozenset())
            self._yoco_packed_decoder_bypass_streak = 0
            self._assert_cp_batch_lockstep([], 0)
            return [], [], 0

        ready_reqs = self._filter_not_ready_reqs(req_ids)
        support_overlap = self.support_overlap
        tl = getattr(self, "prefill_timelog", None)
        t_prep0 = time.perf_counter() if tl is not None else 0.0
        self._progressive_publish_ready_reqs(ready_reqs, leased_req_indices=leased_req_indices)
        rematch_ms = self._rematch_unstarted_prefill_reqs(ready_reqs, leased_req_indices)
        if host_l2 is not None and not host_l2.is_cp_mode and host_l2.consume_rematch_needed():
            rematch_ms += self._rematch_unstarted_prefill_reqs(ready_reqs, leased_req_indices)
        if host_l2 is not None and not host_l2.is_cp_mode and host_l2.has_waiting_reqs():
            # Expire timed-out single-DP L2 waiters and salvage any progressively committed prefix
            # BEFORE queue reordering, KV budget snapshotting, and encoder_only_prefill filtering.
            l2_expire_now = self._sync_tp_monotonic_now()
            expired_l2_ids = host_l2.expire_timed_out_waiters([r.req_id for r in ready_reqs], l2_expire_now)
            if expired_l2_ids:
                expired_l2_set = set(expired_l2_ids)
                fenced_expired_overlap = False
                for req_obj in ready_reqs:
                    if (
                        req_obj.req_id in expired_l2_set
                        and not getattr(req_obj, "_prefill_started", False)
                        and req_obj.req_idx not in leased_req_indices
                    ):
                        if not fenced_expired_overlap and support_overlap and torch.cuda.is_available():
                            torch.cuda.current_stream().wait_stream(g_infer_context.get_overlap_stream())
                            fenced_expired_overlap = True
                        g_infer_context.try_rematch_unstarted_req(req_obj)
        coalesce_deferred = 0
        coalesce_wait_ms_max = 0.0
        ready_reqs = self.prefill_queue_strategy.reorder(
            ready_reqs,
            no_decode=no_decode,
            strict_prefill=strict_prefill,
        )
        # Probe HostPrefixL2 in dispatch-priority order (AFTER reorder, BEFORE leader election,
        # YoCo phase vote, and KV budget snapshot) so newly-arrived high-priority requests promoted
        # from the tail of a deep queue are probed for L2 hits before starting cold prefill.
        if host_l2 is not None:
            started_l2 = host_l2.maybe_start_restores(ready_reqs, g_infer_context, leased_req_indices=leased_req_indices)
            if not host_l2.is_cp_mode and started_l2 > 0:
                committed_now = host_l2.poll_transfers(g_infer_context, launch_spills=False)
                if committed_now > 0 or host_l2.consume_rematch_needed():
                    rematch_ms += self._rematch_unstarted_prefill_reqs(ready_reqs, leased_req_indices)
            elif not host_l2.is_cp_mode and host_l2.consume_rematch_needed():
                rematch_ms += self._rematch_unstarted_prefill_reqs(ready_reqs, leased_req_indices)
            if not host_l2.is_cp_mode:
                host_l2.launch_spills(g_infer_context)
        inflight_leader_index = self._build_inflight_leader_index(ready_reqs)
        need_sched_now = inflight_leader_index is not None or (host_l2 is not None and host_l2.has_waiting_reqs())
        coalesce_now = self._sync_tp_monotonic_now() if need_sched_now else 0.0

        # Authoritative single-pass deferral evaluation BEFORE the YoCo phase vote so:
        # 1) coalescing deadlines start/expire and non-CP L2 waits expire on every tick (even during
        #    continuous encoder-only streaks),
        # 2) deferred followers / L2-restore waiters never poison final wait/urgency timers,
        # 3) all CP peers evaluate deferral identically before any phase vote or packing.
        deferred_req_ids: set[int] = set()
        if host_l2 is not None or inflight_leader_index is not None:
            for req_obj in ready_reqs:
                if (
                    req_obj.filter_mark
                    or req_obj.wait_pause
                    or req_obj.paused
                    or req_obj.infer_aborted
                    or req_obj.finish_status.is_finished()
                    or self._is_decode_req(req_obj, no_decode=no_decode, strict_prefill=strict_prefill)
                    or req_obj.is_slave_req()
                    or (self.args.run_mode == "prefill" and req_obj.cur_kv_len == req_obj.shm_req.input_len)
                ):
                    continue
                if host_l2 is not None and host_l2.is_req_waiting_restore(req_obj.req_id, coalesce_now):
                    deferred_req_ids.add(req_obj.req_id)
                    continue
                if self._should_defer_coalesced_follower(req_obj, inflight_leader_index, coalesce_now):
                    deferred_req_ids.add(req_obj.req_id)
                    coalesce_deferred += 1
                    start_t = getattr(req_obj, "_coalesce_start_time", None)
                    if start_t is not None:
                        wait_ms = max(0.0, (coalesce_now - start_t) * 1000.0)
                        if wait_ms > coalesce_wait_ms_max:
                            coalesce_wait_ms_max = wait_ms

        yoco_barrier_ms = 0.0
        if yoco_phase_select_fn is not None:
            yoco_res = yoco_phase_select_fn(ready_reqs, deferred_req_ids)
            if isinstance(yoco_res, tuple):
                encoder_only_prefill = bool(yoco_res[0])
                yoco_barrier_ms = float(yoco_res[1])
            else:
                encoder_only_prefill = bool(yoco_res)

        packed_final_ids: set[int] = set()
        if pack_finals_on_decoder and not encoder_only_prefill and no_decode and not self.disable_chunked_prefill:
            promoted_req_id = getattr(self.prefill_queue_strategy, "_last_promoted_req_id", None)
            max_bypass = max(
                1,
                int(getattr(getattr(self, "yoco_phase_batcher", None), "max_packed_decoder_bypass", 3) or 3),
            )
            bypass_streak = int(getattr(self, "_yoco_packed_decoder_bypass_streak", 0) or 0)
            leading_reqs = []
            packed_final_reqs = []
            trailing_reqs = []
            first_normal_non_final = None
            for req_obj in ready_reqs:
                if (
                    req_obj.filter_mark
                    or req_obj.wait_pause
                    or req_obj.paused
                    or req_obj.infer_aborted
                    or req_obj.finish_status.is_finished()
                    or self._is_decode_req(req_obj, no_decode=no_decode, strict_prefill=strict_prefill)
                    or req_obj.is_slave_req()
                    or (self.args.run_mode == "prefill" and req_obj.cur_kv_len == req_obj.shm_req.input_len)
                ):
                    leading_reqs.append(req_obj)
                    continue
                prio = getattr(getattr(req_obj.shm_req, "sample_params", None), "infer_high_priority", 0)
                if prio < 0 or (promoted_req_id is not None and req_obj.req_id == promoted_req_id):
                    leading_reqs.append(req_obj)
                    continue
                if (
                    req_obj.req_id not in deferred_req_ids
                    and req_obj.get_chuncked_input_token_len() >= req_obj.get_cur_total_len()
                ):
                    packed_final_reqs.append(req_obj)
                    packed_final_ids.add(req_obj.req_id)
                else:
                    if first_normal_non_final is None and req_obj.req_id not in deferred_req_ids:
                        first_normal_non_final = req_obj
                    trailing_reqs.append(req_obj)
            if packed_final_reqs:
                if first_normal_non_final is not None:
                    # Bound consecutive packed-final bypasses of the leading non-final req
                    # so queue head still advances even when HRRN_MAX_WAIT_S=0 or FCFS is used.
                    if bypass_streak >= max_bypass:
                        trailing_reqs.remove(first_normal_non_final)
                        leading_reqs.append(first_normal_non_final)
                        self._yoco_packed_decoder_bypass_streak = 0
                    else:
                        self._yoco_packed_decoder_bypass_streak = bypass_streak + 1
                else:
                    self._yoco_packed_decoder_bypass_streak = 0
                ready_reqs = leading_reqs + packed_final_reqs + trailing_reqs
            else:
                self._yoco_packed_decoder_bypass_streak = 0
        else:
            self._yoco_packed_decoder_bypass_streak = 0

        wait_pause_reqs = []
        paused_reqs = []
        finished_reqs = []
        prefill_reqs = []
        decode_reqs = []
        decode_allocations = []

        # 单轮最多处理少量因 token 容量不足而无法继续的请求，避免一次性影响大量请求。
        # 普通 Decode 请求进入暂停队列等待恢复；PD Decode 请求则强制提前结束并进入清理流程。
        pause_max_req_num = 2
        wait_pause_count = 0
        prefill_tokens = 0
        admitted_prefill_ids: set[int] = set()
        skipped_packed_finals: List[InferReq] = []
        partial_first_chunk_scheduled = False
        partial_cont_chunk_scheduled = False
        raw_cont_min = os.getenv("LIGHTLLM_PREFILL_CONT_PARTIAL_MIN_TOKENS")
        cont_partial_min_tokens = int(raw_cont_min) if raw_cont_min and raw_cont_min.strip() else 0
        if cont_partial_min_tokens < 0:
            raise ValueError(f"LIGHTLLM_PREFILL_CONT_PARTIAL_MIN_TOKENS must be >= 0, got {raw_cont_min!r}")
        partial_first_min_cfg = getattr(self, "prefill_partial_first_min_tokens", None)
        if partial_first_min_cfg is None:
            raw_pf_min = os.getenv("LIGHTLLM_PREFILL_PARTIAL_FIRST_MIN_TOKENS", "").strip()
            if raw_pf_min:
                partial_first_min_tokens = int(raw_pf_min)
                if partial_first_min_tokens < 0:
                    raise ValueError(
                        f"LIGHTLLM_PREFILL_PARTIAL_FIRST_MIN_TOKENS must be >= 0, got {raw_pf_min!r}"
                    )
            elif getattr(self, "enable_prefill_inflight_coalesce", False) or host_l2 is not None:
                # Guard unstarted long prompts from tiny sliver starts (e.g. 256-1024 tokens) that
                # prematurely latch _prefill_started=True and permanently block rematch / L2 restore.
                partial_first_min_tokens = 2048
            else:
                partial_first_min_tokens = 0
        else:
            partial_first_min_tokens = int(partial_first_min_cfg)
        adaptive_planner = (
            getattr(self.prefill_queue_strategy, "chunk_planner", None)
            if (
                getattr(self.prefill_queue_strategy, "use_adaptive_chunk_budget", False)
                and not self.disable_chunked_prefill
            )
            else None
        )
        effective_batch_max_tokens = (
            min(self.batch_max_tokens, adaptive_planner.max_batch_tokens)
            if adaptive_planner is not None
            else getattr(self, "batch_max_tokens", 0)
        )
        remaining_compute_budget = adaptive_planner.step_budget if adaptive_planner is not None else 0.0

        can_alloc_token_num = g_infer_context.get_can_alloc_token_num()

        for req_obj in ready_reqs:
            if req_obj.filter_mark:
                if req_obj.req_idx not in leased_req_indices:
                    finished_reqs.append(req_obj)
                continue

            if req_obj.wait_pause:
                wait_pause_reqs.append(req_obj)
                continue

            if req_obj.paused:
                paused_reqs.append(req_obj)
                continue

            if req_obj.infer_aborted or req_obj.finish_status.is_finished():
                if support_overlap or req_obj.req_idx in leased_req_indices:
                    # 延迟处理
                    req_obj.filter_mark = True
                    continue
                else:
                    finished_reqs.append(req_obj)
                    continue

            if self._is_decode_req(req_obj, no_decode=no_decode, strict_prefill=strict_prefill):
                # KV 容量检查使用额外分配量，已有页的剩余容量可以覆盖部分或全部 decode 需求。
                _, alloc_token_num = req_obj.decode_need_token_num()
                if alloc_token_num <= can_alloc_token_num:
                    # 只扣除必需容量；等本轮分类结束后，再从剩余预算中分配可选预留。
                    if alloc_token_num > 0:
                        decode_allocations.append((req_obj, alloc_token_num))
                    decode_reqs.append(req_obj)
                    can_alloc_token_num -= alloc_token_num
                elif wait_pause_count < pause_max_req_num:
                    if self.args.run_mode == "decode":
                        # PD Decode 节点的 token 容量不足时，强制当前请求提前结束以释放资源。
                        # 单轮只处理 pause_max_req_num 个请求，避免所有资源不足的请求同时退出。
                        wait_pause_count += 1
                        setattr(req_obj, "finished_by_pd_decode_capacity", True)
                        if support_overlap:
                            # overlap 模式可能仍有异步计算在访问请求，先标记，下一轮再安全清理。
                            req_obj.filter_mark = True
                        else:
                            # 非 overlap 模式没有在途的异步计算，可以在本轮直接清理。
                            finished_reqs.append(req_obj)
                        self.logger.info(
                            f"force early finish for PD decode req_id={req_obj.req_id} "
                            f"because token capacity is insufficient"
                        )
                    else:
                        req_obj.wait_pause = True
                        wait_pause_count += 1
            else:
                # 在 diverse mode 模式下，prefill 只会使用 master 状态的请求，slave 请求依靠后续
                # 的推理代码中将master请求的状态复制到slave请求中去， 所以这里 slave 状态的请求，不
                # 放入到 prefill reqs 队列中，在其他模式下，所有请求都是 master状态，所以也不受影响
                if req_obj.is_slave_req():
                    continue

                # 折叠时 KV 长度先更新，首 token 的后处理可能尚未完成。
                if self.args.run_mode == "prefill" and req_obj.cur_kv_len == req_obj.shm_req.input_len:
                    continue

                if encoder_only_prefill and req_obj.get_chuncked_input_token_len() >= req_obj.get_cur_total_len():
                    continue

                if req_obj.req_id in deferred_req_ids:
                    pending_lid = getattr(req_obj, "_coalesce_pending_leader_id", None)
                    if (
                        pending_lid is not None
                        and pending_lid in admitted_prefill_ids
                        and getattr(req_obj, "_coalesce_start_time", None) is None
                    ):
                        req_obj._coalesce_start_time = coalesce_now
                        if getattr(req_obj, "_coalesce_first_start_time", None) is None:
                            req_obj._coalesce_first_start_time = coalesce_now
                        req_obj._coalesce_last_kv_len = req_obj.cur_kv_len
                        req_obj._coalesce_pending_leader_id = None
                    continue

                if adaptive_planner is not None:
                    if getattr(req_obj, "prefill_chunk_end", None) is not None:
                        req_obj.prefill_chunk_end = None
                    remaining = effective_batch_max_tokens - prefill_tokens
                    if no_decode and remaining <= 0 and req_obj.cur_kv_len < req_obj.shm_req.input_len:
                        continue
                    plan, kv_exhausted = adaptive_planner.plan_step_chunk(
                        req_obj=req_obj,
                        remaining_tokens=remaining,
                        remaining_budget=remaining_compute_budget,
                        can_alloc_token_num=can_alloc_token_num,
                        is_first_in_batch=(len(prefill_reqs) == 0),
                    )
                    if plan is not None:
                        chunk_end, token_num, alloc_token_num, step_cost = plan
                        if (
                            req_obj.req_id in packed_final_ids
                            and chunk_end is not None
                            and chunk_end < req_obj.get_cur_total_len()
                        ):
                            skipped_packed_finals.append(req_obj)
                            continue
                        if (
                            partial_first_min_tokens > 0
                            and len(prefill_reqs) > 0
                            and req_obj.cur_kv_len == 0
                            and req_obj.shm_req.input_len > self.args.chunked_prefill_size
                            and token_num < min(partial_first_min_tokens, self.args.chunked_prefill_size)
                        ):
                            continue
                        req_obj.alloc_kv_mem(alloc_token_num)
                        if chunk_end is not None:
                            req_obj.prefill_chunk_end = chunk_end
                        prefill_tokens += token_num
                        remaining_compute_budget = max(0.0, remaining_compute_budget - step_cost)
                        req_obj._prefill_started = True
                        admitted_prefill_ids.add(req_obj.req_id)
                        prefill_reqs.append(req_obj)
                        can_alloc_token_num -= alloc_token_num
                        self._report_prefill_first_last_chunk(req_obj=req_obj)
                    elif kv_exhausted and wait_pause_count < pause_max_req_num:
                        req_obj.wait_pause = True
                        wait_pause_count += 1
                    continue

                if getattr(req_obj, "prefill_chunk_end", None) is not None:
                    req_obj.prefill_chunk_end = None
                # 计算预算按本轮实际处理的 token 数累计，KV 预算按需要额外分配的页容量扣减。
                token_num, alloc_token_num = req_obj.prefill_need_token_num(
                    is_chuncked_prefill=not self.disable_chunked_prefill
                )
                remaining = self.batch_max_tokens - prefill_tokens
                if no_decode and remaining <= 0 and req_obj.cur_kv_len < req_obj.shm_req.input_len:
                    continue
                chunk_end = None
                if token_num > remaining:
                    if req_obj.req_id in packed_final_ids:
                        # Packed Decoder pass admits whole finals only so a final chunk is not
                        # partially split into an intermediate chunk; keep scanning for smaller finals.
                        skipped_packed_finals.append(req_obj)
                        continue
                    min_partial_first = max(
                        self.args.page_size,
                        min(partial_first_min_tokens, self.args.chunked_prefill_size)
                        if partial_first_min_tokens > 0
                        else self.args.page_size,
                    )
                    can_partial_first = (
                        no_decode
                        and not self.disable_chunked_prefill
                        and remaining >= min_partial_first
                        and req_obj.cur_kv_len == 0
                        and not partial_first_chunk_scheduled
                        and req_obj.shm_req.input_len > self.args.chunked_prefill_size
                    )
                    can_partial_cont = (
                        cont_partial_min_tokens > 0
                        and no_decode
                        and not self.disable_chunked_prefill
                        and remaining >= max(self.args.page_size, cont_partial_min_tokens)
                        and req_obj.cur_kv_len > 0
                        and not partial_cont_chunk_scheduled
                    )
                    if not (can_partial_first or can_partial_cont):
                        continue
                    fitted = req_obj.fit_prefill_chunk(remaining, can_alloc_token_num)
                    if fitted is None:
                        continue
                    chunk_end, token_num, alloc_token_num = fitted
                    if can_partial_first and len(prefill_reqs) > 0 and token_num < min_partial_first:
                        # fit_prefill_chunk may shrink token_num below min_partial_first (e.g. stopping
                        # before an indivisible media span); avoid latching _prefill_started on a tiny
                        # partial first chunk when other prefill work is already in this batch.
                        continue
                if alloc_token_num <= can_alloc_token_num:
                    req_obj.alloc_kv_mem(alloc_token_num)
                    if chunk_end is not None:
                        req_obj.prefill_chunk_end = chunk_end
                        if req_obj.cur_kv_len == 0:
                            partial_first_chunk_scheduled = True
                        else:
                            partial_cont_chunk_scheduled = True
                    prefill_tokens += token_num
                    req_obj._prefill_started = True
                    admitted_prefill_ids.add(req_obj.req_id)
                    prefill_reqs.append(req_obj)
                    can_alloc_token_num -= alloc_token_num
                    # 已经选进本轮 prefill，后面一定会执行。最后一段在这里上报。
                    self._report_prefill_first_last_chunk(req_obj=req_obj)
                elif wait_pause_count < pause_max_req_num:
                    req_obj.wait_pause = True
                    wait_pause_count += 1

        # Empty-batch stall guard: if whole-final packing skipped every candidate (e.g., adaptive_planner
        # splitting a long-prefix final or batch_max_tokens < chunked_prefill_size) and nothing else was
        # admitted, fall back to admitting the first skipped final chunk so progress is guaranteed.
        if len(prefill_reqs) == 0 and skipped_packed_finals:
            for req_obj in skipped_packed_finals:
                if getattr(req_obj, "prefill_chunk_end", None) is not None:
                    req_obj.prefill_chunk_end = None
                if adaptive_planner is not None:
                    remaining = effective_batch_max_tokens - prefill_tokens
                    if remaining <= 0:
                        break
                    plan, kv_exhausted = adaptive_planner.plan_step_chunk(
                        req_obj=req_obj,
                        remaining_tokens=remaining,
                        remaining_budget=remaining_compute_budget,
                        can_alloc_token_num=can_alloc_token_num,
                        is_first_in_batch=True,
                    )
                    if plan is not None:
                        chunk_end, token_num, alloc_token_num, step_cost = plan
                        req_obj.alloc_kv_mem(alloc_token_num)
                        if chunk_end is not None:
                            req_obj.prefill_chunk_end = chunk_end
                        prefill_tokens += token_num
                        remaining_compute_budget = max(0.0, remaining_compute_budget - step_cost)
                        req_obj._prefill_started = True
                        prefill_reqs.append(req_obj)
                        can_alloc_token_num -= alloc_token_num
                        self._report_prefill_first_last_chunk(req_obj=req_obj)
                        break
                    if kv_exhausted and wait_pause_count < pause_max_req_num:
                        req_obj.wait_pause = True
                        wait_pause_count += 1
                    continue
                remaining = self.batch_max_tokens - prefill_tokens
                if remaining <= 0:
                    break
                fitted = req_obj.fit_prefill_chunk(remaining, can_alloc_token_num)
                if fitted is not None:
                    chunk_end, token_num, alloc_token_num = fitted
                    req_obj.alloc_kv_mem(alloc_token_num)
                    req_obj.prefill_chunk_end = chunk_end
                    prefill_tokens += token_num
                    req_obj._prefill_started = True
                    prefill_reqs.append(req_obj)
                    can_alloc_token_num -= alloc_token_num
                    self._report_prefill_first_last_chunk(req_obj=req_obj)
                    break
                elif wait_pause_count < pause_max_req_num:
                    req_obj.wait_pause = True
                    wait_pause_count += 1

        # 所有接纳请求的必需容量均已计入预算，额外预留不能挤占后续 decode 或 prefill。
        # page_size 较小时，decode 频繁分配会增加 CPU overhead；因此在剩余预算允许时，
        # 为 decode 请求额外预留一些 token，供后续步骤复用，减少分配次数并降低 CPU overhead。
        for req_obj, alloc_token_num in decode_allocations:
            if self.args.page_size < 8:
                extra_token_num = min(8, can_alloc_token_num) // self.args.page_size * self.args.page_size
                alloc_token_num += extra_token_num
                can_alloc_token_num -= extra_token_num
            # 将必需容量和可选预留合并申请，保留每个请求一次 alloc 的行为。
            req_obj.alloc_kv_mem(alloc_token_num)

        # 先由控制器确定请求需要写入的缓存层级，再按是否包含 CPU cache 决定是否发起 offload。
        cache_controller = g_infer_context.cache_placement_controller
        new_finished_reqs = [req for req in finished_reqs if req.cpu_cache_offload_task_status.is_not_started()]
        cache_controller.set_req_cache_way(new_finished_reqs)
        if self.args.enable_cpu_cache:
            offload_reqs = [
                req for req in finished_reqs if CacheTier.CPU in req.cache_tiers or CacheTier.DISK in req.cache_tiers
            ]
            offload_finished_reqs = self.multi_level_cache_module.offload_finished_reqs_to_cpu_cache(
                finished_reqs=offload_reqs
            )
            offload_finished_req_ids = {req.req_id for req in offload_finished_reqs}
            true_finished_reqs = [
                req
                for req in finished_reqs
                if (CacheTier.CPU not in req.cache_tiers and CacheTier.DISK not in req.cache_tiers)
                or req.req_id in offload_finished_req_ids
            ]
        else:
            true_finished_reqs = finished_reqs

        g_infer_context.filter_reqs(finished_reqs=true_finished_reqs)
        g_infer_context.pause_reqs(wait_pause_reqs, is_master_in_dp=self.is_master_in_dp)

        if recover_paused:
            g_infer_context.recover_paused_reqs(paused_reqs=paused_reqs, is_master_in_dp=self.is_master_in_dp)

        # 在 enable_prefill_decode_mixed 模式下，如果存在 prefill 请求和 decode 请求，
        # 并且 prefill 请求需要的 token 数量 + decode 请求需要的 token 数量小于等于 batch_max_tokens，
        # 则将 decode 请求合并到 prefill 请求中。
        if self.args.enable_prefill_decode_mixed and len(prefill_reqs) > 0 and len(decode_reqs) > 0:
            if prefill_tokens + len(decode_reqs) <= self.batch_max_tokens:
                prefill_tokens += len(decode_reqs)
                for decode_req in decode_reqs:
                    # 给 decode req 添加一个属性标签，标识其为混合prefill的请求。
                    # 在 prefill 阶段，会根据这个属性标签， 对这些请求的处理进行一些
                    # 特殊化，主要时构建获取input_ids 的方式。
                    decode_req.is_decode_req_mixed_in_prefill = True
                    prefill_reqs.append(decode_req)
                decode_reqs = []

        self._copy_req_token_indexes_to_gpu(prefill_reqs + decode_reqs)
        if tl is not None:
            prep_ms = max(0.0, (time.perf_counter() - t_prep0) * 1000.0 - rematch_ms - yoco_barrier_ms)
            tl.record_phase("prepare_ms", prep_ms)
            if coalesce_deferred > 0:
                tl.record_s1(
                    coalesce_deferred=coalesce_deferred,
                    coalesce_wait_ms_max=coalesce_wait_ms_max,
                )
        self._assert_cp_batch_lockstep(prefill_reqs, prefill_tokens)
        return prefill_reqs, decode_reqs, prefill_tokens

    def _report_prefill_first_last_chunk(self, req_obj: InferReq) -> None:
        """选进本轮 prefill 且这段会算完 prompt 时，由本 DP 组的 master 上报一次。

        标记写在本进程的请求上，其他 rank 不写。预算不够没被选中的请求不会进到这里。
        """
        if self.args.run_mode != "prefill":
            return
        if not req_obj.shm_req.sample_params.pd_prefill_first:
            return
        if self.disable_chunked_prefill:
            scheduled_len = req_obj.get_cur_total_len()
        else:
            scheduled_len = req_obj.get_chuncked_input_token_len()
        if scheduled_len != req_obj.shm_req.input_len:
            return
        if not self.is_master_in_dp or hasattr(req_obj, "pd_prefill_prompt_ids_reported"):
            return
        req_obj.pd_prefill_prompt_ids_reported = True
        if not hasattr(self, "pd_prefill_prompt_ids_push"):
            setattr(self, "pd_prefill_prompt_ids_push", ReportIpc.Push())
        # 槽位还被本请求占用。pd_report 收到后立刻从共享内存拷出 prompt，再交给 Master 下发 decode。
        reported = PdPfPrefillPromptIdsRef(
            group_request_id=int(req_obj.shm_req.sample_params.group_request_id),
            pd_master_node_id=int(req_obj.sampling_param.pd_master_node_id),
            shm_index=int(req_obj.shm_req.index_in_shm_mem),
            input_len=int(req_obj.shm_req.input_len),
        )
        self.pd_prefill_prompt_ids_push.send(message=reported)
        return

    def _copy_req_token_indexes_to_gpu(self, run_reqs: List[InferReq]):
        """选择本批请求；索引对象统一管理上传区间、提交进度和流依赖。"""
        ReqTokenIndex.submit_pending_uploads(
            [req.token_index for req in run_reqs], copy_batch=cuda_memcpy_pinned_h2d_batch_async
        )

    # 一些可以复用的通用功能函数
    def _pre_post_handle(self, run_reqs: List[InferReq], is_chuncked_mode: bool) -> List[InferReqUpdatePack]:
        update_func_objs: List[InferReqUpdatePack] = []
        # 通用状态预先填充
        is_master_in_dp = self.is_master_in_dp
        for req_obj in run_reqs:
            req_obj: InferReq = req_obj
            if is_chuncked_mode:
                new_kv_len = req_obj.get_chuncked_input_token_len()
                if getattr(req_obj, "prefill_chunk_end", None) is not None:
                    req_obj.prefill_chunk_end = None
            else:
                new_kv_len = req_obj.get_cur_total_len()
            req_obj.cur_kv_len = new_kv_len
            if is_master_in_dp:
                req_obj.shm_req.shm_cur_kv_len = req_obj.cur_kv_len

            # 对于没有到达需要输出 token 阶段的请求，直接略过, 说明还
            # 处于chuncked prefill kv 填充的阶段。
            if req_obj.cur_kv_len < req_obj.get_cur_total_len():
                pack = InferReqUpdatePack(req_obj=req_obj, output_len=0)
                update_func_objs.append(pack)
                continue

            # 将生成的下一个token的信息写入到管理对象中。
            req_obj.cur_output_len += 1
            pack = InferReqUpdatePack(req_obj=req_obj, output_len=req_obj.cur_output_len)
            update_func_objs.append(pack)
        delta = getattr(self, "decode_delta", None)
        if delta is not None and not is_chuncked_mode:
            delta.capture(update_func_objs, g_infer_context.get_overlap_stream())
        return update_func_objs

    # 一些可以复用的通用功能函数
    def _post_handle(
        self,
        run_reqs: List[InferReq],
        next_token_ids: torch.Tensor,
        next_token_logprobs: torch.Tensor,
        next_token_ranks: torch.Tensor,
        output_topk_logprobs: TopkLogprobRows,
        run_reqs_update_packs: List[InferReqUpdatePack],
        extra_post_req_handle_func: Optional[Callable[[InferReq, int, float], None]] = None,
        pd_prefill_chunked_handle_func: Optional[Callable[[InferReq, int, float, int], None]] = None,
    ):
        """
        extra_post_req_handle_func 用于提供在一个请求确定输出的时候，给出额外的后处理操作，主要是用于
        约束输出等模式，设置自己请求内部的状态机的状态，并添加额外的停止判定条件等。
        """
        next_token_ids = next_token_ids.tolist()
        next_token_logprobs = next_token_logprobs.tolist()
        next_token_ranks = next_token_ranks.tolist()

        for req_obj, next_token_id, next_token_logprob, next_token_rank, topk_row, pack in zip(
            run_reqs,
            next_token_ids,
            next_token_logprobs,
            next_token_ranks,
            output_topk_logprobs,
            run_reqs_update_packs,
        ):
            req_obj: InferReq = req_obj
            pack: InferReqUpdatePack = pack
            output_top_logprobs = None
            if topk_row is not None:
                output_top_logprobs = (topk_row.token_ids.tolist(), topk_row.logprobs.tolist())
            pack.handle(
                next_token_id=next_token_id,
                next_token_logprob=next_token_logprob,
                next_token_rank=int(next_token_rank),
                eos_ids=self.eos_id,
                is_master_in_dp=self.is_master_in_dp,
                extra_post_req_handle_func=extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=pd_prefill_chunked_handle_func,
                output_top_logprobs=output_top_logprobs,
            )
            if hasattr(pack, "delta_snapshot"):
                self.decode_delta.publish(pack)

        g_infer_context.req_manager.req_sampling_params_manager.update_reqs_token_counter(
            req_objs=run_reqs, next_token_ids=next_token_ids
        )
        return

    # 一些可以复用的通用功能函数
    def _filter_reqs(self, reqs: List[InferReq]):
        if reqs:
            g_infer_context.filter_reqs(reqs)
        return

    # 一些可以复用的通用功能函数
    def _trans_req_ids_to_req_objs(self, req_ids: List[int]) -> List[InferReq]:
        return [g_infer_context.requests_mapping[req_id] for req_id in req_ids]

    def _gen_argmax_token_ids(self, model_output: ModelOutput):
        token_indices = torch.argmax(model_output.logits, dim=-1)
        if model_output.logits_token_ids is not None:
            # 候选排列保证分数相同时优先选择最小的全局 token ID。
            # gather 将选中的 ID 写入独立张量，避免后续 graph replay 覆盖结果。
            return model_output.logits_token_ids.gather(1, token_indices.view(-1, 1)).view(-1)
        return token_indices

    def _gen_argmax_token_ids_and_prob(self, model_output: ModelOutput):
        if model_output.logits_token_ids is not None:
            # 在候选集合上归一化，得到用于调度的近似置信度。
            probs = torch.softmax(model_output.logits, dim=-1)
            return self._gen_argmax_token_ids(model_output), probs.amax(dim=-1)
        logits = model_output.logits
        probs = torch.softmax(logits, dim=-1)
        max_probs, draft_next_token_ids_gpu = torch.max(probs, dim=-1)
        return draft_next_token_ids_gpu, max_probs

    def _sample_and_scatter_token(
        self,
        logits: torch.Tensor,
        b_req_idx: torch.Tensor,
        b_mtp_index: torch.Tensor,
        run_reqs: List[InferReq],
        is_prefill: bool,
        b_prefill_has_output_cpu: torch.Tensor = None,
    ):
        next_token_ids, next_token_logprobs, output_topk_logprobs = sample(
            logits, run_reqs, self.eos_id, has_output=b_prefill_has_output_cpu if is_prefill else None
        )
        next_token_ranks = self._get_next_token_ranks(logits, next_token_ids)
        b_has_out = None
        if is_prefill:
            b_has_out = g_pin_mem_manager.gen_from_list(
                key="b_has_out", data=b_prefill_has_output_cpu, dtype=torch.bool
            ).cuda(non_blocking=True)

        scatter_token(
            next_token_ids=next_token_ids,
            req_to_next_token_ids=self.model.req_manager.req_sampling_params_manager.req_to_next_token_ids,
            b_req_idx=b_req_idx,
            b_mtp_index=b_mtp_index,
            b_has_out=b_has_out,
        )
        g_infer_context.req_sampling_manager.update_reqs_out_token_counter_gpu(
            b_req_idx=b_req_idx,
            next_token_ids=next_token_ids,
            mask=b_has_out,
        )
        (
            next_token_ids_cpu,
            next_token_logprobs_cpu,
            next_token_ranks_cpu,
        ) = self._async_copy_next_token_infos_to_pin_mem(
            next_token_ids,
            next_token_logprobs,
            next_token_ranks,
        )
        return next_token_ids, next_token_ids_cpu, next_token_logprobs_cpu, next_token_ranks_cpu, output_topk_logprobs

    def _dp_all_reduce_req_presence(
        self, prefill_reqs: List[InferReq], decode_reqs: List[InferReq], allow_early_target: bool = False
    ) -> tuple[bool, bool, bool]:
        """Return whether any DP rank has prefill or decode requests, and whether early target queueing is allowed."""
        self.dp_control_tensor[0] = bool(prefill_reqs)
        self.dp_control_tensor[1] = bool(decode_reqs)
        self.dp_control_tensor[2] = self.shutdown_requested.is_set()
        self.dp_control_tensor[3] = not allow_early_target
        all_reduce(
            self.dp_control_tensor,
            op=dist.ReduceOp.MAX,
            group=dist_group_manager.dp_control_group,
            async_op=False,
        )
        return bool(self.dp_control_tensor[0]), bool(self.dp_control_tensor[1]), not bool(self.dp_control_tensor[3])

    def _dp_all_reduce_decode_req_num(self, decode_reqs: List[InferReq]) -> int:
        """
        Reduce the number of decode requests across all DP ranks.
        """
        current_dp_decode_num = len(decode_reqs)
        self.dp_reduce_tensor.fill_(current_dp_decode_num)
        all_reduce(self.dp_reduce_tensor, op=dist.ReduceOp.MAX, group=None, async_op=False)
        max_decode_num = self.dp_reduce_tensor.item()
        return max_decode_num

    def init_rank_infos(self):
        self.node_world_size = get_node_world_size()
        self.rank_in_node = get_current_rank_in_node()
        self.current_device_id = get_current_device_id()
        self.rank_in_dp = get_current_rank_in_dp()
        self.global_dp_rank = get_global_dp_rank()
        self.dp_rank_in_node = get_dp_rank_in_node()
        self.dp_world_size = get_dp_world_size()
        self.global_rank = get_global_rank()
        self.global_world_size = get_global_world_size()
        self.dp_size = get_dp_size()

        if self.nnodes > 1 and self.dp_size == 1:
            if self.rank_in_node == 0:
                self.is_master_in_dp = True
            else:
                self.is_master_in_dp = False
        else:
            if self.rank_in_dp == 0:
                self.is_master_in_dp = True
            else:
                self.is_master_in_dp = False

        if self.rank_in_node == 0:
            self.is_master_in_node = True
        else:
            self.is_master_in_node = False
        return
