from lightllm.server import ttft_probe as probe
import os

import numpy as np
import torch
import time
import threading
import torch.distributed as dist
from typing import List, Tuple, Callable, Optional, Union
from transformers.configuration_utils import PretrainedConfig
from lightllm.utils.decode_gc import freeze_decode_heap
from lightllm.utils.infer_utils import set_random_seed
from lightllm.utils.log_utils import init_logger
from lightllm.models import get_draft_model_class, get_model
from lightllm.server.router.model_infer.infer_batch import InferReq, InferReqUpdatePack
from lightllm.server.router.token_load import TokenLoad
from lightllm.common.basemodel.basemodel import TpPartBaseModel
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.expert_parallel_state import (
    disable_eplb_model_init,
)
from lightllm.common.basemodel.logprobs_manager import PromptLogprobsCaptureManager
from lightllm.common.basemodel.moe_route_info_manager import MoeRouteInfoManager
from lightllm.common.req_manager import DeepseekV4ReqManager, HybridAttentionReqManager
from lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache import HybridAttPagedRadixCache
from lightllm.server.router.dynamic_prompt.radix_cache import RadixCache
from lightllm.common.basemodel.batch_objs import ModelOutput, ModelInput
from lightllm.utils.dist_utils import init_distributed_env
from lightllm.server.core.objs import ShmReqManager, StartArgs
from lightllm.server.core.objs.io_objs import AbortedReqCmd
from lightllm.server.pd_io_struct import PDDecodeAllocationPolicy
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.server.router.model_infer.pin_mem_manager import g_pin_mem_manager
from lightllm.utils.dist_utils import get_global_rank, get_global_world_size, get_dp_size
from lightllm.utils.dist_utils import get_dp_world_size, get_global_dp_rank, get_current_rank_in_dp
from lightllm.utils.dist_utils import get_current_device_id, get_current_rank_in_node, get_node_world_size
from lightllm.utils.dist_utils import get_dp_rank_in_node, create_new_group_for_current_node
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
from lightllm.server.router.model_infer.mode_backend.generic_post_process import sample, warmup_sampling_backend
from lightllm.common.basemodel.triton_kernel.gather_token_id import scatter_token
from lightllm.server.pd_io_struct import PDChunckedTransTaskRet
from lightllm.server.multi_level_kv_cache import create_cache_placement_controller
from .multi_level_kv_cache import MultiLevelKvCacheModule
from .prefill_queue_strategy import create_prefill_queue_strategy
from .prefill_queue_strategy.strategies import CacheSRPTPrefillStrategy, HRRNResumePrefillStrategy
from lightllm.utils.profiler import ProcessProfiler, ProfilerCmd, DecodeTimeLog


class ModeBackend:
    def __init__(self) -> None:
        self.shutdown_requested = threading.Event()
        self.inference_stopped = threading.Event()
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

        # 控制 _get_classed_reqs 分类的参数变量，不同的 backend 具有可能需要不同的分类运行条件。
        self.classed_req_no_decode = False
        self.classed_req_strict_prefill = True

        # pd mode callback func
        self.pd_prefill_chunked_handle_func: Optional[Callable[[InferReq, int, float, int], None]] = None

        # counter
        self._radix_tree_merge_counter: int = 0
        self._enable_radix_tree_timer_merge: bool = enable_radix_tree_timer_merge()
        self._radix_tree_merge_update_delta: int = get_radix_tree_merge_update_delta()
        # 已提交执行的 prefill token 总数，作为 HRRN 与墙上时间无关的 aging 轴。
        self.processed_prefill_tokens: int = 0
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

        if self.args.enable_cpu_cache:
            from lightllm.server.multi_level_kv_cache.cpu_cache_client import CpuKvCacheClient

            # The cache service already owns the mapping. Overlap each consumer's
            # registration with model loading, then join before inference starts.
            self.cpu_cache_client = CpuKvCacheClient(
                only_create_meta_data=False, init_shm_data=False, defer_registration=True
            )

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
            "run_mode": self.run_mode,
        }
        if self.args.enable_cpu_cache:
            model_kvargs["wait_for_host_memory"] = self.cpu_cache_client.wait_registration
        self.model, self.is_multimodal = get_model(model_cfg, model_kvargs)
        self.model: TpPartBaseModel = self.model  # for easy typing
        set_random_seed(2147483647)
        self.is_hybrid_att_model = isinstance(self.model.req_manager, HybridAttentionReqManager)
        self.is_deepseek_v4 = isinstance(self.model.req_manager, DeepseekV4ReqManager)

        if self.is_hybrid_att_model:
            self.small_page_buffers = self.model.req_manager.create_small_page_cache_manager(
                size=self.args.linear_att_cache_size,
            )
        else:
            self.small_page_buffers = None

        if not self.use_dynamic_prompt_cache:
            self.radix_cache = None
        else:
            if self.is_hybrid_att_model:
                self.radix_cache = HybridAttPagedRadixCache(
                    total_token_num=self.model.mem_manager.size,
                    rank_in_node=self.rank_in_node,
                    hash_page_size=self.args.linear_att_hash_page_size,
                    big_page_num=self.args.linear_att_page_block_num,
                    kv_cache_mem_manager=self.model.mem_manager,
                    small_page_buffers=self.small_page_buffers,
                )
            else:
                self.radix_cache = RadixCache(
                    total_token_num=self.model.mem_manager.size,
                    rank_in_node=self.rank_in_node,
                    mem_manager=self.model.mem_manager,
                    page_size=self.args.page_size,
                )

        if "prompt_cache_kv_buffer" in model_cfg:
            assert self.use_dynamic_prompt_cache
            self.preload_prompt_cache_kv_buffer(model_cfg)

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
        )
        # 初始化 dp 模式使用的通信 tensor, 对于非dp模式，不会使用到
        if self.dp_size > 1:
            self.dp_control_tensor = torch.zeros(4, dtype=torch.int32, device="cpu", requires_grad=False)
            self.dp_reduce_tensor = torch.tensor([0], dtype=torch.int32, device="cuda", requires_grad=False)

        # 用于协同读取 ShmObjsIOBuffer 中的请求信息的通信tensor和通信组对象。
        self.node_broadcast_tensor = torch.zeros(1, dtype=torch.int32, device="cpu", requires_grad=False)
        self.pd_control_tensor = self.node_broadcast_tensor
        self.pd_bind_snapshot = None
        if self.run_mode == "prefill" and self.dp_world_size > 1:
            # TP peers must advance the same requests on the same scheduler tick.
            size = self.shm_req_manager.max_req_num
            self.pd_control_tensor = torch.zeros(1 + size, dtype=torch.uint8, device="cpu")
            self.pd_bind_snapshot = self.pd_control_tensor.numpy()[1:]
            if self.is_master_in_node:
                self.pd_bind_lengths = self.shm_req_manager.get_pd_bind_lengths_view()
        self.node_gloo_group = dist_group_manager.node_gloo_group or create_new_group_for_current_node("gloo")
        self.node_nccl_group = create_new_group_for_current_node("nccl")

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
            # 如果存在需要跨进程使用mem manger的特性，则将mem manager写入到 shm中，方便
            # 读取
            self.model.mem_manager.write_to_shm(req_manager=self.model.req_manager)
            dist.barrier(group=self.node_nccl_group)

        # 同一 DP 组内只需主 rank 初始化真实的 capture buffer 并执行后续相关操作；
        # 非主 rank 不需要分配 buffer，避免重复占用内存。
        if self.is_master_in_dp:
            # Capture 只保存 allocator 管理的真实 KV 槽位，HOLD 页对应的 padding 写入由 kernel 过滤。
            kv_cache_size = self.model.mem_manager.size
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
            self.init_mtp_draft_model(model_kvargs)
            self.init_spec_engine()

        if self.args.enable_cpu_cache:
            self.multi_level_cache_module = MultiLevelKvCacheModule(self)

        prof_name = f"lightllm-model_backend-node{self.node_rank}_dev{get_current_device_id()}"
        prof_mode = self.args.enable_profiling
        self.profiler = ProcessProfiler(mode=prof_mode, name=prof_name, use_multi_thread=True) if prof_mode else None
        timelog_every = int(os.getenv("LIGHTLLM_D_DECODE_TIMELOG_EVERY", "0"))
        if timelog_every:
            if (
                self.run_mode != "decode"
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

        if self.args.mtp_mode is not None:
            # Draft weights and graphs must coexist with the target's prefill peak.
            self.model._check_max_len_infer()

        self._warmup_sampling_backend()

        # Freeze after both models and graphs are ready, before accepting requests.
        frozen = freeze_decode_heap(self.run_mode)
        if frozen:
            self.logger.info(f"decode_gc_freeze rank={get_global_rank()} frozen_objects={frozen}")

        # 启动infer_loop_thread, 启动两个线程进行推理，对于具备双batch推理折叠得场景
        # 可以降低 cpu overhead，大幅提升gpu得使用率。
        self.infer_loop_thread = threading.Thread(target=self.infer_loop, daemon=True)
        self.infer_loop_thread.start()
        self.infer_loop_thread1 = threading.Thread(target=self.infer_loop, daemon=True)
        self.infer_loop_thread1.start()
        return

    def _warmup_sampling_backend(self):
        if self.args.sampling_backend != "flashinfer":
            return
        started = time.monotonic()
        warmed = False
        use_node_sync = self.node_gloo_group is not None and self.node_world_size > 1
        if not use_node_sync:
            warmed = warmup_sampling_backend(self.args.sampling_backend)
        else:
            # Build FlashInfer's JIT sampling extension once per node before peers
            # load it, then wait for all peers to finish before entering infer_loop.
            master_err = None
            if self.is_master_in_node:
                try:
                    warmed = warmup_sampling_backend(self.args.sampling_backend)
                except BaseException as exc:
                    master_err = exc
            master_errors = [None] * self.node_world_size
            dist.all_gather_object(
                master_errors,
                repr(master_err) if master_err is not None else None,
                group=self.node_gloo_group,
            )
            if master_err is not None:
                raise master_err
            if any(master_errors):
                raise RuntimeError(f"FlashInfer sampling warmup failed on node master: {master_errors}")

            peer_err = None
            if not self.is_master_in_node:
                try:
                    warmed = warmup_sampling_backend(self.args.sampling_backend)
                except BaseException as exc:
                    peer_err = exc
            peer_errors = [None] * self.node_world_size
            dist.all_gather_object(
                peer_errors,
                repr(peer_err) if peer_err is not None else None,
                group=self.node_gloo_group,
            )
            if peer_err is not None:
                raise peer_err
            if any(peer_errors):
                raise RuntimeError(f"FlashInfer sampling warmup failed on local peer: {peer_errors}")

        if warmed and self.is_master_in_node:
            self.logger.info(
                f"warmed sampling_backend={self.args.sampling_backend} "
                f"node_rank={self.node_rank} wall_seconds={time.monotonic() - started:.3f}"
            )

    def init_custom(self):
        pass

    def init_dp_kv_shared(self):
        from lightllm.server.router.model_infer.mode_backend.dp_backend.dp_shared_kv_trans import DPKVSharedMoudle
        from lightllm.common.kv_cache_mem_manager import MemoryManager

        torch.cuda.set_device(get_current_device_id())

        self.dp_kv_shared_module = DPKVSharedMoudle(
            max_req_num=self.args.running_max_req_size,
            dp_size_in_node=self.dp_size_in_node,
            backend=self,
        )

        # Collect mem_managers from all ranks
        self.mem_managers = []
        for rank_idx in range(self.node_world_size):
            if rank_idx != self.rank_in_node:
                self.mem_managers.append(MemoryManager.loads_from_shm(rank_idx))
            else:
                self.mem_managers.append(self.model.mem_manager)
        if self.is_deepseek_v4:
            self.dp_kv_shared_module.init_dsv4_cache_transfer(self.mem_managers)
        return

    def get_max_total_token_num(self):
        return self.model.mem_manager.size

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

        max_len_check_env = os.environ.get("DISABLE_CHECK_MAX_LEN_INFER")
        os.environ["DISABLE_CHECK_MAX_LEN_INFER"] = "1"

        draft_model_count = self.max_draft_step if is_chained_draft else 1
        draft_model_dirs = self.args.mtp_draft_model_dir
        assert draft_model_dirs is not None
        assert len(draft_model_dirs) >= draft_model_count

        for i in range(draft_model_count):
            draft_model_cfg, _ = PretrainedConfig.get_config_dict(draft_model_dirs[i])
            draft_model_kvargs = {
                "weight_dir": draft_model_dirs[i],
                "max_total_token_num": self.model.mem_manager.size,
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
        if max_len_check_env is None:
            del os.environ["DISABLE_CHECK_MAX_LEN_INFER"]
        else:
            os.environ["DISABLE_CHECK_MAX_LEN_INFER"] = max_len_check_env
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
        if self.is_master_in_node:
            # Freeze the full frame list before broadcasting. Also handles
            # single legacy batches published via write_obj + set_ready.
            self.node_broadcast_tensor.fill_(int(self.shm_reqs_io_buffer.claim_ready()))

        src_rank_id = self.args.node_rank * self.node_world_size
        broadcast(self.node_broadcast_tensor, src=src_rank_id, group=self.node_gloo_group, async_op=False)
        new_buffer_is_ready = self.node_broadcast_tensor.item()
        if new_buffer_is_ready:
            self._read_reqs_buffer_and_init_reqs()

        # pd mode 从 shm_pd_trans_io_buffer 读取分块传输的完成进度。
        if self.is_pd_mode:
            if self.is_master_in_node:
                self.pd_control_tensor[0] = int(self.shm_pd_trans_io_buffer.claim_ready())
                if self.pd_bind_snapshot is not None:
                    np.greater(self.pd_bind_lengths, 0, out=self.pd_bind_snapshot)

            broadcast(self.pd_control_tensor, src=src_rank_id, group=self.node_gloo_group, async_op=False)
            if self.pd_control_tensor[0].item():
                self._read_pd_trans_io_buffer_and_update_req_status()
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
                elif isinstance(obj, ProfilerCmd):
                    if self.profiler is not None:
                        self.profiler.cmd(obj)
                else:
                    assert False, f"error type {type(obj)}"
            if init_reqs:
                if probe.ROOT:
                    for row in init_reqs:
                        if row[3] == self.dp_rank_in_node:
                            probe.mark(row[0], self.args.run_mode + "_read", len(init_reqs))
                self._init_reqs(reqs=init_reqs)
        return

    def _read_pd_trans_io_buffer_and_update_req_status(self):
        cmds: List[PDChunckedTransTaskRet] = self.shm_pd_trans_io_buffer.read_obj()
        self.shm_pd_trans_io_buffer.sub_state()
        if cmds:
            for obj in cmds:
                if obj.request_id in g_infer_context.requests_mapping:
                    req: InferReq = g_infer_context.requests_mapping[obj.request_id]
                    key = obj.get_key()
                    if key in req.pd_task_finished_keys:
                        self.logger.warning(f"ignore duplicate PD transfer receipt: {key}")
                        continue
                    req.pd_task_finished_keys.add(key)
                    if obj.has_error:
                        req.pd_task_failed_num += 1
                    else:
                        req.pd_task_success_num += 1
                        # pd decode 节点需要预填充 prefill 节点发送过来的产生的首token信息，以使
                        # 推理过程可以继续。
                        if self.is_pd_decode_mode:
                            if obj.checkpoint_len:
                                assert obj.checkpoint_len == req.hybrid_cache_len
                                req.pd_checkpoint_received_len = obj.checkpoint_len
                            token_receipt = obj
                            policy = req.sampling_param.shm_param.pd_decode_allocation_policy
                            if policy != PDDecodeAllocationPolicy.EARLY:
                                if obj.first_gen_token_id is not None:
                                    req.pd_pending_first_token = obj
                                # The state/token receipt can arrive before an earlier KV page fails.
                                if req.pd_task_success_num != req.pd_task_num or req.infer_aborted:
                                    continue
                                if getattr(req, "pd_grammar_future", None) is not None:
                                    # Decode admission retries once the immutable grammar is ready.
                                    continue
                                token_receipt = req.pd_pending_first_token
                                assert token_receipt is not None
                                req.pd_pending_first_token = None
                            if token_receipt.first_gen_token_id is not None:
                                probe.mark(req.req_id, "d_takeover")
                                ModeBackend._publish_pd_first_token(self, req, token_receipt)
        return

    def _publish_pd_first_token(self, req: InferReq, token_receipt: PDChunckedTransTaskRet):
        assert req.cur_output_len == 0
        req.cur_output_len += 1
        req_to_next_token_ids = self.model.req_manager.req_sampling_params_manager.req_to_next_token_ids
        # to do 这个地方是否需要加流同步
        req_to_next_token_ids[req.req_idx, 0:1].fill_(token_receipt.first_gen_token_id)
        torch.cuda.current_stream().synchronize()
        InferReqUpdatePack(req_obj=req, output_len=req.cur_output_len).handle(
            next_token_id=token_receipt.first_gen_token_id,
            next_token_logprob=token_receipt.first_gen_token_logprob,
            next_token_rank=-1,
            eos_ids=self.eos_id,
            is_master_in_dp=self.is_master_in_dp,
        )
        return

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
        g_infer_context.add_reqs(reqs)
        req_ids = [e[0] for e in reqs]

        if self.args.enable_cpu_cache:
            self._load_cpu_cache_to_reqs(req_ids=req_ids)

        return req_ids

    def _load_cpu_cache_to_reqs(self, req_ids):
        req_objs: List[InferReq] = [g_infer_context.requests_mapping[req_id] for req_id in req_ids]
        if probe.ROOT:
            for rid in req_ids:
                probe.mark(rid, "gpu_end")
        self.multi_level_cache_module.load_cpu_cache_to_reqs(reqs=req_objs)
        if probe.ROOT:
            for rid in req_ids:
                probe.mark(rid, "load_return")
        return

    def _filter_not_ready_reqs(self, req_ids: List[int]) -> List[InferReq]:
        """
        将错误请求从 req_ids 中过滤出来, 然后让 _get_classed_reqs 进行处理。 该函数
        主要用于在 pd 分离模式下, 由子类继承重载, prefill 和 decode 节点过滤 kv 传输错误，或者 kv
        传输没有完成的请求。
        """
        return [g_infer_context.requests_mapping[request_id] for request_id in req_ids]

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

    # 一些可以复用的通用功能函数
    def _alloc_req_kv_mem(
        self,
        req_obj: InferReq,
        alloc_token_num: int,
        no_blcoking_copy: bool = False,
    ) -> Optional[torch.Tensor]:
        if alloc_token_num == 0:
            return None

        assert alloc_token_num > 0 and alloc_token_num % self.args.page_size == 0
        if g_infer_context.radix_cache is not None:
            g_infer_context.radix_cache.free_radix_cache_to_get_enough_token(alloc_token_num)

        old_hold_kv_len = req_obj.hold_kv_len
        new_hold_kv_len = old_hold_kv_len + alloc_token_num
        mem_indexes = g_infer_context.req_manager.mem_manager.alloc(alloc_token_num)
        # 高频调度路径允许异步写入请求索引表，其他调用方默认保持原有的同步拷贝语义。
        g_infer_context.req_manager.req_to_token_indexs[req_obj.req_idx, old_hold_kv_len:new_hold_kv_len].copy_(
            mem_indexes, non_blocking=no_blcoking_copy
        )
        req_obj.hold_kv_len = new_hold_kv_len
        return mem_indexes

    @staticmethod
    def _is_decode_req(req: InferReq, no_decode: bool, strict_prefill: bool) -> bool:
        """判断请求在当前调度轮次中是否按 decode 请求处理。"""
        if no_decode:
            return False

        is_decode = req.cur_kv_len + 1 == req.get_cur_total_len()
        if not is_decode:
            return False

        if strict_prefill:
            is_at_prompt_boundary = req.cur_kv_len + 1 == req.shm_req.input_len
            if is_at_prompt_boundary:
                return False

        return True

    def _get_classed_reqs(
        self,
        req_ids: List[int] = None,
        no_decode: bool = False,
        strict_prefill: bool = False,
        recover_paused: bool = False,
        leased_req_indices: frozenset[int] = frozenset(),
    ) -> Tuple[List[InferReq], List[InferReq], int]:
        """按队列策略选择本轮可执行的请求，并为其分配 KV cache。

        Args:
            req_ids: 待处理的请求 ID；为 None 时使用推理上下文中的全部请求。
            no_decode: 为 True 时，所有请求均按 prefill 处理，返回的 decode_reqs 为空。
                用于 PD Prefill 节点，确保缓存命中后仅剩一个 token 的 prompt 仍执行 prefill。
            strict_prefill: 为 True 时，满足 decode 判定但位于 prompt 边界
                （cur_kv_len + 1 == input_len）的请求仍按 prefill 处理；
                为 False 时，该请求按 decode 处理。no_decode=True 时优先遵循 no_decode。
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

        if self.args.enable_cpu_cache and (
            self.is_deepseek_v4 or (not self.is_deepseek_v4 and len(g_infer_context.infer_req_ids) > 0)
        ):
            self.multi_level_cache_module.update_cpu_cache_task_states()

        if req_ids is None:
            req_ids = g_infer_context.infer_req_ids

        if len(req_ids) == 0:
            return [], [], 0

        ready_reqs = self._filter_not_ready_reqs(req_ids)
        support_overlap = self.support_overlap
        ready_reqs = self.prefill_queue_strategy.reorder(
            ready_reqs,
            no_decode=no_decode,
            strict_prefill=strict_prefill,
        )

        wait_pause_reqs = []
        paused_reqs = []
        finished_reqs = []
        prefill_reqs = []
        decode_reqs = []

        # 单轮最多处理少量因 token 容量不足而无法继续的请求，避免一次性影响大量请求。
        # 普通 Decode 请求进入暂停队列等待恢复；PD Decode 请求则强制提前结束并进入清理流程。
        pause_max_req_num = 2
        wait_pause_count = 0
        prefill_tokens = 0
        partial_chunk_scheduled = False

        can_alloc_token_num = g_infer_context.get_can_alloc_token_num()

        for req_obj in ready_reqs:

            if req_obj.filter_mark:
                if req_obj.req_idx not in leased_req_indices:
                    finished_reqs.append(req_obj)
                continue

            # ready_reqs 已经过后端的传输安全检查；终态请求不应再等待暂停恢复。
            if req_obj.infer_aborted or req_obj.finish_status.is_finished():
                if support_overlap or req_obj.req_idx in leased_req_indices:
                    # 延迟处理
                    req_obj.filter_mark = True
                    continue
                else:
                    finished_reqs.append(req_obj)
                    continue

            if req_obj.wait_pause:
                wait_pause_reqs.append(req_obj)
                continue

            if req_obj.paused:
                paused_reqs.append(req_obj)
                continue

            if no_decode:
                is_decode = False
            else:
                is_decode = req_obj.cur_kv_len + 1 == req_obj.get_cur_total_len()
                if is_decode and strict_prefill and req_obj.cur_kv_len + 1 == req_obj.shm_req.input_len:
                    is_decode = False

            if is_decode:
                _, alloc_token_num = req_obj.decode_need_token_num()
                # page_size 较小时，decode 会频繁触发 KV 内存分配。此处额外预申请不超过 8 个 token，
                # 并将数量向下对齐到 page_size 的整数倍，以减少 alloc 调用次数并保持分页分配约束。
                if alloc_token_num > 0 and self.args.page_size < 8:
                    alloc_token_num += 8 // self.args.page_size * self.args.page_size
                if alloc_token_num <= can_alloc_token_num:
                    self._alloc_req_kv_mem(req_obj, alloc_token_num, no_blcoking_copy=True)
                    decode_reqs.append(req_obj)
                    can_alloc_token_num -= alloc_token_num
                else:
                    if wait_pause_count < pause_max_req_num:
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

                remaining = self.batch_max_tokens - prefill_tokens
                if no_decode and remaining == 0 and req_obj.cur_kv_len < req_obj.shm_req.input_len:
                    continue

                # 计算预算按本轮实际处理的 token 数累计，KV 预算按需要额外分配的页容量扣减。
                token_num, alloc_token_num = req_obj.prefill_need_token_num(
                    is_chuncked_prefill=not self.disable_chunked_prefill
                )
                chunk_end = None
                if token_num > remaining:
                    if not (
                        no_decode
                        and not self.disable_chunked_prefill
                        and remaining >= self.args.page_size
                        and not partial_chunk_scheduled
                        and req_obj.shm_req.input_len > self.args.chunked_prefill_size
                    ):
                        continue
                    policy = self.prefill_queue_strategy
                    if req_obj.cur_kv_len == 0:
                        fitted = req_obj.fit_prefill_chunk(remaining, can_alloc_token_num)
                    elif isinstance(policy, CacheSRPTPrefillStrategy):
                        fitted = policy.fit_continuation(
                            req_obj, remaining, can_alloc_token_num, g_infer_context.backend.model.prefill_replay_window
                        )
                    elif isinstance(policy, HRRNResumePrefillStrategy) and policy.can_fit_overdue_resume(req_obj):
                        fitted = req_obj.fit_prefill_chunk(remaining, can_alloc_token_num)
                    else:
                        continue
                    if fitted is None:
                        continue
                    chunk_end, token_num, alloc_token_num = fitted
                # Last check on the page-rounded allocation. An acknowledged
                # tail is unavailable to this request until Router restores it.
                if no_decode and getattr(req_obj.shm_req, "pd_stage_ack", 0) > 0:
                    end = req_obj.shm_req.pd_stage_end
                    if end > 0 and req_obj.hold_kv_len + alloc_token_num > end:
                        req_obj.shm_req.pd_stage_waiting = True
                        continue
                if alloc_token_num <= can_alloc_token_num:
                    self._alloc_req_kv_mem(req_obj, alloc_token_num, no_blcoking_copy=True)
                    if chunk_end is not None:
                        req_obj.prefill_chunk_end = chunk_end
                        partial_chunk_scheduled = True
                        if req_obj.cur_kv_len > 0 and isinstance(policy, HRRNResumePrefillStrategy):
                            policy.record_overdue_resume_fit(req_obj, chunk_end, token_num, remaining)
                    if probe.ROOT and no_decode:
                        probe.mark(req_obj.req_id, "selected_tokens", token_num)
                    prefill_tokens += token_num
                    prefill_reqs.append(req_obj)
                    can_alloc_token_num -= alloc_token_num
                else:
                    if wait_pause_count < pause_max_req_num:
                        req_obj.wait_pause = True
                        wait_pause_count += 1

        # 先由控制器确定请求需要写入的缓存层级。
        cache_controller = g_infer_context.cache_placement_controller
        new_finished_reqs = [req for req in finished_reqs if req.cpu_cache_task_status.is_not_started()]
        cache_controller.set_req_cache_way(new_finished_reqs)
        if self.args.enable_cpu_cache:
            true_finished_reqs = self.multi_level_cache_module.offload_finished_reqs_to_cpu_cache(
                finished_reqs=finished_reqs
            )
        else:
            true_finished_reqs = finished_reqs

        g_infer_context.filter_reqs(finished_reqs=true_finished_reqs)
        g_infer_context.pause_reqs(wait_pause_reqs, is_master_in_dp=self.is_master_in_dp)

        if recover_paused:
            g_infer_context.recover_paused_reqs(
                paused_reqs=paused_reqs,
                is_master_in_dp=self.is_master_in_dp,
            )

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

        return prefill_reqs, decode_reqs, prefill_tokens

    # 一些可以复用的通用功能函数
    def _pre_post_handle(self, run_reqs: List[InferReq], is_chuncked_mode: bool) -> List[InferReqUpdatePack]:
        update_func_objs: List[InferReqUpdatePack] = []
        cpu_store_reqs = [] if self.args.enable_cpu_cache and self.is_deepseek_v4 and self.is_master_in_dp else None
        # 通用状态预先填充
        is_master_in_dp = self.is_master_in_dp
        for req_obj in run_reqs:
            req_obj: InferReq = req_obj
            if cpu_store_reqs is not None and req_obj.cur_kv_len < req_obj.shm_req.input_len:
                cpu_store_reqs.append(req_obj)
            if is_chuncked_mode:
                new_kv_len = req_obj.get_chuncked_input_token_len()
                if req_obj.prefill_chunk_end is not None:
                    del req_obj.prefill_chunk_end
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
        if cpu_store_reqs:
            self.multi_level_cache_module.store_completed_prefill_pages(
                reqs=cpu_store_reqs, producer_stream=g_infer_context.get_overlap_stream()
            )
        return update_func_objs

    # 一些可以复用的通用功能函数
    def _post_handle(
        self,
        run_reqs: List[InferReq],
        next_token_ids: torch.Tensor,
        next_token_logprobs: torch.Tensor,
        next_token_ranks: torch.Tensor,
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

        for req_obj, next_token_id, next_token_logprob, next_token_rank, pack in zip(
            run_reqs, next_token_ids, next_token_logprobs, next_token_ranks, run_reqs_update_packs
        ):
            req_obj: InferReq = req_obj
            pack: InferReqUpdatePack = pack
            pack.handle(
                next_token_id=next_token_id,
                next_token_logprob=next_token_logprob,
                next_token_rank=int(next_token_rank),
                eos_ids=self.eos_id,
                is_master_in_dp=self.is_master_in_dp,
                extra_post_req_handle_func=extra_post_req_handle_func,
                pd_prefill_chunked_handle_func=pd_prefill_chunked_handle_func,
            )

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
        next_token_ids, next_token_logprobs = sample(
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
        return next_token_ids, next_token_ids_cpu, next_token_logprobs_cpu, next_token_ranks_cpu

    def _dp_all_reduce_req_presence(
        self,
        prefill_reqs: List[InferReq],
        decode_reqs: List[InferReq],
        allow_early_target: bool,
        verify_rows: int = 0,
    ) -> tuple[bool, bool, bool]:
        """
        Return whether any DP rank has prefill or decode requests.

        Request counts originate on the CPU and the scheduler only needs their
        global presence. Keep this control-plane collective on the CPU so it can
        overlap the previous CUDA graph instead of synchronizing that graph back
        to the host every decode step.
        """
        self.dp_control_tensor[0] = bool(prefill_reqs)
        # MAX already carries global decode presence. A positive row count also
        # advertises the busiest queued target without a second collective.
        self.dp_control_tensor[1] = (verify_rows or 1) if decode_reqs else 0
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

    def preload_prompt_cache_kv_buffer(self, model_cfg):
        self.logger.info("Preload prompt cache kv buffer.")
        cur_rank = dist.get_rank()
        prompt_cache_kv_buffer_path = os.path.join(
            self.weight_dir, model_cfg["prompt_cache_kv_buffer"][f"rank_{cur_rank}"]
        )
        page_size = self.args.page_size
        intact_kv_len = len(model_cfg["prompt_cache_token_ids"]) // page_size * page_size
        if intact_kv_len == 0:
            return

        prompt_cache_kv_buffer = torch.load(prompt_cache_kv_buffer_path, weights_only=True, map_location="cpu")
        prompt_cache_kv_buffer = {name: buffer[:, :intact_kv_len] for name, buffer in prompt_cache_kv_buffer.items()}
        intact_kv_index = self.radix_cache.mem_manager.alloc(intact_kv_len)
        self.radix_cache.mem_manager.load_index_kv_buffer(intact_kv_index, prompt_cache_kv_buffer)
        intact_token_ids = torch.tensor(
            model_cfg["prompt_cache_token_ids"][:intact_kv_len], dtype=torch.int64, device="cpu"
        )
        self.radix_cache.insert(intact_token_ids, intact_kv_index)
        self.radix_cache.match_prefix(intact_token_ids, update_refs=True)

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
