import os

# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import gc
import copy
import math
import json
import time
from contextlib import contextmanager
import torch
import torch.nn.functional as F
import triton
from typing import final, List
from tqdm import tqdm

from lightllm.common.basemodel.layer_weights.hf_load_utils import load_hf_weights
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.kv_cache_mem_manager import MemoryManager
from lightllm.common.kv_cache_mem_manager.mem_utils import select_mem_manager_class
from lightllm.common.req_manager import ReqManager
from lightllm.common.build_utils import repair_config
from lightllm.common.basemodel.triton_kernel.copy_kv_index_to_req import (
    select_kv_index_from_req,
    select_kv_index_from_req_prefill,
)
from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager
from lightllm.common.basemodel.cuda_graph import CudaGraph
from lightllm.common.basemodel.prefill_cuda_graph import PrefillCudaGraph
from lightllm.common.quantization import Quantcfg
from lightllm.common.basemodel.triton_kernel.gather_token_id import gather_token, gather_token_prefill_decode_mixed
from lightllm.utils.log_utils import init_logger
from lightllm.utils.dist_utils import get_dp_world_size
from lightllm.utils.profile_max_tokens import profile_mtp_weight_memory
from lightllm.utils.envs_utils import (
    get_env_start_args,
    get_llm_data_type,
    get_added_mtp_kv_layer_num,
)
from lightllm.distributed.communication_op import dist_group_manager
from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput, PostLayerOutput
from lightllm.common.basemodel.hidden_collector import (
    NoopHiddenCollector,
)
from lightllm.common.basemodel.mtp_manager import MtpManager
from lightllm.utils.custom_kernel_utis import pad2dim_tensor_to_new_batch, pad_decode_metadata
from lightllm.utils.envs_utils import set_model_init_status
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneKernelType
from lightllm.utils.infer_utils import post_empty_cache
from lightllm.utils.torch_memory_saver_utils import (
    TorchMemorySaverWrapper,
    MemoryTag,
)
from .attention import get_prefill_att_backend_class, get_decode_att_backend_class
from .attention import BaseAttBackend
from lightllm.common.weight_cache import is_preloading_weights, validate_weight_cache, WeightCacheClient

logger = init_logger(__name__)

torch.backends.cudnn.enabled = True


class TpPartBaseModel:
    is_mtp_draft_model = False
    token_lookback_depth = 0
    prefill_replay_window = 0
    decode_autotune_kernel_type = AutotuneKernelType.DECODE_ATTENTION

    # weight class
    pre_and_post_weight_class = None
    transformer_weight_class = None

    # infer class
    pre_layer_infer_class = None
    post_layer_infer_class = None
    transformer_layer_infer_class = None

    # infer state class
    infer_state_class = InferStateInfo

    def __init__(self, kvargs):
        self.args = get_env_start_args()
        self.eplb_manager = None
        self.ep_balance_monitor = None
        self.run_mode = kvargs["run_mode"]
        self.weight_dir_ = kvargs["weight_dir"]
        self.max_total_token_num = kvargs["max_total_token_num"]
        self.batch_max_tokens = kvargs.get("batch_max_tokens", None)
        self.load_way = kvargs.get("load_way", "HF")
        self.weight_dict = kvargs.get("weight_dict", None)
        self.finetune_config = kvargs.get("finetune_config", None)
        self.max_req_num = kvargs.get("max_req_num", 1000)
        self.max_seq_length = kvargs.get("max_seq_length", 1024 * 5)
        self.return_all_prompt_logics = kvargs.get("return_all_prompt_logics", False)
        self.data_type = get_llm_data_type()
        self.graph_max_batch_size = kvargs.get("graph_max_batch_size", 16)
        if self.args.enable_decode_microbatch_overlap:
            self.graph_max_batch_size //= 2
        self.mtp_manager = MtpManager.get_instance()
        self.graph_max_batch_size *= self.mtp_manager.get_decode_tokens_per_request(self.is_mtp_draft_model)

        self.graph_max_len_in_batch = kvargs.get("graph_max_len_in_batch", 8192)
        self.disable_cudagraph = kvargs.get("disable_cudagraph", False)
        self.quant_type = kvargs.get("quant_type", "none")
        self.quant_cfg_path = kvargs.get("quant_cfg", None)
        self.expert_dtype = kvargs.get("expert_dtype", None)
        self.mem_fraction = kvargs.get("mem_fraction", 0.9)
        self.tp_world_size_ = get_dp_world_size()
        self.enable_tpsp_mix_mode = get_env_start_args().enable_tpsp_mix_mode
        self.graph_max_batch_size = self._align_decode_batch_size(self.graph_max_batch_size)

        self.torch_memory_saver = TorchMemorySaverWrapper(self.args.enable_torch_memory_saver)
        self.prefill_graph: PrefillCudaGraph = None

        self._init_config()
        self._verify_must()
        self._verify_params()
        self._init_quant()

        self.weight_cache_client = None
        if self.args.weight_cache_dir:
            validate_weight_cache(self)
            if not is_preloading_weights():
                self.weight_cache_client = (
                    self.main_model.weight_cache_client if self.is_mtp_draft_model else WeightCacheClient(self.args)
                )

        enable_weight_cpu_backup = self.args.enable_weight_cpu_backup
        with self._startup_stage("weight_objects"):
            with profile_mtp_weight_memory(self):
                with self.torch_memory_saver.region(tag=MemoryTag.WEIGHT, enable_cpu_backup=enable_weight_cpu_backup):
                    if self.weight_cache_client is None:
                        self._init_weights()
                    else:
                        with self.weight_cache_client.initialize_model():
                            self._init_weights()
                        self.weight_cache_client.bind_model(self)
        if is_preloading_weights():
            self.load_weights(self.weight_dict)
            return
        with self._startup_stage("request_state_and_kv_capacity"):
            with self.torch_memory_saver.region(tag=MemoryTag.KV_CACHE):
                self._init_req_manager()
                self._init_mem_manager()

        # Qwen3.5 等 linear attention 模型会在 req_manager 中保存大量运行时 state。先初始化
        # req_manager、再初始化 mem_manager，可以让 KV cache 显存评估包含这些 state 的实际占用；
        # 因此 req_manager 创建时暂不传入 mem_manager，需要在两者初始化完成后再进行绑定。
        self.req_manager.bind_mem_manager(self.mem_manager)
        self._check_mem_size()
        self._init_infer_layer()
        self._init_some_value()
        with self._startup_stage("custom_state"):
            self._init_custom()
        with self._startup_stage("checkpoint_load_and_host_mapping"):
            if self.weight_cache_client is None:
                self.load_weights(self.weight_dict)
            else:
                self._finalize_resident_weights()
        # Host registration may overlap construction and loading, but CUDA's
        # global capture mode forbids registration concurrent with graph/autotune
        # warmup. The worker that owns the host pool supplies this readiness gate.
        if kvargs.get("wait_for_host_memory") is not None:
            with self._startup_stage("host_memory_ready"):
                kvargs["wait_for_host_memory"]()

        self._init_att_backend()
        self._init_att_backend1()

        logger.info(f"use prefill att backend: {self.prefill_att_backend.__class__.__name__}")
        logger.info(f"use decode att backend: {self.decode_att_backend.__class__.__name__}")
        if self.prefill_att_backend1 is not None:
            logger.info(f"use prefill att backend1: {self.prefill_att_backend1.__class__.__name__}")
            logger.info(f"use decode att backend1: {self.decode_att_backend1.__class__.__name__}")

        self._init_hidden_collector()
        with self._startup_stage("autotune"):
            self._autotune_warmup()
        with self._startup_stage("kernel_warmup"):
            self._kernel_warmup()
        self._init_padded_req()
        with self._startup_stage("decode_graph"):
            self._init_cudagraph()
        with self._startup_stage("prefill_graph"):
            self._init_prefill_cuda_graph()
        with self._startup_stage("max_length_check"):
            self._check_max_len_infer()
        torch.cuda.empty_cache()
        set_model_init_status(True)
        return

    @contextmanager
    def _startup_stage(self, stage):
        # Host wall time only: do not insert a device synchronization or change
        # memory evaluation/initialization ordering for timing instrumentation.
        identity = f"rank={os.environ.get('LIGHTLLM_GLOBAL_RANK')} draft={self.is_mtp_draft_model} stage={stage}"
        started = time.monotonic()
        logger.info(f"model_startup begin {identity}")
        try:
            yield
        except BaseException:
            logger.exception(f"model_startup failed {identity} wall_seconds={time.monotonic() - started:.3f}")
            raise
        logger.info(f"model_startup complete {identity} wall_seconds={time.monotonic() - started:.3f}")

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = json.load(json_file)
        # rename keys
        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        return

    @final
    def _verify_must(self):
        assert self.config["num_attention_heads"] % self.tp_world_size_ == 0
        return

    def _verify_params(self):
        assert self.load_way == "HF", "only support HF format weights"
        assert self.config["num_key_value_heads"] % self.tp_world_size_ == 0
        return

    def _init_quant(self):
        self.quant_cfg = Quantcfg(
            self.config,
            self.quant_type,
            self.quant_cfg_path,
            self.expert_dtype,
            enable_ep_moe=self.args.enable_ep_moe,
            ep_moe_backend=self.args.ep_moe_backend,
        )
        logger.info(f"Initial quantization. " f"The default quantization method is {self.quant_cfg.quant_type}")

    def _init_weights(self, start_layer_index=0):
        self.pre_post_weight = self.pre_and_post_weight_class(self.data_type, network_config=self.config)
        self.trans_layers_weight = [
            self.transformer_weight_class(
                i,
                self.data_type,
                network_config=self.config,
                quant_cfg=self.quant_cfg,
            )
            for i in range(start_layer_index, start_layer_index + self.config["n_layer"])
        ]
        return

    def load_weights(self, weight_dict: dict):
        assert weight_dict is None or isinstance(weight_dict, dict), "weight_dict must be a dict or None"
        load_hf_weights(
            data_type=self.data_type,
            weight_dir=self.weight_dir_,
            pre_post_layer=self.pre_post_weight,
            transformer_layer_list=self.trans_layers_weight,
            weight_dict=weight_dict,
            weight_key_filter=self._filter_hf_weight_keys,
        )
        self.pre_post_weight.verify_load()
        [weight.verify_load() for weight in self.trans_layers_weight]
        return

    def _filter_hf_weight_keys(self, keys):
        return keys

    def named_weights(self):
        layers = [
            ("pre_post", self.pre_post_weight),
            *((f"layers.{index}", layer) for index, layer in enumerate(self.trans_layers_weight)),
        ]
        return {
            f"{prefix}.{name}": weight for prefix, layer in layers for name, weight in layer.named_weights().items()
        }

    def named_resident_weights(self):
        return {name: weight for name, weight in self.named_weights().items() if weight.supports_resident_cache}

    def _finalize_resident_weights(self):
        self.pre_post_weight.verify_load()
        for layer in self.trans_layers_weight:
            layer.verify_load()

    def _init_mem_manager(self):
        assert self.config["num_attention_heads"] % self.tp_world_size_ == 0
        self.mem_manager: MemoryManager = select_mem_manager_class()(
            self.max_total_token_num,
            dtype=self.data_type,
            head_num=self.config["num_attention_heads"] // self.tp_world_size_,
            head_dim=self.config["n_embed"] // self.config["num_attention_heads"],
            layer_num=self.config["n_layer"] + get_added_mtp_kv_layer_num(),
            mem_fraction=self.mem_fraction,
        )
        return

    def _check_mem_size(self):
        self.max_total_token_num = self.mem_manager.size

        assert (
            self.max_total_token_num > self.batch_max_tokens
        ), "max_total_token_num must be greater than batch_max_tokens"

        # 非个人性能模式下，需要保证 max_seq_length 小于等于 max_total_token_num,
        # 这样才能得到完整的上下文长度的支持。个人模式主要是私有化场景，显卡显存不是
        # 特别大，可能能分配的 kv 容量有限，无法支持 max_seq_length 的推理。所以个人模式下
        # 可以适当放宽这个限制，不做这个校验。
        if self.args.performance_mode != "personal":
            assert self.max_seq_length <= self.max_total_token_num, (
                f"max_total_token_num must be >= max_seq_length, "
                f"got max_total_token_num={self.max_total_token_num}, "
                f"max_seq_length={self.max_seq_length}. "
                f"Try set --max_req_total_len a smaller value < {self.max_total_token_num}."
            )

        return

    def _init_req_manager(self):
        create_max_seq_len = 0

        if self.batch_max_tokens is not None:
            create_max_seq_len = max(create_max_seq_len, self.batch_max_tokens)
        if self.max_seq_length is not None:
            create_max_seq_len = max(create_max_seq_len, self.max_seq_length)

        self.req_manager = ReqManager(self.max_req_num, create_max_seq_len, None)
        return

    def _init_infer_layer(self, start_layer_index=0):
        self.pre_infer = self.pre_layer_infer_class(network_config=self.config)
        self.post_infer = self.post_layer_infer_class(network_config=self.config)
        self.layers_infer = [
            self.transformer_layer_infer_class(i, network_config=self.config)
            for i in range(start_layer_index, start_layer_index + self.config["n_layer"])
        ]
        return

    def _init_some_value(self):
        # Dealing with head_dim_!=n_embed // num_attention_heads scenarios, such as mistral 13B
        head_dim_ = self.config["n_embed"] // self.config["num_attention_heads"]
        self.head_dim_ = self.config.get("head_dim", head_dim_)
        self.tp_k_head_num_ = self.config["num_key_value_heads"] // self.tp_world_size_
        self.tp_v_head_num_ = self.tp_k_head_num_
        self.layers_num = self.config["n_layer"]
        self.vocab_size = self.config["vocab_size"]
        return

    def _init_att_backend(self):
        self.prefill_att_backend: BaseAttBackend = get_prefill_att_backend_class(index=0)(model=self)
        self.decode_att_backend: BaseAttBackend = get_decode_att_backend_class(index=0)(model=self)
        return

    def _init_att_backend1(self):
        # self.prefill_att_backend1 是给后续有模型支持不同层用不同的att模块时，保留的扩展。
        self.prefill_att_backend1: BaseAttBackend = None
        self.decode_att_backend1: BaseAttBackend = None
        return

    def _align_decode_batch_size(self, batch_size: int) -> int:
        alignment = self.mtp_manager.get_decode_batch_alignment(self.is_mtp_draft_model)
        if self.args.enable_tpsp_mix_mode:
            alignment = math.lcm(alignment, self.tp_world_size_)
        return triton.cdiv(batch_size, alignment) * alignment

    def _init_cudagraph(self):
        # When graph covers the configured request length, it must also cover MTP's internal token margin.
        if self.args.mtp_mode is not None and self.graph_max_len_in_batch >= self.args.max_req_total_len:
            self.graph_max_len_in_batch = max(self.graph_max_len_in_batch, self.max_seq_length)

        decode_tokens_per_request = self.mtp_manager.get_decode_tokens_per_request(self.is_mtp_draft_model)
        cuda_graph_grow_step_size = self.mtp_manager.get_decode_batch_alignment(self.is_mtp_draft_model)
        self.graph = (
            None
            if self.disable_cudagraph
            else CudaGraph(
                batch_step_size_before_split=cuda_graph_grow_step_size,
                split_batch_size=self.args.graph_split_batch_size * decode_tokens_per_request,
                batch_step_size_after_split=self.args.graph_grow_step_size * cuda_graph_grow_step_size,
                max_batch_size=self.graph_max_batch_size,
                max_len_in_batch=self.graph_max_len_in_batch,
                tp_world_size=self.tp_world_size_,
                capture_infer_cost=self.args.mtp_dynamic_verify,
                autotune_kernel_type=self.decode_autotune_kernel_type,
                # Target logits/hidden are consumed before the DSpark graph reuses its pool.
                mempool=(
                    self.main_model.graph.mempool
                    if self.is_mtp_draft_model
                    and self.args.mtp_mode == "dspark"
                    and not self.args.enable_decode_microbatch_overlap
                    else None
                ),
            )
        )
        if self.graph is not None:
            if get_env_start_args().enable_decode_microbatch_overlap:
                self.graph.warmup_overlap(self)
            else:
                self.graph.warmup(self)

    def _init_prefill_cuda_graph(self):
        # Draft models use self.run_mode="normal" even when the node is decode-only.
        self.prefill_graph = (
            None
            if not get_env_start_args().enable_prefill_cudagraph
            else PrefillCudaGraph(decode_cuda_graph=self.graph, tp_world_size=self.tp_world_size_)
        )
        if self.prefill_graph is not None:
            if get_env_start_args().enable_prefill_microbatch_overlap:
                self.prefill_graph.warmup_overlap(self)
            else:
                self.prefill_graph.warmup(self)

    def get_mtp_kv_commit_infer_costs(self):
        # Ordinary draft models commit target rows with a full forward pass.
        return self.graph.infer_cost_ms_by_batch_size if self.graph is not None else {}

    def _init_custom(self):
        pass

    @staticmethod
    def _run_node_local_sharded_warmup(phase1_fn, phase2_fn, label: str):
        """Run phase-1 local compiles, sync local peers over node Gloo group with error propagation, then phase-2."""
        from lightllm.distributed.communication_op import dist_group_manager
        from lightllm.utils.dist_utils import get_node_world_size

        node_group = getattr(dist_group_manager, "node_gloo_group", None)
        node_world_size = get_node_world_size() if torch.distributed.is_initialized() else 1
        phase1_err = None
        try:
            phase1_fn()
        except BaseException as exc:
            phase1_err = exc
        if node_world_size > 1:
            group_size = node_world_size if node_group is not None else torch.distributed.get_world_size()
            errors = [None] * group_size
            torch.distributed.all_gather_object(
                errors,
                repr(phase1_err) if phase1_err is not None else None,
                group=node_group,
            )
            if phase1_err is not None:
                raise phase1_err
            if any(errors):
                raise RuntimeError(f"{label} failed on local peer: {errors}")
        elif phase1_err is not None:
            raise phase1_err
        phase2_fn()

    def _warm_sm90_fp8_weights(self, weights, max_m: int, max_moe_grouped_m: int = 4096):
        """Warm SM90 FP8 dense and MoE grouped GEMM shapes, sharding compiles across local ranks."""
        from lightllm.common.basemodel.layer_weights.meta_weights import FusedMoeWeight, MMWeightTpl
        from lightllm.common.quantization.deepgemm import DeepGEMMFP8w8a8B128QuantizationMethod
        from lightllm.utils.device_utils import is_sm90_gpu
        from lightllm.utils.dist_utils import get_current_rank_in_node, get_node_world_size

        if self.args.run_mode != "prefill" or not is_sm90_gpu():
            return 0, 0

        dense_seen = set()
        dense_items = []
        moe_seen = set()
        moe_items = []
        for weight in weights:
            if weight is None:
                continue
            if isinstance(weight, MMWeightTpl) and type(weight.quant_method) is DeepGEMMFP8w8a8B128QuantizationMethod:
                key = (weight.mm_param.weight.shape, weight.data_type_)
                if key not in dense_seen:
                    dense_seen.add(key)
                    dense_items.append((weight.quant_method, weight.mm_param, weight.data_type_))
            elif (
                isinstance(weight, FusedMoeWeight)
                and type(weight.quant_method) is DeepGEMMFP8w8a8B128QuantizationMethod
                and getattr(weight.quant_method, "mega_moe_mma_type", None) is None
            ):
                for pack in (getattr(weight, "w13", None), getattr(weight, "w2", None)):
                    if pack is None or getattr(pack, "weight", None) is None or pack.weight.ndim != 3:
                        continue
                    key = (pack.weight.shape, weight.data_type_)
                    if key not in moe_seen:
                        moe_seen.add(key)
                        moe_items.append((weight.quant_method, pack, weight.data_type_))

        if not dense_items and not moe_items:
            return 0, 0

        from lightllm.distributed.communication_op import dist_group_manager

        node_world_size = get_node_world_size() if torch.distributed.is_initialized() else 1
        use_sharding = node_world_size > 1 and getattr(dist_group_manager, "node_gloo_group", None) is not None
        if not use_sharding:
            for quant_method, pack, dtype in dense_items:
                quant_method.warmup(pack, max_m, dtype)
            for quant_method, pack, dtype in moe_items:
                quant_method.warmup_moe_grouped(pack, max_moe_grouped_m, dtype)
        else:
            rank_in_node = get_current_rank_in_node()
            dense_lengths = DeepGEMMFP8w8a8B128QuantizationMethod.warmup_lengths(max_m)
            dense_mine = dense_lengths[rank_in_node::node_world_size]
            dense_rest = [m for i, m in enumerate(dense_lengths) if i % node_world_size != rank_in_node]
            moe_plan = []
            for quant_method, pack, dtype in moe_items:
                moe_lengths = quant_method.moe_grouped_warmup_lengths(max_moe_grouped_m)
                moe_mine = moe_lengths[rank_in_node::node_world_size]
                moe_rest = [m for i, m in enumerate(moe_lengths) if i % node_world_size != rank_in_node]
                moe_plan.append((quant_method, pack, dtype, moe_mine, moe_rest))

            def _phase1():
                for quant_method, pack, dtype in dense_items:
                    quant_method._warmup_dense_lengths(pack, max_m, dtype, dense_mine)
                for quant_method, pack, dtype, moe_mine, _ in moe_plan:
                    quant_method.warmup_moe_grouped(pack, max_moe_grouped_m, dtype, lengths=moe_mine)

            def _phase2():
                for quant_method, pack, dtype in dense_items:
                    quant_method._warmup_dense_lengths(pack, max_m, dtype, dense_rest)
                for quant_method, pack, dtype, _, moe_rest in moe_plan:
                    quant_method.warmup_moe_grouped(pack, max_moe_grouped_m, dtype, lengths=moe_rest)

            self._run_node_local_sharded_warmup(_phase1, _phase2, "SM90 FP8 kernel warmup")

        if dense_items or moe_items:
            logger.info(
                "Warmed %s SM90 FP8 dense GEMM shapes through %s rows and %s MoE grouped shapes through %s rows",
                len(dense_items),
                max_m,
                len(moe_items),
                max_moe_grouped_m,
            )
        return len(dense_items), len(moe_items)

    def _kernel_warmup(self):
        """Warm model-specific kernels before CUDA graph capture."""
        from lightllm.utils.device_utils import is_sm90_gpu

        if self.args.run_mode != "prefill" or not is_sm90_gpu():
            return
        if not hasattr(self, "trans_layers_weight") or not hasattr(self, "batch_max_tokens"):
            return
        self._warm_sm90_fp8_weights(self.named_weights().values(), self.batch_max_tokens)

    def _init_hidden_collector(self):
        self.hidden_collector_prototype = self.mtp_manager.create_hidden_collector(model=self)

    @torch.no_grad()
    def forward(self, model_input: ModelInput):
        model_input.to_cuda()

        if model_input.is_prefill:
            model_output = self._prefill(model_input)
            self._after_prefill()
            return model_output
        return self._decode(model_input)

    def _after_prefill(self):
        if self.ep_balance_monitor is not None:
            self.ep_balance_monitor.record_prefill_round()
        if self.eplb_manager is not None:
            self.eplb_manager.step()

    def _select_mem_indexes(self, model_input: ModelInput):
        if model_input.is_prefill:
            return select_kv_index_from_req_prefill(
                req_to_token_indexs=self.req_manager.req_to_token_indexs,
                b_req_idx=model_input.b_req_idx,
                b_seq_len=model_input.b_seq_len,
                b_ready_cache_len=model_input.b_ready_cache_len,
                b_start_loc=model_input.b_prefill_start_loc,
                max_q_seq_len=model_input.max_q_seq_len,
                token_num=model_input.input_ids.shape[0],
            )
        return select_kv_index_from_req(
            req_to_token_indexs=self.req_manager.req_to_token_indexs,
            b_req_idx=model_input.b_req_idx,
            b_seq_len=model_input.b_seq_len,
        )

    def _create_inferstate(self, model_input: ModelInput, microbatch_index: int = 0):
        infer_state = self.infer_state_class()
        infer_state.hidden_collector = self.hidden_collector_prototype.new_instance()
        infer_state.input_ids = model_input.input_ids
        infer_state.is_prefill = model_input.is_prefill
        infer_state.is_draft_model = self.is_mtp_draft_model
        infer_state.return_all_prompt_logics = self.return_all_prompt_logics
        infer_state.batch_size = model_input.batch_size
        infer_state.total_token_num = model_input.total_token_num
        infer_state.max_q_seq_len = model_input.max_q_seq_len
        infer_state.max_kv_seq_len = model_input.max_kv_seq_len
        infer_state.max_cache_len = model_input.max_cache_len
        assert model_input.b_req_idx.shape[0] == model_input.b_seq_len.shape[0]
        infer_state.b_req_idx = model_input.b_req_idx
        infer_state.b_seq_len = model_input.b_seq_len
        infer_state.b_mtp_index = model_input.b_mtp_index
        infer_state.b_position_delta = model_input.b_position_delta
        if model_input.is_prefill:
            if model_input.b_ready_cache_len is not None:
                infer_state.b_ready_cache_len = model_input.b_ready_cache_len
            else:
                infer_state.b_ready_cache_len = torch.zeros_like(input=infer_state.b_seq_len)
        else:
            infer_state.b_shared_seq_len = model_input.b_shared_seq_len
            infer_state.b_shared_radix_node_id = model_input.b_shared_radix_node_id

        infer_state.multimodal_params = model_input.multimodal_params

        infer_state.mem_manager = self.mem_manager
        infer_state.req_manager = self.req_manager

        infer_state.mem_index = self._select_mem_indexes(model_input)
        infer_state.b_prefill_commit_start = model_input.b_prefill_commit_start
        infer_state.microbatch_index = microbatch_index
        infer_state.dist_group = dist_group_manager.get_group(microbatch_index)

        # 特殊模型，特殊模式的特定变量初始化操作。
        infer_state.mtp_draft_input_hiddens = model_input.mtp_draft_input_hiddens

        if infer_state.is_prefill:
            infer_state.prefill_att_state = self.prefill_att_backend.create_att_prefill_state(infer_state=infer_state)
            if self.prefill_att_backend1 is not None:
                infer_state.prefill_att_state1 = self.prefill_att_backend1.create_att_prefill_state(
                    infer_state=infer_state
                )
        else:
            infer_state.decode_att_state = self.decode_att_backend.create_att_decode_state(infer_state=infer_state)
            if self.decode_att_backend1 is not None:
                infer_state.decode_att_state1 = self.decode_att_backend1.create_att_decode_state(
                    infer_state=infer_state
                )

        return infer_state

    def _create_padded_decode_model_input(self, model_input: ModelInput, new_batch_size: int):
        if model_input.batch_size == new_batch_size:
            return model_input

        assert model_input.batch_size <= new_batch_size

        padded_batch_size = new_batch_size - model_input.batch_size
        new_model_input = copy.copy(model_input)
        new_model_input.batch_size = new_batch_size
        new_model_input.total_token_num += padded_batch_size * 2
        new_model_input.max_kv_seq_len = max(2, model_input.max_kv_seq_len)
        (
            new_model_input.input_ids,
            new_model_input.b_req_idx,
            new_model_input.b_mtp_index,
            new_model_input.b_seq_len,
            new_model_input.b_position_delta,
            new_model_input.b_shared_seq_len,
            new_model_input.b_shared_radix_node_id,
        ) = pad_decode_metadata(
            (
                model_input.input_ids,
                model_input.b_req_idx,
                model_input.b_mtp_index,
                model_input.b_seq_len,
                model_input.b_position_delta,
                model_input.b_shared_seq_len,
                model_input.b_shared_radix_node_id,
            ),
            (1, self.req_manager.HOLD_REQUEST_ID, 0, 2, 0, 0, -1),
            new_batch_size,
        )
        new_model_input.multimodal_params = new_model_input.multimodal_params + [
            {"images": [], "audios": []} for _ in range(padded_batch_size)
        ]

        # 特殊模型，特殊模式的特殊变量的特殊 padding
        if new_model_input.mtp_draft_input_hiddens is not None:
            new_model_input.mtp_draft_input_hiddens = pad2dim_tensor_to_new_batch(
                input=new_model_input.mtp_draft_input_hiddens,
                new_batch_size=new_batch_size,
            )

        new_model_input.check_input()
        return new_model_input

    def _create_padded_prefill_model_input(self, model_input: ModelInput, new_handle_token_num: int):
        handle_token_num = model_input.input_ids.shape[0]
        if handle_token_num == new_handle_token_num:
            return model_input

        assert handle_token_num < new_handle_token_num

        padded_token_num = new_handle_token_num - handle_token_num
        assert padded_token_num > 0
        new_model_input = copy.copy(model_input)
        new_model_input.batch_size = model_input.batch_size + 1
        new_model_input.total_token_num += padded_token_num
        new_model_input.max_q_seq_len = max(padded_token_num, model_input.max_q_seq_len)
        new_model_input.max_kv_seq_len = max(padded_token_num, model_input.max_kv_seq_len)
        new_model_input.max_cache_len = max(0, model_input.max_cache_len)
        new_model_input.input_ids = F.pad(new_model_input.input_ids, (0, padded_token_num), mode="constant", value=1)
        new_model_input.b_req_idx = F.pad(
            new_model_input.b_req_idx, (0, 1), mode="constant", value=self.req_manager.HOLD_REQUEST_ID
        )
        new_model_input.b_mtp_index = F.pad(new_model_input.b_mtp_index, (0, 1), mode="constant", value=0)
        new_model_input.b_seq_len = F.pad(new_model_input.b_seq_len, (0, 1), mode="constant", value=padded_token_num)
        new_model_input.b_ready_cache_len = F.pad(new_model_input.b_ready_cache_len, (0, 1), mode="constant", value=0)
        if new_model_input.b_prefill_commit_start is not None:
            new_model_input.b_prefill_commit_start = F.pad(new_model_input.b_prefill_commit_start, (0, 1), value=0)
        new_model_input.b_is_decode_req = F.pad(new_model_input.b_is_decode_req, (0, 1), mode="constant", value=False)
        b_q_seq_len = new_model_input.b_seq_len - new_model_input.b_ready_cache_len
        new_model_input.b_prefill_start_loc = b_q_seq_len.cumsum(dim=0, dtype=torch.int32) - b_q_seq_len
        # 构建新的list, 使用 append 可能会让外面使用的数组引用发生变化，导致错误。
        new_model_input.b_prefill_has_output_cpu = [e for e in new_model_input.b_prefill_has_output_cpu] + [False]

        new_model_input.multimodal_params = [e for e in new_model_input.multimodal_params] + [
            {"images": [], "audios": []}
        ]

        # 特殊模型，特殊模式的特殊变量的特殊 padding
        if new_model_input.mtp_draft_input_hiddens is not None:
            new_model_input.mtp_draft_input_hiddens = pad2dim_tensor_to_new_batch(
                input=new_model_input.mtp_draft_input_hiddens,
                new_batch_size=new_handle_token_num,
            )

        new_model_input.check_input()
        return new_model_input

    def _create_model_output(self, post_output: PostLayerOutput, infer_state: InferStateInfo) -> ModelOutput:
        output = ModelOutput(
            logits=post_output.logits.contiguous(),
            mtp_collector=infer_state.hidden_collector.finish_output(infer_state=infer_state),
            prompt_logics=infer_state.prompt_logics,
            logits_token_ids=post_output.logits_token_ids,
        )
        return output

    def _create_unpad_decode_model_output(self, model_output: ModelOutput, origin_batch_size: int):
        padded_batch_size = model_output.logits.shape[0]
        if padded_batch_size == origin_batch_size:
            return model_output
        new_model_output = copy.copy(model_output)
        new_model_output.logits = new_model_output.logits[0:origin_batch_size]
        if new_model_output.logits_token_ids is not None:
            new_model_output.logits_token_ids = new_model_output.logits_token_ids[:origin_batch_size]
        new_model_output.mtp_collector = model_output.mtp_collector.unpad_decode(
            padded_batch_size=padded_batch_size,
            origin_batch_size=origin_batch_size,
        )
        return new_model_output

    def _create_unpad_prefill_model_output(
        self, padded_model_output: ModelOutput, origin_handle_token_num: int, origin_batch_size: int
    ):
        new_model_output = copy.copy(padded_model_output)
        # logits 始终只对应每个请求最后一个位置，移除 padding 的 req 对应的行。
        new_model_output.logits = new_model_output.logits[0:origin_batch_size]
        if new_model_output.logits_token_ids is not None:
            new_model_output.logits_token_ids = new_model_output.logits_token_ids[:origin_batch_size]
        new_model_output.mtp_collector = padded_model_output.mtp_collector.unpad_prefill(
            origin_handle_token_num=origin_handle_token_num, origin_batch_size=origin_batch_size
        )
        # prompt_logics 保存整个 prefill 阶段所有 token 位置的 logits，
        # 按实际处理的 token 数量裁剪掉 padding 部分（仅 return_all_prompt_logics 模式下非空）。
        if new_model_output.prompt_logics is not None:
            new_model_output.prompt_logics = new_model_output.prompt_logics[0:origin_handle_token_num]

        return new_model_output

    def _prefill(
        self,
        model_input: ModelInput,
    ):
        if self.args.enable_prefill_decode_mixed and model_input.input_ids.shape[0] > 0:
            gather_token_prefill_decode_mixed(
                input_ids=model_input.input_ids,
                req_to_next_token_ids=self.req_manager.req_sampling_params_manager.req_to_next_token_ids,
                b_req_idx=model_input.b_req_idx,
                b_mtp_index=model_input.b_mtp_index,
                b_is_decode_req=model_input.b_is_decode_req,
                b_prefill_start_loc=model_input.b_prefill_start_loc,
            )

        origin_handle_token_num = model_input.input_ids.shape[0]
        origin_batch_size = model_input.batch_size

        # 即使当前 DP rank 没有实际 token，也需要补出一个 dummy token 执行模型；
        # TPSP 模式再将这个实际推理数量向上对齐到 TP world size 的整数倍。
        infer_handle_token_num = max(1, origin_handle_token_num)
        if self.args.enable_tpsp_mix_mode:
            infer_handle_token_num = triton.cdiv(infer_handle_token_num, self.tp_world_size_) * self.tp_world_size_

        if self.prefill_graph is not None and self.prefill_graph.can_run(handle_token_num=infer_handle_token_num):
            infer_handle_token_num = self.prefill_graph.find_closest_graph_handle_token_num(
                handle_token_num=infer_handle_token_num
            )

        model_input = self._create_padded_prefill_model_input(
            model_input=model_input, new_handle_token_num=infer_handle_token_num
        )

        infer_state = self._create_inferstate(model_input)
        prefill_mem_indexes_ready_event = torch.cuda.Event()
        prefill_mem_indexes_ready_event.record()

        infer_state.init_some_extra_state(self)
        infer_state.init_att_state()
        model_output = self._context_forward(infer_state=infer_state)

        model_output = self._create_unpad_prefill_model_output(
            padded_model_output=model_output,
            origin_handle_token_num=origin_handle_token_num,
            origin_batch_size=origin_batch_size,
        )
        model_output.prefill_mem_indexes_ready_event = prefill_mem_indexes_ready_event
        return model_output

    def _decode(
        self,
        model_input: ModelInput,
    ) -> ModelOutput:
        if model_input.input_ids is None:
            if model_input.batch_size > 0:
                model_input.input_ids = gather_token(
                    req_to_next_token_ids=(self.req_manager.req_sampling_params_manager.req_to_next_token_ids),
                    b_req_idx=model_input.b_req_idx,
                    b_mtp_index=model_input.b_mtp_index,
                )
            else:
                # 空 DP rank 不启动 gather kernel，但仍将 input_ids 规范化为
                # CUDA 空 tensor；后续内部 padding 会为 dummy request 填入 token id 1。
                model_input.input_ids = torch.empty(
                    (0,),
                    dtype=torch.int64,
                    device=model_input.b_req_idx.device,
                )

        origin_batch_size = model_input.batch_size
        # 空 DP rank 也需要完整的 dummy verify group；TP/SP 切分不能破坏 MTP 分组。
        infer_batch_size = self._align_decode_batch_size(max(1, origin_batch_size))

        # CUDA Graph 可能继续向上对齐 batch size，并因此加入 seq_len=2 的
        # dummy request。先用最终可能出现的 KV 长度判断 graph，再统一 padding 一次。
        infer_max_kv_seq_len = max(2, model_input.max_kv_seq_len)
        use_cuda_graph = self.graph is not None and self.graph.can_run(
            batch_size=infer_batch_size,
            max_len_in_batch=infer_max_kv_seq_len,
        )
        need_capture = False
        if use_cuda_graph:
            infer_batch_size = self.graph.find_closest_graph_batch_size(batch_size=infer_batch_size)
            need_capture = self.graph.need_capture(infer_batch_size)

        model_input = self._create_padded_decode_model_input(model_input=model_input, new_batch_size=infer_batch_size)
        infer_state = self._create_inferstate(model_input)
        # attention backend 会根据执行方式准备 capture、replay 或 eager 状态，
        # 因此必须在 init_att_state 之前完成赋值。
        infer_state.is_cuda_graph_capture = need_capture
        infer_state.is_cuda_graph_replay = use_cuda_graph and not need_capture
        infer_state.init_some_extra_state(self)
        infer_state.init_att_state()

        if use_cuda_graph:
            if need_capture:
                model_output: ModelOutput = self.graph.capture_decode(self._token_forward, infer_state)
            else:
                model_output: ModelOutput = self.graph.replay(infer_state)
        else:
            model_output = self._token_forward(infer_state)

        return self._create_unpad_decode_model_output(model_output, origin_batch_size=origin_batch_size)

    @final
    def _context_forward(self, infer_state: InferStateInfo):
        input_embs = self.pre_infer.context_forward(infer_state.input_ids, infer_state, self.pre_post_weight)
        if self.args.enable_dp_prefill_balance:
            assert not self.args.enable_prefill_cudagraph, "not support now"
            infer_state.prepare_prefill_dp_balance()
            input_embs = infer_state._all_to_all_balance_get(data=input_embs)

        input_embs = self.pre_infer._tpsp_sp_split(input=input_embs, infer_state=infer_state)
        input_tensors = [input_embs]
        if Autotuner.is_autotune_warmup():
            infer_state.hidden_collector = NoopHiddenCollector()

        def prefill_func(input_tensors, _infer_state):
            hidden_collector = _infer_state.hidden_collector
            _input_embs = input_tensors[0]
            for i in range(self.layers_num):
                layer = self.layers_infer[i]
                _input_embs = layer.context_forward(_input_embs, _infer_state, self.trans_layers_weight[i])
                hidden_collector.add(
                    layer_index=i,
                    hidden=_input_embs,
                )

            return [_input_embs]

        handle_token_num = infer_state.input_ids.shape[0]

        if self.prefill_graph is not None and self.prefill_graph.can_run(handle_token_num=handle_token_num):
            finded_handle_token_num = self.prefill_graph.find_closest_graph_handle_token_num(
                handle_token_num=handle_token_num
            )
            assert finded_handle_token_num == handle_token_num
            if self.prefill_graph.need_capture(handle_token_num=finded_handle_token_num):
                output_tensors: List[torch.Tensor] = self.prefill_graph.capture_prefill(
                    prefill_func=prefill_func,
                    input_tensors=input_tensors,
                    infer_state=infer_state,
                )
            else:
                output_tensors: List[torch.Tensor] = self.prefill_graph.replay(
                    input_tensors=input_tensors, infer_state=infer_state
                )

        else:
            g_cache_manager.cache_env_in()
            output_tensors: List[torch.Tensor] = prefill_func(input_tensors, infer_state)
            g_cache_manager.cache_env_out()

        input_embs = output_tensors[0]

        last_input_embs = self.post_infer._tpsp_allgather(input=input_embs, infer_state=infer_state)
        if infer_state.need_dp_prefill_balance:
            last_input_embs = infer_state._all_to_all_unbalance_get(data=last_input_embs)

        post_output = self.post_infer.token_forward(last_input_embs, infer_state, self.pre_post_weight)
        hidden_collector = infer_state.hidden_collector
        hidden_collector.add_final_hidden(last_input_embs)
        model_output = self._create_model_output(post_output, infer_state)
        del post_output

        # 在开启使用deepep的时候，需要调用clear_deepep_buffer做资源清理，没有启用的时候
        # 该调用没有实际意义
        dist_group_manager.clear_deepep_buffer()
        return model_output

    def _token_forward(self, infer_state: InferStateInfo):
        hidden_collector = infer_state.hidden_collector
        input_ids = infer_state.input_ids
        cuda_input_ids = input_ids
        input_embs = self.pre_infer.token_forward(cuda_input_ids, infer_state, self.pre_post_weight)
        input_embs = self.pre_infer._tpsp_sp_split(input=input_embs, infer_state=infer_state)

        for i in range(self.layers_num):
            layer = self.layers_infer[i]
            input_embs: torch.Tensor = layer.token_forward(input_embs, infer_state, self.trans_layers_weight[i])
            hidden_collector.add(layer_index=i, hidden=input_embs)

        last_input_embs = self.post_infer._tpsp_allgather(input=input_embs, infer_state=infer_state)
        post_output: PostLayerOutput = self.post_infer.token_forward(
            last_input_embs, infer_state=infer_state, layer_weight=self.pre_post_weight
        )
        hidden_collector.add_final_hidden(last_input_embs)
        model_output = self._create_model_output(post_output, infer_state)
        del post_output

        # 在 cuda graph 模式下，输出需要转为 no ref tensor, 加强mem pool 的复用，降低显存的使用。
        if infer_state.is_cuda_graph_capture:
            model_output.to_no_ref_tensor()

        return model_output

    @torch.no_grad()
    def microbatch_overlap_prefill(self, model_input0: ModelInput, model_input1: ModelInput):
        """执行由调用方提前构建好的两个 prefill microbatch。"""

        for model_input in (model_input0, model_input1):
            model_input.to_cuda()
            if self.args.enable_prefill_decode_mixed and model_input.input_ids.shape[0] > 0:
                gather_token_prefill_decode_mixed(
                    input_ids=model_input.input_ids,
                    req_to_next_token_ids=(self.req_manager.req_sampling_params_manager.req_to_next_token_ids),
                    b_req_idx=model_input.b_req_idx,
                    b_mtp_index=model_input.b_mtp_index,
                    b_is_decode_req=model_input.b_is_decode_req,
                    b_prefill_start_loc=model_input.b_prefill_start_loc,
                )
        return self._microbatch_overlap_prefill_cuda(model_input0, model_input1)

    def _microbatch_overlap_prefill_cuda(self, model_input0: ModelInput, model_input1: ModelInput):
        assert self.args.enable_tpsp_mix_mode
        origin_handle_token_num0 = model_input0.input_ids.shape[0]
        origin_handle_token_num1 = model_input1.input_ids.shape[0]
        infer_handle_token_num0 = max(
            self.tp_world_size_,
            triton.cdiv(origin_handle_token_num0, self.tp_world_size_) * self.tp_world_size_,
        )
        infer_handle_token_num1 = max(
            self.tp_world_size_,
            triton.cdiv(origin_handle_token_num1, self.tp_world_size_) * self.tp_world_size_,
        )
        origin_batch_size0 = model_input0.batch_size
        origin_batch_size1 = model_input1.batch_size

        model_input0 = self._create_padded_prefill_model_input(
            model_input=model_input0, new_handle_token_num=infer_handle_token_num0
        )
        model_input1 = self._create_padded_prefill_model_input(
            model_input=model_input1, new_handle_token_num=infer_handle_token_num1
        )

        infer_state0 = self._create_inferstate(model_input0, 0)
        infer_state0.init_some_extra_state(self)
        infer_state0.init_att_state()

        infer_state1 = self._create_inferstate(model_input1, 1)
        infer_state1.init_some_extra_state(self)
        infer_state1.init_att_state()

        prefill_mem_indexes_ready_event = torch.cuda.Event()
        prefill_mem_indexes_ready_event.record()

        model_output0, model_output1 = self._overlap_tpsp_context_forward(infer_state0, infer_state1=infer_state1)

        model_output0 = self._create_unpad_prefill_model_output(
            padded_model_output=model_output0,
            origin_handle_token_num=origin_handle_token_num0,
            origin_batch_size=origin_batch_size0,
        )
        model_output1 = self._create_unpad_prefill_model_output(
            padded_model_output=model_output1,
            origin_handle_token_num=origin_handle_token_num1,
            origin_batch_size=origin_batch_size1,
        )
        # 在开启使用deepep的时候，需要调用clear_deepep_buffer做资源清理，没有启用的时候
        # 该调用没有实际意义
        dist_group_manager.clear_deepep_buffer()
        model_output0.prefill_mem_indexes_ready_event = prefill_mem_indexes_ready_event
        model_output1.prefill_mem_indexes_ready_event = prefill_mem_indexes_ready_event
        self._after_prefill()
        return model_output0, model_output1

    @torch.no_grad()
    def microbatch_overlap_decode(self, model_input0: ModelInput, model_input1: ModelInput):
        """执行由调用方提前构建好的两个 decode microbatch。"""

        for model_input in (model_input0, model_input1):
            model_input.to_cuda()
            if model_input.input_ids is None:
                if model_input.batch_size > 0:
                    model_input.input_ids = gather_token(
                        req_to_next_token_ids=(self.req_manager.req_sampling_params_manager.req_to_next_token_ids),
                        b_req_idx=model_input.b_req_idx,
                        b_mtp_index=model_input.b_mtp_index,
                    )
                else:
                    model_input.input_ids = torch.empty(
                        (0,),
                        dtype=torch.int64,
                        device=model_input.b_req_idx.device,
                    )
        return self._microbatch_overlap_decode_cuda(model_input0, model_input1)

    def _microbatch_overlap_decode_cuda(self, model_input0: ModelInput, model_input1: ModelInput):
        assert self.args.enable_tpsp_mix_mode

        origin_batch_size0 = model_input0.batch_size
        origin_batch_size1 = model_input1.batch_size
        max_len_in_batch = max(2, model_input0.max_kv_seq_len, model_input1.max_kv_seq_len)
        infer_batch_size = self._align_decode_batch_size(max(1, origin_batch_size0, origin_batch_size1))

        if self.graph is not None and self.graph.can_run(infer_batch_size, max_len_in_batch):
            infer_batch_size = self.graph.find_closest_graph_batch_size(infer_batch_size)
            need_capture = self.graph.need_capture(infer_batch_size)
            padded_model_input0 = self._create_padded_decode_model_input(model_input0, infer_batch_size)
            padded_model_input1 = self._create_padded_decode_model_input(model_input1, infer_batch_size)
            infer_state0 = self._create_inferstate(padded_model_input0, 0)
            infer_state0.is_cuda_graph_capture = need_capture
            infer_state0.is_cuda_graph_replay = not need_capture
            infer_state0.init_some_extra_state(self)
            infer_state0.init_att_state()

            infer_state1 = self._create_inferstate(padded_model_input1, 1)
            infer_state1.is_cuda_graph_capture = need_capture
            infer_state1.is_cuda_graph_replay = not need_capture
            infer_state1.init_some_extra_state(self)
            infer_state1.init_att_state()

            if need_capture:
                model_output0, model_output1 = self.graph.capture_decode(
                    self._overlap_tpsp_token_forward,
                    infer_state0,
                    infer_state1=infer_state1,
                )
            else:
                model_output0, model_output1 = self.graph.replay(
                    infer_state0,
                    infer_state1=infer_state1,
                )

            model_output0 = self._create_unpad_decode_model_output(model_output0, origin_batch_size=origin_batch_size0)
            model_output1 = self._create_unpad_decode_model_output(model_output1, origin_batch_size=origin_batch_size1)
        else:
            model_input0 = self._create_padded_decode_model_input(model_input0, infer_batch_size)
            model_input1 = self._create_padded_decode_model_input(model_input1, infer_batch_size)
            infer_state0 = self._create_inferstate(model_input0, 0)
            infer_state0.init_some_extra_state(self)
            infer_state0.init_att_state()

            infer_state1 = self._create_inferstate(model_input1, 1)
            infer_state1.init_some_extra_state(self)
            infer_state1.init_att_state()

            model_output0, model_output1 = self._overlap_tpsp_token_forward(infer_state0, infer_state1=infer_state1)
            model_output0 = self._create_unpad_decode_model_output(model_output0, origin_batch_size=origin_batch_size0)
            model_output1 = self._create_unpad_decode_model_output(model_output1, origin_batch_size=origin_batch_size1)

        return model_output0, model_output1

    @final
    def _overlap_tpsp_context_forward(self, infer_state: InferStateInfo, infer_state1: InferStateInfo):
        g_cache_manager.cache_env_in()
        hidden_collector0 = infer_state.hidden_collector
        hidden_collector1 = infer_state1.hidden_collector

        input_embs, input_embs1 = self.pre_infer.overlap_tpsp_context_forward(
            infer_state.input_ids, infer_state1.input_ids, infer_state, infer_state1, self.pre_post_weight
        )

        # 决定是否进行 dp balance 优化，可以提升dp > 1 时的 prefill 效率。
        if get_env_start_args().enable_dp_prefill_balance:
            assert not self.args.enable_prefill_cudagraph, "not support now"
            infer_state.prepare_prefill_dp_balance()
            infer_state1.prepare_prefill_dp_balance()
            input_embs = infer_state._all_to_all_balance_get(data=input_embs)
            input_embs1 = infer_state1._all_to_all_balance_get(data=input_embs1)

        input_embs = self.pre_infer._tpsp_sp_split(input=input_embs, infer_state=infer_state)
        input_embs1 = self.pre_infer._tpsp_sp_split(input=input_embs1, infer_state=infer_state1)

        for i in range(self.layers_num):
            input_embs, input_embs1 = self.layers_infer[i].overlap_tpsp_context_forward(
                input_embs, input_embs1, infer_state, infer_state1, self.trans_layers_weight[i]
            )
            hidden_collector0.add(
                layer_index=i,
                hidden=input_embs,
            )
            hidden_collector1.add(
                layer_index=i,
                hidden=input_embs1,
            )

        # 折叠模式调用完infer_state 和 infer_state1 上的hook函数后，input_embs 和 input_embs1 才具备正确的运算数据。
        infer_state.call_overlap_hook()
        infer_state1.call_overlap_hook()

        last_input_embs = self.post_infer._tpsp_allgather(input=input_embs, infer_state=infer_state)
        last_input_embs1 = self.post_infer._tpsp_allgather(input=input_embs1, infer_state=infer_state1)
        if infer_state.need_dp_prefill_balance:
            last_input_embs = infer_state._all_to_all_unbalance_get(data=last_input_embs)
            last_input_embs1 = infer_state1._all_to_all_unbalance_get(data=last_input_embs1)

        post_output, post_output1 = self.post_infer.overlap_tpsp_token_forward(
            last_input_embs, last_input_embs1, infer_state, infer_state1, self.pre_post_weight
        )
        g_cache_manager.cache_env_out()
        hidden_collector0.add_final_hidden(last_input_embs)
        hidden_collector1.add_final_hidden(last_input_embs1)
        model_output = self._create_model_output(post_output, infer_state)
        model_output1 = self._create_model_output(post_output1, infer_state1)
        del post_output, post_output1

        return model_output, model_output1

    @final
    def _overlap_tpsp_token_forward(self, infer_state: InferStateInfo, infer_state1: InferStateInfo):
        hidden_collector0 = infer_state.hidden_collector
        hidden_collector1 = infer_state1.hidden_collector
        input_embs, input_embs1 = self.pre_infer.overlap_tpsp_token_forward(
            infer_state.input_ids, infer_state1.input_ids, infer_state, infer_state1, self.pre_post_weight
        )
        input_embs = self.pre_infer._tpsp_sp_split(input=input_embs, infer_state=infer_state)
        input_embs1 = self.pre_infer._tpsp_sp_split(input=input_embs1, infer_state=infer_state1)

        for i in range(self.layers_num):
            input_embs, input_embs1 = self.layers_infer[i].overlap_tpsp_token_forward(
                input_embs, input_embs1, infer_state, infer_state1, self.trans_layers_weight[i]
            )
            hidden_collector0.add(
                layer_index=i,
                hidden=input_embs,
            )
            hidden_collector1.add(
                layer_index=i,
                hidden=input_embs1,
            )

        # 折叠模式调用完infer_state 上的hook函数后，input_embs 和 input_embs 才具备正确的运算数据。
        infer_state.call_overlap_hook()
        infer_state1.call_overlap_hook()

        last_input_embs = self.post_infer._tpsp_allgather(input=input_embs, infer_state=infer_state)
        last_input_embs1 = self.post_infer._tpsp_allgather(input=input_embs1, infer_state=infer_state1)

        post_output, post_output1 = self.post_infer.overlap_tpsp_token_forward(
            last_input_embs, last_input_embs1, infer_state, infer_state1, self.pre_post_weight
        )
        hidden_collector0.add_final_hidden(last_input_embs)
        hidden_collector1.add_final_hidden(last_input_embs1)
        model_output = self._create_model_output(post_output, infer_state)
        model_output1 = self._create_model_output(post_output1, infer_state1)
        del post_output, post_output1

        if infer_state.is_cuda_graph_capture:
            model_output.to_no_ref_tensor()
            model_output1.to_no_ref_tensor()

        return model_output, model_output1

    @final
    @torch.no_grad()
    def _check_max_len_infer(self):
        disable_check_max_len_infer = os.getenv("DISABLE_CHECK_MAX_LEN_INFER", None) is not None
        if disable_check_max_len_infer:
            logger.info("disable_check_max_len_infer is true")
            return

        # 做一次 同步
        torch.distributed.barrier()

        # 模拟最大长度进行 prefill，观察是否出现 OOM
        try:
            logger.info("begin check max_len infer")
            dummy_input_ids = torch.ones(self.batch_max_tokens, dtype=torch.int64, device="cuda")
            b_req_idx = torch.tensor([self.req_manager.alloc()], dtype=torch.int32, device="cuda")
            page_size = self.mem_manager.page_size
            alloc_token_num = triton.cdiv(len(dummy_input_ids), page_size) * page_size
            mem_indexes = self.mem_manager.alloc(alloc_token_num).cuda()
            self.req_manager.req_to_token_indexs[b_req_idx[0], : len(mem_indexes)] = mem_indexes
            b_seq_len = torch.ones(1, dtype=torch.int32, device="cuda")
            b_seq_len[:] = self.batch_max_tokens
            b_ready_cache_len = torch.zeros(1, dtype=torch.int32, device="cuda")
            b_prefill_start_loc = torch.zeros(1, dtype=torch.int32, device="cuda")
            total_token_num = self.batch_max_tokens
            b_mtp_index = torch.zeros(1, dtype=torch.int32, device="cuda")
            b_is_decode_req = torch.zeros(1, dtype=torch.bool, device="cuda")
            model_input = ModelInput(
                batch_size=1,
                total_token_num=total_token_num,
                max_q_seq_len=self.batch_max_tokens,
                max_kv_seq_len=self.batch_max_tokens,
                max_cache_len=0,
                input_ids=dummy_input_ids,
                b_req_idx=b_req_idx,
                b_seq_len=b_seq_len,
                b_mtp_index=b_mtp_index,
                b_is_decode_req=b_is_decode_req,
                is_prefill=True,
                b_ready_cache_len=b_ready_cache_len,
                b_prefill_start_loc=b_prefill_start_loc,
                b_prefill_has_output_cpu=[False],
                multimodal_params=[{"images": [], "audios": []}],
            )
            model_output = self.forward(
                model_input,
            )
            prob_out = torch.softmax(model_output.logits, dim=-1)
            del model_output
            torch.argmax(prob_out, dim=1, keepdim=True)
            prob_out = None
            self.req_manager.free_all()
            self.mem_manager.free_all()
            logger.info(f"check max_len {self.batch_max_tokens} infer ok")
        except (RuntimeError, torch.OutOfMemoryError) as e:
            logger.exception(str(e))
            exception_str = (
                "check max len infer fail, you can try:"
                "1.Set the --mem_fraction or --max_total_token_num startup parameter to a smaller value."
                "2.Set the --max_req_total_len to a smaller value."
                "3.Set the --batch_max_tokens startup parameter to a smaller value."
            )
            logger.error(exception_str)
            raise Exception(exception_str)
        torch.cuda.empty_cache()
        return

    def autotune_layers(self):
        # 控制autotune的层数，用于适配不同模型
        return self.config.get("first_k_dense_replace", 0) + 1

    def autotune_lengths(self):
        warmup_lengths = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
        if self.batch_max_tokens not in warmup_lengths:
            warmup_lengths.append(self.batch_max_tokens)
        return sorted((length for length in warmup_lengths if length <= self.batch_max_tokens), reverse=True)

    @final
    @torch.no_grad()
    @post_empty_cache
    def _autotune_warmup(self):
        Autotuner.start_autotune_warmup(AutotuneKernelType.GENERAL)
        torch.distributed.barrier()

        layer_num_bak = self.layers_num
        self.layers_num = self.autotune_layers()
        for input_len in tqdm(self.autotune_lengths(), desc="warming up"):
            try:
                rand_gen = torch.Generator(device="cuda")
                rand_gen.manual_seed(input_len)
                dummy_input_ids = torch.randint(
                    0, 10000, (input_len,), dtype=torch.int64, device="cuda", generator=rand_gen
                )
                b_req_idx = torch.tensor([self.req_manager.alloc()], dtype=torch.int32, device="cuda")
                page_size = self.mem_manager.page_size
                alloc_token_num = triton.cdiv(len(dummy_input_ids), page_size) * page_size
                mem_indexes = self.mem_manager.alloc(alloc_token_num).cuda()
                self.req_manager.req_to_token_indexs[b_req_idx[0], : len(mem_indexes)] = mem_indexes
                b_seq_len = torch.ones(1, dtype=torch.int32, device="cuda")
                b_seq_len[:] = input_len
                b_ready_cache_len = torch.zeros(1, dtype=torch.int32, device="cuda")
                b_prefill_start_loc = torch.zeros(1, dtype=torch.int32, device="cuda")
                total_token_num = input_len
                b_mtp_index = torch.zeros(1, dtype=torch.int32, device="cuda")
                b_is_decode_req = torch.zeros(1, dtype=torch.bool, device="cuda")
                model_input = ModelInput(
                    batch_size=1,
                    total_token_num=total_token_num,
                    max_q_seq_len=input_len,
                    max_kv_seq_len=input_len,
                    max_cache_len=0,
                    input_ids=dummy_input_ids,
                    b_req_idx=b_req_idx,
                    b_seq_len=b_seq_len,
                    b_mtp_index=b_mtp_index,
                    b_is_decode_req=b_is_decode_req,
                    is_prefill=True,
                    b_ready_cache_len=b_ready_cache_len,
                    b_prefill_start_loc=b_prefill_start_loc,
                    b_prefill_has_output_cpu=[
                        False,
                    ],
                    multimodal_params=[{"images": [], "audios": []}],
                    **self._gen_special_model_input(total_token_num),
                )
                model_output = self.forward(
                    model_input,
                )
                del model_output
                self.req_manager.free_all()
                self.mem_manager.free_all()
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as e:
                logger.warning(f"autotune warmup for length {input_len} failed: {str(e)}")
                logger.exception(str(e))
                self.req_manager.free_all()
                self.mem_manager.free_all()
                gc.collect()
                torch.cuda.empty_cache()
        self.layers_num = layer_num_bak
        torch.distributed.barrier()
        Autotuner.end_autotune_warmup()

    @final
    @torch.no_grad()
    def _init_padded_req(self):
        """
        对 padded 所使用的req 进行初始化， 目前有非常多的地方需要使用，所以将其初始化固定为固定流程
        """
        # 做一次 同步
        torch.distributed.barrier()

        # prefill init padding req.
        prefill_input_len = 1
        batch_size = 1
        dummy_input_ids = torch.ones((batch_size,), dtype=torch.int64, device="cuda")
        b_req_idx = torch.tensor(
            [self.req_manager.HOLD_REQUEST_ID for _ in range(batch_size)], dtype=torch.int32, device="cuda"
        )
        b_seq_len = torch.ones(batch_size, dtype=torch.int32, device="cuda")
        b_ready_cache_len = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
        b_q_seq_len = b_seq_len - b_ready_cache_len
        b_prefill_start_loc = b_q_seq_len.cumsum(dim=0, dtype=torch.int32) - b_q_seq_len
        total_token_num = prefill_input_len * batch_size
        b_mtp_index = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
        b_is_decode_req = torch.zeros(batch_size, dtype=torch.bool, device="cuda")
        model_input = ModelInput(
            batch_size=batch_size,
            total_token_num=total_token_num,
            max_q_seq_len=prefill_input_len,
            max_kv_seq_len=prefill_input_len,
            max_cache_len=0,
            input_ids=dummy_input_ids,
            b_req_idx=b_req_idx,
            b_mtp_index=b_mtp_index,
            b_seq_len=b_seq_len,
            b_is_decode_req=b_is_decode_req,
            b_ready_cache_len=b_ready_cache_len,
            b_prefill_start_loc=b_prefill_start_loc,
            b_prefill_has_output_cpu=[
                False,
            ],
            is_prefill=True,
            multimodal_params=[{"images": [], "audios": []} for _ in range(batch_size)],
            **self._gen_special_model_input(total_token_num),
        )

        model_output: ModelOutput = self.forward(model_input)
        del model_input
        del dummy_input_ids
        del b_req_idx
        del b_seq_len
        del b_ready_cache_len
        del model_output
        del b_mtp_index
        del b_prefill_start_loc
        del b_q_seq_len
        torch.cuda.empty_cache()
        return

    def _gen_special_model_input(self, token_num: int):
        special_model_input = {}

        if self.is_mtp_draft_model:
            special_model_input["mtp_draft_input_hiddens"] = torch.randn(
                token_num, self.config["hidden_size"], dtype=self.data_type, device="cuda"
            )
        else:
            special_model_input["mtp_draft_input_hiddens"] = None

        return special_model_input
