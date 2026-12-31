import os

# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import gc
import copy
import math
import json
import torch
import torch.nn.functional as F
import triton
from typing import Sequence, final, TYPE_CHECKING
from tqdm import tqdm

from lightllm.common.basemodel.layer_weights.hf_load_utils import load_hf_weights
from lightllm.common.basemodel.infer_struct import GraphMode, InferStateInfo
from lightllm.common.req_manager import ReqManager
from lightllm.common.tbo import TboScheduler
from lightllm.common.attention.state import AttentionStateManager
from lightllm.common.basemodel.triton_kernel.copy_kv_index_to_req import (
    select_kv_index_from_req,
    select_kv_index_from_req_prefill,
)
from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager
from lightllm.common.basemodel.cuda_graph import CudaGraph
from lightllm.common.basemodel.prefill_cuda_graph import PrefillCudaGraph
from lightllm.common.quantization import Quantcfg
from lightllm.common.basemodel.triton_kernel.dynamic_mtp_utils import (
    pad_decode_model_input_meta,
    warmup_pad_decode_model_input_meta,
)
from lightllm.common.basemodel.triton_kernel.gather_token_id import gather_token, gather_token_prefill_decode_mixed
from lightllm.utils.log_utils import init_logger
from lightllm.utils.dist_utils import get_dp_world_size, get_current_rank_in_dp
from lightllm.utils.envs_utils import (
    get_env_start_args,
    get_llm_data_type,
)
from lightllm.distributed.communication_op import dist_group_manager
from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput, PostLayerOutput
from lightllm.common.basemodel.hidden_collector import NoopHiddenCollector
from lightllm.common.basemodel.mtp_manager import MtpManager
from lightllm.utils.custom_kernel_utis import pad2dim_tensor_to_new_batch
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneKernelType
from lightllm.utils.infer_utils import post_empty_cache
from lightllm.utils.torch_memory_saver_utils import (
    TorchMemorySaverWrapper,
    MemoryTag,
)
from lightllm.common.attention.backend.manager import AttentionBackendManager
from lightllm.platform import DeviceEvent, HardwareBackendRuntime, get_device, get_runtime

if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.common.attention.state.full_att import FullAttentionState
    from lightllm.common.attention.state.bounded_att import BoundedAttentionState

logger = init_logger(__name__)

torch.backends.cudnn.enabled = True


class TpPartBaseModel:
    is_mtp_draft_model = False

    # weight class
    pre_and_post_weight_class = None
    transformer_weight_class = None

    # infer class
    pre_layer_infer_class = None
    post_layer_infer_class = None
    transformer_layer_infer_class = None

    # infer state class
    infer_state_class = InferStateInfo
    is_hybrid_att_model = False

    def __init__(self, kvargs):
        self.args = get_env_start_args()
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
        # When graph covers the configured request length, it must also cover MTP's internal token margin.
        if self.args.mtp_mode is not None and self.graph_max_len_in_batch >= self.args.max_req_total_len:
            self.graph_max_len_in_batch = max(self.graph_max_len_in_batch, self.max_seq_length)
        self.disable_cudagraph = kvargs.get("disable_cudagraph", False)
        self.quant_type = kvargs.get("quant_type", "none")
        self.quant_cfg_path = kvargs.get("quant_cfg", None)
        self.expert_dtype = kvargs.get("expert_dtype", None)
        self.mem_fraction = kvargs.get("mem_fraction", 0.9)
        self.tp_world_size_ = get_dp_world_size()
        self.tp_rank_ = get_current_rank_in_dp()
        self.enable_tpsp_mix_mode = get_env_start_args().enable_tpsp_mix_mode
        self.graph_max_batch_size = self._align_decode_batch_size(self.graph_max_batch_size)

        self.torch_memory_saver = TorchMemorySaverWrapper(self.args.enable_torch_memory_saver)
        self.prefill_graph: PrefillCudaGraph = None

        self._init_config()
        self._verify_must()
        self._verify_params()
        self._init_quant()

        enable_weight_cpu_backup = self.args.enable_weight_cpu_backup
        with self.torch_memory_saver.region(tag=MemoryTag.WEIGHT, enable_cpu_backup=enable_weight_cpu_backup):
            self._init_weights()
        self._init_infer_layer()
        self._init_some_value()
        self._init_custom()
        self.load_weights(self.weight_dict)
        # The backend calls each model's runtime stages after all weights are loaded.
        self.graph = None
        return

    @property
    def att_state_role(self) -> str:
        """当前模型的资源前缀；每个 draft 独立拥有 State。"""
        from lightllm.common.attention.state.utils import MAX_DRAFT_MODELS

        if not self.is_mtp_draft_model:
            return "main"
        draft_index = len(self.mtp_previous_draft_models)
        assert draft_index < MAX_DRAFT_MODELS, "at most 36 draft models are supported"
        return f"draft{draft_index}"

    def get_req_manager_max_seq_len(self) -> int:
        """返回请求到 token 索引映射所需的长度容量，不表示模型支持的最大上下文长度。"""
        return max(0, self.batch_max_tokens or 0, self.max_seq_length or 0)

    def bind_req_manager(self, req_manager: ReqManager) -> None:
        """绑定启动流程创建的共享请求管理器；main/draft 共用请求槽位和 token 索引映射。"""
        self.req_manager = req_manager

    def bind_att_manager(
        self,
        att_state_manager: AttentionStateManager,
        attention_backend_manager: AttentionBackendManager,
    ) -> None:
        """绑定外部建好的共享 State 和 backend 管理器；main/draft 共用这一对。"""
        assert getattr(self, "att_state_manager", None) is None, "resources already initialized"
        assert not att_state_manager._state_registration_finished, "State registration is already finished"
        assert self.max_req_num + 1 == att_state_manager._request_capacity, "models must share the request domain"
        self.att_state_manager = att_state_manager
        self.attention_backend_manager = attention_backend_manager

    def prepare_attention_states(self) -> None:
        """在已绑定的管理器上登记当前模型自己的 State。"""
        assert getattr(self, "att_state_manager", None) is not None, "attention managers are not bound"
        with self.torch_memory_saver.region(tag=MemoryTag.KV_CACHE):
            # 无 attention 的 draft 只共享管理器，不创建自身 State。
            if self.is_mtp_draft_model and self.args.mtp_mode in ("vanilla_no_att", "eagle_no_att"):
                return

            # 当前模型拥有的全局逻辑层 ID，按模型内部层顺序排列；各工厂自行选择参与层及共享分组。
            logical_layer_ids = tuple(layer.layer_num_ for layer in self.layers_infer)
            full_states = self.create_full_att_states(
                model_config=self.config,
                args=self.args,
                model_logical_layer_ids=logical_layer_ids,
                tp_rank=self.tp_rank_,
                tp_world_size=self.tp_world_size_,
            )
            bounded_states = self.create_bounded_att_states(
                model_config=self.config,
                args=self.args,
                model_logical_layer_ids=logical_layer_ids,
                request_capacity=self.max_req_num + 1,
                tp_rank=self.tp_rank_,
                tp_world_size=self.tp_world_size_,
                device=get_device(),
            )
            for state in (*full_states, *bounded_states):
                self.att_state_manager.register_state(self.att_state_role, state)

    def bind_shared_workspace(self) -> None:
        """Slice this model's regions out of the shared workspace after it is initialized."""
        return

    def init_runtime(self) -> None:
        """Warm up this model and capture its graphs after the shared workspace is allocated."""
        self.req_manager.bind_hold_page(self.att_state_manager.full_att_allocator.hold_token_indices)
        self._check_mem_size()
        self._init_hidden_collector()
        self._autotune_warmup()
        self._init_padded_req()
        self._init_cudagraph()
        self._init_prefill_cuda_graph()
        if not self.is_mtp_draft_model:
            self._check_max_len_infer()

    @classmethod
    def normalize_model_config(cls, model_config: dict[str, object]) -> dict[str, object]:
        """返回当前模型的有效配置，供模型初始化和 CPU cache 共用。

        不依赖模型实例、权重或 CUDA；不修改输入配置，重复调用应保持结果不变。
        子类负责模型专有的配置覆盖，通用工具展开 thinker_config、llm_config、text_config 并同步字段别名。
        """
        from lightllm.common.basemodel.basemodel_utils import normalize_model_config

        return normalize_model_config(model_config)

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            self.config = self.normalize_model_config(json.load(json_file))
        self.config["max_seq_length"] = self.get_req_manager_max_seq_len()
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
        self.quant_cfg = Quantcfg(self.config, self.quant_type, self.quant_cfg_path, self.expert_dtype)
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

    def _filter_hf_weight_keys(self, keys):
        return keys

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

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict[str, object],
        args: "StartArgs | EasyDict",
        *,
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list["FullAttentionState"]:
        """返回本模型的 full-attention 定义列表；默认没有此类资源，不分配 KV 容量。

        model_logical_layer_ids 是当前模型拥有的全局逻辑层 ID，按模型内部层顺序排列；
        具体模型自行选择参与层并定义 logical_layer_groups，不要求使用全部层。
        """
        return []

    @classmethod
    def create_bounded_att_states(
        cls,
        model_config: dict[str, object],
        args: "StartArgs | EasyDict",
        *,
        model_logical_layer_ids: tuple[int, ...],
        request_capacity: int = 1,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        device: str = "meta",
    ) -> list["BoundedAttentionState"]:
        """返回本模型的 bounded 运行态列表；meta 用于布局查询，大小页后续分配。

        model_logical_layer_ids 描述当前模型拥有的全部全局逻辑层，具体模型自行选择参与层。
        """
        return []

    def _check_mem_size(self):
        self.max_total_token_num = self.att_state_manager.full_att_allocator.size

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

    def _init_infer_layer(self, start_layer_index=0):
        self.pre_infer = self.pre_layer_infer_class(network_config=self.config)
        self.post_infer = self.post_layer_infer_class(network_config=self.config)
        self.layers_infer = [
            self.transformer_layer_infer_class(i, network_config=self.config)
            for i in range(start_layer_index, start_layer_index + self.config["n_layer"])
        ]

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
        """Register this role's layer backends in the shared AttentionBackendManager."""
        self.attention_backend_manager.register_backends(self)

    def _align_decode_batch_size(self, batch_size: int) -> int:
        alignment = self.mtp_manager.get_decode_batch_alignment(self.is_mtp_draft_model)
        if self.args.enable_tpsp_mix_mode:
            alignment = math.lcm(alignment, self.tp_world_size_)
        return triton.cdiv(batch_size, alignment) * alignment

    def _init_cudagraph(self):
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
            )
        )
        if self.graph is not None:
            if get_env_start_args().enable_decode_microbatch_overlap:
                self.graph.warmup_overlap(self)
            else:
                self.graph.warmup(self)
        # 图预热按精确 bucket 尺寸输入走等长直返，在此补一次 1->2 预热以消除首个真实扩批冷编译毛刺。
        warmup_pad_decode_model_input_meta(
            device=self.req_manager.req_to_token_indexs.device,
            hold_req_id=self.req_manager.HOLD_REQUEST_ID,
        )

    def _init_prefill_cuda_graph(self):
        args = get_env_start_args()
        if not args.enable_prefill_cudagraph or args.enable_prefill_microbatch_overlap:
            self.prefill_graph = None
            return
        self.prefill_graph = PrefillCudaGraph(decode_cuda_graph=self.graph, tp_world_size=self.tp_world_size_)
        self.prefill_graph.warmup(self)

    def _init_custom(self):
        pass

    def _init_hidden_collector(self):
        self.hidden_collector_prototype = self.mtp_manager.create_hidden_collector(model=self)

    @torch.no_grad()
    def forward(self, model_inputs: Sequence[ModelInput]) -> list[ModelOutput]:
        assert len(model_inputs) in (1, 2)
        assert all(model_input.is_prefill == model_inputs[0].is_prefill for model_input in model_inputs)
        for model_input in model_inputs:
            model_input.to_cuda()
        if model_inputs[0].is_prefill:
            return self._run_prefill(model_inputs)
        return self._run_decode(model_inputs)

    # --- Step runners ---
    @torch.no_grad()
    def _run_prefill(self, model_inputs: Sequence[ModelInput]) -> list[ModelOutput]:
        assert len(model_inputs) == 1 or (len(model_inputs) == 2 and self.args.enable_tpsp_mix_mode)

        # 1. Gather mixed decode token ids and pad each microbatch independently.
        origin_token_nums = []
        origin_batch_sizes = []
        padded_inputs = []
        use_prefill_graph = len(model_inputs) == 1 and self.prefill_graph is not None
        for model_input in model_inputs:
            if self.args.enable_prefill_decode_mixed and model_input.input_ids.shape[0] > 0:
                gather_token_prefill_decode_mixed(
                    input_ids=model_input.input_ids,
                    req_to_next_token_ids=self.req_manager.req_sampling_params_manager.req_to_next_token_ids,
                    b_req_idx=model_input.b_req_idx,
                    b_mtp_index=model_input.b_mtp_index,
                    b_is_decode_req=model_input.b_is_decode_req,
                    b_prefill_start_loc=model_input.b_prefill_start_loc,
                )

            origin_token_num = model_input.input_ids.shape[0]
            origin_token_nums.append(origin_token_num)
            origin_batch_sizes.append(model_input.batch_size)

            # Empty DP ranks still need one dummy token; TPSP aligns token count to tp_world_size_.
            infer_token_num = max(1, origin_token_num)
            if self.args.enable_tpsp_mix_mode:
                infer_token_num = triton.cdiv(infer_token_num, self.tp_world_size_) * self.tp_world_size_
            if use_prefill_graph and self.prefill_graph.can_run(handle_token_num=infer_token_num):
                infer_token_num = self.prefill_graph.find_closest_graph_handle_token_num(
                    handle_token_num=infer_token_num
                )

            padded_inputs.append(
                self._create_padded_prefill_model_input(
                    model_input=model_input,
                    new_handle_token_num=infer_token_num,
                )
            )

        # 2. Build InferStateInfo and shared attention metadata for the step.
        infer_states = tuple(
            self._create_inferstate(model_input=padded_input, microbatch_index=index)
            for index, padded_input in enumerate(padded_inputs)
        )
        for infer_state, att_metadata in zip(
            infer_states, self.attention_backend_manager.create_att_metadata(infer_states)
        ):
            infer_state.att_metadata = att_metadata
        prefill_mem_indexes_ready_event: DeviceEvent = get_runtime().create_event()
        prefill_mem_indexes_ready_event.record()

        # 3. Run forward and unpad each microbatch back to its original length.
        raw_outputs = self._prefill_forward(infer_states)
        outputs = []
        for raw_output, origin_token_num, origin_batch_size in zip(raw_outputs, origin_token_nums, origin_batch_sizes):
            output = self._create_unpad_prefill_model_output(
                padded_model_output=raw_output,
                origin_handle_token_num=origin_token_num,
                origin_batch_size=origin_batch_size,
            )
            output.prefill_mem_indexes_ready_event = prefill_mem_indexes_ready_event
            outputs.append(output)
        return outputs

    @torch.no_grad()
    def _run_decode(self, model_inputs: Sequence[ModelInput]) -> list[ModelOutput]:
        assert len(model_inputs) == 1 or (len(model_inputs) == 2 and self.args.enable_tpsp_mix_mode)

        # 1. Gather decode token ids when not provided by the caller.
        origin_batch_sizes = []
        for model_input in model_inputs:
            if model_input.input_ids is None:
                if model_input.batch_size > 0:
                    model_input.input_ids = gather_token(
                        req_to_next_token_ids=self.req_manager.req_sampling_params_manager.req_to_next_token_ids,
                        b_req_idx=model_input.b_req_idx,
                        b_mtp_index=model_input.b_mtp_index,
                    )
                else:
                    # Skip gather on empty DP ranks; padding fills token id 1 for dummy requests.
                    model_input.input_ids = torch.empty(
                        (0,),
                        dtype=torch.int64,
                        device=model_input.b_req_idx.device,
                    )
            origin_batch_sizes.append(model_input.batch_size)

        # 2. Align all microbatches to one CUDA Graph shape.
        # Empty DP ranks still need a full dummy verify group so TP/SP never splits MTP groups.
        infer_batch_size = self._align_decode_batch_size(max(1, max(origin_batch_sizes)))

        # Account for seq_len=2 dummy requests added by CUDA Graph rounding before padding once.
        infer_max_kv_seq_len = max(2, max(model_input.max_kv_seq_len for model_input in model_inputs))
        use_cuda_graph = self.graph is not None and self.graph.can_run(
            batch_size=infer_batch_size,
            max_len_in_batch=infer_max_kv_seq_len,
        )
        graph_mode = GraphMode.EAGER
        if use_cuda_graph:
            infer_batch_size = self.graph.find_closest_graph_batch_size(batch_size=infer_batch_size)
            graph_mode = GraphMode.CAPTURE if self.graph.need_capture(infer_batch_size) else GraphMode.REPLAY

        # 3. Build InferStateInfo and shared attention metadata for the step.
        infer_states = tuple(
            self._create_inferstate(
                model_input=self._create_padded_decode_model_input(
                    model_input=model_input,
                    new_batch_size=infer_batch_size,
                ),
                microbatch_index=index,
                graph_mode=graph_mode,
            )
            for index, model_input in enumerate(model_inputs)
        )
        for infer_state, att_metadata in zip(
            infer_states, self.attention_backend_manager.create_att_metadata(infer_states)
        ):
            infer_state.att_metadata = att_metadata

        # 4. Execute (capture, replay, or eager) and unpad outputs.
        if graph_mode is GraphMode.CAPTURE:
            raw_outputs = self.graph.capture_decode(self._decode_forward, infer_states)
        elif graph_mode is GraphMode.REPLAY:
            raw_outputs = self.graph.replay(infer_states)
        else:
            raw_outputs = self._decode_forward(infer_states)
        return [
            self._create_unpad_decode_model_output(model_output=raw_output, origin_batch_size=origin_batch_size)
            for raw_output, origin_batch_size in zip(raw_outputs, origin_batch_sizes)
        ]

    # --- Forward execution ---
    @final
    def _prefill_forward(self, infer_states: tuple[InferStateInfo, ...]) -> tuple[ModelOutput, ...]:
        assert len(infer_states) in (1, 2)
        hiddens = []
        for infer_state in infer_states:
            if Autotuner.is_autotune_warmup():
                infer_state.hidden_collector = NoopHiddenCollector()
            hidden = self.pre_infer.context_forward(infer_state.input_ids, infer_state, self.pre_post_weight)
            hiddens.append(self.pre_infer._tpsp_sp_split(input=hidden, infer_state=infer_state))

        def run_prefill_layers(hidden: torch.Tensor, state: InferStateInfo) -> torch.Tensor | tuple:
            layer_hidden: torch.Tensor | tuple = hidden
            for i in range(self.layers_num):
                layer_hidden = self.layers_infer[i].context_forward(layer_hidden, state, self.trans_layers_weight[i])
                state.hidden_collector.add(layer_index=i, hidden=layer_hidden)
            return layer_hidden

        graph = self.prefill_graph
        if (
            len(infer_states) == 1
            and graph is not None
            and graph.can_run(handle_token_num=infer_states[0].input_ids.shape[0])
        ):
            # Single-batch prefill graph captures/replays only the transformer layers.
            infer_state = infer_states[0]
            handle_token_num = infer_state.input_ids.shape[0]
            assert graph.find_closest_graph_handle_token_num(handle_token_num=handle_token_num) == handle_token_num
            if graph.need_capture(handle_token_num=handle_token_num):
                layer_outputs = (
                    graph.capture_prefill(
                        prefill_func=lambda input_tensors, state: [run_prefill_layers(input_tensors[0], state)],
                        input_tensors=[hiddens[0]],
                        infer_state=infer_state,
                    )[0],
                )
            else:
                layer_outputs = (graph.replay(input_tensors=[hiddens[0]], infer_state=infer_state)[0],)
        else:
            # 仅在 transformer 层循环内启用 g_cache_manager，退出层循环后立即释放层间缓存，
            # 避免 post_infer 分配 logits / prompt_logics 时与层间临时显存叠加抬高峰值显存。
            g_cache_manager.cache_env_in()
            try:
                layer_outputs = TboScheduler.run(
                    fn=lambda item: run_prefill_layers(hidden=item[0], state=item[1]),
                    items=tuple(zip(hiddens, infer_states)),
                )
            finally:
                g_cache_manager.cache_env_out()

        hiddens.clear()
        outputs = []
        for hidden, infer_state in zip(layer_outputs, infer_states):
            hidden = self.post_infer._tpsp_allgather(input=hidden, infer_state=infer_state)
            post_output = self.post_infer.token_forward(hidden, infer_state, self.pre_post_weight)
            infer_state.hidden_collector.add_final_hidden(hidden)
            outputs.append(self._create_model_output(post_output=post_output, infer_state=infer_state))
        dist_group_manager.clear_deepep_buffer()
        return tuple(outputs)

    def _decode_forward(self, infer_states: tuple[InferStateInfo, ...]) -> tuple[ModelOutput, ...]:
        assert len(infer_states) in (1, 2)

        def run_decode_microbatch(infer_state: InferStateInfo) -> ModelOutput:
            infer_state.prepare_decode()
            hidden = self.pre_infer.token_forward(infer_state.input_ids, infer_state, self.pre_post_weight)
            hidden = self.pre_infer._tpsp_sp_split(input=hidden, infer_state=infer_state)
            for i in range(self.layers_num):
                hidden = self.layers_infer[i].token_forward(hidden, infer_state, self.trans_layers_weight[i])
                infer_state.hidden_collector.add(layer_index=i, hidden=hidden)
            hidden = self.post_infer._tpsp_allgather(input=hidden, infer_state=infer_state)
            post_output = self.post_infer.token_forward(hidden, infer_state, self.pre_post_weight)
            infer_state.hidden_collector.add_final_hidden(hidden)
            return self._create_model_output(post_output=post_output, infer_state=infer_state)

        outputs = TboScheduler.run(fn=run_decode_microbatch, items=infer_states)
        # Keep outputs live through the last allocation in the captured forward.
        if infer_states[0].graph_mode is GraphMode.CAPTURE:
            for output in outputs:
                output.to_no_ref_tensor()
        return outputs

    # --- Input / state / output helpers ---
    def _create_inferstate(
        self,
        model_input: ModelInput,
        microbatch_index: int = 0,
        graph_mode: GraphMode = GraphMode.EAGER,
    ) -> InferStateInfo:
        """Create the step's InferStateInfo with its index tensors and attention states.

        graph_mode says how the step runs, since backends prepare graph capture, replay and eager
        steps differently. The caller attaches attention metadata when this step runs attention.
        """
        infer_state = self.infer_state_class()
        infer_state.graph_mode = graph_mode
        infer_state.hidden_collector = self.hidden_collector_prototype.new_instance()
        infer_state.input_ids = model_input.input_ids
        infer_state.is_prefill = model_input.is_prefill
        infer_state.is_draft_model = self.is_mtp_draft_model
        infer_state.att_state_role = self.att_state_role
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

        infer_state.req_manager = self.req_manager
        infer_state.att_state_manager = self.att_state_manager
        infer_state.attention_backend_manager = self.attention_backend_manager

        infer_state.mem_index = self._select_mem_indexes(model_input)
        infer_state.microbatch_index = microbatch_index
        infer_state.dist_group = dist_group_manager.get_group(microbatch_index)

        # 特殊模型，特殊模式的特定变量初始化操作。
        infer_state.mtp_draft_input_hiddens = model_input.mtp_draft_input_hiddens

        infer_state.init_some_extra_state(self)
        return infer_state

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

    def _create_padded_decode_model_input(self, model_input: ModelInput, new_batch_size: int):
        if model_input.batch_size == new_batch_size:
            return model_input

        old_batch_size = model_input.batch_size
        assert old_batch_size <= new_batch_size

        padded_batch_size = new_batch_size - old_batch_size
        new_model_input = copy.copy(model_input)
        new_model_input.batch_size = new_batch_size
        new_model_input.total_token_num += padded_batch_size * 2
        new_model_input.max_kv_seq_len = max(2, model_input.max_kv_seq_len)

        input_ids = new_model_input.input_ids
        b_req_idx = new_model_input.b_req_idx
        b_mtp_index = new_model_input.b_mtp_index
        b_seq_len = new_model_input.b_seq_len
        b_position_delta = new_model_input.b_position_delta
        b_shared_seq_len = new_model_input.b_shared_seq_len
        b_shared_radix_node_id = new_model_input.b_shared_radix_node_id
        # 融合前提校验统一收口在 pad_decode_model_input_meta 内；不满足时返回 None 并回退到 F.pad。
        fused_meta = pad_decode_model_input_meta(
            input_ids=input_ids,
            b_req_idx=b_req_idx,
            b_mtp_index=b_mtp_index,
            b_seq_len=b_seq_len,
            b_position_delta=b_position_delta,
            b_shared_seq_len=b_shared_seq_len,
            b_shared_radix_node_id=b_shared_radix_node_id,
            old_batch_size=old_batch_size,
            new_batch_size=new_batch_size,
            hold_req_id=self.req_manager.HOLD_REQUEST_ID,
        )
        if fused_meta is not None:
            (
                new_model_input.input_ids,
                new_model_input.b_req_idx,
                new_model_input.b_mtp_index,
                new_model_input.b_seq_len,
                new_model_input.b_position_delta,
                new_model_input.b_shared_seq_len,
                new_model_input.b_shared_radix_node_id,
            ) = fused_meta
        else:
            new_model_input.input_ids = F.pad(input_ids, (0, padded_batch_size), mode="constant", value=1)
            new_model_input.b_req_idx = F.pad(
                b_req_idx, (0, padded_batch_size), mode="constant", value=self.req_manager.HOLD_REQUEST_ID
            )
            new_model_input.b_mtp_index = F.pad(b_mtp_index, (0, padded_batch_size), mode="constant", value=0)
            new_model_input.b_seq_len = F.pad(b_seq_len, (0, padded_batch_size), mode="constant", value=2)
            if b_position_delta is not None:
                new_model_input.b_position_delta = F.pad(
                    b_position_delta, (0, padded_batch_size), mode="constant", value=0
                )
            new_model_input.b_shared_seq_len = F.pad(b_shared_seq_len, (0, padded_batch_size), mode="constant", value=0)
            new_model_input.b_shared_radix_node_id = F.pad(
                b_shared_radix_node_id, (0, padded_batch_size), mode="constant", value=-1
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

    def _create_model_output(self, post_output: PostLayerOutput, infer_state: InferStateInfo) -> ModelOutput:
        output = ModelOutput(
            logits=post_output.logits.contiguous(),
            mtp_collector=infer_state.hidden_collector.finish_output(infer_state=infer_state),
            prompt_logics=infer_state.prompt_logics,
            logits_token_ids=post_output.logits_token_ids,
        )
        return output

    def _create_unpad_prefill_model_output(
        self, padded_model_output: ModelOutput, origin_handle_token_num: int, origin_batch_size: int
    ):
        new_model_output = copy.copy(padded_model_output)
        # logits 始终只对应每个请求最后一个位置，移除 padding 的 req 对应的行。
        new_model_output.logits = new_model_output.logits[0:origin_batch_size]
        if new_model_output.logits_token_ids is not None:
            new_model_output.logits_token_ids = new_model_output.logits_token_ids[:origin_batch_size]
        new_model_output.mtp_collector = padded_model_output.mtp_collector.unpad_prefill(
            origin_handle_token_num=origin_handle_token_num
        )
        # prompt_logics 保存整个 prefill 阶段所有 token 位置的 logits，
        # 按实际处理的 token 数量裁剪掉 padding 部分（仅 return_all_prompt_logics 模式下非空）。
        if new_model_output.prompt_logics is not None:
            new_model_output.prompt_logics = new_model_output.prompt_logics[0:origin_handle_token_num]

        return new_model_output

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
        runtime: HardwareBackendRuntime = get_runtime()
        device: torch.device = runtime.target_device()
        try:
            logger.info("begin check max_len infer")
            dummy_input_ids = torch.ones(self.batch_max_tokens, dtype=torch.int64, device=device)
            b_req_idx = torch.tensor([self.req_manager.alloc()], dtype=torch.int32, device=device)
            page_size = self.att_state_manager.full_att_allocator.page_size
            alloc_token_num = triton.cdiv(len(dummy_input_ids), page_size) * page_size
            cpu_mem_indexes = self.att_state_manager.full_att_allocator.alloc(alloc_token_num)
            mem_indexes = runtime.to_device(tensor=cpu_mem_indexes)
            self.req_manager.req_to_token_indexs[b_req_idx[0], : len(mem_indexes)] = mem_indexes
            b_seq_len = torch.ones(1, dtype=torch.int32, device=device)
            b_seq_len[:] = self.batch_max_tokens
            b_ready_cache_len = torch.zeros(1, dtype=torch.int32, device=device)
            b_prefill_start_loc = torch.zeros(1, dtype=torch.int32, device=device)
            total_token_num = self.batch_max_tokens
            b_mtp_index = torch.zeros(1, dtype=torch.int32, device=device)
            b_is_decode_req = torch.zeros(1, dtype=torch.bool, device=device)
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
            model_output = self.forward([model_input])[0]
            prob_out = torch.softmax(model_output.logits, dim=-1)
            del model_output
            torch.argmax(prob_out, dim=1, keepdim=True)
            prob_out = None
            self.req_manager.free_all()
            self.att_state_manager.full_att_allocator.free_all()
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
        runtime.empty_cache()
        return

    def autotune_layers(self):
        # 控制autotune的层数，用于适配不同模型
        return self.config.get("first_k_dense_replace", 0) + 1

    @final
    @torch.no_grad()
    @post_empty_cache
    def _autotune_warmup(self):
        Autotuner.start_autotune_warmup(AutotuneKernelType.GENERAL)
        torch.distributed.barrier()

        warmup_lengths = [1, 4, 8, 16, 32, 64, 128, 256, 1024, 2048, 4096]

        if self.batch_max_tokens not in warmup_lengths:
            warmup_lengths.append(self.batch_max_tokens)

        warmup_lengths = [e for e in warmup_lengths if e <= self.batch_max_tokens]

        warmup_lengths.sort(reverse=True)

        layer_num_bak = self.layers_num
        self.layers_num = self.autotune_layers()
        runtime: HardwareBackendRuntime = get_runtime()
        device: torch.device = runtime.target_device()
        for input_len in tqdm(warmup_lengths, desc="warming up"):
            try:
                rand_gen = torch.Generator(device=device)
                rand_gen.manual_seed(input_len)
                dummy_input_ids = torch.randint(
                    0, 10000, (input_len,), dtype=torch.int64, device=device, generator=rand_gen
                )
                b_req_idx = torch.tensor([self.req_manager.alloc()], dtype=torch.int32, device=device)
                page_size = self.att_state_manager.full_att_allocator.page_size
                alloc_token_num = triton.cdiv(len(dummy_input_ids), page_size) * page_size
                cpu_mem_indexes = self.att_state_manager.full_att_allocator.alloc(alloc_token_num)
                mem_indexes = runtime.to_device(tensor=cpu_mem_indexes)
                self.req_manager.req_to_token_indexs[b_req_idx[0], : len(mem_indexes)] = mem_indexes
                b_seq_len = torch.ones(1, dtype=torch.int32, device=device)
                b_seq_len[:] = input_len
                b_ready_cache_len = torch.zeros(1, dtype=torch.int32, device=device)
                b_prefill_start_loc = torch.zeros(1, dtype=torch.int32, device=device)
                total_token_num = input_len
                b_mtp_index = torch.zeros(1, dtype=torch.int32, device=device)
                b_is_decode_req = torch.zeros(1, dtype=torch.bool, device=device)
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
                model_output = self.forward([model_input])[0]
                del model_output
                self.req_manager.free_all()
                self.att_state_manager.full_att_allocator.free_all()
                gc.collect()
                runtime.empty_cache()
            except Exception as e:
                logger.warning(f"autotune warmup for length {input_len} failed: {str(e)}")
                logger.exception(str(e))
                self.req_manager.free_all()
                self.att_state_manager.full_att_allocator.free_all()
                gc.collect()
                runtime.empty_cache()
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
        runtime: HardwareBackendRuntime = get_runtime()
        device: torch.device = runtime.target_device()
        prefill_input_len = 1
        batch_size = 1
        dummy_input_ids = torch.ones((batch_size,), dtype=torch.int64, device=device)
        b_req_idx = torch.tensor(
            [self.req_manager.HOLD_REQUEST_ID for _ in range(batch_size)], dtype=torch.int32, device=device
        )
        b_seq_len = torch.ones(batch_size, dtype=torch.int32, device=device)
        b_ready_cache_len = torch.zeros(batch_size, dtype=torch.int32, device=device)
        b_q_seq_len = b_seq_len - b_ready_cache_len
        b_prefill_start_loc = b_q_seq_len.cumsum(dim=0, dtype=torch.int32) - b_q_seq_len
        total_token_num = prefill_input_len * batch_size
        b_mtp_index = torch.zeros(batch_size, dtype=torch.int32, device=device)
        b_is_decode_req = torch.zeros(batch_size, dtype=torch.bool, device=device)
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

        model_output: ModelOutput = self.forward([model_input])[0]
        del model_input
        del dummy_input_ids
        del b_req_idx
        del b_seq_len
        del b_ready_cache_len
        del model_output
        del b_mtp_index
        del b_prefill_start_loc
        del b_q_seq_len
        runtime.empty_cache()
        return

    def _gen_special_model_input(self, token_num: int):
        special_model_input = {}

        if self.is_mtp_draft_model:
            special_model_input["mtp_draft_input_hiddens"] = torch.randn(
                token_num, self.config["hidden_size"], dtype=self.data_type, device=get_device()
            )
        else:
            special_model_input["mtp_draft_input_hiddens"] = None

        return special_model_input
