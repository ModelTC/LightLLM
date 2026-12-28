# Adapted from
# https://github.com/vllm-project/vllm/blob/v0.6.3.post1/vllm/distributed/communication_op.py
# of the vllm-project/vllm GitHub repository.
#
# Copyright 2023 ModelTC Team
# Copyright 2023 vLLM Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import torch
import torch.distributed as dist
from torch.distributed import ReduceOp, ProcessGroup
from typing import List, Dict, Optional, Set, Union
from lightllm.utils.log_utils import init_logger
from lightllm.utils.envs_utils import (
    enable_env_vars,
    get_env_start_args,
    get_deepep_num_max_dispatch_tokens_per_rank_prefill,
    get_deepep_num_max_dispatch_tokens_per_rank_decode,
)
from lightllm.utils.dist_utils import (
    create_new_group_for_current_node,
    get_global_world_size,
    get_dp_world_size,
    create_new_group_for_current_dp,
    create_dp_special_inter_group,
)
from lightllm.utils.device_utils import (
    get_device_sm_count,
    has_nvlink,
    is_sm90_gpu,
    is_sm100_gpu,
)
from lightllm.utils.torch_dtype_utils import get_torch_dtype

logger = init_logger(__name__)
FP8_MOE_QUANT_METHOD = "fp8w8a8-b128-deepgemm"
FP4_MOE_QUANT_METHOD = "fp4fp8-b32-deepgemm"


def get_deep_ep_prefill_moe_workspace_size(
    num_max_tokens_per_rank: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts_per_tok: int,
    num_experts: int,
    world_size: int,
    hidden_dtype: torch.dtype,
    activation_group_size: int = 128,
) -> int:
    """Size one Prefill microbatch workspace for the bounded grouped-MoE path.

    The target chunk covers balanced expert routing in one pass. More skewed
    routing remains correct because the consumer already splits expanded rows.
    """
    tensor_alignment = 256
    expert_alignment = 128
    metadata_row_granularity = 1024

    assert num_experts % world_size == 0
    assert intermediate_size % expert_alignment == 0

    def align_up(value: int, alignment: int) -> int:
        return (value + alignment - 1) // alignment * alignment

    hidden_bytes = torch.empty((), dtype=hidden_dtype).element_size()
    max_gather_rows = align_up(world_size * num_max_tokens_per_rank, metadata_row_granularity)
    num_local_experts = num_experts // world_size
    target_chunk_rows = align_up(
        num_max_tokens_per_rank * num_experts_per_tok + num_local_experts * (expert_alignment - 1),
        expert_alignment,
    )

    gather_out = align_up(max_gather_rows * hidden_size * hidden_bytes, tensor_alignment)
    silu_out = align_up(target_chunk_rows * intermediate_size * hidden_bytes, tensor_alignment)
    gemm_out_a = align_up(target_chunk_rows * 2 * intermediate_size * hidden_bytes, tensor_alignment)
    quant_out = align_up(target_chunk_rows * intermediate_size, tensor_alignment)
    quant_scale = align_up(target_chunk_rows * (intermediate_size // activation_group_size) * 4, tensor_alignment)
    gemm_out_b = align_up(target_chunk_rows * hidden_size * hidden_bytes, tensor_alignment)

    # TensorBufferManager uses first-fit allocation. W1 keeps silu_out and gemm_out_a
    # together; after gemm_out_a is reused by quantization, the freed silu_out block
    # can only hold gemm_out_b when it is large enough.
    w1_peak = gather_out + silu_out + gemm_out_a
    w2_peak = gather_out + silu_out + quant_out + quant_scale
    if gemm_out_b > silu_out:
        w2_peak += gemm_out_b
    # TensorBufferManager may trim an unaligned prefix from the supplied view.
    return max(w1_peak, w2_peak) + tensor_alignment


try:
    import deep_ep

    HAS_DEEPEP = True
except:
    HAS_DEEPEP = False
    logger.info("deep_ep is not installed, you can't use the api of it.")


class CustomProcessGroup:
    def __init__(self):
        self.symm_mem_reduce = None
        self.flashinfer_reduce = None
        self.dp_world_size = get_dp_world_size()
        self.device_group = create_new_group_for_current_dp("nccl")
        if get_env_start_args().enable_dp_prefill_balance:
            self.dp_prefill_balance_group = create_dp_special_inter_group("nccl")
        else:
            self.dp_prefill_balance_group = None

        self.autotune_group = dist.new_group([i for i in range(get_global_world_size())], backend="gloo")

    def _support_custom_allreduce(self) -> bool:
        return has_nvlink() and self.dp_world_size in [2, 4, 6, 8]

    def init_symm_mem_reduce(self) -> None:
        if not self._support_custom_allreduce():
            return
        from .symm_mem_all_reduce import SymmMemAllreduce

        data_type = get_torch_dtype(get_env_start_args().data_type)
        symm = SymmMemAllreduce(self.device_group, torch.cuda.current_device(), dtype=data_type)
        if not symm.disabled:
            self.symm_mem_reduce = symm
            logger.info("Enable SymmMem ALLReduce.")

    def init_flashinfer_reduce(self) -> None:
        if not self._support_custom_allreduce():
            return
        from .flashinfer_all_reduce import FlashInferAllReduce

        fi_cpu_group = create_new_group_for_current_dp("gloo")
        fi = FlashInferAllReduce(fi_cpu_group, torch.cuda.current_device())
        if not fi.disabled:
            self.flashinfer_reduce = fi
            logger.info("Enable FlashInfer ALLReduce.")

    def all_reduce(self, input_: torch.Tensor) -> None:
        # Dispatch chain: FlashInfer -> SymmMem -> NCCL.
        if self.flashinfer_reduce is not None and self.flashinfer_reduce.should_use(input_):
            input_.data = self.flashinfer_reduce.all_reduce(input_)
            return
        if self.symm_mem_reduce is not None and self.symm_mem_reduce.should_use(input_):
            self.symm_mem_reduce.all_reduce(input_)
            return
        return dist.all_reduce(input_, group=self.device_group)

    def all_gather_into_tensor(self, output_: torch.Tensor, input_: torch.Tensor, async_op: bool = False) -> None:
        return dist.all_gather_into_tensor(output_, input_, group=self.device_group, async_op=async_op)


class DistributeGroupManager:
    def __init__(self):
        self.groups = []
        self.node_gloo_group = None
        self.dp_control_group = None
        self.ep_balance_monitor_group = None
        self.ep_buffer = None
        self.ep_low_latency_buffer = None
        self.ep_decode_use_v2 = False
        self.ep_prefill_moe_workspace = None
        self.ep_mega_moe_buffer = None
        self.ep_mega_moe_draft_buffer = None
        self.fi_gin = None
        self.fi_gin_draft = None
        self.ep_mega_moe_mma_type = None
        self.ep_mega_moe_quant_method = None
        self.ep_triton_moe_buffer = None
        self.ep_triton_moe_quant_method = None
        self.ep_num_sms = None

    def __len__(self):
        return len(self.groups)

    def create_groups(self, group_size: int):
        args = get_env_start_args()
        for i in range(group_size):
            group = CustomProcessGroup()
            if not args.disable_symm_mem_allreduce:
                group.init_symm_mem_reduce()
            if not args.disable_flashinfer_allreduce:
                group.init_flashinfer_reduce()
            self.groups.append(group)
        if dist.is_initialized():
            self.node_gloo_group = create_new_group_for_current_node("gloo")
        if args.dp > 1:
            self.dp_control_group = dist.new_group(ranks=list(range(get_global_world_size())), backend="gloo")
        if (
            getattr(args, "enable_ep_moe", False)
            and not getattr(args, "disable_ep_balance_monitor", False)
            and getattr(args, "run_mode", "normal") != "decode"
            and not getattr(args, "enable_prefill_cudagraph", False)
            and not is_sm100_gpu()
        ):
            self.ep_balance_monitor_group = dist.new_group(ranks=list(range(get_global_world_size())), backend="gloo")
        return

    def get_default_group(self) -> CustomProcessGroup:
        return self.groups[0]

    def get_group(self, group_index: int) -> CustomProcessGroup:
        return self.groups[group_index]

    @staticmethod
    def get_moe_quant_methods(layer_weights: List) -> Set[str]:
        """收集实际绑定到各 MoE 层 expert weight 上的量化方法名称。

        expert 量化类型可能分别来自启动参数、quant_cfg 和模型 config。调用本函数
        时 layer weights 已经构造完成，每层 ``experts.quant_method`` 保存的是按照
        既定优先级解析后的最终结果，因此这里不再重复解析配置。

        返回方法名称集合是为了去重并支持混合量化。例如部分 MoE 层使用 FP4、
        其余层使用 FP8 时，可以据此同时初始化两条执行路径所需的 buffer；普通
        dense 层没有 ``experts``，会被自然跳过。
        """
        quant_method_names = set()
        for layer_weight in layer_weights:
            # dense 层没有 experts；这里只关心真正参与 MoE 计算的层。
            experts = getattr(layer_weight, "experts", None)
            quant_method = getattr(experts, "quant_method", None)
            method_name = getattr(quant_method, "method_name", None)
            if method_name is not None:
                quant_method_names.add(method_name)
        return quant_method_names

    def new_deepep_group(
        self,
        n_routed_experts,
        hidden_size,
        expert_quant_method_names: Set[str],
        num_experts_per_tok: int = 1,
        moe_intermediate_size: Optional[int] = None,
    ):
        """初始化 DeepEP 通信组以及当前模型实际需要的 MoE buffer。

        ``expert_quant_method_names`` 是各 MoE 层最终绑定的 quant method 名称集合。
        同一个模型可能逐层混用多种 expert quant method：满足约束的 SM100 FP4 和
        SM90 FP8 层走 Mega/Triton EP MoE，其他层走 DeepEP legacy 路径。这里只为实际
        存在的执行路径分配 buffer，避免为未使用的路径长期占用显存。
        """
        args = get_env_start_args()
        self.ep_mega_moe_draft_buffer = None
        self.fi_gin = None
        self.fi_gin_draft = None
        enable_ep_moe = args.enable_ep_moe
        use_humming = args.ep_moe_backend == "deepep_v2_humming"
        self.ep_decode_use_v2 = args.ep_moe_backend == "deepep_v2" or use_humming
        prefill_num_max_dispatch_tokens_per_rank = get_deepep_num_max_dispatch_tokens_per_rank_prefill()
        decode_num_max_dispatch_tokens_per_rank = (
            None if args.run_mode == "prefill" else get_deepep_num_max_dispatch_tokens_per_rank_decode()
        )
        if not enable_ep_moe:
            self.ep_buffer = None
            self.ep_low_latency_buffer = None
            self.ep_prefill_moe_workspace = None
            self.ep_mega_moe_buffer = None
            self.ep_mega_moe_mma_type = None
            self.ep_mega_moe_quant_method = None
            self.ep_triton_moe_buffer = None
            self.ep_triton_moe_quant_method = None
            self.ep_num_sms = None
            return
        assert HAS_DEEPEP, "deep_ep is required for expert parallelism"
        from lightllm.common.quantization.humming import HUMMING_QUANT_METHODS
        from lightllm.common.quantization.w8a8 import FP8_MOE_B32_QUANT_METHOD
        from lightllm.common.quantization.deepgemm import MXFP8_MOE_QUANT_METHOD
        from lightllm.common.quantization.flashinfer_fp4_moe import (
            FLASHINFER_SM90_FP4_MOE_METHODS,
            FLASHINFER_SM90_MXFP4_MOE_METHOD,
            get_flashinfer_gin_fp4_mode,
        )

        v2_methods = (
            HUMMING_QUANT_METHODS
            if use_humming
            else (
                {FP8_MOE_QUANT_METHOD, FP8_MOE_B32_QUANT_METHOD, MXFP8_MOE_QUANT_METHOD}
                | FLASHINFER_SM90_FP4_MOE_METHODS
            )
        )
        if self.ep_decode_use_v2 and (not expert_quant_method_names or expert_quant_method_names - v2_methods):
            raise ValueError(f"--ep_moe_backend {args.ep_moe_backend} requires one of {sorted(v2_methods)}")

        global_world_size = get_global_world_size()
        self.ll_num_tokens = prefill_num_max_dispatch_tokens_per_rank
        self.ll_decode_num_tokens = decode_num_max_dispatch_tokens_per_rank
        self.ll_hidden = hidden_size
        total_redundant_experts = (
            get_env_start_args().eplb_num_redundant_experts_per_rank * global_world_size
            if get_env_start_args().enable_prefill_eplb
            else 0
        )
        self.ll_prefill_num_experts = n_routed_experts + total_redundant_experts
        # EPLB's redundant rows are a prefill-only physical layout; decode
        # always routes the logical expert space.
        self.ll_decode_num_experts = n_routed_experts
        if enable_env_vars("LIGHTLLM_FLASHINFER_GIN"):
            fp4_mode = get_flashinfer_gin_fp4_mode()
            if fp4_mode is None and expert_quant_method_names == {FLASHINFER_SM90_MXFP4_MOE_METHOD}:
                fp4_mode = "mxfp4"
            from lightllm.common.basemodel.triton_kernel.fused_moe.flashinfer_gin import FlashInferGin

            if fp4_mode is not None:
                if not (
                    is_sm90_gpu()
                    and args.nnodes == 1
                    and global_world_size in (2, 4, 8)
                    and args.tp == args.dp == global_world_size
                    and args.run_mode in ("prefill", "decode", "normal")
                    and args.ep_moe_backend == "deepep_v2"
                    and not args.enable_prefill_eplb
                    and not args.enable_rl
                    and bool(expert_quant_method_names)
                    and expert_quant_method_names <= FLASHINFER_SM90_FP4_MOE_METHODS
                    and (n_routed_experts, num_experts_per_tok, hidden_size, moe_intermediate_size)
                    == (384, 6, 5120, 2304)
                ):
                    raise RuntimeError(
                        f"FI_GIN_FP4 ({fp4_mode}) requires SM90 single-node EP2/4/8 DSV41, "
                        f"got nnodes={args.nnodes} ws={global_world_size} tp={args.tp} dp={args.dp} "
                        f"mode={args.run_mode} backend={args.ep_moe_backend} quant={expert_quant_method_names}"
                    )
                capacity = self.ll_decode_num_tokens if args.run_mode == "decode" else self.ll_num_tokens
                # All routed experts execute through single-node NVLink FP4 MegaMoE; skip DeepEP buffers.
                self.ep_buffer = self.ep_low_latency_buffer = self.ep_prefill_moe_workspace = None
                self.ep_mega_moe_buffer = self.ep_mega_moe_mma_type = self.ep_mega_moe_quant_method = None
                self.ep_triton_moe_buffer = self.ep_triton_moe_quant_method = None
                self._set_num_sms_for_deep_gemm(0, 0)
                self.fi_gin = FlashInferGin(capacity, args.run_mode, fp4_mode=fp4_mode)
                if args.mtp_mode == "dspark" and args.run_mode != "prefill":
                    self.fi_gin_draft = FlashInferGin(capacity, "draft", fp4_mode=fp4_mode)
                logger.info(
                    "FI_GIN_FP4 exclusive mode=%s role=%s ws=%d cap=%d draft=%s DeepEP buffers=0",
                    fp4_mode,
                    args.run_mode,
                    global_world_size,
                    capacity,
                    self.fi_gin_draft is not None,
                )
                return

            if not (
                is_sm90_gpu()
                and args.nnodes == 2
                and global_world_size == 16
                and args.tp == args.dp == 16
                and args.run_mode in ("prefill", "decode")
                and args.ep_moe_backend == "deepep_v2"
                and not args.enable_prefill_eplb
                and not args.enable_rl
                and expert_quant_method_names == {FP8_MOE_QUANT_METHOD}
                and (n_routed_experts, num_experts_per_tok, hidden_size, moe_intermediate_size) == (384, 6, 5120, 2304)
            ):
                raise RuntimeError(f"FI_GIN requires H100 2x8 EP16 FP8 B128 DSV41, got {expert_quant_method_names}")
            capacity = self.ll_decode_num_tokens if args.run_mode == "decode" else self.ll_num_tokens
            if args.mtp_mode == "dspark":
                # All executed experts now use GIN. Prefill commits draft KV only.
                self.ep_buffer = self.ep_low_latency_buffer = self.ep_prefill_moe_workspace = None
                self.ep_mega_moe_buffer = self.ep_mega_moe_mma_type = self.ep_mega_moe_quant_method = None
                self.ep_triton_moe_buffer = self.ep_triton_moe_quant_method = None
                self._set_num_sms_for_deep_gemm(0, 0)
                self.fi_gin = FlashInferGin(capacity, args.run_mode)
                if args.run_mode == "decode":
                    self.fi_gin_draft = FlashInferGin(capacity, "draft")
                logger.info("FI_GIN exclusive role=%s DeepEP buffers=0 workspace_bytes=0", args.run_mode)
                return
            self.fi_gin = FlashInferGin(capacity, args.run_mode)

        deepep_group = dist.new_group(list(range(global_world_size)))
        # DeepEP reuses this group's NCCL communicator via _comm_ptr(). Because the
        # group is created without device_id, warm it up first to avoid reading a null
        # communicator. The default process group's warmup does not cover this group.
        dist.barrier(
            group=deepep_group,
            device_ids=[torch.cuda.current_device()],
        )
        self.ep_buffer = deep_ep.ElasticBuffer(
            deepep_group,
            num_max_tokens_per_rank=(
                max(self.ll_num_tokens, self.ll_decode_num_tokens or 0) if self.ep_decode_use_v2 else self.ll_num_tokens
            ),
            hidden=self.ll_hidden,
            num_topk=num_experts_per_tok,
            use_fp8_dispatch=True,
            allow_multiple_reduction=True,
        )
        self.ep_mega_moe_buffer = None
        self.ep_triton_moe_buffer = None
        self.ep_low_latency_buffer = None
        self.ep_prefill_moe_workspace = None

        if not expert_quant_method_names:
            raise ValueError("No valid MoE quant method was found while initializing DeepEP buffers")

        self.ep_mega_moe_mma_type = None
        self.ep_mega_moe_quant_method = None
        self.ep_triton_moe_quant_method = None
        if args.ep_moe_backend == "triton" and FP8_MOE_QUANT_METHOD in expert_quant_method_names:
            self.ep_triton_moe_quant_method = FP8_MOE_QUANT_METHOD

        if (
            self.ep_triton_moe_quant_method is None
            and not self.ep_decode_use_v2
            and is_sm100_gpu()
            and FP4_MOE_QUANT_METHOD in expert_quant_method_names
        ):
            self.ep_mega_moe_mma_type = "fp8xfp4"
            self.ep_mega_moe_quant_method = FP4_MOE_QUANT_METHOD
        elif (
            self.ep_triton_moe_quant_method is None
            and not self.ep_decode_use_v2
            and (
                enable_env_vars("LIGHTLLM_ENABLE_SM90_FP8_MEGA_MOE")
                and is_sm90_gpu()
                and FP8_MOE_QUANT_METHOD in expert_quant_method_names
                and total_redundant_experts == 0
                and args.nnodes == 1
                and not args.enable_rl
            )
        ):
            self.ep_mega_moe_mma_type = "fp8xfp8"
            self.ep_mega_moe_quant_method = FP8_MOE_QUANT_METHOD

        enable_mega_moe_buffer = self.ep_mega_moe_mma_type is not None
        enable_triton_ep_moe_buffer = self.ep_triton_moe_quant_method is not None
        fused_moe_quant_method = self.ep_triton_moe_quant_method or self.ep_mega_moe_quant_method
        has_legacy_moe_layer = fused_moe_quant_method is None or any(
            method_name != fused_moe_quant_method for method_name in expert_quant_method_names
        )

        enable_low_latency_buffer = has_legacy_moe_layer and args.run_mode != "prefill" and not self.ep_decode_use_v2
        enable_prefill_workspace = has_legacy_moe_layer and (args.run_mode == "prefill" or self.ep_decode_use_v2)

        if enable_low_latency_buffer:
            # FP8 MoE 的 decode 使用 legacy low-latency buffer；prefill 阶段还会将其
            # 空闲的本地 RDMA storage 复用为分块 grouped GEMM 的临时 workspace。
            decode_size_hint = deep_ep.Buffer.get_low_latency_rdma_size_hint(
                self.ll_decode_num_tokens,
                self.ll_hidden,
                global_world_size,
                self.ll_decode_num_experts,
            )
            num_rdma_bytes = decode_size_hint
            # normal 节点同时执行 Prefill 和 Decode，复用的 RDMA buffer 必须覆盖全部 Prefill workspace。
            if args.run_mode == "normal":
                workspace_size = get_deep_ep_prefill_moe_workspace_size(
                    num_max_tokens_per_rank=self.ll_num_tokens,
                    hidden_size=self.ll_hidden,
                    intermediate_size=moe_intermediate_size,
                    num_experts_per_tok=num_experts_per_tok,
                    num_experts=self.ll_prefill_num_experts,
                    world_size=global_world_size,
                    hidden_dtype=get_torch_dtype(args.data_type),
                )
                num_rdma_bytes = max(decode_size_hint, workspace_size * len(self.groups))
            self.ep_low_latency_buffer = deep_ep.Buffer(
                deepep_group,
                num_rdma_bytes=num_rdma_bytes,
                low_latency_mode=True,
                num_qps_per_rank=(self.ll_decode_num_experts // global_world_size),
            )
            self.ep_prefill_moe_workspace = self.ep_low_latency_buffer.get_local_buffer_tensor(
                torch.uint8, use_rdma_buffer=True
            )

        if enable_prefill_workspace:
            workspace_size = get_deep_ep_prefill_moe_workspace_size(
                num_max_tokens_per_rank=self.ll_num_tokens,
                hidden_size=self.ll_hidden,
                intermediate_size=moe_intermediate_size,
                num_experts_per_tok=num_experts_per_tok,
                num_experts=self.ll_prefill_num_experts,
                world_size=global_world_size,
                hidden_dtype=get_torch_dtype(args.data_type),
                activation_group_size=(
                    32 if use_humming or FP8_MOE_B32_QUANT_METHOD in expert_quant_method_names else 128
                ),
            )
            self.ep_prefill_moe_workspace = torch.empty(
                workspace_size * len(self.groups),
                dtype=torch.uint8,
                device=torch.device("cuda", torch.cuda.current_device()),
            )

        skip_deepep_sm_reservation = (
            enable_triton_ep_moe_buffer
            or self.ep_mega_moe_mma_type == "fp8xfp8"
            or (self.ep_mega_moe_mma_type == "fp8xfp4" and args.run_mode in ("prefill", "decode"))
        )
        theoretical_sms = self.ep_buffer.get_theoretical_num_sms(self.ll_prefill_num_experts, num_experts_per_tok)
        deepep_sms = 0 if skip_deepep_sm_reservation and not has_legacy_moe_layer else theoretical_sms
        low_latency_sms = self.ep_buffer.get_theoretical_num_sms(self.ll_decode_num_experts, num_experts_per_tok)
        self._set_num_sms_for_deep_gemm(deepep_sms, low_latency_sms)

        if enable_triton_ep_moe_buffer:
            from lightllm.common.basemodel.triton_kernel.fused_moe.sm90_fp8_triton_ep_moe import (
                SM90FP8TritonEPMoEBuffer,
            )

            self.ep_triton_moe_buffer = SM90FP8TritonEPMoEBuffer(
                deepep_group,
                num_experts=self.ll_decode_num_experts,
                num_max_tokens_per_rank=self.ll_num_tokens,
                topk=num_experts_per_tok,
                hidden_size=self.ll_hidden,
                intermediate_size=moe_intermediate_size,
            )

        if enable_mega_moe_buffer:
            if moe_intermediate_size is None:
                raise ValueError("Mega MoE requires moe_intermediate_size or intermediate_size in model config")

            import deep_gemm

            num_max_tokens_per_rank = (
                self.ll_decode_num_tokens
                if self.ep_mega_moe_mma_type == "fp8xfp8" and args.run_mode == "decode"
                else self.ll_num_tokens
            )
            mega_buffer_kwargs = (
                {"mma_type": self.ep_mega_moe_mma_type} if self.ep_mega_moe_mma_type == "fp8xfp8" else {}
            )
            self.ep_mega_moe_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
                deepep_group,
                self.ll_decode_num_experts,
                num_max_tokens_per_rank,
                num_experts_per_tok,
                self.ll_hidden,
                moe_intermediate_size,
                **mega_buffer_kwargs,
            )
        logger.info(
            "Initialize DeepEP MoE buffers: low_latency=%s, prefill_workspace_bytes=%s, "
            "mega_moe=%s, mega_moe_mma_type=%s, triton_ep_moe=%s, ll_prefill_num_experts=%s, "
            "ll_decode_num_experts=%s, expert_quant_method_names=%s",
            enable_low_latency_buffer,
            self.ep_prefill_moe_workspace.numel() if self.ep_prefill_moe_workspace is not None else 0,
            enable_mega_moe_buffer,
            self.ep_mega_moe_mma_type,
            enable_triton_ep_moe_buffer,
            self.ll_prefill_num_experts,
            self.ll_decode_num_experts,
            sorted(expert_quant_method_names),
        )

    def _set_num_sms_for_deep_gemm(self, deepep_sms: int, low_latency_sms: int):
        try:
            try:
                from deep_gemm.jit_kernels.utils import set_num_sms
            except:
                from deep_gemm import set_num_sms

            device_sms = get_device_sm_count()
            deepep_sms = max(0, min(deepep_sms, max(device_sms - 2, 0)))
            low_latency_sms = max(0, min(low_latency_sms, max(device_sms - 2, 0)))
            self.ep_num_sms = deepep_sms
            if self.ep_low_latency_buffer is not None:
                # This setting controls the legacy low-latency buffer; keep
                # its SM reservation based on decode's logical expert count.
                deep_ep.Buffer.set_num_sms(low_latency_sms - low_latency_sms % 2)
            deep_gemm_sms = max(device_sms - deepep_sms, 2)
            args = get_env_start_args()
            run_mode = args.run_mode
            if run_mode == "prefill" and not args.enable_prefill_microbatch_overlap:
                # Dispatch completes before routed GEMMs in this prefill path.
                deep_gemm_sms = device_sms
            elif (self.ep_low_latency_buffer is not None or self.ep_decode_use_v2) and run_mode == "decode":
                # Decode executes routed GEMMs after dispatch instead of
                # keeping Prefill's persistent communication/compute partition.
                deep_gemm_sms = device_sms
            if self.ep_mega_moe_mma_type == "fp8xfp4" and deepep_sms == 0:
                # Leave one CTA pair of headroom for SM100 clustered launches.
                deep_gemm_sms = max(2, deep_gemm_sms - 2)
                deep_gemm_sms -= deep_gemm_sms % 2
            elif self.ep_mega_moe_mma_type == "fp8xfp8":
                deep_gemm_sms -= deep_gemm_sms % 2
            set_num_sms(deep_gemm_sms)
        except BaseException as e:
            if self.ep_mega_moe_mma_type is not None:
                raise RuntimeError("Failed to reserve a fixed SM pool before allocating the Mega MoE buffer") from e
            logger.warning(f"set num sms for deep_gemm failed: {e}")

    def get_deep_ep_prefill_moe_workspace(self, microbatch_index: int = 0) -> torch.Tensor:
        """Return a slice of the workspace used by DeepEP Prefill MoE kernels.

        Pure Prefill nodes own a dedicated workspace and do not initialize a
        low-latency Decode buffer. Decode-capable nodes reuse the idle local
        RDMA storage. With one communication group, the default
        ``microbatch_index=0`` receives the whole workspace. With multiple
        groups, the workspace is split into ``len(self.groups)`` equal slices
        and each in-flight microbatch uses the slice matching its group index.

        Args:
            microbatch_index: Zero-based microbatch and communication-group
                index assigned to this in-flight prefill computation.

        Returns:
            A one-dimensional uint8 tensor view over the selected workspace
            slice; no additional GPU memory is allocated.

        This workspace is only valid after the DeepEP group has been
        initialized. The same returned slice must not be used concurrently by
        overlapping calls.
        """
        assert self.ep_prefill_moe_workspace is not None, "DeepEP Prefill MoE workspace is not initialized"
        workspace = self.ep_prefill_moe_workspace
        microbatch_count = len(self.groups)
        assert 0 <= microbatch_index < microbatch_count
        workspace_size = workspace.numel() // microbatch_count
        return workspace.narrow(0, microbatch_index * workspace_size, workspace_size)

    def new_draft_mega_moe_buffer(self, num_experts: int, num_topk: int):
        if self.ep_mega_moe_mma_type != "fp8xfp4":
            return
        target = self.ep_mega_moe_buffer
        if (num_experts, num_topk) == (target.num_experts, target.num_topk):
            return

        import deep_gemm

        self.ep_mega_moe_draft_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
            target.group,
            num_experts,
            target.num_max_tokens_per_rank,
            num_topk,
            target.hidden,
            target.intermediate_hidden,
        )

    def clear_deepep_buffer(self):
        """
        Decode-capable modes reuse the low-latency RDMA buffer during Prefill,
        so clean it before the next low-latency Decode. Pure Prefill owns a
        dedicated workspace and has no low-latency buffer to clean.
        """
        if self.ep_low_latency_buffer is not None:
            self.ep_low_latency_buffer.clean_low_latency_buffer(
                self.ll_decode_num_tokens, self.ll_hidden, self.ll_decode_num_experts
            )


def all_reduce(
    input_: torch.Tensor,
    group: Optional[Union[ProcessGroup, CustomProcessGroup]] = None,
    op: ReduceOp = ReduceOp.SUM,
    async_op: bool = False,
) -> None:
    if _is_single_group(group=group):
        return
    if isinstance(group, CustomProcessGroup):
        if op == ReduceOp.SUM:
            return group.all_reduce(input_)
        return dist.all_reduce(input_, op, group.device_group, async_op)
    return dist.all_reduce(input_, op, group, async_op)


def all_gather_into_tensor(
    output_: torch.Tensor,
    input_: torch.Tensor,
    group: Optional[Union[ProcessGroup, CustomProcessGroup]] = None,
    async_op: bool = False,
) -> None:
    if _is_single_group(group=group):
        output_.copy_(input_)
        return
    if isinstance(group, CustomProcessGroup):
        return group.all_gather_into_tensor(output_, input_)
    else:
        return dist.all_gather_into_tensor(output_, input_, group, async_op)


def all_gather(
    output_: List[torch.Tensor],
    input_: torch.Tensor,
    group: Optional[Union[ProcessGroup, CustomProcessGroup]] = None,
    async_op: bool = False,
) -> None:
    if _is_single_group(group=group):
        if len(output_) > 0:
            output_[0].copy_(input_)
        return
    # todo 目前还没有定制算子的支持。
    if isinstance(group, CustomProcessGroup):
        return dist.all_gather(output_, input_, group.device_group, async_op)
    else:
        return dist.all_gather(output_, input_, group, async_op)


def reduce_scatter_tensor(
    output: torch.Tensor,
    input: torch.Tensor,
    op: ReduceOp = ReduceOp.SUM,
    group: Optional[Union[ProcessGroup, CustomProcessGroup]] = None,
    async_op=False,
):
    if _is_single_group(group=group):
        output.copy_(input)
        return
    # 目前还没有定制算子实现。
    if isinstance(group, CustomProcessGroup):
        return dist.reduce_scatter_tensor(output, input, op=op, group=group.device_group, async_op=async_op)
    else:
        return dist.reduce_scatter_tensor(output, input, op=op, group=group, async_op=async_op)


def broadcast(
    tensor: torch.Tensor,
    src: int,
    group: Optional[Union[ProcessGroup, CustomProcessGroup]] = None,
    async_op: bool = False,
) -> None:
    if _is_single_group(group=group):
        return
    if isinstance(group, CustomProcessGroup):
        return dist.broadcast(tensor, src=src, group=group.device_group, async_op=async_op)
    else:
        return dist.broadcast(tensor, src=src, group=group, async_op=async_op)


def _is_single_group(group: Optional[Union[ProcessGroup, CustomProcessGroup]]) -> bool:
    if isinstance(group, CustomProcessGroup):
        return group.dp_world_size == 1
    else:
        return dist.get_world_size(group=group) == 1


dist_group_manager = DistributeGroupManager()
