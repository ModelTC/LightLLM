import os
import torch
import torch.distributed as dist
import copy
import bisect
import math
from typing import Callable
import triton
from lightllm.utils.log_utils import init_logger
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.distributed import dist_group_manager
from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneKernelType
from lightllm.platform import (
    DeviceEvent,
    DeviceGraph,
    HardwareBackend,
    HardwareBackendRuntime,
    get_hardware_backend,
    get_runtime,
)
from lightllm.utils.torch_memory_saver_utils import (
    TorchMemorySaverWrapper,
    MemoryTag,
)
from .infer_struct import InferStateInfo


logger = init_logger(__name__)


class CudaGraph:
    # CudaGraph forward pass for the decoding stage.

    @staticmethod
    def gen_cuda_graph_batch_sizes(
        batch_step_size_before_split: int,
        split_batch_size: int,
        batch_step_size_after_split: int,
        max_batch_size: int,
        tp_world_size: int = 1,
    ):
        args = get_env_start_args()

        # Generate CUDA Graph batch sizes in two phases with independent steps:
        # use batch_step_size_before_split up to split_batch_size, then use
        # batch_step_size_after_split above it. For example, given
        # batch_step_size_before_split=8, split_batch_size=32,
        # batch_step_size_after_split=16, and max_batch_size=80, the result is
        # [8, 16, 24, 32, 48, 64, 80]. max_batch_size is always included.

        batch_sizes = list(range(batch_step_size_before_split, split_batch_size + 1, batch_step_size_before_split))
        batch_sizes.extend(
            range(split_batch_size + batch_step_size_after_split, max_batch_size, batch_step_size_after_split)
        )
        batch_sizes = sorted({size for size in batch_sizes if size < max_batch_size} | {max_batch_size})

        if args.enable_tpsp_mix_mode:
            # Keep complete fixed-layout MTP groups as well as TP/SP shards.
            alignment = math.lcm(batch_step_size_before_split, tp_world_size)
            batch_sizes = sorted({triton.cdiv(size, alignment) * alignment for size in batch_sizes})
        assert batch_sizes[-1] == max_batch_size
        return batch_sizes

    def __init__(
        self,
        batch_step_size_before_split: int,
        split_batch_size: int,
        batch_step_size_after_split: int,
        max_batch_size=8,
        max_len_in_batch=8192,
        tp_world_size: int = 1,
        capture_infer_cost: bool = False,
    ):
        self.graph = {}
        self.tp_world_size = tp_world_size
        backend: HardwareBackend = get_hardware_backend()
        self.mempool = backend.graph.graph_pool_handle() if backend.capabilities.supports_graph else None
        self.args = get_env_start_args()
        self.max_batch_size = max_batch_size
        self.graph_max_len_in_batch = max_len_in_batch
        self.torch_memory_saver = TorchMemorySaverWrapper(self.args.enable_torch_memory_saver)
        self.capture_infer_cost = capture_infer_cost
        self.infer_cost_ms_by_batch_size = {}

        self.cuda_graph_batch_sizes = self.gen_cuda_graph_batch_sizes(
            batch_step_size_before_split=batch_step_size_before_split,
            split_batch_size=split_batch_size,
            batch_step_size_after_split=batch_step_size_after_split,
            max_batch_size=self.max_batch_size,
            tp_world_size=self.tp_world_size,
        )
        logger.info(f"cuda graph batch_sizes: {self.cuda_graph_batch_sizes}")

    def can_run(self, batch_size, max_len_in_batch):
        return batch_size <= self.max_batch_size and max_len_in_batch <= self.graph_max_len_in_batch

    def need_capture(self, batch_size):
        find_batch_size = self.find_closest_graph_batch_size(batch_size)
        if find_batch_size is not None:
            return find_batch_size not in self.graph
        else:
            assert False, "dead code"

    def find_closest_graph_batch_size(self, batch_size):
        index = bisect.bisect_left(self.cuda_graph_batch_sizes, batch_size)
        if index < len(self.cuda_graph_batch_sizes):
            find_batch_size = self.cuda_graph_batch_sizes[index]
            return find_batch_size
        else:
            return None

    def capture_decode(
        self,
        decode_func: Callable[[tuple[InferStateInfo, ...]], tuple[ModelOutput, ...]],
        infer_states: tuple[InferStateInfo, ...],
    ) -> tuple[ModelOutput, ...]:
        """Capture the CUDA Graph for one or two decode microbatches."""
        backend: HardwareBackend = get_hardware_backend()
        graph_obj: DeviceGraph = backend.graph.create_graph()
        batch_size = infer_states[0].input_ids.shape[0]
        for infer_state in infer_states:
            infer_state.max_kv_seq_len = self.graph_max_len_in_batch
            infer_state.total_token_num = self.graph_max_len_in_batch * batch_size
        # Warm up shallow copies so lazy attributes added on infer_state are re-created during capture.
        pure_para_sets = [set(vars(state).keys()) for state in infer_states]
        backend.runtime.synchronize()
        with Autotuner.autotune_warmup(AutotuneKernelType.DECODE_ATTENTION):
            decode_func(tuple(copy.copy(state) for state in infer_states))
        backend.runtime.synchronize()
        for state, pure_para_set in zip(infer_states, pure_para_sets):
            for param_name in set(vars(state).keys()) - pure_para_set:
                delattr(state, param_name)

        with self.torch_memory_saver.cuda_graph(graph_obj, pool=self.mempool):
            model_outputs = decode_func(infer_states)
        self.graph[batch_size] = (graph_obj, infer_states, model_outputs)
        backend.graph.replay_graph(graph_obj=graph_obj)
        self._measure_replay_cost(graph_obj=graph_obj, batch_size=batch_size * len(infer_states))
        return model_outputs

    def replay(self, infer_states: tuple[InferStateInfo, ...]) -> tuple[ModelOutput, ...]:
        batch_size = infer_states[0].input_ids.shape[0]
        graph_obj, graph_infer_states, graph_outputs = self.graph[batch_size]
        assert len(graph_infer_states) == len(infer_states)
        for graph_infer_state, infer_state in zip(graph_infer_states, infer_states):
            graph_infer_state.copy_for_cuda_graph(infer_state)
        get_hardware_backend().graph.replay_graph(graph_obj=graph_obj)
        return graph_outputs

    @torch.no_grad()
    def warmup(self, model):
        logger.info("Begin capture cudagraph, use the --disable_cudagraph to disable it.")
        # for typing easy
        from .basemodel import TpPartBaseModel

        model: TpPartBaseModel = model
        runtime: HardwareBackendRuntime = get_runtime()
        device: torch.device = runtime.target_device()
        # decode cuda graph init
        for batch_size in self.cuda_graph_batch_sizes[::-1]:
            seq_len = 2
            total_token_num = batch_size * seq_len
            max_len_in_batch = self.graph_max_len_in_batch
            input_ids = torch.tensor([1 for _ in range(batch_size)], dtype=torch.int64, device=device)
            b_req_idx = torch.tensor(
                [model.req_manager.HOLD_REQUEST_ID for _ in range(batch_size)], dtype=torch.int32, device=device
            )
            b_seq_len = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
            b_mtp_index = torch.zeros(batch_size, dtype=torch.int32, device=device)
            b_shared_seq_len = torch.zeros(batch_size, dtype=torch.int32, device=device)
            b_shared_radix_node_id = torch.full((batch_size,), -1, dtype=torch.int64, device=device)

            model_input = ModelInput(
                batch_size=batch_size,
                total_token_num=total_token_num,
                max_q_seq_len=1,
                max_kv_seq_len=max_len_in_batch,
                input_ids=input_ids,
                b_req_idx=b_req_idx,
                b_seq_len=b_seq_len,
                b_mtp_index=b_mtp_index,
                b_shared_seq_len=b_shared_seq_len,
                b_shared_radix_node_id=b_shared_radix_node_id,
                b_position_delta=torch.zeros(batch_size, dtype=torch.int32, device=device),
                is_prefill=False,
                multimodal_params=[{"images": [], "audios": []} for _ in range(batch_size)],
                **model._gen_special_model_input(batch_size),
            )
            model_output: ModelOutput = model.forward([model_input])[0]
            del model_output
            del input_ids
            del b_req_idx
            del b_seq_len

            model.att_state_manager.full_att_allocator.free_all()
            model.req_manager.free_all()
            # release local tensors
            for var_name, var_value in list(locals().items()):
                if isinstance(var_value, torch.Tensor):
                    del locals()[var_name]
            runtime.empty_cache()

        logger.info(
            f"Capture cudagraph success, batch_size <={self.max_batch_size} "
            f"and max_len_in_batch <= {self.graph_max_len_in_batch} will infer with cudagraph."
        )

    @torch.no_grad()
    def warmup_overlap(self, model):
        logger.info("Begin capture overlap cudagraph, use the --disable_cudagraph to disable it.")
        # for typing easy
        from .basemodel import TpPartBaseModel

        model: TpPartBaseModel = model
        runtime: HardwareBackendRuntime = get_runtime()
        device: torch.device = runtime.target_device()
        for batch_size in self.cuda_graph_batch_sizes[::-1]:
            decode_batches = []
            for _ in (0, 1):
                # dummy decoding, capture the cudagraph
                seq_len = 2
                total_token_num = batch_size * seq_len
                max_len_in_batch = self.graph_max_len_in_batch
                input_ids = torch.tensor([1 for _ in range(batch_size)], dtype=torch.int64, device=device)
                b_req_idx = torch.tensor(
                    [model.req_manager.HOLD_REQUEST_ID for _ in range(batch_size)], dtype=torch.int32, device=device
                )
                b_seq_len = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
                b_mtp_index = torch.zeros(batch_size, dtype=torch.int32, device=device)
                b_shared_seq_len = torch.zeros(batch_size, dtype=torch.int32, device=device)
                b_shared_radix_node_id = torch.full((batch_size,), -1, dtype=torch.int64, device=device)

                micro_batch = ModelInput(
                    is_prefill=False,
                    batch_size=batch_size,
                    total_token_num=total_token_num,
                    max_q_seq_len=1,
                    max_kv_seq_len=max_len_in_batch,
                    input_ids=input_ids,
                    b_mtp_index=b_mtp_index,
                    b_req_idx=b_req_idx,
                    b_seq_len=b_seq_len,
                    b_shared_seq_len=b_shared_seq_len,
                    b_shared_radix_node_id=b_shared_radix_node_id,
                    b_position_delta=torch.zeros(batch_size, dtype=torch.int32, device=device),
                    multimodal_params=[{"images": [], "audios": []} for _ in range(batch_size)],
                    **model._gen_special_model_input(batch_size),
                )
                decode_batches.append(micro_batch)
                del micro_batch

                for var_name, var_value in list(locals().items()):
                    if isinstance(var_value, torch.Tensor):
                        del locals()[var_name]
                runtime.empty_cache()

            _ = model.forward(decode_batches)

            model.att_state_manager.full_att_allocator.free_all()
            model.req_manager.free_all()

            del decode_batches

            # release local tensors
            for var_name, var_value in list(locals().items()):
                if isinstance(var_value, torch.Tensor):
                    del locals()[var_name]
            runtime.empty_cache()

        logger.info(
            f"Capture overlap cudagraph success, batch_size <={self.max_batch_size} "
            f"and max_len_in_batch <= {self.graph_max_len_in_batch} will infer with cudagraph."
        )

    def _measure_replay_cost(self, graph_obj: DeviceGraph, batch_size: int) -> None:
        if not self.capture_infer_cost:
            return

        backend: HardwareBackend = get_hardware_backend()
        dist.barrier(group=dist.group.WORLD)
        start_event: DeviceEvent = backend.runtime.create_event(enable_timing=True)
        end_event: DeviceEvent = backend.runtime.create_event(enable_timing=True)
        backend.graph.replay_graph(graph_obj=graph_obj)
        start_event.record()
        backend.graph.replay_graph(graph_obj=graph_obj)
        end_event.record()
        end_event.synchronize()
        infer_cost_ms_tensor = torch.tensor(
            [start_event.elapsed_time(end_event)],
            dtype=torch.float32,
            device=backend.runtime.target_device(),
        )
        dist.all_reduce(infer_cost_ms_tensor, op=dist.ReduceOp.MIN, group=dist.group.WORLD)
        self.infer_cost_ms_by_batch_size[batch_size] = float(infer_cost_ms_tensor.item())
