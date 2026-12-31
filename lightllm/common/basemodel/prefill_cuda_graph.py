import torch
import bisect
import inspect
from dataclasses import dataclass, fields, is_dataclass
from functools import wraps
from typing import Any, Callable, ContextManager, List, Optional, Tuple
from lightllm.platform import (
    DeviceGraph,
    HardwareBackend,
    HardwareBackendGraph,
    HardwareBackendRuntime,
    get_hardware_backend,
    get_runtime,
    is_on_device,
)
from lightllm.utils.log_utils import init_logger
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor
from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput
from .infer_struct import InferStateInfo
from .cuda_graph import CudaGraph

logger = init_logger(__name__)


class BreakableCudaGraph:
    """Records alternating CUDA graph segments and eager callbacks over one shared memory pool."""

    current: Optional["BreakableCudaGraph"] = None

    def __init__(self, mem_pool: Any) -> None:
        self.mem_pool = mem_pool
        self.steps: List[DeviceGraph | Callable[[InferStateInfo], None]] = []
        self._current_ctx: Optional[ContextManager[None]] = None

    def __enter__(self) -> "BreakableCudaGraph":
        assert BreakableCudaGraph.current is None, "nested BreakableCudaGraph capture is not supported"
        BreakableCudaGraph.current = self
        try:
            self._open_segment()
        except Exception:
            BreakableCudaGraph.current = None
            raise
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            self._close_segment()
        finally:
            BreakableCudaGraph.current = None

    def break_for_eager(self, run_eager: Callable[[InferStateInfo], None]) -> None:
        self._close_segment()
        self.steps.append(run_eager)
        self._open_segment()

    def replay(self, infer_state: InferStateInfo) -> None:
        graph_backend: HardwareBackendGraph = get_hardware_backend().graph
        for step in self.steps:
            if callable(step):
                step(infer_state)
            else:
                graph_backend.replay_graph(graph_obj=step)

    def _open_segment(self) -> None:
        graph_backend: HardwareBackendGraph = get_hardware_backend().graph
        graph_obj: DeviceGraph = graph_backend.create_graph()
        ctx: ContextManager[None] = graph_backend.graph(graph_obj=graph_obj, pool=self.mem_pool)
        ctx.__enter__()
        self.steps.append(graph_obj)
        self._current_ctx = ctx

    def _close_segment(self) -> None:
        if self._current_ctx is not None:
            ctx = self._current_ctx
            self._current_ctx = None
            ctx.__exit__(None, None, None)


def eager_on_prefill_graph(fn: Callable) -> Callable:
    """将 Prefill 分段图中需在图外执行的原地算子（attention backend 调用、动态索引、EP prefill、多模态叠加等）标记为 eager 步骤。

    约定：
    1. 捕获期跳过函数体执行，输出张量须由调用方在图内预分配后作为普通参数传入并原地写入；
       未处于图捕获状态（未开 prefill CUDA graph 或回退 Eager）时直接透传原函数返回值，
       方便调用方仅在捕获期按需预分配 out，保留 Eager 路径的零额外分配与零拷贝性能；
    2. 捕获期仅将非 infer_state 入参中的 CUDA 张量转成无引用视图并注册回调；
       若签名包含 infer_state，回放时用当步新的 infer_state 替换后再执行原函数；
    3. 常规模型通过 TransformerLayerInferTpl._run_att_backend 统一复用本装饰器，
       带动态前置逻辑或非 attention 的算子直接在对应方法上使用本装饰器。
    """
    sig = inspect.signature(fn)
    has_infer_state = "infer_state" in sig.parameters

    @wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        graph = BreakableCudaGraph.current
        if graph is None:
            # 图外直接透传返回值，允许调用方在 Eager 路径省略 out 预分配以保持零额外开销。
            return fn(*args, **kwargs)

        bound = sig.bind(*args, **kwargs)
        raw_args = {name: (None if name == "infer_state" else value) for name, value in bound.arguments.items()}
        detached_args = _map_tensors(
            value=raw_args,
            fn=lambda tensor: tensor_to_no_ref_tensor(tensor) if is_on_device(tensor) else tensor,
        )

        def run_eager(new_infer_state: InferStateInfo) -> None:
            replay_args = {**detached_args, "infer_state": new_infer_state} if has_infer_state else detached_args
            replay_bound = inspect.BoundArguments(sig, replay_args)
            fn(*replay_bound.args, **replay_bound.kwargs)

        graph.break_for_eager(run_eager=run_eager)

    return wrapped


class PrefillCudaGraph:
    # CudaGraph forward pass for the decoding stage.

    def __init__(self, decode_cuda_graph: CudaGraph, tp_world_size: int):
        self.graph = {}
        self.tp_world_size = tp_world_size
        if decode_cuda_graph is not None:
            self.mempool = decode_cuda_graph.mempool  # prefill 和 decode 共享一个 mempool
        else:
            backend: HardwareBackend = get_hardware_backend()
            self.mempool = backend.graph.graph_pool_handle() if backend.capabilities.supports_graph else None

        self.args = get_env_start_args()
        self.enable_prefill_microbatch_overlap = self.args.enable_prefill_microbatch_overlap
        self.max_handle_token_num = self.args.prefill_cudagraph_max_handle_token
        if self.args.batch_max_tokens is not None:
            self.max_handle_token_num = min(self.max_handle_token_num, self.args.batch_max_tokens)

        graph_handle_token_nums = (
            list(range(4, 33, 4))
            + list(range(48, 257, 16))
            + list(range(288, 513, 32))
            + list(range(576, 1024 + 1, 64))
            + list(range(1280, 4096 + 1, 256))
            + list(range(4608, self.max_handle_token_num + 1, 512))
        )
        graph_handle_token_nums = [e for e in graph_handle_token_nums if e <= self.max_handle_token_num]
        graph_handle_token_nums.append(self.max_handle_token_num)

        graph_handle_token_nums = list(set[int](graph_handle_token_nums))
        graph_handle_token_nums.sort()
        if self.args.enable_tpsp_mix_mode:
            graph_handle_token_nums = [
                ((e + self.tp_world_size - 1) // self.tp_world_size) * self.tp_world_size
                for e in graph_handle_token_nums
            ]
            graph_handle_token_nums = list(set(graph_handle_token_nums))
            graph_handle_token_nums.sort()

        self.graph_handle_token_nums = graph_handle_token_nums
        logger.info(f"prefill cuda graph graph_handle_token_nums: {self.graph_handle_token_nums}")

    def can_run(self, handle_token_num: int):
        return handle_token_num <= self.max_handle_token_num

    def need_capture(self, handle_token_num: int):
        finded_handle_token_num = self.find_closest_graph_handle_token_num(handle_token_num=handle_token_num)
        if finded_handle_token_num is not None:
            return finded_handle_token_num not in self.graph
        else:
            assert False, "dead code"

    def find_closest_graph_handle_token_num(self, handle_token_num: int):
        index = bisect.bisect_left(self.graph_handle_token_nums, handle_token_num)
        if index < len(self.graph_handle_token_nums):
            find_handle_token_num = self.graph_handle_token_nums[index]
            return find_handle_token_num
        else:
            return None

    def _capture_prefill(self, prefill_func, input_tensors: List[torch.Tensor], infer_state: InferStateInfo) -> Any:
        handle_token_num = infer_state.input_ids.shape[0]
        with BreakableCudaGraph(mem_pool=self.mempool) as graph:
            graph_input_tensors: List[torch.Tensor] = [torch.empty_like(e) for e in input_tensors]
            graph_out_tensors = prefill_func(graph_input_tensors, infer_state)
            graph_out_tensors = _map_tensors(value=graph_out_tensors, fn=lambda tensor: tensor.contiguous())

        graph_input_tensors = [tensor_to_no_ref_tensor(e) for e in graph_input_tensors]
        graph_out_tensors = _map_tensors(
            value=graph_out_tensors,
            fn=lambda tensor: tensor_to_no_ref_tensor(tensor) if is_on_device(tensor) else tensor,
        )

        graph_hidden_collector = infer_state.hidden_collector
        hidden_tensor_count, hidden_tensor_nbytes = graph_hidden_collector.release_graph_tensor_ownership()
        logger.info(
            f"Prefill CUDA Graph hidden collector 已完成 capture 状态托管："
            f"handle_token_num={handle_token_num}, "
            f"collector={graph_hidden_collector.__class__.__name__}, "
            f"no_ref_tensor_count={hidden_tensor_count}, "
            f"no_ref_tensor_nbytes={hidden_tensor_nbytes}。"
            f"这些 tensor 的固定地址由 graph memory pool 管理，collector 仅保留无所有权引用供 replay 使用。"
        )
        self.graph[handle_token_num] = _CapturedPrefillGraph(
            graph=graph,
            infer_state=infer_state,
            input_tensors=graph_input_tensors,
            output_tensors=graph_out_tensors,
            hidden_collector=graph_hidden_collector,
        )
        self.replay(input_tensors, infer_state)

        return graph_out_tensors

    def _capture_prefill_overlap(
        self,
        prefill_func,
        input_tensors: List[torch.Tensor],
        infer_state: InferStateInfo,
        input_tensors1: List[torch.Tensor],
        infer_state1: InferStateInfo,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        # TODO
        raise NotImplementedError("not impl")

    def capture_prefill(
        self,
        prefill_func,
        input_tensors: List[torch.Tensor],
        infer_state: InferStateInfo,
        input_tensors1: Optional[List[torch.Tensor]] = None,
        infer_state1: Optional[InferStateInfo] = None,
    ):
        """
        Capture the cuda graph for the prefill stage.
        input_tensor1 and infer_state1 is used for the overlap.
        """
        if self.enable_prefill_microbatch_overlap:
            return self._capture_prefill_overlap(
                prefill_func=prefill_func,
                input_tensors=input_tensors,
                infer_state=infer_state,
                input_tensors1=input_tensors1,
                infer_state1=infer_state1,
            )
        else:
            assert input_tensors1 is None and infer_state1 is None
            return self._capture_prefill(
                prefill_func=prefill_func, input_tensors=input_tensors, infer_state=infer_state
            )

    def _replay(self, input_tensors: List[torch.Tensor], infer_state: InferStateInfo) -> Any:
        handle_token_num = infer_state.input_ids.shape[0]
        captured: _CapturedPrefillGraph = self.graph[handle_token_num]
        for graph_in_tensor, in_tensor in zip(captured.input_tensors, input_tensors):
            graph_in_tensor.copy_(in_tensor)

        captured.infer_state.copy_for_prefill_cuda_graph(new_infer_state=infer_state)
        # On the first replay right after capture, infer_state is captured.infer_state.
        # Swap in a fresh collector instance so finish_output cannot clear captured state.
        if infer_state.hidden_collector is captured.hidden_collector:
            infer_state.hidden_collector = captured.hidden_collector.new_instance()
        infer_state.hidden_collector.restore_graph_state(captured.hidden_collector)
        captured.graph.replay(infer_state)

        return captured.output_tensors

    def _replay_overlap(
        self,
        input_tensors: List[torch.Tensor],
        infer_state: InferStateInfo,
        input_tensors1: List[torch.Tensor],
        infer_state1: InferStateInfo,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        raise NotImplementedError("not impl")

    def replay(self, input_tensors, infer_state, input_tensor1=None, infer_state1=None):
        if self.enable_prefill_microbatch_overlap:
            return self._replay_overlap(input_tensors, infer_state, input_tensor1, infer_state1)
        else:
            assert input_tensor1 is None and infer_state1 is None
            return self._replay(input_tensors, infer_state)

    @torch.no_grad()
    def warmup(self, model):
        logger.info("Begin capture prefill cudagraph, remove the --enable_prefill_cudagraph to disable it.")
        # for typing easy
        from .basemodel import TpPartBaseModel

        model: TpPartBaseModel = model
        runtime: HardwareBackendRuntime = get_runtime()
        device: torch.device = runtime.target_device()

        # prefill cuda graph init
        for handle_token_num in self.graph_handle_token_nums[::-1]:
            logger.info(f"Capture prefill cudagraph, handle_token_num: {handle_token_num}")
            total_token_num = handle_token_num
            input_ids = torch.tensor([1 for _ in range(total_token_num)], dtype=torch.int64, device=device)
            b_req_idx = torch.tensor([model.req_manager.HOLD_REQUEST_ID], dtype=torch.int32, device=device)
            b_seq_len = torch.empty(1, dtype=torch.int32, device=device)
            b_seq_len.fill_(total_token_num)
            b_mtp_index = torch.zeros(1, dtype=torch.int32, device=device)
            b_is_decode_req = torch.zeros(1, dtype=torch.bool, device=device)
            b_ready_cache_len = torch.zeros(1, dtype=torch.int32, device=device)
            b_prefill_start_loc = torch.zeros(1, dtype=torch.int32, device=device)

            model_input = ModelInput(
                batch_size=1,
                total_token_num=total_token_num,
                max_q_seq_len=total_token_num,
                max_kv_seq_len=total_token_num,
                max_cache_len=0,
                input_ids=input_ids,
                b_req_idx=b_req_idx,
                b_mtp_index=b_mtp_index,
                b_seq_len=b_seq_len,
                b_is_decode_req=b_is_decode_req,
                b_ready_cache_len=b_ready_cache_len,
                b_prefill_start_loc=b_prefill_start_loc,
                is_prefill=True,
                b_prefill_has_output_cpu=[False],
                multimodal_params=[{"images": [], "audios": []}],
                **model._gen_special_model_input(token_num=total_token_num),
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
            f"Capture repfill cudagraph success, token_num <={self.max_handle_token_num} " f"will infer with cudagraph."
        )

    @torch.no_grad()
    def warmup_overlap(self, model):
        logger.info("Begin capture prefill overlap cudagraph, remove the --enable_prefill_cudagraph to disable it.")
        # for typing easy
        from .basemodel import TpPartBaseModel

        model: TpPartBaseModel = model
        runtime: HardwareBackendRuntime = get_runtime()
        device: torch.device = runtime.target_device()

        for handle_token_num in self.graph_handle_token_nums[::-1]:
            prefill_batches = []
            for micro_batch_index in [0, 1]:
                # dummy prefill, capture the cudagraph
                total_token_num = handle_token_num
                input_ids = torch.tensor([1 for _ in range(total_token_num)], dtype=torch.int64, device=device)
                b_req_idx = torch.tensor([model.req_manager.HOLD_REQUEST_ID], dtype=torch.int32, device=device)
                b_seq_len = torch.empty(1, dtype=torch.int32, device=device)
                b_seq_len.fill_(total_token_num)
                b_mtp_index = torch.zeros(1, dtype=torch.int32, device=device)
                b_is_decode_req = torch.zeros(1, dtype=torch.bool, device=device)
                b_ready_cache_len = torch.zeros(1, dtype=torch.int32, device=device)
                b_prefill_start_loc = torch.zeros(1, dtype=torch.int32, device=device)

                micro_batch = ModelInput(
                    batch_size=1,
                    total_token_num=total_token_num,
                    max_q_seq_len=total_token_num,
                    max_kv_seq_len=total_token_num,
                    max_cache_len=0,
                    input_ids=input_ids,
                    b_req_idx=b_req_idx,
                    b_mtp_index=b_mtp_index,
                    b_seq_len=b_seq_len,
                    b_is_decode_req=b_is_decode_req,
                    b_ready_cache_len=b_ready_cache_len,
                    b_prefill_start_loc=b_prefill_start_loc,
                    is_prefill=True,
                    b_prefill_has_output_cpu=[False],
                    multimodal_params=[{"images": [], "audios": []}],
                    **model._gen_special_model_input(token_num=total_token_num),
                )

                prefill_batches.append(micro_batch)
                del micro_batch

                for var_name, var_value in list(locals().items()):
                    if isinstance(var_value, torch.Tensor):
                        del locals()[var_name]
                runtime.empty_cache()

            _ = model.forward(prefill_batches)

            model.att_state_manager.full_att_allocator.free_all()
            model.req_manager.free_all()

            del prefill_batches

            # release local tensors
            for var_name, var_value in list(locals().items()):
                if isinstance(var_value, torch.Tensor):
                    del locals()[var_name]
            runtime.empty_cache()

        logger.info(
            f"Capture overlap cudagraph success, handle_token_num <={self.max_handle_token_num} "
            f" will infer with cudagraph."
        )


@dataclass
class _CapturedPrefillGraph:
    # 可中断 CUDA Graph 对象，记录交替执行的图段与图外回调，由 _replay 调用回放。
    graph: BreakableCudaGraph
    # 捕获阶段保存的 InferStateInfo，replay 时仅作为静态 tensor 缓冲拷贝目标，不直接传给回调。
    infer_state: InferStateInfo
    # 捕获图入口的无所有权输入 tensor 视图，replay 前从外部输入拷贝覆盖。
    input_tensors: List[torch.Tensor]
    # 捕获图出口的无所有权输出视图（支持张量及 tuple/list/dict/dataclass 嵌套结构），地址由 graph mempool 管理并直接返回给调用方。
    output_tensors: Any
    # 捕获阶段托管了无所有权中间层 hidden 引用的 collector 原型，用于 replay 前恢复引用。
    hidden_collector: object


def _map_tensors(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, tuple):
        items = (_map_tensors(value=item, fn=fn) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_map_tensors(value=item, fn=fn) for item in value]
    if isinstance(value, dict):
        return {key: _map_tensors(value=item, fn=fn) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(
            **{f.name: _map_tensors(value=getattr(value, f.name), fn=fn) for f in fields(value) if f.init}
        )
    return value
