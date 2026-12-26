import torch
import triton
from lightllm.common.types import GraphMode
from lightllm.common.attention.state.manager import AttentionStateManager
from lightllm.common.req_manager import ReqManager
from lightllm.distributed import CustomProcessGroup
from typing import TYPE_CHECKING, Tuple, Any, Optional, List
from .triton_kernel.gen_prefill_params import gen_prefill_params
from .triton_kernel.gen_decode_params import gen_decode_params
from .triton_kernel.multimodal_emb import mark_multimodal_obj
from .batch_objs import ModelInput

if TYPE_CHECKING:
    from lightllm.common.attention.backend.manager import AttentionBackendManager


class InferStateInfo:
    """
    推理时用的信息结构体
    """

    def __init__(self):
        # AttConfig → 这一步该配置的 metadata。create_att_metadata 填入，
        # 层用 att_metadata[backend.att_config] 读取。metadata 不持有 InferStateInfo。
        self.att_metadata: dict = {}

        self.input_ids: torch.Tensor = None
        self.batch_size: int = None
        self.total_token_num: int = None
        self.b_req_idx: torch.Tensor = None
        self.b_ready_cache_len: torch.Tensor = None  # only for prefill prompt cache used.

        self.b_shared_seq_len: torch.Tensor = None  # raw decode radix-cache shared lengths.
        self.b_shared_radix_node_id: torch.Tensor = None  # raw decode radix-node ids.

        self.b_mtp_index: torch.Tensor = None
        # MRoPE position offset propagated from ModelInput.
        self.b_position_delta: torch.Tensor = None

        self.b_seq_len: torch.Tensor = None
        # max_cache_len 用于 prefill 阶段标识请求中最大 cache的kv 的长度
        self.max_cache_len: int = None
        self.is_prefill: bool = None
        self.is_draft_model: bool = False

        self.att_state_manager: AttentionStateManager = None
        # main 和 draft 共用的那一个 AttentionBackendManager。
        self.attention_backend_manager: "AttentionBackendManager" = None
        self.att_state_role: str = "main"  # main 或 draft0 .. draft35，区分共享管理器中的 State 与 backend。
        self.req_manager: ReqManager = None

        self.mem_index: torch.Tensor = None

        self.return_all_prompt_logics: bool = False
        # 在开启 return_all_prompt_logics 模式时，保存整个 prefill 阶段每一个
        # token 位置的 logits，供后续回传 prompt logprobs 信息使用。
        # 仅在 prefill 阶段且需要返回 prompt logprobs 时才会被填充。
        self.prompt_logics: Optional[torch.Tensor] = None
        self.multimodal_params: dict = None
        # 本步的执行方式：eager、捕获 decode CUDA Graph，或为回放准备输入。
        self.graph_mode: GraphMode = GraphMode.EAGER
        self.dist_group: CustomProcessGroup = None

        # 在microbatch overlap的运行模式下，用于标记当前 microbatch 的 index 序号
        # 在一些细节场景下需要有该信息区分一些资源的申请和管理。
        self.microbatch_index: int = 0
        # 标记当前步是否处于 TBO（双微批交错）模式；仅在同时推进两个 microbatch 时为 True。
        self.is_microbatch_overlap: bool = False
        # TBO 模式下指向对端 microbatch 的 greenlet 对象；由 TboInferHelper 绑定并在退出时清空，
        # 避免 CUDA Graph 长期持有已结束的 greenlet 引用。
        self.peer_greenlet: Optional[Any] = None

        # 当前 forward 独占的 hidden state 收集器。普通推理使用短生命周期实例；
        # Prefill CUDA Graph 使用随 graph infer state 长期保存的实例。
        self.hidden_collector = None

        # 衍生使用的管理变量，为了方便扩展接入其他的高性能attention推理算子，在
        # inferstate 基类上添加下面的标记变量，用于扩展。
        # b 开头的tensor变量其shape为[batch_size,]
        # b1 开头的tensor变量其shape为[batch_size + 1,]
        self.b_q_seq_len: torch.Tensor = None
        self.b1_cu_q_seq_len: torch.Tensor = None
        self.b_kv_seq_len: torch.Tensor = None
        self.b1_cu_kv_seq_len: torch.Tensor = None
        self.position_ids: torch.Tensor = None
        self.max_q_seq_len: int = None
        self.max_kv_seq_len: int = None

        # prefill 用
        self.b_q_start_loc: torch.Tensor = None
        # decode 用
        self.b_kv_start_loc: torch.Tensor = None

        # 一些特殊模型，特殊模式使用的输入变量，本身这些变量不适合放在
        # inferstate的基类中，但是为了代码的简洁和方便，都放在基类中
        # 进行管理。注意这些成员变量只会在特定的模型和模式下才会生效。

        # mtp draft model 使用的额外输入参数,
        # 在开启 mtp_mode 时，mtp draft model
        # 的输入会用到，其他模型和场景都不会用到
        self.mtp_draft_input_hiddens: Optional[torch.Tensor] = None

    def init_some_extra_state(self, model):
        if self.is_prefill:
            (
                self.b_q_seq_len,
                self.b1_cu_q_seq_len,
                self.b_kv_seq_len,
                self.b1_cu_kv_seq_len,
                self.position_ids,
            ) = gen_prefill_params(
                input_token_num=self.input_ids.shape[0],
                b_ready_cache_len=self.b_ready_cache_len,
                b_seq_len=self.b_seq_len,
            )
            self.b_q_start_loc = self.b1_cu_q_seq_len[0:-1]
        else:
            (
                self.b_q_seq_len,
                self.b1_cu_q_seq_len,
                self.b_kv_seq_len,
                self.b1_cu_kv_seq_len,
                self.position_ids,
            ) = gen_decode_params(self.b_seq_len)
            self.b_kv_start_loc = self.b1_cu_kv_seq_len[0:-1]

    def prepare_decode(self):
        """Prepare model metadata inside the decode forward and its CUDA Graph."""

    def copy_for_cuda_graph(self, new_infer_state: "InferStateInfo"):
        for attr_name, attr_value in vars(new_infer_state).items():
            if isinstance(attr_value, torch.Tensor):
                attr_ = getattr(self, attr_name, None)
                if attr_ is not None and attr_.data_ptr() != attr_value.data_ptr():
                    attr_.copy_(attr_value, non_blocking=True)
            elif attr_name == "att_metadata":
                self._copy_att_metadata(attr_value)
        return

    def _copy_att_metadata(self, new_metadata: dict) -> None:
        """Copy attention-metadata tensors into the buffers the captured graph reads.

        A replay builds a new metadata, the same way a decode state is initialized on main, then this
        copies each tensor field into the captured metadata.
        """
        old_metadata = getattr(self, "att_metadata", None)
        if not isinstance(old_metadata, dict) or not isinstance(new_metadata, dict):
            return
        for key, new_state in new_metadata.items():
            old_state = old_metadata.get(key)
            if old_state is None or new_state is None or old_state is new_state:
                continue
            new_fields = getattr(new_state, "__dict__", None)
            if not isinstance(new_fields, dict):
                continue
            for name, value in new_fields.items():
                if not isinstance(value, torch.Tensor):
                    continue
                kept = getattr(old_state, name, None)
                if isinstance(kept, torch.Tensor) and kept.data_ptr() != value.data_ptr():
                    kept.copy_(value, non_blocking=True)

    @classmethod
    def get_tbo_stream(cls) -> torch.cuda.Stream:
        """按需申请并复用绑定在 cls 类对象上的 TBO 专用 CUDA 流（当前仅预留接口，尚未接入调用点）。

        功能说明：
            用于普通（非 DeepEP）TBO 模式下承载 NCCL 集合通信操作（如 BaseLayerInfer 中的
            all_gather / reduce_scatter / all_reduce），将其放到独立于默认计算流的通信流中
            异步执行，再配合 yield_microbatch() 与对端微批的计算流重叠。

        TODO:
            - 在普通模式 TBO 的 NCCL 通信路径（如 `_tpsp_allgather`、`_tpsp_reduce` 等）中接入该流：
              1. 通信流等待计算流完成前置依赖（`tbo_stream.wait_stream(compute_stream)`）；
              2. 在 `with torch.cuda.stream(tbo_stream):` 内发起 NCCL 通信，并对相关张量执行
                 `record_stream(tbo_stream)` 防止提前复用释放；
              3. 退出流上下文后调用 `infer_state.yield_microbatch()` 切换对端微批并发执行计算；
              4. 恢复后在计算流上等待通信完成（`compute_stream.wait_stream(tbo_stream)`）。
            - 验证该流在 decode CUDA Graph capture / replay 及 main / draft 多子类场景下的同步与复用行为。
        """
        stream: Optional[torch.cuda.Stream] = getattr(cls, "_tbo_stream", None)
        if stream is None:
            stream = torch.cuda.Stream()
            cls._tbo_stream = stream
        return stream

    def yield_microbatch(self) -> None:
        """在 TBO 模式下直接切换到对端 microbatch；非 TBO 或对端已结束时为空操作。"""
        if self.is_microbatch_overlap and self.peer_greenlet is not None and not self.peer_greenlet.dead:
            self.peer_greenlet.switch()

    # 用于 prefill cuda graph 的专用功能接口
    def prefill_cuda_graph_create_graph_obj(self):
        if not hasattr(self, "prefill_cuda_graph_exe_list"):
            self.prefill_cuda_graph_exe_list = []
        graph_obj = torch.cuda.CUDAGraph()
        capture_graph = torch.cuda.graph(graph_obj, pool=self.mem_pool)
        self.prefill_cuda_graph_exe_list.append((graph_obj, capture_graph))
        return

    def prefill_cuda_graph_get_current_capture_graph(self) -> torch.cuda.graph:
        assert len(self.prefill_cuda_graph_exe_list) > 0, "no cuda graph exe obj found"
        if isinstance(self.prefill_cuda_graph_exe_list[-1], tuple):
            return self.prefill_cuda_graph_exe_list[-1][1]
        else:
            return self.prefill_cuda_graph_exe_list[-2][1]

    def prefill_cuda_graph_add_cpu_runnning_func(self, func, after_graph: torch.cuda.graph):
        if not hasattr(self, "prefill_cuda_graph_exe_list"):
            self.prefill_cuda_graph_exe_list = []
        if after_graph is None:
            self.prefill_cuda_graph_exe_list.append(func)
            return

        for i, e in enumerate(self.prefill_cuda_graph_exe_list):
            if isinstance(e, tuple) and e[1] == after_graph:
                self.prefill_cuda_graph_exe_list.insert(i + 1, func)
                return
        assert False, "after_graph not found in prefill_cuda_graph_exe_list"

    def prefill_replay(self, new_infer_state: "InferStateInfo"):
        for func in self.prefill_cuda_graph_exe_list:
            if isinstance(func, tuple):
                graph_obj, _ = func
                graph_obj.replay()
            else:
                func(new_infer_state)
        return

    def copy_for_prefill_cuda_graph(self, new_infer_state: "InferStateInfo"):
        for attr_name, attr_value in vars(new_infer_state).items():
            if isinstance(attr_value, torch.Tensor):
                attr_ = getattr(self, attr_name, None)
                if attr_ is not None and attr_.data_ptr() != attr_value.data_ptr() and attr_.shape == attr_value.shape:
                    attr_.copy_(attr_value, non_blocking=True)
        return
