from functools import lru_cache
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
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        tensor_cls = torch.Tensor
        self_get = vars(self).get
        append_pair = pairs.append
        for attr_name, attr_value in vars(new_infer_state).items():
            if isinstance(attr_value, tensor_cls):
                attr_ = self_get(attr_name)
                if isinstance(attr_, tensor_cls) and attr_.data_ptr() != attr_value.data_ptr():
                    append_pair((attr_, attr_value))
            elif attr_name == "att_metadata":
                self._collect_att_metadata_copies(new_metadata=attr_value, pairs=pairs)
        self._batch_copy_tensors(pairs=pairs)
        return

    def _copy_att_metadata(self, new_metadata: dict) -> None:
        """Copy attention-metadata tensors into the buffers the captured graph reads.

        A replay builds a new metadata, the same way a decode state is initialized on main, then this
        copies each tensor field into the captured metadata.
        """
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._collect_att_metadata_copies(new_metadata=new_metadata, pairs=pairs)
        self._batch_copy_tensors(pairs=pairs)

    def _collect_att_metadata_copies(self, new_metadata: dict, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        old_metadata = vars(self).get("att_metadata")
        if not isinstance(old_metadata, dict) or not isinstance(new_metadata, dict):
            return
        tensor_cls, append_pair = torch.Tensor, pairs.append
        for key, new_state in new_metadata.items():
            old_state = old_metadata.get(key)
            if old_state is None or new_state is None or old_state is new_state:
                continue
            new_fields = getattr(new_state, "__dict__", None)
            if not isinstance(new_fields, dict):
                continue
            for name, value in new_fields.items():
                if not isinstance(value, tensor_cls):
                    continue
                kept = getattr(old_state, name, None)
                if isinstance(kept, tensor_cls) and kept.data_ptr() != value.data_ptr():
                    append_pair((kept, value))

    def copy_for_prefill_cuda_graph(self, new_infer_state: "InferStateInfo"):
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        tensor_cls, self_get, append_pair = torch.Tensor, vars(self).get, pairs.append
        for attr_name, attr_value in vars(new_infer_state).items():
            if isinstance(attr_value, tensor_cls):
                attr_ = self_get(attr_name)
                if (
                    isinstance(attr_, tensor_cls)
                    and attr_.data_ptr() != attr_value.data_ptr()
                    and attr_.shape == attr_value.shape
                ):
                    append_pair((attr_, attr_value))
        self._batch_copy_tensors(pairs=pairs)
        return

    @staticmethod
    @lru_cache(maxsize=1)
    def _foreach_view_dtypes() -> dict[torch.dtype, tuple[torch.dtype, int]]:
        """返回允许批拷贝的非复数/非量化 dtype 到 (等宽整数视图 dtype, 对齐掩码) 的映射。"""
        u8 = ("bool", "uint8", "int8", "float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu", "float4_e2m1fn_x2")
        specs = (
            (torch.uint8, 0, u8),
            (torch.int16, 1, ("int16", "uint16", "float16", "bfloat16")),
            (torch.int32, 3, ("int32", "uint32", "float32")),
            (torch.int64, 7, ("int64", "uint64", "float64")),
        )
        return {
            dt: (view_dt, mask)
            for view_dt, mask, names in specs
            for name in names
            if (dt := getattr(torch, name, None)) is not None
        }

    @staticmethod
    def _launch_grouped_copies(batched: dict[Any, tuple[list[torch.Tensor], list[torch.Tensor]]]) -> None:
        for dsts, srcs in batched.values():
            if len(dsts) == 1:
                dsts[0].copy_(srcs[0], non_blocking=True)
            else:
                torch._foreach_copy_(dsts, srcs, non_blocking=True)

    @staticmethod
    def _has_dev_conflict(events: list[tuple[int, int]]) -> bool:
        events.sort()
        max_w, max_r = -1, -1
        for lo, hi in events:
            if hi > 0:
                if lo < max_w or lo < max_r:
                    return True
                if hi > max_w:
                    max_w = hi
            elif lo < max_w:
                return True
            else:
                r_end = -hi
                if r_end > max_r:
                    max_r = r_end
        return False

    @staticmethod
    def _is_fast_cuda_batch(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> bool:
        tensor_cls = torch.Tensor
        first_dst = pairs[0][0]
        if type(first_dst) is not tensor_cls or not first_dst.is_cuda:
            return False
        dev = first_dst.device
        for dst, src in pairs:
            if not (
                type(dst) is tensor_cls is type(src)
                and dst.device == dev == src.device
                and dst.dtype is src.dtype
                and dst.shape == src.shape
                and dst.is_contiguous()
                and src.is_contiguous()
                and not dst.is_neg()
                and not src.is_neg()
            ):
                return False
        return True

    @staticmethod
    def _upgrade_prefix_entry(
        batched: dict[Any, Any],
        events: list[tuple[int, int]],
        dst: torch.Tensor,
        src: torch.Tensor,
        view_dtype: torch.dtype,
        span: tuple[int, int, int, int],
    ) -> bool:
        dp, de, sp, se = span
        dsts, srcs = batched.get(view_dtype, ((), ()))
        for i, prev_dst in enumerate(dsts):
            if prev_dst.data_ptr() == dp:
                dsts[i], srcs[i] = dst.view(view_dtype), src.view(view_dtype)
                for j in range(0, len(events), 2):
                    if events[j][0] == dp and events[j + 1][0] == sp:
                        events[j], events[j + 1] = (dp, de), (sp, -se)
                        return True
        return False

    @classmethod
    def _try_batch_single_device(cls, pairs: list[tuple[torch.Tensor, torch.Tensor]], view_map: dict[Any, Any]) -> bool:
        view_map_get = view_map.get
        batched: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        events: list[tuple[int, int]] = []
        ev_append = events.append
        seen: dict[int, tuple[int, int]] = {}
        for dst, src in pairs:
            info = view_map_get(dst.dtype)
            if info is None:
                return False
            dp, sp = dst.data_ptr(), src.data_ptr()
            if (dp | sp) & info[1]:
                return False
            nbytes = dst.nbytes
            if nbytes == 0 or dp == sp:
                continue
            de, se, view_dtype = dp + nbytes, sp + nbytes, info[0]
            prev_sp, prev_end = seen.get(dp, (-1, -1))
            if prev_sp == sp:
                if prev_end >= de:
                    continue
                if cls._upgrade_prefix_entry(
                    batched=batched, events=events, dst=dst, src=src, view_dtype=view_dtype, span=(dp, de, sp, se)
                ):
                    seen[dp] = (sp, de)
                    continue
            seen[dp] = (sp, de)
            ev_append((dp, de))
            ev_append((sp, -se))
            if dst.dtype is not view_dtype:
                dst, src = dst.view(view_dtype), src.view(view_dtype)
            group = batched.get(view_dtype)
            if group is None:
                batched[view_dtype] = ([dst], [src])
            else:
                group[0].append(dst)
                group[1].append(src)
        if cls._has_dev_conflict(events=events):
            return False
        cls._launch_grouped_copies(batched=batched)
        return True

    @staticmethod
    def _is_general_cuda_pair(dst: torch.Tensor, src: torch.Tensor, grad_enabled: bool) -> bool:
        if not (type(dst) is torch.Tensor is type(src) and dst.is_cuda and dst.dtype is src.dtype):
            return False
        if dst.shape != src.shape or not (dst.is_contiguous() and src.is_contiguous()):
            return False
        if dst.is_neg() or src.is_neg() or (grad_enabled and (dst.requires_grad or src.requires_grad)):
            return False
        return dst.device == src.device

    @classmethod
    def _resolve_general_pair(
        cls, dst: torch.Tensor, src: torch.Tensor, view_map: dict[Any, Any], grad_enabled: bool
    ) -> Optional[tuple[torch.device, torch.dtype, int, int]]:
        info = view_map.get(dst.dtype)
        if info is None or not cls._is_general_cuda_pair(dst=dst, src=src, grad_enabled=grad_enabled):
            return None
        dp, sp = dst.data_ptr(), src.data_ptr()
        return None if (dp | sp) & info[1] else (dst.device, info[0], dp, sp)

    @staticmethod
    def _has_range_hazard(d_list: Any, s_list: Any, dp: int, de: int, sp: int, se: int) -> bool:
        return (
            any(dp < b1 and b0 < de for b0, b1 in d_list)
            or any(dp < b1 and b0 < de for b0, b1 in s_list)
            or any(sp < b1 and b0 < se for b0, b1 in d_list)
        )

    @classmethod
    def _batch_copy_general(cls, pairs: list[tuple[torch.Tensor, torch.Tensor]], view_map: dict[Any, Any]) -> None:
        grad_enabled = torch.is_grad_enabled()
        batched, ranges, seen = {}, {}, {}
        for dst, src in pairs:
            resolved = cls._resolve_general_pair(dst=dst, src=src, view_map=view_map, grad_enabled=grad_enabled)
            if resolved is None:
                if dst.is_cuda or src.is_cuda:
                    cls._launch_grouped_copies(batched=batched)
                    batched, ranges, seen = {}, {}, {}
                dst.copy_(src, non_blocking=True)
                continue
            dev, view_dtype, dp, sp = resolved
            nbytes = dst.nbytes
            if nbytes == 0 or dp == sp:
                continue
            de, se = dp + nbytes, sp + nbytes
            prev_src, prev_end = seen.get((dev, dp), (-1, -1))
            if prev_src == sp and prev_end >= de:
                continue
            d_list, s_list = ranges.get(dev, ((), ()))
            is_self = abs(dp - sp) < nbytes
            if is_self or cls._has_range_hazard(d_list=d_list, s_list=s_list, dp=dp, de=de, sp=sp, se=se):
                cls._launch_grouped_copies(batched=batched)
                batched, ranges, seen = {}, {}, {}
            if is_self:
                dst.copy_(src, non_blocking=True)
                continue
            dev_ranges = ranges.setdefault(dev, ([], []))
            dev_ranges[0].append((dp, de))
            dev_ranges[1].append((sp, se))
            seen[(dev, dp)] = (sp, de)
            group = batched.setdefault((dev, view_dtype), ([], []))
            group[0].append(dst.view(view_dtype))
            group[1].append(src.view(view_dtype))
        cls._launch_grouped_copies(batched=batched)

    @classmethod
    def _batch_copy_tensors(cls, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """按设备与元素字节宽合并连续 CUDA 张量拷贝，严格保持逐张量顺序与逐位一致。

        仅对同设备、同 dtype/shape、双侧连续、按元素字节宽对齐且非复数/量化/``neg`` 的原生
        ``torch.Tensor`` 经等宽整数视图调用 ``torch._foreach_copy_``；按设备对绝对字节区间
        ``[data_ptr, data_ptr + nbytes)`` 校验读写依赖（覆盖切片、DLPack、``set_`` 与跨 dtype 别名），
        无冲突时单设备快路径一次提交，其余场景逐段落盘并回退 ``copy_``；空/单张量走 O(1) 快路径。
        """
        if len(pairs) <= 1:
            if pairs:
                pairs[0][0].copy_(pairs[0][1], non_blocking=True)
            return
        view_map = cls._foreach_view_dtypes()
        if (
            cls._is_fast_cuda_batch(pairs=pairs)
            and not (torch.is_grad_enabled() and any(d.requires_grad or s.requires_grad for d, s in pairs))
            and cls._try_batch_single_device(pairs=pairs, view_map=view_map)
        ):
            return
        cls._batch_copy_general(pairs=pairs, view_map=view_map)
