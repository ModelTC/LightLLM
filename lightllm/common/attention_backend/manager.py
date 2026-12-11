"""在模型加载期按角色登记各层 Attention 后端，并在每步前向时按配置组生成共享 metadata。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional

import torch

from lightllm.common.attention_backend import selector
from lightllm.common.attention_backend.backend import AttentionBackend, AttentionBuildInfo
from lightllm.utils.dist_utils import get_current_device_id
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger

if TYPE_CHECKING:
    from lightllm.common.basemodel.basemodel import TpPartBaseModel
    from lightllm.common.basemodel.infer_struct import InferStateInfo

logger = init_logger(__name__)


@dataclass(frozen=True)
class LayerAttentionConfig:
    """单个模型层在 prefill 与 decode 阶段的静态配置对，由 layer.attention_config(model) 返回。"""

    # prefill 阶段使用的静态 AttConfig；该层不参与 prefill（如仅做 decode 的草稿层）时为 None。
    prefill: Any
    # decode 阶段使用的静态 AttConfig；该层不参与 decode 时为 None。
    decode: Any


class AttentionBackendManager:
    """按模型角色管理各层 Attention 后端实例、共享工作区与步级 metadata。

    主模型创建一个管理器并与草稿模型（draft0 .. draft35）共用，与 AttentionStateManager 对称。
    同一角色内相同 (phase, microbatch_index, AttConfig) 的层共享同一个后端实例；不同角色始终使用
    各自独立的实例，因为实例会保存所属角色的跨步缓冲与 CUDA Graph 捕获状态。
    """

    # --- 构造函数 ---
    def __init__(self):
        # 全部角色共享的一块临时 workspace（按各后端 get_scratch_buffer_bytes 最大值分配，例如 FlashInfer workspace）。
        self._scratch: Optional[torch.Tensor] = None
        # 步内顺序切片复用缓冲，按所有 (role, phase) 所需总量的最大值分配一次。
        self._reused: Optional[torch.Tensor] = None
        # 下一次 alloc_reused_bytes 的字节游标，每次建步级 metadata 前重置为 0。
        self._reused_cursor = 0
        # finish_backend_registration() 置位；之后的查表、工作区分配和建步才会放行。
        self._backend_registration_finished = False
        # init_shared_workspace() 分配完 _scratch 与 _reused 后置位，防止重复分配。
        self._workspace_initialized = False
        # 嵌套索引结构：role → phase → microbatch_index → AttConfig → 对应的后端实例。
        #
        # group_backends
        # ├── "main"
        # │   ├── "prefill"
        # │   │   ├── 0 → AttConfig → AttentionBackend
        # │   │   └── 1 → AttConfig → AttentionBackend   # 仅开启 prefill microbatch overlap 时存在
        # │   └── "decode"
        # │       └── 0 → AttConfig → AttentionBackend
        # └── "draft0"
        #     ├── "prefill" → {}
        #     └── "decode"
        #         ├── 0 → AttConfig → AttentionBackend
        #         └── 1 → AttConfig → AttentionBackend   # 仅开启 decode microbatch overlap 时存在
        #
        # 同角色、同阶段、同 microbatch 下 AttConfig 相同的层共享同一个后端实例；
        # AttConfig 为 None 的层不登记；没有任何 attention state 的纯 FFN 角色两个阶段均为空字典。
        self.group_backends: dict[str, dict[str, dict[int, dict[Any, AttentionBackend]]]] = {}
        # 扁平查找表：(role, phase, microbatch_index, logical_layer_id) → 该层运行使用的后端实例，
        # 供 get_backend() 快速读取，并与 group_backends 中对应配置指向同一个实例。
        self._layer_backends: dict[tuple[str, str, int, int], AttentionBackend] = {}

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        """任一已登记后端在 GPU 上要求禁止与 CPU cache 异步拷贝流重叠时返回 True。"""
        self._require_backend_registration()
        return any(backend.requires_cpu_cache_sync for backend in self._layer_backends.values())

    # --- 登记 ---
    def register_backends(self, model: TpPartBaseModel) -> None:
        """遍历模型各层的 attention_config(model)，为当前角色选定并登记各配置组的后端实例。

        必须在 KV 容量估算与 warmup 之前完成，确保不支持的 AttConfig 在加载期直接失败。
        没有任何 attention state 的纯 FFN 角色（如纯前馈草稿模型）直接跳过登记。
        """
        if self._backend_registration_finished:
            raise RuntimeError("attention backend registration is already finished")
        role = model.att_state_role
        if role in self.group_backends:
            raise RuntimeError(f"attention backends of {role} are already registered")
        # 新增角色会改变全局最大 scratch 需求，先清缓存以便后续重算。
        AttentionBackendManager._max_backend_scratch_bytes.cache_clear()
        args = model.args
        states = model.att_state_manager
        grouped: dict[str, dict[Any, list[int]]] = {phase: {} for phase in ("prefill", "decode")}
        groups = self.group_backends[role] = {phase: {} for phase in ("prefill", "decode")}
        if not (states.get_full_attention_states(role) or states.get_bounded_attention_states(role)):
            return
        rows_per_request = model.mtp_manager.get_decode_tokens_per_request(model.is_mtp_draft_model)
        build_info = AttentionBuildInfo(
            page_size=args.page_size,
            max_seq_len=model.max_seq_length,
            graph_max_batch_size=model.graph_max_batch_size,
            diverse_mode=args.diverse_mode,
            max_decode_rows=self._decode_row_capacity(
                running_max_req_size=args.running_max_req_size,
                mtp_step=args.mtp_step,
                tp_world_size=model.tp_world_size_,
                enable_tpsp_mix_mode=args.enable_tpsp_mix_mode,
                graph_max_batch_size=model.graph_max_batch_size,
            ),
            graph_max_kv_seq_len=model.graph_max_len_in_batch,
            max_decode_rows_per_request=rows_per_request,
            dynamic_verify=(
                rows_per_request > 1
                and not model.is_mtp_draft_model
                and bool(getattr(args, "mtp_dynamic_verify", False))
            ),
        )
        for layer in model.layers_infer:
            config = layer.attention_config(model)
            for phase, att_config in (
                ("prefill", config.prefill),
                ("decode", config.decode),
            ):
                if att_config is None:
                    continue
                grouped[phase].setdefault(att_config, []).append(layer.layer_num_)
        selection = selector.BackendSelector(args, build_info=build_info, role=role)
        for phase, layers_by_config in grouped.items():
            if not layers_by_config:
                continue
            for microbatch_index in self._microbatch_indexes(model, phase):
                configs = groups[phase][microbatch_index] = {}
                for att_config, layer_ids in layers_by_config.items():
                    backend = selection.select(
                        att_config=att_config,
                        phase=phase,
                        microbatch_index=microbatch_index,
                    )
                    configs[att_config] = backend
                    for layer_id in layer_ids:
                        self._layer_backends[role, phase, microbatch_index, layer_id] = backend

        for phase, phase_groups in groups.items():
            for microbatch_index, configs in phase_groups.items():
                backend_names = ", ".join(type(backend).__name__ for backend in configs.values())
                logger.info(f"{role} {phase} microbatch {microbatch_index} attention backends: {backend_names}")

    def finish_backend_registration(self) -> None:
        """锁定后端登记状态，表示全部模型角色均已登记完毕。

        调用之后不可再调用 register_backends；共享工作区分配、后端查询和步级元数据构建均依赖此状态。
        """
        if self._backend_registration_finished:
            raise RuntimeError("attention backend registration is already finished")
        self._backend_registration_finished = True

    # --- 层间复用 ---
    def scratch_tensor(self, nbytes: Optional[int] = None) -> torch.Tensor:
        """返回全局共享的 scratch workspace；传入 nbytes 时做边界校验并返回对应长度的前缀切片。"""
        self._require_backend_registration()
        if self._scratch is None:
            raise RuntimeError("scratch workspace is not initialized")
        if nbytes is None:
            return self._scratch
        if nbytes <= 0:
            raise ValueError(f"scratch bytes must be positive, got {nbytes}")
        if nbytes > self._scratch.numel():
            raise RuntimeError(f"scratch allocation needs {nbytes} bytes but the workspace has {self._scratch.numel()}")
        return self._scratch[:nbytes]

    def alloc_reused_bytes(self, nbytes: int) -> torch.Tensor:
        """从 reused 共享缓冲的当前游标切出 nbytes 字节并推进游标（需在 init_shared_workspace 之后调用）。

        每次建步时重置游标，同一步内各配置组与 overlap 两个 microbatch 顺序往下切分互不重叠；
        游标每次向上对齐到 256 字节，保证后续切片做 int32/bf16 视图时的地址对齐。不同角色与不同阶段不并发执行，
        共用同一游标，总大小已在初始化时按最大 (role, phase) 需求总和预留。
        """
        self._require_backend_registration()
        if not self._workspace_initialized or self._reused is None:
            raise RuntimeError("reused workspace is not initialized")
        if nbytes <= 0:
            raise ValueError(f"reused bytes must be positive, got {nbytes}")
        offset = self._reused_cursor
        # 向上对齐到 256 字节，保证下一段切片转为 int32/bf16 视图时满足对齐要求。
        end = (offset + nbytes + 255) // 256 * 256
        if end > self._reused.numel():
            raise RuntimeError(f"reused allocation needs {end} bytes but the workspace has {self._reused.numel()}")
        self._reused_cursor = end
        return self._reused[offset : offset + nbytes]

    def init_shared_workspace(self) -> None:
        """一次性分配全管理器共享的 scratch 与 reused 两块显存张量。

        - scratch：取全部已登记实例 get_scratch_buffer_bytes() 的最大值，各后端按前缀复用。
        - reused：对每个 (role, phase) 累加其下所有 microbatch 实例的对齐需求，取最大值分配；
          prefill-only 节点不跑 decode 图与 metadata，统计时会跳过 decode 阶段。
        必须在全部角色登记完成后调用一次；分配后的固定地址会在 warmup 与 CUDA Graph 捕获中长期保持不变。
        """
        self._require_backend_registration()
        if self._workspace_initialized:
            raise RuntimeError("shared workspace is already initialized")
        scratch_size = self._max_backend_scratch_bytes()
        reused_size = self._max_role_phase_reused_bytes()
        device = get_current_device_id()
        self._scratch = torch.empty(scratch_size, dtype=torch.int8, device=device) if scratch_size else None
        self._reused = torch.empty(reused_size, dtype=torch.int8, device=device) if reused_size else None
        self._workspace_initialized = True

    # --- 查询 ---
    @lru_cache(maxsize=8192)
    def get_backend(
        self, model_role: str, phase: str, logical_layer_id: int, microbatch_index: int
    ) -> AttentionBackend:
        """查询指定模型角色、阶段、microbatch 序号与逻辑层号绑定的后端实例。"""
        self._require_backend_registration()
        return self._layer_backends[model_role, phase, microbatch_index, logical_layer_id]

    @lru_cache(maxsize=64)
    def has_attention(self, model_role: str) -> bool:
        """判断该角色是否登记过任意 attention 后端（登记锁定后结果固定）。"""
        self._require_backend_registration()
        return any(
            configs for phase_groups in self.group_backends[model_role].values() for configs in phase_groups.values()
        )

    # --- 每步 ---
    def create_att_metadata_by_group(self, infer_state: InferStateInfo) -> dict[Any, Any]:
        """重置 reused 游标，并为单个非 overlap 步构造所属角色与阶段各 AttConfig 组的 metadata。"""
        self._require_backend_registration()
        self._reset_reused_bytes()
        return self._create_att_metadata(infer_state)

    def create_microbatch_overlap_att_metadata(
        self,
        infer_state: InferStateInfo,
        infer_state1: InferStateInfo,
    ) -> tuple[dict[Any, Any], dict[Any, Any]]:
        """在同一个 reused 游标周期内连续构造 overlap 两个 microbatch（0 和 1）的 metadata。

        两个 infer_state 必须属于同一角色与同一阶段且 microbatch_index 分别为 0 和 1；
        仅在最开始重置一次游标，保证 microbatch 1 切出的 reused 区间排在 microbatch 0 之后互不覆盖。
        """
        self._require_backend_registration()
        assert infer_state.att_state_role == infer_state1.att_state_role, "overlap microbatches must share one role"
        assert infer_state.is_prefill == infer_state1.is_prefill, "overlap microbatches must share one phase"
        assert (infer_state.microbatch_index, infer_state1.microbatch_index) == (
            0,
            1,
        ), "overlap microbatches must use indexes 0 and 1"
        self._reset_reused_bytes()
        return self._create_att_metadata(infer_state), self._create_att_metadata(infer_state1)

    @lru_cache(maxsize=1)
    def _max_backend_scratch_bytes(self) -> int:
        """计算全部已登记后端实例声明的 get_scratch_buffer_bytes() 最大值。"""
        scratch_bytes = 0
        for role_groups in self.group_backends.values():
            for phase_groups in role_groups.values():
                for configs in phase_groups.values():
                    for backend in configs.values():
                        scratch_bytes = max(scratch_bytes, backend.get_scratch_buffer_bytes())
        return scratch_bytes

    def _max_role_phase_reused_bytes(self) -> int:
        """按 (role, phase) 累加其中各实例 256 字节对齐后的 reused 需求，返回所有组中的最大值。"""
        phases = ("prefill",) if get_env_start_args().run_mode == "prefill" else ("prefill", "decode")
        high = 0
        for role_groups in self.group_backends.values():
            for phase in phases:
                cursor = 0
                for configs in role_groups.get(phase, {}).values():
                    for backend in configs.values():
                        nbytes = backend.get_reused_buffer_bytes()
                        if nbytes > 0:
                            # 每次切片按 256 字节对齐累加，与 alloc_reused_bytes 运行期推进规则一致。
                            cursor = (cursor + nbytes + 255) // 256 * 256
                high = max(high, cursor)
        return high

    def _create_att_metadata(self, infer_state: InferStateInfo) -> dict[Any, Any]:
        """按当前 infer_state 的 (role, phase, microbatch_index)，为该组每个 AttConfig 构造一份 metadata。

        返回映射以 AttConfig 为键、以对应 backend.create_att_metadata(infer_state) 的结果为值，
        层代码通过 infer_state.att_metadata[backend.att_config] 取用；未登记后端的阶段返回 {}。

        例如主模型在 decode microbatch 0 同时包含 GQA 与 GDN 混合层时返回：

        {
            GQAAttConfig(...): FA3DecodeMetadata(...),
            GDNAttConfig(...): NativeDecodeMetadata(...),
        }
        """
        role = infer_state.att_state_role
        phase = "prefill" if infer_state.is_prefill else "decode"
        phase_groups = self.group_backends[role][phase]
        if not phase_groups:
            return {}
        groups = phase_groups[infer_state.microbatch_index]
        if not groups:
            return {}
        return {key: backend.create_att_metadata(infer_state) for key, backend in groups.items()}

    def _reset_reused_bytes(self) -> None:
        self._reused_cursor = 0

    def _require_backend_registration(self) -> None:
        if not self._backend_registration_finished:
            raise RuntimeError("attention backend registration is not finished")

    # --- 辅助函数 ---
    # 以下辅助方法从 register_backends 抽出，仅在模型加载登记期使用。
    def _microbatch_indexes(self, model: TpPartBaseModel, phase: str) -> tuple[int, ...]:
        """返回该模型角色在指定阶段需要登记的 microbatch 序号元组。

        0 为未拆分的常规批；对应阶段开启 microbatch overlap 时追加 1（草稿模型沿用与主模型相同的阶段开关）。
        """
        enabled = (
            getattr(model.args, "enable_prefill_microbatch_overlap", False)
            if phase == "prefill"
            else getattr(model.args, "enable_decode_microbatch_overlap", False)
        )
        return (0, 1) if enabled else (0,)

    def _decode_row_capacity(
        self,
        running_max_req_size: int,
        mtp_step: int,
        tp_world_size: int,
        enable_tpsp_mix_mode: bool,
        graph_max_batch_size: int,
    ) -> int:
        """计算单步 decode 最多可能容纳的 query 行数上限（供 AttentionBuildInfo 固定容量）。

        由 running_max_req_size * (mtp_step + 1) 算得后按 TPSP 与图最大 batch 对齐，保证 eager 与 CUDA Graph
        步可共用同一套预分配页索引缓冲，小 batch 图只需取该容量前缀即可。
        """
        rows = running_max_req_size * (mtp_step + 1)
        if enable_tpsp_mix_mode:
            rows = (rows + tp_world_size - 1) // tp_world_size * tp_world_size
        return max(rows, graph_max_batch_size)
