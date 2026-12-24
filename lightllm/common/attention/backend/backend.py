"""Attention 后端基类以及建步与前向计算的数据契约。

命名按生命周期与作用域区分：
- AttConfig：单个 attention 算子族的静态配置，模型加载时确定，由 AttentionBackend 实例持有；
  具体子类如 GQAAttConfig、GDNAttConfig、QSAAttConfig 等。
- LayerAttentionConfig：模型单层返回给 manager 的 (prefill, decode) 配置对，本身不是 AttConfig。
- AttentionBuildInfo：登记该角色后端时已固定的容量上限（页大小、最大序列长度、CUDA Graph 上限等）。
- InferStateInfo：单步前向的请求布局、KV 页表/状态索引等步级上下文。
- AttentionMetadata：单步内同一 (role, phase, microbatch_index, AttConfig) 共享的步级元数据，
  由 backend.create_att_metadata() 生成并写入 infer_state.att_metadata[att_config]。
- AttInputs：单层单次 forward() 借用的输入张量（q、KV cache 视图、scale、稀疏索引或线性状态视图等）。

分阶段与实例共享约定：
- PrefillAttentionBackend 与 DecodeAttentionBackend 分别代表 prefill 与 decode 两个阶段。
- 在同一 (role, phase, microbatch_index) 下，AttConfig 相同的模型层共用同一个 AttentionBackend 实例。
- backend 实例会保存本角色跨步复用的 CUDA Graph 缓冲，但不长期持有 InferStateInfo。
- 步级 metadata 在每步首层执行前（CUDA Graph 捕获区域之外）统一构造，KV cache 由调用方在 attention 之前写入。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any, Generic, Optional, TypeVar

import torch

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

AttConfig = TypeVar("AttConfig")
AttentionMetadata = TypeVar("AttentionMetadata")
AttInputs = TypeVar("AttInputs")


@dataclass(frozen=True)
class AttentionBuildInfo:
    """构建 AttentionBackend 实例时已固定的模型与启动期容量配置。

    main 与 draft 模型各自构造自己的 AttentionBuildInfo（例如 draft 模型的 decode 行数与图上限可能不同于 main）。
    各 backend 在 __init__ 中按需读取所需字段，不长期持有本对象。
    """

    # KV cache 的物理页大小（来自启动参数 --page_size）。
    page_size: int
    # 该模型实例允许的最大序列总长度（用于预计算页表列数、最大页数等容量）。
    max_seq_len: int
    # decode CUDA Graph 支持的最大 batch size（非图模式也用于容量估算）。
    graph_max_batch_size: int
    # 是否启用 diverse decode 模式（影响分块并行与分组逻辑）。
    diverse_mode: bool
    # 单步 decode 最多容纳的 query 行数：已按 MTP 步数展开、TP/SP 对齐，且不小于 graph_max_batch_size。
    max_decode_rows: int
    # decode CUDA Graph 允许达到的最大 KV 长度；未启用 decode 图时为 None。
    graph_max_kv_seq_len: Optional[int]
    # 单个请求在 decode 阶段贡献的 query 行数（非投机为 1，投机/MTP 时主模型为 mtp_step + 1）。
    max_decode_rows_per_request: int
    # 主模型是否启用动态投机验证（每个请求每步可接受变长草稿 token）。
    dynamic_verify: bool


class AttentionBackend(ABC, Generic[AttConfig, AttentionMetadata, AttInputs]):
    """负责单组层的步级 metadata 构造与单层前向计算。"""

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        """将当前后端实例绑定到指定的模型角色、microbatch 序号与静态 AttConfig。

        由 BackendSelector 在模型加载登记阶段调用一次：先执行 check_att_config_supported，再构造实例。
        子类的 __init__ 应只拷贝需要的容量值，不要持有 build_info 或 InferStateInfo。
        """
        # 本实例服务的静态 attention 配置，同一角色同阶段同 microbatch 下配置相同的层共享此实例。
        self.att_config = att_config
        # 所属模型角色："main" 或 "draft0" .. "draft35"，用于区分不同角色的跨步状态与图缓冲。
        self.role = role
        # 所属 microbatch 序号：普通模式为 0；开启对应阶段 microbatch overlap 时，第二路会建序号为 1 的实例。
        self.microbatch_index = microbatch_index

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        """当前实现的 kernel 在 GPU 上是否禁止与 CPU cache 异步搬运流重叠。

        全部角色登记完成后，manager 对所有实例取逻辑或；若任一实例为 True，调用步需等待 CPU cache
        拷贝完成后再发射 attention kernel。默认返回 False（例如 FA3 在开启对应环境变量时覆写）。
        """
        return False

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """声明当前实例运行期需要的共享临时 scratch workspace 字节数；不需要时返回 0。

        所有角色与阶段共用同一块 scratch（例如 FlashInfer split-k 临时区），manager 在全部登记实例里取最大值
        于 init_shared_workspace() 分配一次。假设各实例（含 overlap 的 microbatch 0/1）在同一条 CUDA stream 上
        顺序执行 wrapper.run()，因此无需为 overlap 乘倍，也不重复累加。返回值为加载期固定值。
        """
        return 0

    def get_reused_buffer_bytes(self) -> int:
        """声明当前实例在单次 create_att_metadata() 中向 reused 游标申请的字节数；不需要时返回 0。

        reused 用于保存一步写一次、同组各层后续都会读取的数据（如页表、页索引等），在同一角色同一阶段的
        (microbatch 0/1 与不同 AttConfig) 之间必须互不重叠。只需返回单次 alloc_reused_bytes(nbytes) 的大小，
        manager 会对同一 (role, phase) 内所有实例的申请按 256 字节对齐后求和，再在不同 (role, phase) 间取最大值。
        prefill 节点不开启 decode 图，统计时会忽略 decode 阶段。
        """
        return 0

    # --- 每步 ---
    @abstractmethod
    def create_att_metadata(self, infer_state: "InferStateInfo") -> AttentionMetadata:
        """为 infer_state 所属的 microbatch 构造本组共享的步级 metadata。

        每步在首层执行前（且位于 CUDA Graph 捕获区域之外）调用一次，返回值存入 infer_state.att_metadata[att_config]。
        禁止保存 infer_state 引用；页表、调度计划、FlashInfer wrapper 等各层共享信息都应放进返回的 metadata。

        关于 CUDA Graph：
        - 捕获用到的固定地址张量由后端实例按 batch_size 持有（microbatch 已由实例本身隔离）。
        - replay 时就地改写捕获缓冲，kernel 发射规模应按捕获容量（而非当步真实长度）设置，以免读旧值或越界；
          若某参数仅作为 kernel 选核提示且 kernel 实际长度在 GPU 张量上读取，可取当步真实值（需在子类注释说明）。
        - scratch 临时 workspace 前缀通过 scratch_tensor(nbytes) 获取；reused 切片通过 alloc_reused_bytes(nbytes) 获取。
        """

    @abstractmethod
    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: AttentionMetadata,
        att_inputs: AttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """执行单层 attention，把结果写入 out 并返回 out 本身。

        参数说明：
        - infer_state：当步推理状态。
        - att_metadata：本步 create_att_metadata() 返回的共享元数据。
        - att_inputs：当前层的输入张量（query、KV cache 视图、scale、稀疏索引或线性状态视图等）。
        - out：调用方预分配的输出张量，不得与输入或 metadata 别名；除算子无 out 参数、需头维 padding
          或需高精度规约再写回外，kernel 应直接原地写入 out。
        - alloc_func：层内临时张量分配器，后端不得长期持有由此分配的临时张量，以兼容图内存池与复用。

        注意：replay 时 kernel 读此前捕获的地址（已由 create_att_metadata 就地刷新）；线性注意力原地更新调用方传入的
        conv/SSM 视图；本接口不负责写 KV cache。
        """

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: AttConfig, build_info: AttentionBuildInfo) -> None:
        """校验静态 AttConfig 与启动容量是否被当前后端支持，不支持时抛出 NotImplementedError。

        由 BackendSelector 在服务主进程构建实例前调用，仅做纯配置判断（头数、dtype、滑窗、causal、sinks、
        量化方式、固定容量上限等）。禁止在此探测硬件、导入可选第三方算子库或发射 CUDA kernel。
        auto 模式下抛出任意异常会跳过该候选，显式指定则直接报错；基类默认接受所有配置。
        """

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: AttConfig, build_info: AttentionBuildInfo) -> None:
        """在子进程中实跑一次短探针，确认当前机器环境（第三方库、GPU 架构、数值有限性）可运行该后端。

        由 BackendSelector 在构造实例后通过 runtime_is_available() 调用：仅 rank 0 在子进程执行并广播结果；
        Triton 等无需子进程探测的后端直接沿用基类空实现。_spawn_check 已启用 @lru_cache 缓存探测结果，
        同一参数的重复检查（例如 overlap 的第二个 microbatch）不会重复起子进程。
        """


class PrefillAttentionBackend(AttentionBackend[AttConfig, AttentionMetadata, AttInputs]):
    """Prefill 阶段后端基类。通过继承区分阶段，而非额外保存 phase 字段。"""

    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        raw_forward = self.forward

        @wraps(raw_forward)
        def wrapped(
            infer_state: "InferStateInfo",
            att_metadata: Any,
            att_inputs: Any,
            out: Optional[torch.Tensor] = None,
            alloc_func: Any = torch.empty,
        ) -> torch.Tensor:
            if not torch.cuda.is_current_stream_capturing():
                return raw_forward(infer_state, att_metadata, att_inputs, out, alloc_func)
            from lightllm.common.basemodel.prefill_cuda_graph import (
                BreakableCudaGraph,
                break_prefill_backend_forward,
            )

            graph = BreakableCudaGraph.current
            if graph is None:
                return raw_forward(infer_state, att_metadata, att_inputs, out, alloc_func)
            return break_prefill_backend_forward(
                graph=graph,
                backend=self,
                att_inputs=att_inputs,
                out=out,
                alloc_func=alloc_func,
            )

        self.forward = wrapped


class DecodeAttentionBackend(AttentionBackend[AttConfig, AttentionMetadata, AttInputs]):
    """Decode 阶段后端基类。通过继承区分阶段，而非额外保存 phase 字段。"""
