"""Attention backends and the inputs to create_att_metadata and forward.

Family configuration and one call's tensors use Att. The AttConfig type parameter is implemented
by GQAAttConfig, GDNAttConfig, and the other *AttConfig classes; AttInputs by the matching
*AttInputs classes. A backend holds att_config, and forward receives att_inputs. The object shared
by compatible model layers for one step stays AttentionMetadata; its field is att_metadata.
LayerAttentionConfig is the model layer's prefill and decode pair of AttConfigs, not an AttConfig.

Each type is named for how long it lives:

- AttConfig: the static configuration of one attention, fixed when the model loads. An
  AttentionBackend instance holds this config.
- InferStateInfo: request layout and KV cache indices for one forward step.
- AttentionMetadata: the attention metadata shared by compatible model layers in one microbatch.
  Backends that prepare page tables, recurrent indices or wrappers keep them in their metadata.
- AttInputs: the tensors of one attention call.

In each phase, layers with the same AttConfig and microbatch share one backend. A prefill backend is a
PrefillAttentionBackend and a decode backend is a DecodeAttentionBackend; the class is the phase.
AttentionBuildInfo is the information already fixed when that instance is built. The constructor also
records the model role and the microbatch index this instance serves. A backend copies the build
values it uses and does not keep the object. The instance creates the step's metadata and keeps the
storage CUDA graphs read.

Attention metadata is built every step, including CUDA graph replay steps. The caller writes the KV cache
before attention and passes the attention metadata explicitly rather than through a global forward context.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Optional, TypeVar

import torch

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

AttConfig = TypeVar("AttConfig")
AttentionMetadata = TypeVar("AttentionMetadata")
AttInputs = TypeVar("AttInputs")


@dataclass(frozen=True)
class AttentionBuildInfo:
    """Values already fixed when an attention backend is built.

    page_size and diverse_mode come from the startup args. max_seq_len, the CUDA graph limits and the
    speculative decode layout belong to this model instance: a draft model can differ from the main model.
    A backend copies the fields it uses and does not keep this object.
    """

    page_size: int
    max_seq_len: int
    graph_max_batch_size: int
    diverse_mode: bool
    # Decode rows a step may contain: requests times MTP rows, TP-aligned, and at least the CUDA graph batch.
    max_decode_rows: int
    # KV length a CUDA graph step may reach. None when this model has no decode graph.
    graph_max_kv_seq_len: Optional[int]
    # Query rows one request contributes during decode.
    max_decode_rows_per_request: int
    # The main model accepts a variable number of draft tokens per request.
    dynamic_verify: bool


class AttentionBackend(ABC, Generic[AttConfig, AttentionMetadata, AttInputs]):
    """Prepare shared metadata once per step and run one attention call."""

    # --- 构造函数 ---
    # 模型登记时由 BackendSelector 调用一次，之后不再调用。身份是
    # (role, microbatch_index, AttConfig)：同一角色、同一阶段、同一 microbatch、同一份配置的层共用这一份实例。
    # 阶段写在子类上，PrefillAttentionBackend 或 DecodeAttentionBackend，没有单独的 phase 字段。
    # 从 AttentionBuildInfo 抄走本实现用到的容量（page size、decode 行数、graph 上限），不保留那份对象，
    # 也不保存 InferStateInfo。构造里只做配置检查；库和 GPU 能不能跑由选择器在构造成功后另做机器检查。
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        """Bind this instance to one role, one microbatch and one AttConfig.

        role is "main" or "draft0" .. "draft35". microbatch_index 0 is the unsplit batch; overlap
        builds a second instance at 1. att_config is the static configuration shared by the layers
        this instance serves. build_info carries capacities already fixed for this model; copy the
        fields this backend needs and drop the object. Raises NotImplementedError, through
        check_att_config_supported, when this class cannot run att_config.
        """
        self.check_att_config_supported(role, att_config, build_info)
        self.att_config = att_config
        # main, or draft0 .. draft35. One instance serves one model role.
        self.role = role
        # 0 is the unsplit batch. Overlap builds a second instance at 1.
        self.microbatch_index = microbatch_index

    # --- 属性 ---
    # 登记结束后 manager.requires_cpu_cache_sync 对所有实例取或。为真时，这一步的 CPU cache
    # 搬运不能和该 backend 的 kernel 在 GPU 上重叠。默认不需要同步；FA3 由环境变量打开。
    @property
    def requires_cpu_cache_sync(self) -> bool:
        """Whether its kernels must not overlap CPU cache copies on the GPU.

        The manager ORs this across every registered instance after registration finishes. A true
        result makes the step wait for CPU cache copies before these kernels run. The default is
        false. An implementation that cannot overlap those copies overrides this with a fixed value.
        """
        return False

    # --- 缓冲 ---
    # init_shared_workspace 在全部角色登记后调用一次，用来决定两块共享 tensor 的大小，不是每步调用。
    # scratch 用 alloc_scratch_bytes 从游标往下切。调用方确认切出去的片段不再被任何 stream 读之后，
    # 调用 reset_scratch 把游标拨回开头。get_scratch_buffer_bytes 报的是这个 backend 自己的总量估计，
    # overlap 已经算在里面：第二个 microbatch 要单独留一段，就加进这个数；reset 之后能复用，就不要再加一份。
    # manager 在所有实例里取最大，再加 256KB，只分配一次，不会因为 index 1 再乘一份。
    # alloc_scratch_bytes 每一刀按 256 字节对齐，补齐的空隙算在这 256KB 里，上报的总量不用包含它。
    # reused 一步写一次、同组各层再读。每个实例只报自己这一次 alloc_reused_bytes 的字节数；
    # manager 把同一角色、同一阶段里登记出来的实例（含 overlap 的 index 0 和 1）相加，每刀按 256 字节对齐，
    # 再在这些和里取最大的一块。返回 0 表示这个实例不用这块缓冲。
    def get_scratch_buffer_bytes(self) -> int:
        """This backend's total scratch estimate, overlap included, or 0 when it allocates none.

        The number already contains overlap. A second microbatch that keeps its own cut is part of
        the total. A second microbatch that reuses the cut after reset_scratch is not added again.
        The manager takes the maximum across roles, phases and microbatches, adds 256KB, and allocates
        that once. It does not add another copy for index 1. alloc_scratch_bytes cuts forward from the
        cursor and rounds each cut up to 256. That padding fits in the 256KB and is not part of this
        report.
        reset_scratch returns the cursor to the start after every outstanding cut is unused. The
        size is fixed at registration and is not a per-step value.
        """
        return 0

    def get_reused_buffer_bytes(self) -> int:
        """Bytes of the one alloc_reused_bytes cut this instance takes while building a step, or 0.

        Report the nbytes passed to that single call, not a second microbatch and not the 256-byte
        padding. The manager adds the reports of every instance registered for one role and phase,
        rounding each cut up to 256, then keeps the largest of those sums. Overlap contributes a
        second instance, so two cuts are reserved only when index 1 was registered. A prefill node
        leaves the decode phase out of the sum. The cut is taken from the shared cursor the first
        time create_att_metadata runs for this step.
        """
        return 0

    # --- 每步 ---
    # 每步在第一层之前调用 create_att_metadata 一次，CUDA graph 的捕获和 replay 也走这里，并且发生在
    # 捕获区域之外。返回值放进 infer_state.att_metadata[att_config]，同组各层共用。forward 是每一层的
    # 一次调用，只读这份 metadata 和本层的 AttInputs，把结果写入调用方的 out。backend 不写 KV cache。
    @abstractmethod
    def create_att_metadata(self, infer_state: "InferStateInfo") -> AttentionMetadata:
        """Build this AttConfig's metadata for infer_state's microbatch.

        Runs once per step before the first layer, including CUDA graph capture and replay, and
        outside the captured region. Do not keep infer_state. Page tables, plans and wrappers that
        later layers read belong in the returned metadata.

        Graph storage stays on this instance, keyed by batch size; the microbatch is already this
        instance. Replay updates those tensors in place and sizes launches for the graph capacity,
        not the capture step's actual length. Host values baked into the graph stay as captured.
        A field that only picks a kernel config, which the kernel then rereads on the GPU, is a hint
        and may take the step's actual value; name it in the backend's docstring.

        A scratch cut comes from alloc_scratch_bytes. Reset the cursor with reset_scratch once those
        cuts are unused. A reused cut comes from alloc_reused_bytes, once per build, for exactly
        get_reused_buffer_bytes bytes.
        """

    @abstractmethod
    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: AttentionMetadata,
        att_inputs: AttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Run one layer and return out itself.

        infer_state is this step. att_metadata is the object create_att_metadata returned for it.
        att_inputs holds this layer's tensors: query, cache views, scales, sparse indices, or the
        linear state views.
        out is the caller's buffer and must not alias those inputs or the metadata. Fill it and
        return that same tensor.

        Kernels write out directly. Copy into it only when a kernel has no out argument, needs
        padded heads, or merges partial results at higher precision first. Temporaries go through
        alloc_func(shape, dtype=, device=); this backend does not keep them. The caller's allocator
        owns reuse and the CUDA graph lifetime.

        On replay, kernels read the addresses captured earlier. create_att_metadata has already
        updated those addresses. Linear attention updates the caller's conv and SSM views in place,
        once per layer per step. This method does not write the KV cache.
        """

    # --- 配置检查 ---
    # 构造函数在服务进程里调用。子类读 AttConfig、role 和 AttentionBuildInfo，判断形状、dtype、滑窗、
    # 因果、sinks、KV 量化和已经固定的容量。不支持就抛 NotImplementedError。auto 会跳过这个实现再试
    # 下一个名字；命令行显式指定的名字则在加载时变成 ValueError。基类接受任何配置。这里不启动子进程，
    # 也不跑 kernel。
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: AttConfig, build_info: AttentionBuildInfo) -> None:
        """Raise NotImplementedError when this class cannot run att_config for role.

        Called from __init__ in the server process, before the instance is stored. Inspect the
        static configuration, the role and the build info: head counts, dtypes, windows, the causal
        mask, sinks, KV quantization and the capacities already fixed for this model. Do not read
        the machine, import an optional library, or launch a kernel; that belongs to
        check_runtime_available. The base implementation accepts every configuration.
        """

    # --- 机器检查 ---
    # 选择器在构造成功之后调用，确认当前机器上的库和 GPU 能跑这个实现。rank 0 在子进程里执行，结果广播
    # 到其余 rank。子类用 AttConfig 组一个短输入，跑自己的 kernel，失败就抛异常。auto 跳过并试下一个；
    # 显式指定的名字在加载时报错。Triton 保持基类的空实现，不启动子进程。选择器不缓存结果，manager
    # 每要一份实例就再检查一次，overlap 的第二份实例也会再进子进程。
    @classmethod
    def check_runtime_available(cls, role: str, att_config: AttConfig, build_info: AttentionBuildInfo) -> None:
        """Raise when this class cannot run att_config for role on the current machine.

        The selector calls this after a successful construction. Rank 0 runs it in a child process
        and broadcasts the result. Build a short input from att_config and run this backend's own
        kernel; raise on a missing library, an unsupported GPU, or a non-finite result. The base
        implementation does nothing, so Triton does not start a child process. The selector does not
        cache the result. Each instance the manager asks for is checked, including the overlap one.
        """


class PrefillAttentionBackend(AttentionBackend[AttConfig, AttentionMetadata, AttInputs]):
    """A backend that runs prefill. Subclassing this, not a phase field, says so."""


class DecodeAttentionBackend(AttentionBackend[AttConfig, AttentionMetadata, AttInputs]):
    """A backend that runs decode. Subclassing this, not a phase field, says so."""
