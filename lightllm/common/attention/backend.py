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

In each phase, one backend instance creates metadata for the layers whose metadata_group_key matches: the
backend class plus metadata_config_key(att_config). That instance sets up its storage on first use and
keeps the storage CUDA graphs read.

Attention metadata is built every step, including CUDA graph replay steps. The caller writes the KV cache
before attention and passes the attention metadata explicitly rather than through a global forward context.
"""

import enum
from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

import torch

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

AttConfig = TypeVar("AttConfig")
AttentionMetadata = TypeVar("AttentionMetadata")
AttInputs = TypeVar("AttInputs")


class GraphMode(enum.Enum):
    """How a step runs: eagerly, captured into a decode CUDA graph, or replaying one."""

    EAGER = "eager"
    CAPTURE = "capture"
    REPLAY = "replay"


class TensorAllocator(Protocol):
    """Allocate contiguous scratch with the requested shape, dtype and device.

    Calls pass a tuple/list shape positionally and dtype/device by keyword,
    as supported by torch.empty and the serving allocator. Returned storage
    must not overlap live operands, outputs or other scratch. The caller's
    allocator manages reuse and CUDA graph lifetimes; the backend retains none.
    """

    def __call__(
        self,
        shape: tuple[int, ...] | list[int],
        /,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        ...


class AttentionBackend(ABC, Generic[AttConfig, AttentionMetadata, AttInputs]):
    """Prepare shared metadata once per step and run one attention call."""

    # --- 类方法 ---
    @classmethod
    def check_att_config_supported(cls, att_config: AttConfig) -> None:
        """Raise NotImplementedError if this backend cannot run the AttConfig.

        Called in the server process while the backend is constructed. It reads only the static
        configuration: shapes, dtypes, windows, and state layout.
        """

    @classmethod
    def check_runtime_available(cls, att_config: AttConfig) -> None:
        """Raise if this backend cannot run the AttConfig on the current machine.

        Auto selection calls this in a child process after construction. It covers library imports,
        the GPU, and a short kernel run. Triton keeps this empty.
        """

    @classmethod
    def metadata_config_key(cls, att_config: AttConfig) -> Any:
        """Config fields read by init_runtime and build_att_metadata; equal keys share metadata."""
        return None

    # --- 构造函数 ---
    def __init__(self, att_config: AttConfig) -> None:
        self.check_att_config_supported(att_config)
        self.att_config = att_config
        self._runtime_initialized = False
        # Tensors CUDA graphs read, kept at fixed addresses per (microbatch, batch size, name).
        self._graph_tensors: dict[tuple, torch.Tensor] = {}

    # --- 属性 ---
    @property
    @abstractmethod
    def name(self) -> str:
        """The backend's name in logs and selection errors."""

    @property
    @abstractmethod
    def phase(self) -> str:
        """The phase this backend runs, "prefill" or "decode"."""

    @property
    def requires_cpu_cache_sync(self) -> bool:
        """Whether its kernels must not overlap CPU cache copies on the GPU."""
        return False

    @cached_property
    def metadata_group_key(self) -> tuple:
        return type(self), self.metadata_config_key(self.att_config)

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: "InferStateInfo") -> AttentionMetadata:
        """Create this phase's shared metadata for one microbatch, setting up storage on first use."""
        if not self._runtime_initialized:
            self.init_runtime(infer_state)
            self._runtime_initialized = True
        return self.build_att_metadata(infer_state)

    def init_runtime(self, infer_state: "InferStateInfo") -> None:
        """Initialize storage on first use; retain needed values and buffers, never the step itself."""

    @abstractmethod
    def build_att_metadata(self, infer_state: "InferStateInfo") -> AttentionMetadata:
        """Prepare metadata once per compatible set of layers before capture or replay.

        Read only the AttConfig fields in metadata_config_key. Replay reads captured addresses and launch
        parameters: keep graph storage for each (microbatch, batch size), update its contents in
        place and size launches for graph capacity.
        """

    @abstractmethod
    def forward(
        self,
        att_metadata: AttentionMetadata,
        att_inputs: AttInputs,
        *,
        out: torch.Tensor,
        alloc_func: TensorAllocator = torch.empty,
    ) -> torch.Tensor:
        """Fill and return out itself; concrete backends define tensor layouts.

        Kernels write into out directly. Compute elsewhere and copy only where a kernel cannot: it has
        no out parameter, it needs padded heads, or partial results merge at higher precision first.
        """

    def update_graph_tensor(self, infer_state: "InferStateInfo", name: str, value: torch.Tensor) -> torch.Tensor:
        """Return value, or for a CUDA graph step its copy at a fixed address per (microbatch, batch size).

        The first call for a key keeps a clone; later calls copy value into it in place, so tensors a
        captured CUDA graph reads see each replayed step's values.
        """
        if not infer_state.uses_cuda_graph:
            return value
        key = (infer_state.microbatch_index, infer_state.batch_size, name)
        kept = self._graph_tensors.get(key)
        if kept is None:
            kept = self._graph_tensors[key] = value.clone()
        else:
            kept.copy_(value)
        return kept
