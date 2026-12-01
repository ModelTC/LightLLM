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

In each phase, layers with the same AttConfig share one backend. AttentionBuildInfo is the information
already fixed when that instance is built. A backend copies the values it uses and does not keep the
object. The instance creates the step's metadata and keeps the storage CUDA graphs read.

Attention metadata is built every step, including CUDA graph replay steps. The caller writes the KV cache
before attention and passes the attention metadata explicitly rather than through a global forward context.
"""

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

    page_size and diverse_mode come from the startup args. max_seq_len and graph_max_batch_size belong
    to this model instance: a draft model can differ from the main model. A backend copies the fields
    it uses and does not keep this object.
    """

    page_size: int
    max_seq_len: int
    graph_max_batch_size: int
    diverse_mode: bool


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

    # --- 构造函数 ---
    def __init__(self, att_config: AttConfig, build_info: AttentionBuildInfo) -> None:
        self.check_att_config_supported(att_config)
        self.att_config = att_config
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

    # --- 功能函数 ---
    def get_shared_workspace_size(self) -> int:
        """Bytes of the one scratch buffer shared by every backend, or 0 when this backend needs none."""
        return 0

    @abstractmethod
    def create_att_metadata(
        self, infer_state: "InferStateInfo", *, workspace: Optional[torch.Tensor] = None
    ) -> AttentionMetadata:
        """Prepare this AttConfig's metadata for one microbatch, before capture or replay.

        workspace is the manager's shared scratch, sized to the largest get_shared_workspace_size.
        A backend that needs it reads the prefix it asked for. Replay reads captured addresses and
        launch parameters: keep graph storage for each (microbatch, batch size), update its contents
        in place and size launches for graph capacity.
        """

    @abstractmethod
    def forward(
        self,
        att_metadata: AttentionMetadata,
        att_inputs: AttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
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
