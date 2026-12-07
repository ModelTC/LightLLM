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
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        self.check_att_config_supported(role, att_config, build_info)
        self.att_config = att_config
        # main, or draft0 .. draft35. One instance serves one model role.
        self.role = role
        # 0 is the unsplit batch. Overlap builds a second instance at 1.
        self.microbatch_index = microbatch_index

    # --- 属性 ---

    @property
    def requires_cpu_cache_sync(self) -> bool:
        """Whether its kernels must not overlap CPU cache copies on the GPU."""
        return False

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """Bytes of the scratch buffer rewritten on every layer, or 0 when this backend needs none.

        The manager keeps the maximum. A backend asks for that tensor when it builds a step,
        uses its own prefix, and overwrites it before the next use. Prefill and decode share it.
        """
        return 0

    def get_reused_buffer_bytes(self) -> int:
        """Bytes of the reused buffer written once and read by every layer of this backend, or 0.

        This is the one cut alloc_reused_bytes takes while this instance builds a step. Overlap
        registers a second instance for the other microbatch; the manager sums every instance in
        the role and phase, then keeps the largest of those sums.
        """
        return 0

    # --- 每步 ---
    @abstractmethod
    def create_att_metadata(self, infer_state: "InferStateInfo") -> AttentionMetadata:
        """Prepare this AttConfig's metadata for one microbatch, before capture or replay.

        Replay reads captured addresses and launch parameters: keep graph storage for each
        (microbatch, batch size), update its contents in place and size launches for graph capacity.
        Scratch comes from manager.scratch_tensor. Reused bytes are cut from the manager on
        first use, with alloc_reused_bytes.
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

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: AttConfig, build_info: AttentionBuildInfo) -> None:
        """Raise NotImplementedError if this backend cannot run the AttConfig for this role.

        Called in the server process while the backend is constructed. It reads the static
        configuration together with the role and the build info: shapes, dtypes, windows, the causal
        mask, and the capacities already fixed for this model.
        """

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: AttConfig, build_info: AttentionBuildInfo) -> None:
        """Raise if this backend cannot run the AttConfig for this role on the current machine.

        Auto selection calls this in a child process. The backend builds a short input from the
        AttConfig and runs its own kernel. Triton keeps this empty.
        """


class PrefillAttentionBackend(AttentionBackend[AttConfig, AttentionMetadata, AttInputs]):
    """A backend that runs prefill. Subclassing this, not a phase field, says so."""


class DecodeAttentionBackend(AttentionBackend[AttConfig, AttentionMetadata, AttInputs]):
    """A backend that runs decode. Subclassing this, not a phase field, says so."""
