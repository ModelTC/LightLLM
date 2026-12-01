"""Register each model role's layer backends at load time and prepare their shared metadata each step."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch

from lightllm.common.attention import selector
from lightllm.common.attention.backend import AttentionBackend, AttentionBuildInfo
from lightllm.utils.dist_utils import get_current_device_id
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger

if TYPE_CHECKING:
    from lightllm.common.basemodel.basemodel import TpPartBaseModel
    from lightllm.common.basemodel.infer_struct import InferStateInfo

logger = init_logger(__name__)


@dataclass(frozen=True)
class LayerAttentionConfig:
    """A layer's prefill and decode configuration, as returned by attention_config(model)."""

    # The AttConfigs of each phase; None for a phase the model layer does not attend in.
    prefill: Any
    decode: Any


class AttentionBackendManager:
    """Register each model role's layer backends and prepare their shared metadata each step.

    The main model creates one manager and its drafts share it, as with AttentionStateManager. Roles
    (main, draft0 .. draft35) keep their own backends: identical AttConfigs share an instance within
    a role, never across roles, because each instance owns its role's cross-step storage. Each phase's
    groups hold the one backend built for each AttConfig.
    """

    # --- 构造函数 ---
    def __init__(self):
        # (device, name, dtype) -> requested size -> buffer, shared by main and drafts.
        self._workspace_buffers: dict[tuple, dict[int, torch.Tensor]] = {}
        self._workspace_lock = threading.Lock()
        self._shared_workspace: Optional[torch.Tensor] = None
        self._shared_workspace_initialized = False
        # By role and phase: the backend built for each AttConfig.
        self.group_backends: dict[str, dict[str, dict[Any, AttentionBackend]]] = {}
        self._layer_backends: dict[tuple[str, str, int], AttentionBackend] = {}

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        """Whether some registered backend must not overlap CPU cache copies on the GPU."""
        return any(backend.requires_cpu_cache_sync for backend in self._layer_backends.values())

    # --- 登记 ---
    def register_backends(self, model: TpPartBaseModel) -> None:
        """Select the backends of the model's layers from their attention_config and register them.

        Runs once per role after KV allocation and before warmup, so unsupported AttConfigs fail at
        load time. A role without attention states (FFN-only drafts) registers no backends.
        """
        role = model.att_state_role
        if role in self.group_backends:
            raise RuntimeError(f"attention backends of {role} are already registered")
        args = model.args
        states = model.att_state_manager
        grouped: dict[str, dict[Any, list[int]]] = {phase: {} for phase in selector.PHASES}
        groups = self.group_backends[role] = {phase: {} for phase in selector.PHASES}
        if not (states.get_full_attention_states(role) or states.get_bounded_attention_states(role)):
            return
        build_info = AttentionBuildInfo(
            page_size=args.page_size,
            max_seq_len=model.max_seq_length,
            graph_max_batch_size=model.graph_max_batch_size,
            diverse_mode=args.diverse_mode,
        )
        for layer in model.layers_infer:
            config = layer.attention_config(model)
            for phase, att_config in (("prefill", config.prefill), ("decode", config.decode)):
                if att_config is None:
                    continue
                grouped[phase].setdefault(att_config, []).append(layer.layer_num_)
        selection = selector.BackendSelector(args, build_info=build_info)
        for phase, layers_by_config in grouped.items():
            for att_config, layer_ids in layers_by_config.items():
                backend = selection.select(att_config=att_config, phase=phase)
                groups[phase][att_config] = backend
                for layer_id in layer_ids:
                    self._layer_backends[role, phase, layer_id] = backend

        for phase, phase_groups in groups.items():
            if phase_groups:
                backend_names = ", ".join(backend.name for backend in phase_groups.values())
                logger.info(f"{role} {phase} attention backends: {backend_names}")

    # --- 共享 scratch ---
    def init_shared_workspace(self) -> None:
        """Allocate one int8 buffer of the largest get_shared_workspace_size.

        Called once after every role has registered. Warmup and CUDA graph capture keep this address,
        so a later call is an error.
        """
        if self._shared_workspace_initialized:
            raise RuntimeError("shared workspace is already initialized")
        size = 0
        seen: set[int] = set()
        for role_groups in self.group_backends.values():
            for phase_groups in role_groups.values():
                for backend in phase_groups.values():
                    if id(backend) in seen:
                        continue
                    seen.add(id(backend))
                    size = max(size, backend.get_shared_workspace_size())
        if size <= 0:
            self._shared_workspace = None
            self._shared_workspace_initialized = True
            return
        device = get_current_device_id()
        self._shared_workspace = torch.empty(size, dtype=torch.int8, device=device)
        self._shared_workspace_initialized = True

    def get_shared_workspace(self) -> Optional[torch.Tensor]:
        """The scratch allocated by init_shared_workspace. None when every backend reported 0."""
        if not self._shared_workspace_initialized:
            raise RuntimeError("shared workspace is not initialized")
        return self._shared_workspace

    # --- 查询 ---
    def get_backend(self, model_role: str, phase: str, logical_layer_id: int) -> AttentionBackend:
        """The backend that runs the layer in this phase."""
        return self._layer_backends[model_role, phase, logical_layer_id]

    def has_attention(self, model_role: str) -> bool:
        return any(self.group_backends[model_role].values())

    # --- 每步 ---
    def create_att_metadata_by_group(self, infer_state: InferStateInfo) -> dict[Any, Any]:
        """Build this microbatch's metadata, one entry per AttConfig of its role and phase."""
        role = infer_state.att_state_role
        groups = self.group_backends[role]["prefill" if infer_state.is_prefill else "decode"]
        if not groups:
            return {}
        workspace = self.get_shared_workspace()
        return {key: backend.create_att_metadata(infer_state, workspace=workspace) for key, backend in groups.items()}

    # --- 命名缓冲区 ---
    def get_workspace(self, name: str, numel: int, dtype: torch.dtype = torch.int8) -> torch.Tensor:
        """Return shared storage on the current device, keeping repeated requests at one address.

        A new smaller request reuses a larger buffer's prefix, so drafts can borrow the main model's
        reservation. Concurrent users must use different names or disjoint regions of one buffer.
        """
        if not name:
            raise ValueError("workspace name must not be empty")
        if numel <= 0:
            raise ValueError(f"workspace numel must be positive, got {numel}")

        device = get_current_device_id()
        with self._workspace_lock:
            buffers = self._workspace_buffers.setdefault((device, name, dtype), {})
            buffer = buffers.get(numel)
            if buffer is None:
                larger = [buffers[size] for size in sorted(buffers) if size > numel]
                buffer = larger[0][:numel] if larger else torch.empty(numel, dtype=dtype, device=device)
                buffers[numel] = buffer
            return buffer


def attention_is_causal(model: TpPartBaseModel) -> bool:
    """Only parallel block-draft models attend non-causally within a block."""
    return not model.is_mtp_draft_model or get_env_start_args().mtp_mode not in ("dspark", "dflash", "dflash2")
