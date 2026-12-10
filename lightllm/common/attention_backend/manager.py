"""Register each model role's layer backends at load time and prepare their shared metadata each step."""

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
        # Scratch is one tensor, the max of get_scratch_buffer_bytes. Reused is a separate tensor.
        self._scratch: Optional[torch.Tensor] = None
        # Next alloc_scratch_bytes offset. The caller returns it to 0 with reset_scratch.
        self._scratch_cursor = 0
        self._reused: Optional[torch.Tensor] = None
        # Next alloc_reused_bytes offset. A step's metadata build resets it to 0.
        self._reused_cursor = 0
        # Set by finish_backend_registration. Lookup and allocation require it.
        self._backend_registration_finished = False
        # Set once init_shared_workspace has allocated the two tensors.
        self._workspace_initialized = False
        # role → phase → microbatch_index → AttConfig → the one backend for that config.
        #
        # group_backends
        # ├── "main"
        # │   ├── "prefill"
        # │   │   ├── 0 → AttConfig → AttentionBackend
        # │   │   └── 1 → AttConfig → AttentionBackend   # only when this phase overlaps
        # │   └── "decode"
        # │       └── 0 → AttConfig → AttentionBackend
        # └── "draft0"
        #     ├── "prefill" → {}
        #     └── "decode"
        #         ├── 0 → AttConfig → AttentionBackend
        #         └── 1 → AttConfig → AttentionBackend   # when this phase overlaps
        #
        # Layers with the same AttConfig in one role, phase and microbatch share that backend.
        # Main and draft roles both get index 1 when that phase's overlap flag is on.
        # A None AttConfig is not registered. A role with no attention states keeps both phase dicts empty.
        self.group_backends: dict[str, dict[str, dict[int, dict[Any, AttentionBackend]]]] = {}
        # (role, phase, microbatch_index, logical_layer_id) → the backend that layer runs.
        # get_backend reads this map. Layers that share an AttConfig in one role, phase and
        # microbatch store the same instance that group_backends holds for that config.
        self._layer_backends: dict[tuple[str, str, int, int], AttentionBackend] = {}

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        """Whether some registered backend must not overlap CPU cache copies on the GPU."""
        self._require_backend_registration()
        return any(backend.requires_cpu_cache_sync for backend in self._layer_backends.values())

    # --- 登记 ---
    def register_backends(self, model: TpPartBaseModel) -> None:
        """Select the backends of the model's layers from their attention_config and register them.

        Runs once per role before KV capacity is profiled and before warmup, so unsupported
        AttConfigs fail at load time. A role without attention states (FFN-only drafts) registers
        no backends.
        """
        if self._backend_registration_finished:
            raise RuntimeError("attention backend registration is already finished")
        role = model.att_state_role
        if role in self.group_backends:
            raise RuntimeError(f"attention backends of {role} are already registered")
        # Scratch size is cached per manager. A new role changes it.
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
        """Mark that every role has registered its backends.

        register_backends fails after this. Allocating the workspace and serving a step require it.
        """
        if self._backend_registration_finished:
            raise RuntimeError("attention backend registration is already finished")
        self._backend_registration_finished = True

    # --- 层间复用 ---
    def scratch_tensor(self) -> torch.Tensor:
        """The whole scratch tensor. Cuts come from alloc_scratch_bytes."""
        self._require_backend_registration()
        if self._scratch is None:
            raise RuntimeError("scratch workspace is not initialized")
        return self._scratch

    def alloc_scratch_bytes(self, nbytes: int) -> torch.Tensor:
        """Cut nbytes from the scratch cursor. Call after init_shared_workspace.

        The returned slice has the requested length. The cursor then rounds up to 256 bytes so the
        next cut stays aligned. The tensor is the max report plus 256KB, which holds that padding.
        Leave the cursor where it is while several cuts are still in use. reset_scratch returns it
        to the start once every outstanding cut is unused, including by another stream.
        """
        self._require_backend_registration()
        if not self._workspace_initialized or self._scratch is None:
            raise RuntimeError("scratch workspace is not initialized")
        if nbytes <= 0:
            raise ValueError(f"scratch bytes must be positive, got {nbytes}")
        offset = self._scratch_cursor
        # Round up to 256 so an int32 or bf16 view of the next slice stays aligned.
        end = (offset + nbytes + 255) // 256 * 256
        if end > self._scratch.numel():
            raise RuntimeError(f"scratch allocation needs {end} bytes but the workspace has {self._scratch.numel()}")
        self._scratch_cursor = end
        return self._scratch[offset : offset + nbytes]

    def reset_scratch(self) -> None:
        """Return the scratch cursor to the start so the next alloc reuses the tensor.

        Call only after every cut from this cursor is unused. A cut still read by another stream
        is overwritten by the next alloc.
        """
        self._require_backend_registration()
        self._scratch_cursor = 0

    def alloc_reused_bytes(self, nbytes: int) -> torch.Tensor:
        """Cut nbytes from the reused cursor. Call after init_shared_workspace, when the backend uses it.

        A role phase resets the cursor when its metadata is built, then its backends cut forward
        from the start. Role phases do not run at the same time, so they share this one cursor. The
        cut has to fit in the reused tensor allocated for the largest (role, phase) sum.
        """
        self._require_backend_registration()
        if not self._workspace_initialized or self._reused is None:
            raise RuntimeError("reused workspace is not initialized")
        if nbytes <= 0:
            raise ValueError(f"reused bytes must be positive, got {nbytes}")
        offset = self._reused_cursor
        # Round up to 256 so an int32 or bf16 view of the next slice stays aligned.
        end = (offset + nbytes + 255) // 256 * 256
        if end > self._reused.numel():
            raise RuntimeError(f"reused allocation needs {end} bytes but the workspace has {self._reused.numel()}")
        self._reused_cursor = end
        return self._reused[offset : offset + nbytes]

    def init_shared_workspace(self) -> None:
        """Allocate the scratch tensor and the reused tensor.

        Scratch is the max of get_scratch_buffer_bytes plus 256KB. Each report is that backend's total
        and already includes overlap; index 1 is not added again here. alloc_scratch_bytes rounds each
        cut up to 256, and the extra 256KB holds that padding.
        Reused is a separate tensor. Its size is the biggest (role, phase) sum of get_reused_buffer_bytes
        across the microbatch instances registered for that phase. A prefill node disables the decode
        CUDA graph and does not build decode metadata, so that phase is left out of the sum.
        Called once after every role has registered. Warmup and CUDA graph capture keep these addresses.
        """
        self._require_backend_registration()
        if self._workspace_initialized:
            raise RuntimeError("shared workspace is already initialized")
        scratch_report = self._max_backend_scratch_bytes()
        scratch_size = scratch_report + 256 * 1024 if scratch_report else 0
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
        """The backend that runs the layer in this phase and microbatch."""
        self._require_backend_registration()
        return self._layer_backends[model_role, phase, microbatch_index, logical_layer_id]

    @lru_cache(maxsize=64)
    def has_attention(self, model_role: str) -> bool:
        """Whether this role registered any backend. Stable after finish_backend_registration."""
        self._require_backend_registration()
        return any(
            configs for phase_groups in self.group_backends[model_role].values() for configs in phase_groups.values()
        )

    # --- 每步 ---
    def create_att_metadata_by_group(self, infer_state: InferStateInfo) -> dict[Any, Any]:
        """Build this microbatch's metadata, one entry per AttConfig of its role and phase."""
        self._require_backend_registration()
        self._reset_reused_bytes()
        return self._create_att_metadata(infer_state)

    def create_microbatch_overlap_att_metadata(
        self,
        infer_state: InferStateInfo,
        infer_state1: InferStateInfo,
    ) -> tuple[dict[Any, Any], dict[Any, Any]]:
        """Build both microbatches of one role phase before the reused cursor returns to the start.

        The two states share a role and a phase. Their microbatch indexes are 0 and 1. Backends
        that cut reused bytes while building the second state continue after the first state.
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
        """Largest get_scratch_buffer_bytes among the registered backends."""
        scratch_bytes = 0
        for role_groups in self.group_backends.values():
            for phase_groups in role_groups.values():
                for configs in phase_groups.values():
                    for backend in configs.values():
                        scratch_bytes = max(scratch_bytes, backend.get_scratch_buffer_bytes())
        return scratch_bytes

    def _max_role_phase_reused_bytes(self) -> int:
        """Sum get_reused_buffer_bytes inside one role and phase, then keep the largest group."""
        phases = ("prefill",) if get_env_start_args().run_mode == "prefill" else ("prefill", "decode")
        high = 0
        for role_groups in self.group_backends.values():
            for phase in phases:
                cursor = 0
                for configs in role_groups.get(phase, {}).values():
                    for backend in configs.values():
                        nbytes = backend.get_reused_buffer_bytes()
                        if nbytes > 0:
                            # Round up to 256 so an int32 or bf16 view of the next slice stays aligned.
                            cursor = (cursor + nbytes + 255) // 256 * 256
                high = max(high, cursor)
        return high

    def _create_att_metadata(self, infer_state: InferStateInfo) -> dict[Any, Any]:
        """Metadata for this microbatch, one entry per AttConfig registered for its role and phase.

        The key is the AttConfig. The value is that config's backend.create_att_metadata for this
        infer_state. A layer reads it with infer_state.att_metadata[backend.att_config]. A phase that
        registered no backends returns {}.

        A main-model decode step whose microbatch 0 has GQA and GDN:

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
    # 从 register_backends 抽出的计算，只在登记时使用。
    def _microbatch_indexes(self, model: TpPartBaseModel, phase: str) -> tuple[int, ...]:
        """The microbatches this role builds for the phase.

        Index 0 is the unsplit batch. Overlap adds index 1 for that phase only. A draft model uses the
        same phase flags as the main model.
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
        """The most decode rows one step can hold.

        Registration stores this on AttentionBuildInfo. Each step writes the same number onto infer_state,
        so eager and CUDA graph steps share one buffer. A graph batch is a prefix of it.
        """
        rows = running_max_req_size * (mtp_step + 1)
        if enable_tpsp_mix_mode:
            rows = (rows + tp_world_size - 1) // tp_world_size * tp_world_size
        return max(rows, graph_max_batch_size)
