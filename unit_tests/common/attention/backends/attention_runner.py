"""Run one layer's attention the way a model does: model initialization chooses the implementation and builds
the attention metadata of the layer's group from each step's InferStateInfo."""

from types import SimpleNamespace
from typing import Any, Optional

import torch

from lightllm.common.attention.backend.backends.gqa import gqa_att_inputs
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.attention.backend.manager import (
    AttentionBackendManager,
    LayerAttentionConfig,
)
from unit_tests.common.attention.build_info import build_info, select_backend


def init_backend(backend_cls, att_config, *, microbatch_index: int = 0, **capacities):
    """A backend built with these capacities, as register_backends builds one."""
    return backend_cls(
        role="main",
        att_config=att_config,
        build_info=build_info(**capacities),
        microbatch_index=microbatch_index,
    )


def shared_workspace(backend, infer_state) -> Optional[torch.Tensor]:
    """Put this backend's scratch on the step's manager and return it."""
    size = backend.get_scratch_buffer_bytes()
    if size <= 0:
        return None
    from lightllm.utils.dist_utils import get_current_device_id

    device = get_current_device_id() if torch.cuda.is_available() else "cpu"
    tensor = torch.empty(size, dtype=torch.int8, device=device)
    manager = infer_state.attention_backend_manager
    if not manager._backend_registration_finished:
        manager.finish_backend_registration()
    manager._scratch = tensor
    return tensor


class ModelAttentionRunner:
    """model needs what model initialization reads (args and capacities).

    The runner registers one layer (logical layer 0) with these configs. A model without
    att_state_manager is given one with an attention metadata and no recurrent state.
    """

    def __init__(self, model, prefill_config: Any, decode_config: Any) -> None:
        self.model = model
        if not hasattr(model, "att_state_manager"):
            model.att_state_role = "main"
            model.att_state_manager = SimpleNamespace(
                get_full_attention_states=lambda role: (object(),),
                get_bounded_attention_states=lambda role: (),
            )
        config = LayerAttentionConfig(prefill_config, decode_config)
        model.layers_infer = [SimpleNamespace(layer_num_=0, attention_config=lambda model: config)]
        manager = model.attention_backend_manager = AttentionBackendManager()
        manager.register_backends(model)
        manager.finish_backend_registration()
        manager.init_shared_workspace()
        self.prefill_backend, self.decode_backend = (
            manager.get_backend(model.att_state_role, phase, 0, microbatch_index=0) for phase in ("prefill", "decode")
        )

    def prepare_att_metadata(self, infer_state) -> None:
        model = self.model
        self._bind_attention_step(infer_state)
        infer_state.att_metadata = model.attention_backend_manager.create_att_metadata_by_group(infer_state)

    def prepare_overlap_att_metadata(self, infer_state, infer_state1) -> None:
        """Build both microbatches on one reused cursor, as an overlap step does."""
        model = self.model
        self._bind_attention_step(infer_state)
        self._bind_attention_step(infer_state1)
        (metadata, metadata1,) = model.attention_backend_manager.create_microbatch_overlap_att_metadata(
            infer_state=infer_state, infer_state1=infer_state1
        )
        infer_state.att_metadata = metadata
        infer_state1.att_metadata = metadata1

    def _bind_attention_step(self, infer_state) -> None:
        model = self.model
        infer_state.attention_backend_manager = model.attention_backend_manager

    def run_gqa(
        self,
        infer_state,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        kv_scales: Any = None,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Run the layer's GQA attention in infer_state's phase with infer_state's attention metadata."""
        phase = "prefill" if infer_state.is_prefill else "decode"
        backend = self.model.attention_backend_manager.get_backend(
            self.model.att_state_role,
            phase,
            0,
            microbatch_index=infer_state.microbatch_index,
        )
        inputs = gqa_att_inputs(q=q, k_cache=k, v_cache=v, kv_scales=kv_scales)
        out = alloc_func(q.shape, dtype=q.dtype, device=q.device)
        return backend.forward(
            infer_state,
            infer_state.att_metadata[backend.att_config],
            inputs,
            out=out,
            alloc_func=alloc_func,
        )


class LayerAttention:
    """One layer's attention outside a model: backends selected by name as a model selects them, each
    preparing attention metadata from an InferStateInfo as its state group would."""

    def __init__(self, prefill_config: Any, decode_config: Any, name: str, **capacities) -> None:
        configs = {"prefill": prefill_config, "decode": decode_config}
        info = build_info(**capacities)
        self.backends = {
            phase: select_backend(
                att_config=config,
                phase=phase,
                backend_name=name,
                build_info=info,
                microbatch_index=0,
            )
            for phase, config in configs.items()
        }

        self.manager = AttentionBackendManager()
        self.manager.group_backends["main"] = {
            phase: {0: {backend.att_config: backend}} for phase, backend in self.backends.items()
        }
        self.manager.finish_backend_registration()
        self.manager.init_shared_workspace()

    def backend_name(self, phase: str) -> str:
        return type(self.backends[phase]).__name__

    def create_att_metadata(self, infer_state) -> Any:
        """Build attention metadata from the microbatch's prepared inputs."""
        phase = "prefill" if infer_state.is_prefill else "decode"
        infer_state.attention_backend_manager = self.manager
        return self.manager.create_att_metadata_by_group(infer_state)[self.backends[phase].att_config]

    def run(
        self,
        phase: str,
        att_metadata,
        att_inputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        return self.backends[phase].forward(InferStateInfo(), att_metadata, att_inputs, out=out, alloc_func=alloc_func)
