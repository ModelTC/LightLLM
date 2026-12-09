"""Qwen4 QSA attention on the shared backend.

The indexer selection and FA3 call stay in execute.py. These backends only give that call the
same metadata and forward shape as the other families. QSA metadata is the batch already built
on the infer state, so create_att_metadata has nothing extra to prepare.

execute.py reaches basemodel while it loads, and basemodel loads the selector. The selector
imports this module, so those imports stay inside the functions that use them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.utils.envs_utils import enable_env_vars

from .config import QSAAttConfig, QSAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

    from .execute import QSAExecutionState

FA3_CPU_CACHE_SYNC = enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")


def qsa_execution_state(model, layer_num: int) -> QSAExecutionState:
    """The layer's pooled indexer keys and optional FP8 KV scales, after cache allocation."""
    from lightllm.common.attention_state.bounded_att.window_compressor.qsa_compressor_state import QSACompressorState
    from lightllm.common.attention_state.full_att.qsa import FP8QSAFullAttentionState, QSAFullAttentionState

    from .execute import QSAExecutionState

    manager = model.att_state_manager
    role = model.att_state_role
    tail = None
    for state in manager.get_bounded_attention_states(role):
        if isinstance(state, QSACompressorState) and layer_num in state.config.logical_layer_ids:
            tail = state.get_layer_view(layer_num)
    for state in manager.get_full_attention_states(role):
        if not isinstance(state, (QSAFullAttentionState, FP8QSAFullAttentionState)):
            continue
        if any(layer_num in group for group in state.config.logical_layer_groups):
            return QSAExecutionState(
                pooled_keys=state.indexer_view(layer_num),
                indexer_tail=tail,
                pool_slot_stride=state.pool_slot_stride,
                kv_descales=state.get_kv_descales(layer_num) if isinstance(state, FP8QSAFullAttentionState) else None,
            )
    raise RuntimeError(f"Qwen4 layer {layer_num} has no QSA cache")


class _QSABackend:
    """Shared QSA call. Subclasses say whether the call is prefill or decode."""

    decode = False

    @property
    def requires_cpu_cache_sync(self) -> bool:
        return FA3_CPU_CACHE_SYNC

    def create_att_metadata(self, infer_state: "InferStateInfo") -> None:
        return None

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata,
        att_inputs: QSAAttInputs,
        *,
        out,
        alloc_func=torch.empty,
    ):
        result = att_inputs.execution.attend(
            control=att_inputs.control,
            query=att_inputs.query,
            key=att_inputs.key,
            value=att_inputs.value,
            batch=att_inputs.batch,
            decode=self.decode,
            max_visible_length=att_inputs.max_visible_length,
            tp_world_size=att_inputs.tp_world_size,
            tp_rank=att_inputs.tp_rank,
            dist_group=att_inputs.dist_group,
        )
        if result.data_ptr() != out.data_ptr():
            out.copy_(result)
        return out

    @classmethod
    def check_runtime_available(cls, role: str, att_config: QSAAttConfig, build_info: AttentionBuildInfo) -> None:
        from lightllm.utils.device_utils import is_hopper
        from lightllm.utils.sgl_utils import flash_attn_with_kvcache

        if flash_attn_with_kvcache is None or not is_hopper():
            raise NotImplementedError("Qwen4 QSA requires FlashAttention-3 on a Hopper GPU")


class QSAPrefillBackend(_QSABackend, PrefillAttentionBackend[QSAAttConfig, None, QSAAttInputs]):
    decode = False


class QSADecodeBackend(_QSABackend, DecodeAttentionBackend[QSAAttConfig, None, QSAAttInputs]):
    decode = True
