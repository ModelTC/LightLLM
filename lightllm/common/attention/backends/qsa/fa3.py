"""Qwen4 QSA attention on the shared backend.

The indexer selection and FA3 call stay in execute.py. These backends only give that call the
same metadata and forward shape as the other families. QSA metadata is the batch already built
on the infer state, so build_att_metadata has nothing extra to prepare.
"""

import torch

from lightllm.common.attention.backend import AttentionBackend
from lightllm.common.attention_state.bounded_att.window_compressor.qsa_compressor_state import QSACompressorState
from lightllm.common.attention_state.full_att.qsa import FP8QSAFullAttentionState, QSAFullAttentionState
from lightllm.utils.device_utils import is_hopper
from lightllm.utils.sgl_utils import flash_attn_with_kvcache

from .config import QSAAttConfig
from .execute import QSAAttInputs, QSAExecutionState


def qsa_execution_state(model, layer_num: int) -> QSAExecutionState:
    """The layer's pooled indexer keys and optional FP8 KV scales, after cache allocation."""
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


class _QSABackend(AttentionBackend[QSAAttConfig, None, QSAAttInputs]):
    decode = False
    requires_cpu_cache_sync = True

    @classmethod
    def _check_supported(cls, att_config: QSAAttConfig) -> None:
        if flash_attn_with_kvcache is None or not is_hopper():
            raise NotImplementedError("Qwen4 QSA requires FlashAttention-3 on a Hopper GPU")

    def build_att_metadata(self, infer_state) -> None:
        return None

    def forward(self, att_metadata, att_inputs: QSAAttInputs, *, out, alloc_func=torch.empty):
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


class QSAPrefillBackend(_QSABackend):
    name = "qsa_fa3_prefill"
    phase = "prefill"
    decode = False


class QSADecodeBackend(_QSABackend):
    name = "qsa_fa3_decode"
    phase = "decode"
    decode = True
