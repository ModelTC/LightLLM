"""Qwen4 QSA attention through the shared backend layer.

The indexer selection and FA3 call stay in the existing QSA execution state. This module only
gives that call the same impl and step-builder shape as the other families.
"""

from dataclasses import dataclass
from typing import Any

import torch

from lightllm.common.attention.backend import AttentionBackend, AttentionImpl, AttentionMetadata, AttentionStepBuilder
from lightllm.common.attention_state.bounded_att.window_compressor.qsa_compressor_state import QSACompressorState
from lightllm.common.attention_state.full_att.qsa import FP8QSAFullAttentionState, QSAFullAttentionState
from lightllm.common.attention.backends.qsa.execute import QSAAttControl, QSABatch, QSAExecutionState
from lightllm.utils.device_utils import is_hopper
from lightllm.utils.sgl_utils import flash_attn_with_kvcache

from .config import QSALayerConfig


@dataclass(frozen=True)
class QSALayerInputs:
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    execution: QSAExecutionState
    control: QSAAttControl
    batch: QSABatch
    max_visible_length: int | None
    tp_world_size: int
    tp_rank: int
    dist_group: Any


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


class _QSAStepBuilder(AttentionStepBuilder[None]):
    def build(self, batch: AttentionMetadata) -> None:
        return None


class _QSAImpl(AttentionImpl[QSALayerConfig, None, QSALayerInputs]):
    decode = False

    def __init__(self, layer_config: QSALayerConfig) -> None:
        if flash_attn_with_kvcache is None or not is_hopper():
            raise RuntimeError("Qwen4 QSA requires FlashAttention-3 on a Hopper GPU")
        super().__init__(layer_config)

    def forward(self, att_state: None, layer_inputs: QSALayerInputs, *, out: torch.Tensor, alloc_func=torch.empty):
        result = layer_inputs.execution.attend(
            control=layer_inputs.control,
            query=layer_inputs.query,
            key=layer_inputs.key,
            value=layer_inputs.value,
            batch=layer_inputs.batch,
            decode=self.decode,
            max_visible_length=layer_inputs.max_visible_length,
            tp_world_size=layer_inputs.tp_world_size,
            tp_rank=layer_inputs.tp_rank,
            dist_group=layer_inputs.dist_group,
        )
        if result.data_ptr() != out.data_ptr():
            out.copy_(result)
        return out


class QSAPrefillImpl(_QSAImpl):
    decode = False


class QSADecodeImpl(_QSAImpl):
    decode = True


class _QSABackend(AttentionBackend):
    impl_cls = QSAPrefillImpl

    @staticmethod
    def get_step_builder_cls() -> type[AttentionStepBuilder]:
        return _QSAStepBuilder

    @staticmethod
    def get_impl_cls() -> type[AttentionImpl]:
        return _QSABackend.impl_cls

    @classmethod
    def create_step_builder(cls, layer_config: QSALayerConfig, ctx) -> AttentionStepBuilder:
        return _QSAStepBuilder()

    @classmethod
    def requires_cpu_cache_sync(cls) -> bool:
        return True


class QSAPrefillBackend(_QSABackend):
    impl_cls = QSAPrefillImpl

    @staticmethod
    def get_name() -> str:
        return "qsa_fa3_prefill"

    @staticmethod
    def get_impl_cls() -> type[AttentionImpl]:
        return QSAPrefillImpl


class QSADecodeBackend(_QSABackend):
    impl_cls = QSADecodeImpl

    @staticmethod
    def get_name() -> str:
        return "qsa_fa3_decode"

    @staticmethod
    def get_impl_cls() -> type[AttentionImpl]:
        return QSADecodeImpl
