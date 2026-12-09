import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.kernels.qsa.compress import pool_with_ring
from lightllm.common.attention.kernels.qsa.indexer import QSA_QUERY_TILE
from lightllm.common.attention_state.bounded_att.window_compressor.qsa_compressor_state import (
    QSACompressorState,
)
from lightllm.common.attention_state.full_att.qsa import FP8QSAFullAttentionState, QSAFullAttentionState
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import lightllm_per_token_group_quant_fp8
from lightllm.distributed import all_gather_into_tensor
from lightllm.utils.device_utils import is_hopper
from lightllm.utils.sgl_utils import flash_attn_with_kvcache

from ..base_att import AttControl, BaseAttBackend, BaseDecodeAttState, BasePrefillAttState
from ..fa3.fp import Fa3AttBackend

if TYPE_CHECKING:
    from lightllm.models.qwen4_moe.layer_infer.indexer import Qwen4QSAIndexer


def qsa_fa3_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    kv_descales: torch.Tensor | None = None,
) -> torch.Tensor:
    if not query.shape[0]:
        return query.new_empty((*query.shape[:-1], value.shape[-1]))

    output_dtype = query.dtype
    q_descale = k_descale = v_descale = None
    if kv_descales is not None:
        key = key.view(torch.float8_e4m3fn)
        value = value.view(torch.float8_e4m3fn)
        # Each QSA query is its own FA3 batch row.
        flat_query = query.flatten(1).contiguous()
        query_fp8 = torch.empty_like(flat_query, dtype=key.dtype)
        q_descale = torch.empty((query.shape[0], key.shape[1]), dtype=torch.float32, device=query.device)
        lightllm_per_token_group_quant_fp8(flat_query, flat_query.shape[1] // key.shape[1], query_fp8, q_descale)
        query = query_fp8.view_as(query)
        k_descale, v_descale = kv_descales[:, None, :].expand(-1, query.shape[0], -1).unbind()

    # Each prefill or verification token has its own selection. Present it as a single query over 1-token pages.
    output = flash_attn_with_kvcache(
        q=query.unsqueeze(1),
        k_cache=key.unsqueeze(1),
        v_cache=value.unsqueeze(1),
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        causal=False,
    )
    return output.squeeze(1).to(output_dtype)


@dataclass
class QSABatch:
    slot_table: torch.Tensor
    active_rows: torch.Tensor
    key_lengths: torch.Tensor
    query_rows: torch.Tensor
    visible_lengths: torch.Tensor
    cache_seqlens: torch.Tensor
    mem_indices: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    b1_cu_q_seq_len: torch.Tensor

    @classmethod
    def from_metadata(cls, metadata, slot_table, mem_indices, cos, sin, compress_ratio: int, token_budget: int):
        visible = metadata.visible_lengths
        # The indexer's budget covers complete groups. The query also attends to the unfinished tail.
        tail = visible % compress_ratio
        cache_seqlens = (visible - tail).clamp_max(token_budget) + tail
        return cls(
            slot_table,
            metadata.active_rows,
            metadata.key_lengths,
            metadata.query_rows,
            visible,
            cache_seqlens,
            mem_indices,
            cos,
            sin,
            metadata.b1_cu_q_seq_len,
        )


@dataclass
class QSAExecutionState:
    pooled_keys: torch.Tensor
    indexer_tail: torch.Tensor
    pool_slot_stride: int
    kv_descales: torch.Tensor | None = None

    def select(self, indexer, index_query, batch, decode, max_visible_length, tp_world_size, tp_rank, dist_group):
        tokens = index_query.shape[0]
        # Keep each TP shard aligned to the grouped indexer's four-query score tiles.
        sharded = tp_world_size > 1 and tokens > 0 and tokens % (QSA_QUERY_TILE * tp_world_size) == 0
        rows = tokens // tp_world_size if sharded else tokens
        first = tp_rank * rows if sharded else 0
        selected = indexer.select(
            index_query[first : first + rows],
            self.pooled_keys,
            batch.query_rows[first : first + rows],
            batch.visible_lengths[first : first + rows],
            batch.slot_table,
            query_chunk_size=max(64, rows) if decode else 1024,
            max_visible_length=max_visible_length,
            physical_stride=self.pool_slot_stride,
        )
        if sharded:
            output = torch.empty((tokens, selected.shape[1]), dtype=selected.dtype, device=selected.device)
            all_gather_into_tensor(output, selected, group=dist_group)
            return output
        return selected

    def attend(
        self,
        control: "QSAAttControl",
        query,
        key,
        value,
        batch: QSABatch,
        *,
        decode: bool = False,
        max_visible_length: int | None = None,
        tp_world_size: int = 1,
        tp_rank: int = 0,
        dist_group=None,
    ):
        indexer = control.indexer
        pool_with_ring(
            control.raw_keys,
            self.indexer_tail,
            batch,
            self.pooled_keys,
            self.pool_slot_stride,
            control.key_norm_weight,
            indexer.compress_ratio,
            indexer.eps,
        )
        selected = self.select(
            indexer, control.index_query, batch, decode, max_visible_length, tp_world_size, tp_rank, dist_group
        )
        return qsa_fa3_attention(query, key, value, selected, batch.cache_seqlens, self.kv_descales)


@dataclass
class QSAAttControl(AttControl):
    indexer: "Qwen4QSAIndexer | None" = None
    index_query: torch.Tensor | None = None
    raw_keys: torch.Tensor | None = None
    key_norm_weight: torch.Tensor | None = None


class QSAFa3AttBackend(BaseAttBackend):
    requires_cpu_cache_sync = Fa3AttBackend.requires_cpu_cache_sync

    def __init__(self, model):
        if flash_attn_with_kvcache is None or not is_hopper():
            raise RuntimeError("Qwen4 QSA requires FlashAttention-3 on a Hopper GPU")
        super().__init__(model)
        manager = model.att_state_manager
        role = model.att_state_role
        indexer_tails = {
            layer: state.get_layer_view(layer)
            for state in manager.get_bounded_attention_states(role)
            if isinstance(state, QSACompressorState)
            for layer in state.config.logical_layer_ids
        }
        self.layer_views = {
            layer: QSAExecutionState(
                state.indexer_view(layer),
                indexer_tails[layer],
                state.pool_slot_stride,
                state.get_kv_descales(layer) if isinstance(state, FP8QSAFullAttentionState) else None,
            )
            for state in manager.get_full_attention_states(role)
            if isinstance(state, (QSAFullAttentionState, FP8QSAFullAttentionState))
            for group in state.config.logical_layer_groups
            for layer in group
        }

    def create_att_prefill_state(self, infer_state):
        return QSAPrefillAttState(backend=self, _infer_state_weak_ref=weakref.ref(infer_state))

    def create_att_decode_state(self, infer_state):
        return QSADecodeAttState(backend=self, _infer_state_weak_ref=weakref.ref(infer_state))

    def attend(self, q, k, v, att_control, infer_state, *, decode):
        return self.layer_views[att_control.logical_layer_id].attend(
            att_control,
            q,
            k,
            v,
            infer_state.qsa_batch,
            decode=decode,
            max_visible_length=None if decode else infer_state.max_kv_seq_len,
            tp_world_size=self.model.tp_world_size_,
            tp_rank=self.model.tp_rank_,
            dist_group=infer_state.dist_group,
        )


class QSAPrefillAttState(BasePrefillAttState):
    def init_state(self):
        pass

    def prefill_att(self, q, k, v, att_control=QSAAttControl(), alloc_func=torch.empty):
        return self.backend.attend(q, k, v, att_control, self.infer_state, decode=False)


class QSADecodeAttState(BaseDecodeAttState):
    def init_state(self):
        pass

    def decode_att(self, q, k, v, att_control=QSAAttControl(), alloc_func=torch.empty):
        return self.backend.attend(q, k, v, att_control, self.infer_state, decode=True)
