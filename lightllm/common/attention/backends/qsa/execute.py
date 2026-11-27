"""QSA selection and the FA3 call over the selected pages."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.kernels.qsa.compress import pool_with_ring
from lightllm.common.attention.kernels.qsa.indexer import QSA_QUERY_TILE
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import lightllm_per_token_group_quant_fp8
from lightllm.distributed import all_gather_into_tensor
from lightllm.utils.sgl_utils import flash_attn_with_kvcache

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
            slot_table=slot_table,
            active_rows=metadata.active_rows,
            key_lengths=metadata.key_lengths,
            query_rows=metadata.query_rows,
            visible_lengths=visible,
            cache_seqlens=cache_seqlens,
            mem_indices=mem_indices,
            cos=cos,
            sin=sin,
            b1_cu_q_seq_len=metadata.b1_cu_q_seq_len,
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
            raw_keys=control.raw_keys,
            indexer_tail=self.indexer_tail,
            batch=batch,
            pooled_keys=self.pooled_keys,
            pool_slot_stride=self.pool_slot_stride,
            key_norm_weight=control.key_norm_weight,
            compress_ratio=indexer.compress_ratio,
            eps=indexer.eps,
        )
        selected = self.select(
            indexer, control.index_query, batch, decode, max_visible_length, tp_world_size, tp_rank, dist_group
        )
        return qsa_fa3_attention(
            query=query,
            key=key,
            value=value,
            page_table=selected,
            cache_seqlens=batch.cache_seqlens,
            kv_descales=self.kv_descales,
        )


@dataclass
class QSALayerInputs:
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    execution: QSAExecutionState
    control: "QSAAttControl"
    batch: QSABatch
    max_visible_length: int | None
    tp_world_size: int
    tp_rank: int
    dist_group: object


@dataclass
class QSAAttControl:
    logical_layer_id: int = 0
    indexer: "Qwen4QSAIndexer | None" = None
    index_query: torch.Tensor | None = None
    raw_keys: torch.Tensor | None = None
    key_norm_weight: torch.Tensor | None = None
