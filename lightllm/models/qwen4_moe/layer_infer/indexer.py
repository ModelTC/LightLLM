from dataclasses import dataclass
from functools import lru_cache
from inspect import signature
from typing import Optional

import torch
import triton

from lightllm.common.attention.kernels.qsa.compress import pool_with_ring
from lightllm.common.attention.kernels.qsa.indexer import (
    QSA_QUERY_TILE,
    qsa_compute_scores,
    qsa_expand_indices,
    qsa_rotate_query,
)
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import grouped_gemma_rmsnorm


@lru_cache(maxsize=1)
def _load_flashinfer_topk():
    try:
        from flashinfer import top_k_ragged_transform
    except ImportError:
        return None
    if "dsa_graph_safe" not in signature(top_k_ragged_transform).parameters:
        return None
    return top_k_ragged_transform


class Qwen4QSAIndexer:
    def __init__(self, config):
        self.head_dim = config["indexer_head_dim"]
        self.query_heads = config["indexer_n_heads"]
        self.token_budget = config["indexer_budget"]
        self.compress_ratio = config["indexer_compress_ratio"]
        self.eps = config["rms_norm_eps"]

    @torch.no_grad()
    def project(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, layer_weight):
        projected = layer_weight.indexer_qk_proj.mm(hidden, use_custom_tensor_mananger=False)
        query_width = self.query_heads * self.head_dim
        query = projected[:, :query_width].contiguous().view(-1, self.head_dim)
        query = grouped_gemma_rmsnorm(query, layer_weight.indexer_q_norm.weight, 1, self.eps).view(
            hidden.shape[0], self.query_heads, self.head_dim
        )
        return qsa_rotate_query(query, cos, sin), projected[:, query_width:]

    @torch.no_grad()
    def select(
        self,
        query: torch.Tensor,
        cache: torch.Tensor,
        requests: torch.Tensor,
        visible_lengths: torch.Tensor,
        indices: torch.Tensor,
        query_chunk_size: int = 64,
        *,
        max_visible_length: Optional[int] = None,
        physical_stride: int = 1,
    ) -> torch.Tensor:
        return select_qsa_pages(
            query=query,
            cache=cache,
            requests=requests,
            visible_lengths=visible_lengths,
            indices=indices,
            token_budget=self.token_budget,
            compress_ratio=self.compress_ratio,
            query_chunk_size=query_chunk_size,
            max_visible_length=max_visible_length,
            physical_stride=physical_stride,
        )

    @torch.no_grad()
    def select_cache_slots(
        self,
        *,
        index_query: torch.Tensor,
        raw_keys: torch.Tensor,
        key_norm_weight: torch.Tensor,
        pooled_keys: torch.Tensor,
        indexer_tail: torch.Tensor,
        position_cos: torch.Tensor,
        position_sin: torch.Tensor,
        pool_slot_stride: int,
        decode: bool,
        max_kv_seq_len: Optional[int],
        infer_state,
    ) -> torch.Tensor:
        """池化 indexer key，选出这一层每个 query 要看的 cache 槽。"""
        metadata = infer_state.qwen4_moe_metadata
        pool_with_ring(
            raw_keys=raw_keys,
            indexer_tail=indexer_tail,
            pooled_keys=pooled_keys,
            pool_slot_stride=pool_slot_stride,
            key_norm_weight=key_norm_weight,
            compress_ratio=self.compress_ratio,
            eps=self.eps,
            position_cos=position_cos,
            position_sin=position_sin,
            mem_index=infer_state.mem_index,
            q_req_idx=metadata.query_rows,
            q_kv_seq_len=metadata.visible_lengths,
            b1_cu_q_seq_len=metadata.b1_cu_q_seq_len,
            active_req_idx=metadata.active_rows,
            active_kv_seq_len=metadata.key_lengths,
        )
        tp_world_size, tp_rank = _tp_shard(infer_state)
        return self.select_sharded(
            query=index_query,
            cache=pooled_keys,
            q_req_idx=metadata.query_rows,
            q_kv_seq_len=metadata.visible_lengths,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            decode=decode,
            max_visible_length=max_kv_seq_len,
            pool_slot_stride=pool_slot_stride,
            tp_world_size=tp_world_size,
            tp_rank=tp_rank,
            dist_group=infer_state.dist_group,
        )

    @torch.no_grad()
    def select_sharded(
        self,
        *,
        query: torch.Tensor,
        cache: torch.Tensor,
        q_req_idx: torch.Tensor,
        q_kv_seq_len: torch.Tensor,
        req_to_token_indexs: torch.Tensor,
        decode: bool,
        max_visible_length: Optional[int],
        pool_slot_stride: int,
        tp_world_size: int,
        tp_rank: int,
        dist_group,
    ) -> torch.Tensor:
        """按 TP 切分 query 后选页，再收齐每个 rank 的结果。"""
        from lightllm.distributed import all_gather_into_tensor

        tokens = query.shape[0]
        sharded = tp_world_size > 1 and tokens > 0 and tokens % (QSA_QUERY_TILE * tp_world_size) == 0
        rows = tokens // tp_world_size if sharded else tokens
        first = tp_rank * rows if sharded else 0
        selected = self.select(
            query=query[first : first + rows],
            cache=cache,
            requests=q_req_idx[first : first + rows],
            visible_lengths=q_kv_seq_len[first : first + rows],
            indices=req_to_token_indexs,
            query_chunk_size=max(64, rows) if decode else 1024,
            max_visible_length=max_visible_length,
            physical_stride=pool_slot_stride,
        )
        if not sharded:
            return selected
        gathered = torch.empty((tokens, selected.shape[1]), dtype=selected.dtype, device=selected.device)
        all_gather_into_tensor(output_=gathered, input_=selected, group=dist_group)
        return gathered


def select_qsa_pages(
    query: torch.Tensor,
    cache: torch.Tensor,
    requests: torch.Tensor,
    visible_lengths: torch.Tensor,
    indices: torch.Tensor,
    *,
    token_budget: int,
    compress_ratio: int,
    query_chunk_size: int = 64,
    max_visible_length: Optional[int] = None,
    physical_stride: int = 1,
) -> torch.Tensor:
    """按预算选出每个 query 要看的原始 token 下标。"""
    tokens = query.shape[0]
    width = token_budget + compress_ratio - 1
    output = torch.empty((tokens, width), dtype=torch.int32, device=query.device)
    blocks = min(indices.shape[1], cache.shape[0] * physical_stride) // compress_ratio
    if max_visible_length is not None:
        visible_blocks = max_visible_length // compress_ratio
        # 比一个 pool 还短的 prompt 会把 score block 数收成 0。
        blocks = min(blocks, triton.next_power_of_2(visible_blocks))
    block_budget = token_budget // compress_ratio
    topk = min(blocks, block_budget)
    # graph-safe 的 DSA 路径只实现选出 512 个 pooled key。
    flashinfer_topk = _load_flashinfer_topk() if topk == 512 else None
    max_score_elements = 16 * 1024 * 1024
    query_chunk_size = min(query_chunk_size, max(1, max_score_elements // max(blocks, 1)))
    score_buffer = torch.empty((min(tokens, query_chunk_size), blocks), dtype=torch.float32, device=query.device)
    for first in range(0, tokens, query_chunk_size):
        count = min(query_chunk_size, tokens - first)
        scores = score_buffer[:count]
        qsa_compute_scores(
            query,
            cache,
            requests,
            visible_lengths,
            indices,
            scores,
            first,
            compress_ratio,
            physical_stride,
            min_visible_pools=block_budget if flashinfer_topk is not None else 0,
        )
        if flashinfer_topk is not None:
            block_lengths = visible_lengths[first : first + count] // compress_ratio
            selected = flashinfer_topk(
                scores,
                torch.zeros_like(block_lengths),
                block_lengths,
                topk,
                deterministic=True,
                tie_break=1,
                dsa_graph_safe=True,
            )
        else:
            selected = torch.topk(scores, topk, dim=-1, sorted=False).indices
        qsa_expand_indices(selected, requests, visible_lengths, indices, output, first, block_budget, compress_ratio)
    return output


@dataclass
class QSAExecutionState:
    """一层的 pooled indexer key，以及可选的 FP8 KV scale。"""

    pooled_keys: torch.Tensor
    indexer_tail: torch.Tensor
    pool_slot_stride: int
    kv_descales: torch.Tensor | None = None


def qsa_execution_state(model, layer_num: int) -> QSAExecutionState:
    """cache 分配之后，取出这一层的 pooled indexer key 和可选的 FP8 KV scale。"""
    from lightllm.common.attention_state.bounded_att.window_compressor.qsa_compressor_state import QSACompressorState
    from lightllm.common.attention_state.full_att.qsa import FP8QSAFullAttentionState, QSAFullAttentionState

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


def _tp_shard(infer_state) -> tuple[int, int]:
    """选页切分用的 TP 大小和序号，与 all_gather 用的是同一个 dist_group。"""
    import torch.distributed as dist

    from lightllm.distributed.communication_op import CustomProcessGroup, _is_single_group

    group = infer_state.dist_group
    if group is None or _is_single_group(group=group):
        return 1, 0
    device_group = group.device_group if isinstance(group, CustomProcessGroup) else group
    return dist.get_world_size(group=device_group), dist.get_rank(group=device_group)
