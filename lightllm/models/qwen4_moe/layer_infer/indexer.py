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
        head_dim = config.get("head_dim")
        self.rotary_dim = int(head_dim * config.get("partial_rotary_factor", 1.0)) if head_dim is not None else None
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
        return qsa_rotate_query(query, cos, sin, rotary_dim=self.rotary_dim), projected[:, query_width:]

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
        mem_index: torch.Tensor,
        q_req_idx: torch.Tensor,
        q_kv_seq_len: torch.Tensor,
        b1_cu_q_seq_len: torch.Tensor,
        active_req_idx: torch.Tensor,
        active_kv_seq_len: torch.Tensor,
        req_to_token_indexs: torch.Tensor,
        pool_slot_stride: int,
        decode: bool,
        max_kv_seq_len: Optional[int],
        dist_group,
    ) -> torch.Tensor:
        """池化 indexer key，选出这一层每个 query 要看的 cache 槽。"""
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
            mem_index=mem_index,
            q_req_idx=q_req_idx,
            q_kv_seq_len=q_kv_seq_len,
            b1_cu_q_seq_len=b1_cu_q_seq_len,
            active_req_idx=active_req_idx,
            active_kv_seq_len=active_kv_seq_len,
        )
        tp_world_size, tp_rank = _tp_shard(dist_group=dist_group)
        return self.select_sharded(
            query=index_query,
            cache=pooled_keys,
            q_req_idx=q_req_idx,
            q_kv_seq_len=q_kv_seq_len,
            req_to_token_indexs=req_to_token_indexs,
            decode=decode,
            max_visible_length=max_kv_seq_len,
            pool_slot_stride=pool_slot_stride,
            tp_world_size=tp_world_size,
            tp_rank=tp_rank,
            dist_group=dist_group,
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


def _tp_shard(dist_group) -> tuple[int, int]:
    """选页切分用的 TP 大小和序号，与 all_gather 用的是同一个 dist_group。"""
    import torch.distributed as dist

    from lightllm.distributed.communication_op import CustomProcessGroup, _is_single_group

    if dist_group is None or _is_single_group(group=dist_group):
        return 1, 0
    device_group = dist_group.device_group if isinstance(dist_group, CustomProcessGroup) else dist_group
    return dist.get_world_size(group=device_group), dist.get_rank(group=device_group)
