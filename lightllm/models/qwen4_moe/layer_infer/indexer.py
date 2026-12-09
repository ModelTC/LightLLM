from functools import lru_cache
from inspect import signature
from typing import Optional

import torch
import triton

from lightllm.common.attention.kernels.qsa.indexer import qsa_compute_scores, qsa_expand_indices, qsa_rotate_query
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
        tokens = query.shape[0]
        width = self.token_budget + self.compress_ratio - 1
        output = torch.empty((tokens, width), dtype=torch.int32, device=query.device)
        blocks = min(indices.shape[1], cache.shape[0] * physical_stride) // self.compress_ratio
        if max_visible_length is not None:
            visible_blocks = max_visible_length // self.compress_ratio
            # A prompt shorter than one pool rounds to zero score blocks.
            blocks = min(blocks, triton.next_power_of_2(visible_blocks))
        block_budget = self.token_budget // self.compress_ratio
        topk = min(blocks, block_budget)
        # The graph-safe DSA path specializes in selecting 512 pooled keys.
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
                self.compress_ratio,
                physical_stride,
                min_visible_pools=block_budget if flashinfer_topk is not None else 0,
            )
            if flashinfer_topk is not None:
                block_lengths = visible_lengths[first : first + count] // self.compress_ratio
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
            qsa_expand_indices(
                selected, requests, visible_lengths, indices, output, first, block_budget, self.compress_ratio
            )
        return output
