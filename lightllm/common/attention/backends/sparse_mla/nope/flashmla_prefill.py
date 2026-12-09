"""FlashMLA 稀疏 MLA prefill。不带旋转通道，KV cache 按模型 dtype 存。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    PrefillAttentionBackend,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
from ..utils import supports_flashmla_out
from . import NopeSparseMLAAttConfig, NopeSparseMLAPrefillAttInputs
from .utils import PrefillQueryRows, build_prefill_query_rows


@dataclass(frozen=True)
class NopeFlashMLASparsePrefillMetadata:
    """这一步的 query 行布局。indexer 读它，kernel 只读调用方传入的槽。"""

    query_rows: PrefillQueryRows


class NopeFlashMLASparsePrefillBackend(
    PrefillAttentionBackend[NopeSparseMLAAttConfig, NopeFlashMLASparsePrefillMetadata, NopeSparseMLAPrefillAttInputs]
):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NopeFlashMLASparsePrefillMetadata:
        return NopeFlashMLASparsePrefillMetadata(query_rows=build_prefill_query_rows(infer_state))

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NopeFlashMLASparsePrefillMetadata,
        att_inputs: NopeSparseMLAPrefillAttInputs,
        *,
        out: Optional[torch.Tensor] = None,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """返回 [query_tokens, num_heads, kv_lora_rank]。调用方给了 out 就写入它。"""
        config, q = self.att_config, att_inputs.q
        assert q.shape[1] == config.num_heads and q.dtype == config.dtype, "q does not match the att_config"
        output_shape = (q.shape[0], q.shape[1], config.kv_lora_rank)
        if out is None:
            out = alloc_func(output_shape, dtype=q.dtype, device=q.device)
        indices = att_inputs.topk_cache_indices
        # FlashMLA 读的下标形状是 [rows, 1, topk]。
        if indices.ndim == 2:
            indices = indices.unsqueeze(1)
        if q.shape[0] == 0:
            return out
        heads = q.shape[1]
        padded_heads = -(-heads // 64) * 64
        kv = att_inputs.kv_cache
        softmax_scale = config.softmax_scale
        if heads == padded_heads and out.is_contiguous():
            kernel = self._bf16_prefill_out_kernel()
            if kernel is not None:
                kernel(
                    q=q,
                    kv=kv,
                    indices=indices,
                    sm_scale=softmax_scale,
                    d_v=out.shape[2],
                    out=out,
                )
                return out

        from sgl_kernel.flash_mla import flash_mla_sparse_fwd

        chunk_size = 128
        for start in range(0, q.shape[0], chunk_size):
            rows = slice(start, start + chunk_size)
            query_chunk = q[rows]
            if heads != padded_heads:
                query_chunk = torch.nn.functional.pad(query_chunk, (0, 0, 0, padded_heads - heads))
            result = flash_mla_sparse_fwd(
                q=query_chunk,
                kv=kv,
                indices=indices[rows],
                sm_scale=softmax_scale,
                d_v=out.shape[2],
            )[0]
            out[rows].copy_(result[:, :heads])
            del result
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if att_config.kv_cache_format != "bf16":
            raise NotImplementedError("FlashMLA NoPE sparse prefill supports only the bf16 cache")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        """用这份 AttConfig 跑两个没有缓存前缀的 query token。"""
        tokens, heads, rank = 2, att_config.num_heads, att_config.kv_lora_rank
        topk = att_config.topk or 4
        q = torch.randn(tokens, heads, rank, dtype=att_config.dtype, device="cuda")
        keys = torch.randn(tokens, 1, rank, dtype=att_config.dtype, device="cuda")
        indices = torch.full((tokens, topk), -1, dtype=torch.int32, device="cuda")
        indices[:, : min(tokens, topk)] = torch.arange(min(tokens, topk), dtype=torch.int32, device="cuda")
        out = torch.empty(tokens, heads, rank, dtype=att_config.dtype, device="cuda")
        from types import SimpleNamespace

        result = cls(role=role, att_config=att_config, build_info=build_info, microbatch_index=0).forward(
            SimpleNamespace(),
            NopeFlashMLASparsePrefillMetadata(
                query_rows=PrefillQueryRows(
                    q_kv_seq_len=torch.full((tokens,), tokens, dtype=torch.int32, device="cuda"),
                    q_req_idx=torch.zeros(tokens, dtype=torch.int32, device="cuda"),
                )
            ),
            NopeSparseMLAPrefillAttInputs(q=q, kv_cache=keys, topk_cache_indices=indices),
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(result).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")

    # --- 辅助函数 ---
    @staticmethod
    @lru_cache(maxsize=1)
    def _bf16_prefill_out_kernel():
        """能把结果直接写入 out 的 bf16 sparse prefill kernel。没有这个入口时返回 None。"""
        try:
            from flash_mla import flash_mla_sparse_fwd
        except ImportError:
            return None
        return flash_mla_sparse_fwd if supports_flashmla_out(kernel=flash_mla_sparse_fwd) else None
