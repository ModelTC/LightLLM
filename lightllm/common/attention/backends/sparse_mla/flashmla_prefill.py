"""FlashMLA sparse MLA: prefill over bf16 or packed FP8 caches and decode over packed FP8 caches."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
from . import SparseMLADecodeAttInputs, SparseMLAAttConfig, SparseMLAPrefillAttInputs
from .utils import supports_flashmla_out
from .dsv32_indexer import build_dsv32_indexer_tensors, dsv32_ragged_reused_bytes


@dataclass(frozen=True)
class FlashMLASparsePrefillMetadata:
    """mem_index holds the cache slots of the step's new tokens; has_cached_prefix says whether any
    request reads keys from earlier steps.

    ks, ke, lengths and ragged_mem_index are this step's indexer coordinates.
    """

    mem_index: Optional[torch.Tensor]
    has_cached_prefix: bool
    ks: torch.Tensor
    ke: torch.Tensor
    lengths: torch.Tensor
    ragged_mem_index: torch.Tensor


@lru_cache(maxsize=1)
def _bf16_prefill_out_kernel():
    try:
        from flash_mla import flash_mla_sparse_fwd
    except ImportError:
        return None
    return flash_mla_sparse_fwd if supports_flashmla_out(kernel=flash_mla_sparse_fwd) else None


class FlashMLASparsePrefillBackend(
    PrefillAttentionBackend[SparseMLAAttConfig, FlashMLASparsePrefillMetadata, SparseMLAPrefillAttInputs]
):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashMLASparsePrefillMetadata:
        ks, ke, lengths, ragged_mem_index = build_dsv32_indexer_tensors(backend=self, infer_state=infer_state)
        return FlashMLASparsePrefillMetadata(
            mem_index=infer_state.mem_index,
            has_cached_prefix=(infer_state.max_cache_len or 0) > 0,
            ks=ks,
            ke=ke,
            lengths=lengths,
            ragged_mem_index=ragged_mem_index,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FlashMLASparsePrefillMetadata,
        att_inputs: SparseMLAPrefillAttInputs,
        *,
        out: Optional[torch.Tensor] = None,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Return [query_tokens, num_heads, kv_lora_rank], filling out if supplied.

        A packed FP8 cache is not read directly: the step's own keys come from current_kv and, when
        some request has a cached prefix, the selected history is dequantized next to them.
        """
        config, q = self.att_config, att_inputs.q
        assert q.shape[1] == config.num_heads and q.dtype == config.dtype, "q does not match the att_config"
        output_shape = (q.shape[0], q.shape[1], config.kv_lora_rank)

        if config.kv_cache_format == "bf16":
            if out is None:
                out = alloc_func(output_shape, dtype=q.dtype, device=q.device)
            indices = att_inputs.topk_cache_indices
            # FlashMLA reads indices shaped [rows, 1, topk].
            if indices.ndim == 2:
                indices = indices.unsqueeze(1)
            # Write the caller's out directly, or bound the legacy kernel's temporary storage to 128 query rows.
            if q.shape[0] == 0:
                return out
            heads = q.shape[1]
            padded_heads = -(-heads // 64) * 64
            kv = att_inputs.kv_cache
            softmax_scale = config.softmax_scale
            if heads == padded_heads and out.is_contiguous():
                kernel = _bf16_prefill_out_kernel()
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

        from flash_mla import flash_mla_sparse_fwd

        current_kv = att_inputs.current_kv
        assert current_kv is not None and att_inputs.topk_ragged_indices is not None
        kv, indices = current_kv, att_inputs.topk_ragged_indices
        if att_metadata.has_cached_prefix:
            from lightllm.common.basemodel.triton_kernel.kv_copy.prefill_compact_kv_flashmla_fp8 import (
                get_prefill_kv_cache_and_remap_indices_triton,
            )

            kv, indices = get_prefill_kv_cache_and_remap_indices_triton(
                packed_kv=att_inputs.kv_cache,
                topk_mem_indices=att_inputs.topk_cache_indices,
                prefill_mem_index=att_metadata.mem_index,
                prefill_cache_kv=current_kv,
                prefill_dtype=current_kv.dtype,
            )

        supports_out = supports_flashmla_out(kernel=flash_mla_sparse_fwd)
        if supports_out and out is None:
            out = alloc_func(output_shape, dtype=q.dtype, device=q.device)
        result, _, _ = flash_mla_sparse_fwd(
            q=q,
            kv=kv,
            indices=indices.unsqueeze(1) if indices.ndim == 2 else indices,
            sm_scale=config.softmax_scale,
            d_v=config.kv_lora_rank,
            **({"out": out} if supports_out else {}),
        )
        if out is None:
            return result
        if not supports_out:
            out.copy_(result)
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: SparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if att_config.kv_cache_format not in ("bf16", "fp8_ds_mla"):
            raise NotImplementedError(f"FlashMLA sparse prefill does not support {att_config.kv_cache_format!r}")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: SparseMLAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run two query tokens with no cached prefix through this AttConfig's FlashMLA sparse prefill."""
        tokens, heads, rank, rope = (
            2,
            att_config.num_heads,
            att_config.kv_lora_rank,
            att_config.qk_rope_head_dim,
        )
        topk = att_config.topk or 4
        width = rank + rope
        q = torch.randn(tokens, heads, width, dtype=att_config.dtype, device="cuda")
        keys = torch.randn(tokens, 1, width, dtype=att_config.dtype, device="cuda")
        indices = torch.full((tokens, topk), -1, dtype=torch.int32, device="cuda")
        indices[:, : min(tokens, topk)] = torch.arange(min(tokens, topk), dtype=torch.int32, device="cuda")
        out = torch.empty(tokens, heads, rank, dtype=att_config.dtype, device="cuda")
        if att_config.kv_cache_format == "bf16":
            att_inputs = SparseMLAPrefillAttInputs(q=q, kv_cache=keys, topk_cache_indices=indices)
        else:
            att_inputs = SparseMLAPrefillAttInputs(
                q=q,
                kv_cache=keys,
                topk_cache_indices=indices,
                topk_ragged_indices=indices,
                current_kv=keys,
            )
        indexer = torch.empty(0, dtype=torch.int32, device="cuda")
        from types import SimpleNamespace

        result = cls(role=role, att_config=att_config, build_info=build_info, microbatch_index=0).forward(
            SimpleNamespace(),
            FlashMLASparsePrefillMetadata(
                mem_index=None,
                has_cached_prefix=False,
                ks=indexer,
                ke=indexer,
                lengths=indexer,
                ragged_mem_index=indexer,
            ),
            att_inputs,
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(result).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
