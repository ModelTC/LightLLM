"""FlashMLA 稀疏 MLA decode。不带旋转通道，KV cache 是 fp8_group64_e8m0。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention_backend.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
from ..utils import supports_flashmla_out
from . import NopeSparseMLAAttConfig, NopeSparseMLADecodeAttInputs


@dataclass(frozen=True)
class NopeFP8SparseMLADecodeMetadata:
    """这一步的 FlashMLA scheduler。"""

    # FlashMLA 的 tile scheduler metadata，这一步第一次 kernel 调用时填好。
    sched_meta: object


class NopeFP8SparseMLADecodeBackend(
    DecodeAttentionBackend[NopeSparseMLAAttConfig, NopeFP8SparseMLADecodeMetadata, NopeSparseMLADecodeAttInputs]
):
    """direct_decode_topk_bound 有值时，限制每一行 top-k 的有效项数。

    这样小的 CUDA graph 步可以走直接的 Triton kernel。
    """

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: NopeSparseMLAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        # 2048 个池化项再加上最多三个余数，落在 direct 窗口里。
        topk, kpool = att_config.topk, att_config.kpool
        self.direct_decode_topk_bound = topk + kpool - 1 if (topk, kpool) == (2048, 4) else None
        self._graph_sched_meta: dict[int, object] = {}

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NopeFP8SparseMLADecodeMetadata:
        """CUDA graph 步按 batch 大小保留捕获的 scheduler metadata。"""
        import flash_mla
        from lightllm.common.basemodel.infer_struct import GraphMode

        if infer_state.graph_mode is not GraphMode.EAGER:
            key = infer_state.batch_size
            if key not in self._graph_sched_meta:
                self._graph_sched_meta[key] = flash_mla.get_mla_metadata()[0]
            sched_meta = self._graph_sched_meta[key]
        else:
            sched_meta = flash_mla.get_mla_metadata()[0]
        return NopeFP8SparseMLADecodeMetadata(sched_meta=sched_meta)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NopeFP8SparseMLADecodeMetadata,
        att_inputs: NopeSparseMLADecodeAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入 out 并返回。out 与 q_nope 同形状。每个请求一行 query。"""
        import flash_mla

        config, q_nope, packed = self.att_config, att_inputs.q_nope, att_inputs.kv_cache
        assert q_nope.shape[1] == config.num_heads and q_nope.dtype == config.dtype, "q does not match the att_config"
        indices = att_inputs.topk_cache_indices
        # FlashMLA 读的下标形状是 [rows, 1, topk]。
        if indices.ndim == 2:
            indices = indices.unsqueeze(1)
        assert indices.shape[1] == 1, "FlashMLA sparse decode expects one query row per request"
        heads = q_nope.shape[1]

        from lightllm.common.attention_backend.kernels.sparse_mla import fp8_group64_decode
        from lightllm.common.attention_backend.kernels.sparse_mla.pad_query_heads import pad_query_heads
        from lightllm.common.basemodel.infer_struct import GraphMode

        is_cuda_graph_capture = infer_state.graph_mode is GraphMode.CAPTURE
        if fp8_group64_decode.can_use_fp8_sparse_direct_decode(
            q_nope,
            packed,
            indices,
            config.kv_lora_rank,
            self.direct_decode_topk_bound,
            is_cuda_graph_capture=is_cuda_graph_capture,
        ):
            fp8_group64_decode.fp8_sparse_direct_decode(q_nope, packed, indices, config.softmax_scale, out=out)
            return out
        q = pad_query_heads(q_nope, is_cuda_graph_capture=is_cuda_graph_capture)

        # 一页一个 cache 槽，所以 top-k 下标直接指向槽。
        kv = torch.as_strided(
            packed,
            size=(packed.shape[0], 1, 1, packed.shape[-1]),
            stride=(packed.stride(0), packed.shape[-1], packed.shape[-1], packed.stride(-1)),
        )
        kernel = flash_mla.flash_mla_with_kvcache
        writes_out = q.shape[2] == heads and supports_flashmla_out(kernel=kernel)
        result, _ = kernel(
            q=q,
            k_cache=kv,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=config.kv_lora_rank,
            tile_scheduler_metadata=att_metadata.sched_meta,
            softmax_scale=config.softmax_scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices,
            **({"out": out.unsqueeze(1)} if writes_out else {}),
        )
        if not writes_out:
            out.copy_(result[:, 0, :heads])
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if att_config.kv_cache_format != "fp8_group64_e8m0":
            raise NotImplementedError("FlashMLA NoPE sparse decode supports only the fp8_group64_e8m0 cache")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        """用这份 AttConfig 跑一行 query 的 FlashMLA 稀疏 decode。"""
        import triton

        import flash_mla
        from types import SimpleNamespace
        from lightllm.common.basemodel.infer_struct import GraphMode

        heads, rank = att_config.num_heads, att_config.kv_lora_rank
        backend = cls(role=role, att_config=att_config, build_info=build_info, microbatch_index=0)
        q_nope = torch.randn(1, heads, rank, dtype=att_config.dtype, device="cuda")
        direct = backend.direct_decode_topk_bound is not None
        packed = torch.zeros(4, 1, 584, dtype=torch.uint8, device="cuda")
        packed[:, :, 576:583] = 127
        index_width = (
            triton.cdiv(att_config.topk + att_config.kpool - 1, 128) * 128 if direct else (att_config.topk or 4)
        )
        indices = torch.full((1, index_width), -1, dtype=torch.int32, device="cuda")
        indices[:, 0] = 0
        out = torch.empty_like(q_nope)
        result = backend.forward(
            SimpleNamespace(graph_mode=GraphMode.CAPTURE if direct else GraphMode.EAGER),
            NopeFP8SparseMLADecodeMetadata(sched_meta=flash_mla.get_mla_metadata()[0]),
            NopeSparseMLADecodeAttInputs(q_nope=q_nope, kv_cache=packed, topk_cache_indices=indices),
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(result).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
