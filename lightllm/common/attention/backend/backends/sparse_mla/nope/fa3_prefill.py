"""FA3 稀疏 MLA prefill。top-k 槽当作每页一个 token 的页表。覆盖 GLM-5 的打包 FP8 和 NVFP4 cache，按块反量化。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from . import NopeSparseMLAAttConfig, NopeSparseMLAPrefillAttInputs, NopeProjectedPrefillAttInputs
from .utils import PrefillQueryRows, build_prefill_query_rows

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NopeFA3SparseMLAPrefillMetadata:
    """这一步的请求。请求 i 的 key 从 b1_cu_kv_seq_len[i] 开始，query 从 b1_cu_q_seq_len[i] 开始。"""

    # 请求编号到物理 token 槽的表。
    req_to_token_indexs: torch.Tensor
    # 这一步每个请求的编号，形状 [batch]。
    b_req_idx: torch.Tensor
    # 所有请求的 key 总数。
    total_token_num: int
    # 请求 i 的 key 在这一步 ragged 布局里的起点，形状 [batch + 1]。
    b1_cu_kv_seq_len: torch.Tensor
    # query 的 int32 累积起点，形状 [batch + 1]。
    b1_cu_q_seq_len: torch.Tensor
    # 每个 query 行的可见长度、请求槽和 ragged key 起点。indexer 与本 kernel 共用。
    query_rows: PrefillQueryRows
    # NVFP4 shares either a ragged slot map or a small-query plan across the layers.
    packed_slots: torch.Tensor | None = None
    stage_selected: bool = False


class NopeFA3SparseMLAPrefillBackend(
    PrefillAttentionBackend[
        NopeSparseMLAAttConfig,
        NopeFA3SparseMLAPrefillMetadata,
        NopeSparseMLAPrefillAttInputs | NopeProjectedPrefillAttInputs,
    ]
):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NopeFA3SparseMLAPrefillMetadata:
        slots = None
        selected = False
        if (
            self.att_config.kv_cache_format == "nvfp4"
            and infer_state.total_token_num > infer_state.position_ids.numel()
        ):
            from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import prefill_slots

            # Never unpack more history than the maximum work of reading
            # every requested key separately. Both plans use bounded scratch.
            width = self.att_config.topk + self.att_config.kpool - 1
            selected = infer_state.total_token_num > infer_state.position_ids.numel() * width
            if not selected:
                slots = prefill_slots(
                    infer_state.req_manager.req_to_token_indexs,
                    infer_state.b_req_idx,
                    infer_state.b1_cu_kv_seq_len,
                    infer_state.total_token_num,
                    infer_state.b1_cu_q_seq_len,
                )
        return NopeFA3SparseMLAPrefillMetadata(
            packed_slots=slots,
            stage_selected=selected,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            total_token_num=infer_state.total_token_num,
            b1_cu_kv_seq_len=infer_state.b1_cu_kv_seq_len,
            b1_cu_q_seq_len=infer_state.b1_cu_q_seq_len,
            query_rows=build_prefill_query_rows(infer_state),
        )

    @staticmethod
    def gather_window(att_metadata, packed_kv, current_kv, gathered_kv, chunk_start, chunk_token_num):
        """Stage one request-ordered window, using unquantized values for new tokens."""
        if att_metadata.total_token_num == current_kv.shape[0]:
            return current_kv[chunk_start : chunk_start + chunk_token_num]
        if att_metadata.packed_slots is not None:
            from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import gather_prefill_kv

            slots = att_metadata.packed_slots[chunk_start : chunk_start + chunk_token_num]
            return gather_prefill_kv(packed_kv, slots, current_kv, gathered_kv)
        assert not att_metadata.stage_selected
        from lightllm.common.attention.backend.kernels.sparse_mla.fp8_group64_prefill import _gather_prefill_kv_kernel

        req_to_token_indexs, b_req_idx = (
            att_metadata.req_to_token_indexs,
            att_metadata.b_req_idx,
        )
        _gather_prefill_kv_kernel[(chunk_token_num // 2 + b_req_idx.numel(),)](
            packed_kv,
            current_kv,
            gathered_kv,
            req_to_token_indexs,
            b_req_idx,
            att_metadata.b1_cu_kv_seq_len,
            att_metadata.b1_cu_q_seq_len,
            chunk_start,
            chunk_token_num,
            packed_kv.stride(0),
            current_kv.stride(0),
            current_kv.stride(2),
            req_to_token_indexs_stride_b=req_to_token_indexs.stride(0),
            req_to_token_indexs_stride_s=req_to_token_indexs.stride(1),
            batch_size=b_req_idx.numel(),
            BLOCK_ROWS=2,
            num_warps=2,
        )
        return gathered_kv[:chunk_token_num]

    @torch.no_grad()
    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NopeFA3SparseMLAPrefillMetadata,
        att_inputs: NopeSparseMLAPrefillAttInputs | NopeProjectedPrefillAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入 out 并返回。形状 [query_tokens, num_heads, kv_lora_rank]。

        这一步的 key（已缓存历史反量化后接在 current_kv 旁边）按块收进 workspace。
        每块的部分 attention 在 FP32 里合并进输出。
        """
        import triton
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
        from lightllm.common.attention.backend.kernels.sparse_mla.fp8_group64_prefill import (
            _compact_topk_indices_kernel,
            _merge_att_output_kernel,
        )

        if isinstance(att_inputs, NopeProjectedPrefillAttInputs):
            from sgl_kernel.flash_attn import flash_attn_varlen_func

            flash_attn_varlen_func(
                q=att_inputs.q,
                k=att_inputs.k,
                v=att_inputs.v,
                cu_seqlens_q=att_metadata.b1_cu_q_seq_len,
                cu_seqlens_k=att_metadata.b1_cu_kv_seq_len,
                max_seqlen_q=infer_state.max_q_seq_len,
                max_seqlen_k=infer_state.max_kv_seq_len,
                softmax_scale=self.att_config.softmax_scale,
                causal=True,
                out=out,
            )
            return out

        q, packed_kv = att_inputs.q, att_inputs.kv_cache
        current_kv, topk_token_positions = (
            att_inputs.current_kv,
            att_inputs.topk_token_positions,
        )
        q_kv_start_loc = att_metadata.query_rows.q_kv_start_loc
        assert current_kv is not None and topk_token_positions is not None and q_kv_start_loc is not None
        buffers = att_inputs.fp8_workspace
        assert buffers is not None, "FA3 sparse MLA prefill requires a reserved workspace"
        q_token_num, q_head_num, _ = q.shape
        topk_size = topk_token_positions.shape[1]
        assert q_token_num <= buffers["chunk_cache_seqlens"].numel()
        assert topk_size <= buffers["chunk_topk_indices"].shape[1]

        # 按这一步的尺寸查看 workspace。
        gathered_kv = buffers["gathered_kv"]
        chunk_topk_indices = buffers["chunk_topk_indices"].view(-1)[: q_token_num * topk_size]
        chunk_topk_indices = chunk_topk_indices.view(q_token_num, topk_size)
        chunk_cache_seqlens = buffers["chunk_cache_seqlens"][:q_token_num]
        cu_seqlens_q = buffers["cu_seqlens_q"][: q_token_num + 1]

        total_token_num = att_metadata.total_token_num
        has_history = total_token_num > q_token_num
        if att_metadata.stage_selected:
            from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_selected import nvfp4_selected_attention

            # A selected row can contain both historical and freshly written
            # slots. Read the latter from current_kv to avoid requantization.
            row_table = torch.full((packed_kv.size(0),), -1, device=q.device, dtype=torch.int32)
            row_table.scatter_(0, infer_state.mem_index.long(), cu_seqlens_q[:-1])
            return nvfp4_selected_attention(
                q,
                packed_kv,
                att_inputs.topk_cache_indices.contiguous(),
                self.att_config.softmax_scale,
                current_kv,
                row_table,
                staging_buffer=gathered_kv,
                out=out,
            )
        if not has_history and current_kv.stride(-1) != 1:
            current_kv = current_kv.contiguous()
        gather_chunk_size = min(gathered_kv.shape[0], total_token_num)
        # 只有一块时直接写入 out；多块先在 FP32 里合并。
        single_chunk = gather_chunk_size >= total_token_num

        output = softmax_lse = None
        for chunk_start in range(0, total_token_num, gather_chunk_size):
            chunk_token_num = min(gather_chunk_size, total_token_num - chunk_start)
            chunk_kv = self.gather_window(
                att_metadata, packed_kv, current_kv, gathered_kv, chunk_start, chunk_token_num
            ).view(-1, 1, 1, 512)
            _compact_topk_indices_kernel[(q_token_num,)](
                topk_token_positions,
                q_kv_start_loc,
                chunk_topk_indices,
                chunk_cache_seqlens,
                chunk_start,
                chunk_start + chunk_token_num,
                topk_token_positions.stride(0),
                topk_token_positions.stride(1),
                TOPK=topk_size,
                BLOCK=triton.next_power_of_2(topk_size),
            )
            chunk_output, chunk_softmax_lse, *_ = flash_attn_with_kvcache(
                # only_qv 忽略 Q/K。这些 view 避免再分配占位张量。
                q=q[..., :64],
                k_cache=chunk_kv[..., :64],
                qv=q,
                v_cache=chunk_kv,
                page_table=chunk_topk_indices,
                cache_seqlens=chunk_cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=1,
                softmax_scale=self.att_config.softmax_scale,
                causal=False,
                only_qv=True,
                num_splits=1,
                return_softmax_lse=True,
                out=out if single_chunk else None,
            )
            if chunk_start == 0:
                output, softmax_lse = chunk_output, chunk_softmax_lse
            else:
                # 后面各块的在线归约保持在 FP32。
                output = output.float()
                _merge_att_output_kernel[(q_token_num, triton.cdiv(q_head_num, 4))](
                    output,
                    softmax_lse,
                    chunk_output,
                    chunk_softmax_lse,
                    chunk_softmax_lse.stride(1),
                    chunk_softmax_lse.stride(0),
                    q_head_num=q_head_num,
                    q_token_num=q_token_num,
                    BLOCK_HEADS=4,
                )
            del chunk_output, chunk_softmax_lse
        if not single_chunk:
            out.copy_(output)
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if att_config.kv_cache_format == "nvfp4":
            if att_config.dtype != torch.bfloat16 or att_config.kv_lora_rank != 512 or att_config.topk is None:
                raise NotImplementedError("NVFP4 prefill requires BF16, 512 latent channels and a topk bound")
        elif att_config.kv_cache_format != "fp8_group64_e8m0":
            raise NotImplementedError("FA3 NoPE sparse prefill requires a packed FP8 or NVFP4 cache")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        """用这份 AttConfig 跑一个没有缓存前缀的请求，走 FA3 稀疏 MLA prefill。"""
        tokens, heads, rank = 2, att_config.num_heads, att_config.kv_lora_rank
        fp4 = att_config.kv_cache_format == "nvfp4"
        total = tokens + int(fp4)
        topk = att_config.topk or 4
        q = torch.randn(tokens, heads, rank, dtype=att_config.dtype, device="cuda")
        current_kv = torch.randn(tokens, 1, rank, dtype=att_config.dtype, device="cuda")
        positions = torch.full((tokens, topk), -1, dtype=torch.int32, device="cuda")
        positions[:, : min(tokens, topk)] = torch.arange(min(tokens, topk), dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        from types import SimpleNamespace

        cls(role=role, att_config=att_config, build_info=build_info, microbatch_index=0).forward(
            SimpleNamespace(),
            NopeFA3SparseMLAPrefillMetadata(
                req_to_token_indexs=torch.zeros(1, tokens, dtype=torch.int32, device="cuda"),
                b_req_idx=torch.zeros(1, dtype=torch.int32, device="cuda"),
                total_token_num=total,
                packed_slots=torch.tensor([0, -1, -2], dtype=torch.int32, device="cuda") if fp4 else None,
                b1_cu_kv_seq_len=torch.tensor(data=[0, total], dtype=torch.int32, device="cuda"),
                b1_cu_q_seq_len=torch.tensor(data=[0, tokens], dtype=torch.int32, device="cuda"),
                query_rows=PrefillQueryRows(
                    q_kv_seq_len=torch.full((tokens,), tokens, dtype=torch.int32, device="cuda"),
                    q_req_idx=torch.zeros(tokens, dtype=torch.int32, device="cuda"),
                    q_kv_start_loc=torch.zeros(tokens, dtype=torch.int32, device="cuda"),
                ),
            ),
            NopeSparseMLAPrefillAttInputs(
                q=q,
                kv_cache=torch.zeros(1, 1, 288, dtype=torch.uint8, device="cuda") if fp4 else current_kv,
                topk_cache_indices=positions,
                topk_token_positions=positions,
                current_kv=current_kv,
                fp8_workspace={
                    "gathered_kv": torch.empty(tokens, 1, rank, dtype=att_config.dtype, device="cuda"),
                    "chunk_topk_indices": torch.empty(tokens, topk, dtype=torch.int32, device="cuda"),
                    "chunk_cache_seqlens": torch.empty(tokens, dtype=torch.int32, device="cuda"),
                    "cu_seqlens_q": torch.arange(tokens + 1, dtype=torch.int32, device="cuda"),
                },
            ),
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
