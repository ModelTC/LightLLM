import dataclasses
import weakref

import torch
import triton

from lightllm.common.basemodel.infer_struct import GraphMode

from .glm5_next import Glm5NextPackedPrefillState, Glm5NextSparseDecodeState
from ..base_att import BaseAttBackend


# Cap each microbatch's BF16 KV workspace at 2 GiB (2097152 × 512 × 2 bytes).
KV_GATHER_CHUNK_SIZE = 2097152


class Fp8Glm5NextSparseAttBackend(BaseAttBackend):
    def __init__(self, model):
        super().__init__(model=model)
        self._prefill_workspaces = self.allocate_prefill_workspaces(model)

    @classmethod
    def allocate_prefill_workspaces(cls, model):
        regions = 1 + int(model.args.enable_prefill_microbatch_overlap)
        q_token_capacity = model.batch_max_tokens
        topk_size = triton.cdiv(model.config["index_topk"] + 3, 128) * 128
        kv_token_capacity = min(KV_GATHER_CHUNK_SIZE, model.max_req_num * model.max_seq_length + q_token_capacity)
        if model.args.run_mode == "decode":
            kv_token_capacity = min(kv_token_capacity, q_token_capacity)
        prefix = f"glm5_fp8_prefill_{model.att_state_role}"
        gathered_kv = cls.get_gpu_workspace_buffer(
            prefix + "_kv", regions * kv_token_capacity * 512, torch.bfloat16
        ).view(regions, kv_token_capacity, 1, 512)
        chunk_topk_indices = cls.get_gpu_workspace_buffer(
            prefix + "_topk", regions * q_token_capacity * topk_size, torch.int32
        ).view(regions, q_token_capacity, topk_size)
        chunk_cache_seqlens = cls.get_gpu_workspace_buffer(
            prefix + "_seqlens", regions * q_token_capacity, torch.int32
        ).view(regions, q_token_capacity)
        cu_seqlens_q = cls.get_gpu_workspace_buffer(
            prefix + "_cu_q", regions * (q_token_capacity + 1), torch.int32
        ).view(regions, q_token_capacity + 1)
        cu_seqlens_q.copy_(torch.arange(q_token_capacity + 1, dtype=torch.int32, device=cu_seqlens_q.device))
        return [
            {
                "gathered_kv": gathered_kv[index],
                "chunk_topk_indices": chunk_topk_indices[index],
                "chunk_cache_seqlens": chunk_cache_seqlens[index],
                "cu_seqlens_q": cu_seqlens_q[index],
            }
            for index in range(regions)
        ]

    def get_prefill_workspace(self, infer_state, topk_indices):
        buffers = self._prefill_workspaces[infer_state.microbatch_index]
        q_token_num, topk_size = topk_indices.shape
        assert q_token_num <= buffers["chunk_cache_seqlens"].numel()
        assert topk_size <= buffers["chunk_topk_indices"].shape[1]
        chunk_topk_indices = buffers["chunk_topk_indices"].view(-1)
        return {
            "gathered_kv": buffers["gathered_kv"],
            "chunk_topk_indices": chunk_topk_indices[: q_token_num * topk_size].view(q_token_num, topk_size),
            "chunk_cache_seqlens": buffers["chunk_cache_seqlens"][:q_token_num],
            "cu_seqlens_q": buffers["cu_seqlens_q"][: q_token_num + 1],
        }

    def create_att_prefill_state(self, infer_state):
        return Fp8Glm5NextSparsePrefillState(backend=self, _infer_state_weak_ref=weakref.ref(infer_state))

    def create_att_decode_state(self, infer_state):
        config = self.model.config
        # 2048 pooled entries plus at most three kpool remainder entries fit the 2112 rounded direct window.
        bound = 2051 if config["index_topk"] == 2048 and config["index_kpool"] == 4 else None
        return Fp8Glm5NextSparseDecodeState(
            backend=self, _infer_state_weak_ref=weakref.ref(infer_state), decode_topk_bound=bound
        )


@dataclasses.dataclass
class Fp8Glm5NextSparsePrefillState(Glm5NextPackedPrefillState):
    def init_state(self):
        super().init_state()
        if self.infer_state.max_kv_seq_len is not None:
            self._plan_packed_prefill()

    def _gather_chunk(self, packed, current, output, start, count):
        from lightllm.models.glm5_next.triton_kernel.fp8_prefill import _gather_prefill_kv_kernel

        infer = self.infer_state
        table = infer.req_manager.req_to_token_indexs
        batch = infer.b_req_idx.numel()
        _gather_prefill_kv_kernel[(count // 2 + batch,)](
            packed,
            current,
            output,
            table,
            infer.b_req_idx,
            infer.b1_cu_kv_seq_len,
            infer.b1_cu_q_seq_len,
            start,
            count,
            packed.stride(0),
            current.stride(0),
            current.stride(2),
            req_to_token_indexs_stride_b=table.stride(0),
            req_to_token_indexs_stride_s=table.stride(1),
            batch_size=batch,
            BLOCK_ROWS=2,
            num_warps=2,
        )
        return output[:count]

    def prefill_values(self, packed, current):
        infer = self.infer_state
        if not infer.max_cache_len:
            return current if current.stride(-1) == 1 else current.contiguous()
        output = self.backend._prefill_workspaces[infer.microbatch_index]["gathered_kv"]
        return self._gather_chunk(packed, current, output, 0, infer.total_token_num)

    @torch.no_grad()
    def _nsa_prefill_att(self, q, packed_kv, att_control):
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
        from lightllm.models.glm5_next.triton_kernel.fp8_prefill import (
            _compact_topk_indices_kernel,
            _merge_att_output_kernel,
        )

        nsa_prefill_dict = att_control.nsa_prefill_dict
        if self.topk_kv_starts is not None:
            return self._packed_prefill(q, packed_kv, nsa_prefill_dict)
        infer_state = self.infer_state
        q_token_num, q_head_num, _ = q.shape
        prefill_cache_kv = nsa_prefill_dict["prefill_cache_kv"]
        topk_indices = nsa_prefill_dict["topk_indices"]
        softmax_scale = nsa_prefill_dict["softmax_scale"]
        total_token_num = infer_state.total_token_num
        workspace = self.backend.get_prefill_workspace(infer_state, topk_indices)
        gathered_kv = workspace["gathered_kv"]
        gather_chunk_size = min(gathered_kv.shape[0], total_token_num)
        chunk_topk_indices = workspace["chunk_topk_indices"]
        chunk_cache_seqlens = workspace["chunk_cache_seqlens"]
        cu_seqlens_q = workspace["cu_seqlens_q"]
        has_history = total_token_num > q_token_num
        if not has_history and prefill_cache_kv.stride(-1) != 1:
            prefill_cache_kv = prefill_cache_kv.contiguous()
        output = softmax_lse = None
        for chunk_start in range(0, total_token_num, gather_chunk_size):
            chunk_token_num = min(gather_chunk_size, total_token_num - chunk_start)
            if has_history:
                chunk_kv = self._gather_chunk(
                    packed_kv, prefill_cache_kv, gathered_kv, chunk_start, chunk_token_num
                ).view(-1, 1, 1, 512)
            else:
                # Current BF16 KV already has the complete request layout.
                chunk_kv = prefill_cache_kv[chunk_start : chunk_start + chunk_token_num].view(-1, 1, 1, 512)
            _compact_topk_indices_kernel[(q_token_num,)](
                topk_indices,
                self.q_kv_start_loc,
                chunk_topk_indices,
                chunk_cache_seqlens,
                chunk_start,
                chunk_start + chunk_token_num,
                topk_indices.stride(0),
                topk_indices.stride(1),
                TOPK=topk_indices.shape[1],
                BLOCK=triton.next_power_of_2(topk_indices.shape[1]),
            )
            chunk_output, chunk_softmax_lse, *_ = flash_attn_with_kvcache(
                # only_qv ignores Q/K; these views avoid allocating placeholder tensors.
                q=q[..., :64],
                k_cache=chunk_kv[..., :64],
                qv=q,
                v_cache=chunk_kv,
                page_table=chunk_topk_indices,
                cache_seqlens=chunk_cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=1,
                softmax_scale=softmax_scale,
                causal=False,
                only_qv=True,
                num_splits=1,
                return_softmax_lse=True,
            )
            if chunk_start == 0:
                output, softmax_lse = chunk_output, chunk_softmax_lse
            else:
                # Keep the online reduction in FP32 across all remaining chunks.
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
        return output.to(q.dtype)


@dataclasses.dataclass
class Fp8Glm5NextSparseDecodeState(Glm5NextSparseDecodeState):
    decode_topk_bound: int = None
    flashmla_sched_meta: object = None

    def init_state(self):
        import flash_mla

        self.q_kv_seq_len = self.infer_state.b_seq_len
        self.q_req_idx = self.infer_state.b_req_idx
        self.flashmla_sched_meta, _ = flash_mla.get_mla_metadata()

    def _nsa_decode_att(self, q, packed_kv, att_control):
        import flash_mla

        from lightllm.models.glm5_next.triton_kernel import fp8_sparse_decode
        from lightllm.models.glm5_next.triton_kernel.pad_query_heads import pad_query_heads

        nsa_decode_dict = att_control.nsa_decode_dict
        topk_mem_indices = nsa_decode_dict["topk_mem_indices"]
        if topk_mem_indices.ndim == 2:
            topk_mem_indices = topk_mem_indices.unsqueeze(1)
        assert topk_mem_indices.shape[1] == 1, "FlashMLA sparse decode path currently expects seq_len_q == 1"

        q_nope, _ = q
        num_heads = q_nope.shape[1]
        if fp8_sparse_decode.can_use_fp8_sparse_direct_decode(
            q_nope,
            packed_kv,
            topk_mem_indices,
            nsa_decode_dict["kv_lora_rank"],
            self.decode_topk_bound,
            is_cuda_graph_capture=self.infer_state.graph_mode is GraphMode.CAPTURE,
        ):
            return fp8_sparse_decode.fp8_sparse_direct_decode(
                q_nope, packed_kv, topk_mem_indices, nsa_decode_dict["softmax_scale"]
            )
        padded_q = pad_query_heads(q_nope, is_cuda_graph_capture=self.infer_state.graph_mode is GraphMode.CAPTURE)
        kv_cache = torch.as_strided(
            packed_kv,
            size=(packed_kv.shape[0], 1, 1, packed_kv.shape[-1]),
            stride=(packed_kv.stride(0), packed_kv.shape[-1], packed_kv.shape[-1], packed_kv.stride(-1)),
        )
        output, _ = flash_mla.flash_mla_with_kvcache(
            q=padded_q,
            k_cache=kv_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=nsa_decode_dict["kv_lora_rank"],
            tile_scheduler_metadata=self.flashmla_sched_meta,
            softmax_scale=nsa_decode_dict["softmax_scale"],
            causal=False,
            is_fp8_kvcache=True,
            indices=topk_mem_indices,
        )
        return output[:, 0, :num_heads, :]
