"""GLM NoPE attention with a packed NVFP4 latent and K-pool indexing."""

from dataclasses import dataclass, field

import torch
import triton

from lightllm.common.attention.backend.backend import DecodeAttentionBackend, PrefillAttentionBackend
from ...mla.nvfp4 import current_slot_rows
from .flashmla_prefill import NopeFlashMLASparsePrefillBackend
from .utils import PrefillQueryRows, build_prefill_query_rows


@dataclass(frozen=True)
class NVFP4SparsePrefillMetadata:
    query_rows: PrefillQueryRows
    ragged_slots: torch.Tensor | None
    staging_metadata: dict[str, torch.Tensor]
    current_rows: dict[int, torch.Tensor] = field(default_factory=dict)


class _NVFP4NopeBackend:
    def __init__(self, role, microbatch_index, att_config, build_info):
        super().__init__(role, microbatch_index, att_config, build_info)
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise NotImplementedError("GLM NVFP4 requires Hopper FA3")

    @classmethod
    def check_att_config_supported(cls, role, att_config, build_info):
        if att_config.kv_cache_format != "nvfp4_block16":
            raise NotImplementedError("this sparse MLA backend requires NVFP4 KV")
        if att_config.dtype != torch.bfloat16 or att_config.kv_lora_rank != 512:
            raise NotImplementedError("GLM NVFP4 requires BF16 and a 512-dimensional latent")
        if att_config.topk is None or att_config.kpool != 4 or att_config.topk % 4:
            raise NotImplementedError("GLM NVFP4 requires four-token pools and a top-k divisible by four")

    @classmethod
    def check_runtime_available(cls, role, att_config, build_info):
        from sgl_kernel.flash_attn import is_fa3_supported

        if torch.cuda.get_device_capability() != (9, 0) or not is_fa3_supported():
            raise NotImplementedError("GLM NVFP4 requires Hopper FA3")

    @property
    def width(self):
        return triton.cdiv(self.att_config.topk + self.att_config.kpool - 1, 128) * 128


class NVFP4NopePrefillBackend(_NVFP4NopeBackend, PrefillAttentionBackend):
    def __init__(self, role, microbatch_index, att_config, build_info):
        super().__init__(role, microbatch_index, att_config, build_info)
        from .nvfp4_attention import MAX_STAGED_TOKENS

        self.staged_tokens = min(MAX_STAGED_TOKENS, max(32 * self.width, build_info.max_seq_len))

    @classmethod
    def check_runtime_available(cls, role, att_config, build_info):
        super().check_runtime_available(role, att_config, build_info)
        NopeFlashMLASparsePrefillBackend.check_runtime_available(role, att_config, build_info)

    def get_scratch_buffer_bytes(self):
        return self.staged_tokens * 512 * torch.bfloat16.itemsize

    def create_att_metadata(self, infer_state):
        from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import prefill_slots
        from .nvfp4_attention import prefill_uses_selected

        rows = build_prefill_query_rows(infer_state)
        ragged_slots = None
        staging_metadata = {}
        if infer_state.total_token_num > rows.q_req_idx.numel() and not prefill_uses_selected(
            rows.q_req_idx.numel(), infer_state.total_token_num, self.width
        ):
            ragged_slots = prefill_slots(
                infer_state.req_manager.req_to_token_indexs,
                infer_state.b_req_idx,
                infer_state.b1_cu_kv_seq_len,
                infer_state.total_token_num,
                q_bounds=infer_state.b1_cu_q_seq_len,
            )
            count = rows.q_req_idx.numel()
            device = rows.q_req_idx.device
            staging_metadata = dict(
                chunk_topk_indices=torch.empty((count, self.width), dtype=torch.int32, device=device),
                chunk_cache_seqlens=torch.empty(count, dtype=torch.int32, device=device),
                cu_seqlens_q=torch.arange(count + 1, dtype=torch.int32, device=device),
            )
        return NVFP4SparsePrefillMetadata(rows, ragged_slots, staging_metadata)

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        from dataclasses import replace
        from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import current_chunk_indices
        from .nvfp4_attention import nvfp4_cached_prefill

        q, kv = att_inputs.q, att_inputs.kv_cache
        if not q.shape[0]:
            return out
        current = att_inputs.current_kv
        if infer_state.total_token_num == q.shape[0]:
            indices = current_chunk_indices(
                att_inputs.topk_token_positions, att_metadata.query_rows.q_kv_start_loc, current.shape[0]
            )
            return NopeFlashMLASparsePrefillBackend.forward(
                self,
                infer_state,
                att_metadata,
                replace(att_inputs, kv_cache=current, topk_cache_indices=indices),
                out,
                alloc_func,
            )
        staged = infer_state.attention_backend_manager.scratch_tensor(self.get_scratch_buffer_bytes())
        staged = staged.view(torch.bfloat16).view(-1, 1, 512)
        current_rows = None
        if att_metadata.ragged_slots is None:
            current_rows = current_slot_rows(kv, infer_state.mem_index, att_metadata.current_rows)
        return nvfp4_cached_prefill(
            q,
            kv,
            att_metadata.ragged_slots,
            att_metadata.query_rows.q_kv_start_loc,
            att_inputs.topk_token_positions,
            att_inputs.topk_cache_indices,
            self.att_config.softmax_scale,
            current,
            current_rows,
            workspace=dict(gathered_kv=staged, **att_metadata.staging_metadata),
            out=out,
        )

    _bf16_prefill_out_kernel = staticmethod(NopeFlashMLASparsePrefillBackend._bf16_prefill_out_kernel)


@dataclass(frozen=True)
class NVFP4SparseDecodeMetadata:
    lengths: torch.Tensor
    scheduler: torch.Tensor
    offsets: tuple


class NVFP4NopeDecodeBackend(_NVFP4NopeBackend, DecodeAttentionBackend):
    def __init__(self, role, microbatch_index, att_config, build_info):
        super().__init__(role, microbatch_index, att_config, build_info)
        from .nvfp4_attention import _query_tile_size

        tile = _query_tile_size(build_info.max_decode_rows)
        self.staged_tokens = tile * self.width
        self.pages = torch.arange(self.staged_tokens, dtype=torch.int32, device="cuda").view(tile, self.width)
        self.cu_q = torch.arange(tile + 1, dtype=torch.int32, device="cuda")

    def get_scratch_buffer_bytes(self):
        return self.staged_tokens * 512 * torch.bfloat16.itemsize

    def create_att_metadata(self, infer_state):
        from .nvfp4_attention import prepare_selected_metadata

        # The indexer fills the prefix with whole selected pools and the current partial pool.
        visible = infer_state.b_seq_len
        pool = self.att_config.kpool
        lengths = ((visible // pool * pool).clamp_max(self.att_config.topk) + visible % pool).int()
        scheduler, offsets = prepare_selected_metadata(lengths, self.att_config.num_heads, self.width, self.cu_q)
        return NVFP4SparseDecodeMetadata(lengths, scheduler, offsets)

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        from .nvfp4_attention import nvfp4_selected_attention

        staged = infer_state.attention_backend_manager.scratch_tensor(self.get_scratch_buffer_bytes())
        return nvfp4_selected_attention(
            att_inputs.q_nope,
            att_inputs.kv_cache,
            att_inputs.topk_cache_indices,
            self.att_config.softmax_scale,
            cache_lengths=att_metadata.lengths,
            scheduler_metadata=att_metadata.scheduler,
            scheduler_offsets=att_metadata.offsets,
            page_table=self.pages,
            cu_q=self.cu_q,
            staging_buffer=staged.view(torch.bfloat16).view(-1, 1, 512),
            out=out,
        )
