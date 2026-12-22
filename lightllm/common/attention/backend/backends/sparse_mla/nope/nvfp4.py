"""GLM NoPE attention with a packed NVFP4 latent and K-pool indexing."""

from dataclasses import dataclass
from typing import TYPE_CHECKING
from enum import Enum, auto

from collections.abc import Callable

import torch
import triton

from lightllm.common.attention.backend.backend import DecodeAttentionBackend, PrefillAttentionBackend
from lightllm.common.attention.backend.backend import AttentionBuildInfo
from . import NopeSparseMLAAttConfig, NopeSparseMLAPrefillAttInputs, NopeSparseMLADecodeAttInputs
from lightllm.common.attention.backend.kernels.sparse_mla.nvfp4_prefill import current_chunk_indices, prefill_slots
from .flashmla_prefill import NopeFlashMLASparsePrefillMetadata
from .nvfp4_prefill import flashmla_prefill, nvfp4_sparse_prefill
from .nvfp4_selected import (
    nvfp4_selected_attention,
    prepare_selected_metadata,
    query_tile_size,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
from .utils import PrefillQueryRows, build_prefill_query_rows


def selection_width(config: NopeSparseMLAAttConfig):
    return triton.cdiv(config.topk + config.kpool - 1, 128) * 128


class _PrefillMode(Enum):
    CURRENT = auto()
    RAGGED = auto()
    SELECTED = auto()


def prefill_mode(rows: int, tokens: int, width: int):
    if tokens == rows:
        return _PrefillMode.CURRENT
    # Only gather the whole history if it fits the bound and costs no more
    # decoded rows than gathering the selected entries for every query.
    if tokens > min(2 * 1024 * 1024, rows * width):
        return _PrefillMode.SELECTED
    return _PrefillMode.RAGGED


@dataclass(frozen=True)
class NVFP4SelectedMetadata:
    # 各查询选中的完整池和尾部 token 总数。
    lengths: torch.Tensor
    # 本步各块的 FA3 调度信息，图回放前整体更新。
    scheduler: torch.Tensor
    # 每个调度块在 scheduler 中的偏移及长度。
    offsets: tuple


@dataclass(frozen=True)
class NVFP4SparsePrefillMetadata:
    # 由本步总历史和查询数量选择的预填充路径。
    mode: _PrefillMode
    # 每行可见长度、请求编号与逻辑起点。
    query_rows: PrefillQueryRows
    # 连续预填充使用的历史物理槽与取反的当前行号。
    ragged_slots: torch.Tensor | None
    # 分块暂存的索引、有效长度和查询偏移，各层串行复用。
    staging_metadata: dict[str, torch.Tensor]
    # 仅选中条目模式使用的每行有效前缀长度。
    selected: NVFP4SelectedMetadata | None


class NVFP4NopeBackend:
    def __init__(
        self, role: str, microbatch_index: int, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ):
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise NotImplementedError("GLM NVFP4 requires Hopper FA3")

        self.width = selection_width(config=att_config)
        self.staged = None

    @property
    def requires_cpu_cache_sync(self) -> bool:
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    def bind_staging_buffer(self, infer_state: "InferStateInfo"):
        # Scratch belongs to the manager, shared serially across layers and microbatches.
        # Only the per-step scheduling tensors participate in graph metadata updates.
        if self.staged is None:
            scratch = infer_state.attention_backend_manager.scratch_tensor(self.get_scratch_buffer_bytes())
            self.staged = scratch.view(torch.bfloat16).view(-1, 1, 512)

    def plan_selected(self, visible: torch.Tensor) -> NVFP4SelectedMetadata:
        pool = self.att_config.kpool
        lengths = ((visible // pool * pool).clamp_max(self.att_config.topk) + visible % pool).int()
        scheduler, offsets = prepare_selected_metadata(
            lengths=lengths, heads=self.att_config.num_heads, width=self.width, cu_q=self.cu_q
        )
        return NVFP4SelectedMetadata(lengths=lengths, scheduler=scheduler, offsets=offsets)

    @classmethod
    def check_att_config_supported(cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo):
        if att_config.kv_cache_format != "nvfp4_block16":
            raise NotImplementedError("this sparse MLA backend requires NVFP4 KV")
        if att_config.dtype != torch.bfloat16 or att_config.kv_lora_rank != 512:
            raise NotImplementedError("GLM NVFP4 requires BF16 and a 512-dimensional latent")
        if att_config.topk is None or att_config.kpool != 4 or att_config.topk % 4:
            raise NotImplementedError("GLM NVFP4 requires four-token pools and a top-k divisible by four")

    @classmethod
    def check_runtime_available(cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo):
        from sgl_kernel.flash_attn import is_fa3_supported

        if torch.cuda.get_device_capability() != (9, 0) or not is_fa3_supported():
            raise NotImplementedError("GLM NVFP4 requires Hopper FA3")

        # Exercise the actual scheduler and only_qv API before registering the backend.
        width = selection_width(config=att_config)
        q = torch.zeros((1, att_config.num_heads, 512), dtype=att_config.dtype, device="cuda")
        packed = torch.full((1, 1, 288), 0x22, dtype=torch.uint8, device="cuda")
        packed[..., 256:] = 0x30  # +1 in E2M1 times an E4M3 scale of 0.5.
        lengths = torch.ones(1, dtype=torch.int32, device="cuda")
        cu_q = torch.arange(2, dtype=torch.int32, device="cuda")
        pages = torch.arange(width, dtype=torch.int32, device="cuda").view(1, width)
        plan, offsets = prepare_selected_metadata(lengths=lengths, heads=att_config.num_heads, width=width, cu_q=cu_q)
        out = nvfp4_selected_attention(
            q=q,
            packed_kv=packed,
            indices=torch.zeros_like(pages),
            softmax_scale=att_config.softmax_scale,
            staging_buffer=torch.empty((width, 1, 512), device="cuda", dtype=q.dtype),
            cache_lengths=lengths,
            cu_q=cu_q,
            page_table=pages,
            scheduler_metadata=plan,
            scheduler_offsets=offsets,
            out=torch.empty_like(q),
        )
        if not torch.allclose(out, torch.full_like(out, 0.5), atol=0.004, rtol=0):
            raise RuntimeError("GLM NVFP4 FA3 runtime check returned invalid values")


class NVFP4NopePrefillBackend(NVFP4NopeBackend, PrefillAttentionBackend):
    def __init__(
        self, role: str, microbatch_index: int, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ):
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
        tile = query_tile_size(rows=build_info.max_seq_len)
        self.staged_tokens = min(2 * 1024 * 1024, max(tile * self.width, build_info.max_seq_len))
        self.pages = torch.arange(tile * self.width, dtype=torch.int32, device="cuda").view(tile, self.width)
        self.cu_q = torch.arange(tile + 1, dtype=torch.int32, device="cuda")

    @classmethod
    def check_runtime_available(cls, role: str, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo):
        super().check_runtime_available(role=role, att_config=att_config, build_info=build_info)
        q = torch.ones((1, att_config.num_heads, 512), device="cuda", dtype=att_config.dtype)
        ids = torch.zeros((1, selection_width(config=att_config)), device="cuda", dtype=torch.int32)
        result = flashmla_prefill(
            q=q,
            staged=q[:, :1].contiguous(),
            indices=ids,
            softmax_scale=att_config.softmax_scale,
            out=torch.empty_like(q),
            alloc_func=torch.empty,
        )
        if not torch.allclose(result, q, atol=0.008, rtol=0):
            raise RuntimeError("GLM NVFP4 FlashMLA runtime check returned invalid values")

    def get_scratch_buffer_bytes(self):
        return self.staged_tokens * 512 * torch.bfloat16.itemsize

    def create_att_metadata(self, infer_state: "InferStateInfo"):
        rows = build_prefill_query_rows(infer_state=infer_state)
        if getattr(infer_state, "prefill_kv_only", False):
            # The MTP cache-only layer runs the indexer without calling attention.
            return NopeFlashMLASparsePrefillMetadata(query_rows=rows)
        count = rows.q_req_idx.numel()
        mode = prefill_mode(rows=count, tokens=infer_state.total_token_num, width=self.width)
        if mode is not _PrefillMode.CURRENT:
            self.bind_staging_buffer(infer_state=infer_state)
        ragged_slots = None
        staging_metadata = {}
        if mode is _PrefillMode.RAGGED:
            ragged_slots = prefill_slots(
                req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
                b_req_idx=infer_state.b_req_idx,
                b1_cu_kv_seq_len=infer_state.b1_cu_kv_seq_len,
                total_tokens=infer_state.total_token_num,
                q_bounds=infer_state.b1_cu_q_seq_len,
            )
            device = rows.q_req_idx.device
            staging_metadata = dict(
                gathered_kv=self.staged,
                chunk_topk_indices=torch.empty((count, self.width), dtype=torch.int32, device=device),
            )
            if infer_state.total_token_num > self.staged_tokens:
                staging_metadata["chunk_cache_seqlens"] = torch.empty(count, dtype=torch.int32, device=device)
                staging_metadata["cu_seqlens_q"] = torch.arange(count + 1, dtype=torch.int32, device=device)
        selected = self.plan_selected(visible=rows.q_kv_seq_len) if mode is _PrefillMode.SELECTED else None
        return NVFP4SparsePrefillMetadata(
            mode=mode,
            query_rows=rows,
            ragged_slots=ragged_slots,
            staging_metadata=staging_metadata,
            selected=selected,
        )

    def forward(
        self,
        infer_state: "InferStateInfo",
        att_metadata: NVFP4SparsePrefillMetadata,
        att_inputs: NopeSparseMLAPrefillAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ):
        q, kv = att_inputs.q, att_inputs.kv_cache
        if not q.shape[0]:
            return out
        current = att_inputs.current_kv
        if att_metadata.mode is _PrefillMode.CURRENT:
            # A single request starts at row zero. Graph padding adds a separate request.
            indices = att_inputs.topk_token_positions
            if infer_state.b_req_idx.numel() != 1:
                indices = current_chunk_indices(
                    relative=indices,
                    starts=att_metadata.query_rows.q_kv_start_loc,
                    tokens=current.shape[0],
                    alloc_func=alloc_func,
                )
            return flashmla_prefill(
                q=q,
                staged=current,
                indices=indices,
                softmax_scale=self.att_config.softmax_scale,
                out=out,
                alloc_func=alloc_func,
            )
        if att_metadata.mode is _PrefillMode.SELECTED:
            return nvfp4_selected_attention(
                q=q,
                packed_kv=kv,
                indices=att_inputs.topk_token_positions,
                softmax_scale=self.att_config.softmax_scale,
                current_kv=current,
                query_rows=att_metadata.query_rows,
                table=infer_state.req_manager.req_to_token_indexs,
                cache_lengths=att_metadata.selected.lengths,
                scheduler_metadata=att_metadata.selected.scheduler,
                scheduler_offsets=att_metadata.selected.offsets,
                page_table=self.pages,
                cu_q=self.cu_q,
                staging_buffer=self.staged,
                out=out,
            )
        return nvfp4_sparse_prefill(
            q=q,
            packed_kv=kv,
            ragged=att_metadata.ragged_slots,
            starts=att_metadata.query_rows.q_kv_start_loc,
            topk_indices=att_inputs.topk_token_positions,
            softmax_scale=self.att_config.softmax_scale,
            current_kv=current,
            workspace=att_metadata.staging_metadata,
            out=out,
            alloc_func=alloc_func,
        )


class NVFP4NopeDecodeBackend(NVFP4NopeBackend, DecodeAttentionBackend):
    def __init__(
        self, role: str, microbatch_index: int, att_config: NopeSparseMLAAttConfig, build_info: AttentionBuildInfo
    ):
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
        tile = query_tile_size(rows=build_info.max_decode_rows)
        self.staged_tokens = tile * self.width
        self.pages = torch.arange(self.staged_tokens, dtype=torch.int32, device="cuda").view(tile, self.width)
        self.cu_q = torch.arange(tile + 1, dtype=torch.int32, device="cuda")

    def get_scratch_buffer_bytes(self):
        return self.staged_tokens * 512 * torch.bfloat16.itemsize

    def create_att_metadata(self, infer_state: "InferStateInfo"):
        # The indexer fills the prefix with whole selected pools and the current partial pool.
        self.bind_staging_buffer(infer_state=infer_state)
        return self.plan_selected(visible=infer_state.b_seq_len)

    def forward(
        self,
        infer_state: "InferStateInfo",
        att_metadata: NVFP4SelectedMetadata,
        att_inputs: NopeSparseMLADecodeAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ):
        return nvfp4_selected_attention(
            q=att_inputs.q_nope,
            packed_kv=att_inputs.kv_cache,
            indices=att_inputs.topk_cache_indices,
            softmax_scale=self.att_config.softmax_scale,
            cache_lengths=att_metadata.lengths,
            scheduler_metadata=att_metadata.scheduler,
            scheduler_offsets=att_metadata.offsets,
            page_table=self.pages,
            cu_q=self.cu_q,
            staging_buffer=self.staged,
            out=out,
        )
