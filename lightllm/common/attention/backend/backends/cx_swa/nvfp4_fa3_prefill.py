"""Hopper FA3 NVFP4 CxSWA prefill。在有界临时区反量化选中页并原地应用 attention sink。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, PrefillAttentionBackend
from . import CxSWAAttInputs, NVFP4CxSWAAttConfig
from .utils import (
    build_nvfp4_cx_swa_workspace,
    check_nvfp4_cx_swa_config,
    check_nvfp4_cx_swa_runtime,
    packed_sparse_attention,
    require_nvfp4_cx_swa_device,
    run_nvfp4_fa3,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NVFP4CxSWAPrefillMetadata:
    """NVFP4 CxSWA prefill 步级元数据，同配置各层共用。"""

    # 全量读取压缩历史时共享每行有效 KV 总长度。纯 SWA 直接使用滑窗长度，TopK 逐层压紧。
    shared_lengths: Optional[torch.Tensor]


class NVFP4CxSWAPrefillBackend(PrefillAttentionBackend[NVFP4CxSWAAttConfig, NVFP4CxSWAPrefillMetadata, CxSWAAttInputs]):
    """直接继承 PrefillAttentionBackend 的 Hopper FA3 NVFP4 CxSWA prefill 实现。"""

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: NVFP4CxSWAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        require_nvfp4_cx_swa_device()
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.staged_bytes = att_config.staged_bytes
        self.capacity = self.staged_bytes // (att_config.v_head_dim * torch.bfloat16.itemsize)
        self.workspace: Optional[dict[str, torch.Tensor]] = None
        # 逐行回退时按 128 槽滑窗预留长度，实际行数仍受压缩历史宽度限制。
        self.query_tile = max(1, self.capacity // 128)
        device = torch.cuda.current_device()
        # 共享路径用同一序列作为 cu_seqlens_q，末尾多一个结束位置。
        self.pages = torch.arange(self.capacity + 1, dtype=torch.int32, device=device)
        self.cu_q = self.pages[: self.query_tile + 1]

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    # --- 功能函数 ---
    def get_scratch_buffer_bytes(self) -> int:
        return self.staged_bytes + (self.capacity + self.query_tile) * torch.int32.itemsize

    def create_att_metadata(self, infer_state: InferStateInfo) -> NVFP4CxSWAPrefillMetadata:
        # 共享 scratch 归 manager 在单流上统一复用；全量读取时只额外保存步级合并长度。
        if self.workspace is None:
            packed = infer_state.attention_backend_manager.scratch_tensor(nbytes=self.get_scratch_buffer_bytes())
            self.workspace = build_nvfp4_cx_swa_workspace(
                scratch_buffer=packed,
                staged_bytes=self.staged_bytes,
                capacity=self.capacity,
                kv_dim=self.att_config.v_head_dim,
                pages=self.pages,
                cu_q=self.cu_q,
            )
        config = self.att_config
        shared_lengths = (
            infer_state.get_cx_swa_shared_lengths(config.compress_ratio)
            if config.use_shared_compressed_indices
            else None
        )
        return NVFP4CxSWAPrefillMetadata(shared_lengths=shared_lengths)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NVFP4CxSWAPrefillMetadata,
        att_inputs: CxSWAAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ) -> torch.Tensor:
        config = self.att_config
        assert att_inputs.q.shape[1] == config.num_heads, "q does not match the att_config"
        assert (att_inputs.compressed_cache is not None) == config.has_compressed_cache
        assert (att_inputs.sink_logits is not None) == config.has_sinks
        first = att_inputs.swa_cache
        extra = att_inputs.compressed_cache
        width = att_inputs.swa_indices.shape[-1]
        shared_lengths = att_inputs.swa_lengths if extra is None else att_metadata.shared_lengths
        if extra is not None:
            width += att_inputs.compressed_indices.shape[-1]
        # 小批次一次就能完成时，避免额外的去重和页表构建。
        fallback_rows = min(self.query_tile, self.capacity // width)
        if att_inputs.q.shape[0] > fallback_rows and self._try_shared_prefill(
            infer_state=infer_state,
            inputs=att_inputs,
            width=width,
            fallback_rows=fallback_rows,
            shared_lengths=shared_lengths,
            out=out,
        ):
            return out
        return packed_sparse_attention(
            q=att_inputs.q,
            first=first.flatten(1),
            extra=extra.flatten(1) if extra is not None else None,
            indices=att_inputs.swa_indices,
            lengths=att_inputs.swa_lengths,
            extra_indices=att_inputs.compressed_indices,
            extra_lengths=att_inputs.compressed_lengths,
            first_page=first.shape[1],
            extra_page=extra.shape[1] if extra is not None else 1,
            rope_dim=config.rope_dim,
            scale=config.softmax_scale,
            sink=att_inputs.sink_logits,
            workspace=self.workspace,
            shared_lengths=shared_lengths,
            out=out,
        )

    def _try_shared_prefill(
        self,
        infer_state: InferStateInfo,
        inputs: CxSWAAttInputs,
        width: int,
        fallback_rows: int,
        shared_lengths: torch.Tensor | None,
        out: torch.Tensor,
    ) -> bool:
        """按页共享反量化结果。KV 放不下时回退，只有页表过大时分块复用同一份 KV。"""
        from lightllm.common.attention.backend.kernels.mla.packed_sparse import compact_indices, stage_shared_pages

        rows = inputs.q.shape[0]
        first, extra = inputs.swa_cache, inputs.compressed_cache
        first_pages, first_page = first.shape[:2]
        extra_pages, extra_page = extra.shape[:2] if extra is not None else (0, 1)
        first_slots = first_pages * first_page
        extra_slots = extra_pages * extra_page
        # V4 每个请求的连续滑窗只覆盖新 token 和一个左前缀，预留首尾两端的页对齐。
        # 压缩历史按请求从整页开始，total_token_num 包含缓存前缀及 HOLD 请求。
        batch = infer_state.batch_size
        if batch is not None and infer_state.total_token_num is not None:
            window = inputs.swa_indices.shape[-1]
            limit = rows + batch * (window - 1 + 2 * (first_page - 1))
            first_slots = min(first_slots, limit // first_page * first_page)
            if extra is not None:
                entries = infer_state.total_token_num // self.att_config.compress_ratio
                extra_slots = min(extra_slots, (entries // extra_page + batch) * extra_page)

        # 以下区间都取自同一块 scratch。去重标记和物理页列表用完后原地复用为 FA3 页表。
        slots = first_slots + extra_slots
        if slots >= self.capacity:
            return False
        kv = self.workspace["kv"]
        staged = kv[:slots]
        temporary = kv[slots:].view(torch.int32).view(-1)
        offsets_size = first_pages + extra_pages
        scratch = temporary[offsets_size:]
        mapping_size = 1 + max(first_pages + first_slots // first_page, extra_pages + extra_slots // extra_page)
        tile = min(rows, self.capacity, scratch.numel() // width)
        if scratch.numel() < mapping_size or tile <= fallback_rows:
            return False

        first_offsets = temporary[:first_pages]
        indices = inputs.swa_indices.view(rows, -1)
        stage_shared_pages(
            source=first,
            indices=indices,
            lengths=inputs.swa_lengths,
            staged=staged[:first_slots],
            offsets=first_offsets,
            scratch=scratch,
            base=0,
            rope_dim=self.att_config.rope_dim,
        )
        extra_offsets = extra_indices = None
        if extra is not None:
            extra_offsets = temporary[first_pages:offsets_size]
            extra_indices = inputs.compressed_indices.view(rows, -1)
            stage_shared_pages(
                source=extra,
                indices=extra_indices,
                lengths=inputs.compressed_lengths,
                staged=staged[first_slots:],
                offsets=extra_offsets,
                scratch=scratch,
                base=first_slots,
                rope_dim=self.att_config.rope_dim,
            )

        # 短行未写入的尾部只能引用合法槽，避免 FA3 预取时把旧 scratch 内容当作地址。
        table = scratch[: tile * width].view(tile, width).zero_()
        for begin in range(0, rows, tile):
            count = min(tile, rows - begin)
            counts = (
                self.workspace["selected"][:count] if shared_lengths is None else shared_lengths[begin : begin + count]
            )
            compact_indices(
                indices=indices,
                extra_indices=extra_indices,
                lengths=inputs.swa_lengths,
                extra_lengths=inputs.compressed_lengths,
                selected=table[:count],
                counts=counts,
                contiguous_prefix=shared_lengths is not None,
                begin=begin,
                first_tokens=first_pages * first_page,
                extra_tokens=extra_pages * extra_page,
                first_offsets=first_offsets,
                extra_offsets=extra_offsets,
                first_page=first_page,
                extra_page=extra_page,
            )
            run_nvfp4_fa3(
                q=inputs.q[begin : begin + count],
                staged=staged,
                page_table=table[:count],
                counts=counts,
                cu_q=self.pages[: count + 1],
                scale=self.att_config.softmax_scale,
                sink=inputs.sink_logits,
                out=out[begin : begin + count],
            )
        return True

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls,
        role: str,
        att_config: NVFP4CxSWAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        check_nvfp4_cx_swa_config(att_config=att_config, build_info=build_info)

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls,
        role: str,
        att_config: NVFP4CxSWAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        backend = cls(role=role, microbatch_index=0, att_config=att_config, build_info=build_info)
        check_nvfp4_cx_swa_runtime(backend=backend)
