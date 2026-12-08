"""FA3 GQA decode。KV cache 按模型 dtype 存。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
import triton

from lightllm.common.attention.backend import AttentionBuildInfo, DecodeAttentionBackend
from ..utils import dynamic_fa3_decode_rows, fixed_fa3_decode_rows, single_fa3_decode_rows
from . import GQAAttConfig, GQAAttInputs
from .utils import check_fa3_gqa_config, check_fa3_gqa_inputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FA3DecodeMetadata:
    """Decode 的页表。一个 attention 请求占一行。"""

    # 每个 attention 请求的物理页号。
    page_table: torch.Tensor
    # 每个 attention 请求已经写入的 kv 长度，形状 [batch]。
    b_att_seq_len: torch.Tensor
    # query 的 int32 累积起点，形状 [batch + 1]。投机时一个逻辑请求的多行合成一段。
    b1_cu_q_seq_len: torch.Tensor
    # 新写入 kv 的 int32 累积起点，形状 [batch + 1]。
    b1_cu_kv_seq_len: torch.Tensor
    # 这一步一个请求最多的 query 行数。
    max_q_seq_len: int
    # 这一步实际的最大 kv 长度，只给 kernel 选配置。
    max_kv_seq_len: int
    # kernel 读 cache 用的页大小。外部分配页是 backend.page_size。
    infer_page_size: int


class FA3GQADecodeBackend(DecodeAttentionBackend[GQAAttConfig, FA3DecodeMetadata, GQAAttInputs]):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: GQAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.page_size = build_info.page_size
        raw = os.getenv("LIGHTLLM_INFER_PAGE_SIZE")
        self.infer_page_size = int(raw) if raw else self.page_size
        assert self.page_size % self.infer_page_size == 0, (
            "infer_page_size must divide page_size, "
            f"got page_size={self.page_size}, infer_page_size={self.infer_page_size}"
        )
        self._max_seq_len = build_info.max_seq_len
        self.max_decode_rows = build_info.max_decode_rows
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len
        self.max_decode_rows_per_request = build_info.max_decode_rows_per_request
        self.dynamic_verify = build_info.dynamic_verify

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        # 设为 1 / TRUE / ON 时，FA3 与 CPU cache 搬运在 GPU 上互相等待。
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    # --- 缓冲 ---
    def get_reused_buffer_bytes(self) -> int:
        """这一步页表占用的 int32 字节数。manager 按实例把这段从复用缓冲里切出来。"""
        numel = self.max_decode_rows * triton.cdiv(self._max_seq_len, self.infer_page_size)
        return numel * torch.int32.itemsize

    # --- 每步 ---
    def get_page_table(self, infer_state: InferStateInfo) -> torch.Tensor:
        """从复用缓冲里切出这一 microbatch 的 int32 页表。"""
        numel = self.max_decode_rows * triton.cdiv(self._max_seq_len, self.infer_page_size)
        flat = infer_state.attention_backend_manager.alloc_reused_bytes(nbytes=numel * torch.int32.itemsize)
        return flat.view(dtype=torch.int32)

    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3DecodeMetadata:
        """按请求把 decode 行分组，并填好这一步的页表。"""
        from lightllm.common.basemodel.infer_struct import GraphMode
        from lightllm.common.basemodel.triton_kernel.fa3_utils import page_table_copy

        infer_page_size = self.infer_page_size
        if self.dynamic_verify:
            b1_cu_q_seq_len, b1_cu_kv_seq_len, b_att_seq_len, b_att_req_idx = dynamic_fa3_decode_rows(
                infer_state=infer_state,
            )
        elif self.max_decode_rows_per_request > 1:
            b1_cu_q_seq_len, b1_cu_kv_seq_len, b_att_seq_len, b_att_req_idx = fixed_fa3_decode_rows(
                infer_state=infer_state,
                rows=self.max_decode_rows_per_request,
            )
        else:
            b1_cu_q_seq_len, b1_cu_kv_seq_len, b_att_seq_len, b_att_req_idx = single_fa3_decode_rows(
                infer_state=infer_state,
            )
        rows = b_att_req_idx.shape[0]
        if infer_state.graph_mode is not GraphMode.EAGER:
            kv_seq_len_bound = self.graph_max_kv_seq_len
            assert (
                kv_seq_len_bound is not None
            ), f"a {infer_state.graph_mode.value} step needs the CUDA graph kv length capacity"
        else:
            kv_seq_len_bound = infer_state.max_kv_seq_len
        assert (
            rows <= self.max_decode_rows
        ), f"FA3 attention batch size {rows} exceeds page-table capacity {self.max_decode_rows}"
        assert (
            kv_seq_len_bound <= self._max_seq_len
        ), f"FA3 max KV sequence length {kv_seq_len_bound} exceeds page-table capacity {self._max_seq_len}"

        buffer = self.get_page_table(infer_state)
        max_pages = triton.cdiv(x=kv_seq_len_bound, y=infer_page_size)
        page_table = buffer[: rows * max_pages].view(rows, max_pages)
        page_table_copy(
            page_table=page_table[:, : triton.cdiv(infer_state.max_kv_seq_len, infer_page_size)],
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=b_att_req_idx,
            page_size=infer_page_size,
        )
        return FA3DecodeMetadata(
            page_table=page_table,
            b_att_seq_len=b_att_seq_len,
            b1_cu_q_seq_len=b1_cu_q_seq_len,
            b1_cu_kv_seq_len=b1_cu_kv_seq_len,
            max_q_seq_len=self.max_decode_rows_per_request,
            max_kv_seq_len=infer_state.max_kv_seq_len,
            infer_page_size=infer_page_size,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FA3DecodeMetadata,
        att_inputs: GQAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入并返回 out，形状与 q 相同。排布规则和 prefill 一样。

        q 每个 batch 行一行；attention 状态再把它们收成 attention 请求。
        """
        from lightllm.utils.sgl_utils import flash_attn_with_kvcache_autotune

        config = self.att_config
        check_fa3_gqa_inputs(att_config=config, att_inputs=att_inputs)
        flash_attn_with_kvcache_autotune(
            q=att_inputs.q,
            k_cache=att_inputs.k_cache.view(
                -1, att_metadata.infer_page_size, att_inputs.k_cache.shape[1], att_inputs.k_cache.shape[2]
            ),
            v_cache=att_inputs.v_cache.view(
                -1, att_metadata.infer_page_size, att_inputs.v_cache.shape[1], att_inputs.v_cache.shape[2]
            ),
            page_table=att_metadata.page_table,
            cache_seqlens=att_metadata.b_att_seq_len,
            cu_seqlens_q=att_metadata.b1_cu_q_seq_len,
            # KV 已经在 cache 里，不再追加新的 K、V 段。
            cu_seqlens_k_new=None,
            max_seqlen_q=att_metadata.max_q_seq_len,
            max_seqlen_k=att_metadata.max_kv_seq_len,
            softmax_scale=config.softmax_scale,
            causal=config.causal,
            window_size=config.sliding_window,
            softcap=0.0,
            return_softmax_lse=False,
            sinks=att_inputs.sink_logits,
            out=out,
        )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        check_fa3_gqa_config(att_config=att_config)
        if att_config.bidirectional_image_spans:
            raise NotImplementedError("bidirectional image spans apply to prefill only")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        """用这份配置跑一行 query 的 FA3 decode。"""
        page_size = build_info.page_size
        heads, kv_heads, dim = (
            att_config.num_heads,
            att_config.num_kv_heads,
            att_config.head_dim,
        )
        q = torch.randn(1, heads, dim, dtype=att_config.dtype, device="cuda")
        cache_shape = (page_size, kv_heads, dim)
        k_cache = torch.randn(cache_shape, dtype=att_config.dtype, device="cuda")
        v_cache = torch.randn(cache_shape, dtype=att_config.dtype, device="cuda")
        page_table = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
        cache_seqlens = torch.tensor([page_size], dtype=torch.int32, device="cuda")
        cu_q = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        sinks = torch.zeros(heads, dtype=att_config.dtype, device="cuda") if att_config.has_sinks else None
        from lightllm.utils.sgl_utils import flash_attn_with_kvcache_autotune

        flash_attn_with_kvcache_autotune(
            q=q,
            k_cache=k_cache.view(-1, page_size, k_cache.shape[1], k_cache.shape[2]),
            v_cache=v_cache.view(-1, page_size, v_cache.shape[1], v_cache.shape[2]),
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_q,
            cu_seqlens_k_new=None,
            max_seqlen_q=1,
            max_seqlen_k=page_size,
            softmax_scale=att_config.softmax_scale,
            causal=att_config.causal,
            window_size=att_config.sliding_window,
            softcap=0.0,
            return_softmax_lse=False,
            sinks=sinks,
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
