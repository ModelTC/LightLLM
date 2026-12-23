"""FlashInfer NVFP4 GQA prefill：直接读取量化页与 E4M3 block scale 视图。"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton

from lightllm.common.attention.backend.backend import AttentionBuildInfo, PrefillAttentionBackend
from lightllm.utils.envs_utils import get_env_start_args
from ... import configure_flashinfer_jit_arch
from ..gqa_noquant import GQAAttInputs
from ..utils import flashinfer_page_metadata
from . import NVFP4AttConfig
from .utils import check_nvfp4_flashinfer_config, nvfp4_paged_views, require_nvfp4_device

if TYPE_CHECKING:
    from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NVFP4FlashInferPrefillMetadata:
    """这一步 plan 好的 FlashInfer NVFP4 prefill wrapper。NHD、打包、因果。

    页号 p 对应槽 [p * infer_page_size, (p + 1) * infer_page_size)。
    """

    # FlashInfer 的 prefill wrapper。
    wrapper: "BatchPrefillWithPagedKVCacheWrapper"
    # kernel 读 cache 用的页大小。外部分配页是 backend.page_size。
    infer_page_size: int


class NVFP4FlashInferPrefillBackend(
    PrefillAttentionBackend[NVFP4AttConfig, NVFP4FlashInferPrefillMetadata, GQAAttInputs]
):
    """直接继承 PrefillAttentionBackend 的 FlashInfer NVFP4 prefill 实现。"""

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: NVFP4AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        require_nvfp4_device()
        if torch.cuda.get_device_capability() == (10, 7):
            raise NotImplementedError("NVFP4 FlashInfer is unavailable on this GPU")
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
        self.max_pages_per_request = triton.cdiv(build_info.max_seq_len, self.infer_page_size)

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """共享 workspace 所需字节数。所有实例共用同一个 scratch_tensor，只计最大值不累加。"""
        workspace_bytes = get_env_start_args().flashinfer_workspace_size * 1024 * 1024
        if workspace_bytes <= 0:
            raise ValueError("the FlashInfer workspace size (--flashinfer_workspace_size) must be positive")
        configure_flashinfer_jit_arch()
        return workspace_bytes

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NVFP4FlashInferPrefillMetadata:
        """为这一步打包的 query 和页式 NVFP4 cache 建好并 plan 一份 prefill wrapper。"""
        # 同一条 CUDA stream 上顺序执行，直接借用共享 workspace 前缀。
        workspace = infer_state.attention_backend_manager.scratch_tensor(nbytes=self.get_scratch_buffer_bytes())
        import flashinfer

        q_starts = infer_state.b1_cu_q_seq_len.int()
        kv_indices = torch.empty(
            infer_state.batch_size * self.max_pages_per_request,
            dtype=torch.int32,
            device=infer_state.b_seq_len.device,
        )
        page_indptr, kv_last_page_len = flashinfer_page_metadata(
            infer_state=infer_state,
            page_size=self.infer_page_size,
            kv_indices=kv_indices,
        )
        wrapper = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            float_workspace_buffer=workspace,
            qo_indptr_buf=q_starts,
            paged_kv_indptr_buf=page_indptr,
            paged_kv_indices_buf=kv_indices,
            paged_kv_last_page_len_buf=kv_last_page_len,
        )
        # TODO: 消除 FlashInfer prefill planner 的同步回读。plan() 会把 Q 累计长度、
        # KV 页偏移和末页长度从 GPU 拷回 CPU。
        wrapper.plan(
            qo_indptr=q_starts,
            paged_kv_indptr=page_indptr,
            paged_kv_indices=kv_indices,
            paged_kv_last_page_len=kv_last_page_len,
            num_qo_heads=self.att_config.num_heads,
            num_kv_heads=self.att_config.num_kv_heads,
            head_dim_qk=self.att_config.head_dim,
            page_size=self.infer_page_size,
            causal=True,
            pos_encoding_mode="NONE",
            logits_soft_cap=0.0,
            q_data_type=self.att_config.dtype,
            kv_data_type=torch.uint8,
        )
        return NVFP4FlashInferPrefillMetadata(wrapper=wrapper, infer_page_size=self.infer_page_size)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NVFP4FlashInferPrefillMetadata,
        att_inputs: GQAAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ) -> torch.Tensor:
        assert att_inputs.q.dtype == self.att_config.dtype, "q does not match the att_config"
        cache, scales = nvfp4_paged_views(
            k=att_inputs.k_cache,
            v=att_inputs.v_cache,
            page_size=att_metadata.infer_page_size,
            head_dim=self.att_config.head_dim,
        )
        att_metadata.wrapper.run(q=att_inputs.q, paged_kv_cache=cache, kv_cache_sf=scales, out=out)
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls,
        role: str,
        att_config: NVFP4AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        check_nvfp4_flashinfer_config(att_config=att_config)

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls,
        role: str,
        att_config: NVFP4AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        configure_flashinfer_jit_arch()
        import flashinfer

        wrapper_type = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper
        if "kv_cache_sf" not in inspect.signature(wrapper_type.run).parameters:
            raise NotImplementedError("NVFP4 FlashInfer requires KV scale support")
        device = "cuda"
        page_size = cls(
            role=role,
            microbatch_index=0,
            att_config=att_config,
            build_info=build_info,
        ).infer_page_size
        q = torch.zeros(1, att_config.num_heads, att_config.head_dim, dtype=att_config.dtype, device=device)
        row = torch.zeros(
            page_size, att_config.num_kv_heads, att_config.head_dim * 9 // 16, dtype=torch.uint8, device=device
        )
        # Each E2M1 nibble is +1. With a scale of 0.5 every output must be 0.5.
        row[..., : att_config.head_dim // 2] = 0x22
        row[..., att_config.head_dim // 2 :] = 0x30
        starts = torch.tensor([0, 1], dtype=torch.int32, device=device)
        pages = torch.zeros(1, dtype=torch.int32, device=device)
        last = torch.full((1,), page_size, dtype=torch.int32, device=device)
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        wrapper = wrapper_type(float_workspace_buffer=workspace, kv_layout="NHD")
        wrapper.plan(
            qo_indptr=starts,
            paged_kv_indptr=starts,
            paged_kv_indices=pages,
            paged_kv_last_page_len=last,
            num_qo_heads=att_config.num_heads,
            num_kv_heads=att_config.num_kv_heads,
            head_dim_qk=att_config.head_dim,
            page_size=page_size,
            causal=True,
            q_data_type=att_config.dtype,
            kv_data_type=torch.uint8,
        )
        cache, scales = nvfp4_paged_views(k=row, v=row, page_size=page_size, head_dim=att_config.head_dim)
        out = wrapper.run(q=q, paged_kv_cache=cache, kv_cache_sf=scales)
        if not torch.allclose(out, torch.full_like(out, 0.5), atol=0.004, rtol=0):
            raise RuntimeError("FlashInfer NVFP4 runtime check failed to apply the KV scales")
