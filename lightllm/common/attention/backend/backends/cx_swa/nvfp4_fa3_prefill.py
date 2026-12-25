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
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NVFP4CxSWAPrefillMetadata:
    """NVFP4 CxSWA prefill 步级元数据，同 compress_ratio 各层共用。"""

    # C128 各层共用的每行有效 KV 总长度（滑窗长度 + 非空 C128 长度），shape=[rows], dtype=int32，
    # 由 packed_sparse_attention 消费；纯 SWA 直接使用 att_inputs.swa_lengths，C4 每层单独压缩，均为 None。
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
        self.staged_bytes = 64 * 1024 * 1024
        self.capacity = self.staged_bytes // (att_config.layout.kv_dim * torch.bfloat16.itemsize)
        self.workspace: Optional[dict[str, torch.Tensor]] = None
        self.query_tile = 32
        device = torch.cuda.current_device()
        self.pages = torch.arange(self.capacity, dtype=torch.int32, device=device)
        self.cu_q = torch.arange(self.query_tile + 1, dtype=torch.int32, device=device)

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    # --- 功能函数 ---
    def get_scratch_buffer_bytes(self) -> int:
        return self.staged_bytes + (self.capacity + self.query_tile) * torch.int32.itemsize

    def create_att_metadata(self, infer_state: InferStateInfo) -> NVFP4CxSWAPrefillMetadata:
        # 共享 scratch 归 manager 在单流上统一复用；C128 只额外保存步级合并长度。
        if self.workspace is None:
            packed = infer_state.attention_backend_manager.scratch_tensor(nbytes=self.get_scratch_buffer_bytes())
            self.workspace = build_nvfp4_cx_swa_workspace(
                scratch_buffer=packed,
                staged_bytes=self.staged_bytes,
                capacity=self.capacity,
                kv_dim=self.att_config.layout.kv_dim,
                pages=self.pages,
                cu_q=self.cu_q,
            )
        if self.att_config.compress_ratio != 128:
            return NVFP4CxSWAPrefillMetadata(shared_lengths=None)
        # 共享索引构建器以首列 -1 标记空的 C128 历史。
        extra = torch.where(infer_state.dsv4_c128_indices[:, 0] >= 0, infer_state.dsv4_c128_lengths, 0)
        return NVFP4CxSWAPrefillMetadata(shared_lengths=infer_state.dsv4_swa_lengths + extra)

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
        assert (att_inputs.compressed_cache is not None) == (config.compress_ratio != 0)
        assert (att_inputs.sink_logits is not None) == config.has_sinks
        # SWA 和 C128 的索引沿最后一维连续，有效项从列 0 开始。C128 空行由首列 -1 标记。
        first = att_inputs.swa_cache
        extra = att_inputs.compressed_cache
        return packed_sparse_attention(
            q=att_inputs.q,
            first=first.flatten(1),
            extra=extra.flatten(1) if extra is not None else None,
            indices=att_inputs.swa_indices,
            lengths=att_inputs.swa_lengths,
            extra_indices=att_inputs.compressed_indices,
            extra_lengths=att_inputs.compressed_lengths,
            layout=config.layout,
            first_page=first.shape[1],
            extra_page=extra.shape[1] if extra is not None else 1,
            scale=config.softmax_scale,
            sink=att_inputs.sink_logits,
            workspace=self.workspace,
            shared_lengths=att_inputs.swa_lengths if config.compress_ratio == 0 else att_metadata.shared_lengths,
            out=out,
        )

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls,
        role: str,
        att_config: NVFP4CxSWAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        check_nvfp4_cx_swa_config(att_config=att_config, build_info=build_info, staged_bytes=64 * 1024 * 1024)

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
