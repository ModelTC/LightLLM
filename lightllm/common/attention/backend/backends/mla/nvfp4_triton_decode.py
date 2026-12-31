"""Triton NVFP4 稠密 MLA decode：直接读取量化 latent 与原精度 RoPE 缓存。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, DecodeAttentionBackend
from lightllm.common.types import GraphMode
from . import MLADecodeAttInputs, NVFP4MLAAttConfig

if TYPE_CHECKING:
    from lightllm.common.attention.backend.kernels.mla.nvfp4 import NVFP4MLAPlan
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NVFP4MLADecodeMetadata:
    """Triton NVFP4 MLA decode 步级元数据，同配置各层共享。"""

    # 请求编号和逻辑位置到历史 KV 物理槽位的映射表，形状 [max_req, max_seq_len]，dtype=int32/int64。
    table: torch.Tensor
    # 本步各层复用的 KV 长度上界和 split-K 分片计划，图捕获期按图容量固定。
    plan: "NVFP4MLAPlan"


class NVFP4MLADecodeBackend(DecodeAttentionBackend[NVFP4MLAAttConfig, NVFP4MLADecodeMetadata, MLADecodeAttInputs]):
    """直接继承 DecodeAttentionBackend 的 Triton NVFP4 稠密 MLA decode 实现。"""

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: NVFP4MLAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NVFP4MLADecodeMetadata:
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import plan_nvfp4_mla

        table: torch.Tensor = infer_state.req_manager.req_to_token_indexs
        if infer_state.graph_mode is not GraphMode.EAGER:
            kv_seq_len_bound = self.graph_max_kv_seq_len
            assert (
                kv_seq_len_bound is not None
            ), f"a {infer_state.graph_mode.value} step needs the CUDA graph kv length capacity"
        else:
            kv_seq_len_bound = infer_state.max_kv_seq_len
        plan: NVFP4MLAPlan = plan_nvfp4_mla(
            rows=infer_state.b_req_idx.numel(),
            heads=self.att_config.num_heads,
            max_seq_len=min(kv_seq_len_bound, table.shape[1]),
        )
        return NVFP4MLADecodeMetadata(table=table, plan=plan)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NVFP4MLADecodeMetadata,
        att_inputs: MLADecodeAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ) -> torch.Tensor:
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import nvfp4_mla_attention

        return nvfp4_mla_attention(
            q=att_inputs.q_nope,
            packed_kv=att_inputs.kv_cache,
            indices=att_metadata.table,
            softmax_scale=self.att_config.softmax_scale,
            q_rope=att_inputs.q_rope,
            # 图回放阶段已刷新 infer_state 上的 b_req_idx 与 b_seq_len，避免在 metadata 中重复拷贝。
            query_req=infer_state.b_req_idx,
            lengths=infer_state.b_seq_len,
            plan=att_metadata.plan,
            out=out,
            alloc_func=alloc_func,
        )

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls,
        role: str,
        att_config: NVFP4MLAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        if not att_config.causal:
            raise NotImplementedError("NVFP4 MLA decode requires causal attention")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls,
        role: str,
        att_config: NVFP4MLAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        if (
            torch.version.hip is not None
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() < (8, 9)
        ):
            raise NotImplementedError("NVFP4 MLA requires an NVIDIA GPU with compute capability 8.9 or newer")
