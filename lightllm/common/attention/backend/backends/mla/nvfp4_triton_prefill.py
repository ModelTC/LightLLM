"""Triton NVFP4 稠密 MLA prefill：历史缓存按 tile 反量化，当前块直接读取原精度 KV。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, PrefillAttentionBackend
from . import NVFP4MLAAttConfig, NVFP4MLAPrefillAttInputs

if TYPE_CHECKING:
    from lightllm.common.attention.backend.kernels.mla.nvfp4 import NVFP4MLAPlan
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NVFP4MLAPrefillMetadata:
    """Triton NVFP4 MLA prefill 步级元数据，同配置各层共享。"""

    # 请求编号和逻辑位置到历史 KV 物理槽位的映射表，形状 [max_req, max_seq_len]，dtype=int32/int64。
    table: torch.Tensor
    # 本步各层复用的 KV 长度上界和 split-K 分片计划。
    plan: "NVFP4MLAPlan"
    # 各查询行对应的请求池编号，形状 [num_queries]，dtype=int32，供历史查表。
    query_req: torch.Tensor
    # 每行可见的 KV token 数（含因果边界），形状 [num_queries]，dtype=int32。
    lengths: torch.Tensor
    # 各行所属请求已缓存的历史 token 数，形状 [num_queries]，dtype=int32，区分量化历史与当前块。
    history: torch.Tensor
    # 各请求首个新 token 在本步输入中的行号，按查询行展开，形状 [num_queries]，dtype=int32。
    starts: torch.Tensor


class NVFP4MLAPrefillBackend(
    PrefillAttentionBackend[NVFP4MLAAttConfig, NVFP4MLAPrefillMetadata, NVFP4MLAPrefillAttInputs]
):
    """直接继承 PrefillAttentionBackend 的 Triton NVFP4 稠密 MLA prefill 实现。"""

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NVFP4MLAPrefillMetadata:
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import plan_nvfp4_mla, prepare_prefill_queries

        requests, lengths, history, starts = prepare_prefill_queries(
            req_indices=infer_state.b_req_idx,
            cu_q=infer_state.b1_cu_q_seq_len,
            seq_lens=infer_state.b_seq_len,
            num_queries=infer_state.input_ids.numel(),
            max_q_len=infer_state.max_q_seq_len,
            causal=self.att_config.causal,
        )
        table: torch.Tensor = infer_state.req_manager.req_to_token_indexs
        plan: NVFP4MLAPlan = plan_nvfp4_mla(
            rows=requests.numel(),
            heads=self.att_config.num_heads,
            max_seq_len=min(infer_state.max_kv_seq_len, table.shape[1]),
        )
        return NVFP4MLAPrefillMetadata(
            table=table,
            plan=plan,
            query_req=requests,
            lengths=lengths,
            history=history,
            starts=starts,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NVFP4MLAPrefillMetadata,
        att_inputs: NVFP4MLAPrefillAttInputs,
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
            current_kv=att_inputs.current_kv,
            history=att_metadata.history,
            starts=att_metadata.starts,
            query_req=att_metadata.query_req,
            lengths=att_metadata.lengths,
            plan=att_metadata.plan,
            out=out,
            alloc_func=alloc_func,
        )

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
