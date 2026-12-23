"""Triton MLA backends for NVFP4 latents and full-precision RoPE."""

from dataclasses import dataclass

from typing import TYPE_CHECKING
from collections.abc import Callable

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from lightllm.common.attention.backend.kernels.mla.nvfp4 import NVFP4MLAPlan

from lightllm.common.attention.backend.backend import DecodeAttentionBackend, PrefillAttentionBackend
from lightllm.common.types import GraphMode
from . import MLADecodeAttConfig, MLADecodeAttInputs


@dataclass(frozen=True)
class NVFP4MLAAttConfig(MLADecodeAttConfig):
    def __post_init__(self):
        super().__post_init__()
        if self.kv_lora_rank % 32 or self.qk_rope_head_dim % 16 or self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("NVFP4 MLA requires aligned latent and RoPE dimensions and FP16 or BF16 computation")


@dataclass(frozen=True)
class NVFP4MLAPrefillInputs(MLADecodeAttInputs):
    # 本步按查询顺序排列的原精度 latent 与 RoPE，供预填充直接读取。
    current_kv: torch.Tensor


@dataclass(frozen=True)
class NVFP4MLAMetadata:
    # 请求编号和逻辑位置到历史 KV 槽的映射。
    table: torch.Tensor
    # 本步各层复用的 KV 长度上界和分片计划。
    plan: "NVFP4MLAPlan"


@dataclass(frozen=True)
class NVFP4MLAPrefillMetadata(NVFP4MLAMetadata):
    # 各查询行对应的请求池编号，供历史查表。
    query_req: torch.Tensor
    # 每行可见的 KV token 数，已应用因果边界。
    lengths: torch.Tensor
    # 各行所属请求已缓存的 token 数，标记解码历史与当前输入的分界。
    history: torch.Tensor
    # 各请求首个新 token 在本步输入中的行号，按查询行展开。
    starts: torch.Tensor


class NVFP4MLADeviceBackend:
    def __init__(self, role: str, microbatch_index: int, att_config: NVFP4MLAAttConfig, build_info: AttentionBuildInfo):
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
        if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 9):
            raise NotImplementedError("NVFP4 MLA requires NVIDIA compute capability 8.9 or newer")


class NVFP4MLAPrefillBackend(NVFP4MLADeviceBackend, PrefillAttentionBackend):
    def create_att_metadata(self, infer_state: "InferStateInfo"):
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import plan_nvfp4_mla, prepare_prefill_queries

        requests, lengths, history, starts = prepare_prefill_queries(
            req_indices=infer_state.b_req_idx,
            cu_q=infer_state.b1_cu_q_seq_len,
            seq_lens=infer_state.b_seq_len,
            num_queries=infer_state.input_ids.numel(),
            max_q_len=infer_state.max_q_seq_len,
            causal=self.att_config.causal,
        )
        table = infer_state.req_manager.req_to_token_indexs
        return NVFP4MLAPrefillMetadata(
            table=table,
            query_req=requests,
            lengths=lengths,
            plan=plan_nvfp4_mla(
                rows=requests.numel(),
                heads=self.att_config.num_heads,
                max_seq_len=min(infer_state.max_kv_seq_len, table.shape[1]),
            ),
            history=history,
            starts=starts,
        )

    def forward(
        self,
        infer_state: "InferStateInfo",
        att_metadata: NVFP4MLAPrefillMetadata,
        att_inputs: NVFP4MLAPrefillInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ):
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


class NVFP4MLADecodeBackend(NVFP4MLADeviceBackend, DecodeAttentionBackend):
    def __init__(self, role: str, microbatch_index: int, att_config: NVFP4MLAAttConfig, build_info: AttentionBuildInfo):
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
        self.graph_max_seq_len = build_info.graph_max_kv_seq_len

    @classmethod
    def check_att_config_supported(cls, role: str, att_config: NVFP4MLAAttConfig, build_info: AttentionBuildInfo):
        if not att_config.causal:
            raise NotImplementedError("NVFP4 MLA decode requires causal attention")

    def create_att_metadata(self, infer_state: "InferStateInfo"):
        table = infer_state.req_manager.req_to_token_indexs
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import plan_nvfp4_mla

        bound = infer_state.max_kv_seq_len
        if infer_state.graph_mode is not GraphMode.EAGER and self.graph_max_seq_len is not None:
            bound = self.graph_max_seq_len
        return NVFP4MLAMetadata(
            table=table,
            plan=plan_nvfp4_mla(
                rows=infer_state.b_req_idx.numel(),
                heads=self.att_config.num_heads,
                max_seq_len=min(bound, table.shape[1]),
            ),
        )

    def forward(
        self,
        infer_state: "InferStateInfo",
        att_metadata: NVFP4MLAMetadata,
        att_inputs: MLADecodeAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ):
        from lightllm.common.attention.backend.kernels.mla.nvfp4 import nvfp4_mla_attention

        return nvfp4_mla_attention(
            q=att_inputs.q_nope,
            packed_kv=att_inputs.kv_cache,
            indices=att_metadata.table,
            softmax_scale=self.att_config.softmax_scale,
            q_rope=att_inputs.q_rope,
            # Graph replay already refreshes both tensors on the captured infer state.
            query_req=infer_state.b_req_idx,
            lengths=infer_state.b_seq_len,
            plan=att_metadata.plan,
            out=out,
            alloc_func=alloc_func,
        )
