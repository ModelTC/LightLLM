"""Triton GQA prefill。KV cache 按 int8 或 int4 分组量化，对应 kv_quant 的 int8_group、int4_group。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention_backend.backend import AttentionBuildInfo, PrefillAttentionBackend
from lightllm.common.attention_backend.backends.gqa.gqa_intxkv import IntXKVAttConfig, IntXKVAttInputs
from .utils import check_intxkv_gqa_config, quantized_gqa_cache

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class TritonQuantGQAPrefillMetadata:
    """打包后的量化 prefill。先把每个请求的 KV 反量化到连续 scratch。"""

    # 请求到 cache 槽的映射。
    req_to_token_indexs: torch.Tensor
    # 请求编号。
    b_req_idx: torch.Tensor
    # 请求 i 的 kv 长度。
    b_seq_len: torch.Tensor
    # 请求 i 的 query 起点。
    b_q_start_loc: torch.Tensor
    # 请求 i 在这一步之前已经在 cache 里的 token 数。
    b_ready_cache_len: torch.Tensor
    # 反量化后，请求 i 的 token 从形状 [total_token_num, num_kv_heads, head_dim] 的缓冲的 b_kv_start_loc[i] 开始。
    b_kv_start_loc: torch.Tensor
    # 这一步最长的 query。
    max_q_seq_len: int
    # 每个请求长度的上界。
    max_kv_seq_len: int
    # 各请求 token 数之和。
    total_token_num: int


class TritonQuantGQAPrefillBackend(
    PrefillAttentionBackend[IntXKVAttConfig, TritonQuantGQAPrefillMetadata, IntXKVAttInputs]
):
    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> TritonQuantGQAPrefillMetadata:
        b_seq_len = infer_state.b_seq_len
        return TritonQuantGQAPrefillMetadata(
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            b_seq_len=b_seq_len,
            b_q_start_loc=infer_state.b_q_start_loc,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            b_kv_start_loc=torch.cumsum(b_seq_len, dim=0, dtype=b_seq_len.dtype) - b_seq_len,
            max_q_seq_len=infer_state.max_q_seq_len,
            max_kv_seq_len=infer_state.max_kv_seq_len,
            total_token_num=infer_state.total_token_num,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: TritonQuantGQAPrefillMetadata,
        att_inputs: IntXKVAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把这一批 KV 反量化到 alloc_func 的 scratch，再对连续 KV 做 prefill，结果写入 out。"""
        from lightllm.common.attention_backend.kernels.gqa.bf16.prefill.context_flashattention_nopad import (
            context_attention_fwd_contiguous_kv,
        )

        if self.att_config.kv_quant == "int8_group":
            from lightllm.common.basemodel.triton_kernel.kv_copy.ppl_int8kv_copy_kv import (
                dequantize_int8kv as dequant,
            )
        else:
            from lightllm.common.basemodel.triton_kernel.kv_copy.ppl_int4kv_copy_kv import (
                dequantize_int4kv as dequant,
            )

        config, q = self.att_config, att_inputs.q
        k, k_scale, v, v_scale = quantized_gqa_cache(att_config=config, att_inputs=att_inputs)
        shape = (att_metadata.total_token_num, config.num_kv_heads, config.head_dim)
        k_dequant = alloc_func(shape, dtype=q.dtype, device=q.device)
        v_dequant = alloc_func(shape, dtype=q.dtype, device=q.device)
        dequant(
            k=k,
            k_scale=k_scale,
            v=v,
            v_scale=v_scale,
            req_to_token_indexs=att_metadata.req_to_token_indexs,
            b_seq_len=att_metadata.b_seq_len,
            b_req_idx=att_metadata.b_req_idx,
            b_kv_start_loc=att_metadata.b_kv_start_loc,
            k_out=k_dequant,
            v_out=v_dequant,
            max_len_in_batch=att_metadata.max_kv_seq_len,
            quant_group_size=config.kv_quant_group_size,
        )
        context_attention_fwd_contiguous_kv(
            q=q,
            k=k_dequant,
            v=v_dequant,
            o=out,
            b_start_loc=att_metadata.b_q_start_loc,
            b_kv_start_loc=att_metadata.b_kv_start_loc,
            b_seq_len=att_metadata.b_seq_len,
            max_q_input_len=att_metadata.max_q_seq_len,
            b_prompt_cache_len=att_metadata.b_ready_cache_len,
        )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: IntXKVAttConfig, build_info: AttentionBuildInfo) -> None:
        check_intxkv_gqa_config(att_config=att_config, head_dims=(64, 128, 256))
