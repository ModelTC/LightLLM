"""Triton GQA decode。KV cache 按 int8 或 int4 分组量化，对应 kv_quant 的 int8_group、int4_group。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention_backend.backend import AttentionBuildInfo, DecodeAttentionBackend
from lightllm.common.attention_backend.backends.gqa.gqa_intxkv import IntXKVAttConfig, IntXKVAttInputs
from .utils import check_intxkv_gqa_config, quantized_gqa_cache

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class TritonQuantGQADecodeMetadata:
    """每个 batch 行一条 query。长度字段的含义与 TritonGQADecodeMetadata 相同。"""

    # 请求到 cache 槽的映射。
    req_to_token_indexs: torch.Tensor
    # 请求编号。
    b_req_idx: torch.Tensor
    # 每个请求的实际 kv 长度，含当前 token。
    b_seq_len: torch.Tensor
    # 这次 attention 状态可能遇到的最大长度。eager 用实际最大值，CUDA graph 用图的容量。
    kv_seq_len_bound: int
    # 这一步实际的最大 kv 长度，只给选 kernel 配置。
    max_kv_seq_len: int
    # diverse 采样时，每一行共享前缀的长度。单行组为 0。只用于 int8。否则为空。
    b_shared_seq_len: Optional[torch.Tensor] = None
    # diverse 采样时，标出一组共享前缀的起始行。只用于 int8。否则为空。
    b_mark_shared_group: Optional[torch.Tensor] = None


class TritonQuantGQADecodeBackend(
    DecodeAttentionBackend[IntXKVAttConfig, TritonQuantGQADecodeMetadata, IntXKVAttInputs]
):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: IntXKVAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        # 只有 int8 decode kernel 有 diverse 采样这一路。
        self.diverse = build_info.diverse_mode and att_config.kv_quant == "int8_group"
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len

    def create_att_metadata(self, infer_state: InferStateInfo) -> TritonQuantGQADecodeMetadata:
        """CUDA graph 步用图的容量给长度封顶。"""
        from lightllm.common.basemodel.infer_struct import GraphMode

        b_shared_seq_len = b_mark_shared_group = None
        if self.diverse:
            from lightllm.common.basemodel.triton_kernel.diverse_utils import (
                build_diverse_shared_group_markers,
            )

            assert infer_state.b_shared_seq_len is not None and infer_state.b_shared_radix_node_id is not None
            b_mark_shared_group = build_diverse_shared_group_markers(
                b_shared_radix_node_id=infer_state.b_shared_radix_node_id
            )
            # 单行组没有跨请求的共享前缀可以加速。
            b_shared_seq_len = torch.where(b_mark_shared_group == 1, 0, infer_state.b_shared_seq_len)

        if infer_state.graph_mode is not GraphMode.EAGER:
            kv_seq_len_bound = self.graph_max_kv_seq_len
            assert (
                kv_seq_len_bound is not None
            ), f"a {infer_state.graph_mode.value} step needs the CUDA graph kv length capacity"
        else:
            kv_seq_len_bound = infer_state.max_kv_seq_len
        return TritonQuantGQADecodeMetadata(
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            b_seq_len=infer_state.b_seq_len,
            kv_seq_len_bound=kv_seq_len_bound,
            max_kv_seq_len=infer_state.max_kv_seq_len,
            b_shared_seq_len=b_shared_seq_len,
            b_mark_shared_group=b_mark_shared_group,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: TritonQuantGQADecodeMetadata,
        att_inputs: IntXKVAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入并返回 out，形状与 q 相同。scratch 用 alloc_func。"""
        config = self.att_config
        k, k_scale, v, v_scale = quantized_gqa_cache(att_config=config, att_inputs=att_inputs)
        operands = dict(
            q=att_inputs.q,
            req_to_token_indexs=att_metadata.req_to_token_indexs,
            b_req_idx=att_metadata.b_req_idx,
            b_seq_len=att_metadata.b_seq_len,
            cache_k=k,
            cache_k_scale=k_scale,
            cache_v=v,
            cache_v_scale=v_scale,
            out=out,
            alloc_tensor_func=alloc_func,
        )

        if att_metadata.b_mark_shared_group is not None:
            assert config.kv_quant == "int8_group", "diverse decode supports only int8 caches"
            from lightllm.common.attention_backend.kernels.gqa.int8kv.int8kv_flash_decoding_diverse import (
                token_decode_attention_flash_decoding,
            )

            token_decode_attention_flash_decoding(
                **operands,
                b_shared_seq_len=att_metadata.b_shared_seq_len,
                b_mark_shared_group=att_metadata.b_mark_shared_group,
                # scratch 大小和启动网格要盖住 replay 可能带来的每种长度。
                max_kv_seq_len=att_metadata.kv_seq_len_bound,
            )
        elif config.kv_quant == "int8_group":
            from lightllm.common.attention_backend.kernels.gqa.int8kv.int8kv_flash_decoding import (
                token_decode_attention_flash_decoding,
            )

            token_decode_attention_flash_decoding(**operands, max_len_in_batch=att_metadata.max_kv_seq_len)
        else:
            from lightllm.common.attention_backend.kernels.gqa.int4kv.ppl_int4kv_flash_decoding import (
                token_decode_attention_flash_decoding,
            )

            token_decode_attention_flash_decoding(**operands, max_kv_seq_len=att_metadata.max_kv_seq_len)
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: IntXKVAttConfig, build_info: AttentionBuildInfo) -> None:
        check_intxkv_gqa_config(att_config=att_config, head_dims=(16, 32, 64, 128, 256))
