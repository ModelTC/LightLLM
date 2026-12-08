"""Triton GQA over an int8/int4 group-quantized KV cache (GQAAttConfig.kv_quant "int8_group"/"int4_group")."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.common.basemodel.infer_struct import GraphMode
from . import GQAAttConfig, GQAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

_KINDS = ("int8_group", "int4_group")


@dataclass(frozen=True)
class TritonQuantGQAPrefillMetadata:
    """Attention state for packed prefill queries with request tensors from InferStateInfo.

    Prefill dequantizes every request's KV into contiguous scratch first: request i's tokens land at
    b_kv_start_loc[i] of a [total_token_num, num_kv_heads, head_dim] buffer. max_kv_seq_len bounds
    each request's length.
    """

    req_to_token_indexs: torch.Tensor
    b_req_idx: torch.Tensor
    b_seq_len: torch.Tensor
    b_q_start_loc: torch.Tensor
    b_ready_cache_len: torch.Tensor
    b_kv_start_loc: torch.Tensor
    max_q_seq_len: int
    max_kv_seq_len: int
    total_token_num: int


@dataclass(frozen=True)
class TritonQuantGQADecodeMetadata:
    """Attention state for one query per batch row; lengths follow TritonGQADecodeMetadata.

    With diverse sampling (int8 only), b_mark_shared_group marks the rows that start a group of
    rows sharing a prefix, and b_shared_seq_len gives each row's shared prefix length (0 for a
    one-row group); both are None otherwise.
    """

    req_to_token_indexs: torch.Tensor
    b_req_idx: torch.Tensor
    b_seq_len: torch.Tensor
    kv_seq_len_bound: int
    max_kv_seq_len: int
    b_shared_seq_len: Optional[torch.Tensor] = None
    b_mark_shared_group: Optional[torch.Tensor] = None


def _check_gqa_config(att_config: GQAAttConfig, head_dims: tuple[int, ...]) -> None:
    if att_config.kv_quant not in _KINDS:
        raise NotImplementedError(f"Triton quantized GQA supports kv_quant {_KINDS}, got {att_config.kv_quant!r}")
    if att_config.head_dim not in head_dims:
        raise NotImplementedError(
            f"Triton quantized GQA supports head dimensions {head_dims}, got {att_config.head_dim}"
        )
    plain_causal = (
        att_config.causal
        and att_config.sliding_window == (-1, -1)
        and att_config.has_default_scale
        and not att_config.has_sinks
        and not att_config.has_alibi
        and not att_config.bidirectional_image_spans
    )
    if not plain_causal:
        raise NotImplementedError(
            "Triton quantized GQA supports only causal attention with softmax_scale 1/sqrt(head_dim), "
            "without sliding window or sinks"
        )


def _quantized_cache(att_config: GQAAttConfig, att_inputs: GQAAttInputs):
    """Check the AttInputs and return (k, k_scale, v, v_scale)."""
    q, k, scales = att_inputs.q, att_inputs.k_cache, att_inputs.kv_scales
    assert q.shape[1:] == (att_config.num_heads, att_config.head_dim) and q.dtype == att_config.dtype
    packed_dim = att_config.head_dim // 2 if att_config.kv_quant == "int4_group" else att_config.head_dim
    assert k.shape[1:] == (
        att_config.num_kv_heads,
        packed_dim,
    ), "KV cache does not match the att_config"
    assert scales is not None, "a quantized KV cache needs kv_scales"
    groups = att_config.head_dim // att_config.kv_quant_group_size
    assert scales.k_scale.shape[1:] == (
        att_config.num_kv_heads,
        groups,
    ), "scales do not match the att_config"
    return k, scales.k_scale, att_inputs.v_cache, scales.v_scale


class TritonQuantGQAPrefillBackend(PrefillAttentionBackend[GQAAttConfig, TritonQuantGQAPrefillMetadata, GQAAttInputs]):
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
        att_inputs: GQAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Dequantize the batch's KV into alloc_func scratch, then run contiguous-KV prefill into out."""
        from lightllm.common.attention.kernels.gqa.bf16.prefill.context_flashattention_nopad import (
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
        k, k_scale, v, v_scale = _quantized_cache(config, att_inputs)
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
    def check_att_config_supported(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        _check_gqa_config(att_config, (64, 128, 256))


class TritonQuantGQADecodeBackend(DecodeAttentionBackend[GQAAttConfig, TritonQuantGQADecodeMetadata, GQAAttInputs]):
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
        # Only the int8 decode kernel has a diverse-sampling variant.
        self.diverse = build_info.diverse_mode and att_config.kv_quant == "int8_group"
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len

    def create_att_metadata(self, infer_state: InferStateInfo) -> TritonQuantGQADecodeMetadata:
        """A CUDA graph step bounds lengths by the graph capacity."""
        b_shared_seq_len = b_mark_shared_group = None
        if self.diverse:
            from lightllm.common.basemodel.triton_kernel.diverse_utils import (
                build_diverse_shared_group_markers,
            )

            assert infer_state.b_shared_seq_len is not None and infer_state.b_shared_radix_node_id is not None
            b_mark_shared_group = build_diverse_shared_group_markers(
                b_shared_radix_node_id=infer_state.b_shared_radix_node_id
            )
            # A one-row group has no cross-request prefix sharing to accelerate.
            b_shared_seq_len = torch.where(b_mark_shared_group == 1, 0, infer_state.b_shared_seq_len)

        if infer_state.graph_mode is not GraphMode.EAGER:
            bound = self.graph_max_kv_seq_len
            if bound is None:
                raise ValueError(f"a {infer_state.graph_mode.value} step needs the CUDA graph kv length capacity")
        else:
            bound = infer_state.max_kv_seq_len
        return TritonQuantGQADecodeMetadata(
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            b_seq_len=infer_state.b_seq_len,
            kv_seq_len_bound=bound,
            max_kv_seq_len=infer_state.max_kv_seq_len,
            b_shared_seq_len=b_shared_seq_len,
            b_mark_shared_group=b_mark_shared_group,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: TritonQuantGQADecodeMetadata,
        att_inputs: GQAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out with q's shape; scratch uses alloc_func."""
        config = self.att_config
        k, k_scale, v, v_scale = _quantized_cache(config, att_inputs)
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
            from lightllm.common.attention.kernels.gqa.int8kv.int8kv_flash_decoding_diverse import (
                token_decode_attention_flash_decoding,
            )

            token_decode_attention_flash_decoding(
                **operands,
                b_shared_seq_len=att_metadata.b_shared_seq_len,
                b_mark_shared_group=att_metadata.b_mark_shared_group,
                # Scratch size and launch grid must cover every length a replay may bring.
                max_kv_seq_len=att_metadata.kv_seq_len_bound,
            )
        elif config.kv_quant == "int8_group":
            from lightllm.common.attention.kernels.gqa.int8kv.int8kv_flash_decoding import (
                token_decode_attention_flash_decoding,
            )

            token_decode_attention_flash_decoding(**operands, max_len_in_batch=att_metadata.max_kv_seq_len)
        else:
            from lightllm.common.attention.kernels.gqa.int4kv.ppl_int4kv_flash_decoding import (
                token_decode_attention_flash_decoding,
            )

            token_decode_attention_flash_decoding(**operands, max_kv_seq_len=att_metadata.max_kv_seq_len)
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        _check_gqa_config(att_config, (16, 32, 64, 128, 256))
