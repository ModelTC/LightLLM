"""Triton GQA decode。KV cache 按模型 dtype 存。MHA、GQA、ALiBi、投机共享组各走自己的 kernel。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention_backend.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from . import GQAAttConfig, GQAAttInputs
from .utils import check_triton_gqa_config, check_triton_gqa_inputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class TritonGQADecodeMetadata:
    """每个请求一行 query，顺序与 b_req_idx 相同。下标张量的排布和设备跟 InferStateInfo 一致。"""

    # 请求到 cache 槽的映射。被访问的槽必须已经写过。
    req_to_token_indexs: torch.Tensor
    # 请求编号。
    b_req_idx: torch.Tensor
    # 每个请求的实际 kv 长度，含当前 token，且为正。
    b_seq_len: torch.Tensor
    # 这次 attention 状态可能遇到的最大长度。eager 用实际最大值，CUDA graph 用图的容量，replay 沿用它。
    kv_seq_len_bound: int
    # 这一步实际的最大 kv 长度，只给选 kernel 配置。replay 之后长度可以更长，例如提示 33、上界 512，后来到 300 仍然合法。
    max_kv_seq_len: int
    # 各请求长度之和的上界。
    total_token_bound: int = 0
    # b_kv_start_loc[i] 是第 i 行之前各行长度之和。
    b_kv_start_loc: Optional[torch.Tensor] = None
    # 投机时，同一请求的连续行共享 KV。组内为 0，组的最后一行是组大小。padding 行自成一组。每个请求只有一行时为空。
    b_mark_shared_group: Optional[torch.Tensor] = None


class TritonGQADecodeBackend(DecodeAttentionBackend[GQAAttConfig, TritonGQADecodeMetadata, GQAAttInputs]):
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
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len
        self.max_decode_rows_per_request = build_info.max_decode_rows_per_request

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> TritonGQADecodeMetadata:
        """kernel 直接读请求张量。CUDA graph 步用图的容量给长度封顶。"""
        from lightllm.common.basemodel.infer_struct import GraphMode

        if infer_state.graph_mode is not GraphMode.EAGER:
            kv_seq_len_bound = self.graph_max_kv_seq_len
            assert (
                kv_seq_len_bound is not None
            ), f"a {infer_state.graph_mode.value} step needs the CUDA graph kv length capacity"
            total_bound = kv_seq_len_bound * infer_state.batch_size
        else:
            kv_seq_len_bound, total_bound = infer_state.max_kv_seq_len, infer_state.total_token_num

        markers = None
        if self.max_decode_rows_per_request > 1:
            from lightllm.common.basemodel.triton_kernel.mtp_utils import (
                build_mtp_shared_group_markers,
            )

            markers = build_mtp_shared_group_markers(
                infer_state.b_req_idx, hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID
            )

        cu_kv = infer_state.b1_cu_kv_seq_len
        return TritonGQADecodeMetadata(
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            b_seq_len=infer_state.b_seq_len,
            kv_seq_len_bound=kv_seq_len_bound,
            max_kv_seq_len=infer_state.max_kv_seq_len,
            total_token_bound=total_bound,
            b_kv_start_loc=None if cu_kv is None else cu_kv[:-1],
            b_mark_shared_group=markers,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: TritonGQADecodeMetadata,
        att_inputs: GQAAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入并返回 out，形状、dtype 和设备与 q 相同。

        q、K、V、out 是同一块 CUDA 设备上的 FP16 或 BF16。head 维 stride 为 1，
        token 和 head 的 stride 互不重叠，可以带 padding。K、V 可以是同一块存储上切开的两段，
        而且 stride 必须相同。不支持任意 stride。调用方要把 q.device 设成当前 CUDA 设备。
        out 不能和 att_inputs、att_metadata 的张量别名。scratch 用 alloc_func，分配在 q.device 上。
        带设备缓存的服务端分配器只能用在那一台设备上。
        """
        config = self.att_config
        check_triton_gqa_inputs(att_config=config, att_inputs=att_inputs)
        q, k, v = att_inputs.q, att_inputs.k_cache, att_inputs.v_cache
        request_tensors = dict(
            req_to_token_indexs=att_metadata.req_to_token_indexs,
            b_req_idx=att_metadata.b_req_idx,
            b_seq_len=att_metadata.b_seq_len,
        )
        shares_kv_groups = (
            att_metadata.b_mark_shared_group is not None
            and config.sliding_window == (-1, -1)
            and config.head_dim <= 256
        )

        if config.has_alibi:
            from lightllm.common.attention_backend.kernels.gqa.alibi.token_flashattention_nopad import (
                token_attention_fwd,
            )

            token_attention_fwd(
                q,
                k,
                v,
                out,
                att_inputs.alibi_slopes,
                att_metadata.req_to_token_indexs,
                att_metadata.b_req_idx,
                att_metadata.b_kv_start_loc,
                att_metadata.b_seq_len,
                # scratch 和启动规模要盖住 replay 可能带来的每种长度。
                att_metadata.kv_seq_len_bound,
                att_metadata.total_token_bound,
                alloc_tensor_func=alloc_func,
            )
        elif shares_kv_groups:
            from lightllm.common.attention_backend.kernels.gqa.bf16.decode.mtp_diverse import (
                token_decode_attention_mtp_diverse_single_token,
            )

            # 同一请求的多行共享 KV，扫一遍 KV 就够整组用。
            token_decode_attention_mtp_diverse_single_token(
                q=q,
                k=k,
                v=v,
                Req_to_tokens=att_metadata.req_to_token_indexs,
                B_req_idx=att_metadata.b_req_idx,
                b_seq_len=att_metadata.b_seq_len,
                b_mark_shared_group=att_metadata.b_mark_shared_group,
                # 只用来选 kernel 配置。kernel 在 GPU 上读实际长度。
                max_kv_len=att_metadata.max_kv_seq_len,
                out=out,
                alloc_tensor_func=alloc_func,
            )
        elif config.num_heads == config.num_kv_heads:
            from lightllm.common.attention_backend.kernels.gqa.bf16.decode.flash_decoding import (
                token_decode_attention_flash_decoding,
            )

            token_decode_attention_flash_decoding(
                q=q,
                cache_k=k,
                cache_v=v,
                **request_tensors,
                # scratch 大小和启动网格要盖住 replay 可能带来的每种长度。
                max_kv_seq_len=att_metadata.kv_seq_len_bound,
                out=out,
                alloc_tensor_func=alloc_func,
            )
        else:
            from lightllm.common.attention_backend.kernels.gqa.bf16.decode.gqa_flash_decoding import (
                gqa_token_decode_attention_flash_decoding,
            )

            gqa_token_decode_attention_flash_decoding(
                q=q,
                cache_k=k,
                cache_v=v,
                **request_tensors,
                # 只用来选一份 kernel 配置。GQA kernel 在 GPU 上读实际长度。
                max_len_in_batch=att_metadata.max_kv_seq_len,
                out=out,
                alloc_tensor_func=alloc_func,
                sliding_window=config.sliding_window,
            )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        """头维度支持 16、32、64、128、256，GQA 还可以是 512。softmax_scale 为 1/sqrt(head_dim)。

        GQA（num_heads > num_kv_heads）的滑窗可以是 (-1, -1) 或 (left, 0)。MHA（头数相等）只接受 (-1, -1)。
        """
        check_triton_gqa_config(att_config=att_config)
        if att_config.bidirectional_image_spans:
            raise NotImplementedError("bidirectional image spans apply to prefill only")
        if att_config.num_heads == att_config.num_kv_heads:
            if att_config.head_dim == 512:
                raise NotImplementedError("Triton MHA decode does not support head_dim=512")
            if att_config.sliding_window != (-1, -1):
                raise NotImplementedError("sliding_window is not supported by the MHA decode kernel")
