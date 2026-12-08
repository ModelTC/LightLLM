"""KDA native Triton decode。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import AttentionBuildInfo, DecodeAttentionBackend
from .. import KDAAttConfig, KDAAttInputs
from ..utils import conv_update, mtp_conv_update

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NativeKDADecodeMetadata:
    """Native decode 按请求分组之后的行。"""

    # 每个请求的 conv 状态槽。没有投机时等于该行的请求编号。
    conv_idx: torch.Tensor
    # 每个请求的 SSM 状态槽。没有投机时是请求编号；有投机时形状是 [requests, max_draft_tokens + 1]。
    ssm_idx: torch.Tensor
    # 每个请求的行范围，int32 累积偏移。没有投机时为空。
    cu_seqlens: Optional[torch.Tensor]
    # 上一步每个请求接受的草稿数。没有投机时为空。
    num_accepted_tokens: Optional[torch.Tensor]
    # 每个请求最多的草稿行数。0 表示没有投机，每一行就是一个请求。
    max_draft_tokens: int


class TritonKDADecodeBackend(DecodeAttentionBackend[KDAAttConfig, NativeKDADecodeMetadata, KDAAttInputs]):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: KDAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.max_decode_rows_per_request = build_info.max_decode_rows_per_request
        self.dynamic_verify = build_info.dynamic_verify

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NativeKDADecodeMetadata:
        """native decode：每个请求占 max_draft_tokens + 1 个连续 SSM 槽。"""
        from lightllm.common.attention.kernels.gdn.mtp_state_params import (
            build_dynamic_mtp_linear_att_state_params,
        )

        req, rows = infer_state.b_req_idx, self.max_decode_rows_per_request
        if rows == 1:
            return NativeKDADecodeMetadata(
                conv_idx=req,
                ssm_idx=req,
                cu_seqlens=None,
                num_accepted_tokens=None,
                max_draft_tokens=0,
            )

        # 接受下标由该角色的 recurrent state 持有，每步原地更新。
        indexes = [
            state.mtp_state_index
            for state in infer_state.att_state_manager.get_bounded_attention_states(self.role)
            if getattr(state, "mtp_state_index", None) is not None
            and state.get_state_type().startswith(("gdn", "kda"))
            and state.get_state_type().startswith(("gdn", "kda"))
        ]
        assert len(indexes) == 1, "speculative recurrent decode needs this role's mtp_state_index"
        accepted_index = indexes[0]
        if self.dynamic_verify:
            cu, conv_idx, accepted = build_dynamic_mtp_linear_att_state_params(
                b_req_idx=req,
                b_mtp_index=infer_state.b_mtp_index,
                req_to_mtp_state_index=accepted_index,
                hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID,
            )
        else:
            assert infer_state.batch_size % rows == 0, (
                "KDA fixed-layout decode requires batch_size to be divisible by max_draft_tokens + 1, "
                f"got batch_size={infer_state.batch_size}, max_draft_tokens={rows - 1}."
            )
            cu = torch.arange(0, infer_state.batch_size + 1, rows, dtype=torch.int32, device=req.device)
            conv_idx = req.view(-1, rows)[:, 0].contiguous()
            accepted = accepted_index[conv_idx] + 1
        offsets = torch.arange(rows, device=req.device, dtype=req.dtype).view(1, rows)
        ssm_idx = (conv_idx * rows).view(-1, 1) + offsets
        return NativeKDADecodeMetadata(
            conv_idx=conv_idx,
            ssm_idx=ssm_idx,
            cu_seqlens=cu,
            num_accepted_tokens=accepted,
            max_draft_tokens=rows - 1,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NativeKDADecodeMetadata,
        att_inputs: KDAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [rows, num_heads, head_dim]; update the conv and SSM states in place."""
        from lightllm.common.attention.kernels.gdn.third_party_fla.ops.kda_decode import (
            fused_recurrent_kda,
        )

        config = self.att_config
        hidden = config.num_heads * config.head_dim
        mixed_qkv = (
            mtp_conv_update(
                att_inputs=att_inputs,
                conv_idx=att_metadata.conv_idx,
                max_draft_tokens=att_metadata.max_draft_tokens,
                num_accepted_tokens=att_metadata.num_accepted_tokens,
                cu_seqlens=att_metadata.cu_seqlens,
            )
            if att_metadata.max_draft_tokens > 0
            else conv_update(att_inputs=att_inputs, conv_idx=att_metadata.conv_idx)
        )
        q, k, v = mixed_qkv.split(hidden, dim=-1)
        shape = (1, -1) if att_metadata.max_draft_tokens > 0 else (-1, 1)
        fused_recurrent_kda(
            q=q.view(*shape, config.num_heads, config.head_dim),
            k=k.view(*shape, config.num_heads, config.head_dim),
            v=v.view(*shape, config.num_heads, config.head_dim),
            raw_gate=att_inputs.raw_gate.view(*shape, hidden),
            raw_beta=att_inputs.raw_beta.view(*shape, config.num_heads),
            a_log=att_inputs.A_log,
            gate_bias=att_inputs.dt_bias,
            initial_state=att_inputs.ssm_states,
            lower_bound=config.gate_lower_bound,
            inplace_final_state=True,
            ssm_state_indices=att_metadata.ssm_idx,
            cu_seqlens=att_metadata.cu_seqlens,
            num_accepted_tokens=att_metadata.num_accepted_tokens,
            out=out.view(*shape, config.num_heads, config.head_dim),
        )
        return out
