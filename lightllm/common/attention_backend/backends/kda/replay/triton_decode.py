"""KDA replay Triton decode。历史追加到 replay state。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention_backend.backend import AttentionBuildInfo, DecodeAttentionBackend
from .. import KDAAttConfig, KDAAttInputs
from ..utils import conv_update, mtp_conv_update

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class ReplayKDADecodeMetadata:
    """Replay decode 按请求分组之后的行。每个请求一个 SSM 槽。"""

    # 每个请求的 conv 状态槽。没有投机时等于该行的请求编号。
    b_conv_buffer_idx: torch.Tensor
    # 每个请求的 SSM 状态槽，形状 [requests]。
    b_ssm_buffer_idx: torch.Tensor
    # 每个请求的行范围，int32 累积偏移。
    b1_cu_q_seq_len: torch.Tensor
    # 上一步每个请求接受的草稿数。没有投机时为空。
    b_num_accepted_tokens: Optional[torch.Tensor]
    # 每个请求最多的草稿行数。0 表示没有投机，每一行就是一个请求。
    max_draft_tokens: int


class ReplayKDADecodeBackend(DecodeAttentionBackend[KDAAttConfig, ReplayKDADecodeMetadata, KDAAttInputs]):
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

    def create_att_metadata(self, infer_state: InferStateInfo) -> ReplayKDADecodeMetadata:
        """replay decode：每个请求一个 SSM 槽，并始终带上行偏移。"""
        from lightllm.common.attention_backend.backends.gdn.utils import fixed_linear_decode_rows, mtp_state_index
        from lightllm.common.attention_backend.kernels.gdn.mtp_state_params import (
            build_dynamic_mtp_linear_att_state_params,
        )

        req, rows = infer_state.b_req_idx, self.max_decode_rows_per_request
        if rows == 1:
            return ReplayKDADecodeMetadata(
                b_conv_buffer_idx=req,
                b_ssm_buffer_idx=req,
                b1_cu_q_seq_len=torch.arange(end=req.numel() + 1, dtype=torch.int32, device=req.device),
                b_num_accepted_tokens=None,
                max_draft_tokens=0,
            )

        accepted_index = mtp_state_index(infer_state=infer_state, role=self.role)
        if self.dynamic_verify:
            b1_cu_q_seq_len, b_conv_buffer_idx, b_num_accepted_tokens = build_dynamic_mtp_linear_att_state_params(
                b_req_idx=req,
                b_mtp_index=infer_state.b_mtp_index,
                req_to_mtp_state_index=accepted_index,
                hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID,
            )
        else:
            b1_cu_q_seq_len, b_conv_buffer_idx, b_num_accepted_tokens = fixed_linear_decode_rows(
                infer_state=infer_state,
                rows=rows,
                accepted_index=accepted_index,
            )
        return ReplayKDADecodeMetadata(
            b_conv_buffer_idx=b_conv_buffer_idx,
            b_ssm_buffer_idx=b_conv_buffer_idx,
            b1_cu_q_seq_len=b1_cu_q_seq_len,
            b_num_accepted_tokens=b_num_accepted_tokens,
            max_draft_tokens=rows - 1,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: ReplayKDADecodeMetadata,
        att_inputs: KDAAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [rows, num_heads, head_dim]; update the conv state and append history.

        Every model layer reads the cursors of the step's start; the last model layer's call advances them.
        """
        from lightllm.common.attention_backend.kernels.kda.replay_kda import replay

        config = self.att_config
        hidden = config.num_heads * config.head_dim
        mixed_qkv = (
            mtp_conv_update(
                att_inputs=att_inputs,
                conv_idx=att_metadata.b_conv_buffer_idx,
                max_draft_tokens=att_metadata.max_draft_tokens,
                num_accepted_tokens=att_metadata.b_num_accepted_tokens,
                cu_seqlens=att_metadata.b1_cu_q_seq_len,
            )
            if att_metadata.max_draft_tokens > 0
            else conv_update(att_inputs=att_inputs, conv_idx=att_metadata.b_conv_buffer_idx)
        )
        q, k, v = (x.view(-1, config.num_heads, config.head_dim) for x in mixed_qkv.split(hidden, dim=-1))
        state = att_inputs.replay_state
        layer = state.storage_layer(att_inputs.logical_layer_id)
        replay(
            state_ssm=state.ssm_state[layer],
            state_keys=state.keys[layer],
            state_deltas=state.deltas[layer],
            state_gates=state.gates[layer],
            state_raw_keys=state.raw_keys[layer],
            state_raw_values=state.raw_values[layer],
            state_betas=state.betas[layer],
            state_cursors=state.cursors,
            state_tile_sync_mark=state.tile_sync_mark,
            q=q,
            k=k,
            v=v,
            a=att_inputs.raw_gate.reshape(-1, hidden),
            b=att_inputs.raw_beta.reshape(-1, config.num_heads),
            a_log=att_inputs.A_log,
            bias=att_inputs.dt_bias,
            reqs=att_metadata.b_conv_buffer_idx,
            cu_seqlens=att_metadata.b1_cu_q_seq_len,
            state_verify_width=state.verify_width,
            state_compute_mode=state.compute_mode,
            state_gate_lower_bound=state.gate_lower_bound,
            out=out.view(v.shape),
        )
        state.finish_decode_token(
            att_inputs.logical_layer_id, att_metadata.b_conv_buffer_idx, att_metadata.b1_cu_q_seq_len
        )
        return out
