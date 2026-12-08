"""GDN replay Triton decode。历史追加到 replay state。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from lightllm.common.attention.backend import AttentionBuildInfo, DecodeAttentionBackend
from .. import GDNAttConfig, GDNAttInputs
from ..utils import mtp_conv, split_qkv, update_conv_and_pack_decode_inputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class ReplayDecodeMetadata:
    """Replay decode 按请求分组之后的行。每个请求一个 SSM 槽。"""

    # 每个请求的 conv 状态槽。没有投机时等于该行的请求编号。
    conv_idx: torch.Tensor
    # 每个请求的 SSM 状态槽，形状 [requests]。
    ssm_idx: torch.Tensor
    # 每个请求的行范围，int32 累积偏移。replay 始终有它。
    cu_seqlens: torch.Tensor
    # 上一步每个请求接受的草稿数。没有投机时为空。
    num_accepted_tokens: Optional[torch.Tensor]
    # 每个请求最多的草稿行数。0 表示没有投机，每一行就是一个请求。
    max_draft_tokens: int


class ReplayGDNDecodeBackend(DecodeAttentionBackend[GDNAttConfig, ReplayDecodeMetadata, GDNAttInputs]):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: GDNAttConfig,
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
    def create_att_metadata(self, infer_state: InferStateInfo) -> ReplayDecodeMetadata:
        """replay decode：每个请求一个 SSM 槽，并始终带上行偏移。"""
        from lightllm.common.attention.kernels.gdn.mtp_state_params import (
            build_dynamic_mtp_linear_att_state_params,
        )

        req, rows = infer_state.b_req_idx, self.max_decode_rows_per_request
        if rows == 1:
            return ReplayDecodeMetadata(
                conv_idx=req,
                ssm_idx=req,
                cu_seqlens=torch.arange(req.numel() + 1, dtype=torch.int32, device=req.device),
                num_accepted_tokens=None,
                max_draft_tokens=0,
            )

        # 接受下标由该角色的 recurrent state 持有，每步原地更新。
        indexes = [
            state.mtp_state_index
            for state in infer_state.att_state_manager.get_bounded_attention_states(self.role)
            if getattr(state, "mtp_state_index", None) is not None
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
                "GDN fixed-layout decode requires batch_size to be divisible by max_draft_tokens + 1, "
                f"got batch_size={infer_state.batch_size}, max_draft_tokens={rows - 1}."
            )
            cu = torch.arange(0, infer_state.batch_size + 1, rows, dtype=torch.int32, device=req.device)
            conv_idx = req.view(-1, rows)[:, 0].contiguous()
            accepted = accepted_index[conv_idx] + 1
        return ReplayDecodeMetadata(
            conv_idx=conv_idx,
            ssm_idx=conv_idx,
            cu_seqlens=cu,
            num_accepted_tokens=accepted,
            max_draft_tokens=rows - 1,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: ReplayDecodeMetadata,
        att_inputs: GDNAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """填充并返回 out，形状 [rows, num_v_heads, v_head_dim]。更新 conv，并把历史追加到 replay state。

        每层都读这一步开始时的游标；最后一个模型层的调用才会推进游标。
        """
        from lightllm.common.attention.kernels.gdn.replayssm.replay_gdn import replay

        config = self.att_config
        assert (
            att_inputs.replay_state is not None and att_inputs.logical_layer_id is not None
        ), "replay decode needs replay_state"
        if att_metadata.max_draft_tokens == 0:
            query, key, value, a, b = update_conv_and_pack_decode_inputs(
                att_config=config,
                att_inputs=att_inputs,
                conv_idx=att_metadata.conv_idx,
            )
        else:
            query, key, value = split_qkv(
                att_config=config,
                mixed_qkv=mtp_conv(att_config=config, att_inputs=att_inputs, att_metadata=att_metadata),
            )
            a, b = att_inputs.a, att_inputs.b
        query = query.view(-1, config.num_k_heads, config.k_head_dim)
        key = key.view(-1, config.num_k_heads, config.k_head_dim)
        value = value.view(-1, config.num_v_heads, config.v_head_dim)

        state = att_inputs.replay_state
        replay(
            state,
            state.storage_layer(att_inputs.logical_layer_id),
            query,
            key,
            value,
            a,
            b,
            att_inputs.A_log,
            att_inputs.dt_bias,
            att_metadata.conv_idx,
            att_metadata.cu_seqlens,
            out=out.view(value.shape),
        )
        state.finish_decode_token(att_inputs.logical_layer_id, att_metadata.conv_idx, att_metadata.cu_seqlens)
        return out
