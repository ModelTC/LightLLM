"""GDN backends 共用的辅助函数。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import GDNAttConfig, GDNAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

    from .native.triton_decode import NativeDecodeMetadata
    from .replay.triton_decode import ReplayDecodeMetadata


def mtp_state_index(infer_state: "InferStateInfo", role: str) -> torch.Tensor:
    """这个 role 的接受下标。循环状态每步原地更新它。GDN 和 KDA 的投机 decode 共用。"""
    indexes = [
        state.mtp_state_index
        for state in infer_state.att_state_manager.get_bounded_attention_states(role=role)
        if getattr(state, "mtp_state_index", None) is not None and state.get_state_type().startswith(("gdn", "kda"))
    ]
    assert len(indexes) == 1, "speculative recurrent decode needs this role's mtp_state_index"
    return indexes[0]


def fixed_linear_decode_rows(
    infer_state: "InferStateInfo",
    rows: int,
    accepted_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """固定行数的投机 decode。返回 b1_cu_q_seq_len、b_conv_buffer_idx、b_num_accepted_tokens。

    每个请求取第一行的请求号作为 conv 槽。接受数是该请求记下的下标再加一。
    """
    batch_size = infer_state.batch_size
    req = infer_state.b_req_idx
    assert batch_size % rows == 0, (
        "fixed-layout decode requires batch_size to be divisible by the rows per request, "
        f"got batch_size={batch_size}, rows={rows}"
    )
    b1_cu_q_seq_len = torch.arange(
        start=0,
        end=batch_size + 1,
        step=rows,
        dtype=torch.int32,
        device=req.device,
    )
    b_conv_buffer_idx = req.view(-1, rows)[:, 0].contiguous()
    b_num_accepted_tokens = accepted_index[b_conv_buffer_idx] + 1
    return b1_cu_q_seq_len, b_conv_buffer_idx, b_num_accepted_tokens


def split_qkv(
    att_config: GDNAttConfig,
    mixed_qkv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把 conv 之后的 mixed_qkv 按 q、k、v 切开。

    q、k 各占 num_k_heads * k_head_dim，v 占 num_v_heads * v_head_dim。
    """
    key_dim = att_config.num_k_heads * att_config.k_head_dim
    value_dim = att_config.num_v_heads * att_config.v_head_dim
    query, key, value = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
    return query, key, value


def update_conv_and_pack_decode_inputs(
    att_config: GDNAttConfig,
    att_inputs: GDNAttInputs,
    conv_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合更新 conv state，并打包 q、k、v 和两个门，不单独落一份 conv 之后的 qkv。"""
    from lightllm.common.attention_backend.kernels.gdn.gdn_decode_pack import (
        conv_pack_gdn_decode_inputs,
    )

    return conv_pack_gdn_decode_inputs(
        att_inputs.mixed_qkv,
        att_inputs.a,
        att_inputs.b,
        att_inputs.conv_states,
        att_inputs.conv_weight,
        att_inputs.conv_bias,
        conv_idx,
        att_config.activation,
        att_config.conv_kernel_size,
        att_config.num_k_heads,
        att_config.k_head_dim,
        att_config.num_v_heads,
        att_config.v_head_dim,
    )


def mtp_conv(
    att_config: GDNAttConfig,
    att_inputs: GDNAttInputs,
    att_metadata: NativeDecodeMetadata | ReplayDecodeMetadata,
) -> torch.Tensor:
    """按投机步更新 conv，返回 conv 之后的 mixed_qkv。"""
    from lightllm.common.attention_backend.kernels.gdn.causal_conv1d_mtp import (
        causal_conv1d_update,
    )

    return causal_conv1d_update(
        att_inputs.mixed_qkv,
        att_inputs.conv_states,
        att_inputs.conv_weight,
        mtp_step=att_metadata.max_draft_tokens,
        bias=att_inputs.conv_bias,
        activation=att_config.activation,
        conv_state_indices=att_metadata.b_conv_buffer_idx,
        num_accepted_tokens=att_metadata.b_num_accepted_tokens,
        query_start_loc=att_metadata.b1_cu_q_seq_len,
    )
