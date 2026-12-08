"""GDN backends 共用的辅助函数。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import GDNAttConfig, GDNAttInputs

if TYPE_CHECKING:
    from .native.triton_decode import NativeDecodeMetadata
    from .replay.triton_decode import ReplayDecodeMetadata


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
    from lightllm.common.attention.kernels.gdn.gdn_decode_pack import (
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
    from lightllm.common.attention.kernels.gdn.causal_conv1d_mtp import (
        causal_conv1d_update,
    )

    return causal_conv1d_update(
        att_inputs.mixed_qkv,
        att_inputs.conv_states,
        att_inputs.conv_weight,
        mtp_step=att_metadata.max_draft_tokens,
        bias=att_inputs.conv_bias,
        activation=att_config.activation,
        conv_state_indices=att_metadata.conv_idx,
        num_accepted_tokens=att_metadata.num_accepted_tokens,
        query_start_loc=att_metadata.cu_seqlens,
    )
