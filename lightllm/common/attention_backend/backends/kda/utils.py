"""KDA backends 共用的辅助函数。"""

from __future__ import annotations

import torch

from . import KDAAttInputs


def conv_update(att_inputs: KDAAttInputs, conv_idx: torch.Tensor) -> torch.Tensor:
    """没有投机时更新 conv，返回 conv 之后的 mixed_qkv。"""
    from lightllm.common.attention_backend.kernels.gdn.causal_conv1d import causal_conv1d_update

    return causal_conv1d_update(
        x=att_inputs.mixed_qkv,
        conv_state=att_inputs.conv_states,
        weight=att_inputs.conv_weight,
        bias=None,
        activation="silu",
        conv_state_indices=conv_idx,
    )


def mtp_conv_update(
    att_inputs: KDAAttInputs,
    conv_idx: torch.Tensor,
    max_draft_tokens: int,
    num_accepted_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """按投机步更新 conv，返回 conv 之后的 mixed_qkv。"""
    from lightllm.common.attention_backend.kernels.gdn.causal_conv1d_mtp import (
        causal_conv1d_update,
    )

    return causal_conv1d_update(
        x=att_inputs.mixed_qkv,
        conv_state=att_inputs.conv_states,
        weight=att_inputs.conv_weight,
        mtp_step=max_draft_tokens,
        bias=None,
        activation="silu",
        conv_state_indices=conv_idx,
        num_accepted_tokens=num_accepted_tokens,
        query_start_loc=cu_seqlens,
    )
