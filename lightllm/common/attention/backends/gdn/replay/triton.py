"""GDN replay. Prefill inherits the native Triton prefill; decode appends history instead of updating SSM."""

from __future__ import annotations

from typing import Optional

import torch

from lightllm.common.attention.backend import TensorAllocator
from .. import GDNAttInputs, _split_qkv
from ..native.triton import (
    RecurrentDecodeMetadata,
    TritonGDNDecodeBackend,
    TritonGDNPrefillBackend,
    _mtp_conv,
    _update_conv_and_pack_decode_inputs,
)


class ReplayGDNPrefillBackend(TritonGDNPrefillBackend):
    """Prefill over replay state. The computation is the native Triton prefill."""

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "replay_gdn_prefill"

    @property
    def phase(self) -> str:
        return "prefill"

    use_ssm_replay = True


class ReplayGDNDecodeBackend(TritonGDNDecodeBackend):
    # --- 属性 ---
    @property
    def name(self) -> str:
        return "replay_gdn_decode"

    @property
    def phase(self) -> str:
        return "decode"

    use_ssm_replay = True

    # --- 功能函数 ---
    def forward(
        self,
        att_metadata: RecurrentDecodeMetadata,
        att_inputs: GDNAttInputs,
        *,
        out: torch.Tensor,
        alloc_func: TensorAllocator = torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [rows, num_v_heads, v_head_dim]; update the conv state and append history.

        Every model layer reads the cursors of the step's start; the last model layer's call advances them.
        """
        from lightllm.common.attention.kernels.gdn.replayssm.replay_gdn import replay

        config = self.att_config
        assert (
            att_inputs.replay_state is not None and att_inputs.logical_layer_id is not None
        ), "replay decode needs replay_state"
        if att_metadata.max_draft_tokens == 0:
            query, key, value, a, b = _update_conv_and_pack_decode_inputs(config, att_inputs, att_metadata.conv_idx)
        else:
            query, key, value = _split_qkv(config, _mtp_conv(config, att_inputs, att_metadata))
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
