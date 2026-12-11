"""Kimi Delta Attention (KDA) linear attention: a causal depthwise conv followed by a delta rule with
per-channel gates (GLM-5-Next's linear layers).

Like GDN, KDA keeps per-request recurrent state (conv and SSM) that backends update in place; the caller
owns it and supplies each model layer's views, so a forward runs exactly once per step and model layer.
"""

from dataclasses import dataclass
from typing import Optional

import torch

from .. import require_positive


@dataclass(frozen=True)
class KDAAttConfig:
    """Shared fields of a KDA attention, per rank.

    q, k and v each have num_heads heads of head_dim; conv_kernel_size is the conv width. Decay gates
    are clamped below at gate_lower_bound. state_draft_capacity is the speculative depth of the state layout.
    ssm_dtype is the dtype of the SSM state. NativeKDAAttConfig and ReplayKDAAttConfig are the two SSM
    layouts the registry selects.
    """

    num_heads: int
    head_dim: int
    conv_kernel_size: int
    gate_lower_bound: float
    dtype: torch.dtype
    state_draft_capacity: int = 0
    ssm_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        require_positive(self, "num_heads", "head_dim", "conv_kernel_size")
        if self.state_draft_capacity < 0:
            raise ValueError("state_draft_capacity must be >= 0")


@dataclass(frozen=True)
class NativeKDAAttConfig(KDAAttConfig):
    """KDA over native SSM state: state_draft_capacity + 1 slots per request."""


@dataclass(frozen=True)
class ReplayKDAAttConfig(KDAAttConfig):
    """KDA over SSM replay state: one SSM slot per request. Decode appends history to replay_state."""


@dataclass(frozen=True)
class KDAAttInputs:
    """Operands of one KDA attention call, in token (prefill) or row (decode) order.

    mixed_qkv is [tokens, 3 * num_heads * head_dim] before the conv; raw_gate [tokens, num_heads *
    head_dim] and raw_beta [tokens, num_heads] are the raw decay and beta inputs. conv_weight is the
    merged q/k/v conv weight, A_log and dt_bias the gate parameters. conv_states and ssm_states are this
    attention's state views, updated in place; a SSM replay decode appends history through replay_state
    instead of ssm_states. logical_layer_id is the model layer index into that storage.
    """

    mixed_qkv: torch.Tensor
    raw_gate: torch.Tensor
    raw_beta: torch.Tensor
    conv_weight: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    conv_states: torch.Tensor
    ssm_states: Optional[torch.Tensor] = None
    replay_state: Optional[object] = None
    logical_layer_id: Optional[int] = None
