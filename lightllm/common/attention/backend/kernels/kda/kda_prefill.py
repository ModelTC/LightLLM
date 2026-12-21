# SPDX-License-Identifier: Apache-2.0
"""KDA chunked prefill. Triton and FlashKDA each have their own entry and update the step's SSM states."""

from typing import Callable, Optional

import torch

from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.kda import chunk_kda_with_fused_gate
from lightllm.common.attention.backend.kernels.kda.kda_state_io import gather_kda_state, scatter_kda_state


def triton_kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float,
    qk_normalized: bool,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return the Triton chunk output [1, tokens, heads, dim], written into out when given."""
    finished = _finished_kda_prefill(q=q, v=v, out=out)
    if finished is not None:
        return finished
    output, final_state = chunk_kda_with_fused_gate(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        beta=raw_beta.float().sigmoid(),
        A_log=A_log,
        g_bias=g_bias,
        initial_state=ssm_states[state_indices],
        output_final_state=True,
        use_qk_l2norm_in_kernel=not qk_normalized,
        qk_normalized=qk_normalized,
        cu_seqlens=cu_seqlens,
        safe_gate=True,
        lower_bound=lower_bound,
        out=out,
    )
    ssm_states[state_indices] = final_state.to(ssm_states.dtype, copy=False)
    return output


def flash_kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float,
    flash_kda_fwd: Callable,
    qk_normalized: bool,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return the FlashKDA output [1, tokens, heads, dim]. q and k are raw; FlashKDA normalizes them."""
    finished = _finished_kda_prefill(q=q, v=v, out=out)
    if finished is not None:
        return finished
    assert not qk_normalized, "FlashKDA requires raw Q/K because it applies L2 normalization internally"
    assert cu_seqlens.dtype == torch.int64
    if out is None:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
    state = gather_kda_state(ssm_states, state_indices)
    final_state = torch.empty_like(state)
    flash_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=raw_g,
        # FlashKDA needs contiguous inputs; layers pass beta as a column slice of their fused projection.
        beta=raw_beta.contiguous(),
        scale=q.shape[-1] ** -0.5,
        out=out,
        A_log=A_log.reshape(-1).float(),
        dt_bias=g_bias.reshape(q.shape[2], q.shape[3]).float(),
        lower_bound=lower_bound,
        initial_state=state,
        final_state=final_state,
        cu_seqlens=cu_seqlens,
    )
    scatter_kda_state(final_state, ssm_states, state_indices, cu_seqlens)
    return out


def _finished_kda_prefill(q: torch.Tensor, v: torch.Tensor, out: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Return the step output when there are no tokens. A provided out must be contiguous and shaped like v."""
    if out is not None:
        assert (
            out.shape == v.shape and out.dtype == v.dtype and out.is_contiguous()
        ), "out must be contiguous, shaped like v"
    if q.shape[1] == 0:
        return torch.empty_like(v, memory_format=torch.contiguous_format) if out is None else out
    return None
