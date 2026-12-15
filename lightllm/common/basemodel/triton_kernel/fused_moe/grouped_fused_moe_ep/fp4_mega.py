import os
import torch
from typing import Any, Dict, Optional

from lightllm.distributed import dist_group_manager
from lightllm.utils.device_utils import is_sm100_gpu

from .deepgemm import HAS_DEEPGEMM, deep_gemm

_MEGA_MOE_STATES: Dict[tuple, Dict[str, Any]] = {}


def align_mega_moe_intermediate(intermediate_size: int) -> int:
    """Align intermediate_size to 512 so inter/32 is 16-byte TMA-aligned and 2*inter is 128-aligned."""
    return ((int(intermediate_size) + 511) // 512) * 512


def use_sm100_mega_moe(quant_method: Any) -> bool:
    return (
        quant_method is not None
        and is_sm100_gpu()
        and getattr(quant_method, "method_name", None) == "fp4fp8-b32-deepgemm"
    )


def _pad_weights_for_mega_moe(
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
):
    num_local_experts, two_inter, half_hidden = w13_q.shape
    inter_orig = two_inter // 2
    inter_pad = align_mega_moe_intermediate(inter_orig)
    hidden = half_hidden * 2
    if inter_pad == inter_orig:
        return (w13_q, w13_sf), (w2_q, w2_sf), inter_pad

    device = w13_q.device
    w13_q_pad = torch.zeros((num_local_experts, 2 * inter_pad, half_hidden), dtype=w13_q.dtype, device=device)
    w13_q_pad[:, :inter_orig, :].copy_(w13_q[:, :inter_orig, :])
    w13_q_pad[:, inter_pad : inter_pad + inter_orig, :].copy_(w13_q[:, inter_orig:, :])

    w13_sf_k = w13_sf.shape[2]
    w13_sf_pad = (
        torch.full((num_local_experts, w13_sf_k, 2 * inter_pad), 0x7F7F7F7F, dtype=torch.int32, device=device)
        .transpose(-2, -1)
    )
    w13_sf_pad[:, :inter_orig, :].copy_(w13_sf[:, :inter_orig, :])
    w13_sf_pad[:, inter_pad : inter_pad + inter_orig, :].copy_(w13_sf[:, inter_orig:, :])

    w2_q_pad = torch.zeros((num_local_experts, hidden, inter_pad // 2), dtype=w2_q.dtype, device=device)
    w2_q_pad[:, :, : inter_orig // 2].copy_(w2_q)

    w2_sf_pad_k = inter_pad // 128
    w2_sf_pad = (
        torch.full((num_local_experts, w2_sf_pad_k, hidden), 0x7F7F7F7F, dtype=torch.int32, device=device)
        .transpose(-2, -1)
    )
    w2_sf_pad[:, :, : w2_sf.shape[2]].copy_(w2_sf)

    return (w13_q_pad, w13_sf_pad), (w2_q_pad, w2_sf_pad), inter_pad


def prepare_mega_moe_weights(w13: Any, w2: Any) -> Dict[str, Any]:
    state = getattr(w13, "_mega_moe_state", None)
    if state is not None and "weight_cache" in state:
        return state
    if not (HAS_DEEPGEMM and hasattr(deep_gemm, "transform_weights_for_mega_moe")):
        raise RuntimeError("deep_gemm does not provide transform_weights_for_mega_moe")

    w13_q, w13_sf = w13.weight, w13.weight_scale
    w2_q, w2_sf = w2.weight, w2.weight_scale
    num_local_experts = int(w13_q.shape[0])
    hidden = int(w13_q.shape[2] * 2)
    device = w13_q.device

    l1_in, l2_in, inter_pad = _pad_weights_for_mega_moe(w13_q, w13_sf, w2_q, w2_sf)
    l1_weights, l2_weights = deep_gemm.transform_weights_for_mega_moe(l1_in, l2_in)
    stats = torch.zeros((num_local_experts,), device=device, dtype=torch.int32)
    state = {
        "weight_cache": (l1_weights, l2_weights),
        "stats": stats,
        "num_local_experts": num_local_experts,
        "inter_pad": inter_pad,
        "hidden": hidden,
    }
    w13._mega_moe_state = state

    if os.getenv("LIGHTLLM_MEGA_MOE_RELEASE_RAW_WEIGHTS", "1").strip() != "0":
        for t in (w13_q, w13_sf, w2_q, w2_sf):
            if t is not None and t.untyped_storage().size() > 0:
                t.untyped_storage().resize_(0)

    return state


def mega_moe_impl(
    hidden_states: torch.Tensor,
    w13: Any,
    w2: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_method: Any,
    *,
    num_experts: Optional[int] = None,
    activation_clamp: Optional[float] = None,
):
    if not (HAS_DEEPGEMM and hasattr(deep_gemm, "fp8_fp4_mega_moe")):
        raise RuntimeError("deep_gemm does not provide fp8-fp4 Mega MoE kernel")

    from deep_gemm.utils import per_token_cast_to_fp8

    state = getattr(w13, "_mega_moe_state", None)
    if state is None:
        state = prepare_mega_moe_weights(w13, w2)

    l1_weights, l2_weights = state["weight_cache"]
    stats = state["stats"]
    inter_pad = state["inter_pad"]
    hidden = state["hidden"]
    num_topk = int(topk_ids.shape[1])

    buffer = None
    get_buf = getattr(dist_group_manager, "get_or_create_mega_moe_buffer", None)
    if get_buf is not None and num_experts is not None:
        buffer = get_buf(
            num_experts=num_experts,
            num_topk=num_topk,
            hidden=hidden,
            moe_intermediate_size=inter_pad,
        )
    if buffer is None:
        buffer = getattr(dist_group_manager, "ep_mega_moe_buffer", None)
    if buffer is None:
        raise RuntimeError("SM100 Mega MoE requires dist_group_manager.ep_mega_moe_buffer to be initialized")

    num_tokens = hidden_states.shape[0]
    max_chunk = int(buffer.num_max_tokens_per_rank)
    output = torch.empty_like(hidden_states)

    if num_tokens <= max_chunk:
        qinput_tensor = per_token_cast_to_fp8(
            hidden_states,
            use_ue8m0=True,
            gran_k=quant_method.block_size,
            use_packed_ue8m0=True,
        )
        buffer.x[:num_tokens].copy_(qinput_tensor[0])
        buffer.x_sf[:num_tokens].copy_(qinput_tensor[1])
        buffer.topk_idx[:num_tokens].copy_(topk_ids)
        buffer.topk_weights[:num_tokens].copy_(topk_weights)
        deep_gemm.fp8_fp4_mega_moe(
            output,
            l1_weights,
            l2_weights,
            buffer,
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=activation_clamp,
        )
        return output

    for start in range(0, num_tokens, max_chunk):
        end = min(start + max_chunk, num_tokens)
        n = end - start
        qinput_tensor = per_token_cast_to_fp8(
            hidden_states[start:end],
            use_ue8m0=True,
            gran_k=quant_method.block_size,
            use_packed_ue8m0=True,
        )
        buffer.x[:n].copy_(qinput_tensor[0])
        buffer.x_sf[:n].copy_(qinput_tensor[1])
        buffer.topk_idx[:n].copy_(topk_ids[start:end])
        buffer.topk_weights[:n].copy_(topk_weights[start:end])
        deep_gemm.fp8_fp4_mega_moe(
            output[start:end],
            l1_weights,
            l2_weights,
            buffer,
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=activation_clamp,
        )
    return output
