import os
import torch
import triton
import triton.language as tl
from typing import Any, Dict, Optional

from lightllm.distributed import dist_group_manager
from lightllm.utils.device_utils import is_sm100_gpu

from .deepgemm import HAS_DEEPGEMM, deep_gemm

_MEGA_MOE_STATES: Dict[tuple, Dict[str, Any]] = {}


@triton.jit
def _quant_to_fp8_packed_ue8m0_kernel(
    x_ptr,
    out_x_ptr,
    out_sf_ptr,
    stride_x_m,
    stride_x_k,
    stride_ox_m,
    stride_ox_k,
    stride_sf_m,
    stride_sf_k,
    M,
    K,
    GRAN_K: tl.constexpr,
    GROUPS_PER_PROG: tl.constexpr,
):
    # Each program processes one token row and GROUPS_PER_PROG*4 groups of GRAN_K elements
    # (each 4 consecutive UE8M0 exponents pack into one int32).
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    if pid_m >= M:
        return

    base_pack = pid_b * GROUPS_PER_PROG
    offs_pack = base_pack + tl.arange(0, GROUPS_PER_PROG)  # [P]
    offs_sub = tl.arange(0, 4)  # [4]
    offs_g = offs_pack[:, None] * 4 + offs_sub[None, :]  # [P, 4]
    offs_elem = tl.arange(0, GRAN_K)  # [GRAN_K]
    offs_k = offs_g[:, :, None] * GRAN_K + offs_elem[None, None, :]  # [P, 4, GRAN_K]

    k_mask = offs_k < K
    x_ptrs = x_ptr + pid_m * stride_x_m + offs_k * stride_x_k
    x = tl.load(x_ptrs, mask=k_mask, other=0.0).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x), axis=2), 1e-4)  # [P, 4]
    sf = amax * (1.0 / 448.0)
    bits = sf.to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    sf_ue8m0 = (exp << 23).to(tl.float32, bitcast=True)
    inv_sf = 1.0 / sf_ue8m0

    x_q = (x * inv_sf[:, :, None]).to(tl.float8e4nv)
    ox_ptrs = out_x_ptr + pid_m * stride_ox_m + offs_k * stride_ox_k
    tl.store(ox_ptrs, x_q, mask=k_mask)

    packed = tl.sum(exp << (offs_sub[None, :] * 8), axis=1)  # [P] int32
    sf_mask = offs_pack < (K // (4 * GRAN_K))
    sf_ptrs = out_sf_ptr + pid_m * stride_sf_m + offs_pack * stride_sf_k
    tl.store(sf_ptrs, packed, mask=sf_mask)


def quant_to_fp8_packed_ue8m0_into(
    x: torch.Tensor,
    out_x: torch.Tensor,
    out_sf: torch.Tensor,
    gran_k: int = 32,
) -> None:
    """CUDA-graph-safe fused quantization writing directly into Mega MoE SymmBuffer."""
    m, k = x.shape
    if m == 0:
        return
    pack_stride = 4 * gran_k
    assert k % pack_stride == 0, f"hidden dim {k} must be divisible by {pack_stride}"
    num_packs = k // pack_stride
    # 4 packs = 512 elements per program for gran_k=32 (10 blocks/row for K=5120)
    groups_per_prog = 4 if num_packs % 4 == 0 else (2 if num_packs % 2 == 0 else 1)
    grid = (m, triton.cdiv(num_packs, groups_per_prog))
    _quant_to_fp8_packed_ue8m0_kernel[grid](
        x,
        out_x,
        out_sf,
        x.stride(0),
        x.stride(1),
        out_x.stride(0),
        out_x.stride(1),
        out_sf.stride(0),
        out_sf.stride(1),
        m,
        k,
        GRAN_K=gran_k,
        GROUPS_PER_PROG=groups_per_prog,
        num_warps=4,
    )



def align_mega_moe_intermediate(intermediate_size: int) -> int:
    """Align intermediate_size to 512 so inter/32 is 16-byte TMA-aligned and 2*inter is 128-aligned."""
    return ((int(intermediate_size) + 511) // 512) * 512


def use_sm100_mega_moe(quant_method: Any) -> bool:
    if os.getenv("LIGHTLLM_PREFILL_DISABLE_MEGA_MOE", "0").strip().lower() in ("1", "true", "yes", "on"):
        return False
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

    from lightllm.common.basemodel.cuda_kernel.dsv4_sm103 import (
        is_dsv4_sm103_available,
        mega_moe_pre_dispatch_32,
    )

    use_fused_pre = (
        is_dsv4_sm103_available()
        and quant_method.block_size == 32
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
    )

    if num_tokens <= max_chunk:
        if use_fused_pre:
            mega_moe_pre_dispatch_32(
                hidden_states,
                topk_ids,
                topk_weights,
                buffer.x,
                buffer.x_sf,
                buffer.topk_idx,
                buffer.topk_weights,
            )
        else:
            quant_to_fp8_packed_ue8m0_into(
                hidden_states,
                buffer.x[:num_tokens],
                buffer.x_sf[:num_tokens],
                gran_k=quant_method.block_size,
            )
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
        if use_fused_pre:
            mega_moe_pre_dispatch_32(
                hidden_states[start:end],
                topk_ids[start:end],
                topk_weights[start:end],
                buffer.x,
                buffer.x_sf,
                buffer.topk_idx,
                buffer.topk_weights,
            )
        else:
            quant_to_fp8_packed_ue8m0_into(
                hidden_states[start:end],
                buffer.x[:n],
                buffer.x_sf[:n],
                gran_k=quant_method.block_size,
            )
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
