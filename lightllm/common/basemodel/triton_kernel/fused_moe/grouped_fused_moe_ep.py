"""Fused MoE kernel."""

import torch
import triton
import triton.language as tl
from typing import Any, Callable, Dict, List, Optional, Tuple
from lightllm.distributed import dist_group_manager
from lightllm.common.quantization.humming import HUMMING_QUANT_METHODS
from lightllm.common.quantization.w8a8 import FP8_MOE_B32_QUANT_METHOD
from lightllm.common.quantization.deepgemm import MXFP8_MOE_QUANT_METHOD
from lightllm.common.quantization.flashinfer_fp4_moe import FLASHINFER_SM90_FP4_MOE_METHODS
from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_gemm_kernel import expanded_grouped_fp8_gemm
from lightllm.utils.log_utils import init_logger
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_fwd,
    silu_and_mul_quant_fp8,
    silu_and_mul_quant_fp8_out,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul_mix_quant_ep import (
    silu_and_mul_masked_post_quant_fwd,
)
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    lightllm_per_token_group_quant_fp8,
    per_token_group_quant_fp8,
    tma_align_input_scale,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_reduce_decode_output,
    ep_aligned_expert_offsets,
    ep_build_m_indices,
    ep_compact_metadata,
    ep_gather_chunk,
    ep_zero_padding,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.ep_balance import PrefillEPBalanceCounters
from lightllm.utils.envs_utils import (
    get_deepep_num_max_dispatch_tokens_per_rank_prefill,
    get_deepep_num_max_dispatch_tokens_per_rank_decode,
)
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneKernelType, autotune
from lightllm.utils.device_utils import is_sm90_gpu, is_sm100_gpu
from lightllm.utils.sgl_utils import HAS_SGL_KERNEL
from lightllm.utils.tensor_buffer_manager import TensorBufferManager

logger = init_logger(__name__)
GROUP32_EP_METHODS = HUMMING_QUANT_METHODS | {FP8_MOE_B32_QUANT_METHOD, MXFP8_MOE_QUANT_METHOD}
SUPPORTED_EP_EXPERT_DTYPES = (
    GROUP32_EP_METHODS | {"fp8w8a8-b128-deepgemm", "fp4fp8-b32-deepgemm"} | FLASHINFER_SM90_FP4_MOE_METHODS
)


try:
    from deep_ep import Buffer, EventOverlap
    import deep_gemm

    HAS_DEEPGEMM = True
except:
    logger.warning("no deepep or deep_gemm")
    HAS_DEEPGEMM = False


def get_ep_num_sms() -> int:
    return getattr(dist_group_manager, "ep_num_sms", None) or 0


def deepep_v2_decode_dispatch(
    hidden_states, topk_idx, topk_weights, num_experts, block_size_k=128, mxfp8_deepgemm=False
):
    buffer = dist_group_manager.ep_buffer
    # DP ranks may have different local batch sizes. This collective capacity
    # must be identical on every rank, including CUDA graph replays.
    capacity = get_deepep_num_max_dispatch_tokens_per_rank_decode()
    group32 = block_size_k == 32
    qinput = per_token_group_quant_fp8(hidden_states, block_size_k, use_ue8m0_scales=group32 or is_sm100_gpu())
    # Compute-stream ownership lets CUDA Graph reuse receive storage across layers.
    recv_x, _, recv_weights, handle, _ = buffer.dispatch(
        qinput,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        num_max_tokens_per_rank=capacity,
        expert_alignment=32 if group32 and not mxfp8_deepgemm else deep_gemm.get_mk_alignment_for_contiguous_layout(),
        do_expand=True,
        do_zero_padding=True,
        use_tma_aligned_col_major_sf=True,
        do_cpu_sync=False,
        do_handle_copy=False,
        async_with_compute_stream=False,
        allocate_on_comm_stream=False,
        num_sms=get_ep_num_sms(),
    )
    return recv_x, handle.psum_num_recv_tokens_per_expert, (handle, recv_weights)


def deepep_v2_decode_combine(gemm_out, handle):
    native_handle, recv_weights = handle
    dense, metadata = ep_reduce_decode_output(
        gemm_out,
        recv_weights,
        native_handle.recv_src_metadata,
        native_handle.psum_num_recv_tokens_per_scaleup_rank[-1:],
    )
    native_handle.recv_src_metadata = metadata
    output, _, _ = dist_group_manager.ep_buffer.combine(
        dense,
        native_handle,
        topk_weights=None,
        num_sms=get_ep_num_sms(),
        async_with_compute_stream=False,
        allocate_on_comm_stream=False,
    )
    return output, lambda: None


def use_mega_moe(quant_method: Any) -> bool:
    return getattr(quant_method, "mega_moe_mma_type", None) is not None


def check_ep_expert_dtype(quant_method: Any):
    expert_dtype = getattr(quant_method, "method_name", None)
    if expert_dtype not in SUPPORTED_EP_EXPERT_DTYPES:
        raise ValueError(
            "EP MoE requires --expert_dtype to be one of ['fp8', 'fp4'], "
            f"but the resolved fused_moe quant method is `{expert_dtype}`. "
            "Please start with --expert_dtype fp8 or --expert_dtype fp4. "
            "Note that --expert_dtype fp4 with EP MoE is only supported on SM100 GPUs."
        )
    if expert_dtype == "fp4fp8-b32-deepgemm" and not is_sm100_gpu():
        raise RuntimeError(
            "--expert_dtype fp4 requires an SM100 GPU for EP MoE; " "please use --expert_dtype fp8 on non-SM100 GPUs."
        )


def masked_group_gemm(
    recv_x: Tuple[torch.Tensor, torch.Tensor],
    masked_m: torch.Tensor,
    dtype: torch.dtype,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    expected_m: int,
    clamp_limit: Optional[float] = None,
    alloc_tensor_func: Callable = torch.empty,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    block_size_k: int = 128,
    humming_gemms=None,
):
    assert clamp_limit is None or limit is None
    if clamp_limit is not None:
        limit = clamp_limit
    # Elastic dispatch returns packed rows and expert ends. Legacy dispatch returns
    # a padded 3D tensor and per-expert counts.
    row_shape = recv_x[0].shape[:-1]
    use_psum_layout = len(row_shape) == 1
    group32 = block_size_k == 32
    mxfp8_deepgemm = group32 and w1_scale.dtype == torch.int32
    if group32:
        assert use_psum_layout, "1x32 expert GEMM requires DeepEP V2 expanded rows"
        expert_alignment = deep_gemm.get_mk_alignment_for_contiguous_layout() if mxfp8_deepgemm else 32
    else:
        expert_alignment = deep_gemm.get_mk_alignment_for_contiguous_layout() if use_psum_layout else None
    padded_m = row_shape[-1]
    intermediate_twice = w1.shape[1]
    gemm_out_a = alloc_tensor_func((*row_shape, intermediate_twice), device=recv_x[0].device, dtype=dtype)
    expected_m = min(expected_m, padded_m)
    # The expanded path needs a TMA-aligned column-major FP8 scale view.
    scale_rows = triton.cdiv(padded_m, 4) * 4 if use_psum_layout else padded_m
    qsilu_out_scale = alloc_tensor_func(
        (*row_shape[:-1], intermediate_twice // 2 // block_size_k, scale_rows),
        device=recv_x[0].device,
        dtype=torch.float32,
    )
    if scale_rows != padded_m:
        qsilu_out_scale = qsilu_out_scale[:, :padded_m]
    qsilu_out_scale = qsilu_out_scale.transpose(-1, -2)
    qsilu_out = alloc_tensor_func((*row_shape, intermediate_twice // 2), dtype=recv_x[0].dtype, device=recv_x[0].device)
    if humming_gemms is not None:
        offsets = ep_aligned_expert_offsets(masked_m, expert_alignment, padded_m)
        valid_rows = expected_m * w1.shape[0]
        humming_gemms[0](*recv_x, gemm_out_a, offsets, valid_rows, expert_alignment=expert_alignment)
    elif mxfp8_deepgemm:
        deepgemm_grouped_fp8_fp4_nt_contiguous(recv_x, (w1, w1_scale), gemm_out_a, masked_m, use_psum_layout=True)
    elif group32:
        expanded_grouped_fp8_gemm(recv_x, (w1, w1_scale), gemm_out_a, masked_m, expert_alignment, expected_m=expected_m)
    elif use_psum_layout:
        deepgemm_grouped_fp8_nt_contiguous(recv_x, (w1, w1_scale), gemm_out_a, masked_m, expected_m)
    else:
        _deepgemm_grouped_fp8_nt_masked(recv_x, (w1, w1_scale), gemm_out_a, masked_m, expected_m)

    silu_and_mul_masked_post_quant_fwd(
        gemm_out_a,
        qsilu_out,
        qsilu_out_scale,
        block_size_k,
        masked_m,
        alpha=alpha,
        limit=limit,
        clamp_up_add_one=clamp_up_add_one,
        expert_alignment=expert_alignment,
        use_ue8m0_scales=group32 or is_sm100_gpu(),
        expected_m=expected_m,
    )
    del gemm_out_a
    gemm_out_b = alloc_tensor_func(recv_x[0].shape, device=recv_x[0].device, dtype=dtype)
    if humming_gemms is not None:
        humming_gemms[1](qsilu_out, qsilu_out_scale, gemm_out_b, offsets, valid_rows, expert_alignment=expert_alignment)
    elif mxfp8_deepgemm:
        deepgemm_grouped_fp8_fp4_nt_contiguous(
            (qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, masked_m, use_psum_layout=True
        )
    elif group32:
        expanded_grouped_fp8_gemm(
            (qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, masked_m, expert_alignment, expected_m=expected_m
        )
    elif use_psum_layout:
        deepgemm_grouped_fp8_nt_contiguous(
            (qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, masked_m, expected_m
        )
    else:
        _deepgemm_grouped_fp8_nt_masked((qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, masked_m, expected_m)
    return gemm_out_b


def _get_mega_moe_weights(w13: Any, w2: Any, mma_type: str):
    weights = getattr(w13, "_mega_moe_weights", None)
    if weights is not None:
        return weights
    transform_kwargs = {"mma_type": mma_type} if mma_type == "fp8xfp8" else {}
    weights = deep_gemm.transform_weights_for_mega_moe(
        (w13.weight, w13.weight_scale),
        (w2.weight, w2.weight_scale),
        **transform_kwargs,
    )
    # Keep the transformed layout in the preallocated expert storage.
    for target, transformed in zip(
        (w13.weight, w13.weight_scale, w2.weight, w2.weight_scale),
        (*weights[0], *weights[1]),
    ):
        if target.data_ptr() != transformed.data_ptr():
            target.copy_(transformed)
    weights = ((w13.weight, w13.weight_scale), (w2.weight, w2.weight_scale))
    w13._mega_moe_weights = weights
    return weights


def _get_mega_moe_cumulative_stats(num_local_experts: int, device: torch.device, state: Dict[str, Any]):
    stats = state.get("stats")
    if stats is None or stats.numel() != num_local_experts or stats.device != device:
        stats = torch.zeros((num_local_experts,), device=device, dtype=torch.int32)
        state["stats"] = stats
    return stats


def prepare_ep_moe_weights(w13: Any, w2: Any, quant_method: Any):
    gin = getattr(dist_group_manager, "fi_gin", None)
    if gin is not None:
        if w13.weight.shape[0] != gin.local_experts:
            if w13.weight.shape[0] * gin.world_size != 128:
                raise ValueError(
                    f"FI_GIN unexpected local expert count {w13.weight.shape[0]} "
                    f"(main expects {gin.local_experts}, draft expects {128 // gin.world_size})"
                )
            gin = dist_group_manager.fi_gin_draft
            if gin is None:
                # Prefill only warms/executes the KV path, never a proposal.
                quant_method.mega_moe_mma_type = None
                return
        gin.prepare(w13, w2)
        quant_method.mega_moe_mma_type = "flashinfer_gin"
        return
    if dist_group_manager.ep_triton_moe_quant_method == quant_method.method_name:
        quant_method.mega_moe_mma_type = None
        return
    mma_type = dist_group_manager.ep_mega_moe_mma_type
    if dist_group_manager.ep_mega_moe_quant_method != quant_method.method_name:
        quant_method.mega_moe_mma_type = None
        return
    quant_method.mega_moe_mma_type = mma_type
    _get_mega_moe_weights(w13, w2, mma_type)


def mega_moe_impl(
    hidden_states: torch.Tensor,
    w13: Any,
    w2: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_method: Any,
    mma_type: str,
    clamp_limit: Optional[float] = None,
    alloc_tensor_func: Callable = torch.empty,
):
    if mma_type == "flashinfer_gin":
        gin = dist_group_manager.fi_gin
        if w13.weight.shape[0] != gin.local_experts:
            gin = dist_group_manager.fi_gin_draft
        return gin.run(hidden_states, w13, topk_ids, topk_weights, clamp_limit, alloc_tensor_func)

    kernel_name = "fp8_fp8_mega_moe" if mma_type == "fp8xfp8" else "fp8_fp4_mega_moe"
    if not (HAS_DEEPGEMM and hasattr(deep_gemm, kernel_name)):
        raise RuntimeError(f"deep_gemm does not provide {kernel_name} Mega MoE kernel")

    buffer = getattr(dist_group_manager, "ep_mega_moe_buffer", None)
    if buffer is None:
        raise RuntimeError("Mega MoE requires dist_group_manager.ep_mega_moe_buffer to be initialized")
    draft_buffer = dist_group_manager.ep_mega_moe_draft_buffer
    if draft_buffer is not None and (w13.weight.shape[0] * buffer.group.size(), topk_ids.shape[-1]) == (
        draft_buffer.num_experts,
        draft_buffer.num_topk,
    ):
        buffer = draft_buffer

    num_tokens = hidden_states.shape[0]
    if num_tokens > buffer.num_max_tokens_per_rank:
        raise RuntimeError(
            f"Mega MoE got {num_tokens} tokens, exceeding num_max_tokens_per_rank={buffer.num_max_tokens_per_rank}"
        )

    lightllm_per_token_group_quant_fp8(
        x=hidden_states,
        group_size=quant_method.block_size,
        x_q=buffer.x[:num_tokens],
        x_s=buffer.x_sf[:num_tokens],
        eps=1e-4,
        dtype=buffer.x.dtype,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        topk_ids_out=buffer.topk_idx[:num_tokens],
        topk_weights_out=buffer.topk_weights[:num_tokens],
        use_packed_ue8m0=mma_type != "fp8xfp8",
    )

    l1_weights, l2_weights = _get_mega_moe_weights(w13, w2, mma_type)
    state = getattr(w13, "_mega_moe_state", None)
    if state is None:
        state = {}
        w13._mega_moe_state = state
    stats = _get_mega_moe_cumulative_stats(w13.weight.shape[0], hidden_states.device, state)
    output = alloc_tensor_func(hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype)
    kernel = getattr(deep_gemm, kernel_name)
    kernel(
        output,
        l1_weights,
        l2_weights,
        buffer,
        cumulative_local_expert_recv_stats=stats,
        activation_clamp=clamp_limit,
    )
    return output


def quantize_fused_experts_input(
    hidden_states: torch.Tensor,
    w13: Any,
    quant_method: Any,
):
    check_ep_expert_dtype(quant_method)
    block_size_k = quant_method.block_size
    group32 = quant_method.method_name in GROUP32_EP_METHODS
    assert group32 or block_size_k == 128, "block_size_k must be 128 for the DeepGEMM dispatch"
    return per_token_group_quant_fp8(
        hidden_states,
        block_size_k,
        dtype=torch.float8_e4m3fn if group32 else w13.weight.dtype,
        use_ue8m0_scales=group32 or is_sm100_gpu(),
    )


def fused_experts(
    hidden_states: torch.Tensor,
    w13: Any,
    w2: Any,
    topk_weights: torch.Tensor,
    topk_idx: torch.Tensor,
    num_experts: int,
    quant_method: Any,
    is_prefill: Optional[bool],
    previous_event: Optional[Any] = None,
    clamp_limit: Optional[float] = None,
    alloc_tensor_func: Callable = torch.empty,
    ep_balance_counters: Optional[PrefillEPBalanceCounters] = None,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
):
    assert clamp_limit is None or limit is None
    if clamp_limit is not None:
        limit = clamp_limit
    assert alpha is None or limit is not None
    check_ep_expert_dtype(quant_method)
    mma_type = getattr(quant_method, "mega_moe_mma_type", None)
    if mma_type is not None:
        if alpha is not None and (alpha != 1.0 or clamp_up_add_one):
            raise NotImplementedError("Mega MoE only supports standard clamped SiLU")
        return mega_moe_impl(
            hidden_states,
            w13,
            w2,
            topk_weights,
            topk_idx,
            quant_method,
            mma_type,
            clamp_limit=limit,
            alloc_tensor_func=alloc_tensor_func,
        )

    assert quant_method.method_name in GROUP32_EP_METHODS or quant_method.block_size == 128
    buffer = dist_group_manager.ep_buffer if is_prefill else dist_group_manager.ep_low_latency_buffer
    humming = quant_method.method_name in HUMMING_QUANT_METHODS
    forward = humming_prefill_experts if is_prefill and humming else fused_experts_impl
    return forward(
        hidden_states=hidden_states,
        w1=w13.weight,
        w2=w2.weight,
        topk_weights=topk_weights,
        topk_idx=topk_idx,
        num_experts=num_experts,
        block_size_k=quant_method.block_size,
        humming_gemms=(w13.humming_gemm, w2.humming_gemm) if humming else None,
        buffer=buffer,
        is_prefill=is_prefill,
        use_fp8_w8a8=True,
        use_fp8_all2all=True,
        use_int8_w8a16=False,
        w1_scale=w13.weight_scale,
        w2_scale=w2.weight_scale,
        previous_event=previous_event,
        alloc_tensor_func=alloc_tensor_func,
        ep_balance_counters=ep_balance_counters,
        alpha=alpha,
        limit=limit,
        clamp_up_add_one=clamp_up_add_one,
    )


def fused_experts_impl(
    hidden_states: torch.Tensor,  # [M, K]
    w1: torch.Tensor,  # [group, N, K]
    w2: torch.Tensor,  # [group, K, N/2]
    topk_weights: torch.Tensor,  # [M, topk]
    topk_idx: torch.Tensor,  # [M, topk]
    num_experts: int,
    buffer: Any,
    is_prefill: bool,
    use_fp8_w8a8: bool = False,
    use_fp8_all2all: bool = False,
    use_int8_w8a16: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    previous_event: Optional[Any] = None,
    clamp_limit: Optional[float] = None,
    alloc_tensor_func: Callable = torch.empty,
    ep_balance_counters: Optional[PrefillEPBalanceCounters] = None,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    block_size_k: int = 128,
    humming_gemms=None,
    run_config=None,
):
    assert clamp_limit is None or limit is None
    if clamp_limit is not None:
        limit = clamp_limit
    # Check constraints.
    weight_k = w1.shape[2] if humming_gemms is None else humming_gemms[0].config.shape_k
    assert hidden_states.shape[1] == weight_k, "Hidden size mismatch"
    assert topk_weights.shape == topk_idx.shape, "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]

    # qaunt hidden_states
    assert use_fp8_w8a8 and use_fp8_all2all, "use_fp8_w8a8 and use_fp8_all2all must be True"

    combined_x = None
    if is_prefill:
        qinput_tensor, input_scale = per_token_group_quant_fp8(
            hidden_states,
            block_size_k,
            dtype=w1.dtype if humming_gemms is None else torch.float8_e4m3fn,
            alloc_func=alloc_tensor_func,
            use_ue8m0_scales=block_size_k == 32 or is_sm100_gpu(),
        )
        allocate_on_comm_stream = previous_event is not None
        alignment = 128 if run_config is None else run_config["expert_alignment"]
        # Expanded dispatch directly produces expert-contiguous, alignment-padded inputs:
        #   recv_x[0]: [num_expanded_tokens, hidden]
        #   recv_x[1]: [num_expanded_tokens, hidden // block_size_k], with a
        #              TMA-aligned column-major physical layout
        #   recv_topk_weights: [num_expanded_tokens]
        # Here, num_expanded_tokens is the sum of each local expert's token count padded to expert_alignment.
        # handle.num_recv_tokens_per_expert_list: a Python list of length num_local_experts;
        #     each value is the expert's token count padded to expert_alignment, and
        #     their sum is num_expanded_tokens
        # handle.num_unaligned_recv_tokens_per_expert: [num_local_experts], the actual
        #     token counts before alignment padding
        # handle.recv_src_metadata: [num_recv_tokens, topk + 2]; the last topk columns
        #     map each deduplicated receive token to rows in the expanded tensors
        recv_x, _, recv_topk_weights, handle, _ = buffer.dispatch(
            (qinput_tensor, input_scale),
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=num_experts,
            num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
            expert_alignment=alignment,
            previous_event=previous_event,
            allocate_on_comm_stream=allocate_on_comm_stream,
            do_cpu_sync=True,
            do_handle_copy=False,
            do_expand=True,
            use_tma_aligned_col_major_sf=True,
        )
        if ep_balance_counters is not None:
            # Count the expanded rows produced by this dispatch, including alignment padding.
            ep_balance_counters.accumulate(
                route_load=topk_idx.numel(),
                compute_load=recv_x[0].shape[0],
            )
        # Dispatch is synchronous in this path.  Its FP8 source is no longer
        # needed once the received tensors have been produced.
        del qinput_tensor, input_scale

        gather_out = chunked_expanded_moe_forward(
            num_recv_tokens_per_expert_list=handle.num_recv_tokens_per_expert_list,
            num_unaligned_recv_tokens_per_expert=handle.num_unaligned_recv_tokens_per_expert,
            recv_x=recv_x,
            recv_topk_weights=recv_topk_weights,
            recv_src_metadata=handle.recv_src_metadata,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            block_size_k=block_size_k,
            workspace=dist_group_manager.get_deep_ep_prefill_moe_workspace(),
            hidden_dtype=hidden_states.dtype,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            expert_ends=getattr(handle, "psum_num_recv_tokens_per_expert", None),
            humming_gemms=humming_gemms,
            expert_alignment=alignment,
            humming_schedule=(0, 0) if run_config is None else run_config.get("humming_schedule", (0, 0)),
        )
        del recv_x

        # normal combine
        combined_x, _, event = buffer.combine(
            gather_out,
            handle,
            topk_weights=None,
            previous_event=previous_event,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
    else:
        # low latency dispatch
        num_max_dispatch_tokens_per_rank = get_deepep_num_max_dispatch_tokens_per_rank_decode()
        if dist_group_manager.ep_decode_use_v2:
            recv_x, masked_m, handle = deepep_v2_decode_dispatch(
                hidden_states,
                topk_idx,
                topk_weights,
                num_experts,
                block_size_k,
                mxfp8_deepgemm=block_size_k == 32 and w1_scale.dtype == torch.int32,
            )
            world_size = dist_group_manager.ep_buffer.num_ranks
        else:
            world_size = buffer.group_size
            recv_x, masked_m, handle, event, hook = buffer.low_latency_dispatch(
                hidden_states,
                topk_idx,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                use_fp8=use_fp8_w8a8,
                async_finish=False,
                return_recv_hook=False,
            )
        expected_m = triton.cdiv(hidden_states.shape[0] * world_size * topk_idx.shape[1], num_experts)
        # deepgemm
        gemm_out_b = masked_group_gemm(
            recv_x,
            masked_m,
            hidden_states.dtype,
            w1,
            w1_scale,
            w2,
            w2_scale,
            expected_m,
            alloc_tensor_func=alloc_tensor_func,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            block_size_k=block_size_k,
            humming_gemms=humming_gemms,
        )
        # low latency combine
        if dist_group_manager.ep_decode_use_v2:
            combined_x, hook = deepep_v2_decode_combine(gemm_out_b, handle)
            hook()
        else:
            combined_x, event_overlap, hook = buffer.low_latency_combine(
                gemm_out_b, topk_idx, topk_weights, handle, async_finish=False, return_recv_hook=False
            )
    return combined_x


def _humming_prefill_key(humming_gemms, buffer, topk_idx, num_experts):
    import deep_ep

    w1, w2 = humming_gemms
    return {
        "deepep": deep_ep.__version__,
        "humming": w1.version,
        "dtype": str(w1.config.b_dtype),
        "hidden": w1.config.shape_k,
        "intermediate": w2.config.shape_k,
        "experts": num_experts,
        "topk": topk_idx.shape[1],
        "scaleup": buffer.num_scaleup_ranks,
        "scaleout": buffer.num_scaleout_ranks,
        "capacity": get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
        "workspace": dist_group_manager.ep_prefill_moe_workspace.numel(),
        "microbatches": len(dist_group_manager.groups),
    }


humming_prefill_experts = autotune(
    kernel_name="humming_prefill_expert_alignment:v2",
    configs_gen_func=lambda: [
        {"expert_alignment": alignment, "humming_schedule": schedule}
        for alignment in (32, 64, 128)
        for schedule in ((0, 0), (0, 256), (512, 256))
    ],
    static_key_func=_humming_prefill_key,
    run_key_func=lambda topk_idx: topk_idx.shape[0],
    # Each trial owns a fresh DeepEP handle. Only the final forward advances balance telemetry.
    rebuild_input_func=lambda **kwargs: ((), {**kwargs, "ep_balance_counters": None}),
    collective_benchmark=True,
    benchmark_retries=6,
    benchmark_repeats=5,
)(fused_experts_impl)


def deepgemm_grouped_fp8_nt_contiguous(
    input_tuple: Tuple[torch.Tensor, torch.Tensor],
    w_tuple: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    expected_m_for_psum_layout: Optional[int] = None,
):
    if HAS_DEEPGEMM:
        if expected_m_for_psum_layout is not None:
            return _deepgemm_grouped_fp8_nt_psum(input_tuple, w_tuple, out, m_indices, expected_m_for_psum_layout)
        if hasattr(deep_gemm, "m_grouped_gemm_fp8_fp8_bf16_nt_contiguous"):
            return deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_contiguous(input_tuple, w_tuple, out, m_indices)
        if hasattr(deep_gemm, "m_grouped_fp8_gemm_nt_contiguous"):
            return deep_gemm.m_grouped_fp8_gemm_nt_contiguous(input_tuple, w_tuple, out, m_indices)
    raise RuntimeError("deep_gemm does not provide grouped_gemm_fp8 NT contiguous GEMM kernel in this version")


def _get_max_chunk_rows(
    workspace: torch.Tensor,
    gather_rows: int,
    hidden_size: int,
    intermediate_size: int,
    intermediate_twice: int,
    scale_cols: int,
    hidden_dtype: torch.dtype,
    quant_dtype: torch.dtype,
    expert_alignment: int,
    fused_activation: bool,
) -> int:
    """计算并缓存当前 workspace 配置能够容纳的最大 chunk 行数。"""
    if not hasattr(_get_max_chunk_rows, "cache"):
        _get_max_chunk_rows.cache = {}
    max_chunk_rows_cache = _get_max_chunk_rows.cache

    # 同一 1024 行区间共用一个缓存项，并按区间上界探测，保证复用结果不会高估可用空间。
    cached_gather_rows = (gather_rows + 1023) // 1024 * 1024
    cache_key = (
        workspace.numel(),
        workspace.device,
        cached_gather_rows,
        hidden_size,
        intermediate_size,
        intermediate_twice,
        scale_cols,
        hidden_dtype,
        quant_dtype,
        expert_alignment,
        fused_activation,
        HAS_SGL_KERNEL,
    )
    if cache_key in max_chunk_rows_cache:
        return max_chunk_rows_cache[cache_key]

    def can_allocate(chunk_rows: int) -> bool:
        """按实际计算阶段的生命周期申请 buffer，探测该 chunk 是否能够执行。"""
        try:
            probe_manager = TensorBufferManager(workspace)
            probe_manager.alloc((cached_gather_rows, hidden_size), hidden_dtype)
            if fused_activation:
                # Quantized activations and scales stay live across the two GEMMs.
                probe_manager.alloc((chunk_rows, intermediate_size), quant_dtype)
                probe_manager.alloc((scale_cols, chunk_rows), torch.float32)
                probe_manager.alloc((chunk_rows, max(intermediate_twice, hidden_size)), hidden_dtype)
                return True

            # W1 阶段同时保存 GEMM 输出和 SwiGLU 输出。
            silu_out = probe_manager.alloc((chunk_rows, intermediate_size), hidden_dtype)
            gemm_out_a = probe_manager.alloc((chunk_rows, intermediate_twice), hidden_dtype)
            probe_manager.free(gemm_out_a)

            # 量化阶段复用 W1 输出空间，并继续保留 SwiGLU 输出。
            probe_manager.alloc((chunk_rows, intermediate_size), quant_dtype)
            aligned_chunk_rows = (chunk_rows + 3) // 4 * 4
            if HAS_SGL_KERNEL:
                probe_manager.alloc((scale_cols, aligned_chunk_rows), torch.float32)
            else:
                # LightLLM fallback 通过 alloc_func 申请 row-major scale；后续 TMA 转置不占用 workspace。
                probe_manager.alloc((chunk_rows, scale_cols), torch.float32)
            probe_manager.free(silu_out)

            # W2 阶段释放 SwiGLU 输出后申请最终 GEMM 输出。
            probe_manager.alloc((chunk_rows, hidden_size), hidden_dtype)
        except MemoryError:
            return False
        return True

    w1_row_bytes = intermediate_twice * hidden_dtype.itemsize
    left = 1
    right = workspace.numel() // w1_row_bytes // expert_alignment
    max_chunk_rows = 0

    while left <= right:
        chunk_count = (left + right) // 2
        chunk_rows = chunk_count * expert_alignment
        if can_allocate(chunk_rows):
            max_chunk_rows = chunk_rows
            left = chunk_count + 1
        else:
            right = chunk_count - 1

    max_chunk_rows_cache[cache_key] = max_chunk_rows
    logger.info("cache DeepEP max_chunk_rows: key=%s, max_chunk_rows=%s", cache_key, max_chunk_rows)
    return max_chunk_rows


def chunked_expanded_moe_forward(
    num_recv_tokens_per_expert_list: List[int],  # [num_local_experts], alignment-padded counts from dispatch
    num_unaligned_recv_tokens_per_expert: torch.Tensor,  # [num_local_experts], actual token counts
    recv_x: Tuple[
        torch.Tensor, torch.Tensor  # [fp8, scale]
    ],  # ([num_expanded_tokens, hidden_size], [num_expanded_tokens, hidden_size // block_size_k])
    recv_topk_weights: torch.Tensor,  # [num_expanded_tokens]
    recv_src_metadata: torch.Tensor,  # [num_recv_tokens, topk + 2]
    w1: torch.Tensor,  # [num_local_experts, 2 * intermediate_size, hidden_size]
    w1_scale: torch.Tensor,  # [num_local_experts, 2 * intermediate_size // block_size_k, hidden_size // block_size_k]
    w2: torch.Tensor,  # [num_local_experts, hidden_size, intermediate_size]
    w2_scale: torch.Tensor,  # [num_local_experts, hidden_size // block_size_k, intermediate_size // block_size_k]
    block_size_k: int,
    workspace: torch.Tensor,  # [workspace_bytes], uint8
    hidden_dtype: torch.dtype,  # scalar dtype descriptor
    clamp_limit: Optional[float] = None,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    expert_ends: Optional[torch.Tensor] = None,
    humming_gemms=None,
    expert_alignment: int = 128,
    humming_schedule=(0, 0),
):
    """Run bounded expanded MoE and rewrite metadata for dense DeepEP combine."""
    assert clamp_limit is None or limit is None
    if clamp_limit is not None:
        limit = clamp_limit
    alignment = expert_alignment
    all_tokens, intermediate_twice = sum(num_recv_tokens_per_expert_list), w1.shape[1]
    intermediate_size, hidden_size = intermediate_twice // 2, w2.shape[1]
    group32 = block_size_k == 32
    mxfp8_deepgemm = group32 and w1_scale.dtype == torch.int32
    use_group32_layout = group32 and not mxfp8_deepgemm
    fused_activation = alpha is None and (group32 or is_sm90_gpu())
    is_autotune_warmup = Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL)
    if all_tokens == 0:
        # Empty ranks must join the same activation autotuner as the first chunk on their peers.
        if is_autotune_warmup:
            dummy = torch.zeros((1, intermediate_twice), device=recv_x[0].device, dtype=hidden_dtype)
            if fused_activation:
                silu_and_mul_quant_fp8(dummy, block_size_k, recv_x[0].dtype, limit=limit, use_ue8m0_scales=group32)
            else:
                out = dummy.new_empty((1, intermediate_size))
                silu_and_mul_fwd(dummy, out, alpha=alpha, limit=limit, clamp_up_add_one=clamp_up_add_one)
        return torch.empty((recv_src_metadata.shape[0], hidden_size), device=recv_x[0].device, dtype=hidden_dtype)

    assert all_tokens == recv_x[0].shape[0] and all_tokens % alignment == 0
    assert workspace.dtype == torch.uint8 and workspace.ndim == 1 and workspace.is_contiguous()
    if use_group32_layout:
        if expert_ends is None:
            counts = num_unaligned_recv_tokens_per_expert
            padded_counts = (counts + alignment - 1) // alignment * alignment
            expert_ends = padded_counts.cumsum(0, dtype=torch.int32) - padded_counts + counts
    else:
        m_indices = torch.empty(all_tokens, device=recv_x[0].device, dtype=torch.int32)
        # DeepGEMM computes every aligned row, so zero the incoming padding first.
        compact_padding = (
            block_size_k == 128
            and expert_ends is not None
            and expert_ends.ndim == 1
            and expert_ends.stride(0) == 1
            and all_tokens >= 2 * alignment * num_unaligned_recv_tokens_per_expert.numel()
            and is_sm90_gpu()
        )
        padding_mask = None if compact_padding else torch.empty_like(m_indices)
        ep_build_m_indices(num_unaligned_recv_tokens_per_expert, m_indices, padding_mask, alignment)
        ep_zero_padding(
            recv_x[0],
            recv_x[1],
            recv_topk_weights,
            padding_mask,
            expert_ends=expert_ends if compact_padding else None,
            expert_alignment=alignment if compact_padding else 0,
        )
        del padding_mask

    gather_rows = recv_src_metadata.shape[0]
    scale_cols = intermediate_size // block_size_k
    max_chunk_rows = _get_max_chunk_rows(
        workspace=workspace,
        gather_rows=gather_rows,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        intermediate_twice=intermediate_twice,
        scale_cols=scale_cols,
        hidden_dtype=hidden_dtype,
        quant_dtype=recv_x[0].dtype,
        expert_alignment=alignment,
        # B128 rounds the gather to hidden_dtype between chunks. Keep its original chunk boundaries.
        fused_activation=group32 and fused_activation,
    )

    if max_chunk_rows == 0:
        raise RuntimeError(
            f"DeepEP workspace with {workspace.numel()} bytes cannot hold the dense output and "
            f"one {alignment}-row temporary chunk"
        )
    max_chunk_rows = min(all_tokens, max_chunk_rows)

    workspace_manager = TensorBufferManager(workspace)
    gather_out = workspace_manager.alloc((gather_rows, hidden_size), hidden_dtype)

    # 不同 rank 接收到的 token 数不同，因此实际 chunk 数也可能不同。Autotuner warmup
    # 中的分布式通信要求各 rank 进入 autotuning 的次数一致，否则容易发生通信错位。
    # 所以只允许第一个 chunk 保持 autotuning；从第二个 chunk 开始临时关闭，循环结束
    # 后再恢复进入函数时的 warmup 状态。
    try:
        for chunk_index, chunk_start in enumerate(range(0, all_tokens, max_chunk_rows)):
            if is_autotune_warmup and chunk_index == 1:
                Autotuner.end_autotune_warmup()

            chunk_end = min(chunk_start + max_chunk_rows, all_tokens)
            chunk_rows = chunk_end - chunk_start
            if fused_activation:
                qsilu_out = workspace_manager.alloc((chunk_rows, intermediate_size), recv_x[0].dtype)
                scale_buffer = workspace_manager.alloc((scale_cols, chunk_rows), torch.float32)
                qsilu_out_scale = scale_buffer.T
                quant_buffers = [qsilu_out, scale_buffer]
            else:
                silu_out = workspace_manager.alloc((chunk_rows, intermediate_size), hidden_dtype)
            gemm_out_a = workspace_manager.alloc((chunk_rows, intermediate_twice), hidden_dtype)
            input_scale = recv_x[1][chunk_start:chunk_end]
            # Humming and Blackwell's FP32-to-UE8M0 packer use the chunk's own column pitch.
            if input_scale.stride(1) != chunk_rows and (
                humming_gemms is not None or mxfp8_deepgemm or (not group32 and is_sm100_gpu())
            ):
                input_scale = tma_align_input_scale(input_scale)
            chunk_input = (recv_x[0][chunk_start:chunk_end], input_scale)
            if humming_gemms is not None:
                offsets = ep_aligned_expert_offsets(expert_ends, alignment, chunk_rows, chunk_start)
                humming_gemms[0](
                    *chunk_input, gemm_out_a, offsets, chunk_rows, prefill_rows_per_expert=humming_schedule[0]
                )
            elif mxfp8_deepgemm:
                deepgemm_grouped_fp8_fp4_nt_contiguous(
                    chunk_input, (w1, w1_scale), gemm_out_a, m_indices[chunk_start:chunk_end]
                )
            elif group32:
                expanded_grouped_fp8_gemm(chunk_input, (w1, w1_scale), gemm_out_a, expert_ends, alignment, chunk_start)
            else:
                deepgemm_grouped_fp8_nt_contiguous(
                    chunk_input, (w1, w1_scale), gemm_out_a, m_indices[chunk_start:chunk_end]
                )
            if fused_activation:
                silu_and_mul_quant_fp8_out(
                    gemm_out_a, qsilu_out, qsilu_out_scale, block_size_k, limit=limit, use_ue8m0_scales=group32
                )
            else:
                silu_and_mul_fwd(gemm_out_a, silu_out, alpha=alpha, limit=limit, clamp_up_add_one=clamp_up_add_one)
            workspace_manager.free(gemm_out_a)
            del gemm_out_a

            if not fused_activation:
                quant_buffers = []

                def workspace_quant_alloc(shape, dtype, device):
                    if device != workspace.device:
                        raise RuntimeError(f"quant buffer must be allocated on {workspace.device}, got {device}")
                    quant_buffer = workspace_manager.alloc(shape, dtype)
                    quant_buffers.append(quant_buffer)
                    return quant_buffer

                qsilu_out, qsilu_out_scale = per_token_group_quant_fp8(
                    silu_out,
                    block_size_k,
                    dtype=recv_x[0].dtype,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    alloc_func=workspace_quant_alloc,
                    use_ue8m0_scales=group32 or is_sm100_gpu(),
                )
                workspace_manager.free(silu_out)
                del silu_out

            gemm_out_b = workspace_manager.alloc((chunk_rows, hidden_size), hidden_dtype)
            if humming_gemms is not None:
                humming_gemms[1](
                    qsilu_out,
                    qsilu_out_scale,
                    gemm_out_b,
                    offsets,
                    chunk_rows,
                    prefill_rows_per_expert=humming_schedule[1],
                )
            elif mxfp8_deepgemm:
                deepgemm_grouped_fp8_fp4_nt_contiguous(
                    (qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, m_indices[chunk_start:chunk_end]
                )
            elif group32:
                expanded_grouped_fp8_gemm(
                    (qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, expert_ends, alignment, chunk_start
                )
            else:
                deepgemm_grouped_fp8_nt_contiguous(
                    (qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, m_indices[chunk_start:chunk_end]
                )
            del qsilu_out, qsilu_out_scale
            for quant_buffer in quant_buffers:
                workspace_manager.free(quant_buffer)

            ep_gather_chunk(
                gemm_out_b, chunk_start, recv_topk_weights, recv_src_metadata, gather_out, initialize=chunk_index == 0
            )
            workspace_manager.free(gemm_out_b)
    finally:
        if is_autotune_warmup:
            Autotuner.start_autotune_warmup(AutotuneKernelType.GENERAL)

    ep_compact_metadata(recv_src_metadata)
    return gather_out


def _masked_gemm_configs():
    # expected_m changes native tiling heuristics; masked_m remains the work bound.
    return [{"expected_m_scale": scale} for scale in [0.5, 1.0, 2.0, 4.0]]


def _psum_gemm_tuning_inputs(input_tuple, w_tuple, out, expert_ends, expected_m):
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    stride = triton.cdiv(max(1, expected_m), alignment) * alignment
    ends = torch.arange(w_tuple[0].shape[0], dtype=expert_ends.dtype, device=expert_ends.device) * stride + expected_m
    ends = ends.clamp(max=out.shape[0])
    return (input_tuple, w_tuple, out, ends, expected_m), {}


@autotune(
    kernel_name="deepgemm_grouped_fp8_nt_psum:v1",
    configs_gen_func=_masked_gemm_configs,
    static_key_func=lambda input_tuple, w_tuple, out: {
        "groups": w_tuple[0].shape[0],
        "capacity": out.shape[0],
        "n": out.shape[1],
        "k": input_tuple[0].shape[1],
        "a": (str(input_tuple[0].dtype), str(input_tuple[1].dtype), tuple(input_tuple[1].stride())),
        "b": (str(w_tuple[0].dtype), str(w_tuple[1].dtype), tuple(w_tuple[1].stride())),
        "out": str(out.dtype),
        "num_sms": deep_gemm.get_num_sms(),
    },
    run_key_func=lambda expected_m: expected_m,
    kernel_type=AutotuneKernelType.DECODE,
    rebuild_input_func=_psum_gemm_tuning_inputs,
    warmup_all_exist_config=False,
    benchmark_repeats=8,
)
def _deepgemm_grouped_fp8_nt_psum(input_tuple, w_tuple, out, expert_ends, expected_m, run_config=None):
    if run_config is not None:
        expected_m = max(1, int(expected_m * run_config["expected_m_scale"]))
    return deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        input_tuple, w_tuple, out, expert_ends, use_psum_layout=True, expected_m_for_psum_layout=expected_m
    )


def _masked_gemm_key(input_tuple, w_tuple, out):
    return {
        "groups": out.shape[0],
        "padded_m": out.shape[1],
        "n": out.shape[2],
        "k": input_tuple[0].shape[2],
        "a": (str(input_tuple[0].dtype), str(input_tuple[1].dtype), tuple(input_tuple[1].stride())),
        "b": (str(w_tuple[0].dtype), str(w_tuple[1].dtype), tuple(w_tuple[1].stride())),
        "out": str(out.dtype),
        "num_sms": deep_gemm.get_num_sms(),
    }


def _masked_gemm_tuning_inputs(input_tuple, w_tuple, out, masked_m, expected_m, run_config=None):
    # Graph warmup repeats one dummy token, concentrating routing in a few experts.
    # Benchmark average per-expert work without changing the live dispatch counts.
    counts = torch.full_like(masked_m, min(expected_m, out.shape[1]))
    return (input_tuple, w_tuple, out, counts, expected_m), {}


@autotune(
    kernel_name="deepgemm_grouped_fp8_nt_masked:v1",
    configs_gen_func=_masked_gemm_configs,
    static_key_func=_masked_gemm_key,
    run_key_func=lambda expected_m: expected_m,
    kernel_type=AutotuneKernelType.DECODE,
    rebuild_input_func=_masked_gemm_tuning_inputs,
    warmup_all_exist_config=False,
)
def _deepgemm_grouped_fp8_nt_masked(
    input_tuple: Tuple[torch.Tensor, torch.Tensor],
    w_tuple: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    run_config=None,
):
    if run_config is not None:
        expected_m = max(1, min(input_tuple[0].shape[1], int(expected_m * run_config["expected_m_scale"])))
    if HAS_DEEPGEMM:
        if hasattr(deep_gemm, "m_grouped_fp8_gemm_nt_masked"):
            return deep_gemm.m_grouped_fp8_gemm_nt_masked(input_tuple, w_tuple, out, masked_m, expected_m)
        if hasattr(deep_gemm, "m_grouped_gemm_fp8_fp8_bf16_nt_masked"):
            return deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_masked(input_tuple, w_tuple, out, masked_m, expected_m)
    raise RuntimeError("deep_gemm does not provide grouped_gemm_fp8 NT contiguous GEMM kernel in this version")


def deepgemm_grouped_fp8_fp4_nt_contiguous(
    input_tuple: Tuple[torch.Tensor, torch.Tensor],
    w_tuple: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    grouped_layout: torch.Tensor,
    use_psum_layout: bool = False,
):
    if HAS_DEEPGEMM and hasattr(deep_gemm, "m_grouped_fp8_fp4_gemm_nt_contiguous"):
        if use_psum_layout:
            # DeepEP produces MN-major scales. The PSUM kernel's implicit FP32
            # packing requires row-major scales, so pack the received layout directly.
            activation, scale = input_tuple
            m, k = activation.shape
            scale = deep_gemm.transform_sf_into_required_layout(scale, m, k, (1, 1, 32), is_sfa=True)
            input_tuple = (activation, scale)
        return deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            input_tuple,
            w_tuple,
            out,
            grouped_layout,
            use_psum_layout=use_psum_layout,
            recipe=(1, 1, 32),
        )
    raise RuntimeError("deep_gemm does not provide grouped fp8-fp4 NT contiguous GEMM kernel")
