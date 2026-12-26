import torch
import triton
from typing import Any, Callable, Optional

from lightllm.distributed import dist_group_manager
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import silu_and_mul_fwd
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    per_token_group_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_reduce_decode_output,
)
from lightllm.utils.envs_utils import (
    get_deepep_num_max_dispatch_tokens_per_rank_prefill,
    get_deepep_num_max_dispatch_tokens_per_rank_decode,
    get_env_start_args,
    get_env_use_ue8m0_scales,
)
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneKernelType

from .common import check_ep_expert_dtype, get_ep_num_sms
from .deepgemm import (
    chunked_expanded_moe_forward,
    decode_masked_group_gemm,
    get_mk_alignment_for_contiguous_layout,
    use_full_deepgemm_sms,
)
from .fp4_mega import mega_moe_impl, use_sm100_mega_moe


def fused_experts(
    hidden_states: torch.Tensor,
    w13: Any,
    w2: Any,
    topk_weights: torch.Tensor,
    topk_idx: torch.Tensor,
    num_experts: int,
    quant_method: Any,
    is_prefill: bool,
    previous_event: Optional[Any] = None,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    shared_expert_func: Optional[Callable[[], torch.Tensor]] = None,
    num_routed_experts: Optional[int] = None,
    yield_microbatch_fn: Optional[Callable[[], None]] = None,
) -> torch.Tensor:
    assert (limit is None and alpha is None) or (limit is not None and alpha is not None)
    check_ep_expert_dtype(quant_method)
    if use_sm100_mega_moe(quant_method):
        if limit is not None:
            raise NotImplementedError("FP4 Mega MoE does not support clamped SwiGLU")
        # Mega MoE has no split combine, so the shared expert cannot overlap it.
        shared = shared_expert_func() if shared_expert_func is not None else None
        routed = mega_moe_impl(hidden_states, w13, w2, topk_weights, topk_idx, quant_method)
        return routed if shared is None else routed + shared

    return fused_experts_impl(
        hidden_states=hidden_states,
        w1=w13.weight,
        w2=w2.weight,
        topk_weights=topk_weights,
        topk_idx=topk_idx,
        num_experts=num_experts,
        num_routed_experts=num_routed_experts,
        block_size_k=quant_method.block_size,
        buffer=dist_group_manager.ep_buffer,
        is_prefill=is_prefill,
        use_fp8_w8a8=True,
        use_fp8_all2all=True,
        use_int8_w8a16=False,
        w1_scale=w13.weight_scale,
        w2_scale=w2.weight_scale,
        previous_event=previous_event,
        alpha=alpha,
        limit=limit,
        clamp_up_add_one=clamp_up_add_one,
        shared_expert_func=shared_expert_func,
        yield_microbatch_fn=yield_microbatch_fn,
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
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    block_size_k: int = 128,
    shared_expert_func: Optional[Callable[[], torch.Tensor]] = None,
    num_routed_experts: Optional[int] = None,
    yield_microbatch_fn: Optional[Callable[[], None]] = None,
) -> torch.Tensor:
    """Run routed EP MoE, yielding inside DeepEP only while multiple microbatches interleave."""
    assert hidden_states.shape[1] == w1.shape[2], "Hidden size mismatch"
    assert topk_weights.shape == topk_idx.shape, "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]
    assert use_fp8_w8a8 and use_fp8_all2all, "use_fp8_w8a8 and use_fp8_all2all must be True"
    assert block_size_k == 128, "block_size_k must be 128"

    args = get_env_start_args()
    use_full_sms = previous_event is None and not (
        args.enable_prefill_microbatch_overlap or args.enable_decode_microbatch_overlap
    )
    if is_prefill:
        return _prefill_experts(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_idx=topk_idx,
            num_experts=num_experts,
            buffer=buffer,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            previous_event=previous_event,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            block_size_k=block_size_k,
            shared_expert_func=shared_expert_func,
            yield_microbatch_fn=yield_microbatch_fn,
            use_full_sms=use_full_sms,
        )
    return _decode_experts(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_idx=topk_idx,
        num_experts=num_experts,
        buffer=buffer,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        alpha=alpha,
        limit=limit,
        clamp_up_add_one=clamp_up_add_one,
        block_size_k=block_size_k,
        shared_expert_func=shared_expert_func,
        num_routed_experts=num_routed_experts,
        yield_microbatch_fn=yield_microbatch_fn,
        use_full_sms=use_full_sms,
    )


# --- Prefill / Decode / Combine helpers ---
def _prefill_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_idx: torch.Tensor,
    num_experts: int,
    buffer: Any,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    previous_event: Optional[Any],
    alpha: Optional[float],
    limit: Optional[float],
    clamp_up_add_one: bool,
    block_size_k: int,
    shared_expert_func: Optional[Callable[[], torch.Tensor]],
    yield_microbatch_fn: Optional[Callable[[], None]],
    use_full_sms: bool,
) -> torch.Tensor:
    microbatch_overlap = yield_microbatch_fn is not None
    # 1. Quantize inputs and yield so peer attention overlaps host-blocking dispatch.
    qinput_tensor, input_scale = per_token_group_quant_fp8(
        hidden_states, block_size_k, dtype=w1.dtype, use_ue8m0_scales=get_env_use_ue8m0_scales()
    )
    if yield_microbatch_fn is not None:
        from deep_ep import ElasticBuffer

        previous_event = ElasticBuffer.capture()
        yield_microbatch_fn()

    # 2. Dispatch tokens across EP ranks (do_cpu_sync blocks on recv counts).
    allocate_on_comm_stream = previous_event is not None
    # Expanded dispatch directly produces expert-contiguous, alignment-padded inputs:
    #   recv_x[0]: [num_expanded_tokens, hidden]
    #   recv_x[1]: [num_expanded_tokens, hidden // block_size_k], with a
    #              TMA-aligned column-major physical layout
    #   recv_topk_weights: [num_expanded_tokens]
    # handle.num_recv_tokens_per_expert_list gives aligned counts per local expert;
    # handle.num_unaligned_recv_tokens_per_expert gives unaligned counts;
    # handle.recv_src_metadata[:, -topk:] maps deduplicated recv rows into expanded tensors.
    recv_x, recv_idx, recv_topk_weights, handle, event = buffer.dispatch(
        (qinput_tensor, input_scale),
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
        expert_alignment=get_mk_alignment_for_contiguous_layout(),
        num_sms=get_ep_num_sms(overlap_with_compute=microbatch_overlap),
        previous_event=previous_event,
        async_with_compute_stream=microbatch_overlap,
        allocate_on_comm_stream=allocate_on_comm_stream,
        do_cpu_sync=True,
        do_handle_copy=False,
        do_expand=True,
        use_tma_aligned_col_major_sf=True,
    )
    if allocate_on_comm_stream:
        _record_compute_stream(
            [
                recv_x,
                recv_idx,
                recv_topk_weights,
                handle.topk_idx,
                handle.psum_num_recv_tokens_per_scaleup_rank,
                handle.psum_num_recv_tokens_per_expert,
                handle.num_unaligned_recv_tokens_per_expert,
                handle.recv_src_metadata,
                handle.dst_buffer_slot_idx,
                handle.token_metadata_at_forward,
                handle.channel_linked_list,
            ]
        )
    if yield_microbatch_fn is not None:
        # Let both dispatches reach the communication stream before either combine.
        yield_microbatch_fn()
        event.current_stream_wait()
    del qinput_tensor, input_scale, recv_idx

    # 3. Run routed expert GEMM on aligned per-expert chunks.
    gather_out = _run_prefill_gemm(
        hidden_states=hidden_states,
        recv_x=recv_x,
        recv_topk_weights=recv_topk_weights,
        handle=handle,
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        block_size_k=block_size_k,
        alpha=alpha,
        limit=limit,
        clamp_up_add_one=clamp_up_add_one,
        use_full_sms=use_full_sms,
    )
    del recv_x, recv_topk_weights

    # 4. Launch combine (in TBO, shared_expert_func runs after yielding to the peer).
    if microbatch_overlap:
        previous_event = ElasticBuffer.capture()
    return _combine(
        buffer=buffer,
        expert_output=gather_out,
        handle=handle,
        previous_event=previous_event,
        yield_microbatch_fn=yield_microbatch_fn,
        shared_expert_func=shared_expert_func,
    )


def _run_prefill_gemm(
    hidden_states: torch.Tensor,
    recv_x: Any,
    recv_topk_weights: torch.Tensor,
    handle: Any,
    w1: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2: torch.Tensor,
    w2_scale: Optional[torch.Tensor],
    block_size_k: int,
    alpha: Optional[float],
    limit: Optional[float],
    clamp_up_add_one: bool,
    use_full_sms: bool,
) -> torch.Tensor:
    all_tokens = sum(handle.num_recv_tokens_per_expert_list)
    if all_tokens > 0:
        with use_full_deepgemm_sms(hidden_states.device, enabled=use_full_sms):
            return chunked_expanded_moe_forward(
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
                hidden_dtype=hidden_states.dtype,
                alpha=alpha,
                limit=limit,
                clamp_up_add_one=clamp_up_add_one,
            )

    gather_out = torch.empty(
        (handle.recv_src_metadata.shape[0], w2.shape[1]),
        device=recv_x[0].device,
        dtype=hidden_states.dtype,
    )
    # A rank may receive no tokens during autotune warmup. Run one dummy token through
    # silu_and_mul_fwd so the empty rank matches the first kernel call made by non-empty ranks.
    if Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL):
        N = w1.shape[1]
        _gemm_out_a = torch.zeros((1, N), device=hidden_states.device, dtype=hidden_states.dtype)
        _silu_out = torch.zeros((1, N // 2), device=hidden_states.device, dtype=hidden_states.dtype)
        silu_and_mul_fwd(
            input=_gemm_out_a.view(-1, N),
            output=_silu_out,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
        )
    return gather_out


def _decode_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_idx: torch.Tensor,
    num_experts: int,
    buffer: Any,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    alpha: Optional[float],
    limit: Optional[float],
    clamp_up_add_one: bool,
    block_size_k: int,
    shared_expert_func: Optional[Callable[[], torch.Tensor]],
    num_routed_experts: Optional[int],
    yield_microbatch_fn: Optional[Callable[[], None]],
    use_full_sms: bool,
) -> torch.Tensor:
    microbatch_overlap = yield_microbatch_fn is not None
    # 1. In TBO mode, run shared expert before quantizing dispatch inputs.
    shared = None
    if microbatch_overlap and shared_expert_func is not None:
        shared = shared_expert_func()
    qinput_tensor, input_scale = per_token_group_quant_fp8(
        hidden_states, block_size_k, dtype=w1.dtype, use_ue8m0_scales=get_env_use_ue8m0_scales()
    )

    # 2. Async dispatch (counts stay on device, so yield right after launch).
    # Send each token hidden vector once per target rank, then expand for contiguous grouped GEMM.
    recv_x, _, recv_topk_weights, ep_handle, event = buffer.dispatch(
        (qinput_tensor, input_scale),
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_decode(),
        expert_alignment=get_mk_alignment_for_contiguous_layout(),
        num_sms=get_ep_num_sms(overlap_with_compute=microbatch_overlap),
        async_with_compute_stream=microbatch_overlap,
        allocate_on_comm_stream=False,
        do_cpu_sync=False,
        do_handle_copy=False,
        do_expand=True,
        do_zero_padding=True,
        use_tma_aligned_col_major_sf=True,
    )
    if yield_microbatch_fn is not None:
        yield_microbatch_fn()
        event.current_stream_wait()
    # Keep dispatch source buffers alive until async dispatch finishes waiting.
    del qinput_tensor, input_scale

    # 3. Run masked grouped GEMM and reduce expanded rows back to unique tokens.
    # Redundant slots do not change the logical routing distribution.
    logical_experts = num_routed_experts or num_experts
    expected_m = triton.cdiv(hidden_states.shape[0] * buffer.num_ranks * topk_idx.shape[1], logical_experts)
    with use_full_deepgemm_sms(hidden_states.device, enabled=use_full_sms):
        expert_output = decode_masked_group_gemm(
            recv_x=recv_x,
            expert_token_psum=ep_handle.psum_num_recv_tokens_per_expert,
            expert_alignment=ep_handle.expert_alignment,
            dtype=hidden_states.dtype,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            expected_m=expected_m,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
        )
    # 阶段 1：把按 expert 展开的输出归约回去重接收 token 布局。
    dense_output, compact_metadata = ep_reduce_decode_output(
        expert_output=expert_output,
        route_weights=recv_topk_weights,
        recv_src_metadata=ep_handle.recv_src_metadata,
        num_valid_recv_tokens=ep_handle.psum_num_recv_tokens_per_scaleup_rank[-1:],
    )
    del expert_output, recv_x, recv_topk_weights
    # compact metadata 的第一个 top-k 槽位指向同序 dense row，其余槽位置为 -1。
    ep_handle.recv_src_metadata = compact_metadata
    # 4. Launch combine (shared expert already ran in TBO mode).
    return _combine(
        buffer=buffer,
        expert_output=dense_output,
        handle=ep_handle,
        previous_event=None,
        yield_microbatch_fn=yield_microbatch_fn,
        shared=shared,
        shared_expert_func=None if microbatch_overlap else shared_expert_func,
    )


def _combine(
    buffer: Any,
    expert_output: torch.Tensor,
    handle: Any,
    previous_event: Optional[Any],
    yield_microbatch_fn: Optional[Callable[[], None]],
    shared: Optional[torch.Tensor] = None,
    shared_expert_func: Optional[Callable[[], torch.Tensor]] = None,
) -> torch.Tensor:
    """Launch combine, yielding to the peer in TBO or overlapping the shared expert in single-batch."""
    microbatch_overlap = yield_microbatch_fn is not None
    # 1. Configure async combine and launch transfer.
    overlap_shared = not microbatch_overlap and shared_expert_func is not None
    if overlap_shared:
        # Combine waits for the routed GEMM, then the shared expert overlaps the transfer.
        from deep_ep import ElasticBuffer

        previous_event = ElasticBuffer.capture()
    allocate_on_comm_stream = previous_event is not None
    async_comm = microbatch_overlap or overlap_shared
    combined_x, weights, event = buffer.combine(
        expert_output,
        handle,
        topk_weights=None,
        num_sms=get_ep_num_sms(overlap_with_compute=async_comm),
        previous_event=previous_event,
        async_with_compute_stream=async_comm,
        allocate_on_comm_stream=allocate_on_comm_stream,
    )
    if allocate_on_comm_stream:
        # Allocated on the comm stream and consumed on the compute stream; record to prevent early reuse.
        _record_compute_stream([combined_x, weights])
    # 2. Pause to let the peer run in TBO, overlap any pending shared expert, then finish combine.
    if yield_microbatch_fn is not None:
        yield_microbatch_fn()
    if shared_expert_func is not None:
        shared = shared_expert_func()
    if async_comm:
        event.current_stream_wait()
    if shared is not None:
        combined_x.add_(shared)
    return combined_x


def _record_compute_stream(values: list[Any]) -> None:
    """Keep comm-stream allocations live through their use on the compute stream."""
    stream = None
    pending = list(values)
    while pending:
        value = pending.pop()
        if isinstance(value, torch.Tensor) and value.is_cuda:
            if stream is None:
                stream = torch.cuda.current_stream()
            value.record_stream(stream)
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
