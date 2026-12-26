"""DeepEP 双微批交错（TBO）MoE 执行路径。

与 ``prefill_decode_sync.py``（单微批同步路径）完全分离：本模块假设一定处于
双微批交错模式，无条件通过 ``yield_microbatch_fn`` 在通信/计算边界让出执行权，
以实现双微批通信与计算全重叠并避免不必要的显存并存。
"""

from typing import Any, Callable, Optional

import torch
import triton

from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_reduce_decode_output,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_fwd,
)
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    per_token_group_quant_fp8,
)
from lightllm.common.triton_utils.autotuner import AutotuneKernelType, Autotuner
from lightllm.utils.envs_utils import (
    get_deepep_num_max_dispatch_tokens_per_rank_decode,
    get_deepep_num_max_dispatch_tokens_per_rank_prefill,
    get_env_use_ue8m0_scales,
)

from .common import get_ep_num_sms
from .deepgemm import (
    chunked_expanded_moe_forward,
    decode_masked_group_gemm,
    get_mk_alignment_for_contiguous_layout,
    use_full_deepgemm_sms,
)


def fused_experts_overlap_impl(
    hidden_states: torch.Tensor,  # [M, K]
    w1: torch.Tensor,  # [group, N, K]
    w2: torch.Tensor,  # [group, K, N/2]
    topk_weights: torch.Tensor,  # [M, topk]
    topk_idx: torch.Tensor,  # [M, topk]
    num_experts: int,
    buffer: Any,
    is_prefill: bool,
    yield_microbatch_fn: Callable[[], None],
    use_fp8_w8a8: bool = False,
    use_fp8_all2all: bool = False,
    use_int8_w8a16: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    block_size_k: int = 128,
    shared_expert_func: Optional[Callable[[], torch.Tensor]] = None,
    origin_num_routed_experts: Optional[int] = None,
) -> torch.Tensor:
    """运行 DeepEP TBO 交错 MoE，通过 yield_microbatch_fn 与对端微批交替推进。"""
    assert hidden_states.shape[1] == w1.shape[2], "Hidden size mismatch"
    assert topk_weights.shape == topk_idx.shape, "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]
    assert use_fp8_w8a8 and use_fp8_all2all, "use_fp8_w8a8 and use_fp8_all2all must be True"
    assert block_size_k == 128, "block_size_k must be 128"
    assert yield_microbatch_fn is not None, "yield_microbatch_fn is required for overlap mode"

    if is_prefill:
        return _prefill_overlap(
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
            yield_microbatch_fn=yield_microbatch_fn,
        )
    return _decode_overlap(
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
        origin_num_routed_experts=origin_num_routed_experts,
        yield_microbatch_fn=yield_microbatch_fn,
    )


def _prefill_overlap(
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
    yield_microbatch_fn: Callable[[], None],
) -> torch.Tensor:
    """Prefill TBO 交错路径（与 Decode 的核心差异：先 capture+yield，再发起 dispatch）。

    Prefill 的 grouped GEMM 需要 CPU 侧先拿到每个本地专家实际接收的 token 数，因此
    ``buffer.dispatch(..., do_cpu_sync=True)`` 会同步阻塞当前 CPU 线程：
    - 若像 Decode 一样先发 dispatch 再 yield，CPU 会卡在 dispatch 内，对端微批无法提交
      计算 kernel，导致计算流空转、无法重叠。
    - 因此这里在 Quant 后先用 ``ElasticBuffer.capture()`` 在计算流打桩并立刻 yield，
      让对端先把 Attention+Quant 异步排进计算流；切回后再以 ``previous_event`` 发起
      dispatch——通信流只需等打桩点（不等待对端计算），从而在 CPU 阻塞等待 dispatch
      期间，GPU 计算流与通信流真正并行重叠。
    - 同理，本方 GEMM 异步排进计算流并释放 ``recv_x`` 后再次 capture+yield，使对端的
      阻塞 dispatch1 与本方 shared0+gemm0 重叠，同时避免两路 ``recv_x`` 并存占显存。
    """
    from deep_ep import ElasticBuffer

    # 1. 量化并在计算流打桩，立刻 yield 让对端先异步提交 Attention+Quant，供后续阻塞 dispatch 重叠。
    qinput_tensor, input_scale = per_token_group_quant_fp8(
        hidden_states,
        block_size_k,
        dtype=w1.dtype,
        use_ue8m0_scales=get_env_use_ue8m0_scales(),
    )
    previous_event = ElasticBuffer.capture()
    yield_microbatch_fn()

    # 2. 发起跨卡 dispatch（do_cpu_sync=True 会阻塞 CPU 等待接收计数；期间 GPU 计算流并行跑对端已排入的计算）。
    recv_x, recv_idx, recv_topk_weights, handle, event = buffer.dispatch(
        (qinput_tensor, input_scale),
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
        expert_alignment=get_mk_alignment_for_contiguous_layout(),
        num_sms=get_ep_num_sms(overlap_with_compute=True),
        previous_event=previous_event,
        async_with_compute_stream=True,
        allocate_on_comm_stream=True,
        do_cpu_sync=True,
        do_handle_copy=False,
        do_expand=True,
        use_tma_aligned_col_major_sf=True,
    )
    # DeepEP internally records dispatch inputs on the comm stream; release them immediately.
    del qinput_tensor, input_scale, recv_idx, topk_idx, topk_weights
    _record_compute_stream(
        [
            recv_x,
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

    # 3. Overlap shared expert with dispatch tail, wait on dispatch, run GEMM, and free recv_x
    #    before yielding so peer dispatch1 overlaps shared0+gemm0 and recv_x0/recv_x1 never coexist.
    shared = shared_expert_func() if shared_expert_func is not None else None
    event.current_stream_wait()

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
    )
    del recv_x, recv_topk_weights

    # 4. 在 combine 前先打桩并 yield：对端切过来跑阻塞 dispatch1（与我方 shared0+gemm0 重叠）
    #    并排入 gemm1，切回后再发 combine0 与对端 gemm1 重叠。
    previous_event = ElasticBuffer.capture()
    yield_microbatch_fn()

    # 5. 发射异步 combine，在 yield 前释放 gather_out/handle 便于分配器及时复用，恢复后等待并累加 shared。
    combined_x, combine_event = _launch_overlap_combine(
        buffer=buffer,
        expert_output=gather_out,
        handle=handle,
        previous_event=previous_event,
    )
    del gather_out, handle
    yield_microbatch_fn()
    combine_event.current_stream_wait()
    if shared is not None:
        combined_x.add_(shared)
    return combined_x


def _decode_overlap(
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
    origin_num_routed_experts: Optional[int],
    yield_microbatch_fn: Callable[[], None],
) -> torch.Tensor:
    """Decode TBO 交错路径（与 Prefill 的核心差异：直接先异步发射 dispatch，再 yield）。

    Decode 使用静态最大接收容量并在设备侧用 masked GEMM 消费计数，无需将专家行数拷回主机，
    因此 ``buffer.dispatch(..., do_cpu_sync=False)`` 是纯异步发射、CPU 立即返回：
    - 可以直接在 dispatch 提交后 yield 给对端提交 Attention+Shared+Quant+dispatch1，
      通信流与计算流自然重叠，不需要像 Prefill 那样提前 capture+yield 延迟发射。
    - 只需两次 yield（dispatch 后与 combine 后），同时支持整段被 Decode CUDA Graph 捕获。
    """
    num_tokens = hidden_states.shape[0]
    hidden_dtype = hidden_states.dtype
    hidden_device = hidden_states.device
    top_k = topk_idx.shape[1]

    # 1. 先算共享专家再量化 dispatch 输入（不占用后续异步通信等待窗口）。
    shared = shared_expert_func() if shared_expert_func is not None else None
    qinput_tensor, input_scale = per_token_group_quant_fp8(
        hidden_states,
        block_size_k,
        dtype=w1.dtype,
        use_ue8m0_scales=get_env_use_ue8m0_scales(),
    )

    # 2. 纯异步 dispatch（do_cpu_sync=False 不阻塞 CPU）：提交后立即释放输入引用再 yield，
    #    便于 CUDA Graph（graph_capture_record_stream_reuse）在通信结束后立刻复用显存。
    recv_x, _, recv_topk_weights, ep_handle, event = buffer.dispatch(
        (qinput_tensor, input_scale),
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_decode(),
        expert_alignment=get_mk_alignment_for_contiguous_layout(),
        num_sms=get_ep_num_sms(overlap_with_compute=True),
        async_with_compute_stream=True,
        allocate_on_comm_stream=False,
        do_cpu_sync=False,
        do_handle_copy=False,
        do_expand=True,
        do_zero_padding=True,
        use_tma_aligned_col_major_sf=True,
    )
    del qinput_tensor, input_scale, topk_idx, topk_weights
    yield_microbatch_fn()
    event.current_stream_wait()

    # 3. Run masked grouped GEMM and reduce expanded rows back to unique tokens.
    logical_experts = origin_num_routed_experts or num_experts
    expected_m = triton.cdiv(num_tokens * buffer.num_ranks * top_k, logical_experts)
    with use_full_deepgemm_sms(hidden_device, enabled=False):
        expert_output = decode_masked_group_gemm(
            recv_x=recv_x,
            expert_token_psum=ep_handle.psum_num_recv_tokens_per_expert,
            expert_alignment=ep_handle.expert_alignment,
            dtype=hidden_dtype,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            expected_m=expected_m,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
        )
    dense_output, compact_metadata = ep_reduce_decode_output(
        expert_output=expert_output,
        route_weights=recv_topk_weights,
        recv_src_metadata=ep_handle.recv_src_metadata,
        num_valid_recv_tokens=ep_handle.psum_num_recv_tokens_per_scaleup_rank[-1:],
    )
    del expert_output, recv_x, recv_topk_weights
    ep_handle.recv_src_metadata = compact_metadata
    del compact_metadata

    # 4. Launch async combine and drop dense_output/ep_handle before yielding so CUDA Graph
    #    graph_capture_record_stream_reuse can reclaim them once combine finishes.
    combined_x, combine_event = _launch_overlap_combine(
        buffer=buffer,
        expert_output=dense_output,
        handle=ep_handle,
        previous_event=None,
    )
    del dense_output, ep_handle
    yield_microbatch_fn()
    combine_event.current_stream_wait()
    if shared is not None:
        combined_x.add_(shared)
    return combined_x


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
) -> torch.Tensor:
    all_tokens = sum(handle.num_recv_tokens_per_expert_list)
    if all_tokens > 0:
        with use_full_deepgemm_sms(hidden_states.device, enabled=False):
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


def _launch_overlap_combine(
    buffer: Any,
    expert_output: torch.Tensor,
    handle: Any,
    previous_event: Optional[Any],
) -> tuple[torch.Tensor, Any]:
    """Launch async DeepEP combine and return immediately so caller can drop inputs before yielding."""
    allocate_on_comm_stream = previous_event is not None
    combined_x, weights, event = buffer.combine(
        expert_output,
        handle,
        topk_weights=None,
        num_sms=get_ep_num_sms(overlap_with_compute=True),
        previous_event=previous_event,
        async_with_compute_stream=True,
        allocate_on_comm_stream=allocate_on_comm_stream,
    )
    if allocate_on_comm_stream:
        _record_compute_stream([combined_x, weights])
    return combined_x, event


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
