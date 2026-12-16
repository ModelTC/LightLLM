import inspect
import os
import torch
import triton
from typing import Any, Callable, Optional

from lightllm.distributed import dist_group_manager
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import silu_and_mul_fwd
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    per_token_group_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_build_chunk_psum_ends,
    ep_copy_chunk_sf_async,
    ep_gather_chunk_async,
    ep_reduce_decode_output,
    ep_silu_and_mul_psum_quant_fp8,
)
from lightllm.utils.device_utils import is_sm90_gpu
from lightllm.utils.envs_utils import (
    get_deepep_num_max_dispatch_tokens_per_rank_prefill,
    get_deepep_num_max_dispatch_tokens_per_rank_decode,
    get_env_start_args,
    get_env_use_ue8m0_scales,
)
from lightllm.utils.log_utils import init_logger
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneKernelType

from .common import GROUP32_EP_METHODS, check_ep_expert_dtype, get_ep_num_sms
from .deepgemm import (
    HAS_DEEPGEMM,
    chunked_expanded_moe_forward,
    decode_masked_group_gemm,
    deep_gemm,
    deepgemm_grouped_fp8_nt_contiguous,
    get_mk_alignment_for_contiguous_layout,
    use_full_deepgemm_sms,
    use_overlap_deepgemm_sms,
)
from .fp4_mega import mega_moe_impl, use_sm100_mega_moe
from .humming import get_ep_expert_alignment, make_humming_prefill_experts
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.ep_balance import PrefillEPBalanceCounters
from lightllm.common.quantization.humming import HUMMING_QUANT_METHODS
from lightllm.common.quantization.w8a8 import STEP927_POW2_B128_MOE_QUANT_METHODS


logger = init_logger(__name__)
_PREFILL_ASYNC_DISPATCH_LOGGED = False
_PREFILL_ASYNC_FALLBACK_LOGGED = False


def _decode_deepep_zero_padding() -> bool:
    """Return whether decode DeepEP dispatch should zero inter-expert alignment gaps."""
    raw = os.getenv("LIGHTLLM_DEEPEP_DECODE_ZERO_PADDING", "0").strip().upper()
    if raw in ("0", "FALSE", "OFF", "NO", ""):
        return False
    if raw in ("1", "TRUE", "ON", "YES"):
        return True
    raise ValueError(f"LIGHTLLM_DEEPEP_DECODE_ZERO_PADDING must be boolean (0/1/true/false), got {raw!r}")


def _decode_adaptive_moe_alignment_enabled() -> bool:
    """Return whether SM90 B128 decode MoE adapts expert_alignment to 64 for small expected_m."""
    raw = os.getenv("LIGHTLLM_DECODE_ADAPTIVE_MOE_ALIGNMENT", "1").strip().upper()
    if raw in ("0", "FALSE", "OFF", "NO"):
        return False
    if raw in ("1", "TRUE", "ON", "YES", ""):
        return True
    raise ValueError(f"LIGHTLLM_DECODE_ADAPTIVE_MOE_ALIGNMENT must be boolean (0/1/true/false), got {raw!r}")


def _decode_split_shared_expert_enabled() -> bool:
    """Return whether decode overlaps shared-expert gate_up+silu with dispatch and down with combine."""
    raw = os.getenv("LIGHTLLM_DECODE_SPLIT_SHARED_EXPERT", "1").strip().upper()
    if raw in ("0", "FALSE", "OFF", "NO"):
        return False
    if raw in ("1", "TRUE", "ON", "YES", ""):
        return True
    raise ValueError(f"LIGHTLLM_DECODE_SPLIT_SHARED_EXPERT must be boolean (0/1/true/false), got {raw!r}")


def _prefill_split_shared_expert_enabled() -> bool:
    """Return whether prefill overlaps shared-expert gate_up+silu with dispatch and down with combine."""
    raw = os.getenv("LIGHTLLM_PREFILL_SPLIT_SHARED_EXPERT", "0").strip().upper()
    if raw in ("0", "FALSE", "OFF", "NO", ""):
        return False
    if raw in ("1", "TRUE", "ON", "YES"):
        return True
    raise ValueError(f"LIGHTLLM_PREFILL_SPLIT_SHARED_EXPERT must be boolean (0/1/true/false), got {raw!r}")


_DECODE_B128_ALIGN64_MAX_EXPECTED_M = 56


def _resolve_decode_b128_expert_alignment(
    *,
    default_alignment: int,
    expected_m: int,
    block_size_k: int,
    w1_scale: Optional[torch.Tensor],
    humming_gemms: Any,
    run_config: Optional[dict],
) -> int:
    """Select 64-row alignment for SM90 FP8 B128 decode when expected_m <= 56.

    SM90 DeepGEMM psum-layout grouped GEMM uses BLOCK_M == expert_alignment.
    At small/medium decode batch sizes (expected_m <= 56, e.g. M <= 448 on EP8
    with 384 experts and topk=6), align=64 cuts wasted M-tile work and expanded
    buffer traffic while preserving bit-exact output and remaining robust under
    DP rank batch skew. For expected_m > 56, keep default_alignment (128).
    """
    if (
        default_alignment != 128
        or (run_config is not None and "expert_alignment" in run_config)
        or humming_gemms is not None
        or block_size_k != 128
        or w1_scale is None
        or w1_scale.dtype == torch.int32
        or expected_m > _DECODE_B128_ALIGN64_MAX_EXPECTED_M
        or not _decode_adaptive_moe_alignment_enabled()
        or not is_sm90_gpu()
        or not HAS_DEEPGEMM
        or deep_gemm is None
        or not hasattr(deep_gemm, "get_mk_alignment_for_contiguous_layout")
        or not hasattr(deep_gemm, "set_mk_alignment_for_contiguous_layout")
        or Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL)
    ):
        return default_alignment
    return 64


def _record_compute_stream(*values) -> None:
    """Record the current compute stream on tensors allocated on the DeepEP comm stream."""
    if not torch.cuda.is_available():
        return
    compute_stream = torch.cuda.current_stream()
    pending = list(values)
    while pending:
        value = pending.pop()
        if isinstance(value, torch.Tensor):
            if value.is_cuda:
                value.record_stream(compute_stream)
        elif isinstance(value, (tuple, list)):
            pending.extend(value)


def _get_dispatch_overlap_ep_num_sms() -> int:
    """Return the DeepEP SM budget for decode dispatch overlapped with shared-expert gate_up."""
    non_overlap_sms = get_ep_num_sms(overlap_with_compute=False)
    combine_sms = getattr(dist_group_manager, "ep_combine_num_sms", None)
    if combine_sms is not None and combine_sms > 0:
        if non_overlap_sms > 0:
            return min(int(non_overlap_sms), int(combine_sms))
        return int(combine_sms)
    return non_overlap_sms


def _prefill_deepep_async_dispatch() -> bool:
    """Return whether prefill DeepEP dispatch should run with do_cpu_sync=False."""
    raw = os.getenv("LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH", "0").strip().upper()
    if raw in ("0", "FALSE", "OFF", "NO", ""):
        return False
    if raw in ("1", "TRUE", "ON", "YES"):
        return True
    raise ValueError(f"LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH must be boolean (0/1/true/false), got {raw!r}")


def _get_prefill_async_max_chunk_rows(all_capacity_rows: int, alignment: int) -> int:
    """Resolve aligned chunk size for tiled async B128 PSUM prefill MoE."""
    raw_psum_chunk = os.getenv("LIGHTLLM_B128_PSUM_MAX_CHUNK_ROWS", "").strip()
    psum_limit = 65536 if not raw_psum_chunk else int(raw_psum_chunk)
    if psum_limit < alignment:
        psum_limit = alignment
    psum_limit = (psum_limit // alignment) * alignment
    return min(all_capacity_rows, psum_limit)


def _callable_supports_psum_layout(fn: Any, op_name: str) -> bool:
    """Return True iff the DeepGEMM grouped-GEMM callable accepts ``use_psum_layout``."""
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
        if "use_psum_layout" in params:
            return True
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return False
    except (TypeError, ValueError):
        pass
    doc = getattr(fn, "__doc__", None) or ""
    if "use_psum_layout" in doc:
        return True
    candidates = [fn]
    closure = getattr(fn, "__closure__", None) or ()
    for cell in closure:
        try:
            candidates.append(cell.cell_contents)
        except ValueError:
            pass
    ops_ns = getattr(getattr(torch, "ops", None), "deep_gemm", None)
    if ops_ns is not None and hasattr(ops_ns, op_name):
        candidates.append(getattr(ops_ns, op_name))
    for cand in candidates:
        schema = getattr(cand, "_schema", None)
        if schema is None:
            default_ov = getattr(cand, "default", None)
            schema = getattr(default_ov, "_schema", None)
        if schema is not None:
            return "use_psum_layout" in str(schema)
    return False


def _deepgemm_supports_psum_layout() -> bool:
    """Return True iff installed deep_gemm exposes a grouped FP8 NT contiguous op with psum layout."""
    if not HAS_DEEPGEMM or deep_gemm is None:
        return False
    for name in ("m_grouped_gemm_fp8_fp8_bf16_nt_contiguous", "m_grouped_fp8_gemm_nt_contiguous"):
        fn = getattr(deep_gemm, name, None)
        if fn is not None:
            return _callable_supports_psum_layout(fn, name)
    return False


def _can_use_prefill_async_dispatch(
    *,
    hidden_dtype: torch.dtype,
    q_dtype: torch.dtype,
    w1: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2: torch.Tensor,
    w2_scale: Optional[torch.Tensor],
    block_size_k: int,
    alignment: int,
    previous_event: Optional[Any],
    humming_gemms: Any,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
) -> tuple[bool, str]:
    """Check rank-uniform eligibility for zero-sync prefill DeepEP dispatch.

    Never depends on local batch size or received token counts so all EP ranks
    enter the exact same DeepEP collective mode.
    """
    if previous_event is not None:
        return False, "previous_event is set"
    if Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL):
        return False, "autotune warmup active"
    if humming_gemms is not None:
        return False, "humming_gemms active"
    if block_size_k != 128:
        return False, f"unsupported block_size_k={block_size_k}"
    if hidden_dtype != torch.bfloat16:
        return False, f"unsupported hidden_dtype={hidden_dtype}"
    if q_dtype != torch.float8_e4m3fn or w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        return False, "requires float8_e4m3fn activations and weights"
    if w1_scale is None or w2_scale is None or w1_scale.dtype == torch.int32 or w2_scale.dtype == torch.int32:
        return False, "requires non-int32 FP8 block scales"
    if w1.shape[1] % (2 * block_size_k) != 0:
        return False, f"intermediate_size {w1.shape[1] // 2} not divisible by block_size_k={block_size_k}"
    if alpha is not None and clamp_up_add_one:
        return False, "clamped activation with clamp_up_add_one=True uses sync path"
    if not is_sm90_gpu() or not _deepgemm_supports_psum_layout():
        return False, "requires SM90 GPU with deep_gemm psum layout support"
    if alignment != get_mk_alignment_for_contiguous_layout():
        return False, f"alignment {alignment} != DeepGEMM contiguous alignment"
    return True, ""


def _prefill_async_expanded_moe_forward(
    *,
    recv_x: tuple[torch.Tensor, torch.Tensor],
    recv_topk_weights: torch.Tensor,
    recv_src_metadata: torch.Tensor,
    expert_ends: torch.Tensor,
    num_valid_recv_tokens: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    block_size_k: int,
    hidden_dtype: torch.dtype,
    alignment: int,
    expected_m_base: int,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    use_ue8m0_scales: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute tiled B128 PSUM prefill MoE with zero host-device synchronization.

    Returns ``(dense_output, compact_metadata)`` sized to ``recv_src_metadata.shape[0]``
    so DeepEP combine uses its native GPU-count branch.
    """
    device = recv_x[0].device
    q_dtype = recv_x[0].dtype
    all_capacity_rows = recv_x[0].shape[0]
    max_recv_tokens = recv_src_metadata.shape[0]
    intermediate_twice = w1.shape[1]
    intermediate_size = intermediate_twice // 2
    hidden_size = w2.shape[1]
    assert all_capacity_rows > 0 and all_capacity_rows % alignment == 0
    assert expert_ends.ndim == 1 and expert_ends.numel() == w1.shape[0]

    max_chunk_rows = _get_prefill_async_max_chunk_rows(all_capacity_rows, alignment)
    assert max_chunk_rows > 0 and max_chunk_rows % alignment == 0

    all_chunk_ends = ep_build_chunk_psum_ends(expert_ends, max_chunk_rows, all_capacity_rows)
    num_chunks = int(all_chunk_ends.shape[0])
    total_expanded_end = expert_ends[-1:]

    # Reuse one flat BF16 workspace for gemm_out_a and gemm_out_b (strictly non-overlapping
    # liveness on the compute stream) plus one FP8 activation buffer and flat scale storage.
    work_bf16 = torch.empty(
        (max_chunk_rows * max(intermediate_twice, hidden_size),),
        dtype=hidden_dtype,
        device=device,
    )
    qsilu_out_buf = torch.empty(
        (max_chunk_rows, intermediate_size),
        dtype=q_dtype,
        device=device,
    )
    num_q_scale_cols = intermediate_size // block_size_k
    qsilu_scale_flat = torch.empty(
        (num_q_scale_cols * triton.cdiv(max_chunk_rows, 4) * 4,),
        dtype=torch.float32,
        device=device,
    )
    num_in_scale_cols = recv_x[1].shape[1]
    need_sf_repack = (
        num_chunks > 1
        or recv_x[1].stride(0) != 1
        or recv_x[1].stride(1) != triton.cdiv(all_capacity_rows, 4) * 4
    )
    chunk_sf_flat = (
        torch.empty(
            (num_in_scale_cols * triton.cdiv(max_chunk_rows, 4) * 4,),
            dtype=recv_x[1].dtype,
            device=device,
        )
        if need_sf_repack
        else None
    )
    dense_output = torch.empty((max_recv_tokens, hidden_size), dtype=hidden_dtype, device=device)
    compact_metadata = torch.empty_like(recv_src_metadata)

    for chunk_index in range(num_chunks):
        chunk_start = chunk_index * max_chunk_rows
        chunk_end = min(chunk_start + max_chunk_rows, all_capacity_rows)
        chunk_rows = chunk_end - chunk_start
        chunk_ends = all_chunk_ends[chunk_index]
        chunk_expected_m = max(1, min(chunk_rows, expected_m_base))
        aligned_chunk_m = triton.cdiv(chunk_rows, 4) * 4

        if need_sf_repack:
            chunk_sf = chunk_sf_flat[: num_in_scale_cols * aligned_chunk_m].view(
                num_in_scale_cols, aligned_chunk_m
            ).T[:chunk_rows]
            ep_copy_chunk_sf_async(
                recv_x[1],
                chunk_sf,
                chunk_start,
                chunk_rows,
                total_expanded_end,
                expert_alignment=alignment,
                skip_if_empty=chunk_index > 0,
            )
            chunk_x = (recv_x[0][chunk_start:chunk_end], chunk_sf)
        else:
            chunk_x = recv_x

        gemm_out_a = work_bf16[: chunk_rows * intermediate_twice].view(chunk_rows, intermediate_twice)
        deepgemm_grouped_fp8_nt_contiguous(
            chunk_x,
            (w1, w1_scale),
            gemm_out_a,
            chunk_ends,
            use_psum_layout=True,
            expected_m_for_psum_layout=chunk_expected_m,
        )

        qsilu_out = qsilu_out_buf[:chunk_rows]
        qsilu_scale = qsilu_scale_flat[: num_q_scale_cols * aligned_chunk_m].view(
            num_q_scale_cols, aligned_chunk_m
        ).T[:chunk_rows]
        ep_silu_and_mul_psum_quant_fp8(
            input=gemm_out_a,
            output=qsilu_out,
            output_scale=qsilu_scale,
            expert_ends=chunk_ends,
            expert_alignment=alignment,
            group_size=block_size_k,
            total_expanded_end=total_expanded_end,
            chunk_start=chunk_start,
            skip_if_empty=chunk_index > 0,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            use_ue8m0_scales=use_ue8m0_scales,
        )

        gemm_out_b = work_bf16[: chunk_rows * hidden_size].view(chunk_rows, hidden_size)
        deepgemm_grouped_fp8_nt_contiguous(
            (qsilu_out, qsilu_scale),
            (w2, w2_scale),
            gemm_out_b,
            chunk_ends,
            use_psum_layout=True,
            expected_m_for_psum_layout=chunk_expected_m,
        )

        ep_gather_chunk_async(
            chunk=gemm_out_b,
            chunk_start=chunk_start,
            weights=recv_topk_weights,
            recv_src_metadata=recv_src_metadata,
            num_valid_recv_tokens=num_valid_recv_tokens,
            total_expanded_end=total_expanded_end,
            output=dense_output,
            compact_metadata=compact_metadata if chunk_index == 0 else None,
            init_output=chunk_index == 0,
        )

    del work_bf16, qsilu_out_buf, qsilu_scale_flat, chunk_sf_flat, all_chunk_ends
    return dense_output, compact_metadata


def _get_combine_ep_num_sms(overlap_with_compute: bool) -> int:
    """Return the DeepEP SM budget for combine, honoring configured decode/prefill combine SMs."""
    if overlap_with_compute:
        combine_sms = getattr(dist_group_manager, "ep_combine_num_sms", None)
        if combine_sms is not None and combine_sms > 0:
            return int(combine_sms)
    return get_ep_num_sms(overlap_with_compute=overlap_with_compute)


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
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    shared_expert_func: Optional[Callable[[], torch.Tensor]] = None,
    ep_balance_counters: Optional[PrefillEPBalanceCounters] = None,
    *,
    shared_expert_dispatch_func: Optional[Callable[[], Any]] = None,
    shared_expert_combine_func: Optional[Callable[[Any], torch.Tensor]] = None,
):
    assert (limit is None and alpha is None) or (limit is not None and alpha is not None)
    if (shared_expert_dispatch_func is None) != (shared_expert_combine_func is None):
        raise ValueError(
            "shared_expert_dispatch_func and shared_expert_combine_func must either both be provided or both be None"
        )
    effective_shared_expert_func = (
        shared_expert_func
        if shared_expert_func is not None
        else (
            (lambda: shared_expert_combine_func(shared_expert_dispatch_func()))
            if shared_expert_dispatch_func is not None
            else None
        )
    )
    check_ep_expert_dtype(quant_method)
    if use_sm100_mega_moe(quant_method):
        if limit is not None and clamp_up_add_one:
            raise NotImplementedError("FP4 Mega MoE does not support clamp_up_add_one=True")
        # Mega MoE has no split combine, so the shared expert cannot overlap it.
        shared = effective_shared_expert_func() if effective_shared_expert_func is not None else None
        routed = mega_moe_impl(
            hidden_states,
            w13,
            w2,
            topk_weights,
            topk_idx,
            quant_method,
            num_experts=num_experts,
            activation_clamp=limit,
        )
        return routed if shared is None else routed + shared

    method_name = getattr(quant_method, "method_name", None)
    humming_gemms = (w13.humming_gemm, w2.humming_gemm) if method_name in HUMMING_QUANT_METHODS else None
    use_ue8m0_scales = (
        method_name in GROUP32_EP_METHODS
        or method_name in STEP927_POW2_B128_MOE_QUANT_METHODS
        or get_env_use_ue8m0_scales()
    )
    call_fn = humming_prefill_experts if (humming_gemms is not None and is_prefill) else fused_experts_impl
    return call_fn(
        hidden_states=hidden_states,
        w1=w13.weight,
        w2=w2.weight,
        topk_weights=topk_weights,
        topk_idx=topk_idx,
        num_experts=num_experts,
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
        shared_expert_dispatch_func=shared_expert_dispatch_func,
        shared_expert_combine_func=shared_expert_combine_func,
        humming_gemms=humming_gemms,
        use_ue8m0_scales=use_ue8m0_scales,
        expert_alignment=get_ep_expert_alignment(quant_method),
        ep_balance_counters=ep_balance_counters,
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
    humming_gemms=None,
    use_ue8m0_scales: Optional[bool] = None,
    expert_alignment: Optional[int] = None,
    run_config: Optional[dict] = None,
    ep_balance_counters: Optional[PrefillEPBalanceCounters] = None,
    *,
    shared_expert_dispatch_func: Optional[Callable[[], Any]] = None,
    shared_expert_combine_func: Optional[Callable[[Any], torch.Tensor]] = None,
):
    # Check constraints.
    assert (
        hidden_states.shape[1] == w1.shape[2]
        or (w1.dtype == torch.int8 and hidden_states.shape[1] == w1.shape[2] * 2)
        or humming_gemms is not None
    ), "Hidden size mismatch"
    assert topk_weights.shape == topk_idx.shape, "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]
    if (shared_expert_dispatch_func is None) != (shared_expert_combine_func is None):
        raise ValueError(
            "shared_expert_dispatch_func and shared_expert_combine_func must either both be provided or both be None"
        )
    effective_shared_expert_func = (
        shared_expert_func
        if shared_expert_func is not None
        else (
            (lambda: shared_expert_combine_func(shared_expert_dispatch_func()))
            if shared_expert_dispatch_func is not None
            else None
        )
    )

    # qaunt hidden_states
    assert use_fp8_w8a8 and use_fp8_all2all, "use_fp8_w8a8 and use_fp8_all2all must be True"
    assert block_size_k in (32, 128), f"block_size_k must be 32 or 128, got {block_size_k}"
    effective_ue8m0 = (
        block_size_k == 32 or get_env_use_ue8m0_scales() if use_ue8m0_scales is None else use_ue8m0_scales
    )
    q_dtype = w1.dtype if w1.dtype == torch.float8_e4m3fn else torch.float8_e4m3fn
    humming_schedule = (0, 0) if run_config is None else run_config.get("humming_schedule", (0, 0))
    if run_config is not None and "expert_alignment" in run_config:
        alignment = run_config["expert_alignment"]
    elif expert_alignment is not None:
        alignment = expert_alignment
    elif block_size_k == 32 and (w1_scale is None or w1_scale.dtype != torch.int32):
        alignment = 32
    else:
        alignment = get_mk_alignment_for_contiguous_layout()
    # With serialized forward submissions and no microbatch overlap, routed GEMMs run
    # after the dispatch wait and before combine, which can overlap the shared expert.
    args = get_env_start_args()
    use_full_sms = previous_event is None and not (
        args.enable_prefill_microbatch_overlap or args.enable_decode_microbatch_overlap
    )
    if is_prefill:
        global _PREFILL_ASYNC_DISPATCH_LOGGED, _PREFILL_ASYNC_FALLBACK_LOGGED
        use_async_dispatch = False
        if _prefill_deepep_async_dispatch():
            use_async_dispatch, fallback_reason = _can_use_prefill_async_dispatch(
                hidden_dtype=hidden_states.dtype,
                q_dtype=q_dtype,
                w1=w1,
                w1_scale=w1_scale,
                w2=w2,
                w2_scale=w2_scale,
                block_size_k=block_size_k,
                alignment=alignment,
                previous_event=previous_event,
                humming_gemms=humming_gemms,
                alpha=alpha,
                limit=limit,
                clamp_up_add_one=clamp_up_add_one,
            )
            if use_async_dispatch and not _PREFILL_ASYNC_DISPATCH_LOGGED:
                _PREFILL_ASYNC_DISPATCH_LOGGED = True
                logger.info(
                    "LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH=1 active (do_cpu_sync=False, tiled B128 PSUM); "
                    "ep_balance_monitor_bypassed=%s",
                    ep_balance_counters is not None,
                )
            elif not use_async_dispatch and not _PREFILL_ASYNC_FALLBACK_LOGGED and fallback_reason != "autotune warmup active":
                _PREFILL_ASYNC_FALLBACK_LOGGED = True
                logger.info(
                    "LIGHTLLM_PREFILL_DEEPEP_ASYNC_DISPATCH=1 falling back to do_cpu_sync=True (%s)",
                    fallback_reason,
                )

        use_split_shared = (
            use_full_sms
            and shared_expert_dispatch_func is not None
            and shared_expert_combine_func is not None
            and _prefill_split_shared_expert_enabled()
            and not Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL)
        )

        qinput_tensor, input_scale = per_token_group_quant_fp8(
            hidden_states, block_size_k, dtype=q_dtype, use_ue8m0_scales=effective_ue8m0
        )
        if use_async_dispatch:
            if use_split_shared:
                from deep_ep import ElasticBuffer

                dispatch_prev_event = ElasticBuffer.capture()
                dispatch_sms = _get_dispatch_overlap_ep_num_sms()
                recv_x, recv_topk_idx, recv_topk_weights, handle, dispatch_event = buffer.dispatch(
                    (qinput_tensor, input_scale),
                    topk_idx=topk_idx,
                    topk_weights=topk_weights,
                    num_experts=num_experts,
                    num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
                    expert_alignment=alignment,
                    num_sms=dispatch_sms,
                    previous_event=dispatch_prev_event,
                    async_with_compute_stream=True,
                    allocate_on_comm_stream=True,
                    do_cpu_sync=False,
                    do_handle_copy=False,
                    do_expand=True,
                    do_zero_padding=True,
                    use_tma_aligned_col_major_sf=True,
                )
                try:
                    _record_compute_stream(
                        recv_x,
                        recv_topk_idx,
                        recv_topk_weights,
                        getattr(handle, "topk_idx", None),
                        getattr(handle, "psum_num_recv_tokens_per_scaleup_rank", None),
                        getattr(handle, "psum_num_recv_tokens_per_expert", None),
                        getattr(handle, "num_unaligned_recv_tokens_per_expert", None),
                        getattr(handle, "recv_src_metadata", None),
                        getattr(handle, "dst_buffer_slot_idx", None),
                        getattr(handle, "token_metadata_at_forward", None),
                        getattr(handle, "channel_linked_list", None),
                    )
                    with use_overlap_deepgemm_sms(hidden_states.device, dispatch_sms, enabled=True):
                        shared_mid = shared_expert_dispatch_func()
                finally:
                    dispatch_event.current_stream_wait()
                    del qinput_tensor, input_scale
                combine_shared_func = lambda: shared_expert_combine_func(shared_mid)
            else:
                recv_x, _, recv_topk_weights, handle, _ = buffer.dispatch(
                    (qinput_tensor, input_scale),
                    topk_idx=topk_idx,
                    topk_weights=topk_weights,
                    num_experts=num_experts,
                    num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
                    expert_alignment=alignment,
                    num_sms=get_ep_num_sms(overlap_with_compute=False),
                    previous_event=None,
                    async_with_compute_stream=False,
                    allocate_on_comm_stream=False,
                    do_cpu_sync=False,
                    do_handle_copy=False,
                    do_expand=True,
                    do_zero_padding=True,
                    use_tma_aligned_col_major_sf=True,
                )
                del qinput_tensor, input_scale
                combine_shared_func = effective_shared_expert_func

            # Host-only tuning hint for DeepGEMM PSUM scheduler; zero device sync.
            expected_m_base = max(
                1,
                triton.cdiv(max(1, hidden_states.shape[0]) * buffer.num_ranks * topk_idx.shape[1], num_experts),
            )
            with use_full_deepgemm_sms(hidden_states.device, enabled=use_full_sms):
                dense_output, compact_metadata = _prefill_async_expanded_moe_forward(
                    recv_x=recv_x,
                    recv_topk_weights=recv_topk_weights,
                    recv_src_metadata=handle.recv_src_metadata,
                    expert_ends=handle.psum_num_recv_tokens_per_expert,
                    num_valid_recv_tokens=handle.psum_num_recv_tokens_per_scaleup_rank[-1:],
                    w1=w1,
                    w1_scale=w1_scale,
                    w2=w2,
                    w2_scale=w2_scale,
                    block_size_k=block_size_k,
                    hidden_dtype=hidden_states.dtype,
                    alignment=alignment,
                    expected_m_base=expected_m_base,
                    alpha=alpha,
                    limit=limit,
                    clamp_up_add_one=clamp_up_add_one,
                    use_ue8m0_scales=effective_ue8m0,
                )
            del recv_x, recv_topk_weights
            handle.recv_src_metadata = compact_metadata

            return _combine_with_optional_shared_expert(
                buffer,
                dense_output,
                handle,
                previous_event=None,
                allocate_on_comm_stream=False,
                shared_expert_func=combine_shared_func,
            )

        allocate_on_comm_stream = previous_event is not None
        if use_split_shared:
            from deep_ep import ElasticBuffer

            dispatch_prev_event = ElasticBuffer.capture()
            dispatch_sms = _get_dispatch_overlap_ep_num_sms()
            recv_x, recv_topk_idx, recv_topk_weights, handle, dispatch_event = buffer.dispatch(
                (qinput_tensor, input_scale),
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                num_experts=num_experts,
                num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
                expert_alignment=alignment,
                num_sms=dispatch_sms,
                previous_event=dispatch_prev_event,
                async_with_compute_stream=True,
                allocate_on_comm_stream=True,
                do_cpu_sync=True,
                do_handle_copy=False,
                do_expand=True,
                use_tma_aligned_col_major_sf=True,
            )
            try:
                _record_compute_stream(
                    recv_x,
                    recv_topk_idx,
                    recv_topk_weights,
                    getattr(handle, "topk_idx", None),
                    getattr(handle, "psum_num_recv_tokens_per_scaleup_rank", None),
                    getattr(handle, "psum_num_recv_tokens_per_expert", None),
                    getattr(handle, "num_unaligned_recv_tokens_per_expert", None),
                    getattr(handle, "recv_src_metadata", None),
                    getattr(handle, "dst_buffer_slot_idx", None),
                    getattr(handle, "token_metadata_at_forward", None),
                    getattr(handle, "channel_linked_list", None),
                )
                if ep_balance_counters is not None:
                    # Count the expanded rows produced by this dispatch, including alignment padding.
                    ep_balance_counters.accumulate(
                        route_load=topk_idx.numel(),
                        compute_load=recv_x[0].shape[0],
                    )
                with use_overlap_deepgemm_sms(hidden_states.device, dispatch_sms, enabled=True):
                    shared_mid = shared_expert_dispatch_func()
            finally:
                dispatch_event.current_stream_wait()
                del qinput_tensor, input_scale
            combine_shared_func = lambda: shared_expert_combine_func(shared_mid)
        else:
            recv_x, _, recv_topk_weights, handle, _ = buffer.dispatch(
                (qinput_tensor, input_scale),
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                num_experts=num_experts,
                num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
                expert_alignment=alignment,
                num_sms=get_ep_num_sms(overlap_with_compute=False),
                previous_event=previous_event,
                async_with_compute_stream=False,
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
            del qinput_tensor, input_scale
            combine_shared_func = effective_shared_expert_func

        all_tokens = sum(handle.num_recv_tokens_per_expert_list)
        if all_tokens > 0:
            with use_full_deepgemm_sms(hidden_states.device, enabled=use_full_sms):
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
                    hidden_dtype=hidden_states.dtype,
                    alpha=alpha,
                    limit=limit,
                    clamp_up_add_one=clamp_up_add_one,
                    expert_ends=getattr(handle, "psum_num_recv_tokens_per_expert", None),
                    humming_gemms=humming_gemms,
                    expert_alignment=alignment,
                    humming_schedule=humming_schedule,
                    use_ue8m0_scales=effective_ue8m0,
                )
        else:
            gather_out = torch.empty(
                (handle.recv_src_metadata.shape[0], w2.shape[1]),
                device=recv_x[0].device,
                dtype=hidden_states.dtype,
            )
            ######################################## warning ##################################################
            # A rank may receive no tokens during autotune warmup. Run one dummy token through
            # silu_and_mul_fwd so the empty rank matches the first kernel call made by non-empty ranks.
            # This branch does not synchronize additional calls caused by different positive chunk counts.
            if Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL):
                N = w1.shape[1]
                _gemm_out_a = torch.zeros((1, N), device=hidden_states.device, dtype=hidden_states.dtype)
                _silu_out = torch.zeros((1, N // 2), device=hidden_states.device, dtype=hidden_states.dtype)
                silu_and_mul_fwd(
                    _gemm_out_a.view(-1, N),
                    _silu_out,
                    alpha=alpha,
                    limit=limit,
                    clamp_up_add_one=clamp_up_add_one,
                )
                _gemm_out_a, _silu_out = None, None
        del recv_x

        combined_x = _combine_with_optional_shared_expert(
            buffer,
            gather_out,
            handle,
            previous_event,
            allocate_on_comm_stream,
            combine_shared_func,
        )
        return combined_x

    qinput_tensor, input_scale = per_token_group_quant_fp8(
        hidden_states, block_size_k, dtype=q_dtype, use_ue8m0_scales=effective_ue8m0
    )
    expected_m = triton.cdiv(hidden_states.shape[0] * buffer.num_ranks * topk_idx.shape[1], num_experts)
    decode_alignment = _resolve_decode_b128_expert_alignment(
        default_alignment=alignment,
        expected_m=expected_m,
        block_size_k=block_size_k,
        w1_scale=w1_scale,
        humming_gemms=humming_gemms,
        run_config=run_config,
    )
    use_split_shared = (
        use_full_sms
        and shared_expert_dispatch_func is not None
        and shared_expert_combine_func is not None
        and _decode_split_shared_expert_enabled()
    )
    if use_split_shared:
        from deep_ep import ElasticBuffer

        dispatch_prev_event = ElasticBuffer.capture()
        dispatch_sms = _get_dispatch_overlap_ep_num_sms()
        recv_x, recv_topk_idx, recv_topk_weights, ep_handle, dispatch_event = buffer.dispatch(
            (qinput_tensor, input_scale),
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=num_experts,
            num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_decode(),
            expert_alignment=decode_alignment,
            num_sms=dispatch_sms,
            previous_event=dispatch_prev_event,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
            do_cpu_sync=False,
            do_handle_copy=False,
            do_expand=True,
            do_zero_padding=_decode_deepep_zero_padding(),
            use_tma_aligned_col_major_sf=True,
        )
        try:
            _record_compute_stream(
                recv_x,
                recv_topk_idx,
                recv_topk_weights,
                getattr(ep_handle, "topk_idx", None),
                getattr(ep_handle, "psum_num_recv_tokens_per_scaleup_rank", None),
                getattr(ep_handle, "psum_num_recv_tokens_per_expert", None),
                getattr(ep_handle, "num_unaligned_recv_tokens_per_expert", None),
                getattr(ep_handle, "recv_src_metadata", None),
                getattr(ep_handle, "dst_buffer_slot_idx", None),
                getattr(ep_handle, "token_metadata_at_forward", None),
                getattr(ep_handle, "channel_linked_list", None),
            )
            with use_overlap_deepgemm_sms(hidden_states.device, dispatch_sms, enabled=True):
                shared_mid = shared_expert_dispatch_func()
        finally:
            # Always join the async dispatch stream before unwinding or releasing
            # cached routing/quantized inputs so allocator reuse cannot race dispatch.
            dispatch_event.current_stream_wait()
            del qinput_tensor, input_scale
        combine_shared_func = lambda: shared_expert_combine_func(shared_mid)
    else:
        recv_x, _, recv_topk_weights, ep_handle, _ = buffer.dispatch(
            (qinput_tensor, input_scale),
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=num_experts,
            num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_decode(),
            expert_alignment=decode_alignment,
            num_sms=get_ep_num_sms(overlap_with_compute=False),
            async_with_compute_stream=False,
            allocate_on_comm_stream=False,
            do_cpu_sync=False,
            do_handle_copy=False,
            do_expand=True,
            do_zero_padding=_decode_deepep_zero_padding(),
            use_tma_aligned_col_major_sf=True,
        )
        del qinput_tensor, input_scale
        combine_shared_func = effective_shared_expert_func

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
            block_size_k=block_size_k,
            humming_gemms=humming_gemms,
            use_ue8m0_scales=effective_ue8m0,
        )
    # 阶段 1：把按 expert 展开的输出归约回去重接收 token 布局。
    dense_output, compact_metadata = ep_reduce_decode_output(
        expert_output=expert_output,
        route_weights=recv_topk_weights,
        recv_src_metadata=ep_handle.recv_src_metadata,
        num_valid_recv_tokens=ep_handle.psum_num_recv_tokens_per_scaleup_rank[-1:],
    )
    del expert_output
    ep_handle.recv_src_metadata = compact_metadata

    # compact metadata 的第一个 top-k 槽位指向同序 dense row，其余槽位置为 -1。
    return _combine_with_optional_shared_expert(
        buffer,
        dense_output,
        ep_handle,
        previous_event=None,
        allocate_on_comm_stream=False,
        shared_expert_func=combine_shared_func,
    )


def _combine_with_optional_shared_expert(
    buffer,
    expert_output: torch.Tensor,
    handle,
    previous_event,
    allocate_on_comm_stream: bool,
    shared_expert_func: Optional[Callable[[], torch.Tensor]],
):
    """Launch combine, optionally running the shared expert while the transfer is in flight."""
    overlap = shared_expert_func is not None
    if overlap:
        # Combine waits for the routed GEMM, then the shared expert overlaps the transfer.
        from deep_ep import ElasticBuffer

        previous_event = ElasticBuffer.capture()
        allocate_on_comm_stream = True
    ep_sms = _get_combine_ep_num_sms(overlap_with_compute=overlap)
    combined_x, _, event = buffer.combine(
        expert_output,
        handle,
        topk_weights=None,
        num_sms=ep_sms,
        previous_event=previous_event,
        async_with_compute_stream=overlap,
        allocate_on_comm_stream=allocate_on_comm_stream,
    )
    if allocate_on_comm_stream and combined_x.is_cuda:
        # 输出在通信流上分配，后续在计算流上使用。再登记一次计算流，
        # 引用归零时分配器才会等这条流上已经排队的 kernel 结束。
        combined_x.record_stream(torch.cuda.current_stream())
    if overlap:
        try:
            with use_overlap_deepgemm_sms(expert_output.device, ep_sms, enabled=True):
                shared = shared_expert_func()
        finally:
            event.current_stream_wait()
        combined_x.add_(shared)
    return combined_x


humming_prefill_experts = make_humming_prefill_experts(fused_experts_impl)
