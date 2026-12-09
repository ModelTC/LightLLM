import os
import threading
import torch
import triton
from contextlib import contextmanager
from typing import List, Optional, Tuple

from lightllm.utils.log_utils import init_logger
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_fwd,
    silu_and_mul_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul_mix_quant_ep import (
    silu_and_mul_masked_post_quant_fwd,
    silu_and_mul_psum_post_quant_fwd,
)
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    per_token_group_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_gemm_kernel import (
    expanded_grouped_fp8_gemm,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_aligned_expert_offsets,
    ep_build_m_indices,
    ep_compact_metadata,
    ep_gather_chunk,
    ep_zero_padding,
)
from lightllm.utils.envs_utils import get_env_use_ue8m0_scales
from lightllm.utils.device_utils import is_hopper, is_sm90_gpu, is_sm100_gpu
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneKernelType

logger = init_logger(__name__)

deep_gemm = None
try:
    import deep_gemm

    HAS_DEEPGEMM = True
except Exception:
    logger.warning("no deepep or deep_gemm")
    HAS_DEEPGEMM = False


# ==================== Prefill / Decode 公共接口 ====================


def _get_deep_gemm_sms_api():
    """Return (get_num_sms, set_num_sms) using the same fallback order as communication_op."""
    if deep_gemm is None:
        return None, None
    get_num_sms = getattr(deep_gemm, "get_num_sms", None)
    set_num_sms = getattr(deep_gemm, "set_num_sms", None)
    if get_num_sms is None or set_num_sms is None:
        try:
            from deep_gemm.jit_kernels import utils as dg_utils

            if get_num_sms is None:
                get_num_sms = getattr(dg_utils, "get_num_sms", None)
            if set_num_sms is None:
                set_num_sms = getattr(dg_utils, "set_num_sms", None)
        except Exception:
            pass
    return get_num_sms, set_num_sms


@contextmanager
def use_full_deepgemm_sms(device: torch.device, *, enabled: bool = True):
    """Scope the worker's DeepGEMM launch budget to a serial compute stage."""
    get_num_sms, set_num_sms = _get_deep_gemm_sms_api()
    if not enabled or get_num_sms is None or set_num_sms is None:
        yield
        return

    previous = get_num_sms()
    full = torch.cuda.get_device_properties(device).multi_processor_count
    if previous == full:
        yield
        return

    set_num_sms(full)
    try:
        yield
    finally:
        set_num_sms(previous)


@contextmanager
def use_overlap_deepgemm_sms(device: torch.device, ep_overlap_sms: int, *, enabled: bool = True):
    """Reserve DeepEP overlap SMs from DeepGEMM strictly for the combine-overlap window."""
    get_num_sms, set_num_sms = _get_deep_gemm_sms_api()
    if not enabled or ep_overlap_sms <= 0 or get_num_sms is None or set_num_sms is None:
        yield
        return

    previous = get_num_sms()
    full = torch.cuda.get_device_properties(device).multi_processor_count
    target = max(full - ep_overlap_sms, 2)
    if previous <= target:
        yield
        return

    set_num_sms(target)
    try:
        yield
    finally:
        set_num_sms(previous)


_DEEPGEMM_MK_ALIGNMENT_LOCK = threading.RLock()


def get_mk_alignment_for_contiguous_layout() -> int:
    """返回 DeepGEMM contiguous grouped GEMM 使用的 M 对齐值。"""
    assert HAS_DEEPGEMM
    with _DEEPGEMM_MK_ALIGNMENT_LOCK:
        return deep_gemm.get_mk_alignment_for_contiguous_layout()


def set_mk_alignment_for_contiguous_layout(alignment: int) -> None:
    """设置 DeepGEMM contiguous grouped GEMM 使用的 M 对齐值。"""
    assert HAS_DEEPGEMM
    with _DEEPGEMM_MK_ALIGNMENT_LOCK:
        deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)


@contextmanager
def use_deepgemm_mk_alignment(alignment: Optional[int]):
    """Temporarily set DeepGEMM contiguous M-alignment and restore it on exit."""
    if (
        alignment is None
        or not HAS_DEEPGEMM
        or deep_gemm is None
        or not hasattr(deep_gemm, "get_mk_alignment_for_contiguous_layout")
        or not hasattr(deep_gemm, "set_mk_alignment_for_contiguous_layout")
    ):
        yield
        return

    with _DEEPGEMM_MK_ALIGNMENT_LOCK:
        previous = deep_gemm.get_mk_alignment_for_contiguous_layout()
        if previous == alignment:
            yield
            return

        deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)
        try:
            yield
        finally:
            deep_gemm.set_mk_alignment_for_contiguous_layout(previous)


def deepgemm_grouped_fp8_nt_contiguous(
    input_tuple: Tuple[torch.Tensor, torch.Tensor],
    w_tuple: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    use_psum_layout: bool = False,
    expected_m_for_psum_layout: Optional[int] = None,
):
    """调用不同版本的 DeepGEMM contiguous grouped GEMM。

    ``m_indices`` 在两种布局下的含义不同：

    - 普通布局：shape 为 ``[M]``，逐行记录输入使用的 expert ID。
    - psum 布局：shape 为 ``[expert_num]``，第 i 项记录 expert i 最后一个
      有效行的后一位置。expert 0 的起点为 0；其余 expert 的起点是前一个
      expert 的结束位置向上对齐到 DeepGEMM M 对齐边界后的结果。
    """
    if not HAS_DEEPGEMM:
        raise RuntimeError("deep_gemm does not provide grouped_gemm_fp8 NT contiguous GEMM kernel in this version")

    if hasattr(deep_gemm, "m_grouped_gemm_fp8_fp8_bf16_nt_contiguous"):
        if not use_psum_layout:
            return deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_contiguous(
                lhs=input_tuple,
                rhs=w_tuple,
                out=out,
                m_indices=m_indices,
            )
        return deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_contiguous(
            lhs=input_tuple,
            rhs=w_tuple,
            out=out,
            m_indices=m_indices,
            use_psum_layout=True,
            expected_m_for_psum_layout=expected_m_for_psum_layout,
        )

    if hasattr(deep_gemm, "m_grouped_fp8_gemm_nt_contiguous"):
        return deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            a=input_tuple,
            b=w_tuple,
            d=out,
            grouped_layout=m_indices,
            use_psum_layout=use_psum_layout,
            expected_m_for_psum_layout=expected_m_for_psum_layout,
        )

    raise RuntimeError("deep_gemm does not provide grouped_gemm_fp8 NT contiguous GEMM kernel in this version")


def deepgemm_grouped_fp8_fp4_nt_contiguous(
    input_tuple: Tuple[torch.Tensor, torch.Tensor],
    w_tuple: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    grouped_layout: torch.Tensor,
    use_psum_layout: bool = False,
):
    if HAS_DEEPGEMM and hasattr(deep_gemm, "m_grouped_fp8_fp4_gemm_nt_contiguous"):
        return deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            input_tuple,
            w_tuple,
            out,
            grouped_layout,
            use_psum_layout=use_psum_layout,
            recipe=(1, 1, 32),
        )
    raise RuntimeError("deep_gemm does not provide grouped fp8-fp4 NT contiguous GEMM kernel")


# ==================== Decode 接口 ====================


def decode_masked_group_gemm(
    recv_x: Tuple[torch.Tensor, torch.Tensor],
    expert_token_psum: torch.Tensor,
    expert_alignment: int,
    dtype: torch.dtype,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    expected_m: int,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    block_size_k: int = 128,
    humming_gemms=None,
    use_ue8m0_scales: bool = False,
):
    """在 ElasticBuffer 的 expert 连续布局上执行两次 decode grouped GEMM。

    ``recv_x`` 的容量按最坏情况固定，便于 CUDA Graph 重放；GPU 上的
    ``expert_token_psum`` 给出每个 expert 的有效结束位置，DeepGEMM/Humming 和中间
    SwiGLU 只处理这些位置覆盖的行，不需要把计数同步回 CPU。
    """
    assert (limit is None and alpha is None) or (limit is not None and alpha is not None)
    max_rows, hidden_size = recv_x[0].shape
    intermediate_twice = w1.shape[1]
    intermediate_size = intermediate_twice // 2
    group32 = block_size_k == 32
    mxfp8_deepgemm = group32 and w1_scale.dtype == torch.int32
    expected_m = min(expected_m, max_rows)

    gemm_out_a = torch.empty((max_rows, intermediate_twice), device=recv_x[0].device, dtype=dtype)
    offsets = None
    valid_rows = 0
    if humming_gemms is not None:
        offsets = ep_aligned_expert_offsets(expert_token_psum, expert_alignment, max_rows)
        valid_rows = expected_m * w1.shape[0]
        humming_gemms[0](*recv_x, gemm_out_a, offsets, valid_rows, expert_alignment=expert_alignment)
    elif mxfp8_deepgemm:
        deepgemm_grouped_fp8_fp4_nt_contiguous(
            recv_x, (w1, w1_scale), gemm_out_a, expert_token_psum, use_psum_layout=True
        )
    elif group32:
        expanded_grouped_fp8_gemm(
            recv_x, (w1, w1_scale), gemm_out_a, expert_token_psum, expert_alignment, expected_m=expected_m
        )
    else:
        with use_deepgemm_mk_alignment(expert_alignment):
            deepgemm_grouped_fp8_nt_contiguous(
                recv_x,
                (w1, w1_scale),
                gemm_out_a,
                expert_token_psum,
                use_psum_layout=True,
                expected_m_for_psum_layout=expected_m,
            )

    qsilu_out = torch.empty((max_rows, intermediate_size), dtype=recv_x[0].dtype, device=recv_x[0].device)
    scale_storage = torch.empty(
        (intermediate_size // block_size_k, triton.cdiv(max_rows, 4) * 4),
        dtype=torch.float32,
        device=recv_x[0].device,
    )
    qsilu_out_scale = scale_storage[:, :max_rows].T
    effective_ue8m0 = use_ue8m0_scales or group32 or is_sm100_gpu() or get_env_use_ue8m0_scales()
    if group32 or humming_gemms is not None:
        silu_and_mul_masked_post_quant_fwd(
            gemm_out_a,
            qsilu_out,
            qsilu_out_scale,
            block_size_k,
            expert_token_psum,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            expert_alignment=expert_alignment,
            use_ue8m0_scales=effective_ue8m0,
            expected_m=expected_m,
        )
    else:
        silu_and_mul_psum_post_quant_fwd(
            input=gemm_out_a,
            output=qsilu_out,
            output_scale=qsilu_out_scale,
            expert_token_psum=expert_token_psum,
            expert_alignment=expert_alignment,
            quant_group_size=block_size_k,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            use_ue8m0_scales=effective_ue8m0,
        )
    del gemm_out_a

    gemm_out_b = torch.empty((max_rows, hidden_size), device=recv_x[0].device, dtype=dtype)
    if humming_gemms is not None:
        humming_gemms[1](qsilu_out, qsilu_out_scale, gemm_out_b, offsets, valid_rows, expert_alignment=expert_alignment)
    elif mxfp8_deepgemm:
        deepgemm_grouped_fp8_fp4_nt_contiguous(
            (qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, expert_token_psum, use_psum_layout=True
        )
    elif group32:
        expanded_grouped_fp8_gemm(
            (qsilu_out, qsilu_out_scale),
            (w2, w2_scale),
            gemm_out_b,
            expert_token_psum,
            expert_alignment,
            expected_m=expected_m,
        )
    else:
        with use_deepgemm_mk_alignment(expert_alignment):
            deepgemm_grouped_fp8_nt_contiguous(
                (qsilu_out, qsilu_out_scale),
                (w2, w2_scale),
                gemm_out_b,
                expert_token_psum,
                use_psum_layout=True,
                expected_m_for_psum_layout=expected_m,
            )
    return gemm_out_b


# ==================== Prefill 接口 ====================


def chunked_expanded_moe_forward(
    num_recv_tokens_per_expert_list: List[int],  # [num_local_experts], alignment-padded token counts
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
    hidden_dtype: torch.dtype,  # scalar dtype descriptor
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    expert_ends: Optional[torch.Tensor] = None,
    humming_gemms=None,
    expert_alignment: Optional[int] = None,
    humming_schedule: Tuple[int, int] = (0, 0),
    use_ue8m0_scales: Optional[bool] = None,
):
    """以最多 32K 行为一个 chunk 执行 expanded MoE，并重写 combine metadata。"""
    group32 = block_size_k == 32
    mxfp8_deepgemm = group32 and w1_scale.dtype == torch.int32
    if expert_alignment is not None:
        alignment = expert_alignment
    elif group32 and not mxfp8_deepgemm:
        alignment = 32
    else:
        alignment = get_mk_alignment_for_contiguous_layout()
    all_tokens, intermediate_twice = recv_x[0].shape[0], w1.shape[1]
    intermediate_size, hidden_size = intermediate_twice // 2, w2.shape[1]
    assert all_tokens == sum(num_recv_tokens_per_expert_list) and all_tokens % alignment == 0
    assert all_tokens > 0, "chunked_expanded_moe_forward requires non-empty input"
    assert 32768 % alignment == 0

    max_chunk_rows = min(all_tokens, 32768)
    is_autotune_warmup = Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL)
    use_b128_psum = (
        not is_autotune_warmup
        and humming_gemms is None
        and not group32
        and not mxfp8_deepgemm
        and expert_ends is not None
        and is_sm90_gpu()
        and HAS_DEEPGEMM
        and (
            hasattr(deep_gemm, "m_grouped_gemm_fp8_fp8_bf16_nt_contiguous")
            or hasattr(deep_gemm, "m_grouped_fp8_gemm_nt_contiguous")
        )
    )
    if use_b128_psum:
        raw_psum_chunk = os.getenv("LIGHTLLM_B128_PSUM_MAX_CHUNK_ROWS", "").strip()
        psum_limit = 65536 if not raw_psum_chunk else int(raw_psum_chunk)
        if psum_limit < alignment:
            psum_limit = alignment
        psum_limit = (psum_limit // alignment) * alignment
        max_chunk_rows = min(all_tokens, psum_limit)

    m_indices = None
    if humming_gemms is None and not group32 and not use_b128_psum:
        m_indices = torch.empty(all_tokens, device=recv_x[0].device, dtype=torch.int32)
        if expert_ends is not None:
            ep_build_m_indices(num_unaligned_recv_tokens_per_expert, m_indices, None, alignment)
            ep_zero_padding(
                recv_x[0],
                recv_x[1],
                recv_topk_weights,
                None,
                expert_ends=expert_ends,
                expert_alignment=alignment,
            )
        else:
            padding_mask = torch.empty_like(m_indices)
            ep_build_m_indices(num_unaligned_recv_tokens_per_expert, m_indices, padding_mask, alignment)
            ep_zero_padding(recv_x[0], recv_x[1], recv_topk_weights, padding_mask)
            del padding_mask
    elif expert_ends is not None:
        ep_zero_padding(
            recv_x[0],
            recv_x[1],
            recv_topk_weights,
            None,
            expert_ends=expert_ends,
            expert_alignment=alignment,
        )

    gather_out = torch.empty(
        (recv_src_metadata.shape[0], hidden_size),
        dtype=hidden_dtype,
        device=recv_x[0].device,
    )
    effective_ue8m0 = (
        group32 or is_sm100_gpu() or get_env_use_ue8m0_scales() if use_ue8m0_scales is None else use_ue8m0_scales
    )
    fuse_glm_activation = (
        not is_autotune_warmup
        and effective_ue8m0
        and hidden_dtype == torch.bfloat16
        and w2.dtype == torch.float8_e4m3fn
        and (hidden_size, intermediate_size, block_size_k) == (4096, 2048, 128)
        and alpha == 1.0
        and limit == 10.0
        and not clamp_up_add_one
        and is_hopper()
    )
    fuse_b128_hop = (
        not is_autotune_warmup
        and not group32
        and effective_ue8m0
        and hidden_dtype == torch.bfloat16
        and recv_x[0].dtype == torch.float8_e4m3fn
        and intermediate_size % block_size_k == 0
        and (alpha is None or (limit is not None and not clamp_up_add_one))
        and is_sm90_gpu()
    )
    expected_m_psum = max(1, all_tokens // w1.shape[0]) if use_b128_psum else None
    try:
        for chunk_index, chunk_start in enumerate(range(0, all_tokens, max_chunk_rows)):
            if is_autotune_warmup and chunk_index == 1:
                Autotuner.end_autotune_warmup()

            chunk_end = min(chunk_start + max_chunk_rows, all_tokens)
            chunk_rows = chunk_end - chunk_start
            gemm_out_a = torch.empty(
                (chunk_rows, intermediate_twice),
                dtype=hidden_dtype,
                device=recv_x[0].device,
            )
            chunk_sf = recv_x[1][chunk_start:chunk_end]
            if (
                chunk_rows < all_tokens
                and humming_gemms is None
                and (not group32 or mxfp8_deepgemm)
                and chunk_sf.stride(0) == 1
                and chunk_sf.stride(1) != triton.cdiv(chunk_rows, 4) * 4
            ):
                # DeepGEMM requires TMA-aligned column-major scale stride == align(chunk_rows, 4)
                # for both FP8 B128 and SM100 MXFP8 grouped GEMM paths.
                aligned_chunk_m = triton.cdiv(chunk_rows, 4) * 4
                repacked = torch.empty((chunk_sf.shape[1], aligned_chunk_m), dtype=chunk_sf.dtype, device=chunk_sf.device)
                repacked[:, :chunk_rows].copy_(chunk_sf.T)
                chunk_sf = repacked[:, :chunk_rows].T
            chunk_x = (recv_x[0][chunk_start:chunk_end], chunk_sf)
            chunk_offsets = None
            if humming_gemms is not None:
                assert expert_ends is not None, "Humming prefill requires expert_ends"
                chunk_offsets = ep_aligned_expert_offsets(expert_ends, alignment, chunk_rows, chunk_start=chunk_start)
                humming_gemms[0](
                    *chunk_x,
                    gemm_out_a,
                    chunk_offsets,
                    chunk_rows,
                    prefill_rows_per_expert=humming_schedule[0],
                )
            elif mxfp8_deepgemm:
                assert expert_ends is not None, "MXFP8 prefill requires expert_ends"
                chunk_ends = (expert_ends - chunk_start).clamp(0, chunk_rows).to(torch.int32)
                deepgemm_grouped_fp8_fp4_nt_contiguous(
                    chunk_x, (w1, w1_scale), gemm_out_a, chunk_ends, use_psum_layout=True
                )
            elif group32:
                assert expert_ends is not None, "1x32 Triton prefill requires expert_ends"
                chunk_ends = (expert_ends - chunk_start).clamp(0, chunk_rows).to(torch.int32)
                expanded_grouped_fp8_gemm(chunk_x, (w1, w1_scale), gemm_out_a, chunk_ends, alignment)
            elif use_b128_psum:
                chunk_ends = (
                    expert_ends
                    if (chunk_start == 0 and chunk_end == all_tokens)
                    else (expert_ends - chunk_start).clamp(0, chunk_rows).to(torch.int32)
                )
                chunk_expected_m = max(1, min(chunk_rows, expected_m_psum))
                deepgemm_grouped_fp8_nt_contiguous(
                    chunk_x,
                    (w1, w1_scale),
                    gemm_out_a,
                    chunk_ends,
                    use_psum_layout=True,
                    expected_m_for_psum_layout=chunk_expected_m,
                )
            else:
                deepgemm_grouped_fp8_nt_contiguous(
                    chunk_x,
                    (w1, w1_scale),
                    gemm_out_a,
                    m_indices[chunk_start:chunk_end],
                )

            if group32 or fuse_b128_hop:
                qsilu_out, qsilu_out_scale = silu_and_mul_quant_fp8(
                    input=gemm_out_a,
                    group_size=block_size_k,
                    dtype=recv_x[0].dtype,
                    limit=limit,
                    alpha=alpha,
                    use_ue8m0_scales=effective_ue8m0,
                )
                del gemm_out_a
            elif fuse_glm_activation and 896 <= chunk_rows <= 32768:
                qsilu_out, qsilu_out_scale = silu_and_mul_quant_fp8(
                    input=gemm_out_a,
                    group_size=block_size_k,
                    dtype=w2.dtype,
                    limit=limit,
                    alpha=alpha,
                    run_config={"GROUPS_PER_CTA": 4, "num_warps": 1},
                )
                del gemm_out_a
            else:
                silu_out = torch.empty((chunk_rows, intermediate_size), dtype=hidden_dtype, device=recv_x[0].device)
                silu_and_mul_fwd(gemm_out_a, silu_out, alpha=alpha, limit=limit, clamp_up_add_one=clamp_up_add_one)
                del gemm_out_a
                qsilu_out, qsilu_out_scale = per_token_group_quant_fp8(
                    silu_out,
                    block_size_k,
                    dtype=w2.dtype,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    use_ue8m0_scales=effective_ue8m0,
                )
                del silu_out

            gemm_out_b = torch.empty(
                (chunk_rows, hidden_size),
                dtype=hidden_dtype,
                device=recv_x[0].device,
            )
            if humming_gemms is not None:
                humming_gemms[1](
                    qsilu_out,
                    qsilu_out_scale,
                    gemm_out_b,
                    chunk_offsets,
                    chunk_rows,
                    prefill_rows_per_expert=humming_schedule[1],
                )
            elif mxfp8_deepgemm:
                deepgemm_grouped_fp8_fp4_nt_contiguous(
                    (qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, chunk_ends, use_psum_layout=True
                )
            elif group32:
                expanded_grouped_fp8_gemm(
                    (qsilu_out, qsilu_out_scale), (w2, w2_scale), gemm_out_b, chunk_ends, alignment
                )
            elif use_b128_psum:
                deepgemm_grouped_fp8_nt_contiguous(
                    (qsilu_out, qsilu_out_scale),
                    (w2, w2_scale),
                    gemm_out_b,
                    chunk_ends,
                    use_psum_layout=True,
                    expected_m_for_psum_layout=chunk_expected_m,
                )
            else:
                deepgemm_grouped_fp8_nt_contiguous(
                    (qsilu_out, qsilu_out_scale),
                    (w2, w2_scale),
                    gemm_out_b,
                    m_indices[chunk_start:chunk_end],
                )
            del qsilu_out, qsilu_out_scale

            ep_gather_chunk(
                gemm_out_b,
                chunk_start,
                recv_topk_weights,
                recv_src_metadata,
                gather_out,
                init_output=chunk_index == 0,
            )
            del gemm_out_b
    finally:
        if is_autotune_warmup:
            Autotuner.start_autotune_warmup(AutotuneKernelType.GENERAL)

    ep_compact_metadata(recv_src_metadata)
    return gather_out
