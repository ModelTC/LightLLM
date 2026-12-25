import torch
import triton
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from typing import Any, List, Optional, Tuple

from lightllm.utils.log_utils import init_logger
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import (
    silu_and_mul_fwd,
    silu_and_mul_quant_fp8,
    try_silu_and_mul_quant_fp8_float_scale,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul_mix_quant_ep import (
    silu_and_mul_psum_post_quant_fwd,
)
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    per_token_group_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_build_m_indices,
    ep_compact_metadata,
    ep_gather_chunk,
    ep_zero_padding,
)
from lightllm.utils.envs_utils import get_env_use_ue8m0_scales
from lightllm.utils.device_utils import is_hopper
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneKernelType

from .decode_fp8 import CompactDecodeGemm

logger = init_logger(__name__)

deep_gemm = None
try:
    import deep_gemm

    HAS_DEEPGEMM = True
except Exception:
    logger.warning("no deepep or deep_gemm")
    HAS_DEEPGEMM = False


# ==================== Prefill / Decode 公共接口 ====================


def use_full_deepgemm_sms(
    device: torch.device,
    *,
    previous_event: Optional[Any] = None,
    prefill_overlap: bool = False,
    decode_overlap: bool = False,
    compact_decode: bool = False,
):
    """Only serial DeepGEMM projections may borrow the communication SM budget."""
    if (
        compact_decode
        or previous_event is not None
        or prefill_overlap
        or decode_overlap
        or not hasattr(deep_gemm, "get_num_sms")
        or not hasattr(deep_gemm, "set_num_sms")
    ):
        return nullcontext()
    return _full_deepgemm_sms(device=device)


def get_mk_alignment_for_contiguous_layout() -> int:
    """返回 DeepGEMM contiguous grouped GEMM 使用的 M 对齐值。"""
    assert HAS_DEEPGEMM
    return deep_gemm.get_mk_alignment_for_contiguous_layout()


def set_mk_alignment_for_contiguous_layout(alignment: int) -> None:
    """设置 DeepGEMM contiguous grouped GEMM 使用的 M 对齐值。"""
    assert HAS_DEEPGEMM
    deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)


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


def decode_requires_zero_padding(*, device: torch.device) -> bool:
    """Hopper 同步 decode 可省去 DeepEP 对 expert 间隙的清零。

    两次 GEMM 的各行独立。SwiGLU 按 psum 跳过填充行，最终归约也只
    读取路由元数据指向的有效行。其他架构保留原来的清零行为。
    """
    return _device_properties(device=device).major != 9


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
    compact_decode: bool = False,
):
    """在 ElasticBuffer 的 expert 连续布局上执行两次 decode grouped GEMM。

    ``recv_x`` 的容量按最坏情况固定，便于 CUDA Graph 重放；GPU 上的
    ``expert_token_psum`` 给出每个 expert 的有效结束位置，DeepGEMM 和中间
    SwiGLU 只处理这些位置覆盖的行，不需要把计数同步回 CPU。
    """
    assert (limit is None and alpha is None) or (limit is not None and alpha is not None)
    max_rows, hidden_size = recv_x[0].shape
    intermediate_twice = w1.shape[1]
    intermediate_size = intermediate_twice // 2
    block_size = 128
    device = recv_x[0].device

    gemm_out_a = torch.empty((max_rows, intermediate_twice), device=device, dtype=dtype)
    if compact_decode:
        CompactDecodeGemm.run(
            inputs=recv_x,
            weights=(w1, w1_scale),
            out=gemm_out_a,
            expert_ends=expert_token_psum,
            alignment=expert_alignment,
        )
    else:
        deepgemm_grouped_fp8_nt_contiguous(
            recv_x,
            (w1, w1_scale),
            gemm_out_a,
            expert_token_psum,
            use_psum_layout=True,
            expected_m_for_psum_layout=expected_m,
        )

    qsilu_out = torch.empty((max_rows, intermediate_size), dtype=w1.dtype, device=device)
    # Allocate the column-major scale view directly, with a 16-byte TMA stride.
    qsilu_out_scale = torch.empty_strided(
        size=(max_rows, intermediate_size // block_size),
        stride=(1, triton.cdiv(max_rows, 4) * 4),
        dtype=torch.float32,
        device=device,
    )
    silu_and_mul_psum_post_quant_fwd(
        input=gemm_out_a,
        output=qsilu_out,
        output_scale=qsilu_out_scale,
        expert_token_psum=expert_token_psum,
        expert_alignment=expert_alignment,
        quant_group_size=block_size,
        alpha=alpha,
        limit=limit,
        clamp_up_add_one=clamp_up_add_one,
    )
    del gemm_out_a

    gemm_out_b = torch.empty((max_rows, hidden_size), device=device, dtype=dtype)
    if compact_decode:
        CompactDecodeGemm.run(
            inputs=(qsilu_out, qsilu_out_scale),
            weights=(w2, w2_scale),
            out=gemm_out_b,
            expert_ends=expert_token_psum,
            alignment=expert_alignment,
        )
    else:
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
):
    """以最多 32K 行为一个 chunk 执行 expanded MoE，并重写 combine metadata。"""
    alignment = get_mk_alignment_for_contiguous_layout()
    all_tokens, intermediate_twice = recv_x[0].shape[0], w1.shape[1]
    intermediate_size, hidden_size = intermediate_twice // 2, w2.shape[1]
    assert all_tokens == sum(num_recv_tokens_per_expert_list) and all_tokens % alignment == 0
    assert all_tokens > 0, "chunked_expanded_moe_forward requires non-empty input"
    assert 32768 % alignment == 0

    m_indices = torch.empty(all_tokens, device=recv_x[0].device, dtype=torch.int32)
    # 与 m_indices 一一对应：0 表示真实 token，1 表示 expert 对齐产生的 padding 行。
    # padding 行必须在 grouped GEMM 前清零，避免无效数据参与计算。
    padding_mask = torch.empty_like(m_indices)
    ep_build_m_indices(num_unaligned_recv_tokens_per_expert, m_indices, padding_mask, alignment)
    ep_zero_padding(
        recv_x[0],
        recv_x[1],
        recv_topk_weights,
        padding_mask,
    )
    del padding_mask

    max_chunk_rows = min(all_tokens, 32768)
    # 不同 rank 接收到的 token 数不同，因此实际 chunk 数也可能不同。Autotuner warmup
    # 中的分布式通信要求各 rank 进入 autotuning 的次数一致，否则容易发生通信错位。
    # 所以只允许第一个 chunk 保持 autotuning；从第二个 chunk 开始临时关闭，循环结束
    # 后再恢复进入函数时的 warmup 状态。零 token rank 的首次调用由外层特殊分支补齐。
    is_autotune_warmup = Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL)
    # 首个 chunk 的 gather 覆盖所有输出行（无贡献行写 0），后续 chunk 再累加。
    gather_out = torch.empty(
        (recv_src_metadata.shape[0], hidden_size),
        dtype=hidden_dtype,
        device=recv_x[0].device,
    )
    # GLM expanded-MoE prefill 的加速：Hopper 上把 SwiGLU 和 UE8M0 量化合成一次。
    # 只匹配 GLM expert（hidden 4096、intermediate 2048、block 128）和它的 clamp SwiGLU
    # （alpha=1、limit=10、不做 up+1）。warmup 以及其他模型继续走原来的两步。
    fuse_activation = (
        not is_autotune_warmup
        and get_env_use_ue8m0_scales()
        and hidden_dtype == torch.bfloat16
        and w2.dtype == torch.float8_e4m3fn
        and (hidden_size, intermediate_size, block_size_k) == (4096, 2048, 128)
        and alpha == 1.0
        and limit == 10.0
        and not clamp_up_add_one
        and is_hopper()
    )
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
            deepgemm_grouped_fp8_nt_contiguous(
                (recv_x[0][chunk_start:chunk_end], recv_x[1][chunk_start:chunk_end]),
                (w1, w1_scale),
                gemm_out_a,
                m_indices[chunk_start:chunk_end],
            )
            # GLM 这条融合路径只在 896～32768 行更快；更短的尾 chunk 仍先激活再量化。
            if fuse_activation and 896 <= chunk_rows <= 32768:
                qsilu_out, qsilu_out_scale = silu_and_mul_quant_fp8(
                    input=gemm_out_a,
                    group_size=block_size_k,
                    dtype=w2.dtype,
                    limit=limit,
                    alpha=alpha,
                    run_config={"GROUPS_PER_CTA": 4, "num_warps": 1},
                )
                del gemm_out_a
            elif (
                not is_autotune_warmup
                and not clamp_up_add_one
                and not get_env_use_ue8m0_scales()
                and (
                    fused := try_silu_and_mul_quant_fp8_float_scale(
                        input=gemm_out_a,
                        group_size=block_size_k,
                        dtype=w2.dtype,
                        limit=limit,
                        alpha=alpha,
                    )
                )
                is not None
            ):
                qsilu_out, qsilu_out_scale = fused
                del gemm_out_a, fused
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
                    use_ue8m0_scales=get_env_use_ue8m0_scales(),
                )
                del silu_out

            gemm_out_b = torch.empty(
                (chunk_rows, hidden_size),
                dtype=hidden_dtype,
                device=recv_x[0].device,
            )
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


@lru_cache(maxsize=None)
def _device_properties(*, device: torch.device):
    # 调用方传入张量的具体设备。清零策略和 SM 配额共用硬件属性，
    # DeepGEMM 的可变 SM 配额仍须在每次进入作用域时读取。
    return torch.cuda.get_device_properties(device=device)


@contextmanager
def _full_deepgemm_sms(*, device: torch.device):
    previous = deep_gemm.get_num_sms()
    full = _device_properties(device=device).multi_processor_count
    if previous == full:
        yield
        return

    deep_gemm.set_num_sms(full)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(previous)
