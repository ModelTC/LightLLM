from collections.abc import Callable
from functools import lru_cache

import torch

import triton
import triton.language as tl
from lightllm.common.triton_utils.autotuner import autotune
from lightllm.utils.config_utils import ffn_use_tanh_approximate_gelu
from lightllm.utils.sgl_utils import HAS_SGL_KERNEL


@triton.jit
def _silu_and_mul_quant_fp8(
    input_ptr,
    quant_ptr,
    scale_ptr,
    input_stride: tl.constexpr,
    size_n: tl.constexpr,
    groups,
    scale_stride_n,
    limit,
    alpha,
    fp8_max: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    USE_LIMIT: tl.constexpr,
    USE_ALPHA: tl.constexpr,
    USE_GELU: tl.constexpr,
):
    ids = tl.program_id(0) * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    rows = ids // (size_n // GROUP_SIZE)
    group_cols = ids % (size_n // GROUP_SIZE)
    cols = tl.arange(0, GROUP_SIZE)[None, :]
    offsets = rows[:, None] * input_stride + group_cols[:, None] * GROUP_SIZE + cols
    mask = ids[:, None] < groups
    gate = tl.load(input_ptr + offsets, mask, 0).to(tl.float32)
    up = tl.load(input_ptr + offsets + size_n, mask, 0).to(tl.float32)
    if USE_LIMIT:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    if USE_ALPHA:
        gate = 1 / (1 + tl.exp(-gate * alpha)) * gate
    elif USE_GELU:
        cubed = gate * gate * gate
        arg = 0.7978845608028654 * (gate + 0.044715 * cubed)
        gate = 0.5 * gate * (1.0 + (2.0 / (1.0 + tl.exp(-2.0 * arg)) - 1.0))
    else:
        gate = gate / (1 + tl.exp(-gate))
    gate = gate.to(input_ptr.dtype.element_ty)
    # Preserve both rounding boundaries of activation -> BF16 buffer -> FP8.
    value = (up * gate.to(tl.float32)).to(input_ptr.dtype.element_ty).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(value), axis=1), 1e-10) / fp8_max
    scale = tl.exp2(tl.ceil(tl.log2(scale)))
    quant = tl.clamp(value / scale[:, None], -fp8_max, fp8_max).to(quant_ptr.dtype.element_ty)
    tl.store(quant_ptr + ids[:, None] * GROUP_SIZE + cols, quant, mask)
    tl.store(scale_ptr + rows + group_cols * scale_stride_n, scale, ids < groups)


def _get_silu_and_mul_quant_fp8_static_key(
    input: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
    limit: float | None,
    alpha: float | None,
) -> dict:
    key = {
        "N": input.shape[1] // 2,
        "input_dtype": str(input.dtype),
        "output_dtype": str(dtype),
        "group_size": group_size,
        "clamp": limit is not None,
        "gelu": ffn_use_tanh_approximate_gelu() and limit is None,
    }
    # Leave alpha out of the default key so existing autotune caches still match.
    if alpha is not None:
        key["alpha"] = alpha
    return key


@autotune(
    kernel_name="silu_and_mul_quant_fp8:v1",
    configs_gen_func=lambda: [
        {"GROUPS_PER_CTA": g, "num_warps": w} for g, w in [(1, 1), (4, 1), (4, 4), (8, 4), (16, 4)]
    ],
    static_key_func=_get_silu_and_mul_quant_fp8_static_key,
    run_key_func=lambda input: input.shape[0],
)
def silu_and_mul_quant_fp8(input, group_size, dtype, limit=None, alloc_func=torch.empty, run_config=None, alpha=None):
    """Fuse blocked activation with FP8 quantization and TMA-aligned UE8M0 scales."""
    assert input.ndim == 2 and input.stride(1) == 1
    assert alpha is None or limit is not None
    assert input.shape[1] % (2 * group_size) == 0 and group_size == triton.next_power_of_2(group_size)
    m, n = input.shape[0], input.shape[1] // 2
    quant = alloc_func((m, n), device=input.device, dtype=dtype)
    aligned_m = triton.cdiv(m, 4) * 4
    scale = alloc_func((n // group_size, aligned_m), device=input.device, dtype=torch.float32).T[:m, :]
    if input.numel() == 0:
        return quant, scale
    if run_config is None:
        run_config = {"GROUPS_PER_CTA": 4, "num_warps": 4}
    groups = m * n // group_size
    _silu_and_mul_quant_fp8[(triton.cdiv(groups, run_config["GROUPS_PER_CTA"]),)](
        input,
        quant,
        scale,
        input.stride(0),
        n,
        groups,
        scale.stride(1),
        limit,
        alpha,
        torch.finfo(dtype).max,
        group_size,
        USE_LIMIT=limit is not None,
        USE_ALPHA=alpha is not None,
        USE_GELU=ffn_use_tanh_approximate_gelu() and limit is None,
        **run_config,
    )
    return quant, scale


# --- Hopper 浮点 scale clamp SwiGLU + FP8 量化独立算子 ---
def try_silu_and_mul_quant_fp8_float_scale(
    input: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
    *,
    limit: float | None,
    alpha: float | None,
    alloc_func: Callable = torch.empty,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse clamped SwiGLU and floating-scale FP8 group quantization on Hopper."""
    if input.dtype != torch.bfloat16 or not input.is_cuda or input.ndim != 2 or input.stride(1) != 1:
        return None
    if limit is None or alpha is None or group_size != 128 or dtype != torch.float8_e4m3fn:
        return None
    if input.shape[1] % (2 * group_size) != 0:
        return None
    device_props = _swiglu_device_properties(input.device)
    if device_props.major != 9:
        return None

    m, width = input.shape
    n = width // 2
    device = input.device
    quant = alloc_func((m, n), device=device, dtype=dtype)
    aligned_m = triton.cdiv(m, 4) * 4
    # 直接构造 TMA 对齐的列主序视图，避免中间 transpose。
    scale_buffer = alloc_func((n // group_size, aligned_m), device=device, dtype=torch.float32)
    scale = scale_buffer.as_strided((m, n // group_size), (1, aligned_m))
    if input.numel() == 0:
        return quant, scale
    groups = m * n // group_size
    groups_per_cta = 4
    ctas = triton.cdiv(groups, groups_per_cta)
    # CTA 数不足以填满 Hopper 每个 SM 的 4 个 warp scheduler 时，每个 group 分配 1 个 warp 降延迟。
    num_warps = groups_per_cta if ctas <= 4 * device_props.multi_processor_count else 1
    stride_m = input.stride(0)
    # 行 padding 可能拉大输入跨度；对齐后的输出元素数同时上界化 FP8 数据与 scale 偏移。
    wide_index = (m - 1) * stride_m + width > 2**31 or aligned_m * n > 2**31
    _silu_and_mul_quant_fp8_float_scale_kernel[(ctas,)](
        input_ptr=input,
        quant_ptr=quant,
        scale_ptr=scale,
        input_stride=stride_m,
        size_n=n,
        groups=groups,
        scale_stride_n=aligned_m,
        limit=limit,
        alpha=alpha,
        fp8_max=torch.finfo(dtype).max,
        GROUP_SIZE=group_size,
        GROUPS_PER_CTA=groups_per_cta,
        SGL_QUANT=HAS_SGL_KERNEL,
        WIDE_INDEX=wide_index,
        num_warps=num_warps,
    )
    return quant, scale


@triton.jit(do_not_specialize=["groups", "scale_stride_n"])
def _silu_and_mul_quant_fp8_float_scale_kernel(
    input_ptr,
    quant_ptr,
    scale_ptr,
    input_stride: tl.constexpr,
    size_n: tl.constexpr,
    groups,
    scale_stride_n,
    limit,
    alpha,
    fp8_max: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    SGL_QUANT: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
):
    ids = tl.program_id(0) * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    rows = ids // (size_n // GROUP_SIZE)
    group_cols = ids % (size_n // GROUP_SIZE)
    cols = tl.arange(0, GROUP_SIZE)[None, :]
    index_type: tl.constexpr = tl.int64 if WIDE_INDEX else tl.int32
    input_stride_idx = tl.cast(input_stride, index_type)
    group_size_idx = tl.cast(GROUP_SIZE, index_type)
    scale_stride_n_idx = tl.cast(scale_stride_n, index_type)
    offsets = rows[:, None] * input_stride_idx + group_cols[:, None] * GROUP_SIZE + cols
    mask = ids[:, None] < groups
    gate = tl.load(input_ptr + offsets, mask, 0).to(tl.float32)
    up = tl.load(input_ptr + offsets + size_n, mask, 0).to(tl.float32)
    gate = tl.minimum(gate, limit)
    up = tl.minimum(tl.maximum(up, -limit), limit)
    gate = 1 / (1 + tl.exp(-gate * alpha)) * gate
    gate = gate.to(input_ptr.dtype.element_ty)
    # 保留 activation -> BF16 缓冲 -> FP8 量化两次舍入边界。
    value = (up * gate.to(tl.float32)).to(input_ptr.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(value), axis=1), 1e-10)
    if SGL_QUANT:
        # 对齐 SGL 浮点 scale 分组量化实现（含倒数乘法）。
        scale = amax * (1.0 / fp8_max)
        scaled = value * (fp8_max / amax)[:, None]
    else:
        scale = amax / fp8_max
        scaled = value / scale[:, None]
    quant = tl.clamp(scaled, -fp8_max, fp8_max).to(quant_ptr.dtype.element_ty)
    tl.store(quant_ptr + ids[:, None] * group_size_idx + cols, quant, mask)
    tl.store(scale_ptr + rows + group_cols * scale_stride_n_idx, scale, ids < groups)


@lru_cache(maxsize=None)
def _swiglu_device_properties(device: torch.device):
    return torch.cuda.get_device_properties(device)


@triton.jit(do_not_specialize=["size_m"])
def _silu_and_mul_kernel_fast(
    input_ptr,
    output_ptr,
    stride_input_m,
    stride_input_n,
    stride_output_m,
    stride_output_n,
    size_m,
    size_n,
    limit: tl.constexpr,
    alpha: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    NEED_MASK: tl.constexpr,
    layout: tl.constexpr = "blocked",  # "blocked" or "interleaved"
    USE_LIMIT_AND_ALPHA: tl.constexpr = False,
    CLAMP_UP_ADD_ONE: tl.constexpr = True,
    USE_TANH_APPROXIMATE_GELU: tl.constexpr = False,
):
    stride_input_m = tl.cast(stride_input_m, dtype=tl.int64)
    stride_output_m = tl.cast(stride_output_m, dtype=tl.int64)

    n_block_index = tl.program_id(0)
    m_block_index = tl.program_id(1)
    n_offsets = n_block_index * BLOCK_N + tl.arange(0, BLOCK_N)
    m_start_index = m_block_index * BLOCK_M
    m_end_index = (m_block_index + 1) * BLOCK_M
    m_end_index = tl.where(m_end_index < size_m, m_end_index, size_m)
    if NEED_MASK:
        mask = n_offsets[None, :] < size_n
        other = 0.0
    else:
        mask = None
        other = None

    for m_index in tl.range(m_start_index, m_end_index, num_stages=NUM_STAGES):
        if layout == "interleaved":
            # [gate0, up0, gate1, up1, ...]
            base_offsets = m_index * stride_input_m + n_offsets[None, :] * 2
            gate_offsets = base_offsets
            up_offsets = base_offsets + 1
        elif layout == "blocked":
            # [gate0, gate1, ..., up0, up1, ...]
            gate_offsets = m_index * stride_input_m + n_offsets[None, :]
            up_offsets = m_index * stride_input_m + (n_offsets[None, :] + size_n)
        out_offsets = m_index * stride_output_m + n_offsets[None, :]

        up = tl.load(
            input_ptr + up_offsets,
            mask=mask,
            other=other,
        )
        gate = tl.load(
            input_ptr + gate_offsets,
            mask=mask,
            other=other,
        ).to(tl.float32)

        if USE_LIMIT_AND_ALPHA:
            gate = tl.minimum(gate, limit)
            up = tl.minimum(tl.maximum(up, -limit), limit)
            gate = 1 / (1 + tl.exp(-gate * alpha)) * gate
            gate = gate.to(input_ptr.dtype.element_ty)
            if CLAMP_UP_ADD_ONE:
                up += 1
            tl.store(output_ptr + out_offsets, up * gate, mask=mask)
        else:
            if USE_TANH_APPROXIMATE_GELU:
                # tanh-approx GELU, matching Gemma's gelu_pytorch_tanh MLP.
                gate_cubed = gate * gate * gate
                tanh_arg = 0.7978845608028654 * (gate + 0.044715 * gate_cubed)
                tanh_val = 2.0 / (1.0 + tl.exp(-2.0 * tanh_arg)) - 1.0
                gate = 0.5 * gate * (1.0 + tanh_val)
            else:
                gate = gate / (1 + tl.exp(-gate))
            gate = gate.to(input_ptr.dtype.element_ty)

            tl.store(
                output_ptr + out_offsets,
                up * gate,
                mask=mask,
            )


def _get_silu_and_mul_configs():
    return [
        {"BLOCK_M": bm, "BLOCK_N": bn, "num_warps": nw, "NUM_STAGES": ns}
        for ns in [1, 2, 4]
        for nw in [1, 4, 8]
        for bm in [1, 8, 32, 64, 128, 256]
        for bn in [32, 64, 128, 256]
    ]


def _get_silu_and_mul_static_key(input: torch.Tensor, output: torch.Tensor):
    return {"N": input.shape[-1] // 2, "out_dtype": str(output.dtype)}


@autotune(
    kernel_name="silu_and_mul_fwd:v1",
    configs_gen_func=_get_silu_and_mul_configs,
    static_key_func=_get_silu_and_mul_static_key,
    run_key_func=lambda input: input.shape[0],
    mutates_args=["output"],
)
def silu_and_mul_fwd(
    input: torch.Tensor,
    output: torch.Tensor,
    layout="blocked",
    limit=None,
    alpha=None,
    run_config=None,
    clamp_up_add_one=True,
):
    if input.numel() == 0 or output.numel() == 0:
        return
    assert input.stride(-1) == 1
    assert output.is_contiguous()
    assert (limit is None and alpha is None) or (limit is not None and alpha is not None)

    stride_input_m = input.stride(0)
    stride_input_n = input.stride(1)
    stride_output_m = output.stride(0)
    stride_output_n = output.stride(1)
    size_m = input.shape[0]
    size_n = input.shape[-1] // 2

    if not run_config:
        if size_m < 256:
            run_config = {"BLOCK_M": 1, "BLOCK_N": 128, "num_warps": 1, "NUM_STAGES": 1}
        else:
            run_config = {"BLOCK_M": 16, "BLOCK_N": 128, "num_warps": 4, "NUM_STAGES": 5}

    BLOCK_M = run_config["BLOCK_M"]
    BLOCK_N = run_config["BLOCK_N"]
    num_warps = run_config["num_warps"]
    NUM_STAGES = run_config["NUM_STAGES"]
    # limit the grid size to avoid the invalid argument error of triton
    while triton.cdiv(size_m, BLOCK_M) > 8192:
        BLOCK_M *= 2
    USE_LIMIT_AND_ALPHA = limit is not None and alpha is not None

    grid = (
        triton.cdiv(size_n, BLOCK_N),
        triton.cdiv(size_m, BLOCK_M),
    )
    NEED_MASK = (size_n % BLOCK_N) != 0
    _silu_and_mul_kernel_fast[grid](
        input_ptr=input,
        output_ptr=output,
        stride_input_m=stride_input_m,
        stride_input_n=stride_input_n,
        stride_output_m=stride_output_m,
        stride_output_n=stride_output_n,
        size_m=size_m,
        size_n=size_n,
        limit=limit,
        alpha=alpha,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NUM_STAGES=NUM_STAGES,
        NEED_MASK=NEED_MASK,
        num_warps=num_warps,
        layout=layout,
        USE_LIMIT_AND_ALPHA=USE_LIMIT_AND_ALPHA,
        CLAMP_UP_ADD_ONE=clamp_up_add_one,
        USE_TANH_APPROXIMATE_GELU=ffn_use_tanh_approximate_gelu(),
    )
    return
