import os
import torch
import triton
import triton.language as tl
from typing import Any, Callable, Dict, Optional, List, Union, Tuple

from lightllm.common.quantization.quantize_method import QuantizationMethod, WeightPack
from lightllm.common.quantization.registry import QUANTMETHODS
from lightllm.utils.device_utils import is_sm100_gpu
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

try:
    import deep_gemm

    HAS_DEEPGEMM = True
except ImportError:
    HAS_DEEPGEMM = False


class DeepGEMMBaseQuantizationMethod(QuantizationMethod):
    def __init__(self):
        super().__init__()
        from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager

        self.cache_manager = g_cache_manager
        assert HAS_DEEPGEMM, "deepgemm is not installed, you can't use quant api of it"

    def quantize(self, weight: torch.Tensor, output: WeightPack):
        raise NotImplementedError("Not implemented")

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError("Not implemented")

    @property
    def method_name(self):
        return "base-deepgemm"


@QUANTMETHODS.register("fp8w8a8-b128-deepgemm", platform="cuda")
class DeepGEMMFP8w8a8B128QuantizationMethod(DeepGEMMBaseQuantizationMethod):
    def __init__(self):
        super().__init__()
        from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import per_token_group_quant_fp8

        self.per_token_group_quant_fp8 = per_token_group_quant_fp8
        self.block_size = 128
        self.weight_suffix = "weight"
        self.weight_zero_point_suffix = None
        self.weight_scale_suffix = "weight_scale_inv"
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    @property
    def method_name(self):
        return "fp8w8a8-b128-deepgemm"

    def quantize(self, weight: torch.Tensor, output: WeightPack):
        from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_quant_kernel import weight_quant

        device = output.weight.device
        weight, scale = weight_quant(weight.cuda(device), self.block_size, use_ue8m0_scales=self.use_ue8m0_scales)
        output.weight.copy_(weight)
        self.load_weight_scale(scale, output)
        return

    def load_weight_scale(self, weight_scale: torch.Tensor, weight_pack: WeightPack) -> None:
        if weight_scale is None:
            return
        repack_weight_scale = weight_scale
        if self.use_packed_ue8m0 and weight_scale.dtype == torch.float32:
            n, k = weight_pack.weight.shape[-2:]
            repack_weight_scale = deep_gemm.transform_sf_into_required_layout(
                weight_scale.cuda(weight_pack.weight.device),
                n,
                k,
                (1, self.block_size, self.block_size),
                num_groups=weight_scale.shape[0] if weight_scale.ndim == 3 else None,
                is_sfa=False,
            )
        weight_pack.weight_scale.copy_(repack_weight_scale)
        weight_pack.load_ok[1] = True

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: "WeightPack",
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qweight = weight_pack.weight
        weight_scale = weight_pack.weight_scale
        input_scale = getattr(input_tensor, "scale", None)
        alloc_func = torch.empty if not use_custom_tensor_mananger else self.cache_manager.empty
        m, k = input_tensor.shape
        n = qweight.shape[0]
        if input_scale is None:
            qinput_tensor, input_scale = self.per_token_group_quant_fp8(
                input_tensor,
                self.block_size,
                dtype=qweight.dtype,
                column_major_scales=True,
                scale_tma_aligned=True,
                alloc_func=alloc_func,
                use_ue8m0_scales=self.use_ue8m0_scales,
                use_packed_ue8m0=self.use_packed_ue8m0,
            )
        else:
            assert out is not None, "prequantized input requires an explicit floating-point output"
            qinput_tensor = input_tensor

        if out is None:
            out = alloc_func((m, n), dtype=input_tensor.dtype, device=input_tensor.device)
        _deepgemm_fp8_nt((qinput_tensor, input_scale), (qweight, weight_scale), out)
        return out

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        self.use_ue8m0_scales = (
            self.hf_quantization_config is not None and self.hf_quantization_config.get("scale_fmt") == "ue8m0"
        ) or os.getenv("LIGHTLLM_USE_UE8M0_SCALES", "0").upper() in ["ON", "TRUE", "1"]
        self.use_packed_ue8m0 = self.use_ue8m0_scales and is_sm100_gpu()
        out_dim = sum(out_dims) if isinstance(out_dims, list) else out_dims
        weight_scale_out_dims = [(_out_dim + self.block_size - 1) // self.block_size for _out_dim in out_dims]
        divisible_by_block_size = [_out_dim % self.block_size != 0 for _out_dim in out_dims]
        if sum(divisible_by_block_size) > 1:
            raise ValueError(
                f"out_dims only contains one dim can not be divisible \
                by block_size {self.block_size}, but got {out_dims}"
            )
        weight_scale_out_dim = sum(weight_scale_out_dims)
        weight_scale_in_dim = (in_dim + self.block_size - 1) // self.block_size
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        weight = torch.empty(expert_prefix + (out_dim, in_dim), dtype=torch.float8_e4m3fn).cuda(device_id)
        if self.use_packed_ue8m0:
            aligned_out_dim = (out_dim + 3) // 4 * 4
            weight_scale = torch.empty(
                expert_prefix + ((weight_scale_in_dim + 3) // 4, aligned_out_dim),
                dtype=torch.int32,
                device=f"cuda:{device_id}",
            ).transpose(-1, -2)[..., :out_dim, :]
            weight_scale_out_dims = out_dims
        else:
            weight_scale = torch.empty(
                expert_prefix + (weight_scale_out_dim, weight_scale_in_dim), dtype=torch.float32
            ).cuda(device_id)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=weight_scale_out_dims,
            weight_scale_split_dim=-2,
        )
        return mm_param, mm_param_list


@QUANTMETHODS.register("fp4fp8-b32-deepgemm", platform="cuda")
class DeepGEMMFP8FP4B32QuantizationMethod(DeepGEMMBaseQuantizationMethod):
    def __init__(self):
        super().__init__()
        self.block_size = 32
        self.weight_suffix = "weight"
        self.weight_zero_point_suffix = None
        self.weight_scale_suffix = None
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    @property
    def method_name(self):
        return "fp4fp8-b32-deepgemm"

    def quantize(self, weight: torch.Tensor, output: WeightPack):
        from deep_gemm.utils import per_token_cast_to_fp4
        import deep_gemm

        weight = weight.cuda(output.weight.device)
        if weight.dim() == 2:
            n, k = weight.shape
            packed_weight, weight_scale = per_token_cast_to_fp4(weight, use_ue8m0=True, gran_k=self.block_size)
            weight_scale = deep_gemm.transform_sf_into_required_layout(weight_scale, n, k, (1, self.block_size), None)
        else:
            num_groups, n, k = weight.shape
            packed_weight = torch.empty((num_groups, n, k // 2), device=weight.device, dtype=torch.int8)
            weight_scale = torch.empty((num_groups, n, k // self.block_size), device=weight.device, dtype=torch.float32)
            for i in range(num_groups):
                packed_weight[i], weight_scale[i] = per_token_cast_to_fp4(
                    weight[i], use_ue8m0=True, gran_k=self.block_size
                )
            weight_scale = deep_gemm.transform_sf_into_required_layout(
                weight_scale, n, k, (1, self.block_size), num_groups
            )
        output.weight.copy_(packed_weight)
        output.weight_scale.copy_(weight_scale)
        return

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: "WeightPack",
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError("fp4fp8-b32-deepgemm is only implemented for fused MoE expert weights")

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        out_dim = sum(out_dims) if isinstance(out_dims, list) else out_dims
        assert in_dim % 2 == 0, "FP4 packed weight requires even input dimension"
        assert in_dim % self.block_size == 0, "FP4 scale dimension must be divisible by block_size"
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        weight = torch.empty(expert_prefix + (out_dim, in_dim // 2), dtype=torch.int8).cuda(device_id)
        weight_scale = torch.empty(expert_prefix + (out_dim, in_dim // self.block_size), dtype=torch.int32).cuda(
            device_id
        )
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=out_dims,
            weight_scale_split_dim=-2,
        )
        return mm_param, mm_param_list


def _deepgemm_fp8_nt(a_tuple, b_tuple, out):
    if HAS_DEEPGEMM:
        if hasattr(deep_gemm, "gemm_fp8_fp8_bf16_nt"):
            return deep_gemm.gemm_fp8_fp8_bf16_nt([a_tuple[0], a_tuple[1]], [b_tuple[0], b_tuple[1]], out)
        if hasattr(deep_gemm, "fp8_gemm_nt"):
            return deep_gemm.fp8_gemm_nt((a_tuple[0], a_tuple[1]), (b_tuple[0], b_tuple[1]), out)
    raise RuntimeError("deep_gemm does not provide fp8 NT GEMM kernel in this version")


def build_wo_a_m_indices_cache(
    device: torch.device, num_groups: int, max_decode_tokens: int = 768
) -> Dict[int, torch.Tensor]:
    """在 CUDA Graph 捕获前预分配 DeepGEMM contiguous grouped GEMM 所需的静态 ``m_indices`` 表。"""
    cache: Dict[int, torch.Tensor] = {}
    if not HAS_DEEPGEMM or torch.cuda.is_current_stream_capturing():
        return cache
    align_m = deep_gemm.get_mk_alignment_for_contiguous_layout()
    max_padded = ((max_decode_tokens + align_m - 1) // align_m) * align_m
    for tokens_padded in range(align_m, max_padded + 1, align_m):
        cache[tokens_padded] = torch.arange(num_groups, dtype=torch.int32, device=device).repeat_interleave(
            tokens_padded
        )
    return cache


def apply_fp8_b128_wo_a_wo_b(
    o: torch.Tensor,
    wo_a: Any,
    wo_b: Any,
    num_groups: int,
    alloc_func: Callable,
    m_indices_cache: Optional[Dict[int, torch.Tensor]] = None,
) -> torch.Tensor:
    """执行 DeepSeek-V4 原生 FP8-B128 分组 ``wo_a -> wo_b`` 投影（融合转置量化 + DeepGEMM）。"""
    tokens = o.shape[0]
    out_dim = wo_b.mm_param.weight.shape[0]
    if tokens == 0:
        return alloc_func(shape=(0, out_dim), dtype=o.dtype, device=o.device)

    o_contig = o.contiguous()
    wa_w = wo_a.mm_param.weight
    wa_s = wo_a.mm_param.weight_scale
    per_group_in = wa_w.shape[1]
    o_lora = wa_w.shape[0] // num_groups
    w_a_3d = wa_w.view(num_groups, o_lora, per_group_in)
    s_a_3d = wa_s.view(num_groups, o_lora // 128, per_group_in // 128)

    align_m = deep_gemm.get_mk_alignment_for_contiguous_layout()
    tokens_padded = ((tokens + align_m - 1) // align_m) * align_m
    m_indices = m_indices_cache.get(tokens_padded) if m_indices_cache is not None else None
    if m_indices is None:
        m_indices = torch.arange(num_groups, dtype=torch.int32, device=o.device).repeat_interleave(tokens_padded)
        if m_indices_cache is not None and not torch.cuda.is_current_stream_capturing() and tokens_padded <= 4096:
            m_indices_cache[tokens_padded] = m_indices

    ac_fp8 = alloc_func(shape=(num_groups * tokens_padded, per_group_in), dtype=wa_w.dtype, device=o.device)
    ac_sf_cm = alloc_func(shape=(per_group_in // 128, num_groups * tokens_padded), dtype=torch.float32, device=o.device)
    ac_sf = ac_sf_cm.transpose(0, 1)
    dc_bf16 = alloc_func(shape=(num_groups * tokens_padded, o_lora), dtype=o.dtype, device=o.device)

    qm_a = wo_a.quant_method
    qm_b = wo_b.quant_method
    total_blocks_a = tokens * num_groups * (per_group_in // 128)
    groups_per_cta_a = 8 if total_blocks_a >= 1024 else 1
    num_warps_a = 2 if groups_per_cta_a == 8 else 1
    _wo_a_quant_for_contig_kernel[(triton.cdiv(total_blocks_a, groups_per_cta_a),)](
        x_ptr=o_contig,
        xq_ptr=ac_fp8,
        xs_ptr=ac_sf_cm,
        tokens=tokens,
        tokens_padded=tokens_padded,
        GROUPS=num_groups,
        K=per_group_in,
        GROUPS_PER_CTA=groups_per_cta_a,
        EPS=1e-10,
        USE_UE8M0=qm_a.use_ue8m0_scales,
        num_warps=num_warps_a,
    )
    _deepgemm_grouped_fp8_nt_contiguous(
        a_tuple=(ac_fp8, ac_sf),
        b_tuple=(w_a_3d, s_a_3d),
        out=dc_bf16,
        m_indices=m_indices,
    )

    tokens_aligned = (tokens + 3) // 4 * 4
    wo_b_in = num_groups * o_lora
    bq = alloc_func(shape=(tokens, wo_b_in), dtype=wo_b.mm_param.weight.dtype, device=o.device)
    bs_cm = alloc_func(shape=(wo_b_in // 128, tokens_aligned), dtype=torch.float32, device=o.device)
    bs = bs_cm.transpose(0, 1)[:tokens]
    total_blocks_b = tokens * (wo_b_in // 128)
    groups_per_cta_b = 8 if total_blocks_b >= 1024 else 1
    num_warps_b = 2 if groups_per_cta_b == 8 else 1
    _wo_b_untranspose_quant_fp8_b128_kernel[(triton.cdiv(total_blocks_b, groups_per_cta_b),)](
        x_ptr=dc_bf16,
        xq_ptr=bq,
        xs_ptr=bs_cm,
        tokens=tokens,
        tokens_padded=tokens_padded,
        tokens_aligned=tokens_aligned,
        GROUPS=num_groups,
        N=o_lora,
        GROUPS_PER_CTA=groups_per_cta_b,
        EPS=1e-10,
        USE_UE8M0=qm_b.use_ue8m0_scales,
        num_warps=num_warps_b,
    )
    out = alloc_func(shape=(tokens, out_dim), dtype=o.dtype, device=o.device)
    _deepgemm_fp8_nt(a_tuple=(bq, bs), b_tuple=(wo_b.mm_param.weight, wo_b.mm_param.weight_scale), out=out)
    return out


def _deepgemm_grouped_fp8_nt_contiguous(
    a_tuple: Tuple[torch.Tensor, torch.Tensor],
    b_tuple: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
) -> None:
    if HAS_DEEPGEMM:
        if hasattr(deep_gemm, "m_grouped_gemm_fp8_fp8_bf16_nt_contiguous"):
            deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_contiguous(
                lhs=a_tuple,
                rhs=b_tuple,
                out=out,
                m_indices=m_indices,
            )
            return
        if hasattr(deep_gemm, "m_grouped_fp8_gemm_nt_contiguous"):
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                a=a_tuple,
                b=b_tuple,
                d=out,
                grouped_layout=m_indices,
            )
            return
    raise RuntimeError("deep_gemm does not provide grouped fp8 NT contiguous GEMM kernel in this version")


@triton.jit(do_not_specialize=["tokens", "tokens_padded"])
def _wo_a_quant_for_contig_kernel(
    x_ptr: tl.tensor,
    xq_ptr: tl.tensor,
    xs_ptr: tl.tensor,
    tokens: int,
    tokens_padded: int,
    GROUPS: tl.constexpr,
    K: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    EPS: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    kb_n: tl.constexpr = K // 128
    g_kb_n: tl.constexpr = GROUPS * kb_n
    total_blocks = tokens * g_kb_n
    b_ids = tl.program_id(0) * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    valid = b_ids < total_blocks
    t = b_ids // g_kb_n
    g_kb = b_ids % g_kb_n
    g = g_kb // kb_n
    kb = g_kb % kb_n

    # 保持索引向量为 int32，仅把标量 stride 转为 int64 防止大批量偏移溢出（D-08）。
    cols = tl.arange(0, 128)[None, :]
    stride_128_i64 = tl.cast(128, tl.int64)
    stride_k_i64 = tl.cast(K, tl.int64)
    y = tl.load(x_ptr + b_ids[:, None] * stride_128_i64 + cols, mask=valid[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=1)
    y_s = tl.maximum(amax, EPS) / 448.0
    if USE_UE8M0:
        y_s = tl.exp2(tl.ceil(tl.log2(y_s)))
    y_q = tl.clamp(y / y_s[:, None], -448.0, 448.0).to(xq_ptr.dtype.element_ty)

    t_pad_i64 = tl.cast(tokens_padded, tl.int64)
    row = g * t_pad_i64 + t
    tl.store(xq_ptr + row[:, None] * stride_k_i64 + kb[:, None] * stride_128_i64 + cols, y_q, mask=valid[:, None])
    tl.store(xs_ptr + kb * (GROUPS * t_pad_i64) + row, y_s, mask=valid)


@triton.jit(do_not_specialize=["tokens", "tokens_padded", "tokens_aligned"])
def _wo_b_untranspose_quant_fp8_b128_kernel(
    x_ptr: tl.tensor,
    xq_ptr: tl.tensor,
    xs_ptr: tl.tensor,
    tokens: int,
    tokens_padded: int,
    tokens_aligned: int,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    EPS: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    nb_n: tl.constexpr = N // 128
    total_nb: tl.constexpr = GROUPS * nb_n
    total_blocks = tokens * total_nb
    b_ids = tl.program_id(0) * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    valid = b_ids < total_blocks
    g_nb = b_ids % total_nb
    t = b_ids // total_nb
    g = g_nb // nb_n
    nb = g_nb % nb_n

    # 保持索引向量为 int32，仅把标量 stride 转为 int64 防止大批量偏移溢出（D-08）。
    cols = tl.arange(0, 128)[None, :]
    stride_128_i64 = tl.cast(128, tl.int64)
    stride_n_i64 = tl.cast(N, tl.int64)
    stride_gn_i64 = tl.cast(GROUPS * N, tl.int64)
    t_pad_i64 = tl.cast(tokens_padded, tl.int64)
    src_off = (g[:, None] * t_pad_i64 + t[:, None]) * stride_n_i64 + nb[:, None] * stride_128_i64 + cols
    y = tl.load(x_ptr + src_off, mask=valid[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=1)
    y_s = tl.maximum(amax, EPS) / 448.0
    if USE_UE8M0:
        y_s = tl.exp2(tl.ceil(tl.log2(y_s)))
    y_q = tl.clamp(y / y_s[:, None], -448.0, 448.0).to(xq_ptr.dtype.element_ty)

    tl.store(xq_ptr + t[:, None] * stride_gn_i64 + g_nb[:, None] * stride_128_i64 + cols, y_q, mask=valid[:, None])
    tl.store(xs_ptr + g_nb * tl.cast(tokens_aligned, tl.int64) + t, y_s, mask=valid)
