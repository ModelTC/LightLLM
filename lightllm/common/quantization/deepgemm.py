import os
import torch
import triton
import triton.language as tl
from typing import Optional, List, Union, Tuple

from lightllm.common.quantization.quantize_method import QuantizationMethod, WeightPack
from lightllm.common.quantization.registry import QUANTMETHODS
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_num_warps
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    _ceil_to_ue8m0,
    per_token_group_quant_fp8,
)
from lightllm.utils.device_utils import is_sm100_gpu
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

try:
    import deep_gemm

    HAS_DEEPGEMM = True
except ImportError:
    HAS_DEEPGEMM = False


@triton.jit
def _rmsnorm_quant_fp8_b128_kernel(
    X,
    W,
    Y,
    Q,
    S,
    x_stride_m,
    x_stride_n,
    scale_stride_n,
    width: tl.constexpr,
    eps,
    quant_eps,
    BLOCK_SIZE: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    x = tl.load(X + row * x_stride_m + cols * x_stride_n, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / width
    rstd = 1.0 / tl.sqrt(var + eps)
    normalized = ((x * rstd) * w).to(Y.dtype.element_ty)
    tl.store(Y + row * width + cols, normalized, mask=mask)

    groups: tl.constexpr = BLOCK_SIZE // 128
    grouped = tl.reshape(normalized.to(tl.float32), (groups, 128))
    amax = tl.max(tl.abs(grouped), axis=1)
    scales = tl.maximum(amax, quant_eps) / 448.0
    if USE_UE8M0:
        scales = _ceil_to_ue8m0(scales)
    quant = tl.clamp(grouped / scales[:, None], -448.0, 448.0).to(Q.dtype.element_ty)
    tl.store(Q + row * width + cols, tl.reshape(quant, (BLOCK_SIZE,)), mask=mask)
    g_ids = tl.arange(0, groups)
    tl.store(S + row + g_ids * scale_stride_n, scales, mask=g_ids < (width // 128))


@triton.jit
def _wo_a_quant_for_contig_kernel(
    x_ptr,
    xq_ptr,
    xs_ptr,
    T,
    T_c,
    G: tl.constexpr,
    K: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    EPS: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    kb_n: tl.constexpr = K // 128
    g_kb_n: tl.constexpr = G * kb_n
    total_blocks = T * g_kb_n
    b_ids = tl.program_id(0) * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    valid = b_ids < total_blocks
    t = b_ids // g_kb_n
    g_kb = b_ids % g_kb_n
    g = g_kb // kb_n
    kb = g_kb % kb_n

    cols = tl.arange(0, 128)[None, :]
    y = tl.load(x_ptr + b_ids[:, None] * 128 + cols, mask=valid[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=1)
    y_s = tl.maximum(amax, EPS) / 448.0
    if USE_UE8M0:
        y_s = _ceil_to_ue8m0(y_s)
    y_q = tl.clamp(y / y_s[:, None], -448.0, 448.0).to(xq_ptr.dtype.element_ty)

    row = g * T_c + t
    tl.store(xq_ptr + row[:, None] * K + kb[:, None] * 128 + cols, y_q, mask=valid[:, None])
    tl.store(xs_ptr + kb * (G * T_c) + row, y_s, mask=valid)


@triton.jit
def _wo_b_untranspose_quant_fp8_b128_kernel(
    x_ptr,
    xq_ptr,
    xs_ptr,
    T,
    T_c,
    T_align,
    G: tl.constexpr,
    N: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    EPS: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    nb_n: tl.constexpr = N // 128
    total_nb: tl.constexpr = G * nb_n
    total_blocks = T * total_nb
    b_ids = tl.program_id(0) * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    valid = b_ids < total_blocks
    g_nb = b_ids % total_nb
    t = b_ids // total_nb
    g = g_nb // nb_n
    nb = g_nb % nb_n

    cols = tl.arange(0, 128)[None, :]
    src_off = (g[:, None] * T_c + t[:, None]) * N + nb[:, None] * 128 + cols
    y = tl.load(x_ptr + src_off, mask=valid[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=1)
    y_s = tl.maximum(amax, EPS) / 448.0
    if USE_UE8M0:
        y_s = _ceil_to_ue8m0(y_s)
    y_q = tl.clamp(y / y_s[:, None], -448.0, 448.0).to(xq_ptr.dtype.element_ty)

    tl.store(xq_ptr + t[:, None] * (G * N) + g_nb[:, None] * 128 + cols, y_q, mask=valid[:, None])
    tl.store(xs_ptr + g_nb * T_align + t, y_s, mask=valid)


_WO_A_M_INDICES_CACHE = {}


def preallocate_wo_a_m_indices(device: torch.device, num_groups: int, max_decode_tokens: int = 768) -> None:
    """Pre-allocate static m_indices tensors outside CUDA Graph capture."""
    if not HAS_DEEPGEMM or torch.cuda.is_current_stream_capturing():
        return
    align_m = deep_gemm.get_mk_alignment_for_contiguous_layout()
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    for t_c in range(align_m, ((max_decode_tokens + align_m - 1) // align_m) * align_m + 1, align_m):
        key = (dev_idx, num_groups, t_c)
        if key not in _WO_A_M_INDICES_CACHE:
            _WO_A_M_INDICES_CACHE[key] = torch.arange(num_groups, dtype=torch.int32, device=device).repeat_interleave(
                t_c
            )


def apply_fp8_b128_wo_a_wo_b(
    o: torch.Tensor,
    wo_a,
    wo_b,
    num_groups: int,
    alloc_func,
) -> torch.Tensor:
    """Execute native FP8-B128 grouped wo_a -> wo_b via DeepGEMM with fused transpose+quant."""
    T = o.shape[0]
    out_dim = wo_b.mm_param.weight.shape[0]
    if T == 0:
        return alloc_func((0, out_dim), dtype=o.dtype, device=o.device)

    o_contig = o.contiguous()
    wa_w = wo_a.mm_param.weight
    wa_s = wo_a.mm_param.weight_scale
    per_group_in = wa_w.shape[1]
    o_lora = wa_w.shape[0] // num_groups
    w_a_3d = wa_w.view(num_groups, o_lora, per_group_in)
    s_a_3d = wa_s.view(num_groups, o_lora // 128, per_group_in // 128)

    align_m = deep_gemm.get_mk_alignment_for_contiguous_layout()
    T_c = ((T + align_m - 1) // align_m) * align_m
    dev_idx = o.device.index if o.device.index is not None else torch.cuda.current_device()
    key = (dev_idx, num_groups, T_c)
    m_indices = _WO_A_M_INDICES_CACHE.get(key)
    if m_indices is None:
        m_indices = torch.arange(num_groups, dtype=torch.int32, device=o.device).repeat_interleave(T_c)
        if not torch.cuda.is_current_stream_capturing() and T_c <= 4096:
            _WO_A_M_INDICES_CACHE[key] = m_indices

    ac_fp8 = alloc_func((num_groups * T_c, per_group_in), dtype=wa_w.dtype, device=o.device)
    ac_sf_cm = alloc_func((per_group_in // 128, num_groups * T_c), dtype=torch.float32, device=o.device)
    ac_sf = ac_sf_cm.transpose(0, 1)
    dc_bf16 = alloc_func((num_groups * T_c, o_lora), dtype=o.dtype, device=o.device)

    qm_a = wo_a.quant_method
    qm_b = wo_b.quant_method
    gpc_a = 8 if (T * num_groups * (per_group_in // 128)) >= 1024 else 1
    nw_a = 2 if gpc_a == 8 else 1
    _wo_a_quant_for_contig_kernel[(triton.cdiv(T * num_groups * (per_group_in // 128), gpc_a),)](
        o_contig,
        ac_fp8,
        ac_sf_cm,
        T,
        T_c,
        G=num_groups,
        K=per_group_in,
        GROUPS_PER_CTA=gpc_a,
        EPS=qm_a.activation_quant_eps,
        USE_UE8M0=qm_a.use_ue8m0_scales,
        num_warps=nw_a,
    )
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous((ac_fp8, ac_sf), (w_a_3d, s_a_3d), dc_bf16, m_indices)

    T_al = (T + 3) // 4 * 4
    wo_b_in = num_groups * o_lora
    bq = alloc_func((T, wo_b_in), dtype=wo_b.mm_param.weight.dtype, device=o.device)
    bs_cm = alloc_func((wo_b_in // 128, T_al), dtype=torch.float32, device=o.device)
    bs = bs_cm.transpose(0, 1)[:T]
    gpc_b = 8 if (T * (wo_b_in // 128)) >= 1024 else 1
    nw_b = 2 if gpc_b == 8 else 1
    _wo_b_untranspose_quant_fp8_b128_kernel[(triton.cdiv(T * (wo_b_in // 128), gpc_b),)](
        dc_bf16,
        bq,
        bs_cm,
        T,
        T_c,
        T_al,
        G=num_groups,
        N=o_lora,
        GROUPS_PER_CTA=gpc_b,
        EPS=qm_b.activation_quant_eps,
        USE_UE8M0=qm_b.use_ue8m0_scales,
        num_warps=nw_b,
    )
    out = alloc_func((T, out_dim), dtype=o.dtype, device=o.device)
    _deepgemm_fp8_nt((bq, bs), (wo_b.mm_param.weight, wo_b.mm_param.weight_scale), out, recipe=qm_b.gemm_recipe)
    return out


class DeepGEMMBaseQuantizationMethod(QuantizationMethod):
    def __init__(self):
        super().__init__()
        from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager

        self.cache_manager = g_cache_manager
        assert HAS_DEEPGEMM, "deepgemm is not installed, you can't use quant api of it"
        self.mega_moe_mma_type = None

    def quantize(self, weight: torch.Tensor, output: WeightPack):
        raise NotImplementedError("Not implemented")

    def finalize_moe_weight(self, moe_weight):
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
            prepare_ep_moe_weights,
        )

        prepare_ep_moe_weights(moe_weight.w13, moe_weight.w2, self)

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
        self.block_size = 128
        self.activation_quant_eps = 1e-10
        self.gemm_recipe = None
        self.weight_suffix = "weight"
        self.weight_zero_point_suffix = None
        self.weight_scale_suffix = "weight_scale_inv"
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    @property
    def method_name(self):
        return "fp8w8a8-b128-deepgemm"

    @staticmethod
    def warmup_lengths(max_m: int):
        # SM90 normal GEMM selects layouts by ceil(M / {16, 32, 48, 64, 96, 128, 256}).
        # Cover small sub-tile boundaries and every 64-row interval without changing the Triton autotune grid.
        return sorted(m for m in {1, 16, 32, 48, 96, max_m, *range(64, max_m + 1, 64)} if m <= max_m)

    @torch.no_grad()
    def warmup(self, weight_pack: WeightPack, max_m: int, dtype: torch.dtype):
        self._warmup_dense_lengths(weight_pack, max_m, dtype, self.warmup_lengths(max_m))

    @torch.no_grad()
    def _warmup_dense_lengths(self, weight_pack: WeightPack, max_m: int, dtype: torch.dtype, lengths):
        valid_lengths = [m for m in lengths if 1 <= m <= max_m]
        if not valid_lengths:
            return
        n, k = weight_pack.weight.shape
        device = weight_pack.weight.device
        buf_m = max(valid_lengths)
        quant = torch.zeros((buf_m, k), dtype=weight_pack.weight.dtype, device=device)
        out = torch.empty((buf_m, n), dtype=dtype, device=device)
        for m in valid_lengths:
            # Each M needs its own TMA-aligned column-major scale stride.
            scale = torch.ones((k // self.block_size, (m + 3) // 4 * 4), dtype=torch.float32, device=device).T[:m]
            _deepgemm_fp8_nt((quant[:m], scale), (weight_pack.weight, weight_pack.weight_scale), out[:m])
        torch.cuda.synchronize()

    @staticmethod
    def moe_grouped_alignment() -> int:
        return deep_gemm.get_mk_alignment_for_contiguous_layout() if HAS_DEEPGEMM else 128

    @staticmethod
    def moe_grouped_warmup_lengths(max_m: int, alignment: int = None):
        if alignment is None:
            alignment = DeepGEMMFP8w8a8B128QuantizationMethod.moe_grouped_alignment()
        if max_m <= alignment:
            return [alignment]
        return list(range(alignment, max_m + 1, alignment))

    @torch.no_grad()
    def warmup_moe_grouped(self, weight_pack: WeightPack, max_m: int, dtype: torch.dtype, lengths=None):
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
            deepgemm_grouped_fp8_nt_contiguous,
        )

        alignment = self.moe_grouped_alignment()
        if lengths is None:
            lengths = self.moe_grouped_warmup_lengths(max_m, alignment=alignment)
        valid_lengths = [m for m in lengths if m >= alignment and m % alignment == 0]
        if not valid_lengths:
            return
        _, n, k = weight_pack.weight.shape
        device = weight_pack.weight.device
        buf_m = max(valid_lengths)
        quant = torch.zeros((buf_m, k), dtype=weight_pack.weight.dtype, device=device)
        out = torch.empty((buf_m, n), dtype=dtype, device=device)
        m_indices = torch.zeros((buf_m,), dtype=torch.int32, device=device)
        for m in valid_lengths:
            scale = torch.ones((k // self.block_size, (m + 3) // 4 * 4), dtype=torch.float32, device=device).T[:m]
            deepgemm_grouped_fp8_nt_contiguous(
                (quant[:m], scale),
                (weight_pack.weight, weight_pack.weight_scale),
                out[:m],
                m_indices[:m],
            )
        torch.cuda.synchronize()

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
        input_scale = None
        alloc_func = torch.empty if not use_custom_tensor_mananger else self.cache_manager.empty
        m, k = input_tensor.shape
        n = qweight.shape[0]
        if input_scale is None:
            qinput_tensor, input_scale = per_token_group_quant_fp8(
                input_tensor,
                self.block_size,
                eps=self.activation_quant_eps,
                dtype=qweight.dtype,
                column_major_scales=True,
                scale_tma_aligned=True,
                alloc_func=alloc_func,
                use_ue8m0_scales=self.use_ue8m0_scales,
                use_packed_ue8m0=self.use_packed_ue8m0,
            )

        if out is None:
            out = alloc_func((m, n), dtype=input_tensor.dtype, device=input_tensor.device)
        if self.gemm_recipe is not None:
            assert bias is None, f"Bias addition is not supported in {self.method_name}"
        _deepgemm_fp8_nt((qinput_tensor, input_scale), (qweight, weight_scale), out, recipe=self.gemm_recipe)
        return out

    def apply_swiglu(self, input_tensor, weight_pack, limit=None, out=None, use_custom_tensor_mananger=True, bias=None):
        from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import silu_and_mul_quant_fp8

        if self.use_packed_ue8m0 and self.gemm_recipe is None:
            # Keep the block-128 packed path on its existing SGLang quantizer.
            return super().apply_swiglu(input_tensor, weight_pack, limit, out, use_custom_tensor_mananger, bias)
        alloc_func = self.cache_manager.empty if use_custom_tensor_mananger else torch.empty
        quant, scale = silu_and_mul_quant_fp8(
            input_tensor,
            self.block_size,
            weight_pack.weight.dtype,
            limit=limit,
            alloc_func=alloc_func,
            use_ue8m0_scales=self.use_ue8m0_scales,
            use_packed_ue8m0=self.use_packed_ue8m0,
            eps=self.activation_quant_eps,
        )
        if out is None:
            out = alloc_func(
                (input_tensor.shape[0], weight_pack.weight.shape[0]),
                dtype=input_tensor.dtype,
                device=input_tensor.device,
            )
        if self.gemm_recipe is not None:
            assert bias is None, f"Bias addition is not supported in {self.method_name}"
        _deepgemm_fp8_nt((quant, scale), (weight_pack.weight, weight_pack.weight_scale), out, recipe=self.gemm_recipe)
        return out

    def apply_rmsnorm(self, input_tensor, weight_pack, norm_weight, eps, bias=None):
        width = input_tensor.shape[-1]
        if (
            self.use_packed_ue8m0
            or self.block_size != 128
            or bias is not None
            or input_tensor.dtype != torch.bfloat16
            or width % 128 != 0
            or width > 4096
        ):
            return super().apply_rmsnorm(input_tensor, weight_pack, norm_weight, eps, bias=bias)

        rows = input_tensor.shape[0]
        device = input_tensor.device
        normalized = torch.empty(input_tensor.shape, dtype=input_tensor.dtype, device=device)
        quant = self.cache_manager.empty(input_tensor.shape, dtype=weight_pack.weight.dtype, device=device)
        aligned_rows = (rows + 3) // 4 * 4
        scale = self.cache_manager.empty((width // 128, aligned_rows), dtype=torch.float32, device=device).t()[:rows]
        if rows > 0:
            block_size = max(128, triton.next_power_of_2(width))
            _rmsnorm_quant_fp8_b128_kernel[(rows,)](
                input_tensor,
                norm_weight.weight,
                normalized,
                quant,
                scale,
                input_tensor.stride(0),
                input_tensor.stride(1),
                scale.stride(1),
                width=width,
                eps=eps,
                quant_eps=self.activation_quant_eps,
                BLOCK_SIZE=block_size,
                USE_UE8M0=self.use_ue8m0_scales,
                num_warps=rmsnorm_num_warps,
            )
        out = self.cache_manager.empty((rows, weight_pack.weight.shape[0]), dtype=input_tensor.dtype, device=device)
        _deepgemm_fp8_nt((quant, scale), (weight_pack.weight, weight_pack.weight_scale), out, recipe=self.gemm_recipe)
        return normalized, out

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


@QUANTMETHODS.register("fp8w8a8-b32-deepgemm", platform="cuda")
class DeepGEMMFP8w8a8B32QuantizationMethod(DeepGEMMFP8w8a8B128QuantizationMethod):
    def __init__(self):
        super().__init__()
        self.block_size = 32
        self.activation_quant_eps = 1e-4
        self.gemm_recipe = (1, 1, 32)
        self.weight_scale_suffix = "scale"

    @property
    def method_name(self):
        return "fp8w8a8-b32-deepgemm"

    def _create_weight(self, out_dims, in_dim, dtype, device_id, num_experts=1):
        if not is_sm100_gpu() or (self.hf_quantization_config or {}).get("scale_fmt") != "ue8m0":
            raise ValueError("fp8w8a8-b32-deepgemm requires SM100 and UE8M0 weight scales")
        return super()._create_weight(out_dims, in_dim, dtype, device_id, num_experts)

    def apply_rmsnorm(self, input_tensor, weight_pack, norm_weight, eps, bias=None):
        # Small batches save a launch. Large prefill batches use the separate kernels.
        if input_tensor.shape[0] > 512:
            return super().apply_rmsnorm(input_tensor, weight_pack, norm_weight, eps, bias=bias)

        from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import rmsnorm_quant_mxfp8

        assert bias is None, f"Bias addition is not supported in {self.method_name}"
        normalized, quant, scale = rmsnorm_quant_mxfp8(
            input_tensor, norm_weight.weight, eps, self.activation_quant_eps, self.cache_manager.empty
        )
        out = self.cache_manager.empty(
            (input_tensor.shape[0], weight_pack.weight.shape[0]), dtype=input_tensor.dtype, device=input_tensor.device
        )
        _deepgemm_fp8_nt((quant, scale), (weight_pack.weight, weight_pack.weight_scale), out, recipe=self.gemm_recipe)
        return normalized, out

    def load_weight_scale(self, weight_scale, weight_pack):
        if weight_scale is not None:
            super().load_weight_scale(weight_scale.float(), weight_pack)


MXFP8_MOE_QUANT_METHOD = "mxfp8-moe-deepgemm"


@QUANTMETHODS.register(MXFP8_MOE_QUANT_METHOD, platform="cuda")
class MXFP8DeepGEMMQuantizationMethod(DeepGEMMFP8w8a8B32QuantizationMethod):
    def __init__(self):
        super().__init__()
        self.weight_scale_suffix = "weight_scale"

    @property
    def method_name(self):
        return MXFP8_MOE_QUANT_METHOD

    def load_weight_scale(self, weight_scale, weight_pack):
        n, k = weight_pack.weight.shape
        if weight_scale.shape != (n, k // 32) or weight_scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError("MXFP8 experts expect a [N, K/32] UE8M0 weight scale")
        scale = weight_scale.view(torch.float8_e8m0fnu).to(device=weight_pack.weight.device, dtype=torch.float32)
        packed = deep_gemm.transform_sf_into_required_layout(scale, n, k, (1, 1, 32), is_sfa=False)
        QuantizationMethod.load_weight_scale(self, packed, weight_pack)


@QUANTMETHODS.register("fp4fp8-b32-deepgemm", platform="cuda")
class DeepGEMMFP8FP4B32QuantizationMethod(DeepGEMMBaseQuantizationMethod):
    def __init__(self):
        super().__init__()
        self.block_size = 32
        self.weight_suffix = "weight"
        self.weight_zero_point_suffix = None
        self.weight_scale_suffix = "scale"
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    @property
    def method_name(self):
        return "fp4fp8-b32-deepgemm"

    def load_weight_scale(self, weight_scale: torch.Tensor, weight_pack: WeightPack) -> None:
        n, packed_k = weight_pack.weight.shape
        scale = weight_scale.to(device=weight_pack.weight.device, dtype=torch.float32)
        packed_scale = deep_gemm.transform_sf_into_required_layout(scale, n, packed_k * 2, (1, self.block_size), None)
        super().load_weight_scale(packed_scale, weight_pack)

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
        packed_scale_cols = (in_dim // self.block_size + 3) // 4
        weight_scale = torch.empty(
            expert_prefix + (packed_scale_cols, out_dim), dtype=torch.int32, device=f"cuda:{device_id}"
        ).transpose(-1, -2)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=out_dims,
            weight_scale_split_dim=-2,
        )
        return mm_param, mm_param_list


@QUANTMETHODS.register(["mxfp4w4a16-b32-marlin"], platform="cuda")
class MXFP4MoEQuantizationMethod(QuantizationMethod):
    def __init__(self):
        super().__init__()
        self.block_size = 32
        self.weight_suffix = "weight"
        self.weight_zero_point_suffix = None
        self.weight_scale_suffix = "scale"
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    @property
    def method_name(self):
        return "mxfp4w4a16-b32-marlin"

    def quantize(self, weight: torch.Tensor, output: WeightPack):
        raise NotImplementedError("mxfp4w4a16-b32-marlin only loads pre-packed MXFP4 expert weights")

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: "WeightPack",
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError("mxfp4w4a16-b32-marlin is only implemented for fused MoE expert weights")

    def _probe_marlin_layout(self, size_n: int, size_k: int, dtype: torch.dtype, device_id: int):
        """用零输入走一遍真实的 per-expert repack 路径,探出 marlin 终态布局的形状与类型。
        只调用 finalize 同款的 vllm 函数,不复刻其内部公式,杜绝形状漂移。结果按维度缓存
        (各 MoE 层同维,全程只探两次: w13 一次、w2 一次)。"""
        cache_key = (size_n, size_k, dtype)
        cache = getattr(self, "_marlin_layout_cache", None)
        if cache is None:
            cache = self._marlin_layout_cache = {}
        if cache_key in cache:
            return cache[cache_key]

        import vllm._custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            get_marlin_input_dtype,
            marlin_permute_scales,
        )
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
            mxfp4_marlin_process_scales,
        )

        input_dtype = get_marlin_input_dtype()
        is_a_8bit = input_dtype is not None and input_dtype.itemsize == 1
        device = f"cuda:{device_id}"
        qweight = torch.zeros((size_n, size_k // 2), dtype=torch.int8, device=device).view(torch.int32).T.contiguous()
        marlin_qweight = ops.gptq_marlin_repack(
            b_q_weight=qweight,
            perm=torch.empty(0, dtype=torch.int, device=device),
            size_k=size_k,
            size_n=size_n,
            num_bits=4,
            is_a_8bit=is_a_8bit,
        )
        scale = torch.zeros((size_k // self.block_size, size_n), dtype=dtype, device=device)
        marlin_scale = marlin_permute_scales(
            s=scale, size_k=size_k, size_n=size_n, group_size=self.block_size, is_a_8bit=is_a_8bit
        )
        marlin_scale = mxfp4_marlin_process_scales(marlin_scale, input_dtype=input_dtype)
        layout = (
            (tuple(marlin_qweight.shape), marlin_qweight.dtype),
            (tuple(marlin_scale.shape), marlin_scale.dtype),
        )
        cache[cache_key] = layout
        return layout

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        out_dims = [(n + 127) // 128 * 128 for n in out_dims]
        in_dim = (in_dim + 127) // 128 * 128
        out_dim = sum(out_dims)
        assert in_dim % self.block_size == 0, "MXFP4 scale dimension must be divisible by block_size"
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        # CPU 暂存区: load_hf_weights 灌入原始预打包 MXFP4,finalize 时 repack 进 CUDA 终态。
        weight = torch.zeros(expert_prefix + (out_dim, in_dim // 2), dtype=torch.int8, device="cpu")
        weight_scale = torch.ones(
            expert_prefix + (out_dim, in_dim // self.block_size), dtype=torch.float8_e8m0fnu, device="cpu"
        )
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        # CUDA 终态(marlin 布局)在构造期物化,使 mem manager 的 profile 看到真实权重占用
        # ("构造即分配、load 只灌数"的框架契约,与其它 quant 方法一致;惰性到 finalize 才
        # 进卡会让空卡 profile 把 kv 池撑到挤爆权重加载)。finalize 时 repack 结果拷入。
        (w_shape, w_dtype), (s_shape, s_dtype) = self._probe_marlin_layout(out_dim, in_dim, dtype, device_id)
        mm_param.marlin_weight = torch.empty((num_experts,) + w_shape, dtype=w_dtype, device=f"cuda:{device_id}")
        mm_param.marlin_weight_scale = torch.empty((num_experts,) + s_shape, dtype=s_dtype, device=f"cuda:{device_id}")
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=out_dims,
            weight_scale_split_dim=-2,
        )
        return mm_param, mm_param_list

    def load_weight(self, weight, pack):
        n, k = weight.shape[-2:]
        pack.weight[..., :n, :k].copy_(weight)
        pack.load_ok[0] = True

    def load_weight_scale(self, scale, pack):
        n, k = scale.shape[-2:]
        pack.weight_scale[..., :n, :k].copy_(scale)
        pack.load_ok[1] = True

    def finalize_moe_weight(self, moe_weight):
        try:
            from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
                prepare_moe_mxfp4_layer_for_marlin,
            )
        except Exception as e:
            raise RuntimeError(f"mxfp4w4a16-b32-marlin requires vLLM MXFP4 packing utilities, error={repr(e)}") from e

        class _MXFP4Layer:
            pass

        device = moe_weight.w13.marlin_weight.device
        layer = _MXFP4Layer()
        layer.params_dtype = moe_weight.data_type_
        w13 = moe_weight.w13.weight.view(torch.uint8).to(device=device, non_blocking=True).contiguous()
        w2 = moe_weight.w2.weight.view(torch.uint8).to(device=device, non_blocking=True).contiguous()
        w13_scale = moe_weight.w13.weight_scale.to(device=device, non_blocking=True).contiguous()
        w2_scale = moe_weight.w2.weight_scale.to(device=device, non_blocking=True).contiguous()
        (
            w13_new,
            w2_new,
            w13_scale_new,
            w2_scale_new,
            _,
            _,
        ) = prepare_moe_mxfp4_layer_for_marlin(layer, w13, w2, w13_scale, w2_scale, None, None)
        # repack 结果拷入构造期预分配的 marlin 终态 buffer(与 AWQ marlin 路径同形态),
        # CPU 暂存与 repack 临时随引用释放;shape 失配会在 copy_ 处显式报错(探针保证一致)。
        moe_weight.w13.marlin_weight.copy_(w13_new)
        moe_weight.w13.marlin_weight_scale.copy_(w13_scale_new)
        moe_weight.w2.marlin_weight.copy_(w2_new)
        moe_weight.w2.marlin_weight_scale.copy_(w2_scale_new)
        moe_weight.w13.weight = moe_weight.w13.marlin_weight
        moe_weight.w13.weight_scale = moe_weight.w13.marlin_weight_scale
        moe_weight.w2.weight = moe_weight.w2.marlin_weight
        moe_weight.w2.weight_scale = moe_weight.w2.marlin_weight_scale


def _deepgemm_fp8_nt(a_tuple, b_tuple, out, *, recipe=None):
    if recipe is not None:
        return deep_gemm.fp8_gemm_nt(a_tuple, b_tuple, out, recipe=recipe)
    if HAS_DEEPGEMM:
        if hasattr(deep_gemm, "gemm_fp8_fp8_bf16_nt"):
            return deep_gemm.gemm_fp8_fp8_bf16_nt([a_tuple[0], a_tuple[1]], [b_tuple[0], b_tuple[1]], out)
        if hasattr(deep_gemm, "fp8_gemm_nt"):
            return deep_gemm.fp8_gemm_nt((a_tuple[0], a_tuple[1]), (b_tuple[0], b_tuple[1]), out)
    raise RuntimeError("deep_gemm does not provide fp8 NT GEMM kernel in this version")
