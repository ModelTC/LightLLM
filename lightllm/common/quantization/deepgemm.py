import os
import torch
from typing import Optional, List, Union, Tuple

from lightllm.common.quantization.quantize_method import QuantizationMethod, WeightPack
from lightllm.common.quantization.registry import QUANTMETHODS
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import per_token_group_quant_fp8
from lightllm.utils.device_utils import is_sm100_gpu
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

try:
    import deep_gemm

    HAS_DEEPGEMM = True
    if (
        hasattr(deep_gemm, "set_pdl")
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 10
        and os.getenv("LIGHTLLM_DISABLE_DEEPGEMM_PDL", "0").strip().lower() not in ("1", "true", "yes", "on")
    ):
        deep_gemm.set_pdl(True)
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
        self.block_size = 128
        self.weight_suffix = "weight"
        self.weight_zero_point_suffix = None
        self.weight_scale_suffix = "weight_scale_inv"
        self.has_weight_scale = True
        self.has_weight_zero_point = False
        self.activation_quant_eps = 1e-10
        self.gemm_recipe = None

    @property
    def method_name(self):
        return "fp8w8a8-b128-deepgemm"

    @torch.no_grad()
    def warmup(self, weight_pack: WeightPack, max_m: int, dtype: torch.dtype):
        # SM90 normal GEMM selects layouts by ceil(M / {16, 32, 64, 128, 256}).
        # Cover each 64-row interval without changing the Triton autotune grid.
        n, k = weight_pack.weight.shape
        device = weight_pack.weight.device
        quant = torch.zeros((max_m, k), dtype=weight_pack.weight.dtype, device=device)
        out = torch.empty((max_m, n), dtype=dtype, device=device)
        lengths = sorted({1, 16, 32, max_m, *range(64, max_m + 1, 64)})
        for m in lengths:
            if m > max_m:
                continue
            # Each M needs its own TMA-aligned column-major scale stride.
            scale = torch.ones((k // self.block_size, (m + 3) // 4 * 4), dtype=torch.float32, device=device).T[:m]
            _deepgemm_fp8_nt((quant[:m], scale), (weight_pack.weight, weight_pack.weight_scale), out[:m])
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
        input_scale = getattr(input_tensor, "scale", None)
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
        else:
            assert out is not None, "prequantized input requires an explicit floating-point output"
            qinput_tensor = input_tensor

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
        self._lowm_cute_max_m = (
            int(os.getenv("LIGHTLLM_LOWM_CUTE_MXFP8_MAX_M", "32"))
            if os.getenv("LIGHTLLM_LOWM_CUTE_MXFP8", "0").strip() == "1"
            else 0
        )

    @property
    def method_name(self):
        return "fp8w8a8-b32-deepgemm"

    def _create_weight(self, out_dims, in_dim, dtype, device_id, num_experts=1):
        if not is_sm100_gpu() or (self.hf_quantization_config or {}).get("scale_fmt") != "ue8m0":
            raise ValueError("fp8w8a8-b32-deepgemm requires SM100 and UE8M0 weight scales")
        return super()._create_weight(out_dims, in_dim, dtype, device_id, num_experts)

    @torch.no_grad()
    def warmup(self, weight_pack: WeightPack, max_m: int, dtype: torch.dtype):
        if self._lowm_cute_max_m > 0:
            self._get_fi_cute_scale(weight_pack)
        return super().warmup(weight_pack, max_m, dtype)

    def _get_fi_cute_scale(self, weight_pack):
        fi_sf = getattr(weight_pack, "_fi_cute_scale", None)
        if fi_sf is not None:
            return fi_sf
        if torch.cuda.is_current_stream_capturing():
            return None
        w = weight_pack.weight
        ws = weight_pack.weight_scale
        if w.ndim != 2 or ws is None or ws.ndim != 2 or ws.dtype != torch.int32:
            return None
        n, k = w.shape
        if n % 128 != 0 or k % 128 != 0 or ws.shape != (n, k // 128):
            return None
        from flashinfer import block_scale_interleave

        sf_u8 = ws.contiguous().view(torch.uint8).reshape(n, k // 32)
        fi_sf = block_scale_interleave(sf_u8).view(-1).contiguous()
        weight_pack._fi_cute_scale = fi_sf
        return fi_sf

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: "WeightPack",
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            self._lowm_cute_max_m > 0
            and bias is None
            and getattr(input_tensor, "scale", None) is None
            and 1 <= input_tensor.shape[0] <= self._lowm_cute_max_m
            and input_tensor.dtype == torch.bfloat16
        ):
            fi_sf = self._get_fi_cute_scale(weight_pack)
            if fi_sf is not None:
                from flashinfer import mm_mxfp8, mxfp8_quantize

                alloc_func = torch.empty if not use_custom_tensor_mananger else self.cache_manager.empty
                if out is None:
                    out = alloc_func(
                        (input_tensor.shape[0], weight_pack.weight.shape[0]),
                        dtype=input_tensor.dtype,
                        device=input_tensor.device,
                    )
                a_q, a_s = mxfp8_quantize(input_tensor.contiguous(), is_sf_swizzled_layout=True)
                mm_mxfp8(
                    a_q,
                    weight_pack.weight.T,
                    a_s.view(-1),
                    fi_sf,
                    out=out,
                    out_dtype=input_tensor.dtype,
                    backend="cute-dsl",
                )
                return out
        return super().apply(
            input_tensor,
            weight_pack,
            out=out,
            workspace=workspace,
            use_custom_tensor_mananger=use_custom_tensor_mananger,
            bias=bias,
        )

    def apply_swiglu(self, input_tensor, weight_pack, limit=None, out=None, use_custom_tensor_mananger=True, bias=None):
        if (
            self._lowm_cute_max_m > 0
            and bias is None
            and limit is None
            and 1 <= input_tensor.shape[0] <= self._lowm_cute_max_m
            and input_tensor.dtype == torch.bfloat16
            and self._get_fi_cute_scale(weight_pack) is not None
        ):
            from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import silu_and_mul_fwd

            alloc_func = self.cache_manager.empty if use_custom_tensor_mananger else torch.empty
            act = alloc_func(
                (input_tensor.shape[0], input_tensor.shape[1] // 2),
                dtype=input_tensor.dtype,
                device=input_tensor.device,
            )
            silu_and_mul_fwd(input_tensor, act)
            return self.apply(
                act, weight_pack, out=out, use_custom_tensor_mananger=use_custom_tensor_mananger, bias=bias
            )
        return super().apply_swiglu(
            input_tensor, weight_pack, limit=limit, out=out,
            use_custom_tensor_mananger=use_custom_tensor_mananger, bias=bias
        )

    def apply_rmsnorm(self, input_tensor, weight_pack, norm_weight, eps, bias=None):
        # For M <= _lowm_cute_max_m, rmsnorm + cute-dsl MXFP8 beats fused DeepGEMM.
        if (
            self._lowm_cute_max_m > 0
            and bias is None
            and 1 <= input_tensor.shape[0] <= self._lowm_cute_max_m
            and input_tensor.dtype == torch.bfloat16
            and self._get_fi_cute_scale(weight_pack) is not None
        ):
            from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward

            normalized = self.cache_manager.empty(
                input_tensor.shape, dtype=input_tensor.dtype, device=input_tensor.device
            )
            rmsnorm_forward(input_tensor, norm_weight.weight, eps, out=normalized)
            out = self.apply(normalized, weight_pack, bias=bias)
            return normalized, out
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
        output.load_ok[0] = True
        output.load_ok[1] = True
        return

    def load_weight_scale(self, weight_scale: torch.Tensor, weight_pack: WeightPack) -> None:
        if weight_scale is None:
            return
        device = weight_pack.weight.device
        scale = weight_scale.cuda(device)
        if scale.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8)):
            u8 = scale.view(torch.uint8)
            rem = u8.shape[-1] % 4
            if rem:
                pad_shape = u8.shape[:-1] + (4 - rem,)
                pad = torch.full(pad_shape, 127, dtype=torch.uint8, device=device)
                u8 = torch.cat([u8, pad], dim=-1)
            packed = u8.contiguous().view(torch.int32)
            weight_pack.weight_scale.copy_(packed)
        elif scale.dtype == torch.int32:
            weight_pack.weight_scale.copy_(scale)
        else:
            n = weight_pack.weight.shape[-2]
            k = weight_pack.weight.shape[-1] * 2
            num_groups = scale.shape[0] if scale.ndim == 3 else None
            packed = deep_gemm.transform_sf_into_required_layout(
                scale.float(), n, k, (1, self.block_size), num_groups
            )
            weight_pack.weight_scale.copy_(packed)
        weight_pack.load_ok[1] = True

    def finalize_moe_weight(self, moe_weight) -> None:
        if not is_sm100_gpu():
            return
        try:
            from lightllm.utils.envs_utils import get_env_start_args

            if not getattr(get_env_start_args(), "enable_ep_moe", False):
                return
        except Exception:
            return
        args = get_env_start_args()
        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.fp4_nvls_trtllm import (
            is_nvls_trtllm_moe_enabled,
            prepare_nvls_trtllm_weights,
        )

        _tp = int(getattr(args, "tp", 0) or 0)
        if (
            getattr(args, "run_mode", None) in ("decode", "prefill")
            and is_nvls_trtllm_moe_enabled()
            and _tp in (4, 8)
            and (
                (int(moe_weight.w13.weight.shape[0]) == (384 // _tp) and int(moe_weight.w13.weight.shape[1]) == 4608)
                or (
                    getattr(args, "run_mode", None) == "decode"
                    and int(moe_weight.w13.weight.shape[0]) == (128 // _tp)
                    and int(moe_weight.w13.weight.shape[1]) in (4608, 5120)
                )
            )
        ):
            prepare_nvls_trtllm_weights(moe_weight.w13, moe_weight.w2)
            return
        if os.getenv("LIGHTLLM_PREFILL_DISABLE_MEGA_MOE", "0").strip().lower() in ("1", "true", "yes", "on"):
            return

        from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.fp4_mega import (
            prepare_mega_moe_weights,
        )

        prepare_mega_moe_weights(moe_weight.w13, moe_weight.w2)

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
        packed_sf_k = (in_dim // self.block_size + 3) // 4
        weight = torch.empty(expert_prefix + (out_dim, in_dim // 2), dtype=torch.int8, device=device_id)
        # Allocate in MN-major layout matching deep_gemm.transform_sf_into_required_layout
        weight_scale = (
            torch.empty(expert_prefix + (packed_sf_k, out_dim), dtype=torch.int32, device=device_id)
            .transpose(-2, -1)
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


def _deepgemm_fp8_nt(a_tuple, b_tuple, out, *, recipe=None):
    if recipe is not None:
        return deep_gemm.fp8_gemm_nt(a_tuple, b_tuple, out, recipe=recipe)
    if HAS_DEEPGEMM:
        if hasattr(deep_gemm, "gemm_fp8_fp8_bf16_nt"):
            return deep_gemm.gemm_fp8_fp8_bf16_nt([a_tuple[0], a_tuple[1]], [b_tuple[0], b_tuple[1]], out)
        if hasattr(deep_gemm, "fp8_gemm_nt"):
            return deep_gemm.fp8_gemm_nt((a_tuple[0], a_tuple[1]), (b_tuple[0], b_tuple[1]), out)
    raise RuntimeError("deep_gemm does not provide fp8 NT GEMM kernel in this version")
