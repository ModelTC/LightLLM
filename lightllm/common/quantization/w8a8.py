import os
import threading
import torch
import torch.nn.functional as F
from typing import Optional, List, Union, Tuple
from .quantize_method import QuantizationMethod, WeightPack
from .registry import QUANTMETHODS
from lightllm.common.basemodel.triton_kernel.quantization.scaled_mm_per_token_kernel import fp8_scaled_mm_per_token
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    per_token_group_quant_fp8,
    lightllm_per_token_group_quant_fp8,
)
from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_gemm_kernel import w8a8_block_fp8_matmul
from lightllm.utils.vllm_utils import HAS_VLLM, vllm_ops, cutlass_scaled_mm
from lightllm.utils.sgl_utils import HAS_SGL_KERNEL, sgl_ops

_HAS_SGL_FP8 = HAS_SGL_KERNEL and sgl_ops is not None and hasattr(sgl_ops, "fp8_scaled_mm")


if HAS_VLLM:
    scaled_fp8_quant = vllm_ops.scaled_fp8_quant

LIGHTLLM_USE_TRITON_FP8_SCALED_MM = os.getenv("LIGHTLLM_USE_TRITON_FP8_SCALED_MM", "False").upper() in [
    "ON",
    "TRUE",
    "1",
]


class BaseQuantizationMethod(QuantizationMethod):
    def __init__(self):
        super().__init__()
        from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager

        self.cache_manager = g_cache_manager

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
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
        return "w8a8-base"

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        raise NotImplementedError("Not implemented")


@QUANTMETHODS.register(["w8a8-vllm", "w8a8"], platform="cuda")
class w8a8QuantizationMethod(BaseQuantizationMethod):
    def __init__(self):
        super().__init__()
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        weight = weight.float().cuda(self.device_id_)
        scale = weight.abs().max(dim=-1)[0] / 127
        weight = weight / scale.reshape(-1, 1)
        weight = torch.round(weight.clamp(min=-127, max=127)).to(dtype=torch.int8)
        output.weight.copy_(weight)
        output.weight_scale.copy_(scale)
        return

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input_scale = None
        qweight = weight_pack.weight.t()
        weight_scale = weight_pack.weight_scale
        input_scale = None  # dynamic quantization for input tensor
        x_q, x_scale, x_zp = vllm_ops.scaled_int8_quant(input_tensor, scale=input_scale, azp=None, symmetric=True)
        m = input_tensor.shape[0]
        n = qweight.shape[1]
        if out is None:
            if use_custom_tensor_mananger:
                out = self.cache_manager.alloc_tensor((m, n), input_tensor.dtype, device=input_tensor.device)
            else:
                out = torch.empty((m, n), dtype=input_tensor.dtype, device=input_tensor.device)
        cutlass_scaled_mm(out, x_q, qweight, x_scale, weight_scale, bias)
        return out

    @property
    def method_name(self):
        return "w8a8-vllm"

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        out_dim = sum(out_dims) if isinstance(out_dims, list) else out_dims
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        weight = torch.empty(expert_prefix + (out_dim, in_dim), dtype=torch.int8).cuda(device_id)
        weight_scale = torch.empty(expert_prefix + (out_dim,), dtype=torch.float32).cuda(device_id)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=out_dims,
            weight_scale_split_dim=-1,
        )
        return mm_param, mm_param_list


@QUANTMETHODS.register(["fp8w8a8-vllm", "fp8w8a8"], platform="cuda")
class FP8w8a8QuantizationMethod(BaseQuantizationMethod):
    def __init__(self):
        super().__init__()
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        qweight, weight_scale = scaled_fp8_quant(
            weight.cuda(self.device_id_), scale=None, use_per_token_if_dynamic=True
        )
        output.weight.copy_(qweight)
        output.weight_scale.copy_(weight_scale.view(-1))
        return

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qweight = weight_pack.weight.t()
        weight_scale = weight_pack.weight_scale
        x_q, x_scale = scaled_fp8_quant(input_tensor, scale=None, scale_ub=None, use_per_token_if_dynamic=True)
        m = input_tensor.shape[0]
        n = qweight.shape[1]
        if out is None:
            if use_custom_tensor_mananger:
                out = self.cache_manager.alloc_tensor((m, n), input_tensor.dtype, device=input_tensor.device)
            else:
                out = torch.empty((m, n), dtype=input_tensor.dtype, device=input_tensor.device)
        if LIGHTLLM_USE_TRITON_FP8_SCALED_MM:
            out = fp8_scaled_mm_per_token(x_q, qweight, x_scale, weight_scale, input_tensor.dtype, out)
            assert bias is None, "Bias addition is not supported in fp8w8a8 quantization method for now"
        else:
            cutlass_scaled_mm(out, x_q, qweight, x_scale, weight_scale, bias)
        return out

    @property
    def method_name(self):
        return "fp8w8a8-vllm"

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        out_dim = sum(out_dims) if isinstance(out_dims, list) else out_dims
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        weight = torch.empty(expert_prefix + (out_dim, in_dim), dtype=torch.float8_e4m3fn).cuda(device_id)
        weight_scale = torch.empty(expert_prefix + (out_dim,), dtype=torch.float32).cuda(device_id)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)

        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=out_dims,
            weight_scale_split_dim=-1,
        )
        return mm_param, mm_param_list


class FP8w8a8PerTensorQuantizationMethod(BaseQuantizationMethod):
    """Common weight and activation quantization for FP8 per-tensor GEMMs.

    A fused dense projection may be exposed as several ``WeightPack`` objects
    during checkpoint loading (for example, the gate and up projections). The
    packs are views of one fused runtime weight and therefore must be quantized
    together with one scale. Private ``_ptq_*`` attributes coordinate that
    deferred loading path until every source tensor is available.
    """

    def __init__(self):
        super().__init__()
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    def _fp8_ptq_quant(self, weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize a complete weight tensor with one FP8 E4M3 scale."""
        weight = weight.float().cuda(self.device_id_)
        fp8_e4m3_max = torch.finfo(torch.float8_e4m3fn).max
        # Map the largest absolute weight to the largest finite E4M3 value. The
        # lower bound keeps an all-zero tensor from producing a zero divisor.
        scale = weight.abs().max() / fp8_e4m3_max
        scale = torch.clamp(scale, min=torch.finfo(torch.float32).tiny)
        qweight = (weight / scale).clamp(min=-fp8_e4m3_max, max=fp8_e4m3_max).to(dtype=torch.float8_e4m3fn)
        return qweight, scale.reshape(-1)

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        qweight, weight_scale = self._fp8_ptq_quant(weight)
        output.weight.copy_(qweight)
        # The logical scale is always a single value. Triton and Cutlass store it
        # as one element, whereas the SGL GEMM API requires an [N] scale buffer.
        # Tensor.copy_ broadcasts the scalar into that backend-specific storage
        # without changing the per-tensor quantization semantics.
        output.weight_scale.copy_(weight_scale)
        return

    def load_weight(self, weight: torch.Tensor, weight_pack: WeightPack) -> None:
        # A pack without staging metadata represents a complete weight, so the
        # standard loader can quantize it immediately. Split packs instead defer
        # quantization through their shared parent pack.
        parent_pack = getattr(weight_pack, "_ptq_parent_pack", None)
        if parent_pack is None:
            super().load_weight(weight, weight_pack)
            return

        # Checkpoint loaders may populate sibling projections concurrently. The
        # parent lock protects the loaded flags and guarantees that exactly one
        # thread performs the final fused quantization and metadata cleanup.
        with parent_pack._ptq_staged_lock:
            if parent_pack._ptq_finalized:
                return
            staged_view = weight_pack._ptq_staged_view
            staged_view.copy_(weight.to(dtype=staged_view.dtype))
            weight_pack._ptq_staged_loaded = True
            if all(child_pack._ptq_staged_loaded for child_pack in parent_pack._ptq_child_packs):
                # Quantizing each child independently would produce different
                # scales for slices of the same fused GEMM weight. Quantize the
                # assembled buffer once so every output channel uses the scale
                # stored on the parent pack.
                self.quantize(parent_pack._ptq_staging_buffer, parent_pack)
                parent_pack.load_ok = [True, True, True]
                for child_pack in parent_pack._ptq_child_packs:
                    child_pack.load_ok = [True, True, True]
                parent_pack._ptq_finalized = True

                # The full-precision CPU staging allocation is needed only while
                # checkpoint shards are arriving. Drop all parent/child metadata
                # after quantization so it cannot retain memory for inference.
                child_packs = parent_pack._ptq_child_packs
                del parent_pack._ptq_staging_buffer
                del parent_pack._ptq_child_packs
                for child_pack in child_packs:
                    del child_pack._ptq_parent_pack
                    del child_pack._ptq_staged_view
                    del child_pack._ptq_staged_loaded
        return

    def _dynamic_quant_input(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        qweight = weight_pack.weight.t()
        weight_scale = weight_pack.weight_scale
        m = input_tensor.shape[0]
        k = input_tensor.shape[-1]
        n = qweight.shape[1]
        # Per-token activation quantization is the group-quantization case where
        # group_size equals the full K dimension. Call the LightLLM Triton kernel
        # directly because the generic wrapper may dispatch to the SGL kernel,
        # which rejects group_size == K.
        alloc_func = self.cache_manager.empty if use_custom_tensor_mananger else torch.empty
        x_q = alloc_func((m, k), dtype=torch.float8_e4m3fn, device=input_tensor.device)
        x_scale = alloc_func((m, 1), dtype=torch.float32, device=input_tensor.device)
        lightllm_per_token_group_quant_fp8(input_tensor, k, x_q, x_scale)
        assert bias is None, f"Bias addition is not supported in {self.method_name} for now"
        return qweight, weight_scale, x_q, x_scale, m, n

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        if num_experts != 1:
            raise NotImplementedError("FP8 per-tensor quantization currently supports dense weights only")
        if isinstance(out_dims, int):
            out_dims = [out_dims]
        out_dim = sum(out_dims)
        weight = torch.empty((out_dim, in_dim), dtype=torch.float8_e4m3fn, device=f"cuda:{device_id}")
        weight_scale = self._create_weight_scale(out_dim, device_id)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        weight_splits = torch.split(weight, out_dims, dim=-2)
        mm_param_list = [WeightPack(weight=split_weight, weight_scale=weight_scale) for split_weight in weight_splits]
        if len(mm_param_list) > 1:
            # Checkpoints store fused projections as separate tensors, but this
            # method needs one scale for the concatenated runtime weight. Give
            # each child a view into a full-precision CPU staging buffer; the last
            # child loaded triggers one quantization of the complete parent pack.
            staging_buffer = torch.empty((out_dim, in_dim), dtype=dtype, device="cpu")
            mm_param._ptq_staging_buffer = staging_buffer
            mm_param._ptq_child_packs = mm_param_list
            mm_param._ptq_staged_lock = threading.Lock()
            mm_param._ptq_finalized = False
            staged_views = torch.split(staging_buffer, out_dims, dim=-2)
            for child_pack, staged_view in zip(mm_param_list, staged_views):
                child_pack._ptq_parent_pack = mm_param
                child_pack._ptq_staged_view = staged_view
                child_pack._ptq_staged_loaded = False
        return mm_param, mm_param_list

    def _create_weight_scale(self, out_dim: int, device_id: int) -> torch.Tensor:
        # Triton and Cutlass consume the logical per-tensor scale directly, so
        # their weight packs reserve only one element regardless of output size.
        return torch.empty((1,), dtype=torch.float32, device=f"cuda:{device_id}")


@QUANTMETHODS.register("fp8w8a8-pt-vllm", platform="cuda")
class FP8w8a8PerTensorVllmQuantizationMethod(FP8w8a8PerTensorQuantizationMethod):
    def __init__(self):
        super().__init__()
        if not HAS_VLLM:
            raise RuntimeError("fp8w8a8-pt-vllm requires vllm with cutlass_scaled_mm support")

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qweight, weight_scale, x_q, x_scale, _, _ = self._dynamic_quant_input(
            input_tensor, weight_pack, use_custom_tensor_mananger, bias
        )
        result = vllm_ops.cutlass_scaled_mm(
            x_q, qweight, x_scale, weight_scale.reshape(1, 1).to(torch.float32), input_tensor.dtype
        )
        return out.copy_(result) if out is not None else result

    @property
    def method_name(self):
        return "fp8w8a8-pt-vllm"


@QUANTMETHODS.register("fp8w8a8-pt-sgl", platform="cuda")
class FP8w8a8PerTensorSglQuantizationMethod(FP8w8a8PerTensorQuantizationMethod):
    def __init__(self):
        super().__init__()
        if not _HAS_SGL_FP8:
            raise RuntimeError("fp8w8a8-pt-sgl requires sgl_kernel.fp8_scaled_mm support")

    def _create_weight_scale(self, out_dim: int, device_id: int) -> torch.Tensor:
        # SGL's scaled GEMM accepts only per-output-channel weight scales. Reserve
        # a contiguous [N] buffer; quantize() fills every entry with the same
        # scalar so this remains mathematically equivalent to per-tensor scaling.
        return torch.empty((out_dim,), dtype=torch.float32, device=f"cuda:{device_id}")

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qweight, weight_scale, x_q, x_scale, _, _ = self._dynamic_quant_input(
            input_tensor, weight_pack, use_custom_tensor_mananger, bias
        )
        result = sgl_ops.fp8_scaled_mm(x_q, qweight, x_scale, weight_scale, input_tensor.dtype)
        return out.copy_(result) if out is not None else result

    @property
    def method_name(self):
        return "fp8w8a8-pt-sgl"


@QUANTMETHODS.register(["fp8w8a8-pt-triton", "fp8w8a8-pt"], platform="cuda")
class FP8w8a8PerTensorTritonQuantizationMethod(FP8w8a8PerTensorQuantizationMethod):
    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qweight, weight_scale, x_q, x_scale, m, n = self._dynamic_quant_input(
            input_tensor, weight_pack, use_custom_tensor_mananger, bias
        )
        if out is None:
            if use_custom_tensor_mananger:
                out = self.cache_manager.alloc_tensor((m, n), input_tensor.dtype, device=input_tensor.device)
            else:
                out = torch.empty((m, n), dtype=input_tensor.dtype, device=input_tensor.device)
        return fp8_scaled_mm_per_token(
            x_q,
            qweight,
            x_scale,
            weight_scale,
            input_tensor.dtype,
            out,
        )

    @property
    def method_name(self):
        return "fp8w8a8-pt-triton"


class FP8w8a8B128QuantizationMethod(BaseQuantizationMethod):
    use_ue8m0_scales = False

    def __init__(self):
        super().__init__()
        self.block_size = 128
        self.activation_quant_eps = 1e-10
        self.weight_scale_suffix = "weight_scale_inv"
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_quant_kernel import weight_quant

        device = output.weight.device
        weight, scale = weight_quant(
            weight.cuda(device),
            self.block_size,
            use_ue8m0_scales=self.use_ue8m0_scales,
        )
        output.weight.copy_(weight)
        output.weight_scale.copy_(scale)
        return

    def _dynamic_quant_input(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qweight = weight_pack.weight.t()
        weight_scale = weight_pack.weight_scale.t()
        m, _ = input_tensor.shape
        n = qweight.shape[1]
        alloc_func = torch.empty if not use_custom_tensor_mananger else self.cache_manager.empty
        qinput_tensor, input_scale = per_token_group_quant_fp8(
            input_tensor,
            self.block_size,
            eps=self.activation_quant_eps,
            dtype=qweight.dtype,
            alloc_func=alloc_func,
            use_ue8m0_scales=self.use_ue8m0_scales,
        )
        if out is None:
            out = alloc_func((m, n), dtype=input_tensor.dtype, device=input_tensor.device)
        return qinput_tensor, qweight, input_scale, weight_scale, out

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        out_dim = sum(out_dims) if isinstance(out_dims, list) else out_dims
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        weight = torch.empty(expert_prefix + (out_dim, in_dim), dtype=torch.float8_e4m3fn).cuda(device_id)
        weight_scale = torch.empty(
            expert_prefix + (out_dim // self.block_size, in_dim // self.block_size), dtype=torch.float32
        ).cuda(device_id)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        weight_scale_out_dims = [_out_dim // self.block_size for _out_dim in out_dims]
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=weight_scale_out_dims,
            weight_scale_split_dim=-2,
        )
        return mm_param, mm_param_list


@QUANTMETHODS.register("fp8w8a8-b128-vllm", platform="cuda")
class FP8w8a8B128VllmQuantizationMethod(FP8w8a8B128QuantizationMethod):
    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qinput_tensor, qweight, input_scale, weight_scale, out = self._dynamic_quant_input(
            input_tensor, weight_pack, out, use_custom_tensor_mananger
        )
        if qweight.shape[1] % self.block_size != 0:
            raise ValueError(
                "fp8w8a8-b128-vllm requires the output dimension to be divisible by 128; "
                "use fp8w8a8-b128-triton instead"
            )
        input_scale = input_scale.t().contiguous().t()
        cutlass_scaled_mm(out, qinput_tensor, qweight, input_scale, weight_scale, bias)
        return out

    @property
    def method_name(self):
        return "fp8w8a8-b128-vllm"


@QUANTMETHODS.register(["fp8w8a8-b128-triton", "fp8w8a8-b128"], platform="cuda")
class FP8w8a8B128TritonQuantizationMethod(FP8w8a8B128QuantizationMethod):
    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qinput_tensor, qweight, input_scale, weight_scale, out = self._dynamic_quant_input(
            input_tensor, weight_pack, out, use_custom_tensor_mananger
        )
        w8a8_block_fp8_matmul(
            qinput_tensor,
            qweight,
            input_scale,
            weight_scale,
            out,
            (self.block_size, self.block_size),
            dtype=input_tensor.dtype,
        )
        assert bias is None, f"Bias addition is not supported in {self.method_name} for now"
        return out

    @property
    def method_name(self):
        return "fp8w8a8-b128-triton"


@QUANTMETHODS.register("fp8w8a8-b32-triton", platform="cuda")
class FP8w8a8B32TritonQuantizationMethod(FP8w8a8B128TritonQuantizationMethod):
    def __init__(self):
        super().__init__()
        self.block_size = 32
        self.activation_quant_eps = 1e-4
        self.weight_scale_suffix = "scale"

    @property
    def method_name(self):
        return "fp8w8a8-b32-triton"

    @property
    def use_ue8m0_scales(self):
        return bool(self.hf_quantization_config and self.hf_quantization_config.get("scale_fmt") == "ue8m0")


FP8_MOE_B32_QUANT_METHOD = "fp8w8a8-moe-1x32-triton"
MXFP8_LINEAR_QUANT_METHOD = "mxfp8-flashinfer"


@QUANTMETHODS.register(MXFP8_LINEAR_QUANT_METHOD, platform="cuda")
class MXFP8FlashInferQuantizationMethod(BaseQuantizationMethod):
    def __init__(self):
        super().__init__()
        from flashinfer import block_scale_interleave, mm_mxfp8, mxfp8_quantize

        self.block_size = 32
        self.has_weight_scale = True
        self.weight_scale_suffix = "weight_scale"
        self._interleave = block_scale_interleave
        self._mm = mm_mxfp8
        self._quantize = mxfp8_quantize

    @property
    def method_name(self):
        return MXFP8_LINEAR_QUANT_METHOD

    def _create_weight(self, out_dims, in_dim, dtype, device_id, num_experts=1):
        # The fused row projections must start on FlashInfer's 128-row scale tiles.
        if in_dim % 32 or any(n % 128 for n in out_dims[:-1]):
            raise ValueError(f"MXFP8 FlashInfer requires tile-aligned projections, got {out_dims} x {in_dim}")
        scale_rows = [(n + 127) // 128 * 128 for n in out_dims]
        device = torch.device("cuda", device_id)
        pack = WeightPack(
            weight=torch.empty((sum(out_dims), in_dim), dtype=torch.float8_e4m3fn, device=device),
            weight_scale=torch.empty((sum(scale_rows), (in_dim + 127) // 128 * 4), dtype=torch.uint8, device=device),
        )
        return pack, self._split_weight_pack(pack, out_dims, 0, scale_rows, 0)

    def load_weight_scale(self, weight_scale, weight_pack):
        n, k = weight_pack.weight.shape
        if weight_scale.shape != (n, k // 32) or weight_scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError("MXFP8 linear expects a [N, K/32] UE8M0 weight scale")
        scale = weight_scale.view(torch.uint8).to(weight_pack.weight.device).contiguous()
        super().load_weight_scale(self._interleave(scale).reshape_as(weight_pack.weight_scale), weight_pack)

    def quantize(self, weight, output):
        quant, scale = self._quantize(weight.to(output.weight.device).contiguous(), is_sf_swizzled_layout=True)
        output.weight.copy_(quant)
        output.weight_scale.copy_(scale.reshape_as(output.weight_scale))

    def apply(self, input_tensor, weight_pack, out=None, workspace=None, use_custom_tensor_mananger=True, bias=None):
        quant, scale = self._quantize(input_tensor.contiguous(), is_sf_swizzled_layout=True)
        if out is None and use_custom_tensor_mananger:
            out = self.cache_manager.empty(
                (input_tensor.shape[0], weight_pack.weight.shape[0]),
                dtype=input_tensor.dtype,
                device=input_tensor.device,
            )
        out = self._mm(
            quant,
            weight_pack.weight.T,
            scale.view(-1),
            weight_pack.weight_scale.view(-1),
            out=out,
            out_dtype=input_tensor.dtype,
            backend="cute-dsl",
        )
        if bias is not None:
            out.add_(bias)
        return out


@QUANTMETHODS.register(FP8_MOE_B32_QUANT_METHOD, platform="cuda")
class FP8w8a8MoEB32TritonQuantizationMethod(BaseQuantizationMethod):
    """Serialized E4M3 expert weights with one UE8M0 byte per 32 input values."""

    weight_dtype = torch.float8_e4m3fn
    weight_pack_factor = 1

    def __init__(self):
        super().__init__()
        self.block_size = 32
        self.has_weight_scale = True
        self.weight_scale_suffix = "scale"

    @property
    def method_name(self):
        return FP8_MOE_B32_QUANT_METHOD

    def _create_weight(self, out_dims, in_dim, dtype, device_id, num_experts=1):
        device = torch.device("cuda", device_id)
        shape = (num_experts, sum(out_dims))
        weight_pack = WeightPack(
            weight=torch.empty((*shape, in_dim // self.weight_pack_factor), device=device, dtype=self.weight_dtype),
            weight_scale=torch.empty((*shape, in_dim // self.block_size), device=device, dtype=torch.uint8),
        )
        return weight_pack, self._split_weight_pack(weight_pack, out_dims, -2, out_dims, -2)

    def load_weight(self, weight, weight_pack):
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError("1x32 FP8 routed experts require serialized E4M3 weights")
        super().load_weight(weight, weight_pack)

    def load_weight_scale(self, weight_scale, weight_pack):
        if weight_scale.dtype != torch.float8_e8m0fnu or weight_scale.shape != weight_pack.weight_scale.shape:
            raise ValueError("1x32 FP8 routed experts require one UE8M0 scale per row and 32 input values")
        super().load_weight_scale(weight_scale.view(torch.uint8), weight_pack)


STEP927_POW2_B128_MOE_QUANT_METHOD = "fp8w8a8-moe-1x32-pow2tile-b128"
STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD = "mxfp4w4a8-moe-1x32-pow2tile-b128"
STEP927_POW2_B128_MOE_QUANT_METHODS = frozenset(
    (STEP927_POW2_B128_MOE_QUANT_METHOD, STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD)
)
_MXFP4_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def use_pow2_b128_moe(run_mode: str, is_mtp_draft_model: bool = False) -> bool:
    if is_mtp_draft_model:
        return False
    if run_mode in ("prefill", "normal"):
        return os.getenv("LIGHTLLM_PREFILL_MOE_B128") == "1"
    if run_mode == "decode":
        return os.getenv("LIGHTLLM_DECODE_MOE_B128") == "1"
    return False


@torch.no_grad()
def _pow2_tile_b128_(weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """Re-tile 1x32 UE8M0 FP8 expert weights in-place to 128x128 pow2-scale DeepGEMM blocks."""
    experts, n, k = weight.shape
    if n % 128 or k % 128 or tuple(weight_scale.shape) != (experts, n, k // 32):
        raise ValueError(
            f"pow2 tile conversion needs [E,N,K] with N,K multiples of 128 and [E,N,K/32] scales, "
            f"got {tuple(weight.shape)} {tuple(weight_scale.shape)}"
        )
    if bool((weight_scale == 255).any()):
        raise ValueError("pow2 tile conversion does not support UE8M0 NaN scale byte (255)")
    scale = torch.empty((experts, n // 128, k // 128), dtype=torch.float32, device=weight.device)
    for e in range(experts):
        exponent = weight_scale[e].view(n // 128, 128, k // 128, 4).float()
        tile = exponent.amax(dim=(1, 3), keepdim=True)
        values = weight[e].float().view(n // 128, 128, k // 128, 4, 32) * torch.exp2(exponent - tile).unsqueeze(-1)
        weight[e].copy_(values.to(torch.float8_e4m3fn).view(n, k))
        scale[e].copy_(torch.exp2(tile.view(n // 128, k // 128) - 127))
    return scale


@QUANTMETHODS.register(STEP927_POW2_B128_MOE_QUANT_METHOD, platform="cuda")
class Step927Pow2TileB128MoEQuantizationMethod(FP8w8a8MoEB32TritonQuantizationMethod):
    def __init__(self):
        super().__init__()
        self.load_block_size = 32
        self.block_size = 128

    @property
    def method_name(self):
        return STEP927_POW2_B128_MOE_QUANT_METHOD

    def _create_weight(self, out_dims, in_dim, dtype, device_id, num_experts=1):
        device = torch.device("cuda", device_id)
        shape = (num_experts, sum(out_dims))
        weight_pack = WeightPack(
            weight=torch.empty((*shape, in_dim // self.weight_pack_factor), device=device, dtype=self.weight_dtype),
            weight_scale=torch.empty((*shape, in_dim // self.load_block_size), device=device, dtype=torch.uint8),
        )
        return weight_pack, self._split_weight_pack(weight_pack, out_dims, -2, out_dims, -2)

    def _refresh_moe_weight_views(self, moe_weight):
        for pack in (moe_weight.w13, moe_weight.w2):
            pack.load_ok[:] = [True] * len(pack.load_ok)
        inter = moe_weight.w13.weight.shape[1] // 2
        w1, w3 = self._split_weight_pack(
            moe_weight.w13,
            [inter, inter],
            -2,
            [inter // self.block_size, inter // self.block_size],
            -2,
        )
        w1.load_ok[:] = [True] * len(w1.load_ok)
        w3.load_ok[:] = [True] * len(w3.load_ok)
        moe_weight.w1, moe_weight.w3 = w1, w3
        if hasattr(moe_weight, "_get_expert_weight_list"):
            moe_weight.w1_list = moe_weight._get_expert_weight_list(w1)
            moe_weight.w3_list = moe_weight._get_expert_weight_list(w3)
            moe_weight.w2_list = moe_weight._get_expert_weight_list(moe_weight.w2)
            for wp in moe_weight.w1_list + moe_weight.w3_list + moe_weight.w2_list:
                wp.load_ok[:] = [True] * len(wp.load_ok)

    def finalize_moe_weight(self, moe_weight):
        for pack in (moe_weight.w13, moe_weight.w2):
            pack.weight_scale = _pow2_tile_b128_(pack.weight, pack.weight_scale)
        self._refresh_moe_weight_views(moe_weight)


@torch.no_grad()
def _mxfp4_unpack_and_pow2_tile_b128_(weight: torch.Tensor, weight_scale: torch.Tensor):
    """Unpack 1x32 UE8M0 MXFP4 expert weights to 128x128 pow2-scale FP8 DeepGEMM blocks.

    Every 4-bit E2M1 value is exactly representable in FP8 E4M3. Selecting each
    128x128 tile's power-of-two scale from the actual tile max magnitude / 448.0
    uses the full E4M3 dynamic range (+6 bits of exponent headroom over max
    source exponent), preventing underflow on wide intra-tile scale spreads.
    """
    if weight.ndim != 3 or weight.dtype != torch.uint8:
        raise ValueError(
            f"mxfp4 pow2 tile conversion needs 3D uint8 [E,N,K/2] weight, got {tuple(weight.shape)} {weight.dtype}"
        )
    experts, n, k_half = weight.shape
    k = k_half * 2
    if n % 128 or k % 128 or weight_scale.dtype != torch.uint8 or tuple(weight_scale.shape) != (experts, n, k // 32):
        raise ValueError(
            f"mxfp4 pow2 tile conversion needs [E,N,K/2] with N,K multiples of 128 and uint8 [E,N,K/32] scales, "
            f"got {tuple(weight.shape)} {tuple(weight_scale.shape)} {weight_scale.dtype}"
        )
    if bool((weight_scale == 255).any()):
        raise ValueError("mxfp4 pow2 tile conversion does not support UE8M0 NaN scale byte (255)")
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
    lut = torch.tensor(_MXFP4_E2M1_LUT, dtype=torch.float32, device=weight.device)
    fp8_weight = torch.empty((experts, n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty((experts, n // 128, k // 128), dtype=torch.float32, device=weight.device)
    for e in range(experts):
        raw = weight[e]
        lo = (raw & 0x0F).to(torch.int64)
        hi = ((raw >> 4) & 0x0F).to(torch.int64)
        unpacked = torch.stack((lut[lo], lut[hi]), dim=-1).view(n // 128, 128, k // 128, 4, 32)
        exponent = weight_scale[e].view(n // 128, 128, k // 128, 4).float()
        # Dequantize in FP32 to find the true per-tile max magnitude, then pick the
        # smallest power-of-two tile scale s = 2^tile_exp such that max_abs / s <= 448.0.
        dequant = unpacked * torch.exp2(exponent - 127.0).unsqueeze(-1)
        max_abs = dequant.abs().amax(dim=(1, 3, 4), keepdim=True)
        nonzero = max_abs > 0
        # For nonzero tiles, ceil(log2(max_abs / 448.0)) uses full E4M3 headroom (up to 448).
        safe_ratio = torch.where(nonzero, max_abs / fp8_max, torch.ones_like(max_abs))
        tile_exp = torch.ceil(torch.log2(safe_ratio)).clamp(min=-126.0, max=127.0)
        tile_scale = torch.where(nonzero, torch.exp2(tile_exp), torch.ones_like(tile_exp))
        # Scale in exponent space (exponent - 127 - tile_exp) to stay exact even for subnormal scales.
        scaled = unpacked * torch.exp2(exponent - 127.0 - tile_exp.squeeze(-1)).unsqueeze(-1)
        scaled = torch.where(nonzero, scaled.clamp(min=-fp8_max, max=fp8_max), torch.zeros_like(scaled))
        fp8_weight[e].copy_(scaled.to(torch.float8_e4m3fn).view(n, k))
        scale[e].copy_(tile_scale.view(n // 128, k // 128))
    return fp8_weight, scale


@QUANTMETHODS.register(STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD, platform="cuda")
class Step927Mxfp4Pow2TileB128MoEQuantizationMethod(Step927Pow2TileB128MoEQuantizationMethod):
    weight_dtype = torch.uint8
    weight_pack_factor = 2

    @property
    def method_name(self):
        return STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD

    def load_weight(self, weight, weight_pack):
        if weight.dtype not in (torch.int8, torch.uint8) or weight.shape != weight_pack.weight.shape:
            raise ValueError("MXFP4 pow2tile-b128 experts require two serialized E2M1 values per byte")
        weight_pack.weight.copy_(weight.view(torch.uint8))
        weight_pack.load_ok[0] = True

    def finalize_moe_weight(self, moe_weight):
        for pack in (moe_weight.w13, moe_weight.w2):
            pack.weight, pack.weight_scale = _mxfp4_unpack_and_pow2_tile_b128_(pack.weight, pack.weight_scale)
        self._refresh_moe_weight_views(moe_weight)
