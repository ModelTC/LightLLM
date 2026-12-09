import torch
from typing import Any

from lightllm.distributed import dist_group_manager
from lightllm.common.quantization.humming import HUMMING_QUANT_METHODS
from lightllm.common.quantization.w8a8 import FP8_MOE_B32_QUANT_METHOD, STEP927_POW2_B128_MOE_QUANT_METHODS
from lightllm.common.quantization.deepgemm import MXFP8_MOE_QUANT_METHOD
from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    per_token_group_quant_fp8,
)
from lightllm.utils.device_utils import is_sm100_gpu
from lightllm.utils.envs_utils import get_env_use_ue8m0_scales

from .fp4_mega import use_sm100_mega_moe

GROUP32_EP_METHODS = HUMMING_QUANT_METHODS | {FP8_MOE_B32_QUANT_METHOD, MXFP8_MOE_QUANT_METHOD}
SUPPORTED_EP_EXPERT_DTYPES = tuple(
    sorted(
        GROUP32_EP_METHODS
        | {
            "fp8w8a8-b128-deepgemm",
            "fp4fp8-b32-deepgemm",
        }
        | STEP927_POW2_B128_MOE_QUANT_METHODS
    )
)


def get_ep_num_sms(overlap_with_compute: bool = True) -> int:
    """根据通信是否与计算重叠，返回对应的 DeepEP SM 配额。"""
    attribute = "ep_num_sms" if overlap_with_compute else "ep_non_overlap_num_sms"
    value = getattr(dist_group_manager, attribute, None)
    if value is None and not overlap_with_compute:
        value = getattr(dist_group_manager, "ep_num_sms", None)
    return value or 0


def check_ep_expert_dtype(quant_method: Any):
    expert_dtype = getattr(quant_method, "method_name", None)
    if expert_dtype not in SUPPORTED_EP_EXPERT_DTYPES:
        raise ValueError(
            "EP MoE requires --expert_dtype to be one of ['fp8', 'fp4'], "
            f"but the resolved fused_moe quant method is `{expert_dtype}`. "
            "Please start with --expert_dtype fp8 or --expert_dtype fp4. "
            "Note that --expert_dtype fp4 is only supported on SM100 GPUs."
        )
    if expert_dtype in ("fp4fp8-b32-deepgemm", MXFP8_MOE_QUANT_METHOD) and not is_sm100_gpu():
        raise RuntimeError(
            f"{expert_dtype} requires an SM100 GPU for EP MoE; please use FP8/Humming on non-SM100 GPUs."
        )


def quantize_fused_experts_input(
    hidden_states: torch.Tensor,
    w13: Any,
    quant_method: Any,
):
    check_ep_expert_dtype(quant_method)
    if use_sm100_mega_moe(quant_method):
        from deep_gemm.utils import per_token_cast_to_fp8

        return per_token_cast_to_fp8(
            hidden_states,
            use_ue8m0=True,
            gran_k=quant_method.block_size,
            use_packed_ue8m0=True,
        )

    method_name = getattr(quant_method, "method_name", None)
    block_size_k = quant_method.block_size
    group32 = block_size_k == 32
    assert block_size_k in (32, 128), f"block_size_k must be 32 or 128, got {block_size_k}"
    use_ue8m0 = (
        group32
        or method_name in STEP927_POW2_B128_MOE_QUANT_METHODS
        or get_env_use_ue8m0_scales()
    )
    # DeepEP keeps FP32 scales; UE8M0 only rounds their values.
    return per_token_group_quant_fp8(
        hidden_states,
        block_size_k,
        dtype=w13.weight.dtype if w13.weight.dtype == torch.float8_e4m3fn else torch.float8_e4m3fn,
        use_ue8m0_scales=use_ue8m0,
    )
