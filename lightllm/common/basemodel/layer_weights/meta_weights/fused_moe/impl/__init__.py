from typing import Optional

from lightllm.common.quantization.quantize_method import QuantizationMethod
from lightllm.common.quantization.w8a8 import FP8_MOE_B32_QUANT_METHOD
from lightllm.common.quantization.deepgemm import MXFP8_MOE_QUANT_METHOD
from lightllm.common.quantization.humming import HUMMING_QUANT_METHODS
from ..expert_parallel_state import ExpertParallelState
from .triton_impl import FuseMoeTriton
from .marlin_impl import FuseMoeMarlin
from .deepgemm_impl import FuseMoeDeepGEMM


def create_fuse_moe_impl(
    *,
    n_routed_experts: int,
    num_fused_shared_experts: int,
    routed_scaling_factor: float,
    quant_method: QuantizationMethod,
    expert_parallel_state: Optional[ExpertParallelState] = None,
    layer_index: Optional[int] = None,
    ep_moe_backend: str = "auto",
):
    """创建持有自身路由运行态的 MoE 执行实现。"""
    if quant_method.method_name in (FP8_MOE_B32_QUANT_METHOD, MXFP8_MOE_QUANT_METHOD) and (
        expert_parallel_state is None or ep_moe_backend != "deepep_v2"
    ):
        raise ValueError("1x32 FP8 routed experts require --enable_ep_moe --ep_moe_backend deepep_v2")
    if quant_method.method_name in HUMMING_QUANT_METHODS and (
        expert_parallel_state is None or ep_moe_backend != "deepep_v2_humming"
    ):
        raise ValueError("Humming experts require --enable_ep_moe --ep_moe_backend deepep_v2_humming")

    if expert_parallel_state is not None:
        impl_cls = FuseMoeDeepGEMM
    elif quant_method.method_name == "awq_marlin":
        impl_cls = FuseMoeMarlin
    else:
        impl_cls = FuseMoeTriton

    kwargs = dict(
        n_routed_experts=n_routed_experts,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=routed_scaling_factor,
        quant_method=quant_method,
        layer_index=layer_index,
    )
    if expert_parallel_state is not None:
        kwargs["expert_parallel_state"] = expert_parallel_state
    return impl_cls(**kwargs)
