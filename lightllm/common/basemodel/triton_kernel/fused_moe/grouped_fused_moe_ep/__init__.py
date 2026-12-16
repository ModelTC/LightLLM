"""Fused MoE kernel."""

from lightllm.distributed import dist_group_manager

from .common import (
    GROUP32_EP_METHODS,
    SUPPORTED_EP_EXPERT_DTYPES,
    check_ep_expert_dtype,
    get_ep_num_sms,
    quantize_fused_experts_input,
)
from .deepgemm import (
    HAS_DEEPGEMM,
    chunked_expanded_moe_forward,
    decode_masked_group_gemm,
    deepgemm_grouped_fp8_fp4_nt_contiguous,
    deepgemm_grouped_fp8_nt_contiguous,
    get_mk_alignment_for_contiguous_layout,
    set_mk_alignment_for_contiguous_layout,
    use_full_deepgemm_sms,
    use_overlap_deepgemm_sms,
)
from .fp4_mega import mega_moe_impl, use_sm100_mega_moe
from .fp4_nvls_trtllm import nvls_trtllm_moe_impl, use_sm103_nvls_trtllm_moe
from .humming import get_ep_expert_alignment
from .prefill_decode_sync import fused_experts, fused_experts_impl, humming_prefill_experts

__all__ = [
    "GROUP32_EP_METHODS",
    "HAS_DEEPGEMM",
    "SUPPORTED_EP_EXPERT_DTYPES",
    "check_ep_expert_dtype",
    "chunked_expanded_moe_forward",
    "decode_masked_group_gemm",
    "deepgemm_grouped_fp8_fp4_nt_contiguous",
    "deepgemm_grouped_fp8_nt_contiguous",
    "dist_group_manager",
    "fused_experts",
    "fused_experts_impl",
    "get_ep_expert_alignment",
    "get_ep_num_sms",
    "get_mk_alignment_for_contiguous_layout",
    "humming_prefill_experts",
    "mega_moe_impl",
    "quantize_fused_experts_input",
    "set_mk_alignment_for_contiguous_layout",
    "use_full_deepgemm_sms",
    "use_overlap_deepgemm_sms",
    "use_sm100_mega_moe",
]
