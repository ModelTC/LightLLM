"""Humming 1x32 FP8/MXFP4 EP MoE helpers and collective prefill autotuning."""

from typing import Any

from lightllm.common.quantization.deepgemm import MXFP8_MOE_QUANT_METHOD
from lightllm.common.quantization.humming import HUMMING_QUANT_METHODS
from lightllm.common.quantization.w8a8 import FP8_MOE_B32_QUANT_METHOD
from lightllm.common.triton_utils.autotuner import autotune
from lightllm.distributed import dist_group_manager
from lightllm.utils.envs_utils import get_deepep_num_max_dispatch_tokens_per_rank_prefill

from .deepgemm import get_mk_alignment_for_contiguous_layout


def get_ep_expert_alignment(quant_method: Any) -> int:
    """Return the DeepEP expanded-layout expert alignment required by ``quant_method``."""
    method_name = getattr(quant_method, "method_name", None)
    if method_name in HUMMING_QUANT_METHODS or method_name == FP8_MOE_B32_QUANT_METHOD:
        return 32
    if method_name == MXFP8_MOE_QUANT_METHOD:
        return get_mk_alignment_for_contiguous_layout()
    return get_mk_alignment_for_contiguous_layout()


def _humming_prefill_key(humming_gemms, buffer, topk_idx, num_experts):
    import deep_ep

    w1, w2 = humming_gemms
    return {
        "deepep": deep_ep.__version__,
        "humming": w1.version,
        "dtype": str(w1.config.b_dtype),
        "hidden": w1.config.shape_k,
        "intermediate": w2.config.shape_k,
        "experts": num_experts,
        "topk": topk_idx.shape[1],
        "scaleup": buffer.num_scaleup_ranks,
        "scaleout": buffer.num_scaleout_ranks,
        "capacity": get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
        "microbatches": len(dist_group_manager.groups),
    }


def make_humming_prefill_experts(fused_experts_impl_fn):
    return autotune(
        kernel_name="humming_prefill_expert_alignment:v2",
        configs_gen_func=lambda: [
            {"expert_alignment": alignment, "humming_schedule": schedule}
            for alignment in (32, 64, 128)
            for schedule in ((0, 0), (0, 256), (512, 256))
        ],
        static_key_func=_humming_prefill_key,
        run_key_func=lambda topk_idx: topk_idx.shape[0],
        # Each trial owns a fresh DeepEP handle. Only the final forward advances balance telemetry.
        rebuild_input_func=lambda **kwargs: ((), {**kwargs, "ep_balance_counters": None}),
        collective_benchmark=True,
        benchmark_retries=6,
        benchmark_repeats=5,
    )(fused_experts_impl_fn)
