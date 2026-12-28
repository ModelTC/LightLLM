"""DeepEP MoE 统一总入口。

负责校验 EP 量化配置并按执行路径分发至：
- SM100 FP4 Mega MoE（``fp4_mega.py``）
- 双微批 TBO 交错实现（``prefill_decode_overlap.py``）
- 单微批同步实现（``prefill_decode_sync.py``）
"""

from typing import Any, Callable, Optional

import torch

from lightllm.common.tbo import TboScheduler
from lightllm.distributed import dist_group_manager

from . import prefill_decode_overlap, prefill_decode_sync
from .common import check_ep_expert_dtype
from .fp4_mega import mega_moe_impl, use_sm100_mega_moe


def prepare_ep_moe_weights(w13: Any, w2: Any, quant_method: Any) -> None:
    """在权重加载完成后为 SM90 FlashInfer GIN MegaMoE 原地准备交错权重与 scale。"""
    gin = dist_group_manager.fi_gin
    if gin is None:
        return
    if w13.weight.shape[0] != gin.local_experts:
        if w13.weight.shape[0] * gin.world_size != 128:
            raise ValueError(
                f"FI_GIN unexpected local expert count {w13.weight.shape[0]} "
                f"(main expects {gin.local_experts}, draft expects {128 // gin.world_size})"
            )
        gin = dist_group_manager.fi_gin_draft
        if gin is None:
            return
    gin.prepare(w13=w13, w2=w2)


def fused_experts(
    hidden_states: torch.Tensor,
    w13: Any,
    w2: Any,
    topk_weights: torch.Tensor,
    topk_idx: torch.Tensor,
    num_experts: int,
    quant_method: Any,
    is_prefill: Optional[bool],
    previous_event: Optional[Any] = None,
    alpha: Optional[float] = None,
    limit: Optional[float] = None,
    clamp_up_add_one: bool = True,
    shared_expert_func: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    origin_num_routed_experts: Optional[int] = None,
) -> torch.Tensor:
    assert (limit is None and alpha is None) or (limit is not None and alpha is not None)
    check_ep_expert_dtype(quant_method)
    gin = dist_group_manager.fi_gin
    if gin is not None:
        if w13.weight.shape[0] != gin.local_experts:
            gin = dist_group_manager.fi_gin_draft
            if gin is None and dist_group_manager.ep_buffer is None:
                raise RuntimeError(
                    f"FI_GIN exclusive mode has no draft instance for local_experts={w13.weight.shape[0]} "
                    f"(main expects {dist_group_manager.fi_gin.local_experts})"
                )
        if gin is not None:
            shared = shared_expert_func(hidden_states) if shared_expert_func is not None else None
            routed = gin.run(
                x=hidden_states,
                w13=w13,
                ids=topk_idx,
                weights=topk_weights,
                limit=limit,
                alloc=torch.empty,
            )
            return routed if shared is None else routed + shared
    if use_sm100_mega_moe(quant_method):
        if limit is not None:
            raise NotImplementedError("FP4 Mega MoE does not support clamped SwiGLU")
        # Mega MoE has no split combine, so the shared expert cannot overlap it.
        shared = shared_expert_func(hidden_states) if shared_expert_func is not None else None
        routed = mega_moe_impl(
            hidden_states=hidden_states,
            w13=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_idx,
            quant_method=quant_method,
        )
        return routed if shared is None else routed + shared

    if TboScheduler.is_active():
        return prefill_decode_overlap.fused_experts_overlap_impl(
            hidden_states=hidden_states,
            w1=w13.weight,
            w2=w2.weight,
            topk_weights=topk_weights,
            topk_idx=topk_idx,
            num_experts=num_experts,
            origin_num_routed_experts=origin_num_routed_experts,
            block_size_k=quant_method.block_size,
            buffer=dist_group_manager.ep_buffer,
            is_prefill=bool(is_prefill),
            use_fp8_w8a8=True,
            use_fp8_all2all=True,
            use_int8_w8a16=False,
            w1_scale=w13.weight_scale,
            w2_scale=w2.weight_scale,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            shared_expert_func=shared_expert_func,
        )

    return prefill_decode_sync.fused_experts_impl(
        hidden_states=hidden_states,
        w1=w13.weight,
        w2=w2.weight,
        topk_weights=topk_weights,
        topk_idx=topk_idx,
        num_experts=num_experts,
        origin_num_routed_experts=origin_num_routed_experts,
        block_size_k=quant_method.block_size,
        buffer=dist_group_manager.ep_buffer,
        is_prefill=is_prefill,
        use_fp8_w8a8=True,
        use_fp8_all2all=True,
        use_int8_w8a16=False,
        w1_scale=w13.weight_scale,
        w2_scale=w2.weight_scale,
        previous_event=previous_event,
        alpha=alpha,
        limit=limit,
        clamp_up_add_one=clamp_up_add_one,
        shared_expert_func=shared_expert_func,
    )
