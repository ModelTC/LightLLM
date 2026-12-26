import torch
from typing import Callable, Optional

from .base_impl import FuseMoeBaseImpl
from lightllm.common.quantization.quantize_method import WeightPack
from lightllm.utils.envs_utils import (
    get_env_start_args,
    get_redundancy_expert_ids,
    get_redundancy_expert_num,
)
from lightllm.utils.dist_utils import get_global_rank, get_global_world_size
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import fused_experts
from lightllm.common.basemodel.triton_kernel.fused_moe.mask_topk import mask_topk
from lightllm.common.basemodel.triton_kernel.redundancy_topk_ids_repair import redundancy_topk_ids_repair


class FuseMoeDeepGEMM(FuseMoeBaseImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        world_size = get_global_world_size()
        assert self.n_routed_experts % world_size == 0
        global_rank = get_global_rank()
        self.global_rank_ = global_rank
        self.global_world_size_ = world_size
        self.ep_n_routed_experts = self.n_routed_experts // world_size
        self.redundancy_expert_num = get_redundancy_expert_num()
        self.auto_update_redundancy_expert = get_env_start_args().auto_update_redundancy_expert
        redundancy_ids = list(get_redundancy_expert_ids(self.layer_index))
        self.redundancy_expert_ids_tensor = torch.tensor(redundancy_ids, dtype=torch.int64, device="cuda")
        self.routed_expert_counter_tensor = torch.zeros((self.n_routed_experts,), dtype=torch.int64, device="cuda")
        self.total_expert_num_contain_redundancy = self.n_routed_experts + self.redundancy_expert_num * world_size
        first_local_expert_id = global_rank * self.ep_n_routed_experts
        self.local_logics_expert_ids_list = (
            list(range(first_local_expert_id, first_local_expert_id + self.ep_n_routed_experts)) + redundancy_ids
        )

    def _select_experts(
        self,
        input_tensor: torch.Tensor,
        router_logits: torch.Tensor,
        correction_bias: Optional[torch.Tensor],
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool,
        topk_group: int,
        num_expert_group: int,
        scoring_func: str,
        per_expert_scale: Optional[torch.Tensor] = None,
    ):
        """只选择逻辑专家，冗余专家 ID 留到 ``_prepare_expert_execution``。"""
        from lightllm.common.basemodel.triton_kernel.fused_moe.topk_select import select_experts

        topk_weights, topk_ids = select_experts(
            hidden_states=input_tensor,
            router_logits=router_logits,
            correction_bias=correction_bias,
            use_grouped_topk=use_grouped_topk,
            top_k=top_k,
            renormalize=renormalize,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            scoring_func=scoring_func,
        )
        if self.routed_scaling_factor != 1.0:
            topk_weights.mul_(self.routed_scaling_factor)
        if per_expert_scale is not None:
            topk_weights = topk_weights * per_expert_scale[topk_ids.to(torch.long)].to(topk_weights.dtype)
        return topk_weights, topk_ids

    def _prepare_expert_execution(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_expert_gate: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
    ):
        """在逻辑路由采集之后，生成 DeepEP 实际使用的专家 ID。"""
        assert shared_expert_gate is None, "fused shared expert as MoE is not supported by DeepGEMM fused MoE"
        if self.redundancy_expert_num > 0:
            # repair 会原地改写 ID。复制后再改，保留已经交给 capture 的逻辑 ID。
            topk_ids = topk_ids.clone()
            redundancy_topk_ids_repair(
                topk_ids=topk_ids,
                redundancy_expert_ids=self.redundancy_expert_ids_tensor,
                ep_expert_num=self.ep_n_routed_experts,
                global_rank=self.global_rank_,
                expert_counter=self.routed_expert_counter_tensor,
                enable_counter=self.auto_update_redundancy_expert,
            )
        if token_mask is not None:
            # False 表示 padding 行。专家 ID 置为 -1、权重置零，DeepEP dispatch 会跳过这些行。
            # 同一 kernel 直接输出 DeepEP 所需的 int64 专家 ID。
            return mask_topk(topk_weights, topk_ids, token_mask, index_dtype=torch.int64)
        return topk_weights, topk_ids

    # ==================== Prefill / Decode 公共接口 ====================

    def _fused_experts(
        self,
        input_tensor: torch.Tensor,
        w13: WeightPack,
        w2: WeightPack,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_prefill: bool,
        router_logits: Optional[torch.Tensor] = None,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        clamp_up_add_one: bool = True,
        shared_expert_func=None,
        yield_microbatch_fn: Optional[Callable[[], None]] = None,
    ):
        return fused_experts(
            hidden_states=input_tensor,
            w13=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_idx=topk_ids.to(torch.long),
            num_experts=self.total_expert_num_contain_redundancy,  # number of all experts contain redundancy
            origin_num_routed_experts=self.n_routed_experts,
            quant_method=self.quant_method,
            is_prefill=is_prefill,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            shared_expert_func=shared_expert_func,
            yield_microbatch_fn=yield_microbatch_fn,
        )
