import torch
from typing import Optional, Tuple, Any, Callable
from .base_impl import FuseMoeBaseImpl
from ..expert_parallel_state import ExpertParallelState
from lightllm.distributed import dist_group_manager
from lightllm.common.quantization.quantize_method import WeightPack
from lightllm.utils.envs_utils import (
    get_deepep_num_max_dispatch_tokens_per_rank_prefill,
    get_deepep_num_max_dispatch_tokens_per_rank_decode,
)
from lightllm.common.quantization.humming import HUMMING_QUANT_METHODS
from lightllm.common.quantization.w8a8 import STEP927_POW2_B128_MOE_QUANT_METHODS
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import (
    GROUP32_EP_METHODS,
    fused_experts,
    get_ep_expert_alignment,
    get_ep_num_sms,
    decode_masked_group_gemm,
    chunked_expanded_moe_forward,
    quantize_fused_experts_input,
    get_mk_alignment_for_contiguous_layout,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import (
    ep_reduce_decode_output,
)
from lightllm.common.basemodel.triton_kernel.fused_moe.moe_silu_and_mul import silu_and_mul_fwd
from lightllm.common.triton_utils.autotuner import Autotuner, AutotuneKernelType


class FuseMoeDeepGEMM(FuseMoeBaseImpl):
    def __init__(self, *args, expert_parallel_state: ExpertParallelState, **kwargs):
        super().__init__(*args, **kwargs)
        self.expert_parallel_state = expert_parallel_state
        self.eplb = expert_parallel_state.eplb
        self.ep_balance_counters = None
        self._primary_weight_pack_cache = {}

    @property
    def _decode_eplb_enabled(self) -> bool:
        return bool(getattr(self.eplb, "enable_decode", False))

    @property
    def _decode_num_experts(self) -> int:
        if self._decode_eplb_enabled:
            return self.expert_parallel_state.num_total_physical_experts
        return self.n_routed_experts

    def _primary_weight_pack(self, weight_pack: WeightPack) -> WeightPack:
        """返回所有 decode 路径使用的缓存本地主副本视图。"""
        if self.eplb is None or self._decode_eplb_enabled:
            return weight_pack
        cache = self._primary_weight_pack_cache
        cache_key = id(weight_pack)
        primary = cache.get(cache_key)
        if primary is None:
            num_primary_experts_per_rank = self.expert_parallel_state.num_primary_experts_per_rank
            primary = WeightPack(
                weight=weight_pack.weight[:num_primary_experts_per_rank],
                weight_scale=(
                    weight_pack.weight_scale[:num_primary_experts_per_rank]
                    if weight_pack.weight_scale is not None
                    else None
                ),
            )
            cache[cache_key] = primary
        return primary

    def __call__(
        self,
        input_tensor: torch.Tensor,
        router_logits: torch.Tensor,
        w13: WeightPack,
        w2: WeightPack,
        correction_bias: Optional[torch.Tensor],
        scoring_func: str,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool,
        topk_group: int,
        num_expert_group: int,
        is_prefill: bool,
        moe_capture_callback: Optional[Callable[[torch.Tensor], None]] = None,
        per_expert_scale: Optional[torch.Tensor] = None,
        shared_expert_gate: Optional[torch.Tensor] = None,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        clamp_up_add_one: bool = True,
    ) -> torch.Tensor:
        assert is_prefill is not None, "is_prefill must be explicitly specified for fused MoE execution"
        topk_weights, topk_ids, logical_topk_ids = self._select_experts(
            input_tensor=input_tensor,
            router_logits=router_logits,
            correction_bias=correction_bias,
            top_k=top_k,
            renormalize=renormalize,
            use_grouped_topk=use_grouped_topk,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            scoring_func=scoring_func,
            per_expert_scale=per_expert_scale,
            shared_expert_gate=shared_expert_gate,
            is_prefill=is_prefill,
            preserve_logical_ids=moe_capture_callback is not None,
        )
        if moe_capture_callback is not None:
            moe_capture_callback(logical_topk_ids)
        return self._fused_experts(
            input_tensor=input_tensor,
            w13=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            is_prefill=is_prefill,
            router_logits=router_logits,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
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
        shared_expert_gate: Optional[torch.Tensor] = None,
        is_prefill: Optional[bool] = None,
        preserve_logical_ids: bool = False,
    ):
        """选择 expert；EPLB 启用时由融合路径直接返回 physical ID（并在需要时保留 logical ID）。"""
        assert shared_expert_gate is None, "fused shared expert as MoE is not supported by DeepGEMM fused MoE"
        eplb = self.eplb
        if eplb is not None and (is_prefill is True or self._decode_eplb_enabled):
            from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_topk import triton_grouped_topk_eplb

            group_score_topk_num = 2 if topk_group == 4 and num_expert_group == 8 and top_k == 8 else 1
            record_load = bool(eplb.recording and is_prefill is True)
            need_logical_ids = bool(preserve_logical_ids or per_expert_scale is not None)
            topk_weights, topk_ids, logical_topk_ids = triton_grouped_topk_eplb(
                gating_output=router_logits,
                correction_bias=correction_bias,
                topk=top_k,
                renormalize=renormalize,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                scoring_func=scoring_func,
                logical_to_physical_map=eplb.logical_to_physical_map,
                logical_replica_count=eplb.logical_replica_count,
                expert_counter=eplb.route_counter,
                sample_index=eplb.next_sample_index() if record_load else 0,
                record_load=record_load,
                use_grouped_topk=use_grouped_topk,
                return_logical_ids=need_logical_ids,
                group_score_used_topk_num=group_score_topk_num,
            )
            origin_topk_ids = logical_topk_ids if logical_topk_ids is not None else topk_ids
        else:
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
            origin_topk_ids = topk_ids
        if self.routed_scaling_factor != 1.0:
            topk_weights.mul_(self.routed_scaling_factor)
        if per_expert_scale is not None:
            topk_weights = topk_weights * per_expert_scale[origin_topk_ids.to(torch.long)].to(topk_weights.dtype)
        return topk_weights, topk_ids, origin_topk_ids

    def _map_logical_to_physical_topk_ids(self, topk_ids: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """Map logical expert IDs to physical execution IDs when EPLB is active for this phase.

        Matches ``triton_grouped_topk_eplb`` replica selection and load recording semantics
        without mutating the caller's ``topk_ids`` tensor.
        """
        eplb = self.eplb
        if eplb is None or not (is_prefill is True or self._decode_eplb_enabled):
            return topk_ids

        logical_ids = topk_ids.to(dtype=torch.long)
        num_tokens = logical_ids.shape[0]
        if num_tokens == 0:
            return topk_ids.clone()

        num_logical = eplb.logical_to_physical_map.shape[0]
        valid = (logical_ids >= 0) & (logical_ids < num_logical)
        safe_logical = logical_ids.clamp(min=0, max=num_logical - 1)

        if bool(eplb.recording and is_prefill is True):
            sample_index = eplb.next_sample_index()
            counter_num_experts = eplb.route_counter.shape[1]
            flat_ids = logical_ids.reshape(-1)
            counter_valid = (flat_ids >= 0) & (flat_ids < counter_num_experts)
            eplb.route_counter[sample_index].scatter_add_(
                0,
                flat_ids.clamp(min=0, max=counter_num_experts - 1),
                counter_valid.to(dtype=eplb.route_counter.dtype),
            )

        if num_tokens == 1:
            replica_idx = torch.zeros_like(safe_logical)
        else:
            token_idx = torch.arange(num_tokens, device=logical_ids.device, dtype=torch.int64)[:, None]
            replica_counts = eplb.logical_replica_count[safe_logical].to(dtype=torch.int64).clamp(min=1)
            token_hash = (token_idx * 2654435769) & 0xFFFFFFFF
            expert_hash = (safe_logical * 2246822519) & 0xFFFFFFFF
            replica_idx = torch.remainder((token_hash + expert_hash) & 0xFFFFFFFF, replica_counts)

        physical_ids = eplb.logical_to_physical_map[safe_logical, replica_idx]
        physical_ids = torch.where(valid, physical_ids, torch.full_like(physical_ids, -1))
        return physical_ids.to(dtype=topk_ids.dtype)

    def _prepare_expert_execution(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_prefill: bool,
        shared_expert_gate: Optional[torch.Tensor] = None,
        topk_ids_are_physical: bool = True,
    ):
        """Prepare execution IDs for DeepGEMM EP MoE.

        Callers that already selected experts via ``_select_experts`` / ``deepseek_v4_eplb_topk``
        pass ``topk_ids_are_physical=True`` (default) so IDs are not double-mapped. External
        callers supplying unmapped logical IDs pass ``topk_ids_are_physical=False`` to apply
        EPLB logical-to-physical mapping (and load recording when enabled).
        """
        assert is_prefill is not None, "is_prefill must be explicitly specified for fused MoE execution"
        assert shared_expert_gate is None, "fused shared expert as MoE is not supported by DeepGEMM fused MoE"
        if not topk_ids_are_physical:
            topk_ids = self._map_logical_to_physical_topk_ids(topk_ids, is_prefill=is_prefill)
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
        *,
        shared_expert_dispatch_func=None,
        shared_expert_combine_func=None,
    ):
        if is_prefill is False and not self._decode_eplb_enabled:
            w13 = self._primary_weight_pack(w13)
            w2 = self._primary_weight_pack(w2)
            num_experts = self.n_routed_experts
        else:
            num_experts = self.expert_parallel_state.num_total_physical_experts
        return fused_experts(
            hidden_states=input_tensor,
            w13=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_idx=topk_ids.to(torch.long),
            num_experts=num_experts,
            quant_method=self.quant_method,
            is_prefill=is_prefill,
            previous_event=None,  # for overlap
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            shared_expert_func=shared_expert_func,
            shared_expert_dispatch_func=shared_expert_dispatch_func,
            shared_expert_combine_func=shared_expert_combine_func,
            ep_balance_counters=self.ep_balance_counters,
        )

    def select_experts_and_quant_input(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13: WeightPack,
        use_grouped_topk: bool,
        num_experts_per_tok: int,
        norm_topk_prob: bool,
        topk_group: int,
        n_group: int,
        scoring_func: str,
    ):
        topk_weights, topk_idx, _ = self._select_experts(
            input_tensor=hidden_states,
            router_logits=router_logits,
            correction_bias=e_score_correction_bias,
            use_grouped_topk=use_grouped_topk,
            top_k=num_experts_per_tok,
            renormalize=norm_topk_prob,
            topk_group=topk_group,
            num_expert_group=n_group,
            scoring_func=scoring_func,
            is_prefill=True,
        )
        qinput_tensor = quantize_fused_experts_input(hidden_states, w13, self.quant_method)
        return topk_weights, topk_idx.to(torch.long), qinput_tensor

    def quantize_dispatch_input(self, hidden_states: torch.Tensor, w13: WeightPack):
        return quantize_fused_experts_input(hidden_states, w13, self.quant_method)

    # ==================== Decode 接口 ====================

    def decode_dispatch(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13: WeightPack,
        use_grouped_topk: bool,
        num_experts_per_tok: int,
        norm_topk_prob: bool,
        topk_group: int,
        n_group: int,
        scoring_func: str,
    ):
        topk_weights, topk_idx, _ = self._select_experts(
            input_tensor=hidden_states,
            router_logits=router_logits,
            correction_bias=e_score_correction_bias,
            use_grouped_topk=use_grouped_topk,
            top_k=num_experts_per_tok,
            renormalize=norm_topk_prob,
            topk_group=topk_group,
            num_expert_group=n_group,
            scoring_func=scoring_func,
            is_prefill=False,
        )
        return self.decode_dispatch_with_topk(
            hidden_states=hidden_states,
            w13=w13,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
        )

    def decode_dispatch_with_topk(
        self,
        hidden_states: torch.Tensor,
        w13: WeightPack,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        topk_idx = topk_idx.to(torch.long)
        qinput_tensor = quantize_fused_experts_input(hidden_states, w13, self.quant_method)
        recv_x, _, recv_topk_weights, ep_handle, event = dist_group_manager.ep_buffer.dispatch(
            qinput_tensor,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=self._decode_num_experts,
            num_max_tokens_per_rank=get_deepep_num_max_dispatch_tokens_per_rank_decode(),
            expert_alignment=get_ep_expert_alignment(self.quant_method),
            num_sms=get_ep_num_sms(overlap_with_compute=True),
            async_with_compute_stream=True,
            # Decode 不传 previous_event，输出直接归属计算流；DeepEP 会为
            # 通信流的异步访问登记 allocator 生命周期。
            allocate_on_comm_stream=False,
            do_cpu_sync=False,
            do_handle_copy=False,
            do_expand=True,
            do_zero_padding=True,
            use_tma_aligned_col_major_sf=True,
        )

        def hook():
            event.current_stream_wait()

        return recv_x, ep_handle, recv_topk_weights, hook

    def decode_masked_group_gemm(
        self,
        recv_x: Tuple[torch.Tensor],
        w13: WeightPack,
        w2: WeightPack,
        ep_handle: Any,
        dtype: torch.dtype,
        expected_m: int,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        clamp_up_add_one: bool = True,
    ):
        w13 = self._primary_weight_pack(w13)
        w2 = self._primary_weight_pack(w2)
        w13_weight, w13_scale = w13.weight, w13.weight_scale
        w2_weight, w2_scale = w2.weight, w2.weight_scale
        method_name = getattr(self.quant_method, "method_name", None)
        humming_gemms = (w13.humming_gemm, w2.humming_gemm) if method_name in HUMMING_QUANT_METHODS else None
        use_ue8m0_scales = method_name in GROUP32_EP_METHODS or method_name in STEP927_POW2_B128_MOE_QUANT_METHODS
        return decode_masked_group_gemm(
            recv_x=recv_x,
            expert_token_psum=ep_handle.psum_num_recv_tokens_per_expert,
            expert_alignment=ep_handle.expert_alignment,
            dtype=dtype,
            w1=w13_weight,
            w1_scale=w13_scale,
            w2=w2_weight,
            w2_scale=w2_scale,
            expected_m=expected_m,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            block_size_k=self.quant_method.block_size,
            humming_gemms=humming_gemms,
            use_ue8m0_scales=use_ue8m0_scales,
        )

    def decode_combine(
        self,
        expert_output: torch.Tensor,
        ep_handle: Any,
        recv_topk_weights: torch.Tensor,
    ):
        # 阶段 1：把按 expert 展开的输出归约回去重接收 token 布局。
        # psum_num_recv_tokens_per_scaleup_rank 的最后一项是去重接收 token 数，
        # 不是按 expert 展开后的有效行数。
        dense_output, compact_metadata = ep_reduce_decode_output(
            expert_output=expert_output,
            route_weights=recv_topk_weights,
            recv_src_metadata=ep_handle.recv_src_metadata,
            num_valid_recv_tokens=ep_handle.psum_num_recv_tokens_per_scaleup_rank[-1:],
        )
        ep_handle.recv_src_metadata = compact_metadata

        # 阶段 2：compact metadata 的第一个 top-k 槽位指向同序 dense row，
        # 其余槽位置为 -1。异步 combine 返回 event，由调用方在消费输出前等待。
        combined_x, _, event = dist_group_manager.ep_buffer.combine(
            dense_output,
            ep_handle,
            topk_weights=None,
            num_sms=get_ep_num_sms(overlap_with_compute=True),
            async_with_compute_stream=True,
            # Decode combine 没有 previous_event，输出归属计算流；通信流的异步
            # 生命周期由 DeepEP 内部统一登记。
            allocate_on_comm_stream=False,
        )

        def hook():
            event.current_stream_wait()

        return combined_x, hook

    # ==================== Prefill 接口 ====================

    def prefill_dispatch(
        self,
        qinput_tensor: Tuple[torch.Tensor],
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        overlap_event: Optional[Any] = None,
    ):
        buffer = dist_group_manager.ep_buffer
        num_max_tokens_per_rank = get_deepep_num_max_dispatch_tokens_per_rank_prefill()
        recv_x, recv_topk_idx, recv_topk_weights, handle, event = buffer.dispatch(
            qinput_tensor,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=self.expert_parallel_state.num_total_physical_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            expert_alignment=get_ep_expert_alignment(self.quant_method),
            num_sms=get_ep_num_sms(overlap_with_compute=True),
            previous_event=overlap_event,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
            do_cpu_sync=True,
            do_handle_copy=False,
            do_expand=True,
            use_tma_aligned_col_major_sf=True,
        )
        if self.ep_balance_counters is not None:
            # Count the expanded rows produced by this dispatch, including alignment padding.
            self.ep_balance_counters.accumulate(
                route_load=topk_idx.numel(),
                compute_load=recv_x[0].shape[0],
            )
        _record_compute_stream(
            recv_x,
            recv_topk_idx,
            recv_topk_weights,
            handle.topk_idx,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            handle.psum_num_recv_tokens_per_expert,
            handle.num_unaligned_recv_tokens_per_expert,
            handle.recv_src_metadata,
            handle.dst_buffer_slot_idx,
            handle.token_metadata_at_forward,
            handle.channel_linked_list,
        )

        def hook():
            event.current_stream_wait()

        return recv_x, recv_topk_idx, recv_topk_weights, handle.num_recv_tokens_per_expert_list, handle, hook

    def prefilled_group_gemm(
        self,
        num_recv_tokens_per_expert_list,
        num_unaligned_recv_tokens_per_expert: torch.Tensor,
        recv_src_metadata: torch.Tensor,
        recv_x: Tuple[torch.Tensor],
        recv_topk_idx: torch.Tensor,
        recv_topk_weights: torch.Tensor,
        w13: WeightPack,
        w2: WeightPack,
        hidden_dtype=torch.bfloat16,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        clamp_up_add_one: bool = True,
    ):
        w13_weight, w13_scale = w13.weight, w13.weight_scale
        w2_weight, w2_scale = w2.weight, w2.weight_scale
        method_name = getattr(self.quant_method, "method_name", None)
        humming_gemms = (w13.humming_gemm, w2.humming_gemm) if method_name in HUMMING_QUANT_METHODS else None
        use_ue8m0_scales = method_name in GROUP32_EP_METHODS or method_name in STEP927_POW2_B128_MOE_QUANT_METHODS
        assert recv_topk_idx is None
        all_tokens = sum(num_recv_tokens_per_expert_list)
        if all_tokens > 0:
            gather_out = chunked_expanded_moe_forward(
                num_recv_tokens_per_expert_list=num_recv_tokens_per_expert_list,
                num_unaligned_recv_tokens_per_expert=num_unaligned_recv_tokens_per_expert,
                recv_x=recv_x,
                recv_topk_weights=recv_topk_weights,
                recv_src_metadata=recv_src_metadata,
                w1=w13_weight,
                w1_scale=w13_scale,
                w2=w2_weight,
                w2_scale=w2_scale,
                block_size_k=self.quant_method.block_size,
                hidden_dtype=hidden_dtype,
                alpha=alpha,
                limit=limit,
                clamp_up_add_one=clamp_up_add_one,
                humming_gemms=humming_gemms,
                expert_alignment=get_ep_expert_alignment(self.quant_method),
                use_ue8m0_scales=use_ue8m0_scales,
            )
        else:
            gather_out = torch.empty(
                (recv_src_metadata.shape[0], w2_weight.shape[1]),
                device=recv_x[0].device,
                dtype=hidden_dtype,
            )
            ######################################## warning ##################################################
            # A rank may receive no tokens during autotune warmup. Run one dummy token through
            # silu_and_mul_fwd so the empty rank matches the first kernel call made by non-empty ranks.
            # This branch does not synchronize additional calls caused by different positive chunk counts.
            if Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL):
                N = w13_weight.shape[1]
                _gemm_out_a = torch.zeros((1, N), device=recv_x[0].device, dtype=hidden_dtype)
                _silu_out = torch.zeros((1, N // 2), device=recv_x[0].device, dtype=hidden_dtype)
                silu_and_mul_fwd(
                    _gemm_out_a.view(-1, N),
                    _silu_out,
                    alpha=alpha,
                    limit=limit,
                    clamp_up_add_one=clamp_up_add_one,
                )
                _gemm_out_a, _silu_out = None, None
        # 只为占显存主体的 recv_x 登记计算流；较小的路由 metadata 继续由
        # handle 和当前调用栈维持生命周期。
        compute_stream = torch.cuda.current_stream()
        recv_x[0].record_stream(compute_stream)
        recv_x[1].record_stream(compute_stream)
        del recv_x
        return gather_out

    def prefill_combine(
        self,
        gemm_out_b: torch.Tensor,
        handle: Any,
        overlap_event: Optional[Any] = None,
    ):
        combined_x, combined_topk_weights, event = dist_group_manager.ep_buffer.combine(
            gemm_out_b,
            handle,
            topk_weights=None,
            num_sms=get_ep_num_sms(overlap_with_compute=True),
            previous_event=overlap_event,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
        )
        _record_compute_stream(combined_x, combined_topk_weights)

        def hook():
            event.current_stream_wait()

        return combined_x, hook


def _record_compute_stream(*values) -> None:
    """把通信流上分配的 CUDA tensor 登记到当前计算流。"""
    compute_stream = torch.cuda.current_stream()
    pending = list(values)
    while pending:
        value = pending.pop()
        if isinstance(value, torch.Tensor):
            if value.is_cuda:
                value.record_stream(compute_stream)
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
